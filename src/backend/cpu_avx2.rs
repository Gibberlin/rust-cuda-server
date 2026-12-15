use crate::backend::Backend;
use crate::model::TensorView;
use crate::quant::{bf16_to_f32, f16_to_f32, BlockQ4_0, BlockQ8_0, GgmlType, QK4_0, QK8_0};

pub struct CpuAvx2Backend {
    use_avx2: bool,
}

impl CpuAvx2Backend {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;
        Self { use_avx2 }
    }
}

impl Default for CpuAvx2Backend {
    fn default() -> Self {
        Self::new()
    }
}

impl Backend for CpuAvx2Backend {
    fn name(&self) -> &'static str {
        if self.use_avx2 {
            "cpu-x86_64-avx2-fma"
        } else {
            "cpu-scalar"
        }
    }

    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv = 1.0 / ((ss / x.len() as f32) + eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv * w[i];
        }
    }

    fn rope(&self, vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, freq_base: f32) {
        for h in 0..n_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            for pair in 0..(head_dim / 2) {
                let freq = freq_base.powf(-((2 * pair) as f32) / head_dim as f32);
                let angle = (pos as f32) * freq;
                let (s, c) = angle.sin_cos();
                let x0 = head[pair * 2];
                let x1 = head[pair * 2 + 1];
                head[pair * 2] = x0 * c - x1 * s;
                head[pair * 2 + 1] = x0 * s + x1 * c;
            }
        }
    }

    fn matvec(&self, w: &TensorView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(w.cols, x.len());
        assert_eq!(w.rows, y.len());
        let row_bytes = w.ty.row_bytes(w.cols);

        for (r, out) in y.iter_mut().enumerate() {
            let row = &w.data[r * row_bytes..(r + 1) * row_bytes];
            *out = match w.ty {
                GgmlType::F32 => {
                    #[cfg(target_arch = "x86_64")]
                    if self.use_avx2 {
                        let f32_row = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const f32, w.cols) };
                        unsafe { dot_f32_avx2(f32_row, x) }
                    } else {
                        dot_f32_scalar(row, x)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    dot_f32_scalar(row, x)
                }
                GgmlType::F16 => dot_f16_scalar(row, x),
                GgmlType::BF16 => dot_bf16_scalar(row, x),
                GgmlType::Q8_0 => dot_q8_0_scalar(row, x),
                GgmlType::Q4_0 => dot_q4_0_scalar(row, x),
                GgmlType::Q4K => panic!("Q4_K CPU matvec not yet implemented in minimal scaffold"),
            };
        }
    }

    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let silu = *g / (1.0 + (-*g).exp());
            *g = silu * u;
        }
    }

    fn add_inplace(&self, dst: &mut [f32], src: &[f32]) {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d += s;
        }
    }

    fn gqa_attention(
        &self,
        q: &[f32],
        k_cache: &[u16],
        v_cache: &[u16],
        seq_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let kv_dim = n_head_kv * head_dim;
        let group_size = n_head / n_head_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut scores = vec![0.0f32; seq_len];

        for h in 0..n_head {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];

            let mut max_score = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * f16_to_f32(kh[d]);
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum = 0.0f32;
            for s in &mut scores {
                let p = (*s - max_score).exp();
                *s = p;
                sum += p;
            }
            let inv_sum = 1.0 / sum;

            oh.fill(0.0);
            for (t, &p) in scores.iter().enumerate() {
                let w = p * inv_sum;
                let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += w * f16_to_f32(vh[d]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut sum = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(a.as_ptr().add(i));
        let vb = _mm256_loadu_ps(b.as_ptr().add(i));
        sum = _mm256_fmadd_ps(va, vb, sum);
        i += 8;
    }
    let mut buf = [0.0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), sum);
    let mut total: f32 = buf.iter().sum();
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

fn dot_f32_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let w = f32::from_le_bytes(row[i * 4..(i + 1) * 4].try_into().unwrap());
        acc += w * xv;
    }
    acc
}

fn dot_f16_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let h = u16::from_le_bytes(row[i * 2..(i + 1) * 2].try_into().unwrap());
        acc += f16_to_f32(h) * xv;
    }
    acc
}

fn dot_bf16_scalar(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let b = u16::from_le_bytes(row[i * 2..(i + 1) * 2].try_into().unwrap());
        acc += bf16_to_f32(b) * xv;
    }
    acc
}

fn dot_q8_0_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK8_0;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = unsafe { &*(row.as_ptr().add(b * 34) as *const BlockQ8_0) };
        let d = f16_to_f32(blk.d);
        let xb = &x[b * QK8_0..(b + 1) * QK8_0];
        let mut sum = 0.0f32;
        for j in 0..QK8_0 {
            sum += (blk.qs[j] as f32) * xb[j];
        }
        acc += d * sum;
    }
    acc
}

fn dot_q4_0_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK4_0;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = unsafe { &*(row.as_ptr().add(b * 18) as *const BlockQ4_0) };
        let d = f16_to_f32(blk.d);
        let xb = &x[b * QK4_0..(b + 1) * QK4_0];
        let mut sum = 0.0f32;
        for j in 0..16 {
            let byte = blk.qs[j];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = ((byte >> 4) as i32 - 8) as f32;
            sum += q0 * xb[j] + q1 * xb[j + 16];
        }
        acc += d * sum;
    }
    acc
}
