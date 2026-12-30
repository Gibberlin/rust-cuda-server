use crate::backend::Backend;
use crate::model::TensorView;
use crate::quant::{bf16_to_f32, f16_to_f32, get_scale_min_k4, BlockQ4_0, BlockQ8_0, GgmlType, QK4_0, QK8_0, QK_K};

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

    fn rope(
        &self,
        vec: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
        neox: bool,
    ) {
        let rot_dim = rope_dim.min(head_dim);
        let half = rot_dim / 2;
        for h in 0..n_heads {
            let head = &mut vec[h * head_dim..(h + 1) * head_dim];
            for pair in 0..half {
                let freq = freq_base.powf(-((2 * pair) as f32) / rot_dim as f32);
                let angle = (pos as f32) * freq;
                let (s, c) = angle.sin_cos();
                let (i0, i1) = if neox {
                    (pair, pair + half)
                } else {
                    (pair * 2, pair * 2 + 1)
                };
                let x0 = head[i0];
                let x1 = head[i1];
                head[i0] = x0 * c - x1 * s;
                head[i1] = x0 * s + x1 * c;
            }
        }
    }

    fn matvec(&self, w: &TensorView<'_>, x: &[f32], y: &mut [f32]) {
        assert_eq!(w.cols, x.len());
        assert_eq!(w.rows, y.len());
        let Ok(row_bytes) = w.ty.row_bytes(w.cols) else {
            return;
        };
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(8);

        if n_threads <= 1 || w.rows < 256 {
            matvec_chunk(w.data, w.ty, w.cols, row_bytes, x, y, self.use_avx2);
            return;
        }

        let chunk_rows = (w.rows + n_threads - 1) / n_threads;
        std::thread::scope(|s| {
            for (tid, y_chunk) in y.chunks_mut(chunk_rows).enumerate() {
                let start_row = tid * chunk_rows;
                let data_start = start_row * row_bytes;
                let data_end = data_start + y_chunk.len() * row_bytes;
                let w_slice = &w.data[data_start..data_end];
                let ty = w.ty;
                let cols = w.cols;
                let use_avx2 = self.use_avx2;
                s.spawn(move || {
                    matvec_chunk(w_slice, ty, cols, row_bytes, x, y_chunk, use_avx2);
                });
            }
        });
    }

    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let silu = *g / (1.0 + (-*g).exp());
            *g = silu * u;
        }
    }

    fn gelu_mul_inplace(&self, gate: &mut [f32], up: &[f32]) {
        const SQRT_2_OVER_PI: f32 = 0.7978845608;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let x = *g;
            let gelu = 0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044715 * x * x * x)).tanh());
            *g = gelu * u;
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
        sliding_window: Option<usize>,
        out: &mut [f32],
    ) {
        let kv_dim = n_head_kv * head_dim;
        let group_size = n_head / n_head_kv;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let start_t = sliding_window.map_or(0, |w| seq_len.saturating_sub(w));
        let win_len = seq_len - start_t;
        let mut scores = vec![0.0f32; win_len];

        for h in 0..n_head {
            let kv_h = h / group_size;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];

            let mut max_score = f32::NEG_INFINITY;
            for (idx, t) in (start_t..seq_len).enumerate() {
                let kh = &k_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * f16_to_f32(kh[d]);
                }
                let s = dot * scale;
                scores[idx] = s;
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
            for (idx, &p) in scores.iter().enumerate() {
                let t = start_t + idx;
                let w = p * inv_sum;
                let vh = &v_cache[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += w * f16_to_f32(vh[d]);
                }
            }
        }
    }
}

fn matvec_chunk(
    data: &[u8],
    ty: GgmlType,
    cols: usize,
    row_bytes: usize,
    x: &[f32],
    y: &mut [f32],
    use_avx2: bool,
) {
    for (r, out) in y.iter_mut().enumerate() {
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        *out = match ty {
            GgmlType::F32 => {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    let f32_row = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const f32, cols) };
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
            GgmlType::Q4K => dot_q4_k_scalar(row, x),
            GgmlType::Q6K => dot_q6_k_scalar(row, x),
        };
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

fn dot_q4_k_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK_K;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 144..(b + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let min = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut is = 0usize;
        for (il, q_chunk) in qs.chunks_exact(32).enumerate() {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * (sc1 as f32);
            let min1 = min * (m1 as f32);
            let d2 = d * (sc2 as f32);
            let min2 = min * (m2 as f32);
            let base = il * 64;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut xsum1 = 0.0f32;
            let mut xsum2 = 0.0f32;
            for l in 0..32 {
                let x1 = xb[base + l];
                let x2 = xb[base + 32 + l];
                sum1 += ((q_chunk[l] & 0x0F) as f32) * x1;
                sum2 += ((q_chunk[l] >> 4) as f32) * x2;
                xsum1 += x1;
                xsum2 += x2;
            }
            acc += d1 * sum1 - min1 * xsum1 + d2 * sum2 - min2 * xsum2;
            is += 2;
        }
    }
    acc
}

fn dot_q6_k_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK_K;
    let mut acc = 0.0f32;
    for b in 0..n_blocks {
        let blk = &row[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let scales = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &scales[half * 8..(half + 1) * 8];
            let xh = &xb[half * 128..(half + 1) * 128];

            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;

                block_sum += ((sc_h[is] as i8) as f32) * (q1 as f32) * xh[l]
                    + ((sc_h[is + 2] as i8) as f32) * (q2 as f32) * xh[l + 32]
                    + ((sc_h[is + 4] as i8) as f32) * (q3 as f32) * xh[l + 64]
                    + ((sc_h[is + 6] as i8) as f32) * (q4 as f32) * xh[l + 96];
            }
        }
        acc += d * block_sum;
    }
    acc
}
