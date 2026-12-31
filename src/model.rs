use std::sync::{Arc, Mutex};

use crate::backend::cuda::{CudaContext, GpuBuffer};
use crate::backend::Backend;
use crate::gguf::{GgufError, GgufFile, TensorInfo};
use crate::quant::{
    bf16_to_f32, dequantize_row_q4_0, dequantize_row_q4_k, dequantize_row_q6_k, dequantize_row_q8_0,
    f16_to_f32, f32_to_f16, GgmlType,
};

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub embed_scale: f32,
    pub rmsnorm_unit_offset: bool,
    pub use_gelu_mlp: bool,
    pub final_logit_softcap: Option<f32>,
}

pub enum QkvProj<'a> {
    Separate {
        wq: TensorView<'a>,
        wk: TensorView<'a>,
        wv: TensorView<'a>,
    },
    Fused(TensorView<'a>),
}

pub struct LayerWeights<'a> {
    pub attn_norm: &'a [u8],
    pub attn_norm_ty: GgmlType,
    pub qkv: QkvProj<'a>,
    pub attn_gate: Option<TensorView<'a>>,
    pub wo: TensorView<'a>,
    pub bq: Option<TensorView<'a>>,
    pub bk: Option<TensorView<'a>>,
    pub bv: Option<TensorView<'a>>,
    pub ffn_norm: &'a [u8],
    pub ffn_norm_ty: GgmlType,
    pub q_norm: Option<(&'a [u8], GgmlType)>,
    pub k_norm: Option<(&'a [u8], GgmlType)>,
    pub attn_post_norm: Option<(&'a [u8], GgmlType)>,
    pub ffn_post_norm: Option<(&'a [u8], GgmlType)>,
    pub w_gate: TensorView<'a>,
    pub w_up: TensorView<'a>,
    pub w_down: TensorView<'a>,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub sliding_window: Option<usize>,
    pub on_gpu: bool,
}

#[derive(Clone)]
pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub gpu: Option<Arc<GpuBuffer>>,
}

impl<'a> TensorView<'a> {
    fn upload_to_gpu(&mut self) -> bool {
        if let Some(buf) = GpuBuffer::from_host(self.data) {
            self.gpu = Some(Arc::new(buf));
            true
        } else {
            false
        }
    }

    fn clear_gpu(&mut self) {
        self.gpu = None;
    }
}

pub struct KvCache {
    pub k: Vec<Vec<u16>>,
    pub v: Vec<Vec<u16>>,
    pub max_seq: usize,
    pub kv_dim: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, max_seq: usize, kv_dim: usize) -> Self {
        Self {
            k: (0..n_layers).map(|_| vec![0u16; max_seq * kv_dim]).collect(),
            v: (0..n_layers).map(|_| vec![0u16; max_seq * kv_dim]).collect(),
            max_seq,
            kv_dim,
        }
    }
}

pub struct GpuLayerNorms {
    pub attn_norm: GpuBuffer,
    pub ffn_norm: GpuBuffer,
    pub bq: Option<GpuBuffer>,
    pub bk: Option<GpuBuffer>,
    pub bv: Option<GpuBuffer>,
}

pub struct GpuWorkspace {
    pub layer_norms: Vec<GpuLayerNorms>,
    pub output_norm: GpuBuffer,
    pub k_cache: Vec<GpuBuffer>,
    pub v_cache: Vec<GpuBuffer>,
    pub d_x: GpuBuffer,
    pub d_xb: GpuBuffer,
    pub d_qkv: GpuBuffer,
    pub d_q: GpuBuffer,
    pub d_k: GpuBuffer,
    pub d_v: GpuBuffer,
    pub d_head_gates: GpuBuffer,
    pub d_attn_out: GpuBuffer,
    pub d_proj: GpuBuffer,
    pub d_gate: GpuBuffer,
    pub d_up: GpuBuffer,
    pub d_logits: GpuBuffer,
}

pub struct Transformer<'a> {
    pub cfg: ModelConfig,
    pub token_embd: TensorView<'a>,
    pub output_norm: &'a [u8],
    pub output_norm_ty: GgmlType,
    pub output: TensorView<'a>,
    pub layers: Vec<LayerWeights<'a>>,
    pub cuda: Option<CudaContext>,
    pub gpu_layers_loaded: usize,
    pub gpu_ws: Option<Mutex<GpuWorkspace>>,
}

impl<'a> Transformer<'a> {
    pub fn from_gguf(gguf: &'a GgufFile, n_ctx_override: Option<usize>, n_gpu_layers: usize) -> Result<Self, GgufError> {
        let arch = gguf.arch().to_string();
        let get_u = |suffix: &str| -> Result<usize, GgufError> {
            let key = format!("{arch}.{suffix}");
            gguf.metadata
                .get(&key)
                .and_then(|v| v.as_usize())
                .ok_or_else(|| GgufError(format!("missing metadata key {key}")))
        };

        let n_layers = get_u("block_count")?;
        let n_embd = get_u("embedding_length")?;
        let n_ff = get_u("feed_forward_length")?;
        let n_head = get_u("attention.head_count")?;
        let n_head_kv = gguf
            .metadata
            .get(&format!("{arch}.attention.head_count_kv"))
            .and_then(|v| v.as_usize())
            .unwrap_or(n_head);
        let head_dim = gguf
            .metadata
            .get(&format!("{arch}.attention.key_length"))
            .and_then(|v| v.as_usize())
            .unwrap_or(n_embd / n_head);
        let n_ctx_train = gguf
            .metadata
            .get(&format!("{arch}.context_length"))
            .and_then(|v| v.as_usize())
            .unwrap_or(2048);
        let n_ctx = n_ctx_override.unwrap_or(n_ctx_train.min(8192));
        let rms_eps = gguf
            .metadata
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let rope_freq_base = gguf
            .metadata
            .get(&format!("{arch}.rope.freq_base"))
            .and_then(|v| v.as_f32())
            .unwrap_or(10000.0);
        let rope_dim = gguf
            .metadata
            .get(&format!("{arch}.rope.dimension_count"))
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim);
        let rope_freq_base_swa = gguf
            .metadata
            .get(&format!("{arch}.rope.freq_base_swa"))
            .and_then(|v| v.as_f32())
            .unwrap_or(rope_freq_base);
        let rope_dim_swa = gguf
            .metadata
            .get(&format!("{arch}.rope.dimension_count_swa"))
            .and_then(|v| v.as_usize())
            .unwrap_or(rope_dim);
        let swa_window = gguf
            .metadata
            .get(&format!("{arch}.attention.sliding_window"))
            .and_then(|v| v.as_usize())
            .filter(|&w| w > 0);
        let swa_pattern = gguf
            .metadata
            .get(&format!("{arch}.attention.sliding_window_pattern"))
            .and_then(|v| v.as_array());

        let token_embd = tensor_view(gguf, "token_embd.weight")?;
        let n_vocab = token_embd.rows;
        let output_norm_info = tensor_info(gguf, "output_norm.weight")?;
        let output_norm = gguf.tensor_bytes(output_norm_info)?;
        let output = tensor_view(gguf, "output.weight").unwrap_or_else(|_| token_embd.clone());

        let cuda = if n_gpu_layers > 0 { CudaContext::new() } else { None };
        let mut gpu_layers_loaded = 0usize;
        let mut vram_full = false;
        let mut output = output;
        if cuda.is_some() && n_gpu_layers >= n_layers {
            if !output.upload_to_gpu() {
                output.clear_gpu();
            }
        }

        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let attn_norm_info = tensor_info(gguf, &format!("blk.{i}.attn_norm.weight"))?;
            let ffn_norm_info = tensor_info(gguf, &format!("blk.{i}.ffn_norm.weight"))?;
            let mut qkv = if let Ok(fused) = tensor_view(gguf, &format!("blk.{i}.attn_qkv.weight")) {
                QkvProj::Fused(fused)
            } else {
                QkvProj::Separate {
                    wq: tensor_view(gguf, &format!("blk.{i}.attn_q.weight"))?,
                    wk: tensor_view(gguf, &format!("blk.{i}.attn_k.weight"))?,
                    wv: tensor_view(gguf, &format!("blk.{i}.attn_v.weight"))?,
                }
            };
            let mut attn_gate = tensor_view(gguf, &format!("blk.{i}.attn_gate.weight")).ok();
            let mut wo = tensor_view(gguf, &format!("blk.{i}.attn_output.weight"))?;
            let (mut w_gate, mut w_up) =
                if let Ok(g) = tensor_view(gguf, &format!("blk.{i}.ffn_gate.weight")) {
                    (g, tensor_view(gguf, &format!("blk.{i}.ffn_up.weight"))?)
                } else {
                    // Phi-3/Phi-4 style fused gate+up projection in ffn_up.weight
                    let fused_up = tensor_view(gguf, &format!("blk.{i}.ffn_up.weight"))?;
                    if fused_up.rows == n_ff * 2 {
                        let half_rows = n_ff;
                        let rb = fused_up.ty.row_bytes(fused_up.cols).map_err(GgufError)?;
                        let mid = half_rows * rb;
                        (
                            TensorView {
                                data: &fused_up.data[..mid],
                                ty: fused_up.ty,
                                rows: half_rows,
                                cols: fused_up.cols,
                                gpu: None,
                            },
                            TensorView {
                                data: &fused_up.data[mid..],
                                ty: fused_up.ty,
                                rows: half_rows,
                                cols: fused_up.cols,
                                gpu: None,
                            },
                        )
                    } else {
                        return Err(GgufError(format!("missing tensor blk.{i}.ffn_gate.weight")));
                    }
                };
            let mut w_down = tensor_view(gguf, &format!("blk.{i}.ffn_down.weight"))?;

            let mut on_gpu = false;
            if cuda.is_some() && i < n_gpu_layers && !vram_full {
                let qkv_ok = match &mut qkv {
                    QkvProj::Fused(w) => w.upload_to_gpu(),
                    QkvProj::Separate { wq, wk, wv } => {
                        wq.upload_to_gpu() && wk.upload_to_gpu() && wv.upload_to_gpu()
                    }
                };
                let gate_ok = attn_gate.as_mut().map_or(true, |g| g.upload_to_gpu());
                let ok = qkv_ok
                    && gate_ok
                    && wo.upload_to_gpu()
                    && w_gate.upload_to_gpu()
                    && w_up.upload_to_gpu()
                    && w_down.upload_to_gpu();
                if ok {
                    on_gpu = true;
                    gpu_layers_loaded += 1;
                } else {
                    vram_full = true;
                    match &mut qkv {
                        QkvProj::Fused(w) => w.clear_gpu(),
                        QkvProj::Separate { wq, wk, wv } => {
                            wq.clear_gpu();
                            wk.clear_gpu();
                            wv.clear_gpu();
                        }
                    }
                    if let Some(g) = &mut attn_gate {
                        g.clear_gpu();
                    }
                    wo.clear_gpu();
                    w_gate.clear_gpu();
                    w_up.clear_gpu();
                    w_down.clear_gpu();
                }
            }

            let is_swa = swa_pattern
                .and_then(|arr| arr.get(i))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            let opt_norm = |suffix: &str| -> Option<(&'a [u8], GgmlType)> {
                let info = gguf.tensors.get(&format!("blk.{i}.{suffix}"))?;
                let bytes = gguf.tensor_bytes(info).ok()?;
                Some((bytes, info.ggml_type))
            };

            layers.push(LayerWeights {
                attn_norm: gguf.tensor_bytes(attn_norm_info)?,
                attn_norm_ty: attn_norm_info.ggml_type,
                qkv,
                attn_gate,
                wo,
                bq: tensor_view(gguf, &format!("blk.{i}.attn_q.bias")).ok(),
                bk: tensor_view(gguf, &format!("blk.{i}.attn_k.bias")).ok(),
                bv: tensor_view(gguf, &format!("blk.{i}.attn_v.bias")).ok(),
                ffn_norm: gguf.tensor_bytes(ffn_norm_info)?,
                ffn_norm_ty: ffn_norm_info.ggml_type,
                q_norm: opt_norm("attn_q_norm.weight"),
                k_norm: opt_norm("attn_k_norm.weight"),
                attn_post_norm: opt_norm("post_attention_norm.weight").or_else(|| opt_norm("attn_post_norm.weight")),
                ffn_post_norm: opt_norm("post_ffw_norm.weight").or_else(|| opt_norm("ffn_post_norm.weight")),
                w_gate,
                w_up,
                w_down,
                rope_dim: if is_swa { rope_dim_swa } else { rope_dim },
                rope_freq_base: if is_swa { rope_freq_base_swa } else { rope_freq_base },
                sliding_window: if is_swa { swa_window } else { None },
                on_gpu,
            });
        }

        let is_gemma = arch.starts_with("gemma");
        let embed_scale = if is_gemma { (n_embd as f32).sqrt() } else { 1.0 };
        let use_gelu_mlp = arch == "spark2_5" || is_gemma;
        let final_logit_softcap = gguf
            .metadata
            .get(&format!("{arch}.final_logit_softcapping"))
            .and_then(|v| v.as_f32())
            .filter(|&c| c > 0.0);

        let cfg = ModelConfig {
            arch,
            n_layers,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            n_ctx,
            rms_eps,
            rope_freq_base,
            embed_scale,
            rmsnorm_unit_offset: is_gemma,
            use_gelu_mlp,
            final_logit_softcap,
        };

        let gpu_ws = if cuda.is_some()
            && gpu_layers_loaded == n_layers
            && output.gpu.is_some()
            && cfg.n_ctx <= 12000
            && !cfg.rmsnorm_unit_offset
            && cfg.final_logit_softcap.is_none()
            && matches!(cfg.arch.as_str(), "llama" | "qwen2" | "spark2_5")
            && layers.iter().all(|l| {
                l.on_gpu
                    && l.q_norm.is_none()
                    && l.k_norm.is_none()
                    && l.attn_post_norm.is_none()
                    && l.ffn_post_norm.is_none()
            }) {
            build_gpu_workspace(&cfg, &layers, output_norm, output_norm_info.ggml_type).map(Mutex::new)
        } else {
            None
        };

        Ok(Self {
            cfg,
            token_embd,
            output_norm,
            output_norm_ty: output_norm_info.ggml_type,
            output,
            layers,
            cuda,
            gpu_layers_loaded,
            gpu_ws,
        })
    }

    pub fn uses_gpu_workspace(&self) -> bool {
        self.gpu_ws.is_some()
    }

    pub fn forward_token(&self, backend: &dyn Backend, kv: &mut KvCache, token: u32, pos: usize) -> Vec<f32> {
        self.forward_token_with_logits(backend, kv, token, pos, true)
    }

    pub fn forward_token_with_logits(
        &self,
        backend: &dyn Backend,
        kv: &mut KvCache,
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Vec<f32> {
        if pos >= self.cfg.n_ctx {
            return Vec::new();
        }
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;

        let mut x = vec![0.0f32; d];
        embed_row(&self.token_embd, token as usize, &mut x);
        if self.cfg.embed_scale != 1.0 {
            for v in &mut x {
                *v *= self.cfg.embed_scale;
            }
        }

        if let (Some(cuda), Some(ws_mutex)) = (&self.cuda, &self.gpu_ws) {
            let ws = ws_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(logits) = self.forward_token_gpu(cuda, &ws, &x, pos, need_logits) {
                return logits;
            }
        }

        let mut xb = vec![0.0f32; d];
        let mut qkv_buf = vec![0.0f32; q_dim + 2 * kv_dim];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut head_gates = vec![0.0f32; self.cfg.n_head];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; d];
        let mut gate = vec![0.0f32; self.cfg.n_ff];
        let mut up = vec![0.0f32; self.cfg.n_ff];
        let mut norm_w = vec![0.0f32; d];

        let cuda_ref = self.cuda.as_ref();
        let unit_off = self.cfg.rmsnorm_unit_offset;
        for (l, layer) in self.layers.iter().enumerate() {
            read_norm_slice(layer.attn_norm, layer.attn_norm_ty, &mut norm_w, unit_off);
            backend.rmsnorm(&x, &norm_w, self.cfg.rms_eps, &mut xb);

            match &layer.qkv {
                QkvProj::Separate { wq, wk, wv } => {
                    matvec_dispatch(cuda_ref, backend, wq, &xb, &mut q);
                    matvec_dispatch(cuda_ref, backend, wk, &xb, &mut k);
                    matvec_dispatch(cuda_ref, backend, wv, &xb, &mut v);
                }
                QkvProj::Fused(wqkv) => {
                    matvec_dispatch(cuda_ref, backend, wqkv, &xb, &mut qkv_buf);
                    q.copy_from_slice(&qkv_buf[..q_dim]);
                    k.copy_from_slice(&qkv_buf[q_dim..q_dim + kv_dim]);
                    v.copy_from_slice(&qkv_buf[q_dim + kv_dim..]);
                }
            }

            if let Some(bq) = &layer.bq {
                add_bias(bq, &mut q);
            }
            if let Some(bk) = &layer.bk {
                add_bias(bk, &mut k);
            }
            if let Some(bv) = &layer.bv {
                add_bias(bv, &mut v);
            }
            if let Some((qn, qn_ty)) = layer.q_norm {
                apply_head_rmsnorm(backend, &mut q, self.cfg.n_head, self.cfg.head_dim, qn, qn_ty, self.cfg.rms_eps, unit_off);
            }
            if let Some((kn, kn_ty)) = layer.k_norm {
                apply_head_rmsnorm(backend, &mut k, self.cfg.n_head_kv, self.cfg.head_dim, kn, kn_ty, self.cfg.rms_eps, unit_off);
            }

            let neox = self.cfg.arch != "llama";
            backend.rope(&mut q, self.cfg.n_head, self.cfg.head_dim, layer.rope_dim, pos, layer.rope_freq_base, neox);
            backend.rope(&mut k, self.cfg.n_head_kv, self.cfg.head_dim, layer.rope_dim, pos, layer.rope_freq_base, neox);

            let kv_offset = pos * kv_dim;
            for j in 0..kv_dim {
                kv.k[l][kv_offset + j] = f32_to_f16(k[j]);
                kv.v[l][kv_offset + j] = f32_to_f16(v[j]);
            }

            backend.gqa_attention(
                &q,
                &kv.k[l][..(pos + 1) * kv_dim],
                &kv.v[l][..(pos + 1) * kv_dim],
                pos + 1,
                self.cfg.n_head,
                self.cfg.n_head_kv,
                self.cfg.head_dim,
                layer.sliding_window,
                &mut attn_out,
            );

            if let Some(attn_gate) = &layer.attn_gate {
                matvec_dispatch(cuda_ref, backend, attn_gate, &xb, &mut head_gates);
                for (h, &g_raw) in head_gates.iter().enumerate() {
                    let g = 1.0 / (1.0 + (-g_raw).exp());
                    let head_slice = &mut attn_out[h * self.cfg.head_dim..(h + 1) * self.cfg.head_dim];
                    for v in head_slice {
                        *v *= g;
                    }
                }
            }

            matvec_dispatch(cuda_ref, backend, &layer.wo, &attn_out, &mut proj);
            if let Some((pn, pn_ty)) = layer.attn_post_norm {
                read_norm_slice(pn, pn_ty, &mut norm_w, unit_off);
                let mut tmp_proj = vec![0.0f32; d];
                backend.rmsnorm(&proj, &norm_w, self.cfg.rms_eps, &mut tmp_proj);
                proj = tmp_proj;
            }
            backend.add_inplace(&mut x, &proj);

            read_norm_slice(layer.ffn_norm, layer.ffn_norm_ty, &mut norm_w, unit_off);
            backend.rmsnorm(&x, &norm_w, self.cfg.rms_eps, &mut xb);

            matvec_dispatch(cuda_ref, backend, &layer.w_gate, &xb, &mut gate);
            matvec_dispatch(cuda_ref, backend, &layer.w_up, &xb, &mut up);
            if self.cfg.use_gelu_mlp {
                backend.gelu_mul_inplace(&mut gate, &up);
            } else {
                backend.silu_mul_inplace(&mut gate, &up);
            }
            matvec_dispatch(cuda_ref, backend, &layer.w_down, &gate, &mut proj);
            if let Some((pn, pn_ty)) = layer.ffn_post_norm {
                read_norm_slice(pn, pn_ty, &mut norm_w, unit_off);
                let mut tmp_proj = vec![0.0f32; d];
                backend.rmsnorm(&proj, &norm_w, self.cfg.rms_eps, &mut tmp_proj);
                proj = tmp_proj;
            }
            backend.add_inplace(&mut x, &proj);
        }

        if !need_logits {
            return Vec::new();
        }
        read_norm_slice(self.output_norm, self.output_norm_ty, &mut norm_w, unit_off);
        backend.rmsnorm(&x, &norm_w, self.cfg.rms_eps, &mut xb);

        let mut logits = vec![0.0f32; self.cfg.n_vocab];
        matvec_dispatch(cuda_ref, backend, &self.output, &xb, &mut logits);
        if let Some(cap) = self.cfg.final_logit_softcap {
            for l in &mut logits {
                *l = (*l / cap).tanh() * cap;
            }
        }
        logits
    }

    fn forward_token_gpu(
        &self,
        cuda: &CudaContext,
        ws: &GpuWorkspace,
        x_host: &[f32],
        pos: usize,
        need_logits: bool,
    ) -> Option<Vec<f32>> {
        if !ws.d_x.upload_f32(x_host) {
            return None;
        }
        if pos >= self.cfg.n_ctx {
            return Some(Vec::new());
        }
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let eps = self.cfg.rms_eps;

        let neox = self.cfg.arch != "llama";
        for (l, layer) in self.layers.iter().enumerate() {
            let norms = &ws.layer_norms[l];
            cuda.rmsnorm_gpu(&ws.d_x, &norms.attn_norm, &ws.d_xb, d, eps);

            match &layer.qkv {
                QkvProj::Separate { wq, wk, wv } => {
                    cuda.matvec_gpu(wq.gpu.as_ref()?, wq.ty, wq.rows, wq.cols, &ws.d_xb, &ws.d_q);
                    cuda.matvec_gpu(wk.gpu.as_ref()?, wk.ty, wk.rows, wk.cols, &ws.d_xb, &ws.d_k);
                    cuda.matvec_gpu(wv.gpu.as_ref()?, wv.ty, wv.rows, wv.cols, &ws.d_xb, &ws.d_v);
                }
                QkvProj::Fused(wqkv) => {
                    cuda.matvec_gpu(wqkv.gpu.as_ref()?, wqkv.ty, wqkv.rows, wqkv.cols, &ws.d_xb, &ws.d_qkv);
                    cuda.split_qkv_gpu(&ws.d_qkv, &ws.d_q, &ws.d_k, &ws.d_v, q_dim, kv_dim);
                }
            }

            if let Some(bq) = &norms.bq {
                cuda.add_residual_gpu(&ws.d_q, bq, q_dim);
            }
            if let Some(bk) = &norms.bk {
                cuda.add_residual_gpu(&ws.d_k, bk, kv_dim);
            }
            if let Some(bv) = &norms.bv {
                cuda.add_residual_gpu(&ws.d_v, bv, kv_dim);
            }

            cuda.rope_gpu(&ws.d_q, self.cfg.n_head, self.cfg.head_dim, layer.rope_dim, pos, layer.rope_freq_base, neox);
            cuda.rope_gpu(&ws.d_k, self.cfg.n_head_kv, self.cfg.head_dim, layer.rope_dim, pos, layer.rope_freq_base, neox);
            cuda.kv_update_gpu(&ws.k_cache[l], &ws.v_cache[l], &ws.d_k, &ws.d_v, pos, kv_dim);
            cuda.flash_decode_gqa_gpu(
                &ws.d_q,
                &ws.k_cache[l],
                &ws.v_cache[l],
                &ws.d_attn_out,
                pos + 1,
                self.cfg.n_head,
                self.cfg.n_head_kv,
                self.cfg.head_dim,
                layer.sliding_window.unwrap_or(0),
            );

            if let Some(attn_gate) = &layer.attn_gate {
                cuda.matvec_gpu(
                    attn_gate.gpu.as_ref()?,
                    attn_gate.ty,
                    attn_gate.rows,
                    attn_gate.cols,
                    &ws.d_xb,
                    &ws.d_head_gates,
                );
                cuda.attn_gate_sigmoid_gpu(&ws.d_attn_out, &ws.d_head_gates, self.cfg.n_head, self.cfg.head_dim);
            }

            cuda.matvec_gpu(
                layer.wo.gpu.as_ref()?,
                layer.wo.ty,
                layer.wo.rows,
                layer.wo.cols,
                &ws.d_attn_out,
                &ws.d_proj,
            );
            cuda.add_residual_gpu(&ws.d_x, &ws.d_proj, d);

            cuda.rmsnorm_gpu(&ws.d_x, &norms.ffn_norm, &ws.d_xb, d, eps);
            cuda.matvec_gpu(
                layer.w_gate.gpu.as_ref()?,
                layer.w_gate.ty,
                layer.w_gate.rows,
                layer.w_gate.cols,
                &ws.d_xb,
                &ws.d_gate,
            );
            cuda.matvec_gpu(
                layer.w_up.gpu.as_ref()?,
                layer.w_up.ty,
                layer.w_up.rows,
                layer.w_up.cols,
                &ws.d_xb,
                &ws.d_up,
            );
            if self.cfg.use_gelu_mlp {
                cuda.gelu_mul_gpu(&ws.d_gate, &ws.d_up, self.cfg.n_ff);
            } else {
                cuda.silu_mul_gpu(&ws.d_gate, &ws.d_up, self.cfg.n_ff);
            }
            cuda.matvec_gpu(
                layer.w_down.gpu.as_ref()?,
                layer.w_down.ty,
                layer.w_down.rows,
                layer.w_down.cols,
                &ws.d_gate,
                &ws.d_proj,
            );
            cuda.add_residual_gpu(&ws.d_x, &ws.d_proj, d);
        }

        if !need_logits {
            let _ = q_dim;
            return Some(Vec::new());
        }

        cuda.rmsnorm_gpu(&ws.d_x, &ws.output_norm, &ws.d_xb, d, eps);
        cuda.matvec_gpu(
            self.output.gpu.as_ref()?,
            self.output.ty,
            self.output.rows,
            self.output.cols,
            &ws.d_xb,
            &ws.d_logits,
        );

        let mut logits = vec![0.0f32; self.cfg.n_vocab];
        if !ws.d_logits.download_f32(&mut logits) {
            return None;
        }
        let _ = q_dim;
        Some(logits)
    }
}

fn build_gpu_workspace(
    cfg: &ModelConfig,
    layers: &[LayerWeights<'_>],
    output_norm: &[u8],
    output_norm_ty: GgmlType,
) -> Option<GpuWorkspace> {
    let d = cfg.n_embd;
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let mut tmp = vec![0.0f32; d];

    let mut layer_norms = Vec::with_capacity(layers.len());
    let mut k_cache = Vec::with_capacity(layers.len());
    let mut v_cache = Vec::with_capacity(layers.len());
    let kv_bytes = cfg.n_ctx * kv_dim * 2;

    for layer in layers {
        read_f32_slice(layer.attn_norm, layer.attn_norm_ty, &mut tmp);
        let attn_norm = GpuBuffer::from_f32(&tmp)?;
        read_f32_slice(layer.ffn_norm, layer.ffn_norm_ty, &mut tmp);
        let ffn_norm = GpuBuffer::from_f32(&tmp)?;
        let upload_bias = |b: &Option<TensorView<'_>>, len: usize| -> Option<GpuBuffer> {
            let tv = b.as_ref()?;
            let mut buf = vec![0.0f32; len];
            read_f32_slice(tv.data, tv.ty, &mut buf);
            GpuBuffer::from_f32(&buf)
        };
        let bq = if layer.bq.is_some() { Some(upload_bias(&layer.bq, q_dim)?) } else { None };
        let bk = if layer.bk.is_some() { Some(upload_bias(&layer.bk, kv_dim)?) } else { None };
        let bv = if layer.bv.is_some() { Some(upload_bias(&layer.bv, kv_dim)?) } else { None };
        layer_norms.push(GpuLayerNorms {
            attn_norm,
            ffn_norm,
            bq,
            bk,
            bv,
        });
        k_cache.push(GpuBuffer::zeros(kv_bytes)?);
        v_cache.push(GpuBuffer::zeros(kv_bytes)?);
    }

    read_f32_slice(output_norm, output_norm_ty, &mut tmp);
    let output_norm_gpu = GpuBuffer::from_f32(&tmp)?;

    Some(GpuWorkspace {
        layer_norms,
        output_norm: output_norm_gpu,
        k_cache,
        v_cache,
        d_x: GpuBuffer::zeros(d * 4)?,
        d_xb: GpuBuffer::zeros(d * 4)?,
        d_qkv: GpuBuffer::zeros((q_dim + 2 * kv_dim) * 4)?,
        d_q: GpuBuffer::zeros(q_dim * 4)?,
        d_k: GpuBuffer::zeros(kv_dim * 4)?,
        d_v: GpuBuffer::zeros(kv_dim * 4)?,
        d_head_gates: GpuBuffer::zeros(cfg.n_head * 4)?,
        d_attn_out: GpuBuffer::zeros(q_dim * 4)?,
        d_proj: GpuBuffer::zeros(d * 4)?,
        d_gate: GpuBuffer::zeros(cfg.n_ff * 4)?,
        d_up: GpuBuffer::zeros(cfg.n_ff * 4)?,
        d_logits: GpuBuffer::zeros(cfg.n_vocab * 4)?,
    })
}

fn matvec_dispatch(
    cuda: Option<&CudaContext>,
    backend: &dyn Backend,
    w: &TensorView<'_>,
    x: &[f32],
    y: &mut [f32],
) {
    if let (Some(ctx), Some(gpu_buf)) = (cuda, w.gpu.as_ref()) {
        if ctx.matvec(gpu_buf, w.ty, w.rows, w.cols, x, y) {
            return;
        }
    }
    backend.matvec(w, x, y);
}

fn tensor_info<'a>(gguf: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, GgufError> {
    gguf.tensors
        .get(name)
        .ok_or_else(|| GgufError(format!("missing tensor {name}")))
}

fn tensor_view<'a>(gguf: &'a GgufFile, name: &str) -> Result<TensorView<'a>, GgufError> {
    let info = tensor_info(gguf, name)?;
    let data = gguf.tensor_bytes(info)?;
    let cols = info.dims.first().copied().unwrap_or(1);
    let rows = info.dims.get(1).copied().unwrap_or(1);
    Ok(TensorView {
        data,
        ty: info.ggml_type,
        rows,
        cols,
        gpu: None,
    })
}

fn embed_row(emb: &TensorView<'_>, row: usize, dst: &mut [f32]) {
    let Ok(row_bytes) = emb.ty.row_bytes(emb.cols) else {
        return;
    };
    let Some(start) = row.checked_mul(row_bytes) else {
        return;
    };
    let Some(end) = start.checked_add(row_bytes) else {
        return;
    };
    let Some(slice) = emb.data.get(start..end) else {
        return;
    };
    read_f32_slice(slice, emb.ty, dst);
}

fn add_bias(bias: &TensorView<'_>, dst: &mut [f32]) {
    let mut tmp = vec![0.0f32; dst.len()];
    read_f32_slice(bias.data, bias.ty, &mut tmp);
    for (d, b) in dst.iter_mut().zip(tmp.iter()) {
        *d += *b;
    }
}

fn read_norm_slice(src: &[u8], ty: GgmlType, dst: &mut [f32], unit_offset: bool) {
    read_f32_slice(src, ty, dst);
    if unit_offset {
        for v in dst.iter_mut() {
            *v += 1.0;
        }
    }
}

fn apply_head_rmsnorm(
    backend: &dyn Backend,
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    w_bytes: &[u8],
    w_ty: GgmlType,
    eps: f32,
    unit_offset: bool,
) {
    let mut w = vec![0.0f32; head_dim];
    read_norm_slice(w_bytes, w_ty, &mut w, unit_offset);
    let mut out = vec![0.0f32; head_dim];
    for h in 0..n_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        backend.rmsnorm(slice, &w, eps, &mut out);
        slice.copy_from_slice(&out);
    }
}

fn read_f32_slice(src: &[u8], ty: GgmlType, dst: &mut [f32]) {
    match ty {
        GgmlType::F32 => {
            for (i, d) in dst.iter_mut().enumerate() {
                if let Some(b) = src.get(i * 4..(i + 1) * 4) {
                    *d = f32::from_le_bytes(b.try_into().unwrap());
                }
            }
        }
        GgmlType::F16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                if let Some(b) = src.get(i * 2..(i + 1) * 2) {
                    *d = f16_to_f32(u16::from_le_bytes(b.try_into().unwrap()));
                }
            }
        }
        GgmlType::BF16 => {
            for (i, d) in dst.iter_mut().enumerate() {
                if let Some(b) = src.get(i * 2..(i + 1) * 2) {
                    *d = bf16_to_f32(u16::from_le_bytes(b.try_into().unwrap()));
                }
            }
        }
        GgmlType::Q4_0 => dequantize_row_q4_0(src, dst),
        GgmlType::Q8_0 => dequantize_row_q8_0(src, dst),
        GgmlType::Q4K => dequantize_row_q4_k(src, dst),
        GgmlType::Q6K => dequantize_row_q6_k(src, dst),
    }
}
