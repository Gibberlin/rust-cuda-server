pub mod cpu_avx2;
pub mod cuda;

use crate::model::TensorView;

pub trait Backend {
    fn name(&self) -> &'static str;
    fn rmsnorm(&self, x: &[f32], w: &[f32], eps: f32, out: &mut [f32]);
    fn rope(
        &self,
        vec: &mut [f32],
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        freq_base: f32,
        neox: bool,
    );
    fn matvec(&self, w: &TensorView<'_>, x: &[f32], y: &mut [f32]);
    fn silu_mul_inplace(&self, gate: &mut [f32], up: &[f32]);
    fn gelu_mul_inplace(&self, gate: &mut [f32], up: &[f32]);
    fn add_inplace(&self, dst: &mut [f32], src: &[f32]);
    #[allow(clippy::too_many_arguments)]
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
    );
}
