#[cfg(has_cuda)]
use std::ffi::c_void;

/// Raw FFI declarations matching cuda/kernels.cu.
/// Enabled automatically by build.rs when nvcc/CUDA_PATH is detected.
#[cfg(has_cuda)]
extern "C" {
    pub fn cuda_rmsnorm_f32(x: *const f32, w: *const f32, out: *mut f32, n: i32, eps: f32, stream: *mut c_void);
    pub fn cuda_rope_f32(vec: *mut f32, n_heads: i32, head_dim: i32, pos: i32, freq_base: f32, stream: *mut c_void);
    pub fn cuda_matvec_q4_0_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_q8_0_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_f16_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_silu_mul_f32(gate: *mut f32, up: *const f32, n: i32, stream: *mut c_void);
    pub fn cuda_add_residual_f32(dst: *mut f32, src: *const f32, n: i32, stream: *mut c_void);
    pub fn cuda_kv_cache_update_f16(
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        k: *const f32,
        v: *const f32,
        pos: i32,
        kv_dim: i32,
        stream: *mut c_void,
    );
    pub fn cuda_flash_decode_gqa_f32(
        q: *const f32,
        k_cache: *const c_void,
        v_cache: *const c_void,
        out: *mut f32,
        seq_len: i32,
        n_head: i32,
        n_head_kv: i32,
        head_dim: i32,
        stream: *mut c_void,
    );
}

pub fn is_cuda_compiled() -> bool {
    cfg!(has_cuda)
}
