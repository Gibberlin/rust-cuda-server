use crate::quant::GgmlType;

#[cfg(has_cuda)]
use std::ffi::{c_char, c_void, CStr};
#[cfg(has_cuda)]
use std::ptr;
#[cfg(has_cuda)]
use std::sync::Mutex;

#[cfg(has_cuda)]
extern "C" {
    pub fn cuda_matvec_q4_0_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_q8_0_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_f16_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_f32_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_bf16_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_q4_k_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_matvec_q6_k_f32(w: *const c_void, x: *const f32, y: *mut f32, rows: i32, cols: i32, stream: *mut c_void);
    pub fn cuda_rmsnorm_f32(x: *const f32, w: *const f32, out: *mut f32, n: i32, eps: f32, stream: *mut c_void);
    pub fn cuda_rope_f32(vec: *mut f32, n_heads: i32, head_dim: i32, rope_dim: i32, pos: i32, freq_base: f32, neox: i32, stream: *mut c_void);
    pub fn cuda_silu_mul_f32(gate: *mut f32, up: *const f32, n: i32, stream: *mut c_void);
    pub fn cuda_gelu_mul_f32(gate: *mut f32, up: *const f32, n: i32, stream: *mut c_void);
    pub fn cuda_attn_gate_sigmoid_f32(attn_out: *mut f32, gates: *const f32, n_head: i32, head_dim: i32, stream: *mut c_void);
    pub fn cuda_add_residual_f32(dst: *mut f32, src: *const f32, n: i32, stream: *mut c_void);
    pub fn cuda_kv_cache_update_f16(k_cache: *mut c_void, v_cache: *mut c_void, k: *const f32, v: *const f32, pos: i32, kv_dim: i32, stream: *mut c_void);
    pub fn cuda_flash_decode_gqa_f32(q: *const f32, k_cache: *const c_void, v_cache: *const c_void, out: *mut f32, seq_len: i32, n_head: i32, n_head_kv: i32, head_dim: i32, sliding_window: i32, stream: *mut c_void);
    pub fn cuda_alloc_and_copy(host_ptr: *const c_void, bytes: usize) -> *mut c_void;
    pub fn cuda_free_ptr(dev_ptr: *mut c_void);
    pub fn cuda_copy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn cuda_copy_d2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn cuda_copy_d2h(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
    pub fn cuda_select_best_device() -> i32;
    pub fn cuda_get_device_info(
        count_out: *mut i32,
        name_buf: *mut c_char,
        name_cap: i32,
        free_bytes_out: *mut usize,
        total_bytes_out: *mut usize,
    ) -> i32;
}

#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub device_count: usize,
    pub name: String,
    pub free_vram_mb: usize,
    pub total_vram_mb: usize,
}

#[cfg(has_cuda)]
pub fn query_cuda_device() -> Option<CudaDeviceInfo> {
    let mut count: i32 = 0;
    let mut name_buf = [0 as c_char; 256];
    let mut free_b: usize = 0;
    let mut total_b: usize = 0;
    let rc = unsafe {
        cuda_get_device_info(
            &mut count,
            name_buf.as_mut_ptr(),
            name_buf.len() as i32,
            &mut free_b,
            &mut total_b,
        )
    };
    if rc != 0 || count <= 0 {
        return None;
    }
    let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Some(CudaDeviceInfo {
        device_count: count as usize,
        name,
        free_vram_mb: free_b / (1024 * 1024),
        total_vram_mb: total_b / (1024 * 1024),
    })
}

#[cfg(not(has_cuda))]
pub fn query_cuda_device() -> Option<CudaDeviceInfo> {
    None
}

pub fn is_cuda_compiled() -> bool {
    cfg!(has_cuda)
}

#[cfg(has_cuda)]
pub struct GpuBuffer {
    ptr: *mut c_void,
}

#[cfg(has_cuda)]
unsafe impl Send for GpuBuffer {}
#[cfg(has_cuda)]
unsafe impl Sync for GpuBuffer {}

#[cfg(has_cuda)]
impl GpuBuffer {
    pub fn from_host(data: &[u8]) -> Option<Self> {
        let ptr = unsafe { cuda_alloc_and_copy(data.as_ptr() as *const c_void, data.len()) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub fn zeros(bytes: usize) -> Option<Self> {
        let ptr = unsafe { cuda_alloc_and_copy(ptr::null(), bytes.max(16)) };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub fn from_f32(data: &[f32]) -> Option<Self> {
        let ptr = unsafe {
            cuda_alloc_and_copy(data.as_ptr() as *const c_void, data.len() * std::mem::size_of::<f32>())
        };
        if ptr.is_null() {
            None
        } else {
            Some(Self { ptr })
        }
    }

    pub fn upload_f32(&self, data: &[f32]) -> bool {
        unsafe {
            cuda_copy_h2d(
                self.ptr,
                data.as_ptr() as *const c_void,
                data.len() * std::mem::size_of::<f32>(),
            ) == 0
        }
    }

    pub fn download_f32(&self, dst: &mut [f32]) -> bool {
        unsafe {
            cuda_copy_d2h(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                dst.len() * std::mem::size_of::<f32>(),
            ) == 0
        }
    }
}

#[cfg(has_cuda)]
impl Drop for GpuBuffer {
    fn drop(&mut self) {
        unsafe { cuda_free_ptr(self.ptr) };
    }
}

#[cfg(has_cuda)]
struct ScratchBuffers {
    d_x: *mut c_void,
    cap_x: usize,
    d_y: *mut c_void,
    cap_y: usize,
}

#[cfg(has_cuda)]
unsafe impl Send for ScratchBuffers {}

#[cfg(has_cuda)]
impl Drop for ScratchBuffers {
    fn drop(&mut self) {
        unsafe {
            cuda_free_ptr(self.d_x);
            cuda_free_ptr(self.d_y);
        }
    }
}

#[cfg(has_cuda)]
pub struct CudaContext {
    scratch: Mutex<ScratchBuffers>,
}

#[cfg(has_cuda)]
impl CudaContext {
    pub fn new() -> Option<Self> {
        if unsafe { cuda_select_best_device() } < 0 {
            return None;
        }
        let probe = unsafe { cuda_alloc_and_copy(ptr::null(), 256) };
        if probe.is_null() {
            return None;
        }
        unsafe { cuda_free_ptr(probe) };
        Some(Self {
            scratch: Mutex::new(ScratchBuffers {
                d_x: ptr::null_mut(),
                cap_x: 0,
                d_y: ptr::null_mut(),
                cap_y: 0,
            }),
        })
    }

    pub fn matvec(
        &self,
        w: &GpuBuffer,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &[f32],
        y: &mut [f32],
    ) -> bool {
        let mut s = self.scratch.lock().unwrap();
        let x_bytes = x.len() * 4;
        let y_bytes = y.len() * 4;

        if x_bytes > s.cap_x {
            unsafe { cuda_free_ptr(s.d_x) };
            s.d_x = unsafe { cuda_alloc_and_copy(ptr::null(), x_bytes) };
            if s.d_x.is_null() {
                s.cap_x = 0;
                return false;
            }
            s.cap_x = x_bytes;
        }
        if y_bytes > s.cap_y {
            unsafe { cuda_free_ptr(s.d_y) };
            s.d_y = unsafe { cuda_alloc_and_copy(ptr::null(), y_bytes) };
            if s.d_y.is_null() {
                s.cap_y = 0;
                return false;
            }
            s.cap_y = y_bytes;
        }

        if unsafe { cuda_copy_h2d(s.d_x, x.as_ptr() as *const c_void, x_bytes) } != 0 {
            return false;
        }

        let dx = s.d_x as *const f32;
        let dy = s.d_y as *mut f32;
        let r = rows as i32;
        let c = cols as i32;
        unsafe {
            match ty {
                GgmlType::F32 => cuda_matvec_f32_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::F16 => cuda_matvec_f16_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::BF16 => cuda_matvec_bf16_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q4_0 => cuda_matvec_q4_0_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q8_0 => cuda_matvec_q8_0_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q4K => cuda_matvec_q4_k_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q6K => cuda_matvec_q6_k_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
            }
            cuda_copy_d2h(y.as_mut_ptr() as *mut c_void, s.d_y, y_bytes) == 0
        }
    }

    pub fn rmsnorm_gpu(&self, x: &GpuBuffer, w: &GpuBuffer, out: &GpuBuffer, n: usize, eps: f32) {
        unsafe {
            cuda_rmsnorm_f32(
                x.ptr as *const f32,
                w.ptr as *const f32,
                out.ptr as *mut f32,
                n as i32,
                eps,
                ptr::null_mut(),
            );
        }
    }

    pub fn matvec_gpu(
        &self,
        w: &GpuBuffer,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        x: &GpuBuffer,
        y: &GpuBuffer,
    ) {
        let dx = x.ptr as *const f32;
        let dy = y.ptr as *mut f32;
        let r = rows as i32;
        let c = cols as i32;
        unsafe {
            match ty {
                GgmlType::F32 => cuda_matvec_f32_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::F16 => cuda_matvec_f16_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::BF16 => cuda_matvec_bf16_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q4_0 => cuda_matvec_q4_0_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q8_0 => cuda_matvec_q8_0_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q4K => cuda_matvec_q4_k_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
                GgmlType::Q6K => cuda_matvec_q6_k_f32(w.ptr, dx, dy, r, c, ptr::null_mut()),
            }
        }
    }

    pub fn rope_gpu(&self, vec: &GpuBuffer, n_heads: usize, head_dim: usize, rope_dim: usize, pos: usize, freq_base: f32, neox: bool) {
        unsafe {
            cuda_rope_f32(
                vec.ptr as *mut f32,
                n_heads as i32,
                head_dim as i32,
                rope_dim as i32,
                pos as i32,
                freq_base,
                if neox { 1 } else { 0 },
                ptr::null_mut(),
            );
        }
    }

    pub fn split_qkv_gpu(&self, qkv: &GpuBuffer, q: &GpuBuffer, k: &GpuBuffer, v: &GpuBuffer, q_dim: usize, kv_dim: usize) {
        unsafe {
            let base = qkv.ptr as *const u8;
            cuda_copy_d2d(q.ptr, base as *const c_void, q_dim * 4);
            cuda_copy_d2d(k.ptr, base.add(q_dim * 4) as *const c_void, kv_dim * 4);
            cuda_copy_d2d(v.ptr, base.add((q_dim + kv_dim) * 4) as *const c_void, kv_dim * 4);
        }
    }

    pub fn kv_update_gpu(
        &self,
        k_cache: &GpuBuffer,
        v_cache: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        pos: usize,
        kv_dim: usize,
    ) {
        unsafe {
            cuda_kv_cache_update_f16(
                k_cache.ptr,
                v_cache.ptr,
                k.ptr as *const f32,
                v.ptr as *const f32,
                pos as i32,
                kv_dim as i32,
                ptr::null_mut(),
            );
        }
    }

    pub fn flash_decode_gqa_gpu(
        &self,
        q: &GpuBuffer,
        k_cache: &GpuBuffer,
        v_cache: &GpuBuffer,
        out: &GpuBuffer,
        seq_len: usize,
        n_head: usize,
        n_head_kv: usize,
        head_dim: usize,
        sliding_window: usize,
    ) {
        unsafe {
            cuda_flash_decode_gqa_f32(
                q.ptr as *const f32,
                k_cache.ptr,
                v_cache.ptr,
                out.ptr as *mut f32,
                seq_len as i32,
                n_head as i32,
                n_head_kv as i32,
                head_dim as i32,
                sliding_window as i32,
                ptr::null_mut(),
            );
        }
    }

    pub fn silu_mul_gpu(&self, gate: &GpuBuffer, up: &GpuBuffer, n: usize) {
        unsafe {
            cuda_silu_mul_f32(gate.ptr as *mut f32, up.ptr as *const f32, n as i32, ptr::null_mut());
        }
    }

    pub fn gelu_mul_gpu(&self, gate: &GpuBuffer, up: &GpuBuffer, n: usize) {
        unsafe {
            cuda_gelu_mul_f32(gate.ptr as *mut f32, up.ptr as *const f32, n as i32, ptr::null_mut());
        }
    }

    pub fn attn_gate_sigmoid_gpu(&self, attn_out: &GpuBuffer, gates: &GpuBuffer, n_head: usize, head_dim: usize) {
        unsafe {
            cuda_attn_gate_sigmoid_f32(
                attn_out.ptr as *mut f32,
                gates.ptr as *const f32,
                n_head as i32,
                head_dim as i32,
                ptr::null_mut(),
            );
        }
    }

    pub fn add_residual_gpu(&self, dst: &GpuBuffer, src: &GpuBuffer, n: usize) {
        unsafe {
            cuda_add_residual_f32(dst.ptr as *mut f32, src.ptr as *const f32, n as i32, ptr::null_mut());
        }
    }
}

#[cfg(not(has_cuda))]
pub struct GpuBuffer;

#[cfg(not(has_cuda))]
impl GpuBuffer {
    pub fn from_host(_data: &[u8]) -> Option<Self> {
        None
    }
    pub fn zeros(_bytes: usize) -> Option<Self> {
        None
    }
    pub fn from_f32(_data: &[f32]) -> Option<Self> {
        None
    }
    pub fn upload_f32(&self, _data: &[f32]) -> bool {
        false
    }
    pub fn download_f32(&self, _dst: &mut [f32]) -> bool {
        false
    }
}

#[cfg(not(has_cuda))]
pub struct CudaContext;

#[cfg(not(has_cuda))]
impl CudaContext {
    pub fn new() -> Option<Self> {
        None
    }

    pub fn matvec(
        &self,
        _w: &GpuBuffer,
        _ty: GgmlType,
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _y: &mut [f32],
    ) -> bool {
        false
    }
    pub fn rmsnorm_gpu(&self, _x: &GpuBuffer, _w: &GpuBuffer, _out: &GpuBuffer, _n: usize, _eps: f32) {}
    pub fn matvec_gpu(&self, _w: &GpuBuffer, _ty: GgmlType, _rows: usize, _cols: usize, _x: &GpuBuffer, _y: &GpuBuffer) {}
    pub fn rope_gpu(&self, _vec: &GpuBuffer, _n_heads: usize, _head_dim: usize, _rope_dim: usize, _pos: usize, _freq_base: f32, _neox: bool) {}
    pub fn split_qkv_gpu(&self, _qkv: &GpuBuffer, _q: &GpuBuffer, _k: &GpuBuffer, _v: &GpuBuffer, _q_dim: usize, _kv_dim: usize) {}
    pub fn kv_update_gpu(&self, _kc: &GpuBuffer, _vc: &GpuBuffer, _k: &GpuBuffer, _v: &GpuBuffer, _pos: usize, _kv_dim: usize) {}
    pub fn flash_decode_gqa_gpu(&self, _q: &GpuBuffer, _kc: &GpuBuffer, _vc: &GpuBuffer, _out: &GpuBuffer, _sl: usize, _nh: usize, _nhkv: usize, _hd: usize, _sw: usize) {}
    pub fn silu_mul_gpu(&self, _gate: &GpuBuffer, _up: &GpuBuffer, _n: usize) {}
    pub fn gelu_mul_gpu(&self, _gate: &GpuBuffer, _up: &GpuBuffer, _n: usize) {}
    pub fn attn_gate_sigmoid_gpu(&self, _attn_out: &GpuBuffer, _gates: &GpuBuffer, _n_head: usize, _head_dim: usize) {}
    pub fn add_residual_gpu(&self, _dst: &GpuBuffer, _src: &GpuBuffer, _n: usize) {}
}
