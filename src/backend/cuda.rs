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
    pub fn cuda_alloc_and_copy(host_ptr: *const c_void, bytes: usize) -> *mut c_void;
    pub fn cuda_free_ptr(dev_ptr: *mut c_void);
    pub fn cuda_copy_h2d(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32;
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
}

#[cfg(not(has_cuda))]
pub struct GpuBuffer;

#[cfg(not(has_cuda))]
impl GpuBuffer {
    pub fn from_host(_data: &[u8]) -> Option<Self> {
        None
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
}
