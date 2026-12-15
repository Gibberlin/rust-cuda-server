use std::fs::File;
use std::io;
use std::path::Path;
use std::slice;

/// Read-only memory-mapped file view without external crate dependencies.
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: isize,
    #[cfg(windows)]
    _file: File,
    #[cfg(unix)]
    _file: File,
}

// MmapFile is read-only after creation, so sharing immutable views across threads is safe.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "file exceeds address space"))?;
        if len == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "cannot mmap empty file"));
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;

            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            extern "system" {
                fn CreateFileMappingW(
                    file: isize,
                    attrs: *const u8,
                    protect: u32,
                    max_high: u32,
                    max_low: u32,
                    name: *const u16,
                ) -> isize;
                fn MapViewOfFile(
                    mapping: isize,
                    access: u32,
                    offset_high: u32,
                    offset_low: u32,
                    bytes_to_map: usize,
                ) -> *const u8;
                fn CloseHandle(handle: isize) -> i32;
            }

            let handle = file.as_raw_handle() as isize;
            let mapping = unsafe { CreateFileMappingW(handle, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null()) };
            if mapping == 0 {
                return Err(io::Error::last_os_error());
            }
            let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len) };
            if ptr.is_null() {
                let err = io::Error::last_os_error();
                unsafe {
                    CloseHandle(mapping);
                }
                return Err(err);
            }
            Ok(Self {
                ptr,
                len,
                mapping,
                _file: file,
            })
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;

            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;

            extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
            }

            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            if ptr as isize == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ptr,
                len,
                _file: file,
            })
        }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            extern "system" {
                fn UnmapViewOfFile(base_addr: *const u8) -> i32;
                fn CloseHandle(handle: isize) -> i32;
            }
            UnmapViewOfFile(self.ptr);
            CloseHandle(self.mapping);
        }

        #[cfg(unix)]
        unsafe {
            extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            munmap(self.ptr as *mut u8, self.len);
        }
    }
}
