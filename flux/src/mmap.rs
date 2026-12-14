use std::fs::File;
use std::os::fd::AsRawFd;
use std::ptr::{self, NonNull};
use std::slice;

use crate::error::FluxError;

/// Required Apple Silicon arm64 virtual memory page size (16 KiB).
pub const PAGE_SIZE_BYTES: usize = 16_384;

/// Return the host OS virtual memory page size reported by `sysconf(_SC_PAGESIZE)`.
pub fn system_page_size() -> usize {
    // SAFETY: sysconf(_SC_PAGESIZE) is thread-safe and has no pointer preconditions.
    let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if sz <= 0 { 0 } else { sz as usize }
}

/// Verify that `vm_page_size` is exactly 16,384 bytes (16 KiB).
pub fn verify_arm64_page_size() -> Result<usize, FluxError> {
    let actual = system_page_size();
    if actual != PAGE_SIZE_BYTES {
        return Err(FluxError::PageSizeMismatch {
            expected: PAGE_SIZE_BYTES,
            actual,
        });
    }
    Ok(actual)
}

/// Round `n` up to the next multiple of `align` (which must be a power of two).
#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (n + (align - 1)) & !(align - 1)
}

/// Safe RAII wrapper over a 16 KiB-aligned `mmap` region.
///
/// Guarantees:
/// - `ptr as usize % 16384 == 0`
/// - `len > 0 && len % 16384 == 0`
/// - `munmap` is called automatically on drop unless ownership is transferred via `into_raw_parts`.
#[derive(Debug)]
pub struct MappedRegion {
    ptr: NonNull<u8>,
    len: usize,
    writable: bool,
    file_backed: bool,
}

// SAFETY: MappedRegion owns a virtual memory mapping. Immutable access is Sync;
// exclusive ownership can safely move across threads.
unsafe impl Send for MappedRegion {}
unsafe impl Sync for MappedRegion {}

impl MappedRegion {
    /// Map a 16 KiB-aligned read-only range of `file` using `MAP_SHARED`.
    ///
    /// `offset` and `len` must both be multiples of 16,384 bytes (`len > 0`).
    /// `MAP_SHARED` allows `msync(..., MS_INVALIDATE)` to drop clean file pages cleanly on macOS.
    pub fn map_file_readonly(file: &File, offset: u64, len: usize) -> Result<Self, FluxError> {
        verify_arm64_page_size()?;
        if len == 0 {
            return Err(FluxError::InvalidArg {
                op: "map_file_readonly",
                detail: "mapping length must be non-zero".to_string(),
            });
        }
        if offset % (PAGE_SIZE_BYTES as u64) != 0 {
            return Err(FluxError::Alignment {
                op: "map_file_readonly",
                detail: format!(
                    "offset {offset} is not aligned to {PAGE_SIZE_BYTES} bytes"
                ),
            });
        }
        if len % PAGE_SIZE_BYTES != 0 {
            return Err(FluxError::Alignment {
                op: "map_file_readonly",
                detail: format!("length {len} is not aligned to {PAGE_SIZE_BYTES} bytes"),
            });
        }
        let file_len = file
            .metadata()
            .map_err(|source| FluxError::Io {
                op: "map_file_readonly:metadata",
                source,
            })?
            .len();
        let end = offset
            .checked_add(len as u64)
            .ok_or_else(|| FluxError::InvalidArg {
                op: "map_file_readonly",
                detail: "offset + len overflowed u64".to_string(),
            })?;
        if end > file_len {
            return Err(FluxError::InvalidArg {
                op: "map_file_readonly",
                detail: format!(
                    "requested range [{offset}, {end}) exceeds file length {file_len}"
                ),
            });
        }

        let off_t = libc::off_t::try_from(offset).map_err(|_| FluxError::InvalidArg {
            op: "map_file_readonly",
            detail: format!("offset {offset} exceeds off_t range"),
        })?;

        // SAFETY: fd is valid, offset & len are page-aligned and within file bounds.
        let addr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                off_t,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(FluxError::last_os("mmap(file_readonly)"));
        }
        Self::from_mmap_ptr(addr, len, false, true)
    }

    /// Map a 16 KiB-aligned anonymous read-write region (`MAP_PRIVATE | MAP_ANON`).
    pub fn map_anonymous(len: usize) -> Result<Self, FluxError> {
        verify_arm64_page_size()?;
        if len == 0 {
            return Err(FluxError::InvalidArg {
                op: "map_anonymous",
                detail: "mapping length must be non-zero".to_string(),
            });
        }
        if len % PAGE_SIZE_BYTES != 0 {
            return Err(FluxError::Alignment {
                op: "map_anonymous",
                detail: format!("length {len} is not aligned to {PAGE_SIZE_BYTES} bytes"),
            });
        }

        // SAFETY: anonymous mapping requires no fd and valid non-zero aligned len.
        let addr = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(FluxError::last_os("mmap(anonymous)"));
        }
        Self::from_mmap_ptr(addr, len, true, false)
    }

    fn from_mmap_ptr(
        addr: *mut libc::c_void,
        len: usize,
        writable: bool,
        file_backed: bool,
    ) -> Result<Self, FluxError> {
        let ptr = NonNull::new(addr.cast::<u8>()).ok_or_else(|| FluxError::InvalidArg {
            op: "mmap",
            detail: "mmap returned null pointer".to_string(),
        })?;
        if (ptr.as_ptr() as usize) % PAGE_SIZE_BYTES != 0 {
            // SAFETY: addr was returned by mmap with length `len`.
            unsafe {
                libc::munmap(addr, len);
            }
            return Err(FluxError::Alignment {
                op: "mmap",
                detail: format!(
                    "kernel returned unaligned address {:p} (expected {PAGE_SIZE_BYTES}-byte alignment)",
                    ptr.as_ptr()
                ),
            });
        }
        Ok(Self {
            ptr,
            len,
            writable,
            file_backed,
        })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Raw pointer suitable for `quench_buffer_wrap_nocopy` (always 16 KiB-aligned).
    #[inline]
    pub fn as_void_ptr(&self) -> *mut libc::c_void {
        self.ptr.as_ptr().cast::<libc::c_void>()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn is_writable(&self) -> bool {
        self.writable
    }

    #[inline]
    pub fn is_file_backed(&self) -> bool {
        self.file_backed
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: ptr is valid for `len` bytes for the lifetime of `&self`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> Result<&mut [u8], FluxError> {
        if !self.writable {
            return Err(FluxError::InvalidArg {
                op: "as_mut_slice",
                detail: "mapping is read-only".to_string(),
            });
        }
        // SAFETY: ptr is valid and writable for `len` bytes and `&mut self` is exclusive.
        Ok(unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) })
    }

    pub fn advise(&self, advice: libc::c_int) -> Result<(), FluxError> {
        // SAFETY: ptr..ptr+len is a valid page-aligned mapping owned by self.
        let rc = unsafe { libc::madvise(self.ptr.as_ptr().cast(), self.len, advice) };
        if rc != 0 {
            return Err(FluxError::last_os("madvise"));
        }
        Ok(())
    }

    pub fn advise_sequential(&self) -> Result<(), FluxError> {
        self.advise(libc::MADV_SEQUENTIAL)
    }

    pub fn advise_random(&self) -> Result<(), FluxError> {
        self.advise(libc::MADV_RANDOM)
    }

    pub fn advise_willneed(&self) -> Result<(), FluxError> {
        self.advise(libc::MADV_WILLNEED)
    }

    pub fn advise_dontneed(&self) -> Result<(), FluxError> {
        self.advise(libc::MADV_DONTNEED)
    }

    /// Release clean file-backed page cache via `msync(MS_INVALIDATE)` followed by
    /// `madvise(MADV_DONTNEED)` so UMA file cache does not compete with wired GPU residency.
    ///
    /// For anonymous mappings, calls `madvise(MADV_FREE)` / `MADV_DONTNEED`.
    pub fn release_page_cache(&self) -> Result<(), FluxError> {
        if self.file_backed {
            // SAFETY: ptr..ptr+len is a valid page-aligned MAP_SHARED file mapping.
            let rc = unsafe {
                libc::msync(
                    self.ptr.as_ptr().cast(),
                    self.len,
                    libc::MS_INVALIDATE,
                )
            };
            if rc != 0 {
                return Err(FluxError::last_os("msync(MS_INVALIDATE)"));
            }
        }
        self.advise(libc::MADV_DONTNEED)
    }

    /// Transfer ownership of the underlying `(ptr, len)` out of `MappedRegion` without
    /// calling `munmap`. The caller becomes responsible for calling `munmap_raw(ptr, len)`
    /// (for example inside a `quench_buffer_wrap_nocopy` deallocator callback).
    pub fn into_raw_parts(self) -> (*mut u8, usize) {
        let ptr = self.ptr.as_ptr();
        let len = self.len;
        std::mem::forget(self);
        (ptr, len)
    }
}

impl Drop for MappedRegion {
    fn drop(&mut self) {
        // SAFETY: ptr..ptr+len was allocated by mmap and not transferred via into_raw_parts.
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

/// Unmap a raw `(ptr, len)` pair previously extracted via [`MappedRegion::into_raw_parts`].
///
/// # Safety
/// `ptr` and `len` must have come from a valid `mmap` call and must not be unmapped twice or
/// accessed after this call returns.
pub unsafe fn munmap_raw(ptr: *mut u8, len: usize) -> Result<(), FluxError> {
    if ptr.is_null() || len == 0 {
        return Ok(());
    }
    let rc = unsafe { libc::munmap(ptr.cast(), len) };
    if rc != 0 {
        return Err(FluxError::last_os("munmap"));
    }
    Ok(())
}
