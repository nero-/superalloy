use crate::error::FluxError;
use crate::mmap::MappedRegion;

/// Lock a memory range into physical RAM via `mlock(2)`.
///
/// # Safety
/// `ptr` must point to a valid mapped address range of at least `len` bytes.
pub unsafe fn mlock_raw(ptr: *const u8, len: usize) -> Result<(), FluxError> {
    if len == 0 {
        return Ok(());
    }
    let rc = unsafe { libc::mlock(ptr.cast(), len) };
    if rc != 0 {
        return Err(FluxError::last_os("mlock"));
    }
    Ok(())
}

/// Unlock a previously `mlock`'d memory range via `munlock(2)`.
///
/// # Safety
/// `ptr` must point to a valid mapped address range of at least `len` bytes.
pub unsafe fn munlock_raw(ptr: *const u8, len: usize) -> Result<(), FluxError> {
    if len == 0 {
        return Ok(());
    }
    let rc = unsafe { libc::munlock(ptr.cast(), len) };
    if rc != 0 {
        return Err(FluxError::last_os("munlock"));
    }
    Ok(())
}

/// RAII guard pinning a [`MappedRegion`] in physical RAM via `mlock(2)`.
#[derive(Debug)]
pub struct MlockGuard<'a> {
    region: &'a MappedRegion,
}

impl<'a> MlockGuard<'a> {
    pub fn new(region: &'a MappedRegion) -> Result<Self, FluxError> {
        // SAFETY: region owns a valid page-aligned mapping of `region.len()` bytes.
        unsafe { mlock_raw(region.as_ptr(), region.len())? };
        Ok(Self { region })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.region.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.region.is_empty()
    }
}

impl Drop for MlockGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: region is still alive and was locked in `MlockGuard::new`.
        unsafe {
            let _ = munlock_raw(self.region.as_ptr(), self.region.len());
        }
    }
}
