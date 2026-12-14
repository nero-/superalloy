use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, RawFd};

use crate::error::FluxError;

/// Lock mode for advisory `flock(2)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlockMode {
    Shared,
    Exclusive,
}

/// RAII guard for a BSD advisory file lock (`flock(2)`).
///
/// Automatically unlocks (`LOCK_UN`) when dropped. Borrows the underlying `File` so the
/// file descriptor is guaranteed to outlive the lock guard.
#[derive(Debug)]
pub struct FlockGuard<'a> {
    file: &'a File,
    mode: FlockMode,
}

impl<'a> FlockGuard<'a> {
    /// Acquire a blocking advisory lock on `file`.
    pub fn lock(file: &'a File, mode: FlockMode) -> Result<Self, FluxError> {
        let op = match mode {
            FlockMode::Shared => libc::LOCK_SH,
            FlockMode::Exclusive => libc::LOCK_EX,
        };
        flock_retry(file.as_raw_fd(), op, "flock(blocking)")?;
        Ok(Self { file, mode })
    }

    /// Attempt to acquire a non-blocking advisory lock on `file`.
    /// Returns `Ok(None)` if the lock is currently held by another open file description.
    pub fn try_lock(file: &'a File, mode: FlockMode) -> Result<Option<Self>, FluxError> {
        let op = match mode {
            FlockMode::Shared => libc::LOCK_SH | libc::LOCK_NB,
            FlockMode::Exclusive => libc::LOCK_EX | libc::LOCK_NB,
        };
        match flock_retry(file.as_raw_fd(), op, "flock(nonblocking)") {
            Ok(()) => Ok(Some(Self { file, mode })),
            Err(FluxError::Io { ref source, .. })
                if source.kind() == io::ErrorKind::WouldBlock =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    #[inline]
    pub fn mode(&self) -> FlockMode {
        self.mode
    }
}

impl Drop for FlockGuard<'_> {
    fn drop(&mut self) {
        let _ = flock_retry(self.file.as_raw_fd(), libc::LOCK_UN, "flock(unlock)");
    }
}

fn flock_retry(fd: RawFd, op: libc::c_int, label: &'static str) -> Result<(), FluxError> {
    loop {
        // SAFETY: fd is a valid open file descriptor.
        let rc = unsafe { libc::flock(fd, op) };
        if rc == 0 {
            return Ok(());
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(FluxError::Io {
            op: label,
            source: err,
        });
    }
}
