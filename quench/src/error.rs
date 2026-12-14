use std::ffi::CStr;
use thiserror::Error;

use crate::ffi::{self, QuenchStatus};

#[derive(Debug, Clone, Error)]
pub enum QuenchError {
    #[error("invalid argument: {0}")]
    InvalidArg(String),
    #[error("unsupported Metal device (Metal 4 required): {0}")]
    UnsupportedDevice(String),
    #[error("shader/pipeline compilation failed: {0}")]
    Compile(String),
    #[error("MTL4Archive error: {0}")]
    Archive(String),
    #[error("GPU timeout: {0}")]
    Timeout(String),
    #[error("GPU access not permitted: {0}")]
    NotPermitted(String),
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),
    #[error("GPU access revoked: {0}")]
    AccessRevoked(String),
    #[error("internal Metal 4 error: {0}")]
    Internal(String),
}

impl QuenchError {
    pub(crate) fn from_status(status: QuenchStatus) -> Result<(), Self> {
        if status == QuenchStatus::Ok {
            return Ok(());
        }
        let msg = last_error_string();
        Err(Self::from_status_with_msg(status, msg))
    }

    pub(crate) fn from_status_with_msg(status: QuenchStatus, msg: String) -> Self {
        match status {
            QuenchStatus::Ok => Self::Internal("unexpected Ok in error path".to_string()),
            QuenchStatus::InvalidArg => Self::InvalidArg(msg),
            QuenchStatus::UnsupportedDevice => Self::UnsupportedDevice(msg),
            QuenchStatus::Compile => Self::Compile(msg),
            QuenchStatus::Archive => Self::Archive(msg),
            QuenchStatus::Timeout => Self::Timeout(msg),
            QuenchStatus::NotPermitted => Self::NotPermitted(msg),
            QuenchStatus::Oom => Self::OutOfMemory(msg),
            QuenchStatus::AccessRevoked => Self::AccessRevoked(msg),
            QuenchStatus::Internal => Self::Internal(msg),
        }
    }
}

pub(crate) fn last_error_string() -> String {
    // SAFETY: quench_last_error returns a valid NUL-terminated thread-local C string.
    let ptr = unsafe { ffi::quench_last_error() };
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: pointer is valid until the next quench FFI call on this thread.
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}
