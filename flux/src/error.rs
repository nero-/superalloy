use std::io;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FluxError {
    #[error("I/O error during {op}: {source}")]
    Io {
        op: &'static str,
        #[source]
        source: io::Error,
    },

    #[error("alignment violation in {op}: {detail}")]
    Alignment { op: &'static str, detail: String },

    #[error("unexpected system page size: expected {expected} bytes, got {actual} bytes")]
    PageSizeMismatch { expected: usize, actual: usize },

    #[error("invalid argument in {op}: {detail}")]
    InvalidArg { op: &'static str, detail: String },

    #[error("sysctl `{name}` failed: {source}")]
    Sysctl {
        name: &'static str,
        #[source]
        source: io::Error,
    },

    #[error("QoS call `{op}` failed with errno {code}")]
    Qos { op: &'static str, code: i32 },
}

impl FluxError {
    pub(crate) fn last_os(op: &'static str) -> Self {
        Self::Io {
            op,
            source: io::Error::last_os_error(),
        }
    }
}
