use superalloy_flux::FluxError;
use thiserror::Error;

/// Unified error type for `superalloy-temper`.
#[derive(Debug, Error)]
pub enum TemperError {
    #[error("UMA memory-store policy violation: {0}")]
    UmaMemoryStoreRefused(String),

    #[error("checkpoint invariant error: {0}")]
    Checkpoint(String),

    #[error("record format / integrity error: {0}")]
    Record(String),

    #[error("disk store error: {0}")]
    DiskStore(String),

    #[error("restore ticket error: {0}")]
    Ticket(String),

    #[error("flux OS error: {0}")]
    Flux(#[from] FluxError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error ({op}): {source}")]
    Io {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
}

impl TemperError {
    pub(crate) fn io(op: &'static str, source: std::io::Error) -> Self {
        Self::Io { op, source }
    }
}
