use superalloy_flux::FluxError;
use superalloy_temper::TemperError;
use thiserror::Error;

/// Unified error type for `superalloy-temper-mgr`.
#[derive(Debug, Error)]
pub enum BrokerError {
    #[error("protocol error: {0}")]
    Protocol(String),

    #[error("broker error: {0}")]
    Broker(String),

    #[error("temper error: {0}")]
    Temper(#[from] TemperError),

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

impl BrokerError {
    pub(crate) fn io(op: &'static str, source: std::io::Error) -> Self {
        Self::Io { op, source }
    }
}
