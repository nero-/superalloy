use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::PyErr;
use thiserror::Error;

/// Unified error type for `superalloy-crucible`.
#[derive(Debug, Error)]
pub enum CrucibleError {
    #[error("invalid argument: {0}")]
    InvalidArg(String),

    #[error("contract error: {0}")]
    Contract(String),

    #[error("quench Metal 4 error: {0}")]
    Quench(#[from] superalloy_quench::QuenchError),

    #[error("ingot error: {0}")]
    Ingot(#[from] superalloy_ingot::IngotError),

    #[error("flux OS error: {0}")]
    Flux(#[from] superalloy_flux::FluxError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("I/O error ({op}): {source}")]
    Io {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },

    #[error("replay error: {0}")]
    Replay(String),
}

impl CrucibleError {
    pub fn io(op: &'static str, source: std::io::Error) -> Self {
        Self::Io { op, source }
    }
}

impl From<CrucibleError> for PyErr {
    fn from(err: CrucibleError) -> Self {
        match err {
            CrucibleError::InvalidArg(msg) | CrucibleError::Contract(msg) => {
                PyValueError::new_err(msg)
            }
            CrucibleError::Json(e) => PyValueError::new_err(format!("JSON error: {e}")),
            CrucibleError::Io { op, source } => PyIOError::new_err(format!("{op}: {source}")),
            CrucibleError::Ingot(e) => PyValueError::new_err(e.to_string()),
            CrucibleError::Quench(e) => PyRuntimeError::new_err(e.to_string()),
            CrucibleError::Flux(e) => PyRuntimeError::new_err(e.to_string()),
            CrucibleError::Replay(msg) => PyRuntimeError::new_err(msg),
        }
    }
}
