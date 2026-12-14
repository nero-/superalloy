use std::path::PathBuf;

use superalloy_flux::FluxError;
use thiserror::Error;

/// Unified error type for `superalloy-ingot` contract validation, container parsing,
/// executable decoding, cryptographic verification, and `.verified` blob caching.
#[derive(Debug, Error)]
pub enum IngotError {
    #[error("contract validation error: {0}")]
    ContractValidation(String),

    #[error("safetensors container error: {0}")]
    Safetensors(String),

    #[error("executable codec error: {0}")]
    Executable(String),

    #[error("signature / trust verification error: {0}")]
    Signature(String),

    #[error("publisher authorization error: {0}")]
    Authorization(String),

    #[error("path security violation for `{path}`: {detail}")]
    PathSecurity { path: PathBuf, detail: String },

    #[error("protobuf decode error: {0}")]
    ProtobufDecode(#[from] prost::DecodeError),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("flux OS primitive error: {0}")]
    Flux(#[from] FluxError),

    #[error("I/O error ({op}): {source}")]
    Io {
        op: &'static str,
        #[source]
        source: std::io::Error,
    },
}

impl IngotError {
    pub(crate) fn io(op: &'static str, source: std::io::Error) -> Self {
        Self::Io { op, source }
    }
}
