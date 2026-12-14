use thiserror::Error;

#[derive(Debug, Error)]
pub enum LatticeError {
    #[error("invalid world topology: {0}")]
    InvalidTopology(String),
    #[error("grant verification failed: {0}")]
    GrantVerification(String),
    #[error("grant expired (now={now_unix_s}, expires={expires_at_unix_s})")]
    GrantExpired {
        now_unix_s: u64,
        expires_at_unix_s: u64,
    },
    #[error("rank consensus mismatch at sequence {sequence}: {detail}")]
    ConsensusMismatch { sequence: u64, detail: String },
    #[error("coordinator already shut down")]
    ShutDown,
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
