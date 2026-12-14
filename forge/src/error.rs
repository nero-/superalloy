use thiserror::Error;

#[derive(Debug, Error)]
pub enum ForgeError {
    #[error("ingot error: {0}")]
    Ingot(#[from] superalloy_ingot::IngotError),
    #[error("quench Metal 4 error: {0}")]
    Quench(#[from] superalloy_quench::QuenchError),
    #[error("temper cache error: {0}")]
    Temper(#[from] superalloy_temper::TemperError),
    #[error("flux OS error: {0}")]
    Flux(#[from] superalloy_flux::FluxError),
    #[error("lattice rank error: {0}")]
    Lattice(#[from] superalloy_lattice::LatticeError),
    #[error("contract error: {0}")]
    Contract(String),
    #[error("capacity error: {0}")]
    Capacity(String),
    #[error("executor permanently poisoned: {0}")]
    Poisoned(String),
    #[error("request admission error: {0}")]
    Admission(String),
    #[error("frontend error: {0}")]
    Frontend(String),
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    #[error("service draining")]
    Draining,
    #[error("server overloaded")]
    Overloaded,
    #[error("unauthorized")]
    Unauthorized,
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
}
