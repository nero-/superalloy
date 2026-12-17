use thiserror::Error;

#[derive(Debug, Error)]
pub enum SuperalloyError {
    #[error("ingot error: {0}")]
    Ingot(#[from] superalloy_ingot::IngotError),
    #[error("forge runtime error: {0}")]
    Forge(#[from] superalloy_forge::ForgeError),
    #[error("quench Metal 4 error: {0}")]
    Quench(#[from] superalloy_quench::QuenchError),
    #[error("flux OS error: {0}")]
    Flux(#[from] superalloy_flux::FluxError),
    #[error("temper cache error: {0}")]
    Temper(#[from] superalloy_temper::TemperError),
    #[error("trust store error: {0}")]
    Trust(String),
    #[error("signing key error: {0}")]
    SigningKey(String),
    #[error("hub download error: {0}")]
    Hub(String),
    #[error("configuration error: {0}")]
    Config(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}
