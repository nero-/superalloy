//! Serving session lifecycle, ingot inspection, and offline re-signing helpers.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use prost::Message;
use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::{
    serve, EngineConfig, EngineHandle, ModelLoadConfig, NativeModel, PolicyConfig, PolicyPreset,
    DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::proto::{CoreBody, DeploymentBody, PublisherMetadata, RankBody};
use superalloy_ingot::{
    inspect_json, sign_protected_core, write_directory_ingot, write_packed_ingot, ContainerForm,
    CoreClaim, IngotContainer, NamedPayload, PublisherTrustStore, VerifiedCore,
};
use superalloy_temper::{
    CacheGeometry as TemperCacheGeometry, DiskStoreConfig, HostStoreBuilder, OffloadIdentity,
    PagePlaneSpec, StateMode, StoreConfig,
};

use crate::error::SuperalloyError;
use crate::trust::load_signing_key;

/// Complete configuration for starting a `superalloy run` serving session.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    pub ingot_path: PathBuf,
    pub trust_store: PublisherTrustStore,
    pub cache_dir: PathBuf,
    pub device_ordinal: u32,
    pub prefix_cache_disk: Option<PathBuf>,
    pub prefix_cache_disk_limit_bytes: u64,
    pub ops_per_cb_split: u32,
    pub poison_scratch: bool,
    pub max_context_override: Option<u64>,
    pub min_cached_tokens_per_active: u64,
    pub scheduler_policy: PolicyPreset,
    pub api_key: Option<String>,
    pub queue_capacity: usize,
    pub drain_timeout: Duration,
}

impl SessionConfig {
    pub fn new(ingot_path: PathBuf, trust_store: PublisherTrustStore, cache_dir: PathBuf) -> Self {
        Self {
            ingot_path,
            trust_store,
            cache_dir,
            device_ordinal: 0,
            prefix_cache_disk: None,
            prefix_cache_disk_limit_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB default
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
            max_context_override: None,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            scheduler_policy: PolicyPreset::Balanced,
            api_key: None,
            queue_capacity: 64,
            drain_timeout: Duration::from_secs(5),
        }
    }
}

/// Active serving session wrapping a live [`EngineHandle`].
pub struct ServingSession {
    engine: EngineHandle,
}

impl ServingSession {
    /// Open, cryptographically verify, load zero-JIT onto Metal 4, and start the P-core worker.
    pub fn start(cfg: SessionConfig) -> Result<Self, SuperalloyError> {
        let verified = VerifiedCore::open(&cfg.ingot_path, &cfg.trust_store)?;
        let claimed_ns = verified
            .core_body
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default();
        let authorized = verified.authorize(&claimed_ns, true)?;

        let load_cfg = ModelLoadConfig {
            device_ordinal: cfg.device_ordinal,
            deployment_id: None,
            rank: 0,
            cache_dir: cfg.cache_dir.clone(),
            reserve_bytes_override: None,
            max_context_override: cfg.max_context_override,
            min_cached_tokens_per_active: cfg.min_cached_tokens_per_active,
            kv_pages_override: None,
            state_rows_override: None,
            ops_per_cb_split: cfg.ops_per_cb_split,
            poison_scratch: cfg.poison_scratch,
        };
        let model = NativeModel::load(&authorized, load_cfg)?;

        let serving = model.serving_contract();
        let vocab_size = serving
            .vocab
            .as_ref()
            .map(|v| v.vocabulary as usize)
            .unwrap_or(32_000);
        let eos_ids = serving
            .vocab
            .as_ref()
            .map(|v| v.eos_token_ids.clone())
            .unwrap_or_default();

        let tokenizer = NativeTokenizer::from_authorized_core(&authorized, vocab_size, eos_ids)?;
        let chat_template = ChatTemplate::from_authorized_core(&authorized)?;

        // Optional `temper` F_NOCACHE NVMe DiskStore (UMA-native: memory_bytes == 0).
        let host_store = if let Some(disk_dir) = cfg.prefix_cache_disk {
            let cache_geo = serving.cache_geometry.as_ref().ok_or_else(|| {
                SuperalloyError::Forge(superalloy_forge::ForgeError::Contract(
                    "missing CacheGeometry for temper DiskStore".to_string(),
                ))
            })?;
            let temper_geo = TemperCacheGeometry {
                ranks: 1,
                page_tokens: cache_geo.page_tokens,
                planes: cache_geo
                    .planes
                    .iter()
                    .map(|p| PagePlaneSpec {
                        name: p.name.clone(),
                        unit_bytes: p.unit_bytes,
                    })
                    .collect(),
                row_plane_name: cache_geo.row_plane_name.clone(),
                row_bytes: cache_geo.row_bytes,
            };
            let offload_id = OffloadIdentity::derive(&serving.model_id, StateMode::Ordinary);
            HostStoreBuilder::build(
                StoreConfig {
                    memory_bytes: 0,
                    allow_non_uma_memory_store: false,
                    disk: Some(DiskStoreConfig {
                        base_dir: disk_dir,
                        disk_limit_bytes: cfg.prefix_cache_disk_limit_bytes,
                        max_wave_pages: 64,
                        max_inflight_writes: 8,
                    }),
                },
                offload_id,
                temper_geo,
            )?
        } else {
            None
        };

        let engine = EngineHandle::start(
            model,
            tokenizer,
            chat_template,
            host_store,
            EngineConfig {
                queue_capacity: cfg.queue_capacity,
                policy: PolicyConfig::for_preset(cfg.scheduler_policy),
                api_key: cfg.api_key,
                drain_timeout: cfg.drain_timeout,
            },
        )?;

        Ok(Self { engine })
    }

    pub fn engine(&self) -> &EngineHandle {
        &self.engine
    }

    pub async fn serve(self, addr: SocketAddr) -> Result<(), SuperalloyError> {
        serve(self.engine, addr).await?;
        Ok(())
    }

    pub fn shutdown(self) {
        self.engine.shutdown_drain();
    }
}

/// Inspect a signed ingot container. If `trust` verifies it, emits the full verified report;
/// otherwise fails with cryptographic signature error.
pub fn inspect_ingot_json(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
) -> Result<String, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(inspect_json(&verified)?)
}

/// Read unverified claims from an ingot without requiring trust (useful before adding a key).
pub fn inspect_unverified_claim(path: impl AsRef<Path>) -> Result<CoreClaim, SuperalloyError> {
    let container = IngotContainer::open(path)?;
    Ok(CoreClaim::read(container.protected_core())?)
}

/// Sign or re-sign an existing ingot container using an Ed25519 private key file (PEM or hex),
/// preserving all payloads verbatim and writing a 16 KiB-aligned signed ingot to `output_path`.
pub fn sign_ingot_file(
    input_path: impl AsRef<Path>,
    key_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    namespace_override: Option<&str>,
    development: Option<bool>,
) -> Result<String, SuperalloyError> {
    let signing_key = load_signing_key(key_path)?;
    let container = IngotContainer::open(input_path.as_ref())?;
    let protected_in = container.protected_core();

    let mut core_body = CoreBody::decode(protected_in.core_body.as_slice())
        .map_err(|e| SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e)))?;
    if let Some(ns) = namespace_override {
        let meta = core_body.publisher.get_or_insert(PublisherMetadata {
            namespace: ns.to_string(),
            official_source: String::new(),
            development: development.unwrap_or(false),
            license_name: String::new(),
            license_link: String::new(),
            ranks: 1,
        });
        meta.namespace = ns.to_string();
    }
    if let Some(dev) = development {
        if let Some(meta) = core_body.publisher.as_mut() {
            meta.development = dev;
        }
    }

    let mut deps = Vec::with_capacity(protected_in.deployments.len());
    for (dep_idx, sd) in protected_in.deployments.iter().enumerate() {
        let dep_body = DeploymentBody::decode(sd.body.as_slice())
            .map_err(|e| SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e)))?;
        let mut ranks = Vec::new();
        for sr in protected_in
            .ranks
            .iter()
            .filter(|r| r.deployment == dep_idx as u32)
        {
            let rb = RankBody::decode(sr.body.as_slice()).map_err(|e| {
                SuperalloyError::Ingot(superalloy_ingot::IngotError::ProtobufDecode(e))
            })?;
            ranks.push(rb);
        }
        deps.push((dep_body, ranks));
    }

    let new_protected = sign_protected_core(&signing_key, core_body, deps)?;

    let mut loaded_payloads: Vec<([u8; 32], String, String, Vec<u8>)> = Vec::new();
    for loc in &container.location_set().locations {
        let pid: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
            SuperalloyError::Ingot(superalloy_ingot::IngotError::Safetensors(
                "invalid payload_id length".to_string(),
            ))
        })?;
        let bytes = container.read_payload(&pid)?;
        loaded_payloads.push((pid, loc.file.clone(), loc.tensor.clone(), bytes));
    }

    let named: Vec<NamedPayload<'_>> = loaded_payloads
        .iter()
        .map(|(pid, rel, tname, bytes)| NamedPayload {
            payload_id: *pid,
            directory_rel_path: rel.clone(),
            packed_tensor_name: tname.clone(),
            bytes: bytes.as_slice(),
        })
        .collect();

    let avail = container.location_set().available_deployments.clone();
    match container.form() {
        ContainerForm::Packed => write_packed_ingot(output_path, &new_protected, avail, &named)?,
        ContainerForm::Directory => {
            write_directory_ingot(output_path, &new_protected, avail, &named)?
        }
    }

    Ok(hex::encode(superalloy_ingot::key_fingerprint(
        &signing_key.verifying_key(),
    )))
}
