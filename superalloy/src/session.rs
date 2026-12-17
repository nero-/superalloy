//! Serving session lifecycle, ingot inspection, and offline re-signing helpers.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use prost::Message;
use superalloy_forge::frontend::{ChatTemplate, NativeTokenizer};
use superalloy_forge::{
    parse_pool_address_kind, serve, EmbeddingTableRuntimeConfig, EmbeddingTableStorage,
    EngineConfig, EngineHandle, KvCacheLimit, MemoryLimit, ModelLoadConfig, NativeModel,
    PolicyConfig, PolicyPreset, PoolAddress, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
    DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::proto::{CoreBody, DeploymentBody, PublisherMetadata, RankBody};
use superalloy_ingot::{
    build_inspect_report_with_options, inspect_json, inspect_json_with_options,
    sign_protected_core, write_directory_ingot, write_packed_ingot, ContainerForm, CoreClaim,
    IngotContainer, InspectOptions, InspectReport, NamedPayload, PublisherTrustStore, VerifiedCore,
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
    pub memory_limit: Option<MemoryLimit>,
    pub kv_cache_limit: KvCacheLimit,
    pub served_model_name: Option<String>,
    pub max_concurrency: Option<u32>,
    pub verify_weights: bool,
    pub prefix_cache_memory_bytes: u64,
    pub prefix_cache_disk: Option<PathBuf>,
    pub prefix_cache_disk_limit_bytes: u64,
    pub prefix_cache_max_age: Option<Duration>,
    pub prefix_cache_drain_on_shutdown: Option<Duration>,
    pub prefix_cache_pool: Option<String>,
    pub ops_per_cb_split: u32,
    pub poison_scratch: bool,
    pub max_context_override: Option<u64>,
    pub min_cached_tokens_per_active: u64,
    pub scheduler_policy: PolicyPreset,
    pub scheduler_terminal_value: Option<f64>,
    pub scheduler_terminal_age_price: Option<f64>,
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,
    pub mtp_draft_tokens: Option<usize>,
    pub mtp_adaptive_verification: Option<bool>,
    pub mtp_adaptive_verification_alpha: Option<f64>,
    pub embedding_table_storage: Option<EmbeddingTableStorage>,
    pub embedding_table_cache_size: Option<u64>,
    pub embedding_table_resident_scales: Option<bool>,
    pub embedding_table_workers: Option<usize>,
    pub hosts: Vec<String>,
    pub rendezvous: Option<String>,
    pub rank: Option<usize>,
    pub agents_file: Option<PathBuf>,
    pub controller_key: Option<PathBuf>,
    pub stage_only: bool,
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
            memory_limit: None,
            kv_cache_limit: KvCacheLimit::Memory,
            served_model_name: None,
            max_concurrency: None,
            verify_weights: false,
            prefix_cache_memory_bytes: 0,
            prefix_cache_disk: None,
            prefix_cache_disk_limit_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB default
            prefix_cache_max_age: None,
            prefix_cache_drain_on_shutdown: None,
            prefix_cache_pool: None,
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
            max_context_override: None,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            scheduler_policy: PolicyPreset::Balanced,
            scheduler_terminal_value: None,
            scheduler_terminal_age_price: None,
            scheduler_checkpoint_extra_work_fraction: None,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: None,
            mtp_adaptive_verification_alpha: None,
            embedding_table_storage: None,
            embedding_table_cache_size: None,
            embedding_table_resident_scales: None,
            embedding_table_workers: None,
            hosts: Vec::new(),
            rendezvous: None,
            rank: None,
            agents_file: None,
            controller_key: None,
            stage_only: false,
            api_key: None,
            queue_capacity: 64,
            drain_timeout: Duration::from_secs(5),
        }
    }

    /// Resolve effective Tier 2 embedding table runtime configuration and validate constraints.
    pub fn embedding_table_config(&self) -> Result<EmbeddingTableRuntimeConfig, SuperalloyError> {
        let mut cfg = EmbeddingTableRuntimeConfig::default();
        if let Some(s) = self.embedding_table_storage {
            cfg.storage = s;
        }
        if let Some(sz) = self.embedding_table_cache_size {
            cfg.cache_size_bytes = sz;
        }
        if let Some(rs) = self.embedding_table_resident_scales {
            cfg.resident_scales = rs;
        }
        if let Some(w) = self.embedding_table_workers {
            cfg.worker_threads = w;
        }
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Active serving session wrapping a live [`EngineHandle`].
pub struct ServingSession {
    engine: EngineHandle,
}

impl ServingSession {
    /// Open, cryptographically verify, load zero-JIT onto Metal 4, and start the P-core worker.
    pub fn start(cfg: SessionConfig) -> Result<Self, SuperalloyError> {
        // Validate Tier 2 embedding table runtime configuration upfront.
        let _embedding_cfg = cfg.embedding_table_config()?;

        // Validate prefix-cache pool address (and probe local Unix broker socket when `unix:PATH`).
        if let Some(ref pool_addr) = cfg.prefix_cache_pool {
            match parse_pool_address_kind(pool_addr).map_err(SuperalloyError::Config)? {
                PoolAddress::Unix(sock_path) => {
                    #[cfg(unix)]
                    {
                        std::os::unix::net::UnixStream::connect(&sock_path).map_err(|e| {
                            SuperalloyError::Config(format!(
                                "failed to connect to temper prefix-cache pool at unix:{}: {e}",
                                sock_path.display()
                            ))
                        })?;
                    }
                    #[cfg(not(unix))]
                    {
                        return Err(SuperalloyError::Config(format!(
                            "unix prefix-cache pool `{}` is not supported on this OS",
                            sock_path.display()
                        )));
                    }
                }
                PoolAddress::TcpPlaintext(_) | PoolAddress::TcpTls(_) => {
                    // Validated syntax; remote TCP/TLS pool transport is wired in M4/M5 lattice.
                }
            }
        }

        // Validate multi-Mac `lattice` flag dependencies before opening the core.
        if (cfg.agents_file.is_some() || cfg.controller_key.is_some()) && cfg.hosts.is_empty() {
            return Err(SuperalloyError::Config(
                "--agents-file and --controller-key require --hosts".to_string(),
            ));
        }

        let verified = VerifiedCore::open(&cfg.ingot_path, &cfg.trust_store)?;

        // Reject multi-Mac lattice flags cleanly when the ingot has no multi-rank deployment.
        let requested_multi_rank = !cfg.hosts.is_empty()
            || cfg.rank.is_some()
            || cfg.rendezvous.is_some()
            || cfg.stage_only;
        if requested_multi_rank {
            let has_multi_rank = verified
                .deployments
                .iter()
                .any(|d| d.deployment.tensor_parallel > 1 || d.ranks.len() > 1);
            if !has_multi_rank {
                return Err(SuperalloyError::Config(
                    "multi-host lattice options (--hosts/--rank/--rendezvous/--stage-only) require a multi-rank deployment in the ingot (this ingot contains only single-rank deployments)".to_string(),
                ));
            }
            if let Some(rank_idx) = cfg.rank {
                let rank_exists = verified
                    .deployments
                    .iter()
                    .any(|d| d.ranks.iter().any(|r| r.rank as usize == rank_idx));
                if !rank_exists {
                    return Err(SuperalloyError::Config(format!(
                        "requested --rank {rank_idx} does not exist in any deployment of this ingot"
                    )));
                }
            }
            if cfg.stage_only {
                return Err(SuperalloyError::Config(
                    "--stage-only multi-Mac core distribution requires TB5 RDMA lattice agents (M4/M5)"
                        .to_string(),
                ));
            }
        }

        let claimed_ns = verified
            .core_body
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default();
        // Full streaming payload SHA-256 verification runs inside `NativeModel::load` when
        // `cfg.verify_weights == true` (even if `.verified` cache already exists).
        let authorized = verified.authorize(&claimed_ns, false)?;

        let load_cfg = ModelLoadConfig {
            device_ordinal: cfg.device_ordinal,
            deployment_id: None,
            rank: cfg.rank.unwrap_or(0) as u32,
            cache_dir: cfg.cache_dir.clone(),
            reserve_bytes_override: None,
            memory_limit: cfg.memory_limit,
            kv_cache_limit: cfg.kv_cache_limit,
            max_concurrency_override: cfg.max_concurrency,
            verify_weights: cfg.verify_weights,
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

        // Optional `temper` F_NOCACHE NVMe DiskStore (UMA-native: memory_bytes == 0; non-zero
        // `prefix_cache_memory_bytes` triggers the explicit UMA MemoryStore safety refusal).
        let disk_cfg = if cfg.prefix_cache_disk_limit_bytes > 0 {
            cfg.prefix_cache_disk.clone().map(|base_dir| DiskStoreConfig {
                base_dir,
                disk_limit_bytes: cfg.prefix_cache_disk_limit_bytes,
                max_wave_pages: 64,
                max_inflight_writes: 8,
            })
        } else {
            None
        };
        let host_store = if cfg.prefix_cache_memory_bytes > 0 || disk_cfg.is_some() {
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
            let has_spec = cfg.mtp_draft_tokens != Some(0)
                && serving.graphs.iter().any(|g| {
                    superalloy_ingot::proto::ProgramKind::try_from(g.kind)
                        == Ok(superalloy_ingot::proto::ProgramKind::Speculative)
                });
            let state_mode = if has_spec {
                StateMode::LearnedSpeculation
            } else {
                StateMode::Ordinary
            };
            let offload_id = OffloadIdentity::derive(&serving.model_id, state_mode);
            HostStoreBuilder::build(
                StoreConfig {
                    memory_bytes: cfg.prefix_cache_memory_bytes,
                    allow_non_uma_memory_store: false,
                    disk: disk_cfg,
                },
                offload_id,
                temper_geo,
            )?
        } else {
            None
        };

        let policy = PolicyConfig::for_preset(cfg.scheduler_policy).with_overrides(
            cfg.scheduler_terminal_value,
            cfg.scheduler_terminal_age_price,
            cfg.scheduler_checkpoint_extra_work_fraction,
            cfg.mtp_draft_tokens,
            cfg.mtp_adaptive_verification,
            cfg.mtp_adaptive_verification_alpha,
        );

        let engine = EngineHandle::start(
            model,
            tokenizer,
            chat_template,
            host_store,
            EngineConfig {
                queue_capacity: cfg.queue_capacity,
                policy,
                api_key: cfg.api_key,
                drain_timeout: cfg
                    .prefix_cache_drain_on_shutdown
                    .unwrap_or(cfg.drain_timeout),
                served_model_name: cfg.served_model_name,
                mtp_draft_tokens: cfg.mtp_draft_tokens,
                mtp_adaptive_verification: cfg.mtp_adaptive_verification,
                mtp_adaptive_verification_alpha: cfg.mtp_adaptive_verification_alpha,
                prefix_cache_memory_bytes: cfg.prefix_cache_memory_bytes,
                prefix_cache_disk_limit_bytes: cfg.prefix_cache_disk_limit_bytes,
                prefix_cache_max_age: cfg.prefix_cache_max_age,
                prefix_cache_drain_on_shutdown: cfg.prefix_cache_drain_on_shutdown,
                prefix_cache_pool: cfg.prefix_cache_pool,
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

/// Inspect a signed ingot container with optional Tier 2 detail sections (`--memory-map`,
/// `--graphs`, `--frontend`, `--all`) as JSON.
pub fn inspect_ingot_json_with_options(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
    options: InspectOptions,
) -> Result<String, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(inspect_json_with_options(&verified, options)?)
}

/// Build a structured [`InspectReport`] for a verified ingot with optional Tier 2 sections.
pub fn build_ingot_inspect_report(
    path: impl AsRef<Path>,
    trust: &PublisherTrustStore,
    options: InspectOptions,
) -> Result<InspectReport, SuperalloyError> {
    let verified = VerifiedCore::open(path, trust)?;
    Ok(build_inspect_report_with_options(&verified, options)?)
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
