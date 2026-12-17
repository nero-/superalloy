//! `superalloy` zero-Python Metal 4 inference CLI (`run`, `inspect`, `sign`, `doctor`,
//! `models`, `trust`).
//!
//! Strictly ZERO environment-variable behavior toggles — all configuration comes from explicit
//! CLI arguments or on-disk config/trust files (`~/.config/superalloy/config.toml`).

use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use clap::{Args, Parser, Subcommand, ValueEnum};
use superalloy::{
    build_ingot_inspect_report, default_cache_dir, default_trust_path,
    inspect_ingot_json_with_options, inspect_unverified_claim, parse_public_key, run_doctor,
    sign_ingot_file, ModelCacheManager, ServingSession, SessionConfig, SuperalloyConfig,
    SuperalloyError, TrustManager,
};
use superalloy_forge::{
    parse_drain_on_shutdown, parse_duration, parse_pool_address, parse_size,
    EmbeddingTableStorage, KvCacheLimit, MemoryLimit, ModelInfo, PolicyPreset,
    DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::{InspectOptions, PublisherProfile};

const DEFAULT_DISK_CACHE_LIMIT_BYTES: u64 = 16 * 1024 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CliOptionalDuration(Option<Duration>);

fn parse_cli_duration(text: &str) -> Result<CliOptionalDuration, String> {
    parse_duration(text).map(CliOptionalDuration)
}

fn parse_cli_drain_on_shutdown(text: &str) -> Result<CliOptionalDuration, String> {
    parse_drain_on_shutdown(text).map(CliOptionalDuration)
}

fn parse_served_model_name(value: &str) -> Result<String, String> {
    if value.trim().is_empty() {
        Err("served model name must not be empty".into())
    } else {
        Ok(value.to_owned())
    }
}

fn parse_scheduler_coefficient(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| "scheduler coefficient must be finite and nonnegative".into())
}

fn parse_checkpoint_extra_work_fraction(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(value_ref(v)))
        .ok_or_else(|| {
            "checkpoint extra work fraction must be finite and between zero and one".into()
        })
}

#[inline]
fn value_ref(v: &f64) -> &f64 {
    v
}

fn parse_verification_alpha(value: &str) -> Result<f64, String> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| "adaptive verification alpha must be finite and greater than zero".into())
}

fn parse_embedding_workers(value: &str) -> Result<usize, String> {
    match value.trim() {
        "1" => Ok(1),
        "2" => Ok(2),
        "4" => Ok(4),
        "8" => Ok(8),
        _ => Err("embedding table workers must be 1, 2, 4, or 8".into()),
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "superalloy",
    version,
    about = "Native Metal 4 inference engine for Apple Silicon (zero-Python runtime)"
)]
struct Cli {
    /// Path to TOML configuration file [default: ~/.config/superalloy/config.toml if present].
    #[arg(long, global = true, value_name = "PATH")]
    config: Option<PathBuf>,

    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Serve a verified signed ingot core over HTTP / SSE / WebSocket.
    Run(RunArgs),
    /// Verify and inspect a signed ingot core's contract, deployments, and allocations.
    Inspect(InspectArgs),
    /// Sign or re-sign an ingot core with an Ed25519 private key (PKCS#8 PEM or 64-hex seed).
    Sign(SignArgs),
    /// Run Apple Silicon OS (`flux`) and Metal 4 GPU (`quench`) readiness diagnostics.
    Doctor(DoctorArgs),
    /// Inspect, verify, or garbage-collect the local `.verified` core blob cache.
    Models(ModelsArgs),
    /// Manage trusted publisher keys and revocations in `publisher.json`.
    Trust(TrustArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CliSchedulerPolicy {
    Balanced,
    Throughput,
}

impl From<CliSchedulerPolicy> for PolicyPreset {
    fn from(v: CliSchedulerPolicy) -> Self {
        match v {
            CliSchedulerPolicy::Balanced => PolicyPreset::Balanced,
            CliSchedulerPolicy::Throughput => PolicyPreset::Throughput,
        }
    }
}

#[derive(Debug, Args)]
struct RunArgs {
    /// Path to a packed `.safetensors` ingot file or directory ingot.
    ingot_path: PathBuf,

    /// Bind host address [default: server.host, else 127.0.0.1].
    #[arg(long, value_name = "ADDR", help_heading = "Serving options")]
    host: Option<IpAddr>,

    /// Bind TCP port [default: server.port, else 8080].
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    port: Option<u16>,

    /// Replace the core's serving alias advertised in `/v1/models`; the canonical model ID remains accepted.
    #[arg(
        long,
        value_name = "ALIAS",
        value_parser = parse_served_model_name,
        help_heading = "Serving options"
    )]
    served_model_name: Option<String>,

    /// Per-device UMA serving memory: occupied size (`36G`), free reserve (`-8G`), or working-set fraction (`0.8`).
    #[arg(
        long,
        allow_hyphen_values = true,
        value_name = "LIMIT",
        help_heading = "Serving options"
    )]
    memory_limit: Option<MemoryLimit>,

    /// Limit KV capacity by available memory, one context, or context times concurrency [default: memory].
    #[arg(long, value_name = "MODE", help_heading = "Serving options")]
    kv_cache_limit: Option<KvCacheLimit>,

    /// Maximum simultaneous active requests (`1..=contract.max_active`).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    max_concurrency: Option<NonZeroU32>,

    /// Verify streaming SHA-256 of every stored payload before loading GPU resources.
    #[arg(long, default_value_t = false, help_heading = "Serving options")]
    verify_weights: bool,

    /// Optional Bearer / `x-api-key` authentication token required on API routes.
    #[arg(long, value_name = "TOKEN", help_heading = "Serving options")]
    api_key: Option<String>,

    /// File containing the serving API key; overrides `[server].api_key`, including with an empty file.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    api_key_file: Option<PathBuf>,

    /// Path to offline `publisher.json` trust store.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    trust_file: Option<PathBuf>,

    /// Path to `.verified` content-addressed blob & archive cache directory.
    #[arg(long, value_name = "PATH", help_heading = "Serving options")]
    cache_dir: Option<PathBuf>,

    /// Ops per Metal 4 command buffer split (`250` default from M0.4; `0` = single CB).
    #[arg(long, default_value_t = DEFAULT_OPS_PER_CB_SPLIT, help_heading = "Serving options")]
    cb_split: u32,

    /// Qualification mode: overwrite all `ScratchArena` bytes with `0x7FC0_DEAD` before every step.
    #[arg(long, default_value_t = false, help_heading = "Serving options")]
    poison_scratch: bool,

    /// Override maximum sequence context length (bounded by contract `max_sequence_tokens` and live KV pages).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    max_context: Option<u64>,

    /// Minimum cached KV tokens required per active request slot in default memory mode.
    #[arg(long, default_value_t = DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, help_heading = "Serving options")]
    min_cached_tokens_per_active: u64,

    /// Metal device ordinal (`0` = system default GPU).
    #[arg(long, value_name = "N", help_heading = "Serving options")]
    device: Option<u32>,

    /// Favor token throughput or balance it with output cadence [default: balanced].
    #[arg(long, value_enum, help_heading = "Scheduler options")]
    scheduler_policy: Option<CliSchedulerPolicy>,

    /// Value per terminal retirement in prompt-token units [default: 256].
    #[arg(
        long,
        value_name = "VALUE",
        value_parser = parse_scheduler_coefficient,
        help_heading = "Scheduler options"
    )]
    scheduler_terminal_value: Option<f64>,

    /// Terminal waiting cost in value/ms², independent of output cadence [default: 1].
    #[arg(
        long,
        value_name = "PRICE",
        value_parser = parse_scheduler_coefficient,
        help_heading = "Scheduler options"
    )]
    scheduler_terminal_age_price: Option<f64>,

    /// Extra checkpoint work as a fraction of prefill work (`0.0..=1.0`, default `0.05`; `0` disables).
    #[arg(
        long,
        value_name = "FRACTION",
        value_parser = parse_checkpoint_extra_work_fraction,
        help_heading = "Scheduler options"
    )]
    scheduler_checkpoint_extra_work_fraction: Option<f64>,

    /// Maximum drafts per round; `0` disables speculation at runtime [default: core setting].
    #[arg(long, value_name = "N", help_heading = "Speculation options")]
    mtp_draft_tokens: Option<usize>,

    /// Adapt verification width to acceptance estimates and execution cost [default: enabled].
    #[arg(
        long,
        overrides_with = "no_mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    mtp_adaptive_verification: bool,

    /// Disable adaptive speculative fallback; always execute compiled speculative program when active.
    #[arg(
        long,
        overrides_with = "mtp_adaptive_verification",
        help_heading = "Speculation options"
    )]
    no_mtp_adaptive_verification: bool,

    /// Exponent on completed prefix-survival scores; `< 1.0` favors longer speculative prefixes [default: 1.0].
    #[arg(
        long,
        value_name = "ALPHA",
        value_parser = parse_verification_alpha,
        help_heading = "Speculation options"
    )]
    mtp_adaptive_verification_alpha: Option<f64>,

    /// Warm host memory for prefix checkpoints, e.g. `16G`; `0` disables [default: 0 on Apple Silicon UMA].
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_memory: Option<u64>,

    /// Optional `F_NOCACHE` NVMe prefix-cache directory (`superalloy-temper`).
    #[arg(long, value_name = "DIR", help_heading = "Prefix cache options")]
    prefix_cache_disk: Option<PathBuf>,

    /// Disk retention limit for `--prefix-cache-disk`, e.g. `100G`; `0` disables [default: 16GiB].
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_disk_limit: Option<u64>,

    /// Backward-compatible GiB disk budget for `--prefix-cache-disk` (prefer `--prefix-cache-disk-limit`).
    #[arg(long, value_name = "GIB", help_heading = "Prefix cache options")]
    prefix_cache_disk_limit_gib: Option<u64>,

    /// Expire host prefix-cache records since last use (`off`, `90s`, `2m`, `1h`, `1d`).
    #[arg(
        long,
        value_name = "DURATION|off",
        value_parser = parse_cli_duration,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_max_age: Option<CliOptionalDuration>,

    /// Drain prefix cache on shutdown (`on` = 60s, `off`, or duration like `90s`/`2m`).
    #[arg(
        long,
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "on",
        value_name = "DURATION|on|off",
        value_parser = parse_cli_drain_on_shutdown,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_drain_on_shutdown: Option<CliOptionalDuration>,

    /// Share prefix checkpoints at `unix:PATH`, plain TCP `HOST:PORT`, or TLS `tls:HOST:PORT`.
    #[arg(
        long,
        value_name = "ADDRESS",
        value_parser = parse_pool_address,
        help_heading = "Prefix cache options"
    )]
    prefix_cache_pool: Option<String>,

    /// Storage tier for auxiliary embedding tables (PLE/Engram): `disk` or `ram`.
    #[arg(long, value_name = "MODE", help_heading = "Embedding table options")]
    embedding_table_storage: Option<EmbeddingTableStorage>,

    /// Per-host RAM budget for disk-backed embedding rows, e.g. `1GiB`; `0` disables.
    #[arg(
        long,
        value_name = "SIZE",
        value_parser = parse_size,
        help_heading = "Embedding table options"
    )]
    embedding_table_cache_size: Option<u64>,

    /// Retain embedding scales in host RAM while weights remain on disk.
    #[arg(
        long,
        overrides_with = "no_embedding_table_resident_scales",
        help_heading = "Embedding table options"
    )]
    embedding_table_resident_scales: bool,

    /// Read embedding scales from disk instead of retaining them in host RAM.
    #[arg(
        long,
        overrides_with = "embedding_table_resident_scales",
        help_heading = "Embedding table options"
    )]
    no_embedding_table_resident_scales: bool,

    /// Disk gather workers per embedding table (`1`, `2`, `4`, or `8`).
    #[arg(
        long,
        value_name = "N",
        value_parser = parse_embedding_workers,
        help_heading = "Embedding table options"
    )]
    embedding_table_workers: Option<usize>,

    /// Peer hosts for multi-Mac `lattice` execution in rank order (rank 0 runs locally).
    #[arg(
        long,
        value_name = "HOST[,HOST...]",
        value_delimiter = ',',
        help_heading = "Multi-host options"
    )]
    hosts: Vec<String>,

    /// Rank zero's rendezvous address (`HOST:PORT`).
    #[arg(long, value_name = "HOST:PORT", help_heading = "Multi-host options")]
    rendezvous: Option<String>,

    /// This host's rank of a multi-host core.
    #[arg(long, value_name = "N", help_heading = "Multi-host options")]
    rank: Option<usize>,

    /// Paired `lattice` agent registry file (requires `--hosts`).
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    agents_file: Option<PathBuf>,

    /// Paired `lattice` controller key file (requires `--hosts`).
    #[arg(
        long,
        value_name = "PATH",
        requires = "hosts",
        help_heading = "Multi-host options"
    )]
    controller_key: Option<PathBuf>,

    /// Distribute and verify multi-host rank cores, then exit before GPU initialization.
    #[arg(long, default_value_t = false, help_heading = "Multi-host options")]
    stage_only: bool,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Path to a packed `.safetensors` ingot file or directory ingot.
    ingot_path: PathBuf,
    /// Emit machine-readable JSON inspection output.
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Disable terminal styling in human-readable output.
    #[arg(long, default_value_t = false, conflicts_with = "json")]
    plain: bool,
    /// Include allocation addresses, dynamic sizing groups, and tensor descriptors.
    #[arg(long, default_value_t = false)]
    memory_map: bool,
    /// Include graph capacities, speculative widths, and binding counts.
    #[arg(long, default_value_t = false)]
    graphs: bool,
    /// Include vocab, sampling defaults, parser, vision, assets, and auxiliary table details.
    #[arg(long, default_value_t = false)]
    frontend: bool,
    /// Include every detail section (`--memory-map`, `--graphs`, `--frontend`).
    #[arg(long, default_value_t = false)]
    all: bool,
    /// Path to offline `publisher.json` trust store.
    #[arg(long)]
    trust_file: Option<PathBuf>,
    /// Read unverified claims only (skips Ed25519 signature verification).
    #[arg(long, alias = "unverified", default_value_t = false)]
    unverified_claim: bool,
}

#[derive(Debug, Args)]
struct SignArgs {
    /// Input ingot path (packed `.safetensors` or directory ingot).
    ingot_path: PathBuf,
    /// Path to Ed25519 private signing key (PKCS#8 PEM or 64-char hex seed).
    #[arg(long)]
    key: PathBuf,
    /// Output path for signed ingot (defaults to overwriting `ingot_path` via temp file).
    #[arg(long)]
    output: Option<PathBuf>,
    /// Optional publisher namespace override.
    #[arg(long)]
    namespace: Option<String>,
    /// Mark signed core as a development build.
    #[arg(long)]
    development: Option<bool>,
}

#[derive(Debug, Args)]
struct DoctorArgs {
    /// Emit JSON hardware report.
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Metal device ordinal to probe.
    #[arg(long, default_value_t = 0)]
    device: u32,
}

#[derive(Debug, Args)]
struct ModelsArgs {
    #[command(subcommand)]
    action: ModelsAction,
}

#[derive(Debug, Subcommand)]
enum ModelsAction {
    /// List cached `.verified` model entries.
    List {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Cryptographically re-verify every cached entry against `publisher.json`.
    Verify {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long)]
        trust_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Garbage-collect unreferenced blobs and stale staging entries.
    Gc {
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Debug, Args)]
struct TrustArgs {
    #[command(subcommand)]
    action: TrustAction,
}

#[derive(Debug, Subcommand)]
enum TrustAction {
    /// List trusted publishers and revoked key fingerprints.
    List {
        #[arg(long)]
        trust_file: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Add a trusted Ed25519 publisher key to `publisher.json`.
    Add {
        #[arg(long)]
        name: String,
        #[arg(long)]
        namespace: String,
        /// 64-char hex Ed25519 public key or PEM string.
        #[arg(long)]
        public_key: String,
        #[arg(long, default_value_t = false)]
        development: bool,
        #[arg(long)]
        trust_file: Option<PathBuf>,
    },
    /// Revoke a 64-char SHA-256 key fingerprint in `publisher.json`.
    Revoke {
        fingerprint_hex: String,
        #[arg(long)]
        trust_file: Option<PathBuf>,
    },
}

fn load_config(path: Option<&PathBuf>) -> Result<SuperalloyConfig, SuperalloyError> {
    match path {
        Some(p) => SuperalloyConfig::load_file(p),
        None => SuperalloyConfig::load_optional_default(),
    }
}

fn resolve_api_key(
    cli_api_key: Option<&String>,
    cli_api_key_file: Option<&PathBuf>,
    file_cfg: &SuperalloyConfig,
) -> Result<Option<String>, SuperalloyError> {
    if let Some(key) = cli_api_key {
        return Ok(if key.is_empty() {
            None
        } else {
            Some(key.clone())
        });
    }
    if let Some(path) = cli_api_key_file.or(file_cfg.api_key_file.as_ref()) {
        let raw = fs::read_to_string(path).map_err(|e| {
            SuperalloyError::Config(format!(
                "failed to read --api-key-file `{}`: {e}",
                path.display()
            ))
        })?;
        let trimmed = raw.trim_end_matches(&['\r', '\n'][..]);
        return Ok(if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        });
    }
    Ok(file_cfg.api_key.clone())
}

fn resolve_run_config(
    args: &RunArgs,
    file_cfg: &SuperalloyConfig,
    trust_store: superalloy_ingot::PublisherTrustStore,
) -> Result<(SessionConfig, SocketAddr), SuperalloyError> {
    let cache_dir = args
        .cache_dir
        .clone()
        .or_else(|| file_cfg.cache_dir.clone())
        .unwrap_or_else(default_cache_dir);

    let mut cfg = SessionConfig::new(args.ingot_path.clone(), trust_store, cache_dir);
    cfg.device_ordinal = args.device.or(file_cfg.device).unwrap_or(0);
    cfg.memory_limit = args.memory_limit.or(file_cfg.memory_limit);
    cfg.kv_cache_limit = args
        .kv_cache_limit
        .or(file_cfg.kv_cache_limit)
        .unwrap_or(KvCacheLimit::Memory);
    cfg.served_model_name = args
        .served_model_name
        .clone()
        .or_else(|| file_cfg.served_model_name.clone());
    cfg.max_concurrency = args
        .max_concurrency
        .map(NonZeroU32::get)
        .or(file_cfg.max_concurrency);
    cfg.verify_weights = args.verify_weights;
    cfg.ops_per_cb_split = args.cb_split;
    cfg.poison_scratch = args.poison_scratch;
    cfg.max_context_override = args.max_context.or(file_cfg.max_context);
    cfg.min_cached_tokens_per_active = args.min_cached_tokens_per_active;

    cfg.scheduler_policy = args
        .scheduler_policy
        .map(PolicyPreset::from)
        .or(file_cfg.scheduler_policy)
        .unwrap_or(PolicyPreset::Balanced);
    cfg.scheduler_terminal_value = args
        .scheduler_terminal_value
        .or(file_cfg.scheduler_terminal_value);
    cfg.scheduler_terminal_age_price = args
        .scheduler_terminal_age_price
        .or(file_cfg.scheduler_terminal_age_price);
    cfg.scheduler_checkpoint_extra_work_fraction = args
        .scheduler_checkpoint_extra_work_fraction
        .or(file_cfg.scheduler_checkpoint_extra_work_fraction);

    cfg.mtp_draft_tokens = args.mtp_draft_tokens.or(file_cfg.mtp_draft_tokens);
    cfg.mtp_adaptive_verification = if args.mtp_adaptive_verification {
        Some(true)
    } else if args.no_mtp_adaptive_verification {
        Some(false)
    } else {
        file_cfg.mtp_adaptive_verification
    };
    cfg.mtp_adaptive_verification_alpha = args
        .mtp_adaptive_verification_alpha
        .or(file_cfg.mtp_adaptive_verification_alpha);

    cfg.prefix_cache_memory_bytes = args
        .prefix_cache_memory
        .or(file_cfg.prefix_cache_memory)
        .unwrap_or(0);
    cfg.prefix_cache_disk = args
        .prefix_cache_disk
        .clone()
        .or_else(|| file_cfg.prefix_cache_disk.clone())
        .or_else(|| file_cfg.prefix_cache_path.clone());
    cfg.prefix_cache_disk_limit_bytes = args
        .prefix_cache_disk_limit
        .or_else(|| {
            args.prefix_cache_disk_limit_gib
                .map(|g| g.saturating_mul(1024 * 1024 * 1024))
        })
        .or(file_cfg.prefix_cache_disk_limit)
        .unwrap_or(DEFAULT_DISK_CACHE_LIMIT_BYTES);
    cfg.prefix_cache_max_age = match args.prefix_cache_max_age {
        Some(CliOptionalDuration(d)) => d,
        None => file_cfg.prefix_cache_max_age.flatten(),
    };
    cfg.prefix_cache_drain_on_shutdown = match args.prefix_cache_drain_on_shutdown {
        Some(CliOptionalDuration(d)) => d,
        None => file_cfg.prefix_cache_drain_on_shutdown.flatten(),
    };
    cfg.prefix_cache_pool = args
        .prefix_cache_pool
        .clone()
        .or_else(|| file_cfg.prefix_cache_pool.clone());

    cfg.embedding_table_storage = args
        .embedding_table_storage
        .or(file_cfg.embedding_table_storage);
    cfg.embedding_table_cache_size = args
        .embedding_table_cache_size
        .or(file_cfg.embedding_table_cache_size);
    cfg.embedding_table_resident_scales = if args.embedding_table_resident_scales {
        Some(true)
    } else if args.no_embedding_table_resident_scales {
        Some(false)
    } else {
        file_cfg.embedding_table_resident_scales
    };
    cfg.embedding_table_workers = args
        .embedding_table_workers
        .or(file_cfg.embedding_table_workers);

    cfg.hosts = args.hosts.clone();
    cfg.rendezvous = args.rendezvous.clone();
    cfg.rank = args.rank;
    cfg.agents_file = args.agents_file.clone();
    cfg.controller_key = args.controller_key.clone();
    cfg.stage_only = args.stage_only;

    cfg.api_key = resolve_api_key(args.api_key.as_ref(), args.api_key_file.as_ref(), file_cfg)?;

    let host = args
        .host
        .or(file_cfg.host)
        .unwrap_or(IpAddr::V4(Ipv4Addr::LOCALHOST));
    let port = args.port.or(file_cfg.port).unwrap_or(8080);
    Ok((cfg, SocketAddr::new(host, port)))
}

fn format_startup_summary(info: &ModelInfo, addr: SocketAddr) -> String {
    let alias_display = info
        .served_model_name
        .as_deref()
        .unwrap_or("(none)");
    let mem_display = info
        .memory_limit
        .map(|m| m.to_string())
        .unwrap_or_else(|| "default".to_string());
    let total_kv_tokens = (info.total_kv_pages as u64).saturating_mul(info.page_tokens as u64);
    let adaptive_str = if info.mtp_adaptive_verification {
        "adaptive"
    } else {
        "fixed"
    };
    format!(
        "superalloy serving `{}` (model={}, alias={}) on http://{addr} | max_ctx={} | kv={} pages x {} tok = {} tokens (mode={}, mem={}) | spec={} (draft_tokens={}, {}) | max_concurrency={}",
        info.primary_model_id(),
        info.model_id,
        alias_display,
        info.effective_max_context,
        info.total_kv_pages,
        info.page_tokens,
        total_kv_tokens,
        info.kv_cache_limit,
        mem_display,
        info.speculative_method,
        info.draft_tokens,
        adaptive_str,
        info.max_active,
    )
}

fn heading(title: &str, plain: bool) -> String {
    if plain {
        format!("{title}:")
    } else {
        format!("=== {title} ===")
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    // Raise macOS soft RLIMIT_NOFILE (default 256 in Terminal) so directory ingots with
    // 1,500+ companion safetensors files open cleanly even when launched via llama-swap.
    let _ = superalloy::raise_nofile_limit(65_536);
    let cli = Cli::parse();
    match dispatch(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn dispatch(cli: Cli) -> Result<(), SuperalloyError> {
    let file_cfg = load_config(cli.config.as_ref())?;
    match cli.command {
        Command::Run(args) => {
            let trust_path = args
                .trust_file
                .clone()
                .or_else(|| file_cfg.trust_file.clone())
                .unwrap_or_else(default_trust_path);
            let trust_store = TrustManager::new(trust_path).load_store()?;
            let (cfg, addr) = resolve_run_config(&args, &file_cfg, trust_store)?;

            let session = ServingSession::start(cfg)?;
            eprintln!("{}", format_startup_summary(&session.engine().info, addr));
            session.serve(addr).await?;
            Ok(())
        }
        Command::Inspect(args) => {
            if args.unverified_claim {
                let claim = inspect_unverified_claim(&args.ingot_path)?;
                if args.json {
                    println!("{}", serde_json::to_string_pretty(&claim)?);
                } else {
                    println!("Model:      {}", claim.model_identity);
                    println!("Namespace:  {}", claim.namespace);
                    println!("Hardware:   {}", claim.hardware_identity);
                    println!("Core ID:    {}", claim.core_id_hex);
                    println!("Signer FP:  {}", claim.signer_fingerprint_hex);
                    println!("Verified:   false (unverified claim only)");
                }
                return Ok(());
            }

            let options = InspectOptions {
                memory_map: args.memory_map,
                graphs: args.graphs,
                frontend: args.frontend,
                all: args.all,
            };
            let trust_path = args
                .trust_file
                .or_else(|| file_cfg.trust_file.clone())
                .unwrap_or_else(default_trust_path);
            let trust_store = TrustManager::new(trust_path).load_store()?;
            if args.json {
                let json_out =
                    inspect_ingot_json_with_options(&args.ingot_path, &trust_store, options)?;
                println!("{json_out}");
                return Ok(());
            }

            let report = build_ingot_inspect_report(&args.ingot_path, &trust_store, options)?;
            let plain = args.plain;
            println!("Verified:   {}", report.verified);
            println!("Form:       {}", report.container_form);
            println!("Model:      {}", report.claim.model_identity);
            println!("Namespace:  {}", report.claim.namespace);
            println!("Hardware:   {}", report.claim.hardware_identity);
            println!("Core ID:    {}", report.claim.core_id_hex);
            println!("Deployments ({}):", report.deployments.len());
            for d in &report.deployments {
                println!(
                    "  - {} (tp={}, max_active={}, max_seq={}, page_tokens={}, T={}, spec={}/{})",
                    d.deployment_id,
                    d.tensor_parallel,
                    d.max_active,
                    d.max_sequence_tokens,
                    d.page_tokens,
                    d.resolved_completion_token_capacity,
                    d.speculative.method,
                    d.speculative.draft_tokens,
                );

                if options.include_memory_map() {
                    println!("  {}", heading("Memory Map", plain));
                    for r in &d.ranks {
                        println!(
                            "    Rank {}: {} allocations, {} initializers, {} executables",
                            r.rank,
                            r.allocation_count,
                            r.initializer_count,
                            r.executable_resource_count
                        );
                        for (cls, bytes) in &r.bytes_by_storage_class {
                            println!("      class {cls}: {bytes} B");
                        }
                        if let Some(allocs) = &r.allocations {
                            for a in allocs {
                                if let Some(dg) = &a.dynamic_group {
                                    println!(
                                        "      [id={}] {} ({}, dynamic={} unit={}B max={})",
                                        a.id,
                                        a.name,
                                        a.storage_class,
                                        dg,
                                        a.dynamic_unit_bytes.unwrap_or(0),
                                        a.dynamic_maximum.unwrap_or(0)
                                    );
                                } else {
                                    println!(
                                        "      [id={}] {} ({}, {} B, align={}, relocs={}, inits={})",
                                        a.id,
                                        a.name,
                                        a.storage_class,
                                        a.nbytes,
                                        a.alignment,
                                        a.relocation_count,
                                        a.initializer_count
                                    );
                                }
                            }
                        }
                    }
                    if let Some(tensors) = &d.tensors {
                        println!("    Tensors ({}):", tensors.len());
                        for t in tensors {
                            println!(
                                "      [id={}] {} dtype={} dims={:?} alloc={} off={} scales={}",
                                t.id,
                                t.name,
                                t.dtype,
                                t.dimensions,
                                t.data_allocation_id,
                                t.data_byte_offset,
                                t.has_scale_plane
                            );
                        }
                    }
                }

                if options.include_graphs() {
                    if let Some(graphs) = &d.graphs {
                        println!("  {}", heading("Graphs", plain));
                        for g in graphs {
                            println!(
                                "    - {} kind={} batch={} tok={} prefill={} packed={} draft={:?} verify={:?} inputs={} bindings={}",
                                g.name,
                                g.kind,
                                g.batch_capacity,
                                g.token_capacity,
                                g.prefill_capacity,
                                g.packed_token_capacity,
                                g.draft_tokens,
                                g.verify_tokens,
                                g.input_count,
                                g.arg_binding_count
                            );
                        }
                    }
                }

                if options.include_frontend() {
                    if let Some(fe) = &d.frontend {
                        println!("  {}", heading("Frontend", plain));
                        if let Some(v) = &fe.vocab {
                            println!(
                                "    Vocab:      {} (input={}, eos={:?})",
                                v.vocabulary, v.input_vocabulary, v.eos_token_ids
                            );
                        }
                        if let Some(s) = &fe.sampling_defaults {
                            println!(
                                "    Sampling:   temp={} top_k={} top_p={} min_p={} rep={}",
                                s.temperature, s.top_k, s.top_p, s.min_p, s.repetition_penalty
                            );
                        }
                        if let Some(vis) = &fe.vision {
                            println!(
                                "    Vision:     enabled={} max_images={} slots={}",
                                vis.is_vision_enabled(),
                                vis.max_images,
                                vis.feature_slots
                            );
                        }
                        if let Some(fc) = &fe.frontend_contract {
                            println!(
                                "    Parsers:    tools={} reasoning={} assistant_marker={:?}",
                                fc.tools.is_some(),
                                fc.reasoning.is_some(),
                                fc.assistant_marker
                            );
                        }
                        if !fe.embedding_tables.is_empty() {
                            println!("    Embedding tables ({}):", fe.embedding_tables.len());
                            for et in &fe.embedding_tables {
                                println!(
                                    "      [id={}] {} rows={} width={} scale_block={}",
                                    et.id, et.name, et.rows, et.embedding_width, et.scale_block
                                );
                            }
                        }
                        if !fe.asset_names.is_empty() {
                            println!("    Assets:     {}", fe.asset_names.join(", "));
                        }
                    }
                }
            }
            Ok(())
        }
        Command::Sign(args) => {
            let output = args.output.unwrap_or_else(|| args.ingot_path.clone());
            let fp = sign_ingot_file(
                &args.ingot_path,
                &args.key,
                &output,
                args.namespace.as_deref(),
                args.development,
            )?;
            println!(
                "Signed `{}` -> `{}` (signer fingerprint: {fp})",
                args.ingot_path.display(),
                output.display()
            );
            Ok(())
        }
        Command::Doctor(args) => {
            let report = run_doctor(args.device)?;
            if args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("Superalloy Hardware Doctor");
                println!("  Ready:              {}", report.ready);
                println!("  macOS Build:        {}", report.host.macos_build);
                println!("  CPU Logical Cores:  {}", report.host.cpu_logical_cores);
                println!(
                    "  Physical Memory:    {:.2} GiB",
                    (report.host.physical_memory_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
                );
                println!("  16 KiB Page Size:   {}", report.page_size_16k_verified);
                println!(
                    "  Metal Device [{}]:   {}",
                    report.device_ordinal, report.metal_device.name
                );
                println!("  Metal 4 Supported:  {}", report.metal_device.supports_metal4);
                println!(
                    "  Apple10 NAX:        {}",
                    report.metal_device.supports_apple10_nax
                );
                println!(
                    "  Working Set Max:    {:.2} GiB",
                    (report.metal_device.recommended_max_working_set_bytes as f64)
                        / (1024.0 * 1024.0 * 1024.0)
                );
                println!(
                    "  Timestamp Freq:     {} Hz",
                    report.metal_device.timestamp_frequency_hz
                );
                for note in &report.notes {
                    println!("  Note:               {note}");
                }
            }
            Ok(())
        }
        Command::Models(args) => match args.action {
            ModelsAction::List { cache_dir, json } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let mgr = ModelCacheManager::open(dir)?;
                let entries = mgr.list_models()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&entries)?);
                } else if entries.is_empty() {
                    println!("No cached models.");
                } else {
                    for e in entries {
                        println!(
                            "{}/{}  verified={}  core_id={}",
                            e.model_key,
                            e.entry_id,
                            e.verified_marker_present,
                            e.core_id_hex.as_deref().unwrap_or("-")
                        );
                    }
                }
                Ok(())
            }
            ModelsAction::Verify {
                cache_dir,
                trust_file,
                json,
            } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let trust_path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let trust = TrustManager::new(trust_path).load_store()?;
                let mgr = ModelCacheManager::open(dir)?;
                let results = mgr.verify_all(&trust)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&results)?);
                } else {
                    for r in &results {
                        if r.ok {
                            println!("OK   {}/{}", r.model_key, r.entry_id);
                        } else {
                            println!(
                                "FAIL {}/{}: {}",
                                r.model_key,
                                r.entry_id,
                                r.error.as_deref().unwrap_or("unknown error")
                            );
                        }
                    }
                }
                Ok(())
            }
            ModelsAction::Gc { cache_dir, json } => {
                let dir = cache_dir
                    .or_else(|| file_cfg.cache_dir.clone())
                    .unwrap_or_else(default_cache_dir);
                let mgr = ModelCacheManager::open(dir)?;
                let report = mgr.gc()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "GC complete: removed {} blobs, {} staging entries, reclaimed {} bytes",
                        report.removed_blobs,
                        report.removed_staging_entries,
                        report.reclaimed_bytes
                    );
                }
                Ok(())
            }
        },
        Command::Trust(args) => match args.action {
            TrustAction::List { trust_file, json } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let doc = TrustManager::new(path).list_publishers()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&doc)?);
                } else {
                    println!("Trusted publishers ({}):", doc.publishers.len());
                    for p in &doc.publishers {
                        println!(
                            "  - {} (namespace={}, dev={}, fp={})",
                            p.name,
                            p.namespace,
                            p.development,
                            hex::encode(p.fingerprint())
                        );
                    }
                    if !doc.revoked_fingerprints.is_empty() {
                        println!("Revoked fingerprints ({}):", doc.revoked_fingerprints.len());
                        for fp in &doc.revoked_fingerprints {
                            println!("  - {fp}");
                        }
                    }
                }
                Ok(())
            }
            TrustAction::Add {
                name,
                namespace,
                public_key,
                development,
                trust_file,
            } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                let pk = parse_public_key(&public_key)?;
                let fp = TrustManager::new(path).add_publisher(PublisherProfile {
                    name,
                    namespace,
                    public_key: pk,
                    development,
                })?;
                println!("Added trusted publisher key (fingerprint: {fp})");
                Ok(())
            }
            TrustAction::Revoke {
                fingerprint_hex,
                trust_file,
            } => {
                let path = trust_file
                    .or_else(|| file_cfg.trust_file.clone())
                    .unwrap_or_else(default_trust_path);
                TrustManager::new(path).revoke_fingerprint(&fingerprint_hex)?;
                println!("Revoked fingerprint {fingerprint_hex}");
                Ok(())
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use superalloy_ingot::PublisherTrustStore;

    #[test]
    fn cli_parses_all_tier1_and_tier2_flags_cleanly() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "--config",
            "/tmp/superalloy.toml",
            "run",
            "/tmp/core.safetensors",
            "--host",
            "127.0.0.1",
            "--port",
            "8090",
            "--served-model-name",
            "model-prod",
            "--memory-limit",
            "-12G",
            "--kv-cache-limit",
            "concurrency",
            "--max-concurrency",
            "4",
            "--verify-weights",
            "--api-key-file",
            "/tmp/api.key",
            "--mtp-draft-tokens",
            "3",
            "--no-mtp-adaptive-verification",
            "--mtp-adaptive-verification-alpha",
            "0.75",
            "--prefix-cache-memory",
            "0",
            "--prefix-cache-disk",
            "/tmp/temper",
            "--prefix-cache-disk-limit",
            "100G",
            "--prefix-cache-max-age",
            "2h",
            "--prefix-cache-drain-on-shutdown=90s",
            "--prefix-cache-pool",
            "unix:/tmp/temper.sock",
            "--scheduler-policy",
            "throughput",
            "--scheduler-terminal-value",
            "512",
            "--scheduler-terminal-age-price",
            "2.5",
            "--scheduler-checkpoint-extra-work-fraction",
            "0.1",
            "--embedding-table-storage",
            "ram",
            "--embedding-table-cache-size",
            "2GiB",
            "--embedding-table-resident-scales",
            "--embedding-table-workers",
            "4",
            "--hosts",
            "mac1,mac2",
            "--rendezvous",
            "10.0.0.1:9500",
            "--rank",
            "0",
            "--agents-file",
            "/tmp/lattice.toml",
            "--controller-key",
            "/tmp/ctrl.key",
            "--stage-only",
            "--cb-split",
            "250",
            "--poison-scratch",
            "--max-context",
            "8192",
        ])
        .expect("parse full run command");

        assert_eq!(cli.config, Some(PathBuf::from("/tmp/superalloy.toml")));
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        assert_eq!(run.memory_limit, Some(MemoryLimit::Reserve(12 << 30)));
        assert_eq!(run.kv_cache_limit, Some(KvCacheLimit::Concurrency));
        assert_eq!(run.served_model_name.as_deref(), Some("model-prod"));
        assert_eq!(run.max_concurrency.map(NonZeroU32::get), Some(4));
        assert!(run.verify_weights);
        assert_eq!(run.mtp_draft_tokens, Some(3));
        assert!(run.no_mtp_adaptive_verification);
        assert_eq!(run.mtp_adaptive_verification_alpha, Some(0.75));
        assert_eq!(run.prefix_cache_disk_limit, Some(100 << 30));
        assert_eq!(
            run.prefix_cache_max_age,
            Some(CliOptionalDuration(Some(Duration::from_secs(7200))))
        );
        assert_eq!(
            run.prefix_cache_drain_on_shutdown,
            Some(CliOptionalDuration(Some(Duration::from_secs(90))))
        );
        assert_eq!(run.embedding_table_storage, Some(EmbeddingTableStorage::Ram));
        assert_eq!(run.embedding_table_cache_size, Some(2 << 30));
        assert!(run.embedding_table_resident_scales);
        assert_eq!(run.embedding_table_workers, Some(4));
        assert_eq!(run.hosts, vec!["mac1", "mac2"]);
        assert!(run.stage_only);

        // Inspect Tier 2 flags + plain/json conflict.
        let cli_insp = Cli::try_parse_from([
            "superalloy",
            "inspect",
            "/tmp/core.safetensors",
            "--memory-map",
            "--graphs",
            "--frontend",
            "--all",
            "--plain",
        ])
        .expect("parse inspect tier2");
        assert!(matches!(cli_insp.command, Command::Inspect(_)));
        assert!(Cli::try_parse_from([
            "superalloy",
            "inspect",
            "/tmp/core.safetensors",
            "--json",
            "--plain",
        ])
        .is_err());

        // Sign, doctor, models, trust still parse cleanly.
        assert!(Cli::try_parse_from([
            "superalloy",
            "sign",
            "/tmp/core.safetensors",
            "--key",
            "/tmp/key.pem",
        ])
        .is_ok());
        assert!(Cli::try_parse_from(["superalloy", "doctor", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["superalloy", "models", "gc"]).is_ok());
        assert!(Cli::try_parse_from(["superalloy", "trust", "list"]).is_ok());
    }

    #[test]
    fn cli_overrides_toml_and_empty_api_key_file_clears_toml_key() {
        let toml = r#"
            [server]
            host = "0.0.0.0"
            port = 9000
            api_key = "from-toml"
            served_model_name = "toml-alias"
            max_concurrency = 8

            [memory]
            limit = "0.75"
            kv_cache_limit = "context"

            [speculation]
            mtp_draft_tokens = 5
            mtp_adaptive_verification = false

            [prefix_cache]
            disk_limit = "50G"
            max_age = "1h"
            drain_on_shutdown = "on"
        "#;
        let file_cfg = SuperalloyConfig::parse_toml(toml).unwrap();

        let empty_key_path = std::env::temp_dir().join(format!(
            "superalloy_cli_empty_key_{}.txt",
            std::process::id()
        ));
        fs::write(&empty_key_path, "\n").unwrap();

        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--port",
            "8123",
            "--memory-limit",
            "36G",
            "--mtp-draft-tokens",
            "0",
            "--mtp-adaptive-verification",
            "--prefix-cache-max-age",
            "off",
            "--prefix-cache-drain-on-shutdown=off",
            "--api-key-file",
            empty_key_path.to_str().unwrap(),
        ])
        .unwrap();
        let Command::Run(run) = cli.command else {
            panic!("expected Run");
        };
        let (cfg, addr) = resolve_run_config(&run, &file_cfg, PublisherTrustStore::new()).unwrap();
        let _ = fs::remove_file(&empty_key_path);

        // From TOML when omitted on CLI:
        assert_eq!(addr.ip(), "0.0.0.0".parse::<IpAddr>().unwrap());
        assert_eq!(cfg.served_model_name.as_deref(), Some("toml-alias"));
        assert_eq!(cfg.max_concurrency, Some(8));
        assert_eq!(cfg.kv_cache_limit, KvCacheLimit::Context);
        assert_eq!(cfg.prefix_cache_disk_limit_bytes, 50 << 30);

        // Overridden by explicit CLI flags:
        assert_eq!(addr.port(), 8123);
        assert_eq!(cfg.memory_limit, Some(MemoryLimit::Bytes(36 << 30)));
        assert_eq!(cfg.mtp_draft_tokens, Some(0));
        assert_eq!(cfg.mtp_adaptive_verification, Some(true));
        assert_eq!(cfg.prefix_cache_max_age, None);
        assert_eq!(cfg.prefix_cache_drain_on_shutdown, None);
        // Empty --api-key-file overrides [server].api_key to None!
        assert_eq!(cfg.api_key, None);
    }
}
