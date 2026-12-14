//! `superalloy` zero-Python Metal 4 inference CLI (`run`, `inspect`, `sign`, `doctor`,
//! `models`, `trust`).
//!
//! Strictly ZERO environment-variable behavior toggles — all configuration comes from explicit
//! CLI arguments or on-disk config/trust files.

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Args, Parser, Subcommand, ValueEnum};
use superalloy::{
    default_cache_dir, default_trust_path, inspect_ingot_json, inspect_unverified_claim,
    parse_public_key, run_doctor, sign_ingot_file, ModelCacheManager, ServingSession,
    SessionConfig, TrustManager,
};
use superalloy_forge::{
    PolicyPreset, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT,
};
use superalloy_ingot::PublisherProfile;

#[derive(Debug, Parser)]
#[command(
    name = "superalloy",
    version,
    about = "Native Metal 4 inference engine for Apple Silicon (zero-Python runtime)"
)]
struct Cli {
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

#[derive(Debug, Clone, Copy, ValueEnum)]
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
    /// Bind host address.
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    /// Bind TCP port.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Path to offline `publisher.json` trust store.
    #[arg(long)]
    trust_file: Option<PathBuf>,
    /// Path to `.verified` content-addressed blob & archive cache directory.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// Optional `F_NOCACHE` NVMe prefix-cache directory (`superalloy-temper`).
    #[arg(long)]
    prefix_cache_disk: Option<PathBuf>,
    /// Maximum disk budget for `--prefix-cache-disk` in GiB.
    #[arg(long, default_value_t = 16)]
    prefix_cache_disk_limit_gib: u64,
    /// Ops per Metal 4 command buffer split (`250` default from M0.4; `0` = single CB).
    #[arg(long, default_value_t = DEFAULT_OPS_PER_CB_SPLIT)]
    cb_split: u32,
    /// Qualification mode: overwrite all `ScratchArena` bytes with `0x7FC0_DEAD` before every step.
    #[arg(long, default_value_t = false)]
    poison_scratch: bool,
    /// Override maximum sequence context length (bounded by contract `max_sequence_tokens`).
    #[arg(long)]
    max_context: Option<u64>,
    /// Minimum cached KV tokens required per active request slot.
    #[arg(long, default_value_t = DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE)]
    min_cached_tokens_per_active: u64,
    /// Scheduler optimization policy preset.
    #[arg(long, value_enum, default_value_t = CliSchedulerPolicy::Balanced)]
    scheduler_policy: CliSchedulerPolicy,
    /// Optional Bearer / `x-api-key` authentication token required on API routes.
    #[arg(long)]
    api_key: Option<String>,
    /// Metal device ordinal (`0` = system default GPU).
    #[arg(long, default_value_t = 0)]
    device: u32,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Path to a packed `.safetensors` ingot file or directory ingot.
    ingot_path: PathBuf,
    /// Emit machine-readable JSON inspection output.
    #[arg(long, default_value_t = false)]
    json: bool,
    /// Path to offline `publisher.json` trust store.
    #[arg(long)]
    trust_file: Option<PathBuf>,
    /// Read unverified claims only (skips Ed25519 signature verification).
    #[arg(long, default_value_t = false)]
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

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    match dispatch(cli).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

async fn dispatch(cli: Cli) -> Result<(), superalloy::SuperalloyError> {
    match cli.command {
        Command::Run(args) => {
            let trust_path = args.trust_file.unwrap_or_else(default_trust_path);
            let cache_dir = args.cache_dir.unwrap_or_else(default_cache_dir);
            let trust_store = TrustManager::new(trust_path).load_store()?;

            let mut cfg = SessionConfig::new(args.ingot_path, trust_store, cache_dir);
            cfg.device_ordinal = args.device;
            cfg.prefix_cache_disk = args.prefix_cache_disk;
            cfg.prefix_cache_disk_limit_bytes =
                args.prefix_cache_disk_limit_gib.saturating_mul(1024 * 1024 * 1024);
            cfg.ops_per_cb_split = args.cb_split;
            cfg.poison_scratch = args.poison_scratch;
            cfg.max_context_override = args.max_context;
            cfg.min_cached_tokens_per_active = args.min_cached_tokens_per_active;
            cfg.scheduler_policy = args.scheduler_policy.into();
            cfg.api_key = args.api_key;

            let session = ServingSession::start(cfg)?;
            let addr = SocketAddr::new(args.host, args.port);
            eprintln!(
                "superalloy serving `{}` on http://{addr} (zero-Python Metal 4)",
                session.engine().info.model_id
            );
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

            let trust_path = args.trust_file.unwrap_or_else(default_trust_path);
            let trust_store = TrustManager::new(trust_path).load_store()?;
            let json_out = inspect_ingot_json(&args.ingot_path, &trust_store)?;
            if args.json {
                println!("{json_out}");
            } else {
                let v: serde_json::Value = serde_json::from_str(&json_out)?;
                println!("Verified:   {}", v["verified"]);
                println!("Form:       {}", v["container_form"]);
                println!("Model:      {}", v["claim"]["model_identity"]);
                println!("Namespace:  {}", v["claim"]["namespace"]);
                println!("Hardware:   {}", v["claim"]["hardware_identity"]);
                println!("Core ID:    {}", v["claim"]["core_id_hex"]);
                if let Some(deps) = v["deployments"].as_array() {
                    println!("Deployments ({}):", deps.len());
                    for d in deps {
                        println!(
                            "  - {} (tp={}, max_active={}, max_seq={}, page_tokens={}, T={})",
                            d["deployment_id"],
                            d["tensor_parallel"],
                            d["max_active"],
                            d["max_sequence_tokens"],
                            d["page_tokens"],
                            d["resolved_completion_token_capacity"],
                        );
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
                println!("  Metal Device [{}]:   {}", report.device_ordinal, report.metal_device.name);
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
                let dir = cache_dir.unwrap_or_else(default_cache_dir);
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
                let dir = cache_dir.unwrap_or_else(default_cache_dir);
                let trust_path = trust_file.unwrap_or_else(default_trust_path);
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
                let dir = cache_dir.unwrap_or_else(default_cache_dir);
                let mgr = ModelCacheManager::open(dir)?;
                let report = mgr.gc()?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "GC complete: removed {} blobs, {} staging entries, reclaimed {} bytes",
                        report.removed_blobs, report.removed_staging_entries, report.reclaimed_bytes
                    );
                }
                Ok(())
            }
        },
        Command::Trust(args) => match args.action {
            TrustAction::List { trust_file, json } => {
                let path = trust_file.unwrap_or_else(default_trust_path);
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
                let path = trust_file.unwrap_or_else(default_trust_path);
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
                let path = trust_file.unwrap_or_else(default_trust_path);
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

    #[test]
    fn cli_parses_all_subcommands_cleanly() {
        let cli = Cli::try_parse_from([
            "superalloy",
            "run",
            "/tmp/core.safetensors",
            "--host",
            "127.0.0.1",
            "--port",
            "8090",
            "--prefix-cache-disk",
            "/tmp/temper",
            "--cb-split",
            "250",
            "--poison-scratch",
            "--max-context",
            "8192",
            "--api-key",
            "k123",
        ])
        .expect("parse run");
        assert!(matches!(cli.command, Command::Run(_)));

        let cli = Cli::try_parse_from(["superalloy", "inspect", "/tmp/core.safetensors", "--json"])
            .expect("parse inspect");
        assert!(matches!(cli.command, Command::Inspect(_)));

        let cli = Cli::try_parse_from([
            "superalloy",
            "sign",
            "/tmp/core.safetensors",
            "--key",
            "/tmp/key.pem",
        ])
        .expect("parse sign");
        assert!(matches!(cli.command, Command::Sign(_)));

        let cli = Cli::try_parse_from(["superalloy", "doctor", "--json"]).expect("parse doctor");
        assert!(matches!(cli.command, Command::Doctor(_)));

        let cli = Cli::try_parse_from(["superalloy", "models", "gc"]).expect("parse models gc");
        assert!(matches!(cli.command, Command::Models(_)));

        let cli = Cli::try_parse_from(["superalloy", "trust", "list"]).expect("parse trust list");
        assert!(matches!(cli.command, Command::Trust(_)));
    }
}
