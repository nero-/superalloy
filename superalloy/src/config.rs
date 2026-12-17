//! Zero-dependency TOML configuration file loader for `superalloy` (`~/.config/superalloy/config.toml`).
//!
//! Explicit CLI flags always override TOML values. Zero environment-variable behavior toggles.

use std::fs;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

use superalloy_forge::{
    parse_drain_on_shutdown, parse_duration, parse_pool_address, parse_size, EmbeddingTableStorage,
    KvCacheLimit, MemoryLimit, PolicyPreset,
};

use crate::error::SuperalloyError;

/// Default configuration file location (`$HOME/.config/superalloy/config.toml`).
pub fn default_config_path() -> PathBuf {
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home)
            .join(".config")
            .join("superalloy")
            .join("config.toml")
    } else {
        PathBuf::from(".config/superalloy/config.toml")
    }
}

/// Parsed `[server]`, `[paths]`, `[memory]`, `[scheduler]`, `[speculation]`, `[prefix_cache]`,
/// and `[embedding_table]` defaults from `config.toml`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SuperalloyConfig {
    // [server]
    pub host: Option<IpAddr>,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub api_key_file: Option<PathBuf>,
    pub served_model_name: Option<String>,
    pub max_concurrency: Option<u32>,
    pub max_context: Option<u64>,
    pub device: Option<u32>,

    // [paths]
    pub cache_dir: Option<PathBuf>,
    pub trust_file: Option<PathBuf>,
    pub prefix_cache_path: Option<PathBuf>,

    // [memory]
    pub memory_limit: Option<MemoryLimit>,
    pub kv_cache_limit: Option<KvCacheLimit>,

    // [scheduler]
    pub scheduler_policy: Option<PolicyPreset>,
    pub scheduler_terminal_value: Option<f64>,
    pub scheduler_terminal_age_price: Option<f64>,
    pub scheduler_checkpoint_extra_work_fraction: Option<f64>,

    // [speculation]
    pub mtp_draft_tokens: Option<usize>,
    pub mtp_adaptive_verification: Option<bool>,
    pub mtp_adaptive_verification_alpha: Option<f64>,

    // [prefix_cache]
    pub prefix_cache_memory: Option<u64>,
    pub prefix_cache_disk: Option<PathBuf>,
    pub prefix_cache_disk_limit: Option<u64>,
    /// `None` = unset in config, `Some(None)` = `"off"`, `Some(Some(d))` = duration `d`.
    pub prefix_cache_max_age: Option<Option<Duration>>,
    /// `None` = unset in config, `Some(None)` = `"off"`, `Some(Some(d))` = duration `d`.
    pub prefix_cache_drain_on_shutdown: Option<Option<Duration>>,
    pub prefix_cache_pool: Option<String>,

    // [embedding_table]
    pub embedding_table_storage: Option<EmbeddingTableStorage>,
    pub embedding_table_cache_size: Option<u64>,
    pub embedding_table_resident_scales: Option<bool>,
    pub embedding_table_workers: Option<usize>,
}

impl SuperalloyConfig {
    /// Load a required configuration file from `path` (used when `--config <PATH>` is passed).
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, SuperalloyError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|e| {
            SuperalloyError::Config(format!("failed to read config `{}`: {e}", path.display()))
        })?;
        Self::parse_toml(&text).map_err(|msg| {
            SuperalloyError::Config(format!("invalid config `{}`: {msg}", path.display()))
        })
    }

    /// Load `~/.config/superalloy/config.toml` if present, otherwise return empty defaults.
    pub fn load_optional_default() -> Result<Self, SuperalloyError> {
        let path = default_config_path();
        if !path.is_file() {
            return Ok(Self::default());
        }
        Self::load_file(path)
    }

    /// Parse a TOML document containing `[section]` tables and `key = value` assignments.
    pub fn parse_toml(input: &str) -> Result<Self, String> {
        let mut cfg = Self::default();
        let mut current_section = String::new();

        for (line_idx, raw_line) in input.lines().enumerate() {
            let line_no = line_idx + 1;
            let line = strip_toml_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') {
                if !line.ends_with(']') {
                    return Err(format!("line {line_no}: unterminated section header"));
                }
                let sec = line[1..line.len() - 1].trim();
                if sec.is_empty() || sec.starts_with('[') {
                    return Err(format!("line {line_no}: unsupported section header `{line}`"));
                }
                current_section = sec.to_ascii_lowercase();
                continue;
            }
            let Some((raw_key, raw_val)) = line.split_once('=') else {
                return Err(format!("line {line_no}: expected `key = value`"));
            };
            let raw_key = raw_key.trim();
            let raw_val = raw_val.trim();
            if raw_key.is_empty() || raw_val.is_empty() {
                return Err(format!("line {line_no}: empty key or value"));
            }

            let full_key = if raw_key.contains('.') {
                raw_key.to_ascii_lowercase()
            } else if current_section.is_empty() {
                raw_key.to_ascii_lowercase()
            } else {
                format!("{current_section}.{}", raw_key.to_ascii_lowercase())
            };

            apply_kv(&mut cfg, &full_key, raw_val)
                .map_err(|e| format!("line {line_no} ({full_key}): {e}"))?;
        }
        Ok(cfg)
    }
}

fn apply_kv(cfg: &mut SuperalloyConfig, key: &str, raw_val: &str) -> Result<(), String> {
    match key {
        "server.host" | "host" => {
            let s = parse_toml_string(raw_val)?;
            cfg.host = Some(
                s.parse::<IpAddr>()
                    .map_err(|e| format!("invalid IP address {s:?}: {e}"))?,
            );
        }
        "server.port" | "port" => {
            let v = parse_toml_u64(raw_val)?;
            cfg.port = Some(u16::try_from(v).map_err(|_| format!("port {v} out of range"))?);
        }
        "server.api_key" | "api_key" => {
            let s = parse_toml_string(raw_val)?;
            cfg.api_key = if s.is_empty() { None } else { Some(s) };
        }
        "server.api_key_file" | "api_key_file" => {
            cfg.api_key_file = Some(expand_tilde(&parse_toml_string(raw_val)?));
        }
        "server.served_model_name" | "served_model_name" => {
            let s = parse_toml_string(raw_val)?;
            if s.trim().is_empty() {
                return Err("served_model_name must not be empty".into());
            }
            cfg.served_model_name = Some(s);
        }
        "server.max_concurrency" | "max_concurrency" => {
            let v = parse_toml_u64(raw_val)?;
            if v == 0 || v > u64::from(u32::MAX) {
                return Err(format!("max_concurrency {v} must be >= 1"));
            }
            cfg.max_concurrency = Some(v as u32);
        }
        "server.max_context" | "max_context" => {
            let v = parse_toml_u64(raw_val)?;
            if v == 0 {
                return Err("max_context must be >= 1".into());
            }
            cfg.max_context = Some(v);
        }
        "server.device" | "device" => {
            let v = parse_toml_u64(raw_val)?;
            cfg.device = Some(u32::try_from(v).map_err(|_| format!("device {v} out of range"))?);
        }

        "paths.core_cache" | "paths.cache_dir" | "cache_dir" => {
            cfg.cache_dir = Some(expand_tilde(&parse_toml_string(raw_val)?));
        }
        "paths.trust_file" | "paths.trust_store" | "trust_file" => {
            cfg.trust_file = Some(expand_tilde(&parse_toml_string(raw_val)?));
        }
        "paths.prefix_cache" => {
            cfg.prefix_cache_path = Some(expand_tilde(&parse_toml_string(raw_val)?));
        }

        "memory.limit" | "memory.memory_limit" | "memory.reserve" | "memory_limit" => {
            let text = parse_toml_scalar_text(raw_val)?;
            let parsed: MemoryLimit = text.parse()?;
            parsed.validate()?;
            cfg.memory_limit = Some(parsed);
        }
        "memory.kv_cache_limit" | "kv_cache_limit" => {
            let s = parse_toml_string(raw_val)?;
            cfg.kv_cache_limit = Some(s.parse()?);
        }

        "scheduler.policy" | "scheduler_policy" => {
            let s = parse_toml_string(raw_val)?;
            cfg.scheduler_policy = Some(match s.trim().to_ascii_lowercase().as_str() {
                "balanced" => PolicyPreset::Balanced,
                "throughput" => PolicyPreset::Throughput,
                _ => return Err("scheduler.policy must be balanced or throughput".into()),
            });
        }
        "scheduler.terminal_value" | "scheduler_terminal_value" => {
            let v = parse_toml_f64(raw_val)?;
            if !v.is_finite() || v < 0.0 {
                return Err("terminal_value must be finite and >= 0".into());
            }
            cfg.scheduler_terminal_value = Some(v);
        }
        "scheduler.terminal_age_price" | "scheduler_terminal_age_price" => {
            let v = parse_toml_f64(raw_val)?;
            if !v.is_finite() || v < 0.0 {
                return Err("terminal_age_price must be finite and >= 0".into());
            }
            cfg.scheduler_terminal_age_price = Some(v);
        }
        "scheduler.checkpoint_extra_work_fraction" | "scheduler_checkpoint_extra_work_fraction" => {
            let v = parse_toml_f64(raw_val)?;
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err("checkpoint_extra_work_fraction must be finite in 0.0..=1.0".into());
            }
            cfg.scheduler_checkpoint_extra_work_fraction = Some(v);
        }

        "speculation.mtp_draft_tokens" | "speculation.draft_tokens" | "mtp_draft_tokens" => {
            let v = parse_toml_u64(raw_val)?;
            cfg.mtp_draft_tokens =
                Some(usize::try_from(v).map_err(|_| "mtp_draft_tokens overflow")?);
        }
        "speculation.mtp_adaptive_verification"
        | "speculation.adaptive_verification"
        | "mtp_adaptive_verification" => {
            cfg.mtp_adaptive_verification = Some(parse_toml_bool(raw_val)?);
        }
        "speculation.mtp_adaptive_verification_alpha"
        | "speculation.adaptive_verification_alpha"
        | "mtp_adaptive_verification_alpha" => {
            let v = parse_toml_f64(raw_val)?;
            if !v.is_finite() || v <= 0.0 {
                return Err("mtp_adaptive_verification_alpha must be finite and > 0".into());
            }
            cfg.mtp_adaptive_verification_alpha = Some(v);
        }

        "prefix_cache.memory" | "prefix_cache_memory" => {
            let text = parse_toml_scalar_text(raw_val)?;
            cfg.prefix_cache_memory = Some(parse_size(&text)?);
        }
        "prefix_cache.disk" | "prefix_cache_disk" => {
            cfg.prefix_cache_disk = Some(expand_tilde(&parse_toml_string(raw_val)?));
        }
        "prefix_cache.disk_limit" | "prefix_cache_disk_limit" => {
            let text = parse_toml_scalar_text(raw_val)?;
            cfg.prefix_cache_disk_limit = Some(parse_size(&text)?);
        }
        "prefix_cache.max_age" | "prefix_cache_max_age" => {
            let text = parse_toml_scalar_text(raw_val)?;
            cfg.prefix_cache_max_age = Some(parse_duration(&text)?);
        }
        "prefix_cache.drain_on_shutdown" | "prefix_cache_drain_on_shutdown" => {
            let text = parse_toml_scalar_text(raw_val)?;
            cfg.prefix_cache_drain_on_shutdown = Some(parse_drain_on_shutdown(&text)?);
        }
        "prefix_cache.pool" | "prefix_cache_pool" => {
            let s = parse_toml_string(raw_val)?;
            cfg.prefix_cache_pool = Some(parse_pool_address(&s)?);
        }

        "embedding_table.storage" | "embedding_table_storage" => {
            let s = parse_toml_string(raw_val)?;
            cfg.embedding_table_storage = Some(s.parse()?);
        }
        "embedding_table.cache_size" | "embedding_table_cache_size" => {
            let text = parse_toml_scalar_text(raw_val)?;
            cfg.embedding_table_cache_size = Some(parse_size(&text)?);
        }
        "embedding_table.resident_scales" | "embedding_table_resident_scales" => {
            cfg.embedding_table_resident_scales = Some(parse_toml_bool(raw_val)?);
        }
        "embedding_table.workers" | "embedding_table_workers" => {
            let v = parse_toml_u64(raw_val)? as usize;
            if !matches!(v, 1 | 2 | 4 | 8) {
                return Err("embedding_table.workers must be 1, 2, 4, or 8".into());
            }
            cfg.embedding_table_workers = Some(v);
        }

        other => {
            return Err(format!("unknown configuration key `{other}`"));
        }
    }
    Ok(())
}

/// Strip `# ...` comments outside single or double quoted strings.
fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            match ch {
                '\\' => escaped = true,
                '"' => in_double = false,
                _ => {}
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn parse_toml_string(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some(other) => {
                        return Err(format!("unsupported escape `\\{other}` in string"))
                    }
                    None => return Err("unterminated escape sequence".into()),
                }
            } else {
                out.push(c);
            }
        }
        Ok(out)
    } else if let Some(inner) = raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        Ok(inner.to_string())
    } else {
        Err(format!("expected quoted string, got `{raw}`"))
    }
}

fn parse_toml_scalar_text(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    if raw.starts_with('"') || raw.starts_with('\'') {
        parse_toml_string(raw)
    } else {
        Ok(raw.replace('_', ""))
    }
}

fn parse_toml_bool(raw: &str) -> Result<bool, String> {
    match raw.trim() {
        "true" => Ok(true),
        "false" => Ok(false),
        other => Err(format!("expected boolean `true` or `false`, got `{other}`")),
    }
}

fn parse_toml_u64(raw: &str) -> Result<u64, String> {
    let cleaned = raw.trim().replace('_', "");
    cleaned
        .parse::<u64>()
        .map_err(|_| format!("expected nonnegative integer, got `{raw}`"))
}

fn parse_toml_f64(raw: &str) -> Result<f64, String> {
    let cleaned = raw.trim().replace('_', "");
    cleaned
        .parse::<f64>()
        .map_err(|_| format!("expected number, got `{raw}`"))
}

fn expand_tilde(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_tier1_and_tier2_toml_config() {
        let toml = r#"
            # Global server settings
            [server]
            host = "0.0.0.0"
            port = 8090
            api_key = "secret#1" # inline comment
            served_model_name = "prod-model-alias"
            max_concurrency = 4
            max_context = 32768
            device = 0

            [paths]
            core_cache = "/var/cache/superalloy"
            trust_file = '/etc/superalloy/publisher.json'
            prefix_cache = "/nvme/temper"

            [memory]
            limit = "-8G"
            kv_cache_limit = "concurrency"

            [scheduler]
            policy = "throughput"
            terminal_value = 512.0
            terminal_age_price = 2.5
            checkpoint_extra_work_fraction = 0.1

            [speculation]
            mtp_draft_tokens = 3
            mtp_adaptive_verification = false
            mtp_adaptive_verification_alpha = 0.75

            [prefix_cache]
            memory = "0"
            disk_limit = "100G"
            max_age = "2h"
            drain_on_shutdown = "on"
            pool = "unix:/tmp/temper.sock"

            [embedding_table]
            storage = "ram"
            cache_size = "2GiB"
            resident_scales = true
            workers = 4
        "#;

        let cfg = SuperalloyConfig::parse_toml(toml).expect("parse toml");
        assert_eq!(cfg.host, Some("0.0.0.0".parse().unwrap()));
        assert_eq!(cfg.port, Some(8090));
        assert_eq!(cfg.api_key.as_deref(), Some("secret#1"));
        assert_eq!(cfg.served_model_name.as_deref(), Some("prod-model-alias"));
        assert_eq!(cfg.max_concurrency, Some(4));
        assert_eq!(cfg.max_context, Some(32768));
        assert_eq!(cfg.cache_dir, Some(PathBuf::from("/var/cache/superalloy")));
        assert_eq!(
            cfg.trust_file,
            Some(PathBuf::from("/etc/superalloy/publisher.json"))
        );
        assert_eq!(cfg.prefix_cache_path, Some(PathBuf::from("/nvme/temper")));
        assert_eq!(cfg.memory_limit, Some(MemoryLimit::Reserve(8 << 30)));
        assert_eq!(cfg.kv_cache_limit, Some(KvCacheLimit::Concurrency));
        assert_eq!(cfg.scheduler_policy, Some(PolicyPreset::Throughput));
        assert_eq!(cfg.scheduler_terminal_value, Some(512.0));
        assert_eq!(cfg.scheduler_terminal_age_price, Some(2.5));
        assert_eq!(cfg.scheduler_checkpoint_extra_work_fraction, Some(0.1));
        assert_eq!(cfg.mtp_draft_tokens, Some(3));
        assert_eq!(cfg.mtp_adaptive_verification, Some(false));
        assert_eq!(cfg.mtp_adaptive_verification_alpha, Some(0.75));
        assert_eq!(cfg.prefix_cache_memory, Some(0));
        assert_eq!(cfg.prefix_cache_disk_limit, Some(100 << 30));
        assert_eq!(cfg.prefix_cache_max_age, Some(Some(Duration::from_secs(7200))));
        assert_eq!(
            cfg.prefix_cache_drain_on_shutdown,
            Some(Some(Duration::from_secs(60)))
        );
        assert_eq!(
            cfg.prefix_cache_pool.as_deref(),
            Some("unix:/tmp/temper.sock")
        );
        assert_eq!(cfg.embedding_table_storage, Some(EmbeddingTableStorage::Ram));
        assert_eq!(cfg.embedding_table_cache_size, Some(2 << 30));
        assert_eq!(cfg.embedding_table_resident_scales, Some(true));
        assert_eq!(cfg.embedding_table_workers, Some(4));
    }

    #[test]
    fn rejects_invalid_toml_keys_and_values() {
        assert!(SuperalloyConfig::parse_toml("[memory]\nlimit = \"0G\"\n").is_err());
        assert!(SuperalloyConfig::parse_toml("[scheduler]\ncheckpoint_extra_work_fraction = 1.5\n").is_err());
        assert!(SuperalloyConfig::parse_toml("[embedding_table]\nworkers = 3\n").is_err());
        assert!(SuperalloyConfig::parse_toml("unknown_key = 1\n").is_err());
    }
}
