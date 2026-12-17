//! User-specified serving limits and CLI/config parsers (1:1 mirror of Hyperflare's
//! `helios/src/runtime_core/limits.rs` and `selene` option parsers).

use std::fmt;
use std::net::Ipv6Addr;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

/// Default shutdown drain duration when `--prefix-cache-drain-on-shutdown=on` (or bare flag) is used.
pub const DEFAULT_DRAIN_ON_SHUTDOWN: Duration = Duration::from_secs(60);

/// The history capacity to retain in the shared physical KV page pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheLimit {
    #[default]
    Memory,
    Context,
    Concurrency,
}

impl FromStr for KvCacheLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "memory" => Ok(Self::Memory),
            "context" => Ok(Self::Context),
            "concurrency" => Ok(Self::Concurrency),
            _ => Err("KV cache limit must be memory, context, or concurrency".into()),
        }
    }
}

impl fmt::Display for KvCacheLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Memory => "memory",
            Self::Context => "context",
            Self::Concurrency => "concurrency",
        })
    }
}

/// Storage tier for auxiliary embedding tables (PLE / Engram).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbeddingTableStorage {
    #[default]
    Disk,
    Ram,
}

impl FromStr for EmbeddingTableStorage {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "disk" => Ok(Self::Disk),
            "ram" => Ok(Self::Ram),
            _ => Err("embedding table storage must be disk or ram".into()),
        }
    }
}

impl fmt::Display for EmbeddingTableStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Disk => "disk",
            Self::Ram => "ram",
        })
    }
}

/// A per-device serving budget, or the memory to leave available at startup.
///
/// Matches Hyperflare's `MemoryLimit`:
/// - `Bytes(b)` (`30G`, `1.5GiB`): cap total occupied Metal memory at `b` bytes.
/// - `Reserve(r)` (`-12G`, `-0KiB`): leave `r` bytes (plus runtime headroom) free below working set.
/// - `Fraction(f)` (`0.8`, `1.0`): cap total occupied Metal memory at `floor(total * f)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemoryLimit {
    Bytes(u64),
    Reserve(u64),
    Fraction(f64),
}

impl MemoryLimit {
    pub fn validate(self) -> Result<(), String> {
        match self {
            Self::Bytes(0) => Err("occupied memory limit must be positive".into()),
            Self::Fraction(f) if !f.is_finite() || !(0.0 < f && f <= 1.0) => {
                Err("memory fraction must be greater than zero and at most one".into())
            }
            _ => Ok(()),
        }
    }

    pub fn occupied_bytes(self, total: u64) -> Option<u64> {
        match self {
            Self::Bytes(bytes) => Some(bytes),
            Self::Fraction(fraction) => Some((total as f64 * fraction).floor() as u64),
            Self::Reserve(_) => None,
        }
    }
}

impl FromStr for MemoryLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        let invalid = || {
            "memory limit must be a positive size (30G), a reserve (-30G), or a fraction greater than zero and at most one (0.8)".to_owned()
        };
        let (reserve, number) = match value.strip_prefix('-') {
            Some(number) => (true, number),
            None => (false, value),
        };
        // Bare numbers are fractions. Byte sizes require a unit to avoid ambiguity at 1.
        if number.chars().any(|c| c.is_ascii_alphabetic()) {
            let bytes = parse_size(number).map_err(|_| invalid())?;
            if bytes == 0 && !reserve {
                return Err(invalid());
            }
            Ok(if reserve {
                Self::Reserve(bytes)
            } else {
                Self::Bytes(bytes)
            })
        } else {
            let fraction = number.parse::<f64>().map_err(|_| invalid())?;
            if reserve
                || !number.chars().all(|c| c.is_ascii_digit() || c == '.')
                || !fraction.is_finite()
                || !(0.0 < fraction && fraction <= 1.0)
            {
                return Err(invalid());
            }
            Ok(Self::Fraction(fraction))
        }
    }
}

impl fmt::Display for MemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(bytes) | Self::Reserve(bytes) => {
                if matches!(self, Self::Reserve(_)) {
                    f.write_str("-")?;
                }
                let (unit, suffix) = if *bytes >= 1 << 30 {
                    (1u64 << 30, "GiB")
                } else if *bytes >= 1 << 20 {
                    (1u64 << 20, "MiB")
                } else {
                    (1u64 << 10, "KiB")
                };
                write!(f, "{}{suffix}", *bytes as f64 / unit as f64)
            }
            Self::Fraction(fraction) => write!(f, "{fraction}"),
        }
    }
}

/// Parse a byte count with an optional binary `B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`,
/// `G`/`GB`/`GiB`, or `T`/`TB`/`TiB` suffix (case-insensitive, fractional supported).
pub fn parse_size(text: &str) -> Result<u64, String> {
    let text = text.trim();
    let digits = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number, suffix) = text.split_at(digits);
    let suffix = suffix.trim().to_ascii_uppercase();
    let shift = match suffix.as_str() {
        "" | "B" => 0,
        "K" | "KB" | "KIB" => 10,
        "M" | "MB" | "MIB" => 20,
        "G" | "GB" | "GIB" => 30,
        "T" | "TB" | "TIB" => 40,
        _ => return Err(invalid_size(text)),
    };
    if number.is_empty() || number.chars().filter(|c| *c == '.').count() > 1 {
        return Err(invalid_size(text));
    }
    let value: f64 = number.parse().map_err(|_| invalid_size(text))?;
    let bytes = value * (1u64 << shift) as f64;
    if !bytes.is_finite() || bytes < 0.0 || bytes >= u64::MAX as f64 {
        return Err(invalid_size(text));
    }
    Ok(bytes as u64)
}

fn invalid_size(text: &str) -> String {
    format!(
        "size {text:?} must be a number with an optional B, K, M, G, or T suffix, such as \"16G\""
    )
}

/// Parse a positive duration (`ms`, `s`, `m`, `h`, `d`, or bare seconds).
fn parse_positive_duration(text: &str) -> Option<Duration> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let (number, scale) = [
        ("ms", 0.001),
        ("s", 1.0),
        ("m", 60.0),
        ("h", 3600.0),
        ("d", 86_400.0),
    ]
    .into_iter()
    .find_map(|(suffix, scale)| lower.strip_suffix(suffix).map(|n| (n, scale)))
    .unwrap_or((lower.as_str(), 1.0));
    let number = number.trim();
    if number.is_empty() || !number.chars().all(|c| c.is_ascii_digit() || c == '.') {
        return None;
    }
    let seconds = number.parse::<f64>().ok()? * scale;
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|d| !d.is_zero() && d.as_secs() < (1u64 << 63))
}

/// Parse `off` (`Ok(None)`) or a positive duration such as `90s`, `2m`, `1h`, `1d` (`Ok(Some(d))`).
pub fn parse_duration(text: &str) -> Result<Option<Duration>, String> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("off") {
        return Ok(None);
    }
    parse_positive_duration(trimmed)
        .map(Some)
        .ok_or_else(|| "duration must be off or a positive duration such as 90s, 2m, 1h, or 1d".into())
}

/// Parse `--prefix-cache-drain-on-shutdown`: `on` -> `Some(60s)`, `off` / `0` -> `None`,
/// or a positive duration (`90s`, `2m`, `1h`, `1d`) -> `Some(d)`.
pub fn parse_drain_on_shutdown(text: &str) -> Result<Option<Duration>, String> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("on") {
        return Ok(Some(DEFAULT_DRAIN_ON_SHUTDOWN));
    }
    if trimmed.eq_ignore_ascii_case("off") || trimmed == "0" {
        return Ok(None);
    }
    parse_positive_duration(trimmed).map(Some).ok_or_else(|| {
        "shutdown drain must be on, off, or a positive duration such as 90s or 2m".into()
    })
}

/// Parsed prefix-cache pool transport endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolAddress {
    Unix(PathBuf),
    TcpPlaintext(String),
    TcpTls(String),
}

/// Validate a prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
pub fn parse_pool_address(text: &str) -> Result<String, String> {
    parse_pool_address_kind(text).map(|_| text.trim().to_owned())
}

/// Parse and classify a prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
pub fn parse_pool_address_kind(text: &str) -> Result<PoolAddress, String> {
    let text = text.trim();
    let invalid =
        || format!("invalid pool address '{text}': use unix:PATH, HOST:PORT or tls:HOST:PORT");
    if let Some(path) = text.strip_prefix("unix:") {
        return if path.is_empty() || path.chars().any(char::is_control) {
            Err(invalid())
        } else {
            Ok(PoolAddress::Unix(PathBuf::from(path)))
        };
    }
    let is_tls = text.starts_with("tls:");
    let address = text.strip_prefix("tls:").unwrap_or(text);
    let host_valid = |host: &str| {
        if let Some(ip) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            return ip.parse::<Ipv6Addr>().is_ok();
        }
        !host.is_empty()
            && host
                .strip_suffix('.')
                .unwrap_or(host)
                .split('.')
                .all(|label| {
                    !label.is_empty()
                        && !label.starts_with('-')
                        && !label.ends_with('-')
                        && label
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || c == b'-')
                })
    };
    match address.rsplit_once(':') {
        Some((host, port))
            if host_valid(host)
                && !port.is_empty()
                && port.bytes().all(|c| c.is_ascii_digit())
                && port.parse::<u16>().is_ok_and(|p| p != 0) =>
        {
            Ok(if is_tls {
                PoolAddress::TcpTls(address.to_owned())
            } else {
                PoolAddress::TcpPlaintext(address.to_owned())
            })
        }
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_limits_parse_validate_and_round_trip() {
        for (text, expected) in [
            ("30g", MemoryLimit::Bytes(30 << 30)),
            ("-30g", MemoryLimit::Reserve(30 << 30)),
            ("-0KiB", MemoryLimit::Reserve(0)),
            ("1.5GiB", MemoryLimit::Bytes(3 << 29)),
            ("0.8", MemoryLimit::Fraction(0.8)),
            ("1", MemoryLimit::Fraction(1.0)),
            ("1.0", MemoryLimit::Fraction(1.0)),
            ("0.001K", MemoryLimit::Bytes(1)),
            ("512B", MemoryLimit::Bytes(512)),
        ] {
            let parsed: MemoryLimit = text.parse().unwrap_or_else(|e| panic!("{text}: {e}"));
            assert_eq!(parsed, expected, "{text}");
            parsed.validate().unwrap();
            assert_eq!(parsed.to_string().parse::<MemoryLimit>().unwrap(), parsed);
        }

        assert_eq!(
            MemoryLimit::Bytes(10 << 30).occupied_bytes(64 << 30),
            Some(10 << 30)
        );
        assert_eq!(
            MemoryLimit::Fraction(0.5).occupied_bytes(64 << 30),
            Some(32 << 30)
        );
        assert_eq!(MemoryLimit::Reserve(8 << 30).occupied_bytes(64 << 30), None);
        assert!(MemoryLimit::Bytes(0).validate().is_err());
        assert!(MemoryLimit::Fraction(0.0).validate().is_err());
        assert!(MemoryLimit::Fraction(1.1).validate().is_err());
        assert!(MemoryLimit::Fraction(f64::NAN).validate().is_err());

        for text in [
            "",
            "0",
            "0G",
            "-0.8",
            "1.1",
            "30",
            "NaN",
            "inf",
            "1e-1",
            "--2G",
            "2P",
            "18446744073709551616T",
        ] {
            assert!(text.parse::<MemoryLimit>().is_err(), "{text}");
        }
    }

    #[test]
    fn kv_cache_limit_and_embedding_storage_round_trip() {
        for (s, v) in [
            ("memory", KvCacheLimit::Memory),
            ("context", KvCacheLimit::Context),
            ("concurrency", KvCacheLimit::Concurrency),
        ] {
            assert_eq!(s.parse::<KvCacheLimit>().unwrap(), v);
            assert_eq!(v.to_string(), s);
        }
        assert!("bogus".parse::<KvCacheLimit>().is_err());

        for (s, v) in [
            ("disk", EmbeddingTableStorage::Disk),
            ("ram", EmbeddingTableStorage::Ram),
        ] {
            assert_eq!(s.parse::<EmbeddingTableStorage>().unwrap(), v);
            assert_eq!(v.to_string(), s);
        }
        assert!("ssd".parse::<EmbeddingTableStorage>().is_err());
    }

    #[test]
    fn parse_size_variants() {
        assert_eq!(parse_size("0").unwrap(), 0);
        assert_eq!(parse_size("512B").unwrap(), 512);
        assert_eq!(parse_size("4K").unwrap(), 4 << 10);
        assert_eq!(parse_size("4kb").unwrap(), 4 << 10);
        assert_eq!(parse_size("4KiB").unwrap(), 4 << 10);
        assert_eq!(parse_size("1.5G").unwrap(), 3 << 29);
        assert_eq!(parse_size("0.5GiB").unwrap(), 512 << 20);
        assert_eq!(parse_size("2TiB").unwrap(), 2 << 40);
        assert!(parse_size("").is_err());
        assert!(parse_size("-4G").is_err());
        assert!(parse_size("1.2.3G").is_err());
        assert!(parse_size("99999999T").is_err());
    }

    #[test]
    fn parse_durations_and_drain() {
        assert_eq!(parse_duration("off").unwrap(), None);
        assert_eq!(parse_duration("OFF").unwrap(), None);
        assert_eq!(parse_duration("90s").unwrap(), Some(Duration::from_secs(90)));
        assert_eq!(parse_duration("2m").unwrap(), Some(Duration::from_secs(120)));
        assert_eq!(parse_duration("1h").unwrap(), Some(Duration::from_secs(3600)));
        assert_eq!(parse_duration("1d").unwrap(), Some(Duration::from_secs(86400)));
        assert_eq!(
            parse_duration("250ms").unwrap(),
            Some(Duration::from_millis(250))
        );
        assert!(parse_duration("0").is_err());
        assert!(parse_duration("0s").is_err());
        assert!(parse_duration("on").is_err());
        assert!(parse_duration("-5s").is_err());

        assert_eq!(
            parse_drain_on_shutdown("on").unwrap(),
            Some(DEFAULT_DRAIN_ON_SHUTDOWN)
        );
        assert_eq!(parse_drain_on_shutdown("off").unwrap(), None);
        assert_eq!(parse_drain_on_shutdown("0").unwrap(), None);
        assert_eq!(
            parse_drain_on_shutdown("90s").unwrap(),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            parse_drain_on_shutdown("2m").unwrap(),
            Some(Duration::from_secs(120))
        );
        assert!(parse_drain_on_shutdown("-10s").is_err());
    }

    #[test]
    fn parse_pool_addresses() {
        assert_eq!(
            parse_pool_address_kind("unix:/tmp/temper.sock").unwrap(),
            PoolAddress::Unix(PathBuf::from("/tmp/temper.sock"))
        );
        assert_eq!(
            parse_pool_address_kind("127.0.0.1:9000").unwrap(),
            PoolAddress::TcpPlaintext("127.0.0.1:9000".to_string())
        );
        assert_eq!(
            parse_pool_address_kind("tls:pool.internal:9443").unwrap(),
            PoolAddress::TcpTls("pool.internal:9443".to_string())
        );
        assert_eq!(
            parse_pool_address_kind("tls:[::1]:9443").unwrap(),
            PoolAddress::TcpTls("[::1]:9443".to_string())
        );
        assert_eq!(
            parse_pool_address("unix:/var/run/temper.sock").unwrap(),
            "unix:/var/run/temper.sock"
        );
        for bad in [
            "",
            "unix:",
            "unix:/tmp/bad\npath",
            "localhost",
            "localhost:0",
            "localhost:99999",
            ":8080",
            "tls:",
            "-badhost:8080",
            "[::1]",
        ] {
            assert!(parse_pool_address(bad).is_err(), "{bad}");
        }
    }
}
