//! `temper` binary: Unix-domain-socket record broker for sharing committed `superalloy-temper`
//! `F_NOCACHE` NVMe prefix-cache records across multiple `superalloy` instances.

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use superalloy_temper_mgr::{BrokerConfig, TemperBroker};

fn parse_args() -> Result<BrokerConfig, String> {
    let mut args = env::args().skip(1);
    let mut pool_name = "default".to_string();
    let mut root_dir: Option<PathBuf> = None;
    let mut socket_path: Option<PathBuf> = None;
    let mut disk_limit_bytes: u64 = 16 * 1024 * 1024 * 1024;
    let mut drain_secs: u64 = 30;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--name" => {
                pool_name = args
                    .next()
                    .ok_or_else(|| "--name requires a value".to_string())?;
            }
            "--root" => {
                root_dir = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--root requires a path".to_string())?,
                ));
            }
            "--socket" => {
                socket_path = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| "--socket requires a path".to_string())?,
                ));
            }
            "--disk-limit-bytes" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--disk-limit-bytes requires an integer".to_string())?;
                disk_limit_bytes = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --disk-limit-bytes `{raw}`"))?;
            }
            "--drain-timeout-secs" => {
                let raw = args
                    .next()
                    .ok_or_else(|| "--drain-timeout-secs requires an integer".to_string())?;
                drain_secs = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --drain-timeout-secs `{raw}`"))?;
            }
            "--help" | "-h" => {
                return Err(
                    "usage: temper --root <DIR> --socket <PATH> [--name <POOL>] [--disk-limit-bytes <N>] [--drain-timeout-secs <S>]"
                        .to_string(),
                );
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }

    let root_dir = root_dir.ok_or_else(|| "missing required --root <DIR>".to_string())?;
    let socket_path = socket_path.ok_or_else(|| "missing required --socket <PATH>".to_string())?;

    Ok(BrokerConfig {
        pool_name,
        root_dir,
        socket_path,
        disk_limit_bytes,
        shutdown_drain_timeout: Duration::from_secs(drain_secs),
    })
}

fn main() -> ExitCode {
    let config = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::from(2);
        }
    };

    let mut broker = match TemperBroker::start(config) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("temper broker failed to start: {e}");
            return ExitCode::FAILURE;
        }
    };

    eprintln!(
        "temper broker listening on {}",
        broker.socket_path().display()
    );

    while !broker.is_shutting_down() {
        thread::sleep(Duration::from_millis(50));
    }

    if let Err(e) = broker.shutdown() {
        eprintln!("temper broker shutdown drain error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
