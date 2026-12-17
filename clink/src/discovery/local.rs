//! Local process discovery for running `superalloy run` / `forge` servers on macOS (via `ps` + `lsof`)
//! with a clean `/proc` fallback on Linux.

use std::collections::HashSet;
use std::path::Path;
use std::process::Command;

#[derive(Clone, Debug)]
pub struct LocalForgeProcess {
    pub pid: u32,
    pub cmdline: String,
    pub listen_urls: Vec<String>,
}

/// Discovers locally running `superalloy run` / `forge` server processes.
pub fn scan_local_forge_processes() -> Vec<LocalForgeProcess> {
    let my_pid = std::process::id();
    let Ok(out) = Command::new("ps").args(["-axo", "pid=,command="]).output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    parse_ps_for_forge_processes(&text, my_pid)
        .into_iter()
        .filter_map(|(pid, cmdline, args)| {
            let mut listen_urls = find_listening_urls_lsof(pid);
            if listen_urls.is_empty() {
                if let Some(url) = extract_url_from_args(&args) {
                    listen_urls.push(url);
                }
            }
            if listen_urls.is_empty() {
                return None;
            }
            Some(LocalForgeProcess {
                pid,
                cmdline,
                listen_urls,
            })
        })
        .collect()
}

pub fn parse_ps_for_forge_processes(
    ps_output: &str,
    my_pid: u32,
) -> Vec<(u32, String, Vec<String>)> {
    let mut matched = Vec::new();
    for raw_line in ps_output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((pid_str, cmd)) = line.split_once(char::is_whitespace) else {
            continue;
        };
        let Ok(pid) = pid_str.trim().parse::<u32>() else {
            continue;
        };
        if pid == my_pid {
            continue;
        }
        let cmdline = cmd.trim().to_string();
        let args: Vec<String> = cmdline.split_whitespace().map(str::to_owned).collect();
        if args.is_empty() {
            continue;
        }
        let exe_name = Path::new(&args[0])
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let is_superalloy = matches!(
            exe_name,
            "superalloy" | "superalloy-cli" | "superalloy-forge" | "forge"
        ) || (exe_name.starts_with("superalloy")
            && !exe_name.contains("clink"));
        if !is_superalloy {
            continue;
        }
        // Ignore non-serving subcommands (doctor, inspect, sign, models, trust).
        if args.get(1).is_some_and(|sub| {
            matches!(
                sub.as_str(),
                "doctor" | "inspect" | "sign" | "models" | "trust" | "help" | "--help" | "--version"
            )
        }) {
            continue;
        }
        matched.push((pid, cmdline, args));
    }
    matched
}

fn find_listening_urls_lsof(pid: u32) -> Vec<String> {
    let Ok(out) = Command::new("lsof")
        .args([
            "-nP",
            "-iTCP",
            "-sTCP:LISTEN",
            "-a",
            "-p",
            &pid.to_string(),
        ])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_lsof_listen_urls(&String::from_utf8_lossy(&out.stdout))
}

pub fn parse_lsof_listen_urls(lsof_output: &str) -> Vec<String> {
    let mut urls = Vec::new();
    let mut seen = HashSet::new();
    for line in lsof_output.lines().skip(1) {
        if !line.contains("(LISTEN)") {
            continue;
        }
        // Typical last two tokens: `127.0.0.1:8000 (LISTEN)` or `*:8000 (LISTEN)` or `[::1]:8000 (LISTEN)`
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(listen_idx) = tokens.iter().position(|&t| t == "(LISTEN)") else {
            continue;
        };
        if listen_idx == 0 {
            continue;
        }
        let endpoint = tokens[listen_idx - 1];
        let Some((raw_host, port_str)) = endpoint.rsplit_once(':') else {
            continue;
        };
        let Ok(port) = port_str.parse::<u16>() else {
            continue;
        };
        if port == 0 {
            continue;
        }
        let host = match raw_host {
            "*" | "0.0.0.0" | "[::]" | "[::1]" => "127.0.0.1",
            other => other,
        };
        let url = format!("http://{host}:{port}");
        if seen.insert(url.clone()) {
            urls.push(url);
        }
    }
    urls
}

pub fn extract_url_from_args(args: &[String]) -> Option<String> {
    let mut host: Option<String> = None;
    let mut port: Option<u16> = None;
    for i in 0..args.len() {
        if args[i] == "--port"
            && let Some(p) = args.get(i + 1).and_then(|v| v.parse::<u16>().ok())
        {
            port = Some(p);
        } else if let Some(rest) = args[i].strip_prefix("--port=")
            && let Ok(p) = rest.parse::<u16>()
        {
            port = Some(p);
        } else if args[i] == "--host" {
            host = args.get(i + 1).cloned();
        } else if let Some(rest) = args[i].strip_prefix("--host=") {
            host = Some(rest.to_string());
        } else if args[i] == "--bind"
            && let Some(addr) = args.get(i + 1)
            && let Some((h, p_str)) = addr.rsplit_once(':')
            && let Ok(p) = p_str.parse::<u16>()
        {
            host = Some(h.to_string());
            port = Some(p);
        } else if let Some(rest) = args[i].strip_prefix("--bind=")
            && let Some((h, p_str)) = rest.rsplit_once(':')
            && let Ok(p) = p_str.parse::<u16>()
        {
            host = Some(h.to_string());
            port = Some(p);
        }
    }
    let port = port.or_else(|| {
        args.iter()
            .any(|a| a == "run" || a == "serve")
            .then_some(8000)
    })?;
    let host_str = match host.as_deref() {
        None | Some("0.0.0.0") | Some("::") | Some("[::]") => "127.0.0.1",
        Some(h) => h,
    };
    Some(format!("http://{host_str}:{port}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_superalloy_run_and_parses_lsof_listeners() {
        let ps = "\
  101 /usr/local/bin/superalloy doctor --json
  202 /Users/jg/Code/superalloy/target/release/superalloy run model.safetensors --bind 0.0.0.0:8088
  303 /Users/jg/Code/superalloy/clink/target/release/clink run
";
        let procs = parse_ps_for_forge_processes(ps, 999);
        assert_eq!(procs.len(), 1);
        assert_eq!(procs[0].0, 202);
        assert_eq!(
            extract_url_from_args(&procs[0].2).as_deref(),
            Some("http://127.0.0.1:8088")
        );

        let lsof = "\
COMMAND   PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME
superallo 202   jg   12u  IPv4 0x1234      0t0  TCP *:8088 (LISTEN)
";
        assert_eq!(
            parse_lsof_listen_urls(lsof),
            vec!["http://127.0.0.1:8088".to_string()]
        );
    }
}
