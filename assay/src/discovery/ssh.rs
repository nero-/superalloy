//! Remote SSH macOS Apple Silicon telemetry (`sysctl` + `ioreg` + `vm_stat` + `pmset -g therm`)
//! over multiplexed OpenSSH (`BatchMode=yes`, `ConnectTimeout=2`).

use std::process::Command;

use crate::discovery::apple_silicon::{
    AppleSiliconSample, parse_ioreg_ioaccelerator, parse_pmset_therm, parse_sysctl_output,
    parse_vm_stat, sample_to_gpu_telemetry,
};
use crate::models::{ClusterTopology, HostTopology};

/// Single-roundtrip remote macOS telemetry probe collecting hostname, `sysctl`, `ioreg`,
/// `vm_stat`, and `pmset -g therm`.
const REMOTE_MACOS_PROBE_CMD: &str = "\
printf '===HOST===\\n'; hostname -s 2>/dev/null || hostname; \
printf '===SYSCTL===\\n'; sysctl hw.model machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.ncpu vm.loadavg 2>/dev/null; \
printf '===IOREG===\\n'; ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null; \
printf '===VMSTAT===\\n'; vm_stat 2>/dev/null; \
printf '===THERM===\\n'; pmset -g therm 2>/dev/null || true";

/// Probes a remote macOS host over SSH and returns an Apple Silicon `ClusterTopology`.
pub fn sample_remote_macos_ssh(ssh_target: &str) -> Result<ClusterTopology, String> {
    let mut cmd = Command::new("ssh");
    cmd.args([
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=2",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ControlMaster=auto",
        "-o",
        "ControlPersist=60",
        "-o",
        "ControlPath=/tmp/assay-ssh-%C",
        ssh_target,
        REMOTE_MACOS_PROBE_CMD,
    ]);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to invoke ssh for {ssh_target}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "ssh probe to {ssh_target} failed ({}): {}",
            out.status,
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_remote_macos_probe(ssh_target, &stdout)
}

/// Parses the combined remote SSH probe stdout into a `ClusterTopology`.
pub fn parse_remote_macos_probe(ssh_target: &str, output: &str) -> Result<ClusterTopology, String> {
    let mut section = "";
    let mut host_buf = String::new();
    let mut sysctl_buf = String::new();
    let mut ioreg_buf = String::new();
    let mut vmstat_buf = String::new();
    let mut therm_buf = String::new();

    for line in output.lines() {
        match line.trim() {
            "===HOST===" => section = "host",
            "===SYSCTL===" => section = "sysctl",
            "===IOREG===" => section = "ioreg",
            "===VMSTAT===" => section = "vmstat",
            "===THERM===" => section = "therm",
            _ => match section {
                "host" => {
                    if host_buf.is_empty() && !line.trim().is_empty() {
                        host_buf = line.trim().to_string();
                    }
                }
                "sysctl" => {
                    sysctl_buf.push_str(line);
                    sysctl_buf.push('\n');
                }
                "ioreg" => {
                    ioreg_buf.push_str(line);
                    ioreg_buf.push('\n');
                }
                "vmstat" => {
                    vmstat_buf.push_str(line);
                    vmstat_buf.push('\n');
                }
                "therm" => {
                    therm_buf.push_str(line);
                    therm_buf.push('\n');
                }
                _ => {}
            },
        }
    }

    let hostname = if host_buf.is_empty() {
        ssh_target
            .rsplit_once('@')
            .map(|(_, h)| h)
            .unwrap_or(ssh_target)
            .to_string()
    } else {
        host_buf
    };

    let sample = AppleSiliconSample {
        sysctl: parse_sysctl_output(&sysctl_buf),
        ioaccel: parse_ioreg_ioaccelerator(&ioreg_buf),
        vm_stat: parse_vm_stat(&vmstat_buf),
        thermal: parse_pmset_therm(&therm_buf),
        doctor: None,
    };
    if sample.sysctl.memsize_bytes == 0 && sample.ioaccel.gpu_core_count.is_none() {
        return Err(format!("no macOS Apple Silicon telemetry parsed from {ssh_target}"));
    }

    let gpu = sample_to_gpu_telemetry(&hostname, &sample, true);
    Ok(ClusterTopology {
        mode: "ssh-macos".into(),
        cluster_name: None,
        group_name: None,
        group_id: None,
        hosts: vec![HostTopology {
            host: hostname,
            address: Some(ssh_target.to_string()),
            source: "ssh-macos".into(),
            reachable: true,
            error: None,
            gpus: vec![gpu],
        }],
    })
}

/// Auto-probes candidate SSH targets (explicit `--ssh-host`, mDNS short name, URL host)
/// with optional `--ssh-user`.
pub fn auto_probe_ssh_target(
    explicit_ssh_host: Option<&str>,
    ssh_user: Option<&str>,
    mdns_srv_target: Option<&str>,
    url_host: Option<&str>,
) -> Option<(ClusterTopology, String)> {
    let mut candidates = Vec::new();
    if let Some(h) = explicit_ssh_host {
        candidates.push(apply_ssh_user(h, ssh_user));
    }
    if let Some(srv) = mdns_srv_target {
        let short = srv
            .trim()
            .trim_end_matches('.')
            .strip_suffix(".local")
            .unwrap_or(srv.trim().trim_end_matches('.'));
        if !short.is_empty() {
            candidates.push(apply_ssh_user(short, ssh_user));
        }
    }
    if let Some(uh) = url_host {
        if !matches!(uh, "127.0.0.1" | "localhost" | "::1") {
            candidates.push(apply_ssh_user(uh, ssh_user));
        }
    }
    candidates.dedup();

    for cand in candidates {
        if let Ok(topo) = sample_remote_macos_ssh(&cand) {
            return Some((topo, cand));
        }
    }
    None
}

fn apply_ssh_user(host: &str, user: Option<&str>) -> String {
    if host.contains('@') {
        host.to_string()
    } else if let Some(u) = user {
        format!("{u}@{host}")
    } else {
        host.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_remote_macos_ssh_probe_output() {
        let sample = "\
===HOST===
studio-ultra-1
===SYSCTL===
hw.model: Mac16,10
machdep.cpu.brand_string: Apple M5 Ultra
hw.memsize: 274877906944
hw.perflevel0.physicalcpu: 24
hw.ncpu: 32
===IOREG===
      \"model\" = \"Apple M5 Ultra\"
      \"gpu-core-count\" = 80
      \"PerformanceStatistics\" = {\"Device Utilization %\"=84,\"Renderer Utilization %\"=81,\"Tiler Utilization %\"=22,\"In use system memory\"=193273528320,\"Alloc system memory\"=204010946560}
===VMSTAT===
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free: 2000000.
Pages active: 11000000.
Pages inactive: 1000000.
Pages wired down: 2500000.
===THERM===
Note: No thermal warning level has been recorded
";
        let topo = parse_remote_macos_probe("studio-ultra-1", sample).expect("parse ssh");
        assert_eq!(topo.mode, "ssh-macos");
        assert_eq!(topo.hosts.len(), 1);
        assert_eq!(topo.hosts[0].host, "studio-ultra-1");
        let gpu = &topo.hosts[0].gpus[0];
        assert_eq!(gpu.name, "Apple M5 Ultra");
        assert_eq!(gpu.gpu_core_count, Some(80));
        assert_eq!(gpu.utilization_pct, Some(84));
        assert_eq!(gpu.memory_total_bytes, 274_877_906_944);
    }
}
