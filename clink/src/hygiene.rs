//! Output hygiene scanning (U+FFFD corruption, leaked template tokens, repetition loops)
//! AND host Apple Silicon benchmark hygiene checking (`clink hygiene`: background GPU/CPU load,
//! unified memory pressure, and thermal throttling via `pmset -g therm` / `ioreg`).

use std::path::Path;

use crate::discovery::apple_silicon::{self, AppleSiliconSample};
use crate::discovery::read_hostname;
use crate::models::{HostHygieneReport, HygieneReport};

const LEAKED_MARKERS: &[&str] = &[
    "<|endoftext|>",
    "<|im_end|>",
    "<|im_start|>",
    "<|eot_id|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<｜end▁of▁sentence｜>",
    "<｜begin▁of▁sentence｜>",
    "</s>",
];

/// Lightweight scanner for silent model/kernel/template corruption in generated text.
pub fn scan_output(text: &str, reasoning: &str, expect_non_empty: bool) -> HygieneReport {
    let combined_len = text.trim().len() + reasoning.trim().len();
    let empty_output = expect_non_empty && combined_len == 0;

    let replacement_char_count = text.chars().filter(|&c| c == '\u{FFFD}').count()
        + reasoning.chars().filter(|&c| c == '\u{FFFD}').count();

    let mut leaked_special_tokens = Vec::new();
    for &marker in LEAKED_MARKERS {
        if text.contains(marker) || reasoning.contains(marker) {
            leaked_special_tokens.push(marker.to_string());
        }
    }

    let degenerate_repetition = detect_repetition_loop(text) || detect_repetition_loop(reasoning);

    let mut notes = Vec::new();
    if empty_output {
        notes.push("empty response".into());
    }
    if replacement_char_count > 0 {
        notes.push(format!("{replacement_char_count} U+FFFD replacement chars"));
    }
    if !leaked_special_tokens.is_empty() {
        notes.push(format!(
            "leaked template tokens: {}",
            leaked_special_tokens.join(", ")
        ));
    }
    if degenerate_repetition {
        notes.push("degenerate n-gram repetition loop detected".into());
    }

    HygieneReport {
        replacement_char_count,
        degenerate_repetition,
        leaked_special_tokens,
        empty_output,
        notes,
    }
}

/// Detects sustained tail repetition (e.g. an 8-to-80 byte phrase repeated 6+ times consecutively).
fn detect_repetition_loop(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 160 {
        return false;
    }
    let tail = &bytes[bytes.len().saturating_sub(800)..];
    for period in 8..=80 {
        let needed = period * 6;
        if tail.len() < needed {
            continue;
        }
        let window = &tail[tail.len() - needed..];
        let pat = &window[..period];
        if pat
            .iter()
            .all(|b| b.is_ascii_whitespace() || *b == b'-' || *b == b'=')
        {
            continue;
        }
        if window.chunks_exact(period).all(|c| c == pat) {
            return true;
        }
    }
    false
}

/// Probes live local Apple Silicon host load, GPU background utilization, unified memory pressure,
/// and `pmset -g therm` throttling status before running timed benchmark suites.
pub fn probe_host_hygiene(superalloy_bin: Option<&Path>) -> HostHygieneReport {
    let host = read_hostname();
    match apple_silicon::collect_local_sample(superalloy_bin) {
        Ok(sample) => evaluate_host_hygiene(&host, &sample),
        Err(err) => HostHygieneReport {
            clean: false,
            status: "WARN".into(),
            host,
            warnings: vec![format!("local Apple Silicon probe unavailable: {err}")],
            recommendations: vec!["Run on macOS Apple Silicon for full GPU/thermal hygiene checks.".into()],
            ..Default::default()
        },
    }
}

/// Pure evaluation function converting a raw `AppleSiliconSample` into a `HostHygieneReport`.
pub fn evaluate_host_hygiene(host: &str, sample: &AppleSiliconSample) -> HostHygieneReport {
    let mut warnings = Vec::new();
    let mut recommendations = Vec::new();
    let mut noisy = false;

    let chip_name = sample
        .ioaccel
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .or_else(|| (!sample.sysctl.cpu_brand.is_empty()).then(|| sample.sysctl.cpu_brand.clone()))
        .unwrap_or_else(|| "Apple Silicon".to_string());

    if let Some(gpu_util) = sample.ioaccel.device_utilization_pct {
        if gpu_util >= 35 {
            noisy = true;
            warnings.push(format!(
                "High background GPU utilization ({gpu_util}%) detected via IOAccelerator"
            ));
            recommendations.push(
                "Close competing Metal/GPU workloads before timed decode/prefill runs.".into(),
            );
        } else if gpu_util >= 15 {
            warnings.push(format!(
                "Moderate background GPU activity ({gpu_util}%) detected via IOAccelerator"
            ));
        }
    }

    let logical_cpus = sample.sysctl.logical_cpus;
    let (load_1m, load_5m, load_15m) = match sample.sysctl.load_avg {
        Some((a, b, c)) => (Some(a), Some(b), Some(c)),
        None => (None, None, None),
    };
    if let (Some(l1), Some(cores)) = (load_1m, logical_cpus)
        && cores > 0
    {
        let ratio = l1 / cores as f64;
        if ratio >= 0.75 {
            noisy = true;
            warnings.push(format!(
                "High CPU load average ({l1:.2} across {cores} logical cores)"
            ));
            recommendations.push(
                "Wait for background builds/indexers to settle to avoid host scheduling jitter."
                    .into(),
            );
        } else if ratio >= 0.45 {
            warnings.push(format!(
                "Elevated CPU load average ({l1:.2} across {cores} logical cores)"
            ));
        }
    }

    let mem_total = sample.sysctl.memsize_bytes;
    let mem_free = sample.vm_stat.free_and_reclaimable_bytes().min(mem_total);
    let mem_used_pct = if mem_total > 0 {
        let used = mem_total.saturating_sub(mem_free);
        let pct = (used as f64 / mem_total as f64) * 100.0;
        if pct >= 85.0 {
            noisy = true;
            warnings.push(format!(
                "Unified memory pressure high ({pct:.1}% used; {:.1} GiB reclaimable/free)",
                mem_free as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
            recommendations.push(
                "Free unified memory so Metal 4 residency sets stay well below working-set cap."
                    .into(),
            );
        } else if pct >= 70.0 {
            warnings.push(format!("Elevated unified memory usage ({pct:.1}%)"));
        }
        Some(pct)
    } else {
        None
    };

    if sample.thermal.throttled {
        noisy = true;
        for w in &sample.thermal.warnings {
            warnings.push(format!("Thermal throttling active: {w}"));
        }
        recommendations.push("Allow Mac cooling / fan ramp before taking canonical receipts.".into());
    }

    let status = if noisy {
        "NOISY"
    } else if !warnings.is_empty() {
        "WARN"
    } else {
        "CLEAN"
    };

    HostHygieneReport {
        clean: !noisy && warnings.is_empty(),
        status: status.to_string(),
        host: host.to_string(),
        hardware_model: sample.sysctl.hw_model.clone(),
        chip_name,
        gpu_core_count: sample.ioaccel.gpu_core_count,
        gpu_utilization_pct: sample.ioaccel.device_utilization_pct,
        renderer_utilization_pct: sample.ioaccel.renderer_utilization_pct,
        tiler_utilization_pct: sample.ioaccel.tiler_utilization_pct,
        cpu_load_1m: load_1m,
        cpu_load_5m: load_5m,
        cpu_load_15m: load_15m,
        cpu_logical_cores: logical_cpus,
        memory_total_bytes: mem_total,
        memory_free_bytes: mem_free,
        memory_used_pct: mem_used_pct,
        memory_wired_bytes: (sample.vm_stat.pages_wired > 0).then(|| sample.vm_stat.wired_bytes()),
        memory_compressed_bytes: (sample.vm_stat.pages_compressor > 0)
            .then(|| sample.vm_stat.compressed_bytes()),
        thermal_throttled: sample.thermal.throttled,
        thermal_warnings: sample.thermal.warnings.clone(),
        warnings,
        recommendations,
    }
}

pub fn format_host_hygiene_table(report: &HostHygieneReport) -> String {
    let mut out = String::new();
    let gib = 1024.0 * 1024.0 * 1024.0;
    out.push_str(&format!(
        "CLINK HOST HYGIENE  [{}]  host={}  {} ({}, {} GPU cores)\n",
        report.status,
        report.host,
        report.chip_name,
        if report.hardware_model.is_empty() {
            "unknown"
        } else {
            &report.hardware_model
        },
        report
            .gpu_core_count
            .map(|c| c.to_string())
            .unwrap_or_else(|| "?".into())
    ));
    out.push_str(&"-".repeat(76));
    out.push('\n');
    out.push_str(&format!(
        "  GPU Utilization : device={}  renderer={}  tiler={}\n",
        fmt_pct(report.gpu_utilization_pct),
        fmt_pct(report.renderer_utilization_pct),
        fmt_pct(report.tiler_utilization_pct),
    ));
    out.push_str(&format!(
        "  CPU Load Avg    : 1m={}  5m={}  15m={}  (cores={})\n",
        report
            .cpu_load_1m
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "--".into()),
        report
            .cpu_load_5m
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "--".into()),
        report
            .cpu_load_15m
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "--".into()),
        report
            .cpu_logical_cores
            .map(|c| c.to_string())
            .unwrap_or_else(|| "--".into()),
    ));
    out.push_str(&format!(
        "  Unified Memory  : {:.1} GiB free/reclaimable of {:.1} GiB ({} used, wired={:.1} GiB, compressed={:.1} GiB)\n",
        report.memory_free_bytes as f64 / gib,
        report.memory_total_bytes as f64 / gib,
        report
            .memory_used_pct
            .map(|p| format!("{p:.1}%"))
            .unwrap_or_else(|| "--".into()),
        report.memory_wired_bytes.unwrap_or(0) as f64 / gib,
        report.memory_compressed_bytes.unwrap_or(0) as f64 / gib,
    ));
    out.push_str(&format!(
        "  Thermal Status  : {}\n",
        if report.thermal_throttled {
            format!("THROTTLED ({})", report.thermal_warnings.join(", "))
        } else {
            "NOMINAL (no pmset thermal/speed-limit warnings)".into()
        }
    ));
    if !report.warnings.is_empty() {
        out.push_str("\nWarnings:\n");
        for w in &report.warnings {
            out.push_str(&format!("  ! {w}\n"));
        }
    }
    if !report.recommendations.is_empty() {
        out.push_str("\nRecommendations:\n");
        for r in &report.recommendations {
            out.push_str(&format!("  -> {r}\n"));
        }
    }
    out
}

fn fmt_pct(v: Option<u32>) -> String {
    v.map(|p| format!("{p}%")).unwrap_or_else(|| "--".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::apple_silicon::{
        IoAcceleratorStats, SysctlInfo, ThermalStatus, VmStatInfo,
    };

    #[test]
    fn flags_corrupt_and_repetitive_outputs() {
        let clean = scan_output("Hello, world! This is a coherent sentence.", "", true);
        assert!(clean.is_clean());

        let leaked = scan_output("answer<|im_end|>garbage", "", true);
        assert!(!leaked.is_clean());
        assert_eq!(leaked.leaked_special_tokens, vec!["<|im_end|>"]);

        let loop_text = "The kernel failed. ".repeat(12);
        let rep = scan_output(&loop_text, "", true);
        assert!(rep.degenerate_repetition);
        assert!(!rep.is_clean());
    }

    #[test]
    fn host_hygiene_detects_clean_vs_noisy_and_throttled() {
        let clean_sample = AppleSiliconSample {
            sysctl: SysctlInfo {
                hw_model: "Mac17,9".into(),
                cpu_brand: "Apple M5 Pro".into(),
                memsize_bytes: 64 * 1024 * 1024 * 1024,
                logical_cpus: Some(18),
                load_avg: Some((1.5, 1.4, 1.3)),
                ..Default::default()
            },
            ioaccel: IoAcceleratorStats {
                model: Some("Apple M5 Pro".into()),
                gpu_core_count: Some(20),
                device_utilization_pct: Some(2),
                ..Default::default()
            },
            vm_stat: VmStatInfo {
                page_size_bytes: 16384,
                pages_free: 2_000_000,
                pages_inactive: 1_000_000,
                ..Default::default()
            },
            thermal: ThermalStatus::default(),
            doctor: None,
        };
        let rep = evaluate_host_hygiene("m5pro", &clean_sample);
        assert_eq!(rep.status, "CLEAN");
        assert!(rep.clean);

        let mut noisy_sample = clean_sample;
        noisy_sample.ioaccel.device_utilization_pct = Some(62);
        noisy_sample.thermal.throttled = true;
        noisy_sample
            .thermal
            .warnings
            .push("THERMAL(CPU_Speed_Limit=75%)".into());
        let bad = evaluate_host_hygiene("m5pro", &noisy_sample);
        assert_eq!(bad.status, "NOISY");
        assert!(!bad.clean);
        assert!(bad.thermal_throttled);
    }
}
