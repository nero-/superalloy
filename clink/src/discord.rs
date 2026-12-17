//! Markdown & Discord-ready benchmark summary card exporter (`y` hotkey / `--markdown` / `clink discord`).

use std::io::Write;
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use base64::Engine;

use crate::cli::AggMode;
use crate::models::{ClinkReport, DecodeDomain};

pub fn format_from_report(report: &ClinkReport) -> String {
    let mut out = String::new();
    let model = report
        .provenance
        .model
        .as_ref()
        .map(|m| m.id.as_str())
        .unwrap_or("unknown");
    let agg_mode = report.provenance.config.agg_mode;

    out.push_str(&format!("## CLINK — superalloy Observatory  ·  `{model}`\n"));

    if let Some(gpu) = report
        .provenance
        .topology
        .hosts
        .first()
        .and_then(|h| h.gpus.first())
    {
        let tot_gib = gpu.memory_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let cores = gpu
            .gpu_core_count
            .map(|c| format!("{c}c GPU"))
            .unwrap_or_else(|| "Apple Silicon".into());
        out.push_str(&format!(
            "> **{}** `{}` ({}, {:.0} GiB UMA) · mode `{}`\n",
            gpu.name, gpu.hardware_model, cores, tot_gib, report.provenance.topology.mode
        ));
    }

    out.push_str(&format!(
        "-# `{:?}` · seed `{}` · agg `{}` · tool `clink v{}`\n\n",
        report.provenance.config.profile,
        report.provenance.config.seed,
        agg_mode.short_label(),
        report.provenance.clink_version,
    ));

    // Headline stats line
    let mut headline = Vec::new();
    if let Some(ref sm) = report.smoke {
        let active: Vec<_> = sm.checks.iter().filter(|c| !c.skipped).collect();
        let passed = active.iter().filter(|c| c.passed).count();
        headline.push(format!("**Smoke** `{passed}/{}`", active.len()));
    }
    if let Some(ref pf) = report.prefill {
        if let Some(best) = pf
            .points
            .iter()
            .filter_map(|p| p.prefill_tok_s)
            .reduce(f64::max)
        {
            headline.push(format!("**Prefill** `{best:.0} t/s`"));
        }
    }
    if let Some(ref dec) = report.decode {
        if let Some(best_c1) = dec
            .cells
            .iter()
            .filter(|c| c.concurrency == 1)
            .map(|c| c.agg_for_mode(agg_mode))
            .reduce(f64::max)
        {
            headline.push(format!("**C1** `{best_c1:.1} t/s`"));
        }
        if let Some(best_all) = dec
            .cells
            .iter()
            .max_by(|a, b| a.agg_for_mode(agg_mode).total_cmp(&b.agg_for_mode(agg_mode)))
        {
            if best_all.concurrency > 1 {
                headline.push(format!(
                    "**C{}** `{:.1} t/s`",
                    best_all.concurrency,
                    best_all.agg_for_mode(agg_mode)
                ));
            }
        }
    }
    if !headline.is_empty() {
        out.push_str(&headline.join("  ·  "));
        out.push_str("\n\n");
    }

    out.push_str("```text\n");

    if let Some(ref pf) = report.prefill
        && !pf.points.is_empty()
    {
        out.push_str("PREFILL · cold sweep\n");
        out.push_str("──────────────────────────────────────────────────\n");
        out.push_str(&format!(
            "{:<14} {:>8} {:>9} {:>5} {:>4}\n",
            "Len", "TTFT", "tok/s", "Cold", "Ndl"
        ));
        for pt in &pf.points {
            let ttft = pt
                .ttft_ms
                .map(|m| {
                    if m >= 1000.0 {
                        format!("{:.2}s", m / 1000.0)
                    } else {
                        format!("{m:.0}ms")
                    }
                })
                .unwrap_or_else(|| "--".into());
            let rate = pt
                .prefill_tok_s
                .map(|r| format!("{r:.0}"))
                .unwrap_or_else(|| "--".into());
            out.push_str(&format!(
                "{:<14} {:>8} {:>9} {:>5} {:>4}\n",
                pt.label,
                ttft,
                rate,
                if pt.verified_cold { "YES" } else { "HIT" },
                if pt.needle_matched { "OK" } else { "-" },
            ));
        }
        if let Some(ref pfx) = pf.prefix_cache_check {
            out.push_str(&format!("Warm temper prefix: {}\n", pfx.detail));
        }
        if let Some(ref ret) = pf.retention {
            let r32 = ret
                .retention_32k_vs_8k_pct
                .map(|p| format!("{p:.1}%"))
                .unwrap_or_else(|| "--".into());
            let r128 = ret
                .retention_128k_vs_8k_pct
                .map(|p| format!("{p:.1}%"))
                .unwrap_or_else(|| "--".into());
            out.push_str(&format!(
                "Deep-ctx retention: 32K/8K={r32}  128K/8K={r128}\n"
            ));
        }
        out.push('\n');
    }

    if let Some(ref dec) = report.decode
        && !dec.cells.is_empty()
    {
        out.push_str(&format!(
            "DECODE · 4-Domain Sweep ({})\n",
            match agg_mode {
                AggMode::Overlap => "AGG:OVL",
                AggMode::Sustained => "AGG:SUS",
            }
        ));
        out.push_str("──────────────────────────────────────────────────\n");
        out.push_str(&format!(
            "{:<9} {:>3} {:>7} {:>7} {:>6} {:>6} {:>7}\n",
            "Domain", "C", "Agg", "/Req", "Stp/s", "Alpha", "ITLp95"
        ));
        for &dom in &DecodeDomain::ALL {
            for cell in dec.cells.iter().filter(|c| c.domain == dom) {
                let agg = cell.agg_for_mode(agg_mode);
                let stp = cell
                    .verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into());
                let alpha = cell
                    .speculative_alpha
                    .map(|a| format!("{a:.2}"))
                    .unwrap_or_else(|| "--".into());
                let itl = if cell.itl_ms.count > 0 {
                    format!("{:.1}ms", cell.itl_ms.p95)
                } else {
                    "--".into()
                };
                out.push_str(&format!(
                    "{:<9} C{:<2} {:>7.1} {:>7.1} {:>6} {:>6} {:>7}\n",
                    dom.label(),
                    cell.concurrency,
                    agg,
                    cell.request_decode_tok_s.mean,
                    stp,
                    alpha,
                    itl,
                ));
            }
        }
        out.push('\n');
    }

    if let Some(ref sb) = report.speed_bench {
        out.push_str("SPEED-BENCH\n");
        out.push_str("──────────────────────────────────────────────────\n");
        out.push_str(&format!(
            "C1={} t/s  C4={} t/s  Prefill={} t/s  Alpha={}\n\n",
            sb.c1_decode_tok_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            sb.c4_decode_tok_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "--".into()),
            sb.prefill_tok_s
                .map(|v| format!("{v:.0}"))
                .unwrap_or_else(|| "--".into()),
            sb.macro_acceptance_len
                .map(|v| format!("{v:.2}"))
                .unwrap_or_else(|| "--".into()),
        ));
    }

    if !report.evals.is_empty() {
        out.push_str("EVALS\n");
        out.push_str("──────────────────────────────────────────────────\n");
        for ev in &report.evals {
            out.push_str(&format!(
                "{:<16} {}/{} ({:.1}%)\n",
                ev.profile_id, ev.correct_count, ev.ok_runs, ev.pass_rate_pct
            ));
        }
    }

    out.push_str("```\n");
    out
}

/// Copies `text` to the system clipboard via `pbcopy` (macOS), `wl-copy` / `xclip` / `xsel`,
/// or falls back to terminal OSC-52.
pub fn copy_to_clipboard(text: &str) -> Result<&'static str> {
    let candidates: &[(&str, &[&str])] = &[
        ("pbcopy", &[]),
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
    ];
    for &(prog, args) in candidates {
        if let Ok(mut child) = Command::new(prog)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if let Ok(status) = child.wait()
                && status.success()
            {
                return Ok(prog);
            }
        }
    }

    // OSC-52 terminal clipboard fallback
    let b64 = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    let mut stdout = std::io::stdout();
    if write!(stdout, "\x1b]52;c;{b64}\x07").is_ok() && stdout.flush().is_ok() {
        return Ok("OSC-52");
    }
    bail!("no clipboard utility available (pbcopy/wl-copy/xclip/xsel/OSC-52)")
}
