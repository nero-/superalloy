use std::fs;
use std::sync::Arc;

use anyhow::{Result, bail};
use clap::Parser;
use tokio_util::sync::CancellationToken;

use superalloy_clink::cli::{Cli, Command, RunConfig, SuiteKind};
use superalloy_clink::compare;
use superalloy_clink::discord;
use superalloy_clink::discovery::{DiscoveryOptions, discover_instances, format_gpu_summary};
use superalloy_clink::hygiene;
use superalloy_clink::suites::{SuiteEvent, mixed, run_all_suites};
use superalloy_clink::tui;

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command.clone() {
        None => tui::run_tui(cli, None).await,
        Some(Command::Tui { baseline }) => tui::run_tui(cli, baseline).await,
        Some(Command::Discover { as_json }) => cmd_discover(&cli, as_json).await,
        Some(Command::Hygiene { as_json }) => cmd_hygiene(&cli, as_json),
        Some(Command::Run { suites }) => cmd_run(&cli, suites).await,
        Some(Command::Compare { reports, as_json }) => {
            let mut loaded = Vec::with_capacity(reports.len());
            for path in &reports {
                let label = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_owned)
                    .unwrap_or_else(|| path.display().to_string());
                loaded.push((label, compare::load_report(path)?));
            }
            let multi = compare::compare_many(&loaded)?;
            if as_json {
                println!("{}", serde_json::to_string_pretty(&multi)?);
            } else {
                print!("{}", compare::format_multi_comparison_table(&multi));
            }
            Ok(())
        }
        Some(Command::GenerateTrace { path, users, turns }) => {
            let events = mixed::generate_mixed_trace(cli.seed, users, turns, cli.max_prefill);
            let sha = mixed::hash_trace(&events);
            mixed::save_trace_jsonl(&path, &events)?;
            println!(
                "Generated {} deterministic mixed-traffic events (seed={}, sha256={}) -> {}",
                events.len(),
                cli.seed,
                &sha[..16],
                path.display()
            );
            Ok(())
        }
        Some(Command::Discord { report, copy }) => {
            let mut loaded = compare::load_report(&report)?;
            loaded.provenance.config.agg_mode = cli.agg_mode;
            let summary = discord::format_from_report(&loaded);
            if copy {
                let backend = discord::copy_to_clipboard(&summary)?;
                eprintln!(
                    "Copied Markdown/Discord summary ({} chars) to clipboard via {backend}.",
                    summary.chars().count()
                );
            }
            println!("{summary}");
            Ok(())
        }
    }
}

fn cmd_hygiene(cli: &Cli, as_json: bool) -> Result<()> {
    let report = hygiene::probe_host_hygiene(cli.superalloy_bin.as_deref());
    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", hygiene::format_host_hygiene_table(&report));
    }
    Ok(())
}

async fn cmd_discover(cli: &Cli, as_json: bool) -> Result<()> {
    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        superalloy_bin: cli.superalloy_bin.clone(),
        lattice_config: cli.lattice_config.clone(),
        config_dir: cli.config_dir.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 1500,
    };
    let instances = discover_instances(&opts).await;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&instances)?);
        return Ok(());
    }
    if instances.is_empty() {
        println!(
            "No `forge` instances discovered (local `superalloy run`, mDNS, `lattice`, localhost probe)."
        );
        return Ok(());
    }
    for (i, inst) in instances.iter().enumerate() {
        println!(
            "[{}] {}  healthy={}  auth={}  sources={:?}",
            i, inst.base_url, inst.healthy, inst.auth_required, inst.sources
        );
        if let Some(ref m) = inst.model {
            let temp_str = m
                .resolve_temperature(None)
                .discover_label()
                .map(|t| format!("  temp={t}"))
                .unwrap_or_default();
            println!(
                "    model={}  max_len={:?}  chunk={:?}  max_c={:?}  modalities={:?}{temp_str}",
                m.id, m.max_model_len, m.prefill_chunk_size, m.max_concurrency, m.input_modalities
            );
        }
        if let Some(ref mdns) = inst.mdns {
            println!(
                "    mDNS: service={} instance={} product={:?} id={:?}",
                mdns.service_type, mdns.instance_name, mdns.product, mdns.run_id
            );
        }
        println!("    topology mode: {}", inst.topology.mode);
        for host in &inst.topology.hosts {
            for gpu in &host.gpus {
                println!("      {}", format_gpu_summary(gpu));
            }
        }
    }
    Ok(())
}

async fn cmd_run(cli: &Cli, suites: Vec<SuiteKind>) -> Result<()> {
    let opts = DiscoveryOptions {
        manual_urls: cli.url.clone(),
        api_key: cli.api_key.clone(),
        model_override: cli.model.clone(),
        superalloy_bin: cli.superalloy_bin.clone(),
        lattice_config: cli.lattice_config.clone(),
        config_dir: cli.config_dir.clone(),
        cluster: cli.cluster.clone(),
        group: cli.group.clone(),
        ssh_host: cli.ssh_host.clone(),
        ssh_user: cli.ssh_user.clone(),
        ssh_telemetry: !cli.no_ssh_telemetry,
        mdns_timeout_ms: 1000,
    };
    let instances = discover_instances(&opts).await;
    let Some(inst) = instances.into_iter().next() else {
        bail!("No reachable `forge` instance found. Start `superalloy run` or specify --url.");
    };

    let cfg = RunConfig::from_cli(cli, suites);
    println!(
        "CLINK v{} | target={} | model={} | profile={:?} | seed={} | concurrencies={:?}",
        env!("CARGO_PKG_VERSION"),
        inst.base_url,
        inst.model.as_ref().map(|m| m.id.as_str()).unwrap_or("?"),
        cfg.profile,
        cfg.seed,
        cfg.concurrency_levels,
    );

    let cancel = CancellationToken::new();
    let cancel_ctrlc = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            eprintln!("\n! Ctrl-C received — stopping gracefully and saving partial results...");
            cancel_ctrlc.cancel();
        }
    });

    let emit: Arc<dyn Fn(SuiteEvent) + Send + Sync> = Arc::new(|ev| match ev {
        SuiteEvent::Status(s) => println!("  • {s}"),
        SuiteEvent::Error(e) => eprintln!("  [ERR ] {e}"),
        SuiteEvent::WarmupDone(ms) => println!("  ✓ Warm-up complete ({ms:.1} ms)"),
        SuiteEvent::SmokeCheck(c) => {
            let tag = if c.skipped {
                "SKIP"
            } else if !c.passed {
                "FAIL"
            } else if c.soft_warning {
                "WARN"
            } else {
                "PASS"
            };
            println!(
                "  [{tag:4}] {:<34} {:>7.1} ms  {}",
                c.name, c.latency_ms, c.detail
            );
        }
        SuiteEvent::PrefillPoint(p) => {
            println!(
                "  [PRE ] {:<16} actual={:<6} ttft={:<9} rate={:<12} cold={} needle={}",
                p.label,
                p.actual_prompt_tokens
                    .map(|n| n.to_string())
                    .unwrap_or_else(|| "?".into()),
                p.ttft_ms
                    .map(|v| format!("{v:.1}ms"))
                    .unwrap_or_else(|| "--".into()),
                p.prefill_tok_s
                    .map(|v| format!("{v:.0} tok/s"))
                    .unwrap_or_else(|| "--".into()),
                if p.verified_cold {
                    "YES".to_string()
                } else {
                    format!("HIT({})", p.reused_tokens_delta + p.host_reused_tokens_delta)
                },
                if p.needle_matched { "OK" } else { "MISS" }
            );
        }
        SuiteEvent::PrefixCache(pc) => {
            println!("  [PFX ] {} -> {}", pc.label, pc.detail);
        }
        SuiteEvent::DeepContextPoint(d) => {
            println!(
                "  [DEEP] @{:<6} tok | decode={} | raw={} steps/s | alpha={}",
                d.actual_prompt_tokens
                    .unwrap_or(d.context_tokens_target as u64),
                d.decode_tok_s
                    .map(|v| format!("{v:.1} tok/s"))
                    .unwrap_or_else(|| "--".into()),
                d.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                d.speculative_alpha
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "--".into()),
            );
        }
        SuiteEvent::DecodeCell(c) => {
            println!(
                "  [DEC ] {:<8} C{:<2} agg={:>6.1} (req={:>5.1}) | ans={:>6} | steps={:<5}/s | alpha={:<4} | ITL p50/p95={:.1}/{:.1}ms",
                c.domain.label(),
                c.concurrency,
                c.aggregate_tok_s,
                c.request_decode_tok_s.mean,
                c.answer_agg_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.verify_steps_per_sec
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "--".into()),
                c.speculative_alpha
                    .map(|v| format!("{v:.2}"))
                    .unwrap_or_else(|| "--".into()),
                c.itl_ms.p50,
                c.itl_ms.p95
            );
        }
        SuiteEvent::MixedFinished(m) => {
            println!(
                "  [MIX ] C{} ({} events): {:.1} agg tok/s | alpha={} | ITL p95/max={:.1}/{:.1}ms | ok={}/{}",
                m.concurrency,
                m.trace_events_total,
                m.aggregate_tok_s,
                m.speculative_alpha
                    .map(|a| format!("{a:.2}"))
                    .unwrap_or_else(|| "--".into()),
                m.itl_ms.p95,
                m.itl_ms.max,
                m.requests_ok,
                m.requests_ok + m.requests_failed
            );
        }
        SuiteEvent::EvalFinished(e) => {
            println!(
                "  [EVAL] {:<15} {}/{} ({:.1}%) | wall={:.1}s | alpha={}",
                e.profile_id,
                e.correct_count,
                e.ok_runs,
                e.pass_rate_pct,
                e.wall_s,
                e.speculative_alpha
                    .map(|a| format!("{a:.2}"))
                    .unwrap_or_else(|| "--".into())
            );
        }
        SuiteEvent::ToolEvalFinished(t) => {
            println!(
                "  [TOOL] score={:.1}% ({}/{}) mode={}",
                t.final_score.unwrap_or(0.0),
                t.pass_count,
                t.scenarios_total,
                t.runner_mode
            );
        }
        SuiteEvent::SpeedBenchFinished(sb) => {
            println!(
                "  [SPDB] C1={} tok/s | C4={} tok/s | prefill={} tok/s | macro_alpha={}",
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
            );
        }
        SuiteEvent::TetrisFinished(t) => {
            println!(
                "  [TETR] {} tok in {:.1}s | HTML={} Canvas={} Audio={}",
                t.completion_tokens,
                t.wall_s,
                t.has_html_doc,
                t.has_canvas_or_svg,
                t.has_web_audio
            );
        }
        SuiteEvent::LiveTick(_)
        | SuiteEvent::TopologySample(_)
        | SuiteEvent::SpeedBenchQualitativeCell(_)
        | SuiteEvent::SpeedBenchThroughputCell(_)
        | SuiteEvent::Finished(_) => {}
    });

    let report = run_all_suites(
        &inst,
        cli.api_key.clone(),
        &cfg,
        cli.superalloy_bin.as_deref(),
        cli.lattice_config.as_deref(),
        cli.cluster.clone(),
        cli.group.clone(),
        cancel,
        emit,
    )
    .await;

    if let Some(ref json_path) = cfg.json_out {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(json_path, serde_json::to_string_pretty(&report)?)?;
        println!("Saved JSON receipt -> {}", json_path.display());
    }

    if let Some(ref md_path) = cfg.markdown_out {
        if let Some(parent) = md_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let md = discord::format_from_report(&report);
        fs::write(md_path, md)?;
        println!("Saved Markdown card -> {}", md_path.display());
    }

    Ok(())
}
