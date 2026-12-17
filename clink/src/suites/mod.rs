pub mod decode;
pub mod evals;
pub mod mixed;
pub mod prefill;
pub mod smoke;
pub mod speed_bench;
pub mod tetris;
pub mod tool_eval;

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use chrono::Utc;
use rand::Rng;
use tokio_util::sync::CancellationToken;

use crate::cli::{RunConfig, SuiteKind};
use crate::client::{ChatRequest, ForgeClient, LiveCounters};
use crate::discovery::{TelemetrySampler, read_hostname};
use crate::hygiene;
use crate::models::{
    ClinkReport, CORPUS_VERSION, ClusterTopology, DecodeCellResult, DeepContextDecodePoint,
    DiscoveredInstance, EvalProfileResult, ForgeMetrics, LiveSnapshot, MixedSuiteResult,
    ModelInfo, PrefillPointResult, PrefixCacheCheckResult, Provenance, REPORT_SCHEMA_VERSION,
    SmokeCheckResult, SpeedBenchCategoryCell, SpeedBenchResult, SpeedBenchThroughputCell,
    TOOL_NAME, TetrisSuiteResult, ToolEvalResult,
};

#[derive(Clone, Debug)]
pub enum SuiteEvent {
    Status(String),
    Error(String),
    WarmupDone(f64),
    LiveTick(LiveSnapshot),
    SmokeCheck(SmokeCheckResult),
    PrefillPoint(PrefillPointResult),
    PrefixCache(PrefixCacheCheckResult),
    DeepContextPoint(DeepContextDecodePoint),
    DecodeCell(DecodeCellResult),
    MixedFinished(MixedSuiteResult),
    TetrisFinished(Box<TetrisSuiteResult>),
    EvalFinished(Box<EvalProfileResult>),
    ToolEvalFinished(Box<ToolEvalResult>),
    SpeedBenchQualitativeCell(SpeedBenchCategoryCell),
    SpeedBenchThroughputCell(SpeedBenchThroughputCell),
    SpeedBenchFinished(Box<SpeedBenchResult>),
    TopologySample(ClusterTopology),
    Finished(Box<ClinkReport>),
}

/// Executes the configured suites with pre-run host hygiene capture, explicit warm-up,
/// 250ms live streaming meter, background Apple Silicon / SSH / `lattice` telemetry,
/// and clean partial-save cancellation.
#[allow(clippy::too_many_arguments)]
pub async fn run_all_suites(
    instance: &DiscoveredInstance,
    api_key: Option<String>,
    config: &RunConfig,
    superalloy_bin: Option<&Path>,
    lattice_config: Option<&Path>,
    cluster: Option<String>,
    group: Option<String>,
    cancel: CancellationToken,
    emit: Arc<dyn Fn(SuiteEvent) + Send + Sync>,
) -> ClinkReport {
    let started_at = Utc::now();
    let run_nonce: u64 = rand::thread_rng().r#gen();
    let live_counters = Arc::new(LiveCounters::default());
    let client = ForgeClient::new(&instance.base_url, api_key.clone())
        .expect("discovered base_url must construct reqwest client")
        .with_live_counters(Arc::clone(&live_counters));
    let model = instance.model.clone().unwrap_or_else(|| ModelInfo {
        id: "default".into(),
        ..Default::default()
    });

    // Capture host hygiene snapshot before timed suites
    let sb_owned = superalloy_bin.map(|p| p.to_path_buf());
    let host_hygiene = tokio::task::spawn_blocking(move || {
        hygiene::probe_host_hygiene(sb_owned.as_deref())
    })
    .await
    .ok();
    if let Some(ref hh) = host_hygiene
        && !hh.clean
    {
        emit(SuiteEvent::Status(format!(
            "Host hygiene [{}]: {}",
            hh.status,
            hh.warnings.join("; ")
        )));
    }

    let eff_temp = model.resolve_temperature(config.decode_temperature);
    if eff_temp.clamped {
        emit(SuiteEvent::Status(format!(
            "Sampling note: {} (forge enforces model-card sampling range).",
            eff_temp.header_label()
        )));
    }

    let emit_topo = Arc::clone(&emit);
    let sampler = TelemetrySampler::start(
        instance,
        superalloy_bin,
        lattice_config,
        cluster,
        group,
        Some(Arc::new(move |topo| {
            emit_topo(SuiteEvent::TopologySample(topo));
        })),
    );

    // 250ms real-time streaming meter
    let live_cancel = CancellationToken::new();
    let live_handle = {
        let lc = Arc::clone(&live_counters);
        let c_poll = client.clone();
        let emit_live = Arc::clone(&emit);
        let pc = live_cancel.clone();
        tokio::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_millis(250));
            let mut client_ring: VecDeque<(Instant, u64, u64)> = VecDeque::new();
            let mut metrics_ring: VecDeque<(Instant, ForgeMetrics)> = VecDeque::new();
            let mut tick_idx: u64 = 0;

            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = ticker.tick() => {
                        let now = Instant::now();
                        tick_idx += 1;
                        let tot_c = lc.total_chunks.load(Ordering::Relaxed);
                        let ans_c = lc.answer_chunks.load(Ordering::Relaxed);
                        client_ring.push_back((now, tot_c, ans_c));
                        while client_ring.len() > 8
                            && client_ring.front().is_some_and(|(t, _, _)| now.duration_since(*t) > Duration::from_millis(1250))
                        {
                            client_ring.pop_front();
                        }

                        if tick_idx % 2 == 1
                            && let Ok(m) = c_poll.fetch_metrics().await
                        {
                            metrics_ring.push_back((now, m));
                            while metrics_ring.len() > 6
                                && metrics_ring.front().is_some_and(|(t, _)| now.duration_since(*t) > Duration::from_millis(1600))
                            {
                                metrics_ring.pop_front();
                            }
                        }

                        let (client_tok_s, client_ans_tok_s) = match (client_ring.front(), client_ring.back()) {
                            (Some((t0, c0, a0)), Some((t1, c1, a1))) => {
                                let dt = t1.duration_since(*t0).as_secs_f64();
                                if dt >= 0.2 {
                                    (
                                        c1.saturating_sub(*c0) as f64 / dt,
                                        a1.saturating_sub(*a0) as f64 / dt,
                                    )
                                } else {
                                    (0.0, 0.0)
                                }
                            }
                            _ => (0.0, 0.0),
                        };

                        let mut live_tok_s = client_tok_s;
                        let mut live_prefill_tok_s = 0.0;
                        let mut live_steps_s = 0.0;
                        let mut live_spec_pct = None;
                        let mut live_alpha = None;
                        let mut server_active = 0;
                        let mut server_pending = 0;
                        let mut kv_used_pct = None;

                        if let Some((_, latest)) = metrics_ring.back() {
                            server_active = latest.active;
                            server_pending = latest.pending;
                            if latest.total_pages > 0 {
                                let used = latest.total_pages.saturating_sub(latest.free_pages);
                                kv_used_pct = Some((used as f64 / latest.total_pages as f64) * 100.0);
                            }
                        }
                        if let (Some((t0, m0)), Some((t1, m1))) = (metrics_ring.front(), metrics_ring.back()) {
                            let dt = t1.duration_since(*t0).as_secs_f64();
                            if dt >= 0.4 {
                                let d = crate::models::ForgeMetricsDelta::between(m0, m1, dt);
                                if d.generated_tokens > 0 {
                                    live_tok_s = live_tok_s.max(d.generated_tokens as f64 / dt);
                                }
                                if d.prefill_tokens > 0 {
                                    live_prefill_tok_s = d.prefill_tokens as f64 / dt;
                                }
                                if let Some(sps) = d.verify_steps_per_sec {
                                    live_steps_s = sps;
                                }
                                live_spec_pct = d.speculative_acceptance_rate.map(|r| r * 100.0);
                                live_alpha = d.speculative_alpha;
                            }
                        }

                        emit_live(SuiteEvent::LiveTick(LiveSnapshot {
                            live_tok_s,
                            live_answer_tok_s: client_ans_tok_s,
                            live_prefill_tok_s,
                            live_steps_s,
                            live_spec_pct,
                            live_alpha,
                            active_requests: lc.active_requests.load(Ordering::Relaxed),
                            server_active,
                            server_pending,
                            kv_used_pct,
                            cell_reasoning_tokens: lc.cell_reasoning.load(Ordering::Relaxed),
                            cell_answer_tokens: lc.cell_answer.load(Ordering::Relaxed),
                            cell_target_tokens: lc.cell_target_tokens.load(Ordering::Relaxed),
                        }));
                    }
                }
            }
        })
    };

    // Short warm-up
    let warmup_ms = if !cancel.is_cancelled() {
        emit(SuiteEvent::Status("Warming up `forge` endpoint...".into()));
        let t0 = Instant::now();
        let req = ChatRequest::simple(&model.id, "Reply with OK.", 16);
        let obs = client.chat_completions(&req, Some(&cancel)).await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if obs.ok {
            emit(SuiteEvent::WarmupDone(ms));
        }
        Some(ms)
    } else {
        None
    };

    let auto_thinking_budget = match config.thinking_budget {
        Some(0) => None,
        Some(n) => Some(n),
        None if config.no_thinking => None,
        None => Some(64),
    };

    let mut smoke_res = None;
    let mut prefill_res = None;
    let mut decode_res = None;
    let mut mixed_res = None;
    let mut tetris_res = None;
    let mut eval_results = Vec::new();
    let mut tool_eval_res = None;
    let mut speed_bench_res = None;

    if config.suites.contains(&SuiteKind::Smoke) && !cancel.is_cancelled() {
        smoke_res = Some(smoke::run_smoke_suite(&client, &model, config.seed, &cancel, &*emit).await);
    }

    if config.suites.contains(&SuiteKind::Prefill) && !cancel.is_cancelled() {
        prefill_res = Some(
            prefill::run_prefill_suite(
                &client,
                &model,
                instance.initial_metrics.as_ref(),
                config.seed,
                run_nonce,
                config.profile,
                config.max_prefill_tokens,
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    if config.suites.contains(&SuiteKind::Decode) && !cancel.is_cancelled() {
        let server_cap = model.max_concurrency.unwrap_or(config.max_concurrency).max(1);
        let mut levels: Vec<usize> = config
            .concurrency_levels
            .iter()
            .copied()
            .filter(|&c| c <= server_cap)
            .collect();
        if levels.is_empty() {
            levels.push(1);
        }
        decode_res = Some(
            decode::run_decode_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                &levels,
                decode::DecodeOptions {
                    c1_decode_tokens: config.c1_decode_tokens,
                    batched_decode_tokens: config.decode_tokens,
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    thinking_budget: auto_thinking_budget,
                    agg_mode: config.agg_mode,
                },
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    if config.suites.contains(&SuiteKind::Mixed) && !cancel.is_cancelled() {
        let mix_c = config
            .max_concurrency
            .min(model.max_concurrency.unwrap_or(config.max_concurrency))
            .max(1);
        mixed_res = Some(
            mixed::run_mixed_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                config.profile,
                mix_c,
                config.save_trace.as_deref(),
                config.replay_trace.as_deref(),
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    if config.suites.contains(&SuiteKind::Tetris) && !cancel.is_cancelled() {
        tetris_res = Some(
            tetris::run_tetris_suite(
                &client,
                &model,
                config.seed,
                run_nonce,
                config.decode_temperature,
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    for &suite in &config.suites {
        if cancel.is_cancelled() {
            break;
        }
        if let Some(kind) = evals::EvalKind::from_suite(suite) {
            let res = evals::run_eval_suite(
                &client,
                &model,
                kind,
                config.seed,
                run_nonce,
                &config.eval,
                &cancel,
                &*emit,
            )
            .await;
            eval_results.push(res);
        }
    }

    if config.suites.contains(&SuiteKind::ToolEval) && !cancel.is_cancelled() {
        tool_eval_res = Some(
            tool_eval::run_tool_eval_suite(
                &client,
                &model,
                api_key.as_deref(),
                config.seed,
                &config.eval,
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    let run_sb_qual = config.suites.contains(&SuiteKind::SpeedBench);
    let run_sb_tp = config.suites.contains(&SuiteKind::SpeedBenchThroughput);
    if (run_sb_qual || run_sb_tp) && !cancel.is_cancelled() {
        speed_bench_res = Some(
            speed_bench::run_speed_bench_suite(
                &client,
                &model,
                speed_bench::SpeedBenchRunConfig {
                    run_qualitative: run_sb_qual,
                    run_throughput: run_sb_tp,
                    profile: config.profile,
                    seed: config.seed,
                    concurrency_levels: config.concurrency_levels.clone(),
                    temperature: config.decode_temperature,
                    no_thinking: config.no_thinking,
                    explicit_thinking_budget: config.thinking_budget,
                    opts: config.eval.speed_bench.clone(),
                },
                &cancel,
                &*emit,
            )
            .await,
        );
    }

    live_cancel.cancel();
    let _ = live_handle.await;
    let telemetry = sampler.stop_and_summarize().await;

    let report = ClinkReport {
        tool: TOOL_NAME.to_string(),
        provenance: Provenance {
            tool: TOOL_NAME.to_string(),
            schema_version: REPORT_SCHEMA_VERSION,
            clink_version: env!("CARGO_PKG_VERSION").to_string(),
            corpus_version: CORPUS_VERSION.to_string(),
            run_nonce,
            started_at,
            finished_at: Some(Utc::now()),
            client_hostname: read_hostname(),
            target_url: instance.base_url.clone(),
            discovery_sources: instance.sources.clone(),
            mdns_run_id: instance.mdns.as_ref().and_then(|m| m.run_id.clone()),
            model: Some(model),
            topology: instance.topology.clone(),
            config: config.clone(),
            cancelled_early: cancel.is_cancelled(),
        },
        warmup_ms,
        host_hygiene,
        smoke: smoke_res,
        prefill: prefill_res,
        decode: decode_res,
        mixed: mixed_res,
        tetris: tetris_res,
        evals: eval_results,
        tool_eval: tool_eval_res,
        speed_bench: speed_bench_res,
        telemetry,
    };
    emit(SuiteEvent::Finished(Box::new(report.clone())));
    report
}
