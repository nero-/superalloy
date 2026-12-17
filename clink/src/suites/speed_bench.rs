//! Quick high-signal C1/C4 decode + prefill + speculative acceptance `alpha` speed bench.
//! 100% pure Rust (built-in multi-domain corpus + optional local `.jsonl` file loader, zero Python).

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use tokio::sync::Barrier;
use tokio_util::sync::CancellationToken;

use crate::cli::{Profile, SpeedBenchOptions};
use crate::client::{ChatRequest, ForgeClient};
use crate::models::{
    ForgeMetricsDelta, ModelInfo, SpeedBenchCategoryCell, SpeedBenchResult,
    SpeedBenchThroughputCell,
};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

#[derive(Clone, Debug)]
pub struct SpeedBenchRunConfig {
    pub run_qualitative: bool,
    pub run_throughput: bool,
    pub profile: Profile,
    pub seed: u64,
    pub concurrency_levels: Vec<usize>,
    pub temperature: Option<f64>,
    pub no_thinking: bool,
    pub explicit_thinking_budget: Option<u32>,
    pub opts: SpeedBenchOptions,
}

#[derive(Clone, Debug)]
struct BenchPrompt {
    category: String,
    prompt: String,
}

fn builtin_speed_bench_prompts(seed: u64) -> Vec<BenchPrompt> {
    vec![
        BenchPrompt {
            category: "coding".into(),
            prompt: format!(
                "[sb:{seed}:code1] Write a complete Rust ring buffer with push, pop, capacity, and unit tests."
            ),
        },
        BenchPrompt {
            category: "coding".into(),
            prompt: format!(
                "[sb:{seed}:code2] Implement a lock-free atomic histogram in Rust with percentile queries."
            ),
        },
        BenchPrompt {
            category: "math".into(),
            prompt: format!(
                "[sb:{seed}:math1] Derive the closed-form solution for the damped harmonic oscillator and analyze critical damping."
            ),
        },
        BenchPrompt {
            category: "stem".into(),
            prompt: format!(
                "[sb:{seed}:stem1] Explain roofline analysis for W4A8 quantized GEMM vs BF16 GEMM on Apple Silicon unified memory."
            ),
        },
        BenchPrompt {
            category: "prose".into(),
            prompt: format!(
                "[sb:{seed}:prose1] Write a crisp 300-word technical field report describing an alpine radio observatory winter shift."
            ),
        },
    ]
}

fn load_jsonl_prompts(path: &Path) -> Vec<BenchPrompt> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let cat = val["category"]
                .as_str()
                .unwrap_or("custom")
                .to_string();
            let prompt = val["prompt"]
                .as_str()
                .map(str::to_owned)
                .or_else(|| {
                    val["turns"]
                        .as_array()
                        .and_then(|a| a.first())
                        .and_then(|v| v.as_str())
                        .map(str::to_owned)
                });
            if let Some(p) = prompt {
                out.push(BenchPrompt {
                    category: cat,
                    prompt: p,
                });
            }
        }
    }
    out
}

pub async fn run_speed_bench_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    cfg: SpeedBenchRunConfig,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> SpeedBenchResult {
    let wall_start = Instant::now();
    let max_tokens = cfg.opts.max_tokens.unwrap_or(match cfg.profile {
        Profile::Quick => 128,
        Profile::C1 | Profile::Standard => 256,
        Profile::Full => 512,
    });

    let (prompts_vec, dataset_source) = match cfg.opts.data_path.as_deref() {
        Some(p) => {
            let loaded = load_jsonl_prompts(p);
            if loaded.is_empty() {
                (
                    builtin_speed_bench_prompts(cfg.seed),
                    format!("builtin-fallback (no valid rows in {})", p.display()),
                )
            } else {
                (loaded, p.display().to_string())
            }
        }
        None => (
            builtin_speed_bench_prompts(cfg.seed),
            "clink-builtin-speed-bench".into(),
        ),
    };

    let mut result = SpeedBenchResult {
        ok: true,
        dataset_source,
        max_tokens_per_turn: max_tokens,
        per_category_cap: cfg.opts.per_category,
        ..Default::default()
    };

    // 1. High-signal 2K cold prefill probe
    if !cancel.is_cancelled() {
        emit(SuiteEvent::Status(
            "Speed-Bench: measuring 2K cold prefill throughput...".into(),
        ));
        let pf_prompt = prompts::build_cold_prefill_prompt(cfg.seed, 0x5B01, cfg.seed ^ 0x1234, 96);
        let req = ChatRequest::simple(&model.id, pf_prompt.text, 32);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        if let (Some(pt), Some(ttft)) = (obs.prompt_tokens, obs.ttft_ms)
            && ttft > 0.0
        {
            result.prefill_tok_s = Some(pt as f64 / (ttft / 1000.0));
        }
    }

    // 2. Qualitative C1 domain cells (measuring speculative alpha & decode tok/s)
    if cfg.run_qualitative && !cancel.is_cancelled() {
        let mut by_cat: std::collections::BTreeMap<String, Vec<String>> =
            std::collections::BTreeMap::new();
        for bp in prompts_vec {
            if !cfg.opts.categories.is_empty()
                && !cfg
                    .opts
                    .categories
                    .iter()
                    .any(|c| c.eq_ignore_ascii_case(&bp.category))
            {
                continue;
            }
            by_cat.entry(bp.category).or_default().push(bp.prompt);
        }

        for (cat, list) in by_cat {
            if cancel.is_cancelled() {
                break;
            }
            let cap = cfg.opts.per_category.unwrap_or(2);
            let slice = if cap == 0 {
                &list[..]
            } else {
                &list[..list.len().min(cap)]
            };
            emit(SuiteEvent::Status(format!(
                "Speed-Bench [C1 {}] ({} prompts, {} tok)...",
                cat,
                slice.len(),
                max_tokens
            )));

            let before = client.fetch_metrics().await.ok();
            let cell_start = Instant::now();
            let mut ok_n = 0usize;
            let mut fail_n = 0usize;
            let mut tot_pt = 0u64;
            let mut tot_ct = 0u64;
            let mut decs = Vec::new();
            let mut ttfts = Vec::new();
            let mut itls = Vec::new();
            let mut errs = Vec::new();

            for (i, p) in slice.iter().enumerate() {
                if cancel.is_cancelled() {
                    break;
                }
                let mut req = ChatRequest::simple(&model.id, p.clone(), max_tokens);
                req.temperature = cfg.temperature;
                req.seed = Some(cfg.seed.wrapping_add(i as u64));
                let obs = client.chat_completions(&req, Some(cancel)).await;
                if obs.ok {
                    ok_n += 1;
                } else {
                    fail_n += 1;
                    if let Some(e) = obs.error {
                        errs.push(e);
                    }
                }
                tot_pt += obs.prompt_tokens.unwrap_or(0);
                tot_ct += obs.completion_tokens.unwrap_or(obs.answer_tokens_est as u64);
                if let Some(d) = obs.decode_tok_s {
                    decs.push(d);
                }
                if let Some(t) = obs.ttft_ms {
                    ttfts.push(t);
                }
                itls.extend_from_slice(&obs.itl_ms);
            }

            let wall_s = cell_start.elapsed().as_secs_f64().max(0.001);
            let after = client.fetch_metrics().await.ok();
            let delta = match (before, after) {
                (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, wall_s)),
                _ => None,
            };

            let cell = SpeedBenchCategoryCell {
                category: cat,
                prompts_total: slice.len(),
                prompts_ok: ok_n,
                prompts_failed: fail_n,
                turns_completed: ok_n,
                concurrency: 1,
                wall_s,
                total_prompt_tokens: tot_pt,
                total_completion_tokens: tot_ct,
                aggregate_tok_s: tot_ct as f64 / wall_s,
                prefill_tok_s: result.prefill_tok_s,
                request_decode_tok_s: stats::summarize(&decs),
                ttft_ms: stats::summarize(&ttfts),
                itl_ms: stats::summarize(&itls),
                mean_acceptance_len: delta.as_ref().and_then(|d| d.speculative_alpha),
                speculative_acceptance_rate: delta
                    .as_ref()
                    .and_then(|d| d.speculative_acceptance_rate),
                verify_steps_per_sec: delta.as_ref().and_then(|d| d.verify_steps_per_sec),
                effective_weight_bandwidth_gb_s: delta
                    .as_ref()
                    .and_then(|d| d.effective_weight_bandwidth_gb_s),
                metrics_delta: delta,
                error_samples: errs,
            };
            emit(SuiteEvent::SpeedBenchQualitativeCell(cell.clone()));
            result.qualitative.push(cell);
        }
    }

    // 3. C4 throughput burst cell (quick C4 signal even when only `speed-bench` is invoked)
    let run_c4 = cfg.run_throughput || cfg.run_qualitative;
    if run_c4 && !cancel.is_cancelled() {
        let c4 = model.max_concurrency.unwrap_or(4).min(4).max(1);
        emit(SuiteEvent::Status(format!(
            "Speed-Bench: measuring C{c4} throughput & speculative alpha ({max_tokens} tok)..."
        )));
        let before = client.fetch_metrics().await.ok();
        let start = Instant::now();
        let barrier = Arc::new(Barrier::new(c4));
        let mut handles = Vec::with_capacity(c4);
        for slot in 0..c4 {
            let c = client.clone();
            let mid = model.id.clone();
            let bar = Arc::clone(&barrier);
            let tok = cancel.clone();
            let p = prompts::decode_prompt(
                crate::models::DecodeDomain::Coding,
                cfg.seed,
                cfg.seed ^ 0x5B04,
                slot,
                max_tokens,
            );
            handles.push(tokio::spawn(async move {
                bar.wait().await;
                let req = ChatRequest::simple(mid, p, max_tokens);
                c.chat_completions(&req, Some(&tok)).await
            }));
        }

        let mut ok_n = 0usize;
        let mut fail_n = 0usize;
        let mut tot_pt = 0u64;
        let mut tot_ct = 0u64;
        let mut decs = Vec::new();
        let mut ttfts = Vec::new();
        let mut itls = Vec::new();
        let mut errs = Vec::new();
        for h in handles {
            if let Ok(obs) = h.await {
                if obs.ok {
                    ok_n += 1;
                } else {
                    fail_n += 1;
                    if let Some(e) = obs.error {
                        errs.push(e);
                    }
                }
                tot_pt += obs.prompt_tokens.unwrap_or(0);
                tot_ct += obs.completion_tokens.unwrap_or(obs.answer_tokens_est as u64);
                if let Some(d) = obs.decode_tok_s {
                    decs.push(d);
                }
                if let Some(t) = obs.ttft_ms {
                    ttfts.push(t);
                }
                itls.extend_from_slice(&obs.itl_ms);
            }
        }
        let wall_s = start.elapsed().as_secs_f64().max(0.001);
        let after = client.fetch_metrics().await.ok();
        let delta = match (before, after) {
            (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, wall_s)),
            _ => None,
        };
        let agg = tot_ct as f64 / wall_s;
        result.c4_decode_tok_s = Some(agg);

        let tp_cell = SpeedBenchThroughputCell {
            isl_label: "short".into(),
            isl_target_tokens: 256,
            entropy_tier: "mixed".into(),
            concurrency: c4,
            prompts_total: c4,
            prompts_ok: ok_n,
            prompts_failed: fail_n,
            wall_s,
            total_prompt_tokens: tot_pt,
            total_completion_tokens: tot_ct,
            aggregate_tok_s: agg,
            sustained_agg_tok_s: agg,
            request_decode_tok_s: stats::summarize(&decs),
            ttft_ms: stats::summarize(&ttfts),
            itl_ms: stats::summarize(&itls),
            mean_acceptance_len: delta.as_ref().and_then(|d| d.speculative_alpha),
            speculative_acceptance_rate: delta
                .as_ref()
                .and_then(|d| d.speculative_acceptance_rate),
            verify_steps_per_sec: delta.as_ref().and_then(|d| d.verify_steps_per_sec),
            effective_weight_bandwidth_gb_s: delta
                .as_ref()
                .and_then(|d| d.effective_weight_bandwidth_gb_s),
            metrics_delta: delta,
            error_samples: errs,
        };
        emit(SuiteEvent::SpeedBenchThroughputCell(tp_cell.clone()));
        result.throughput.push(tp_cell);
    }

    // Macro averages across qualitative C1 domains
    let alphas: Vec<f64> = result
        .qualitative
        .iter()
        .filter_map(|c| c.mean_acceptance_len)
        .collect();
    if !alphas.is_empty() {
        result.macro_acceptance_len = Some(alphas.iter().sum::<f64>() / alphas.len() as f64);
    }
    let rates: Vec<f64> = result
        .qualitative
        .iter()
        .filter_map(|c| c.speculative_acceptance_rate)
        .collect();
    if !rates.is_empty() {
        result.macro_spec_acceptance_rate = Some(rates.iter().sum::<f64>() / rates.len() as f64);
    }
    let c1_decs: Vec<f64> = result
        .qualitative
        .iter()
        .filter(|c| c.request_decode_tok_s.count > 0)
        .map(|c| c.request_decode_tok_s.mean)
        .collect();
    if !c1_decs.is_empty() {
        let mean = c1_decs.iter().sum::<f64>() / c1_decs.len() as f64;
        result.macro_decode_tok_s = Some(mean);
        result.c1_decode_tok_s = Some(mean);
    }

    result.wall_s = wall_start.elapsed().as_secs_f64();
    emit(SuiteEvent::SpeedBenchFinished(Box::new(result.clone())));
    result
}
