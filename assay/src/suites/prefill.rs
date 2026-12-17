use std::collections::BTreeSet;
use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::cli::Profile;
use crate::client::calibrate::build_calibrated_prefill_prompt;
use crate::client::{ChatRequest, ForgeClient};
use crate::models::{
    DeepContextDecodePoint, DeepContextRetention, ForgeMetrics, ForgeMetricsDelta, ModelInfo,
    PrefillPointResult, PrefillSuiteResult, PrefixCacheCheckResult,
};
use crate::prompts;
use crate::suites::SuiteEvent;

#[derive(Clone, Debug)]
struct PlannedPrefill {
    label: String,
    category: String,
    target_tokens: usize,
}

/// Runs:
/// 1) Cold-prefill sweep: powers of 2 up to `max_prefill` (clamped to `max_model_len`),
///    exact `prefill_chunk_size ± 1` and KV `page_tokens ± 1` boundary probes, and seeded random lengths.
///    Calibrated via `/v1/messages/count_tokens` and verified cold via `Δreused_tokens == 0`.
/// 2) Warm `temper` / GPU prefix-cache reuse & multi-turn branching check.
/// 3) Deep-context decode curve (`8K` vs `32K` / `128K` retention check against the 90% gate).
#[allow(clippy::too_many_arguments)]
pub async fn run_prefill_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    initial_metrics: Option<&ForgeMetrics>,
    seed: u64,
    run_nonce: u64,
    profile: Profile,
    max_prefill_req: usize,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> PrefillSuiteResult {
    let model_cap = model
        .max_model_len
        .map(|m| m.saturating_sub(512))
        .unwrap_or(max_prefill_req);
    let ceiling = max_prefill_req.min(model_cap).max(512);

    let chunk_size = model.prefill_chunk_size;
    let page_tokens = initial_metrics
        .map(|m| m.page_tokens as usize)
        .filter(|&p| p > 0);

    let plan = build_prefill_plan(ceiling, chunk_size, page_tokens, seed, profile);
    let mut points = Vec::with_capacity(plan.len());

    for (idx, item) in plan.iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        emit(SuiteEvent::Status(format!(
            "Cold prefill [{}/{}] {} ({} tok target)...",
            idx + 1,
            plan.len(),
            item.label,
            item.target_tokens
        )));

        let salt = 0x1000_0000_u64 + (idx as u64) * 7919 + seed;
        let (prompt, _calibrated) = build_calibrated_prefill_prompt(
            client,
            &model.id,
            seed,
            salt,
            run_nonce,
            item.target_tokens,
        )
        .await;

        let before = client.fetch_metrics().await.ok();
        if let Some(lc) = client.live_counters() {
            lc.reset_cell(96);
        }
        let mut req = ChatRequest::simple(&model.id, prompt.text, 96);
        req.messages.insert(
            0,
            json!({
                "role": "system",
                "content": format!("{run_nonce:016x}-{salt:016x}-{idx} cold prefill session")
            }),
        );
        req.temperature = None;
        req.seed = Some(seed.wrapping_add(idx as u64));
        req.stream = true;

        let obs = client.chat_completions(&req, Some(cancel)).await;
        if !obs.ok {
            let reason = obs
                .error
                .clone()
                .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
            emit(SuiteEvent::Error(format!(
                "Prefill {} failed: {reason}",
                item.label
            )));
        }
        let after = client.fetch_metrics().await.ok();

        let (reused_delta, host_reused_delta, prefill_tokens_delta, decode_steps_s) =
            match (before, after) {
                (Some(b), Some(a)) => {
                    let decode_wall_s = obs
                        .ttft_ms
                        .map(|t| (obs.total_ms - t).max(1.0) / 1000.0)
                        .unwrap_or((obs.total_ms / 1000.0).max(0.001));
                    let delta = ForgeMetricsDelta::between(&b, &a, decode_wall_s);
                    (
                        delta.reused_tokens,
                        delta.host_reused_tokens,
                        (delta.prefill_tokens > 0).then_some(delta.prefill_tokens),
                        delta.verify_steps_per_sec,
                    )
                }
                _ => (0, 0, None, None),
            };

        let prefill_coverage_ok = match (prefill_tokens_delta, obs.prompt_tokens) {
            (Some(pf), Some(pt)) if pt > 64 => pf >= pt.saturating_sub(32),
            _ => true,
        };
        let verified_cold = reused_delta == 0 && host_reused_delta == 0 && prefill_coverage_ok;

        let effective_prefill_toks = prefill_tokens_delta.or(obs.prompt_tokens);
        let prefill_tok_s = match (effective_prefill_toks, obs.ttft_ms) {
            (Some(pt), Some(ttft)) if ttft > 0.0 => Some(pt as f64 / (ttft / 1000.0)),
            _ => None,
        };
        let combined_out = format!("{} {}", obs.full_text, obs.reasoning_text);
        let needle_matched = combined_out.contains(&prompt.needle);

        let pt_res = PrefillPointResult {
            label: item.label.clone(),
            category: item.category.clone(),
            target_tokens: item.target_tokens,
            actual_prompt_tokens: obs.prompt_tokens,
            actual_prefilled_tokens: prefill_tokens_delta,
            completion_tokens: obs.completion_tokens,
            ttft_ms: obs.ttft_ms,
            prefill_tok_s,
            decode_tok_s: obs.decode_tok_s,
            decode_steps_per_sec: decode_steps_s,
            reused_tokens_delta: reused_delta,
            host_reused_tokens_delta: host_reused_delta,
            verified_cold,
            needle_expected: prompt.needle,
            needle_matched,
            hygiene_clean: obs.hygiene.is_clean(),
            ok: obs.ok,
            error: obs.error,
        };
        emit(SuiteEvent::PrefillPoint(pt_res.clone()));
        points.push(pt_res);
    }

    let prefix_cache_check = if !cancel.is_cancelled() {
        emit(SuiteEvent::Status(
            "Running warm `temper` prefix-cache & multi-turn branch check...".into(),
        ));
        let res = run_prefix_cache_check(client, model, seed, run_nonce, ceiling, cancel).await;
        emit(SuiteEvent::PrefixCache(res.clone()));
        Some(res)
    } else {
        None
    };

    let deep_context_decode = if !cancel.is_cancelled() {
        run_deep_context_decode_curve(
            client, model, seed, run_nonce, profile, ceiling, cancel, emit,
        )
        .await
    } else {
        Vec::new()
    };

    let retention = compute_deep_context_retention(&deep_context_decode);

    PrefillSuiteResult {
        points,
        prefix_cache_check,
        deep_context_decode,
        retention,
    }
}

pub fn compute_deep_context_retention(
    points: &[DeepContextDecodePoint],
) -> Option<DeepContextRetention> {
    let rate_at = |target: usize| -> Option<f64> {
        points
            .iter()
            .find(|p| p.ok && p.context_tokens_target == target)
            .and_then(|p| p.decode_tok_s)
    };
    let r_8k = rate_at(8_192).or_else(|| rate_at(1_024));
    let r_32k = rate_at(32_768);
    let r_128k = rate_at(131_072);
    if r_8k.is_none() && r_32k.is_none() && r_128k.is_none() {
        return None;
    }
    let retention_32k_vs_8k_pct = match (r_8k, r_32k) {
        (Some(b), Some(d)) if b > 0.0 => Some((d / b) * 100.0),
        _ => None,
    };
    let retention_128k_vs_8k_pct = match (r_8k, r_128k) {
        (Some(b), Some(d)) if b > 0.0 => Some((d / b) * 100.0),
        _ => None,
    };
    let gate_128k_pass = retention_128k_vs_8k_pct.map(|pct| pct >= 90.0);
    Some(DeepContextRetention {
        baseline_8k_tok_s: r_8k,
        decode_32k_tok_s: r_32k,
        decode_128k_tok_s: r_128k,
        retention_32k_vs_8k_pct,
        retention_128k_vs_8k_pct,
        gate_128k_pass,
    })
}

fn build_prefill_plan(
    ceiling: usize,
    chunk_size: Option<usize>,
    page_tokens: Option<usize>,
    seed: u64,
    profile: Profile,
) -> Vec<PlannedPrefill> {
    let mut seen = BTreeSet::new();
    let mut plan = Vec::new();

    let mut p = 512usize;
    while p <= ceiling {
        if seen.insert(p) {
            plan.push(PlannedPrefill {
                label: format_tok_label(p),
                category: "power_of_2".into(),
                target_tokens: p,
            });
        }
        p = p.saturating_mul(2);
    }

    let mut boundaries = Vec::new();
    if let Some(cs) = chunk_size {
        boundaries.push(("chunk", cs));
        if cs * 2 <= ceiling {
            boundaries.push(("2xchunk", cs * 2));
        }
    } else if ceiling >= 2048 {
        boundaries.push(("chunk", 2048));
    }
    if let Some(pt) = page_tokens
        && pt >= 16
    {
        boundaries.push(("page", pt));
        if pt * 8 <= ceiling {
            boundaries.push(("8xpage", pt * 8));
        }
    }

    let boundary_offsets: &[isize] = match profile {
        Profile::Quick => &[-1, 1],
        Profile::C1 | Profile::Standard | Profile::Full => &[-1, 0, 1],
    };
    for (tag, base) in boundaries {
        for &off in boundary_offsets {
            let val = (base as isize + off).max(128) as usize;
            if val <= ceiling && seen.insert(val) {
                let sign = if off < 0 {
                    format!("{off}")
                } else if off > 0 {
                    format!("+{off}")
                } else {
                    String::new()
                };
                plan.push(PlannedPrefill {
                    label: format!("{tag}{sign} ({val})"),
                    category: "boundary".into(),
                    target_tokens: val,
                });
            }
        }
    }

    let random_count = match profile {
        Profile::Quick => 1,
        Profile::C1 => 2,
        Profile::Standard => 3,
        Profile::Full => 5,
    };
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
    let lo_log = (512.0f64).ln();
    let hi_log = (ceiling as f64).ln().max(lo_log + 0.1);
    for i in 0..random_count {
        let frac = (i as f64 + rng.r#gen::<f64>()) / random_count as f64;
        let raw = (lo_log + frac * (hi_log - lo_log)).exp().round() as usize;
        let val = if raw.is_power_of_two() {
            (raw + 37).min(ceiling)
        } else {
            raw.clamp(384, ceiling)
        };
        if seen.insert(val) {
            plan.push(PlannedPrefill {
                label: format!("rand-{val}"),
                category: "random".into(),
                target_tokens: val,
            });
        }
    }

    plan.sort_by_key(|p| p.target_tokens);
    plan
}

async fn run_prefix_cache_check(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    ceiling: usize,
    cancel: &CancellationToken,
) -> PrefixCacheCheckResult {
    let target = ceiling.min(4096).max(512);
    let shared = prompts::build_cold_prefill_prompt(seed, 0xCAFE_BABE, run_nonce, target / 20);
    let shared_sys = format!(
        "{run_nonce:016x}-prefix-check You are a superalloy metallurgy analyst. Reference log:\n{}",
        shared.text
    );

    let req1 = ChatRequest {
        model: model.id.clone(),
        messages: vec![
            json!({"role": "system", "content": &shared_sys}),
            json!({"role": "user", "content": "Acknowledge receipt in five words."}),
        ],
        max_tokens: Some(24),
        temperature: None,
        seed: Some(seed),
        stream: true,
        stop: None,
        tools: None,
        response_format: None,
        logprobs: None,
        extra: None,
    };
    let obs1 = client.chat_completions(&req1, Some(cancel)).await;

    let m_before = client.fetch_metrics().await.ok();
    let req2 = ChatRequest {
        model: model.id.clone(),
        messages: vec![
            json!({"role": "system", "content": &shared_sys}),
            json!({"role": "user", "content": "Acknowledge receipt in five words."}),
            json!({"role": "assistant", "content": if obs1.full_text.is_empty() { "Acknowledged foundry telemetry receipt." } else { &obs1.full_text }}),
            json!({"role": "user", "content": "Now quote the CANONICAL ASSAY CALIBRATION CODE from the system log."}),
        ],
        max_tokens: Some(32),
        temperature: None,
        seed: Some(seed),
        stream: true,
        stop: None,
        tools: None,
        response_format: None,
        logprobs: None,
        extra: None,
    };
    let obs2 = client.chat_completions(&req2, Some(cancel)).await;
    let m_after = client.fetch_metrics().await.ok();

    let warm_reused = match (m_before, m_after) {
        (Some(b), Some(a)) => {
            a.reused_tokens.saturating_sub(b.reused_tokens)
                + a.host_reused_tokens.saturating_sub(b.host_reused_tokens)
        }
        _ => 0,
    };

    let req_branch = ChatRequest {
        model: model.id.clone(),
        messages: vec![
            json!({"role": "system", "content": &shared_sys}),
            json!({"role": "user", "content": "Give a one-sentence summary of the log style."}),
        ],
        max_tokens: Some(40),
        temperature: None,
        seed: Some(seed),
        stream: true,
        stop: None,
        tools: None,
        response_format: None,
        logprobs: None,
        extra: None,
    };
    let obs_branch = client.chat_completions(&req_branch, Some(cancel)).await;

    let speedup_x = match (obs1.ttft_ms, obs2.ttft_ms) {
        (Some(c), Some(w)) if w > 0.0 => Some(c / w),
        _ => None,
    };
    let ok = obs1.ok && obs2.ok && obs_branch.ok;

    PrefixCacheCheckResult {
        label: format!("Shared {target} tok prefix + branch"),
        cold_ttft_ms: obs1.ttft_ms,
        warm_ttft_ms: obs2.ttft_ms,
        speedup_x,
        warm_reused_tokens: warm_reused,
        branch_turn_ok: obs_branch.ok && obs_branch.hygiene.is_clean(),
        ok,
        detail: format!(
            "cold={} warm={} speedup={} reused={} tok branch_ok={}",
            fmt_ms(obs1.ttft_ms),
            fmt_ms(obs2.ttft_ms),
            speedup_x
                .map(|x| format!("{x:.2}x"))
                .unwrap_or_else(|| "--".into()),
            warm_reused,
            obs_branch.ok
        ),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_deep_context_decode_curve(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    profile: Profile,
    ceiling: usize,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> Vec<DeepContextDecodePoint> {
    // Always anchor on 8K whenever ceiling permits so 8K vs 32K/128K retention is directly measured!
    let depths: Vec<usize> = match profile {
        Profile::Quick => vec![1024, 4096, 8192],
        Profile::C1 => vec![1024, 8192, 32_768],
        Profile::Standard => vec![8192, 32_768, 65_536],
        Profile::Full => vec![8192, 32_768, 65_536, 131_072],
    }
    .into_iter()
    .filter(|&d| d <= ceiling)
    .collect();

    let decode_len = match profile {
        Profile::Quick => 64,
        Profile::C1 | Profile::Standard => 192,
        Profile::Full => 256,
    };

    let mut out = Vec::with_capacity(depths.len());
    for (i, depth) in depths.into_iter().enumerate() {
        if cancel.is_cancelled() {
            break;
        }
        emit(SuiteEvent::Status(format!(
            "Deep-context decode @ {} tok context ({decode_len} output tok)...",
            format_tok_label(depth)
        )));

        let salt = 0x5555_0000_u64 + (i as u64) * 3571 + seed;
        let (mut prompt, _) =
            build_calibrated_prefill_prompt(client, &model.id, seed, salt, run_nonce, depth).await;
        prompt.text.push_str(
            "\n\nAfter stating the code, write a detailed 300-word technical audit of the foundry logs above.",
        );

        let before = client.fetch_metrics().await.ok();
        if let Some(lc) = client.live_counters() {
            lc.reset_cell(decode_len as u64);
        }
        let t0 = Instant::now();
        let mut req = ChatRequest::simple(&model.id, prompt.text, decode_len);
        req.temperature = None;
        req.seed = Some(seed + 100 + i as u64);
        req.stream = true;

        let obs = client.chat_completions(&req, Some(cancel)).await;
        if !obs.ok {
            let reason = obs
                .error
                .clone()
                .unwrap_or_else(|| format!("HTTP {}", obs.http_status));
            emit(SuiteEvent::Error(format!(
                "Deep-context @{} failed: {reason}",
                format_tok_label(depth)
            )));
        }
        let wall_s = t0.elapsed().as_secs_f64();
        let after = client.fetch_metrics().await.ok();

        let decode_wall_s = obs
            .ttft_ms
            .map(|ttft| (obs.total_ms - ttft).max(1.0) / 1000.0)
            .unwrap_or(wall_s.max(0.001));
        let delta = match (before, after) {
            (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, decode_wall_s)),
            _ => None,
        };

        let pt = DeepContextDecodePoint {
            context_tokens_target: depth,
            actual_prompt_tokens: obs.prompt_tokens,
            completion_tokens: obs.completion_tokens,
            ttft_ms: obs.ttft_ms,
            decode_tok_s: obs.decode_tok_s,
            verify_steps_per_sec: delta.as_ref().and_then(|d| d.verify_steps_per_sec),
            speculative_acceptance_rate: delta
                .as_ref()
                .and_then(|d| d.speculative_acceptance_rate),
            speculative_alpha: delta.as_ref().and_then(|d| d.speculative_alpha),
            tokens_per_verify_step: delta.as_ref().and_then(|d| d.tokens_per_verify_step),
            itl_stats: obs.itl_stats,
            ok: obs.ok,
            error: obs.error,
        };
        emit(SuiteEvent::DeepContextPoint(pt.clone()));
        out.push(pt);
    }
    out
}

fn format_tok_label(n: usize) -> String {
    if n >= 1024 && n % 1024 == 0 {
        format!("{}K", n / 1024)
    } else {
        format!("{n}")
    }
}

fn fmt_ms(v: Option<f64>) -> String {
    v.map(|m| format!("{m:.1}ms"))
        .unwrap_or_else(|| "--".into())
}
