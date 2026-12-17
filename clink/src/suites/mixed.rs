use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::json;
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::cli::Profile;
use crate::client::{AnthropicRequest, ChatRequest, CompletionRequest, ForgeClient};
use crate::models::{
    ApiProtocol, DecodeDomain, ForgeMetricsDelta, MixedSuiteResult, MixedTraceEvent, ModelInfo,
    RequestObservation, TraceMessage,
};
use crate::prompts;
use crate::stats;
use crate::suites::SuiteEvent;

/// Generates a deterministic, replayable multi-user mixed workload combining heavy cold prefills
/// with concurrent decode traffic across OpenAI Chat, Completions, and Anthropic Messages APIs.
pub fn generate_mixed_trace(
    seed: u64,
    users: usize,
    turns_per_user: usize,
    max_context_tokens: usize,
) -> Vec<MixedTraceEvent> {
    let mut rng = SmallRng::seed_from_u64(seed ^ 0xD1B5_4A32_D192_ED03);
    let mut events = Vec::new();
    let mut event_id = 1u64;
    let ctx_cap = max_context_tokens.clamp(1024, 16_384);

    for u in 0..users.max(1) {
        let session_id = format!("user-{u:02}");
        let base_offset_ms = rng.gen_range(0..=900) as u64;
        let persona = u % 5;

        let warm_prefix = prompts::build_cold_prefill_prompt(seed, 0x7770 + u as u64, 0, 36);

        for turn in 0..turns_per_user.max(1) {
            let arrival_offset_ms = base_offset_ms + (turn as u64) * rng.gen_range(120..=380);
            let prompt_seed = rng.r#gen::<u64>();

            let (kind, protocol, max_tokens, target_ctx, messages, needle) = match persona {
                0 => {
                    let target = [2048, 4096, 6144, 8192][turn % 4].min(ctx_cap);
                    let blocks = (target / 20).max(16);
                    let cp = prompts::build_cold_prefill_prompt(seed, prompt_seed, 0, blocks);
                    (
                        "cold_prefill".to_string(),
                        ApiProtocol::ChatCompletions,
                        48,
                        target,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: cp.text,
                        }],
                        Some(cp.needle),
                    )
                }
                1 => {
                    let mut msgs = vec![TraceMessage {
                        role: "system".into(),
                        content: format!("Foundry reference dossier:\n{}", warm_prefix.text),
                    }];
                    for t in 0..turn {
                        msgs.push(TraceMessage {
                            role: "user".into(),
                            content: format!("Checkpoint {t}: confirm kiln telemetry status."),
                        });
                        msgs.push(TraceMessage {
                            role: "assistant".into(),
                            content: format!("Kiln telemetry nominal at checkpoint {t}."),
                        });
                    }
                    msgs.push(TraceMessage {
                        role: "user".into(),
                        content: if turn == turns_per_user - 1 {
                            "State the CANONICAL CLINK CALIBRATION CODE from the dossier, then summarize sensor drift in 80 words.".into()
                        } else {
                            format!("Analyze sensor drift for interval {turn} in 120 words.")
                        },
                    });
                    (
                        "warm_chat".to_string(),
                        ApiProtocol::ChatCompletions,
                        180,
                        1024 + turn * 128,
                        msgs,
                        (turn == turns_per_user - 1).then(|| warm_prefix.needle.clone()),
                    )
                }
                2 => {
                    let p = prompts::decode_prompt(DecodeDomain::Coding, prompt_seed, 0, turn, 240);
                    (
                        "coding_decode".to_string(),
                        ApiProtocol::AnthropicMessages,
                        240,
                        256,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: p,
                        }],
                        None,
                    )
                }
                3 => {
                    let dom = if turn % 2 == 0 {
                        DecodeDomain::Prose
                    } else {
                        DecodeDomain::Stem
                    };
                    let p = prompts::decode_prompt(dom, prompt_seed, 0, turn, 220);
                    (
                        "prose_decode".to_string(),
                        ApiProtocol::Completions,
                        220,
                        256,
                        vec![TraceMessage {
                            role: "user".into(),
                            content: p,
                        }],
                        None,
                    )
                }
                _ => (
                    "tool_turn".to_string(),
                    if turn % 2 == 0 {
                        ApiProtocol::ChatCompletions
                    } else {
                        ApiProtocol::AnthropicMessages
                    },
                    140,
                    256,
                    vec![TraceMessage {
                        role: "user".into(),
                        content: format!(
                            "[turn:{turn}] Query get_foundry_telemetry for Kiln-{} in celsius.",
                            u + turn
                        ),
                    }],
                    None,
                ),
            };

            events.push(MixedTraceEvent {
                event_id,
                session_id: session_id.clone(),
                turn_index: turn,
                arrival_offset_ms,
                kind,
                protocol,
                max_tokens,
                prompt_seed,
                target_context_tokens: target_ctx,
                messages,
                needle_expected: needle,
            });
            event_id += 1;
        }
    }

    events.sort_by_key(|e| (e.arrival_offset_ms, e.event_id));
    events
}

pub fn save_trace_jsonl(path: &Path, events: &[MixedTraceEvent]) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut out = String::new();
    for ev in events {
        out.push_str(&serde_json::to_string(ev)?);
        out.push('\n');
    }
    fs::write(path, out).with_context(|| format!("failed writing trace to {}", path.display()))?;
    Ok(())
}

pub fn load_trace_jsonl(path: &Path) -> Result<Vec<MixedTraceEvent>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed reading trace from {}", path.display()))?;
    let mut events = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let ev: MixedTraceEvent = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSONL on line {}", idx + 1))?;
        events.push(ev);
    }
    Ok(events)
}

pub fn hash_trace(events: &[MixedTraceEvent]) -> String {
    let mut hasher = Sha256::new();
    for ev in events {
        if let Ok(line) = serde_json::to_string(ev) {
            hasher.update(line.as_bytes());
            hasher.update(b"\n");
        }
    }
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

#[allow(clippy::too_many_arguments)]
pub async fn run_mixed_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    profile: Profile,
    concurrency: usize,
    save_trace: Option<&Path>,
    replay_trace: Option<&Path>,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> MixedSuiteResult {
    let turns = match profile {
        Profile::Quick | Profile::C1 => 2,
        Profile::Standard => 3,
        Profile::Full => 4,
    };
    let max_ctx = model
        .max_model_len
        .map(|m| m.saturating_sub(512))
        .unwrap_or(16_384);

    let (events, trace_path_used) = if let Some(path) = replay_trace {
        match load_trace_jsonl(path) {
            Ok(evs) => {
                emit(SuiteEvent::Status(format!(
                    "Replaying {} mixed events from {} @ C{concurrency}...",
                    evs.len(),
                    path.display()
                )));
                (evs, Some(path.display().to_string()))
            }
            Err(e) => {
                emit(SuiteEvent::Status(format!(
                    "Failed loading replay trace ({e}); generating seeded trace..."
                )));
                (
                    generate_mixed_trace(seed, concurrency.max(2), turns, max_ctx),
                    None,
                )
            }
        }
    } else {
        let evs = generate_mixed_trace(seed, concurrency.max(2), turns, max_ctx);
        if let Some(path) = save_trace {
            let _ = save_trace_jsonl(path, &evs);
        }
        emit(SuiteEvent::Status(format!(
            "Running {} simultaneous prefill+decode mixed events @ C{concurrency}...",
            evs.len()
        )));
        (evs, save_trace.map(|p| p.display().to_string()))
    };

    let trace_sha256 = hash_trace(&events);
    let trace_events_total = events.len();
    let before = client.fetch_metrics().await.ok();
    let wall_start = Instant::now();

    let peak_active = Arc::new(AtomicU64::new(0));
    let peak_pending = Arc::new(AtomicU64::new(0));
    let min_free_pages = Arc::new(Mutex::new(None::<u64>));
    let step_samples = Arc::new(Mutex::new(Vec::<(f64, u64)>::new()));
    if let Some(ref b) = before {
        let steps_0 = b
            .verify_steps
            .max(b.speculative_steps)
            .max(b.scheduler_executions_total);
        step_samples.lock().unwrap().push((0.0, steps_0));
    }

    let poll_cancel = CancellationToken::new();
    let poll_handle = {
        let c = client.clone();
        let pa = Arc::clone(&peak_active);
        let pp = Arc::clone(&peak_pending);
        let mfp = Arc::clone(&min_free_pages);
        let ss = Arc::clone(&step_samples);
        let pc = poll_cancel.clone();
        tokio::spawn(async move {
            let mut iv = tokio::time::interval(Duration::from_millis(500));
            iv.tick().await;
            loop {
                tokio::select! {
                    _ = pc.cancelled() => break,
                    _ = iv.tick() => {
                        if let Ok(m) = c.fetch_metrics().await {
                            let t = wall_start.elapsed().as_secs_f64();
                            pa.fetch_max(m.active, Ordering::Relaxed);
                            pp.fetch_max(m.pending, Ordering::Relaxed);
                            if m.total_pages > 0
                                && let Ok(mut g) = mfp.lock()
                            {
                                *g = Some(g.map_or(m.free_pages, |cur| cur.min(m.free_pages)));
                            }
                            let steps_n = m
                                .verify_steps
                                .max(m.speculative_steps)
                                .max(m.scheduler_executions_total);
                            if let Ok(mut g) = ss.lock() {
                                g.push((t, steps_n));
                            }
                        }
                    }
                }
            }
        })
    };

    let sem = Arc::new(Semaphore::new(concurrency.max(1)));
    let mut handles = Vec::with_capacity(events.len());
    let nonce_prefix = format!("[run:{run_nonce:016x}] ");

    for ev in events {
        let permit_sem = Arc::clone(&sem);
        let c = client.clone();
        let model_id = model.id.clone();
        let tok = cancel.clone();
        let np = nonce_prefix.clone();

        handles.push(tokio::spawn(async move {
            let delay = Duration::from_millis(ev.arrival_offset_ms.min(2_000));
            if !delay.is_zero() {
                tokio::select! {
                    _ = tok.cancelled() => return (ev.kind, ev.needle_expected, RequestObservation::default()),
                    _ = tokio::time::sleep(delay) => {}
                }
            }
            let Ok(_permit) = permit_sem.acquire_owned().await else {
                return (ev.kind, ev.needle_expected, RequestObservation::default());
            };
            if tok.is_cancelled() {
                return (ev.kind, ev.needle_expected, RequestObservation::default());
            }

            let obs = match ev.protocol {
                ApiProtocol::ChatCompletions => {
                    let msgs: Vec<serde_json::Value> = ev
                        .messages
                        .iter()
                        .enumerate()
                        .map(|(i, m)| {
                            let content = if i == 0 {
                                format!("{np}{}", m.content)
                            } else {
                                m.content.clone()
                            };
                            json!({"role": m.role, "content": content})
                        })
                        .collect();
                    let mut req = ChatRequest {
                        model: model_id,
                        messages: msgs,
                        max_tokens: Some(ev.max_tokens),
                        temperature: None,
                        seed: Some(ev.prompt_seed),
                        stream: true,
                        stop: None,
                        tools: (ev.kind == "tool_turn")
                            .then(|| vec![prompts::openai_telemetry_tool()]),
                        response_format: None,
                        logprobs: None,
                        extra: None,
                    };
                    if ev.kind == "tool_turn" {
                        req.stream = false;
                    }
                    c.chat_completions(&req, Some(&tok)).await
                }
                ApiProtocol::Completions => {
                    let prompt = ev
                        .messages
                        .iter()
                        .map(|m| m.content.as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    let req = CompletionRequest {
                        model: model_id,
                        prompt: format!("{np}{prompt}"),
                        max_tokens: ev.max_tokens,
                        temperature: None,
                        seed: Some(ev.prompt_seed),
                        stream: true,
                        stop: None,
                        logprobs: None,
                    };
                    c.completions(&req, Some(&tok)).await
                }
                ApiProtocol::AnthropicMessages => {
                    let msgs: Vec<serde_json::Value> = ev
                        .messages
                        .iter()
                        .enumerate()
                        .map(|(i, m)| {
                            let content = if i == 0 {
                                format!("{np}{}", m.content)
                            } else {
                                m.content.clone()
                            };
                            json!({"role": if m.role == "system" { "user" } else { m.role.as_str() }, "content": content})
                        })
                        .collect();
                    let req = AnthropicRequest {
                        model: model_id,
                        messages: msgs,
                        system: None,
                        max_tokens: ev.max_tokens,
                        temperature: None,
                        stream: ev.kind != "tool_turn",
                        stop_sequences: None,
                        tools: (ev.kind == "tool_turn")
                            .then(|| vec![prompts::anthropic_telemetry_tool()]),
                    };
                    c.anthropic_messages(&req, Some(&tok)).await
                }
                ApiProtocol::Responses => {
                    let req = crate::client::ResponsesRequest {
                        model: model_id,
                        input: format!(
                            "{np}{}",
                            ev.messages
                                .first()
                                .map(|m| m.content.as_str())
                                .unwrap_or("")
                        ),
                        max_output_tokens: ev.max_tokens,
                        temperature: None,
                        stream: true,
                    };
                    c.responses(&req, Some(&tok)).await
                }
            };
            (ev.kind, ev.needle_expected, obs)
        }));
    }

    let mut requests_ok = 0usize;
    let mut requests_failed = 0usize;
    let mut http_429_5xx = 0usize;
    let mut malformed_sse_chunks = 0usize;
    let mut hygiene_issues = 0usize;
    let mut needle_checks_total = 0usize;
    let mut needle_checks_passed = 0usize;
    let mut total_completion_tokens = 0u64;
    let mut ttfts = Vec::new();
    let mut all_itls = Vec::new();
    let mut req_dec = Vec::new();
    let mut merged_ts = Vec::new();
    let mut total_chunks = 0usize;
    let mut per_kind_itl_max_ms: BTreeMap<String, f64> = BTreeMap::new();
    let mut error_samples = Vec::new();

    for h in handles {
        let Ok((kind, needle_opt, obs)) = h.await else {
            requests_failed += 1;
            continue;
        };
        if obs.ok {
            requests_ok += 1;
        } else {
            requests_failed += 1;
            if obs.http_status == 429 || obs.http_status >= 500 {
                http_429_5xx += 1;
            }
            if let Some(err) = obs.error.clone()
                && error_samples.len() < 5
                && !error_samples.contains(&err)
            {
                error_samples.push(err);
            }
        }
        malformed_sse_chunks += obs.malformed_sse_chunks;
        if !obs.hygiene.is_clean() {
            hygiene_issues += 1;
        }
        if let Some(needle) = needle_opt {
            needle_checks_total += 1;
            if obs.full_text.contains(&needle) || obs.reasoning_text.contains(&needle) {
                needle_checks_passed += 1;
            }
        }
        if let Some(t) = obs.ttft_ms {
            ttfts.push(t);
        }
        if let Some(tps) = obs.decode_tok_s {
            req_dec.push(tps);
        }
        if let Some(ref is) = obs.itl_stats {
            let entry = per_kind_itl_max_ms.entry(kind).or_insert(0.0);
            if is.max > *entry {
                *entry = is.max;
            }
        }
        all_itls.extend_from_slice(&obs.itl_ms);
        for &inst in &obs.token_instants {
            merged_ts.push(inst.saturating_duration_since(wall_start).as_secs_f64());
        }
        total_chunks += obs.token_instants.len();
        total_completion_tokens += obs
            .completion_tokens
            .unwrap_or(obs.token_instants.len() as u64);
    }

    let wall_s = wall_start.elapsed().as_secs_f64().max(0.001);
    poll_cancel.cancel();
    let _ = poll_handle.await;
    let after = client.fetch_metrics().await.ok();
    if let Some(ref a) = after {
        let steps_n = a
            .verify_steps
            .max(a.speculative_steps)
            .max(a.scheduler_executions_total);
        step_samples.lock().unwrap().push((wall_s, steps_n));
    }

    let weight = if total_chunks > 0 && total_completion_tokens > 0 {
        (total_completion_tokens as f64 / total_chunks as f64).clamp(0.5, 16.0)
    } else {
        1.0
    };
    let peak_1s_agg_tok_s = stats::peak_window_rate(&merged_ts, weight, 1.0);
    let peak_1s_verify_steps_per_sec =
        stats::peak_counter_window_rate(&step_samples.lock().unwrap(), 1.0);
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, wall_s)),
        _ => None,
    };

    let result = MixedSuiteResult {
        concurrency,
        trace_events_total,
        trace_sha256,
        trace_path_used,
        wall_s,
        requests_ok,
        requests_failed,
        http_429_5xx,
        malformed_sse_chunks,
        hygiene_issues,
        needle_checks_total,
        needle_checks_passed,
        aggregate_tok_s: total_completion_tokens as f64 / wall_s,
        peak_1s_agg_tok_s,
        ttft_ms: stats::summarize(&ttfts),
        itl_ms: stats::summarize(&all_itls),
        decode_tok_s: stats::summarize(&req_dec),
        verify_steps_per_sec: metrics_delta.as_ref().and_then(|d| d.verify_steps_per_sec),
        peak_1s_verify_steps_per_sec,
        speculative_acceptance_rate: metrics_delta
            .as_ref()
            .and_then(|d| d.speculative_acceptance_rate),
        speculative_alpha: metrics_delta.as_ref().and_then(|d| d.speculative_alpha),
        peak_active: peak_active.load(Ordering::Relaxed),
        peak_pending: peak_pending.load(Ordering::Relaxed),
        min_free_pages: *min_free_pages.lock().unwrap(),
        per_kind_itl_max_ms,
        error_samples,
        metrics_delta,
    };
    emit(SuiteEvent::MixedFinished(result.clone()));
    result
}
