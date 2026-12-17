use std::time::{Duration, Instant};

use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::client::{
    AnthropicRequest, ChatRequest, CompletionRequest, ForgeClient, ResponsesRequest,
};
use crate::models::{
    ApiProtocol, ForgeMetricsDelta, ModelInfo, SmokeCheckResult, SmokeSuiteResult,
};
use crate::prompts;
use crate::suites::SuiteEvent;

/// Runs comprehensive smoke tests across all `superalloy-forge` APIs:
/// `/health`, `/v1/models`, `/v1/chat/completions` (JSON + SSE), `/v1/completions` (JSON + SSE),
/// `/v1/responses`, `/v1/messages` (JSON + SSE), `/v1/messages/count_tokens`,
/// multi-byte UTF-8 boundary check, `return_token_ids`, error status checks,
/// `core_parameters` (DUO steering) smoke probe, tool calling, structured outputs,
/// stop sequences, determinism/logprobs, mid-stream cancel & KV recovery, and optional vision.
pub async fn run_smoke_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> SmokeSuiteResult {
    let mut checks = Vec::new();
    let before = client.fetch_metrics().await.ok();
    let start_all = Instant::now();

    let push = |checks: &mut Vec<SmokeCheckResult>, res: SmokeCheckResult| {
        emit(SuiteEvent::SmokeCheck(res.clone()));
        checks.push(res);
    };

    // 0a. GET /health
    if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let res = client.check_health().await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (passed, detail) = match res {
            Ok(true) => (true, "HTTP 200 healthy".into()),
            Ok(false) => (false, "unhealthy status returned".into()),
            Err(e) => (false, e.to_string()),
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Health (/health)".into(),
                protocol: None,
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: ms,
                detail,
            },
        );
    }

    // 0b. GET /v1/models
    if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let res = client.fetch_models().await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (passed, detail) = match res {
            Ok((models, _)) if !models.is_empty() => (
                true,
                format!(
                    "models={} primary={} max_len={:?}",
                    models.len(),
                    models[0].id,
                    models[0].max_model_len
                ),
            ),
            Ok(_) => (false, "GET /v1/models returned empty model list".into()),
            Err(e) => (false, e.to_string()),
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Models (/v1/models)".into(),
                protocol: None,
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: ms,
                detail,
            },
        );
    }

    // 1. /v1/completions (JSON + SSE)
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let req = CompletionRequest {
            model: model.id.clone(),
            prompt: "The chemical symbol for nickel is".into(),
            max_tokens: 16,
            temperature: None,
            seed: Some(seed),
            stream,
            stop: None,
            logprobs: None,
        };
        let obs = client.completions(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let detail = if passed {
            format!(
                "tok={} ttft={} preview={:?}",
                obs.completion_tokens.unwrap_or(0),
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!("Completions ({})", if stream { "SSE" } else { "JSON" }),
                protocol: Some(ApiProtocol::Completions),
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 2. /v1/chat/completions (JSON + SSE)
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let mut req = ChatRequest::simple(
            &model.id,
            "Reply with the single word SUPERALLOY and nothing else.",
            32,
        );
        req.stream = stream;
        req.seed = Some(seed);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let has_usage = obs.prompt_tokens.is_some() && obs.completion_tokens.is_some();
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let detail = if passed {
            format!(
                "prompt={} comp={} usage_ok={} ttft={} preview={:?}",
                obs.prompt_tokens.unwrap_or(0),
                obs.completion_tokens.unwrap_or(0),
                has_usage,
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!("Chat Completions ({})", if stream { "SSE" } else { "JSON" }),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning: !has_usage,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 3. /v1/messages (Anthropic JSON + SSE) + /v1/messages/count_tokens
    for &stream in &[false, true] {
        if cancel.is_cancelled() {
            break;
        }
        let req = AnthropicRequest {
            model: model.id.clone(),
            messages: vec![json!({"role": "user", "content": "Say hello in three words."})],
            system: Some("You are a concise metallurgy observatory assistant.".into()),
            max_tokens: 48,
            temperature: None,
            stream,
            stop_sequences: None,
            tools: None,
        };
        let obs = client.anthropic_messages(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean() && obs.malformed_sse_chunks == 0;
        let detail = if passed {
            format!(
                "in={} out={} ttft={} preview={:?}",
                obs.prompt_tokens.unwrap_or(0),
                obs.completion_tokens.unwrap_or(0),
                fmt_opt_ms(obs.ttft_ms),
                obs.text_preview
            )
        } else {
            obs.error
                .clone()
                .unwrap_or_else(|| obs.hygiene.notes.join("; "))
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: format!(
                    "Anthropic Messages ({})",
                    if stream { "SSE" } else { "JSON" }
                ),
                protocol: Some(ApiProtocol::AnthropicMessages),
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let ct_res = client
            .count_tokens(
                &model.id,
                &[json!({"role": "user", "content": "Measure exact token count for superalloy Clink."})],
            )
            .await;
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (passed, detail) = match ct_res {
            Ok(n) if n > 0 => (true, format!("input_tokens={n}")),
            Ok(n) => (false, format!("unexpected token count {n}")),
            Err(e) => (false, e.to_string()),
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Anthropic count_tokens".into(),
                protocol: Some(ApiProtocol::AnthropicMessages),
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: ms,
                detail,
            },
        );
    }

    // 4. /v1/responses (OpenAI Responses API SSE)
    if !cancel.is_cancelled() {
        let req = ResponsesRequest {
            model: model.id.clone(),
            input: "Name one transition metal used in superalloys.".into(),
            max_output_tokens: 48,
            temperature: None,
            stream: true,
        };
        let obs = client.responses(&req, Some(cancel)).await;
        let passed = obs.ok && obs.hygiene.is_clean();
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Responses API (SSE)".into(),
                protocol: Some(ApiProtocol::Responses),
                passed,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail: if passed {
                    format!(
                        "ttft={} preview={:?}",
                        fmt_opt_ms(obs.ttft_ms),
                        obs.text_preview
                    )
                } else {
                    obs.error.unwrap_or_else(|| obs.hygiene.notes.join("; "))
                },
            },
        );
    }

    // 5. Multi-byte UTF-8 boundary check over SSE (emoji, CJK, accented glyphs, zero U+FFFD)
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(
            &model.id,
            "Echo these exact multi-byte UTF-8 tokens verbatim: 超合金 🔥 café naïve 日本語 Δαβγ.",
            48,
        );
        req.stream = true;
        req.seed = Some(seed);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let utf8_ok = obs.ok
            && obs.hygiene.replacement_char_count == 0
            && obs.malformed_sse_chunks == 0
            && !obs.full_text.contains('\u{FFFD}');
        push(
            &mut checks,
            SmokeCheckResult {
                name: "UTF-8 Multi-Byte Boundary (SSE)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: utf8_ok,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail: if utf8_ok {
                    format!(
                        "0 U+FFFD chars, bytes={} preview={:?}",
                        obs.full_text.len(),
                        obs.text_preview
                    )
                } else {
                    obs.error.unwrap_or_else(|| {
                        format!(
                            "UTF-8 boundary corruption: {} U+FFFD chars",
                            obs.hygiene.replacement_char_count
                        )
                    })
                },
            },
        );
    }

    // 6. `return_token_ids` probe
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(&model.id, "Say OK.", 16);
        req.stream = false;
        req.seed = Some(seed);
        let mut extra = serde_json::Map::new();
        extra.insert("return_token_ids".into(), json!(true));
        req.extra = Some(extra);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let has_ids = !obs.token_ids_seen.is_empty();
        push(
            &mut checks,
            SmokeCheckResult {
                name: "return_token_ids Probe".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: obs.ok,
                skipped: false,
                soft_warning: obs.ok && !has_ids,
                latency_ms: obs.total_ms,
                detail: if obs.ok && has_ids {
                    format!("returned {} token_ids", obs.token_ids_seen.len())
                } else if obs.ok {
                    "HTTP 200 accepted (server omitted token_ids field)".into()
                } else {
                    obs.error.unwrap_or_default()
                },
            },
        );
    }

    // 7. `core_parameters` (DUO steering) smoke probe
    if !cancel.is_cancelled() {
        let mut req0 = ChatRequest::simple(&model.id, "Name one element in Inconel.", 24);
        req0.stream = false;
        req0.seed = Some(seed);
        let mut extra0 = serde_json::Map::new();
        extra0.insert(
            "core_parameters".into(),
            json!([{"name": "steering_strength", "value": 0.0}]),
        );
        req0.extra = Some(extra0);
        let obs0 = client.chat_completions(&req0, Some(cancel)).await;

        let mut req1 = ChatRequest::simple(&model.id, "Name one element in Inconel.", 24);
        req1.stream = false;
        req1.seed = Some(seed);
        let mut extra1 = serde_json::Map::new();
        extra1.insert(
            "core_parameters".into(),
            json!([{"name": "steering_strength", "value": 1.0}]),
        );
        req1.extra = Some(extra1);
        let obs1 = client.chat_completions(&req1, Some(cancel)).await;

        let both_200 = obs0.ok && obs1.ok;
        let graceful_4xx = !both_200
            && (400..500).contains(&obs0.http_status)
            && (400..500).contains(&obs1.http_status);
        let passed = both_200 || graceful_4xx;
        push(
            &mut checks,
            SmokeCheckResult {
                name: "DUO core_parameters Probe".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning: graceful_4xx,
                latency_ms: obs0.total_ms + obs1.total_ms,
                detail: if both_200 {
                    format!(
                        "strength=0.0 & 1.0 accepted (diff_out={})",
                        obs0.full_text != obs1.full_text
                    )
                } else if graceful_4xx {
                    format!(
                        "server cleanly rejected core_parameters with HTTP {} (no DUO sidecar attached)",
                        obs0.http_status
                    )
                } else {
                    obs0.error
                        .or(obs1.error)
                        .unwrap_or_else(|| format!("HTTP {}/{}", obs0.http_status, obs1.http_status))
                },
            },
        );
    }

    // 8. Error status check (invalid request must return 4xx, never 5xx, and keep server healthy)
    if !cancel.is_cancelled() {
        let t0 = Instant::now();
        let bad_res = client
            .raw_post_json(
                "/v1/chat/completions",
                json!({
                    "model": "__clink_nonexistent_model_check__",
                    "messages": [],
                    "max_tokens": 0
                }),
            )
            .await;
        let healthy_after = client.check_health().await.unwrap_or(false);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (passed, soft_warning, detail) = match bad_res {
            Ok((code, body)) if (400..500).contains(&code) && healthy_after => {
                (true, false, format!("HTTP {code} clean 4xx, healthy=true ({body})"))
            }
            Ok((code, _)) if code < 400 && healthy_after => (
                true,
                true,
                format!("HTTP {code} accepted empty/unknown model (permissive), healthy=true"),
            ),
            Ok((code, body)) => (
                false,
                false,
                format!("HTTP {code} healthy_after={healthy_after}: {body}"),
            ),
            Err(e) => (false, false, e.to_string()),
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Error Status Handling (4xx)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning,
                latency_ms: ms,
                detail,
            },
        );
    }

    // 9. OpenAI Chat Tool Call + Multi-Turn tool_result round-trip
    if !cancel.is_cancelled() {
        let mut req1 = ChatRequest::simple(
            &model.id,
            "Use get_foundry_telemetry to check Kiln-Alpha in celsius.",
            128,
        );
        req1.stream = false;
        req1.seed = Some(seed);
        req1.tools = Some(vec![prompts::openai_telemetry_tool()]);
        let obs1 = client.chat_completions(&req1, Some(cancel)).await;
        let called_tool = obs1.ok && obs1.tool_calls_seen > 0;

        let (passed, soft_warning, total_ms, detail) = if called_tool {
            let req2 = ChatRequest {
                model: model.id.clone(),
                messages: vec![
                    json!({"role": "user", "content": "Use get_foundry_telemetry to check Kiln-Alpha in celsius."}),
                    json!({
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_clink_1",
                            "type": "function",
                            "function": {
                                "name": "get_foundry_telemetry",
                                "arguments": "{\"site\":\"Kiln-Alpha\",\"unit\":\"celsius\"}"
                            }
                        }]
                    }),
                    json!({
                        "role": "tool",
                        "tool_call_id": "call_clink_1",
                        "content": "{\"site\":\"Kiln-Alpha\",\"temp_c\":1140.5,\"quench_bar\":4.2}"
                    }),
                ],
                max_tokens: Some(96),
                temperature: None,
                seed: Some(seed),
                stream: false,
                stop: None,
                tools: Some(vec![prompts::openai_telemetry_tool()]),
                response_format: None,
                logprobs: None,
                extra: None,
            };
            let obs2 = client.chat_completions(&req2, Some(cancel)).await;
            let ok2 = obs2.ok && obs2.hygiene.is_clean();
            (
                ok2,
                false,
                obs1.total_ms + obs2.total_ms,
                if ok2 {
                    format!(
                        "tool_calls={} -> turn2 ok: {:?}",
                        obs1.tool_calls_seen, obs2.text_preview
                    )
                } else {
                    format!(
                        "turn1 tool_call ok, turn2 failed: {}",
                        obs2.error.unwrap_or_default()
                    )
                },
            )
        } else if obs1.ok {
            (
                true,
                true,
                obs1.total_ms,
                format!(
                    "HTTP 200 without tool_call (model-dependent): {:?}",
                    obs1.text_preview
                ),
            )
        } else {
            (
                false,
                false,
                obs1.total_ms,
                obs1.error.unwrap_or_else(|| "tool call failed".into()),
            )
        };

        push(
            &mut checks,
            SmokeCheckResult {
                name: "Tool Call Roundtrip (Chat)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed,
                skipped: false,
                soft_warning,
                latency_ms: total_ms,
                detail,
            },
        );
    }

    // 10. Structured Output (JSON Schema)
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(
            &model.id,
            "Return Inconel-718 as JSON with alloy, base_element, and melting_point_c.",
            256,
        );
        req.stream = false;
        req.seed = Some(seed);
        req.response_format = Some(prompts::smoke_json_schema());
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let valid_json = obs.ok
            && serde_json::from_str::<serde_json::Value>(obs.full_text.trim())
                .ok()
                .is_some_and(|v| {
                    v.get("alloy").is_some()
                        && v.get("base_element").is_some()
                        && v.get("melting_point_c").is_some()
                });
        let detail = if valid_json {
            format!("valid schema JSON: {:?}", obs.text_preview)
        } else if !obs.ok {
            obs.error.unwrap_or_default()
        } else {
            format!(
                "output did not parse as expected schema: {:?}",
                obs.text_preview
            )
        };
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Structured Output (json_schema)".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: valid_json,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail,
            },
        );
    }

    // 11. Stop Sequence Enforcement
    if !cancel.is_cancelled() {
        let mut req = ChatRequest::simple(
            &model.id,
            "Count from 1 to 10 separated by commas: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
            64,
        );
        req.stream = false;
        req.seed = Some(seed);
        req.stop = Some(vec!["5".into()]);
        let obs = client.chat_completions(&req, Some(cancel)).await;
        let stop_honored = obs.ok && !obs.full_text.contains('5');
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Stop Sequence Enforcement".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: stop_honored,
                skipped: false,
                soft_warning: false,
                latency_ms: obs.total_ms,
                detail: if stop_honored {
                    format!("stopped cleanly: {:?}", obs.text_preview)
                } else {
                    obs.error.unwrap_or_else(|| {
                        format!("stop string '5' leaked into {:?}", obs.text_preview)
                    })
                },
            },
        );
    }

    // 12. Seed Determinism & Logprobs
    if !cancel.is_cancelled() {
        let mut req_a = ChatRequest::simple(
            &model.id,
            "List the first six prime numbers separated by spaces.",
            32,
        );
        req_a.stream = false;
        req_a.temperature = None;
        req_a.seed = Some(seed);
        if model.allow_logprobs {
            req_a.logprobs = Some(model.max_top_logprobs.unwrap_or(2).min(2));
        }

        let obs_c1 = client.chat_completions(&req_a, Some(cancel)).await;
        let sibling = ChatRequest::simple(
            &model.id,
            "Describe gamma-prime precipitates in two concise sentences.",
            64,
        );
        let (obs_batched, _, _) = tokio::join!(
            client.chat_completions(&req_a, Some(cancel)),
            client.chat_completions(&sibling, Some(cancel)),
            client.chat_completions(&sibling, Some(cancel)),
        );

        let finite_lps = obs_c1
            .top_logprobs_sample
            .iter()
            .chain(obs_batched.top_logprobs_sample.iter())
            .all(|(_, lp)| lp.is_finite());
        let exact_match = obs_c1.ok && obs_batched.ok && obs_c1.full_text == obs_batched.full_text;
        let both_ok = obs_c1.ok && obs_batched.ok && finite_lps;
        push(
            &mut checks,
            SmokeCheckResult {
                name: "Seed Determinism & Logprobs".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: both_ok,
                skipped: false,
                soft_warning: both_ok && !exact_match,
                latency_ms: obs_c1.total_ms + obs_batched.total_ms,
                detail: if both_ok {
                    format!(
                        "c1==batched:{} logprobs_sampled:{} finite:{}",
                        exact_match,
                        obs_c1.top_logprobs_sample.len(),
                        finite_lps
                    )
                } else {
                    obs_c1
                        .error
                        .or(obs_batched.error)
                        .unwrap_or_else(|| "non-finite logprob detected".into())
                },
            },
        );
    }

    // 13. Mid-Stream Cancel & KV Page Recovery
    if !cancel.is_cancelled() {
        let m_before = client.fetch_metrics().await.ok();
        let t0 = Instant::now();
        let mut req = ChatRequest::simple(
            &model.id,
            "Write a long 600-word essay about single-crystal turbine casting.",
            256,
        );
        req.stream = true;
        let _aborted = client.chat_abort_mid_stream(&req, 4).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        let still_healthy = client.check_health().await.unwrap_or(false);
        let m_after = client.fetch_metrics().await.ok();
        let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

        let (pages_ok, page_note) = match (m_before, m_after) {
            (Some(b), Some(a)) if a.total_pages > 0 => {
                let ok = a.active == 0 && a.free_pages > 0;
                (
                    ok,
                    format!(
                        "active:{}->{} free:{}/{} constrained_max:{}",
                        b.active, a.active, a.free_pages, a.total_pages, a.constrained_max_inflight
                    ),
                )
            }
            _ => (true, "metrics unavailable; health ok".into()),
        };

        push(
            &mut checks,
            SmokeCheckResult {
                name: "Mid-Stream Cancel & KV Recovery".into(),
                protocol: Some(ApiProtocol::ChatCompletions),
                passed: still_healthy && pages_ok,
                skipped: false,
                soft_warning: false,
                latency_ms: elapsed,
                detail: format!("healthy={still_healthy} {page_note}"),
            },
        );
    }

    // 14. Optional Vision Smoke
    if !cancel.is_cancelled() {
        if model.supports_vision() {
            let png = prompts::tiny_red_png_data_uri();
            let req = ChatRequest {
                model: model.id.clone(),
                messages: vec![json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What single color is this image?"},
                        {"type": "image_url", "image_url": {"url": png}}
                    ]
                })],
                max_tokens: Some(32),
                temperature: None,
                seed: Some(seed),
                stream: false,
                stop: None,
                tools: None,
                response_format: None,
                logprobs: None,
                extra: None,
            };
            let obs = client.chat_completions(&req, Some(cancel)).await;
            push(
                &mut checks,
                SmokeCheckResult {
                    name: "Vision Input Smoke".into(),
                    protocol: Some(ApiProtocol::ChatCompletions),
                    passed: obs.ok && obs.hygiene.is_clean(),
                    skipped: false,
                    soft_warning: false,
                    latency_ms: obs.total_ms,
                    detail: if obs.ok {
                        format!("preview={:?}", obs.text_preview)
                    } else {
                        obs.error.unwrap_or_default()
                    },
                },
            );
        } else {
            push(
                &mut checks,
                SmokeCheckResult {
                    name: "Vision Input Smoke".into(),
                    protocol: Some(ApiProtocol::ChatCompletions),
                    passed: true,
                    skipped: true,
                    soft_warning: false,
                    latency_ms: 0.0,
                    detail: "skipped (text-only model)".into(),
                },
            );
        }
    }

    let after = client.fetch_metrics().await.ok();
    let metrics_delta = match (before, after) {
        (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(
            &b,
            &a,
            start_all.elapsed().as_secs_f64(),
        )),
        _ => None,
    };

    SmokeSuiteResult {
        checks,
        metrics_delta,
    }
}

fn fmt_opt_ms(v: Option<f64>) -> String {
    v.map(|m| format!("{m:.1}ms"))
        .unwrap_or_else(|| "--".into())
}
