//! End-to-end headless tests against an in-process Axum mock `forge` server:
//! - Runs the `clink` binary (`--url <mock> run --suites smoke,decode,prefill --json <tmp> --markdown <md>`)
//! - Verifies JSON schema (`tool: "clink"`), smoke checks (including UTF-8, `return_token_ids`,
//!   `core_parameters`, error status), 4-domain decode with speculative `alpha`, and cold prefill
//! - Verifies `clink compare` across 3 receipts (baseline vs MTP vs DFlash2)

use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tokio::process::Command;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream;
use serde_json::{Value, json};
use superalloy_clink::models::ClinkReport;
use tokio::net::TcpListener;

#[derive(Default)]
struct MockForgeState {
    prefill_tokens: AtomicU64,
    decode_tokens: AtomicU64,
    spec_drafted: AtomicU64,
    spec_accepted: AtomicU64,
    spec_steps: AtomicU64,
    reused_tokens: AtomicU64,
}

async fn health() -> &'static str {
    "ok"
}

async fn metrics(State(st): State<Arc<MockForgeState>>) -> String {
    format!(
        "# TYPE superalloy_prefill_tokens_total counter\n\
         superalloy_prefill_tokens_total {}\n\
         # TYPE superalloy_decode_tokens_total counter\n\
         superalloy_decode_tokens_total {}\n\
         # TYPE superalloy_speculative_drafted_tokens counter\n\
         superalloy_speculative_drafted_tokens {}\n\
         # TYPE superalloy_speculative_accepted_tokens counter\n\
         superalloy_speculative_accepted_tokens {}\n\
         # TYPE superalloy_speculative_steps counter\n\
         superalloy_speculative_steps {}\n\
         # TYPE superalloy_prefix_cache_reused_tokens counter\n\
         superalloy_prefix_cache_reused_tokens {}\n\
         # TYPE superalloy_active_requests gauge\n\
         superalloy_active_requests 0\n\
         # TYPE superalloy_kv_used_bytes gauge\n\
         superalloy_kv_used_bytes 67108864\n\
         # TYPE superalloy_kv_pages_used gauge\n\
         superalloy_kv_pages_used 4\n\
         # TYPE superalloy_kv_pages_total gauge\n\
         superalloy_kv_pages_total 128\n\
         # TYPE superalloy_kv_page_tokens gauge\n\
         superalloy_kv_page_tokens 64\n\
         # TYPE superalloy_constrained_max_inflight gauge\n\
         superalloy_constrained_max_inflight 1\n",
        st.prefill_tokens.load(Ordering::Relaxed),
        st.decode_tokens.load(Ordering::Relaxed),
        st.spec_drafted.load(Ordering::Relaxed),
        st.spec_accepted.load(Ordering::Relaxed),
        st.spec_steps.load(Ordering::Relaxed),
        st.reused_tokens.load(Ordering::Relaxed),
    )
}

async fn models() -> Json<Value> {
    Json(json!({
        "object": "list",
        "data": [{
            "id": "Qwen4-35B-A3B-mock",
            "object": "model",
            "max_model_len": 4096,
            "superalloy": {
                "max_concurrency": 8,
                "prefill_chunk_size": 512,
                "max_top_logprobs": 4,
                "input_modalities": ["text"]
            }
        }]
    }))
}

async fn count_tokens(Json(body): Json<Value>) -> Json<Value> {
    let text_len: usize = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["content"].as_str())
        .map(|s| s.len())
        .sum();
    let approx = (text_len / 4).max(8);
    Json(json!({ "input_tokens": approx }))
}

async fn chat_completions(State(st): State<Arc<MockForgeState>>, Json(body): Json<Value>) -> Response {
    let model = body["model"].as_str().unwrap_or("");
    if model == "__clink_nonexistent_model_check__"
        || body["messages"].as_array().is_some_and(|a| a.is_empty())
    {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"error": {"message": "invalid model or empty messages"}})),
        )
            .into_response();
    }

    let prompt_chars: usize = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["content"].as_str())
        .map(|s| s.len())
        .sum();
    let prompt_toks = ((prompt_chars / 4) as u64).max(12);
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(24).min(64);
    let stream_flag = body["stream"].as_bool().unwrap_or(false);

    // Check if this is a warm multi-turn prefix cache test (4 messages)
    let is_warm = body["messages"].as_array().is_some_and(|a| a.len() >= 4);
    if is_warm {
        st.reused_tokens.fetch_add(prompt_toks / 2, Ordering::Relaxed);
        st.prefill_tokens.fetch_add(prompt_toks / 2, Ordering::Relaxed);
    } else {
        st.prefill_tokens.fetch_add(prompt_toks, Ordering::Relaxed);
    }

    // Record deterministic speculative metrics: alpha = 2.5 (accepted=25, steps=10) per request
    let comp_toks = max_tokens.max(12);
    st.decode_tokens.fetch_add(comp_toks, Ordering::Relaxed);
    st.spec_drafted.fetch_add(30, Ordering::Relaxed);
    st.spec_accepted.fetch_add(25, Ordering::Relaxed);
    st.spec_steps.fetch_add(10, Ordering::Relaxed);

    // Look for CLINK-XXXXXX needle in prompt so needle recall succeeds
    let all_prompt: String = body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m["content"].as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let needle = all_prompt
        .find("CLINK-")
        .and_then(|i| all_prompt.get(i..i + 12))
        .map(str::to_owned);

    if !stream_flag {
        if body.get("response_format").is_some() {
            return Json(json!({
                "id": "chatcmpl-schema",
                "choices": [{
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "{\"alloy\":\"Inconel-718\",\"base_element\":\"Nickel\",\"melting_point_c\":1336}"
                    }
                }],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 18}
            }))
            .into_response();
        }
        if body.get("tools").is_some()
            && !body["messages"]
                .as_array()
                .is_some_and(|a| a.iter().any(|m| m["role"] == "tool"))
        {
            return Json(json!({
                "id": "chatcmpl-tool",
                "choices": [{
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_foundry_telemetry",
                                "arguments": "{\"site\":\"Kiln-Alpha\",\"unit\":\"celsius\"}"
                            }
                        }]
                    }
                }],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": 16}
            }))
            .into_response();
        }
        let mut text = if body.get("stop").is_some() {
            "1, 2, 3, 4, ".to_string()
        } else if all_prompt.contains("core_parameters") || body.get("core_parameters").is_some() {
            let strength = body["core_parameters"][0]["value"].as_f64().unwrap_or(0.0);
            format!("Nickel-chromium superalloy response (strength={strength:.1}).")
        } else {
            "SUPERALLOY nominal deterministic response.".to_string()
        };
        if let Some(ref n) = needle {
            text = n.clone();
        }
        let mut choice = json!({
            "index": 0,
            "finish_reason": "stop",
            "message": {
                "role": "assistant",
                "content": text
            }
        });
        if body["return_token_ids"].as_bool() == Some(true) {
            choice.as_object_mut().unwrap().insert(
                "token_ids".into(),
                json!([101, 2048, 3099]),
            );
        }
        if body["logprobs"].as_bool() == Some(true) {
            choice.as_object_mut().unwrap().insert(
                "logprobs".into(),
                json!({"content": [{"token": "SUPER", "logprob": -0.05}]}),
            );
        }
        return Json(json!({
            "id": "chatcmpl-mock",
            "choices": [choice],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks}
        }))
        .into_response();
    }

    // Streaming SSE response (includes <think>...</think> and multi-byte UTF-8 glyphs)
    let mut events: Vec<Result<Event, Infallible>> = Vec::new();
    events.push(Ok(Event::default().data(
        json!({
            "id": "chatcmpl-sse",
            "choices": [{"index": 0, "delta": {"content": "<think>plan</think>"}}]
        })
        .to_string(),
    )));
    let answer_prefix = if let Some(n) = needle {
        format!("{n} ")
    } else if all_prompt.contains("超合金") {
        "超合金 🔥 café naïve 日本語 Δαβγ ".to_string()
    } else {
        "Nickel superalloy telemetry ".to_string()
    };
    events.push(Ok(Event::default().data(
        json!({
            "id": "chatcmpl-sse",
            "choices": [{"index": 0, "delta": {"content": answer_prefix}}]
        })
        .to_string(),
    )));
    for i in 0..comp_toks.min(16) {
        events.push(Ok(Event::default().data(
            json!({
                "id": "chatcmpl-sse",
                "choices": [{"index": 0, "delta": {"content": format!("tok{i} ")}}]
            })
            .to_string(),
        )));
    }
    events.push(Ok(Event::default().data(
        json!({
            "id": "chatcmpl-sse",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks}
        })
        .to_string(),
    )));
    events.push(Ok(Event::default().data("[DONE]")));
    Sse::new(stream::iter(events)).into_response()
}

async fn completions(Json(body): Json<Value>) -> Response {
    if body["stream"].as_bool().unwrap_or(false) {
        let evs: Vec<Result<Event, Infallible>> = vec![
            Ok(Event::default().data(
                json!({"id": "cmpl-1", "choices": [{"text": " Ni."}]}).to_string(),
            )),
            Ok(Event::default().data(
                json!({"id": "cmpl-1", "choices": [{"text": "", "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 2}}).to_string(),
            )),
            Ok(Event::default().data("[DONE]")),
        ];
        Sse::new(stream::iter(evs)).into_response()
    } else {
        Json(json!({
            "id": "cmpl-1",
            "choices": [{"text": " Ni.", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2}
        }))
        .into_response()
    }
}

async fn anthropic_messages(Json(body): Json<Value>) -> Response {
    if body["stream"].as_bool().unwrap_or(false) {
        let evs: Vec<Result<Event, Infallible>> = vec![
            Ok(Event::default().data(
                json!({"type": "message_start", "message": {"usage": {"input_tokens": 12}}}).to_string(),
            )),
            Ok(Event::default().data(
                json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello from forge."}}).to_string(),
            )),
            Ok(Event::default().data(
                json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}}).to_string(),
            )),
        ];
        Sse::new(stream::iter(evs)).into_response()
    } else {
        Json(json!({
            "id": "msg_1",
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Hello from forge."}],
            "usage": {"input_tokens": 12, "output_tokens": 4}
        }))
        .into_response()
    }
}

async fn responses_api() -> Response {
    let evs: Vec<Result<Event, Infallible>> = vec![
        Ok(Event::default().data(
            json!({"type": "response.output_text.delta", "delta": "Nickel (Ni)."}).to_string(),
        )),
        Ok(Event::default().data(
            json!({"type": "response.completed", "response": {"usage": {"input_tokens": 10, "output_tokens": 4}}}).to_string(),
        )),
    ];
    Sse::new(stream::iter(evs)).into_response()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn headless_clink_run_and_multi_compare_against_mock_forge() {
    let state = Arc::new(MockForgeState::default());
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/responses", post(responses_api))
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });

    let tmp = tempfile::tempdir().unwrap();
    let json_out = tmp.path().join("run1.json");
    let md_out = tmp.path().join("run1.md");
    let bin = env!("CARGO_BIN_EXE_clink");

    let status = Command::new(bin)
        .args([
            "--url",
            &format!("http://{addr}"),
            "--profile",
            "quick",
            "--concurrencies",
            "1,2",
            "--decode-tokens",
            "16",
            "--c1-decode-tokens",
            "16",
            "--max-prefill",
            "1024",
            "--no-ssh-telemetry",
            "run",
            "--suites",
            "smoke,decode,prefill",
            "--json",
            json_out.to_str().unwrap(),
            "--markdown",
            md_out.to_str().unwrap(),
        ])
        .output()
        .await
        .expect("execute clink binary");

    assert!(
        status.status.success(),
        "clink run failed:\nSTDOUT:\n{}\nSTDERR:\n{}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );

    let report_text = std::fs::read_to_string(&json_out).expect("read json output");
    let report: ClinkReport = serde_json::from_str(&report_text).expect("parse ClinkReport");
    assert_eq!(report.tool, "clink");
    assert_eq!(report.provenance.tool, "clink");

    let smoke = report.smoke.as_ref().expect("smoke result");
    assert!(
        smoke.checks.iter().filter(|c| !c.skipped).all(|c| c.passed),
        "all active smoke checks must pass: {:?}",
        smoke.checks
    );
    assert!(smoke.checks.iter().any(|c| c.name.contains("UTF-8")));
    assert!(smoke.checks.iter().any(|c| c.name.contains("return_token_ids")));
    assert!(smoke.checks.iter().any(|c| c.name.contains("core_parameters")));
    assert!(smoke.checks.iter().any(|c| c.name.contains("Error Status")));

    let decode = report.decode.as_ref().expect("decode result");
    assert_eq!(decode.cells.len(), 8); // 4 domains x 2 concurrencies (1,2)
    for cell in &decode.cells {
        assert!(cell.requests_ok == cell.concurrency);
        // Mock server emits 25 accepted / 10 steps => alpha = 2.5
        let alpha = cell.speculative_alpha.expect("speculative alpha computed");
        assert!((alpha - 2.5).abs() < 0.01, "expected alpha ~2.5, got {alpha}");
    }

    let prefill = report.prefill.as_ref().expect("prefill result");
    assert!(!prefill.points.is_empty());
    assert!(prefill.points.iter().all(|p| p.verified_cold && p.ok));
    assert!(prefill.prefix_cache_check.as_ref().is_some_and(|p| p.ok && p.warm_reused_tokens > 0));

    let md = std::fs::read_to_string(&md_out).expect("read markdown");
    assert!(md.contains("CLINK — superalloy Observatory"));
    assert!(md.contains("Alpha"));

    // Verify `clink compare` CLI across 3 receipts (baseline, mtp, dflash2)
    let mut r_mtp = report.clone();
    for c in &mut r_mtp.decode.as_mut().unwrap().cells {
        c.aggregate_tok_s *= 1.6;
        c.speculative_alpha = Some(1.85);
    }
    let mut r_df2 = report.clone();
    for c in &mut r_df2.decode.as_mut().unwrap().cells {
        c.aggregate_tok_s *= 2.4;
        c.speculative_alpha = Some(3.15);
    }
    let mtp_path = tmp.path().join("mtp.json");
    let df2_path = tmp.path().join("dflash2.json");
    std::fs::write(&mtp_path, serde_json::to_string_pretty(&r_mtp).unwrap()).unwrap();
    std::fs::write(&df2_path, serde_json::to_string_pretty(&r_df2).unwrap()).unwrap();

    let cmp_out = Command::new(bin)
        .args([
            "compare",
            json_out.to_str().unwrap(),
            mtp_path.to_str().unwrap(),
            df2_path.to_str().unwrap(),
        ])
        .output()
        .await
        .expect("run clink compare");
    assert!(cmp_out.status.success());
    let cmp_stdout = String::from_utf8_lossy(&cmp_out.stdout);
    assert!(cmp_stdout.contains("mtp.json"));
    assert!(cmp_stdout.contains("dflash2.json"));
    assert!(cmp_stdout.contains("2.40x"));

    server.abort();
}
