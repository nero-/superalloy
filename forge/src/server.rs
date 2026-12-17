//! Axum HTTP / SSE / WebSocket frontend server (`PLAN.md §4.C`, Gate G6).
//!
//! Routes:
//! - `GET /health` (`200` healthy, `503` if `Poisoned` or draining)
//! - `GET /metrics` (cardinal-safe Prometheus exposition)
//! - `GET /v1/models`, `GET /v1/models/{model}`, `GET /api/tags`, `POST /api/show`
//! - `POST /v1/chat/completions` (JSON + SSE with 15 s keepalive, delayed role delta until
//!   first visible token resolves, `return_token_ids`, `return_token_timestamps`, strict tool
//!   JSON-schema grammar activation)
//! - `POST /v1/completions` (JSON + SSE)
//! - `POST /v1/responses` (JSON + SSE) & `GET /v1/responses` (WebSocket `#899`)
//! - `POST /v1/messages` & `POST /v1/messages/count_tokens`

use std::collections::{BTreeMap, VecDeque};
use std::convert::Infallible;
use std::net::SocketAddr;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::error::ForgeError;
use crate::frontend::{
    detect_output_start, pack_image_data_uris, ChatMessage, CompiledGrammar, OutputStart,
    ParsedToolCall, StopConfig,
};
use crate::runtime::{EngineHandle, InferenceRequest, StreamEvent};
use crate::scheduler::FinishReason;
use superalloy_ingot::proto::{ImageLayoutKind, ImagePreprocessorKind};

/// Build the complete Axum [`Router`] backed by [`EngineHandle`].
pub fn build_router(engine: EngineHandle) -> Router {
    Router::new()
        .route("/health", get(health_handler))
        .route("/metrics", get(metrics_handler))
        .route("/v1/models", get(list_models_handler))
        .route("/v1/models/{model}", get(get_model_handler))
        .route("/api/tags", get(ollama_tags_handler))
        .route("/api/show", post(ollama_show_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .route(
            "/v1/responses",
            post(responses_http_handler).get(responses_ws_handler),
        )
        .route("/v1/messages", post(messages_handler))
        .route("/v1/messages/count_tokens", post(messages_count_tokens_handler))
        .with_state(engine)
}

/// Bind and serve the Axum HTTP/SSE/WS server until `SIGTERM` or `SIGINT`, draining active
/// GPU fences and `temper` disk writes cleanly before returning.
pub async fn serve(engine: EngineHandle, addr: SocketAddr) -> Result<(), ForgeError> {
    let router = build_router(engine.clone());
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let drain_handle = engine.clone();

    axum::serve(listener, router)
        .with_graceful_shutdown(async move {
            wait_for_shutdown_signal().await;
            drain_handle.shutdown_drain();
        })
        .await?;
    Ok(())
}

async fn wait_for_shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

// ============================================================================
// Auth & Typed Error Mapping (`400 / 401 / 429 / 503 / 500`)
// ============================================================================

fn check_auth(engine: &EngineHandle, headers: &HeaderMap) -> Result<(), ForgeError> {
    let Some(expected) = engine.api_key() else {
        return Ok(());
    };
    if let Some(val) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        if let Some(token) = val.strip_prefix("Bearer ") {
            if token == expected {
                return Ok(());
            }
        }
    }
    if let Some(val) = headers.get("x-api-key").and_then(|v| v.to_str().ok()) {
        if val == expected {
            return Ok(());
        }
    }
    Err(ForgeError::Unauthorized)
}

fn error_response(err: ForgeError) -> Response {
    let (status, err_type) = match &err {
        ForgeError::InvalidRequest(_) | ForgeError::Admission(_) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error")
        }
        ForgeError::Unauthorized => (StatusCode::UNAUTHORIZED, "authentication_error"),
        ForgeError::Overloaded => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
        ForgeError::Draining => (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable"),
        ForgeError::Poisoned(_) => (StatusCode::INTERNAL_SERVER_ERROR, "executor_poisoned"),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
    };
    let body = json!({
        "error": {
            "message": err.to_string(),
            "type": err_type,
        }
    });
    (status, Json(body)).into_response()
}

fn resolve_requested_model(
    engine: &EngineHandle,
    requested: Option<&str>,
) -> Result<String, ForgeError> {
    match requested {
        None | Some("") => Ok(engine.info.primary_model_id().to_string()),
        Some(name) if engine.info.matches_model_name(name) => Ok(name.to_string()),
        Some(name) => Err(ForgeError::InvalidRequest(format!(
            "model `{name}` not found (serving `{}` / canonical `{}`)",
            engine.info.primary_model_id(),
            engine.info.model_id
        ))),
    }
}

// ============================================================================
// Health, Metrics, Models, Ollama Tags/Show
// ============================================================================

async fn health_handler(State(engine): State<EngineHandle>) -> Response {
    if engine.is_healthy() {
        (
            StatusCode::OK,
            Json(json!({
                "status": "ok",
                "model": engine.info.primary_model_id(),
                "poisoned": false,
                "draining": false,
            })),
        )
            .into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "unhealthy",
                "model": engine.info.primary_model_id(),
                "poisoned": engine.is_poisoned(),
                "draining": engine.is_draining(),
                "reason": engine.poison_reason(),
            })),
        )
            .into_response()
    }
}

async fn metrics_handler(State(engine): State<EngineHandle>) -> Response {
    let body = engine.metrics.render_prometheus(&engine.poison);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        body,
    )
        .into_response()
}

async fn list_models_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    Json(json!({
        "object": "list",
        "data": [{
            "id": engine.info.primary_model_id(),
            "canonical_model_id": engine.info.model_id,
            "object": "model",
            "created": 0,
            "owned_by": "superalloy",
            "max_model_len": engine.info.effective_max_context,
            "max_concurrency": engine.info.max_active,
            "prefill_chunk_size": engine.info.prefill_chunk_size,
            "page_tokens": engine.info.page_tokens,
            "speculative_method": engine.info.speculative_method,
            "draft_tokens": engine.info.draft_tokens,
        }]
    }))
    .into_response()
}

async fn get_model_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Path(model): Path<String>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    if !engine.info.matches_model_name(&model) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": {"message": format!("model `{model}` not found")}})),
        )
            .into_response();
    }
    Json(json!({
        "id": engine.info.primary_model_id(),
        "canonical_model_id": engine.info.model_id,
        "object": "model",
        "created": 0,
        "owned_by": "superalloy",
        "max_model_len": engine.info.effective_max_context,
        "max_concurrency": engine.info.max_active,
        "prefill_chunk_size": engine.info.prefill_chunk_size,
        "page_tokens": engine.info.page_tokens,
        "speculative_method": engine.info.speculative_method,
        "draft_tokens": engine.info.draft_tokens,
    }))
    .into_response()
}

async fn ollama_tags_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let primary = engine.info.primary_model_id();
    Json(json!({
        "models": [{
            "name": primary,
            "model": primary,
            "details": {
                "format": "superalloy-ingot",
                "family": engine.info.identity,
            }
        }]
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
struct OllamaShowRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    name: Option<String>,
}

async fn ollama_show_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<OllamaShowRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let requested = req.model.or(req.name).unwrap_or_default();
    if !requested.is_empty() && !engine.info.matches_model_name(&requested) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("model `{requested}` not found")})),
        )
            .into_response();
    }
    Json(json!({
        "modelfile": format!("FROM {}", engine.info.primary_model_id()),
        "details": {
            "format": "superalloy-ingot",
            "family": engine.info.identity,
            "deployment_id": engine.info.deployment_id,
        },
        "model_info": {
            "context_length": engine.info.effective_max_context,
            "vocab_size": engine.info.vocab_size,
            "page_tokens": engine.info.page_tokens,
        }
    }))
    .into_response()
}

// ============================================================================
// POST /v1/chat/completions (JSON + SSE)
// ============================================================================

#[derive(Debug, Deserialize)]
struct ChatMessageInput {
    role: String,
    #[serde(default)]
    content: Value,
    #[serde(default, alias = "reasoning")]
    reasoning_content: Option<String>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Option<Value>,
}

/// Canonicalize `tool_calls[].function.arguments` from JSON string to parsed object so
/// Jinja chat templates render assistant tool-call turns cleanly.
fn canonicalize_tool_calls(raw: Option<&Value>) -> Option<Value> {
    let mut cloned = raw?.clone();
    if let Some(arr) = cloned.as_array_mut() {
        for tc in arr {
            if let Some(fn_obj) = tc.get_mut("function").and_then(Value::as_object_mut) {
                if let Some(arg_str) = fn_obj.get("arguments").and_then(Value::as_str) {
                    if let Ok(parsed) = serde_json::from_str::<Value>(arg_str) {
                        fn_obj.insert("arguments".to_string(), parsed);
                    }
                }
            }
        }
    }
    Some(cloned)
}

/// Normalize OpenAI chat messages (supporting both plain string `content` and multimodal
/// content-part arrays containing `text` and `image_url` data URIs).
fn normalize_chat_messages(
    inputs: &[ChatMessageInput],
) -> Result<(Vec<ChatMessage>, Vec<String>), ForgeError> {
    let mut messages = Vec::with_capacity(inputs.len());
    let mut image_urls = Vec::new();
    for m in inputs {
        let text = match &m.content {
            Value::Null => String::new(),
            Value::String(s) => s.clone(),
            Value::Array(parts) => {
                let mut buf = String::new();
                for part in parts {
                    let ptype = part.get("type").and_then(Value::as_str).unwrap_or("");
                    match ptype {
                        "text" | "input_text" => {
                            if let Some(t) = part.get("text").and_then(Value::as_str) {
                                buf.push_str(t);
                            }
                        }
                        "image_url" | "input_image" => {
                            let url = part
                                .get("image_url")
                                .and_then(|iu| {
                                    iu.as_str()
                                        .or_else(|| iu.get("url").and_then(Value::as_str))
                                })
                                .ok_or_else(|| {
                                    ForgeError::InvalidRequest(
                                        "image_url content part missing `image_url.url` string"
                                            .to_string(),
                                    )
                                })?;
                            image_urls.push(url.to_string());
                            buf.push_str("<image>");
                        }
                        other => {
                            return Err(ForgeError::InvalidRequest(format!(
                                "unsupported chat message content part type `{other}`"
                            )));
                        }
                    }
                }
                buf
            }
            _ => {
                return Err(ForgeError::InvalidRequest(
                    "message `content` must be a string or array of content parts".to_string(),
                ));
            }
        };
        messages.push(ChatMessage {
            role: m.role.clone(),
            content: text,
            reasoning_content: m.reasoning_content.clone(),
            name: m.name.clone(),
            tool_call_id: m.tool_call_id.clone(),
            tool_calls: canonicalize_tool_calls(m.tool_calls.as_ref()),
        });
    }
    Ok((messages, image_urls))
}

#[derive(Debug, Deserialize)]
struct ChatCompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    messages: Vec<ChatMessageInput>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    tools: Option<Value>,
    #[serde(default)]
    response_format: Option<Value>,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    return_token_timestamps: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    preserve_thinking: Option<bool>,
    #[serde(default)]
    thinking: Option<Value>,
    #[serde(default)]
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
}

fn build_template_kwargs(
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    thinking: Option<Value>,
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
) -> Option<BTreeMap<String, Value>> {
    let mut map = chat_template_kwargs.unwrap_or_default();
    if let Some(t) = thinking {
        if !map.contains_key("enable_thinking") {
            if let Some(b) = t.as_bool() {
                map.insert("enable_thinking".to_string(), json!(b));
            } else if let Some(ty) = t.get("type").and_then(Value::as_str) {
                if ty == "disabled" {
                    map.insert("enable_thinking".to_string(), json!(false));
                } else if ty == "enabled" {
                    map.insert("enable_thinking".to_string(), json!(true));
                }
            }
        }
        map.insert("thinking".to_string(), t);
    }
    if let Some(et) = enable_thinking {
        map.insert("enable_thinking".to_string(), json!(et));
    }
    if let Some(pt) = preserve_thinking {
        map.insert("preserve_thinking".to_string(), json!(pt));
    }
    if let Some(re) = reasoning_effort {
        map.insert("reasoning_effort".to_string(), json!(re));
    }
    if map.is_empty() {
        None
    } else {
        Some(map)
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum StopField {
    Single(String),
    Multiple(Vec<String>),
}

impl StopField {
    fn into_vec(self) -> Vec<String> {
        match self {
            StopField::Single(s) => vec![s],
            StopField::Multiple(v) => v,
        }
    }
}

fn extract_grammar(
    response_format: Option<&Value>,
    tools: Option<&Value>,
) -> Result<Option<CompiledGrammar>, ForgeError> {
    if let Some(rf) = response_format {
        if let Some(js) = rf.get("json_schema").and_then(|j| j.get("schema")) {
            return Ok(Some(CompiledGrammar::from_json_schema(js.clone())?));
        }
        if rf.get("type").and_then(Value::as_str) == Some("json_object") {
            return Ok(Some(CompiledGrammar::from_json_schema(
                json!({"type": "object"}),
            )?));
        }
    }
    if let Some(arr) = tools.and_then(Value::as_array) {
        for tool in arr {
            let strict = tool
                .get("function")
                .and_then(|f| f.get("strict"))
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if strict {
                if let Some(params) = tool.get("function").and_then(|f| f.get("parameters")) {
                    return Ok(Some(CompiledGrammar::from_json_schema(params.clone())?));
                }
            }
        }
    }
    Ok(None)
}

async fn chat_completions_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<ChatCompletionsRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        req.repetition_penalty,
        req.presence_penalty,
        req.frequency_penalty,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let (normalized_messages, image_urls) = match normalize_chat_messages(&req.messages) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let image_tensor_bytes = if image_urls.is_empty() {
        None
    } else {
        let prep = engine
            .info
            .frontend_contract
            .as_ref()
            .and_then(|fc| fc.image_preprocessor)
            .and_then(|raw| ImagePreprocessorKind::try_from(raw).ok())
            .unwrap_or(ImagePreprocessorKind::Unspecified);
        let layout = engine
            .info
            .frontend_contract
            .as_ref()
            .and_then(|fc| fc.image_layout)
            .and_then(|raw| ImageLayoutKind::try_from(raw).ok())
            .unwrap_or(ImageLayoutKind::Unspecified);
        match pack_image_data_uris(&image_urls, &engine.info.vision_capacity, prep, layout) {
            Ok(packed) => Some(packed.packed_bytes),
            Err(e) => return error_response(e),
        }
    };
    let grammar = match extract_grammar(req.response_format.as_ref(), req.tools.as_ref()) {
        Ok(g) => g,
        Err(e) => return error_response(e),
    };
    let effective_enable_thinking = if grammar.is_some() && req.enable_thinking.is_none() {
        Some(false)
    } else {
        req.enable_thinking
    };
    let template_kwargs = build_template_kwargs(
        req.reasoning_effort,
        effective_enable_thinking,
        req.preserve_thinking,
        req.thinking,
        req.chat_template_kwargs,
    );
    let rendered = match engine.chat_template.render_with_cuts_and_kwargs(
        &normalized_messages,
        req.tools.as_ref(),
        true,
        template_kwargs.as_ref(),
        &engine.tokenizer,
    ) {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    let initial_start = if grammar.is_some() {
        OutputStart::Content
    } else {
        detect_output_start(
            engine.info.frontend_contract.as_ref(),
            &rendered.text,
            &rendered.tokens,
            &engine.tokenizer,
        )
    };
    let token_stops = req
        .stop_token_ids
        .map(|ids| ids.into_iter().map(|id| vec![id]).collect())
        .unwrap_or_default();
    let string_stops = req.stop.map(StopField::into_vec).unwrap_or_default();
    let stops = match StopConfig::new(token_stops, string_stops) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };

    let max_output = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(256)
        .max(1);
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let infer = InferenceRequest {
        prompt_tokens: rendered.tokens,
        message_cuts: rendered.message_cuts,
        initial_start,
        max_output_tokens: max_output,
        sampling,
        core_parameters,
        seed: req.seed.unwrap_or(42),
        verbatim: false,
        stops,
        grammar,
        image_tensor_bytes,
    };

    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let id = format!("chatcmpl-{req_id}");
    let created = unix_timestamp_s();
    let return_ids = req.return_token_ids;
    let return_ts = req.return_token_timestamps;

    if req.stream {
        let cancel_engine = engine.clone();
        let stream = build_chat_sse_stream(
            id,
            created,
            model_name,
            return_ids,
            return_ts,
            req_id,
            rx,
            cancel_engine,
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)).text("keepalive"))
            .into_response();
    }

    // Non-streaming JSON accumulation.
    let mut full_content = String::new();
    let mut full_reasoning = String::new();
    let mut full_tools: Vec<ParsedToolCall> = Vec::new();
    let mut all_ids: Vec<u32> = Vec::new();
    let mut all_ts: Vec<u64> = Vec::new();
    let mut finish_reason = FinishReason::Stop;
    let mut prompt_tokens = 0usize;
    let mut cached_prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;

    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta {
                content,
                reasoning,
                tool_calls,
                token_ids,
                token_timestamps_ms,
            } => {
                full_content.push_str(&content);
                full_reasoning.push_str(&reasoning);
                full_tools.extend(tool_calls);
                if return_ids {
                    all_ids.extend(token_ids);
                }
                if return_ts {
                    all_ts.extend(token_timestamps_ms);
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens: pt,
                cached_prompt_tokens: cpt,
                completion_tokens: ct,
            } => {
                finish_reason = fr;
                prompt_tokens = pt;
                cached_prompt_tokens = cpt;
                completion_tokens = ct;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    let mut message = json!({
        "role": "assistant",
        "content": full_content,
    });
    if !full_reasoning.is_empty() {
        message["reasoning_content"] = json!(full_reasoning);
    }
    if !full_tools.is_empty() {
        message["tool_calls"] = format_tool_calls_json(&full_tools);
    }

    let mut choice = json!({
        "index": 0,
        "message": message,
        "finish_reason": finish_reason_str(finish_reason, !full_tools.is_empty()),
    });
    if return_ids {
        choice["token_ids"] = json!(all_ids);
    }
    if return_ts {
        choice["token_timestamps"] = json!(all_ts);
    }

    Json(json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {
                "cached_tokens": cached_prompt_tokens,
            }
        }
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
fn build_chat_sse_stream(
    id: String,
    created: u64,
    model_name: String,
    return_ids: bool,
    return_ts: bool,
    req_id: u64,
    rx: tokio::sync::mpsc::UnboundedReceiver<StreamEvent>,
    cancel_engine: EngineHandle,
) -> impl Stream<Item = Result<Event, Infallible>> {
    struct CancelGuard {
        req_id: u64,
        engine: EngineHandle,
        completed: bool,
    }
    impl Drop for CancelGuard {
        fn drop(&mut self) {
            if !self.completed {
                self.engine.cancel(self.req_id);
            }
        }
    }

    let guard = CancelGuard {
        req_id,
        engine: cancel_engine,
        completed: false,
    };

    futures_util::stream::unfold(
        (rx, false, false, 0u8, guard),
        move |(mut rx, mut role_sent, mut had_tool_calls, mut done_stage, mut guard)| {
            let id = id.clone();
            let model_name = model_name.clone();
            async move {
                if done_stage == 2 {
                    return None;
                }
                if done_stage == 1 {
                    done_stage = 2;
                    return Some((
                        Ok(Event::default().data("[DONE]")),
                        (rx, role_sent, had_tool_calls, done_stage, guard),
                    ));
                }
                match rx.recv().await {
                    Some(StreamEvent::Delta {
                        content,
                        reasoning,
                        tool_calls,
                        token_ids,
                        token_timestamps_ms,
                    }) => {
                        // Delayed role delta: attach `"role": "assistant"` only on the FIRST
                        // resolved visible token chunk!
                        let mut delta = serde_json::Map::new();
                        if !role_sent {
                            delta.insert("role".to_string(), json!("assistant"));
                            role_sent = true;
                        }
                        if !content.is_empty() {
                            delta.insert("content".to_string(), json!(content));
                        }
                        if !reasoning.is_empty() {
                            delta.insert("reasoning_content".to_string(), json!(reasoning));
                        }
                        if !tool_calls.is_empty() {
                            had_tool_calls = true;
                            delta.insert(
                                "tool_calls".to_string(),
                                format_tool_calls_json(&tool_calls),
                            );
                        }
                        let mut choice = json!({
                            "index": 0,
                            "delta": Value::Object(delta),
                            "finish_reason": Value::Null,
                        });
                        if return_ids {
                            choice["token_ids"] = json!(token_ids);
                        }
                        if return_ts {
                            choice["token_timestamps"] = json!(token_timestamps_ms);
                        }
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [choice],
                        });
                        let ev = Event::default().data(chunk.to_string());
                        Some((Ok(ev), (rx, role_sent, had_tool_calls, done_stage, guard)))
                    }
                    Some(StreamEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        cached_prompt_tokens,
                        completion_tokens,
                    }) => {
                        guard.completed = true;
                        done_stage = 1;
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_name,
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": finish_reason_str(finish_reason, had_tool_calls),
                            }],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "total_tokens": prompt_tokens + completion_tokens,
                                "prompt_tokens_details": {
                                    "cached_tokens": cached_prompt_tokens,
                                }
                            }
                        });
                        Some((
                            Ok(Event::default().data(chunk.to_string())),
                            (rx, role_sent, had_tool_calls, done_stage, guard),
                        ))
                    }
                    Some(StreamEvent::Error { message, poisoned }) => {
                        // Gate G7: terminal SSE `error` event WITHOUT `[DONE]`!
                        guard.completed = true;
                        done_stage = 2;
                        let payload = json!({
                            "error": {
                                "message": message,
                                "type": if poisoned { "executor_poisoned" } else { "server_error" },
                            }
                        });
                        let ev = Event::default().event("error").data(payload.to_string());
                        Some((Ok(ev), (rx, role_sent, had_tool_calls, done_stage, guard)))
                    }
                    None => None,
                }
            }
        },
    )
}

// ============================================================================
// POST /v1/completions (JSON + SSE)
// ============================================================================

#[derive(Debug, Deserialize)]
struct CompletionsRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: String,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

async fn completions_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<CompletionsRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        req.min_p,
        None,
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let stops = match StopConfig::new(vec![], req.stop.map(StopField::into_vec).unwrap_or_default())
    {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let tokens = engine.tokenizer.encode(&req.prompt);
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let infer = InferenceRequest {
        prompt_tokens: tokens,
        message_cuts: Vec::new(),
        initial_start: OutputStart::Content,
        max_output_tokens: req.max_tokens.unwrap_or(128).max(1),
        sampling,
        core_parameters,
        seed: req.seed.unwrap_or(42),
        verbatim: true,
        stops,
        grammar: None,
        image_tensor_bytes: None,
    };
    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let id = format!("cmpl-{req_id}");
    let created = unix_timestamp_s();

    if req.stream {
        let stream = futures_util::stream::unfold((rx, 0u8), move |(mut rx, mut done_stage)| {
            let id = id.clone();
            let model_name = model_name.clone();
            async move {
                if done_stage == 2 {
                    return None;
                }
                if done_stage == 1 {
                    done_stage = 2;
                    return Some((Ok::<Event, Infallible>(Event::default().data("[DONE]")), (rx, done_stage)));
                }
                match rx.recv().await {
                    Some(StreamEvent::Delta { content, .. }) => {
                        let chunk = json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": content, "finish_reason": Value::Null}],
                        });
                        Some((Ok(Event::default().data(chunk.to_string())), (rx, done_stage)))
                    }
                    Some(StreamEvent::Done { finish_reason, .. }) => {
                        done_stage = 1;
                        let chunk = json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model_name,
                            "choices": [{"index": 0, "text": "", "finish_reason": finish_reason_str(finish_reason, false)}],
                        });
                        Some((Ok(Event::default().data(chunk.to_string())), (rx, done_stage)))
                    }
                    Some(StreamEvent::Error { message, .. }) => {
                        done_stage = 2;
                        Some((
                            Ok(Event::default()
                                .event("error")
                                .data(json!({"error": {"message": message}}).to_string())),
                            (rx, done_stage),
                        ))
                    }
                    None => None,
                }
            }
        });
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut text = String::new();
    let mut token_ids = Vec::new();
    let mut finish_reason = FinishReason::Stop;
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta {
                content,
                token_ids: ids,
                ..
            } => {
                text.push_str(&content);
                if req.return_token_ids {
                    token_ids.extend(ids);
                }
            }
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => {
                finish_reason = fr;
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    let mut choice = json!({
        "index": 0,
        "text": text,
        "finish_reason": finish_reason_str(finish_reason, false),
    });
    if req.return_token_ids {
        choice["token_ids"] = json!(token_ids);
    }

    Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [choice],
        "usage": {
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "total_tokens": pt + ct,
            "prompt_tokens_details": {
                "cached_tokens": cached_pt,
            }
        }
    }))
    .into_response()
}

// ============================================================================
// POST /v1/responses (JSON + SSE) & GET /v1/responses (WebSocket `#899`)
// ============================================================================

#[derive(Debug, Deserialize)]
struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    input: Value,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

fn input_value_to_messages(input: &Value) -> Vec<ChatMessage> {
    if let Some(s) = input.as_str() {
        return vec![ChatMessage {
            role: "user".to_string(),
            content: s.to_string(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        }];
    }
    if let Some(arr) = input.as_array() {
        let mut msgs = Vec::with_capacity(arr.len());
        for item in arr {
            let role = item
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("user")
                .to_string();
            let content = item
                .get("content")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| item.to_string());
            let reasoning_content = item
                .get("reasoning_content")
                .or_else(|| item.get("reasoning"))
                .and_then(Value::as_str)
                .map(str::to_string);
            msgs.push(ChatMessage {
                role,
                content,
                reasoning_content,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            });
        }
        if !msgs.is_empty() {
            return msgs;
        }
    }
    vec![ChatMessage {
        role: "user".to_string(),
        content: input.to_string(),
        reasoning_content: None,
        name: None,
        tool_call_id: None,
        tool_calls: None,
    }]
}

async fn responses_http_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<ResponsesRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let sampling = match engine.resolve_sampling(req.temperature, None, None, None, None, None, None)
    {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let msgs = input_value_to_messages(&req.input);
    let rendered = match engine
        .chat_template
        .render_with_cuts(&msgs, None, true, &engine.tokenizer)
    {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    let grammar = match req
        .text
        .as_ref()
        .and_then(|t| t.get("format"))
        .and_then(|f| f.get("schema"))
    {
        Some(schema) => match CompiledGrammar::from_json_schema(schema.clone()) {
            Ok(g) => Some(g),
            Err(e) => return error_response(e),
        },
        None => None,
    };

    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let initial_start = detect_output_start(
        engine.info.frontend_contract.as_ref(),
        &rendered.text,
        &rendered.tokens,
        &engine.tokenizer,
    );
    let infer = InferenceRequest {
        prompt_tokens: rendered.tokens,
        message_cuts: rendered.message_cuts,
        initial_start,
        max_output_tokens: req.max_output_tokens.unwrap_or(256).max(1),
        sampling,
        core_parameters,
        seed: 42,
        verbatim: false,
        stops: StopConfig::default(),
        grammar,
        image_tensor_bytes: None,
    };

    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(pair) => pair,
        Err(e) => return error_response(e),
    };
    let resp_id = format!("resp_{req_id}");

    if req.stream {
        let stream = futures_util::stream::unfold(
            (rx, false, false, String::new(), VecDeque::<Event>::new()),
            move |(mut rx, mut created_sent, mut done, mut acc, mut pending)| {
                let resp_id = resp_id.clone();
                let model_name = model_name.clone();
                async move {
                    if let Some(ev) = pending.pop_front() {
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (rx, created_sent, done, acc, pending),
                        ));
                    }
                    if done {
                        return None;
                    }
                    if !created_sent {
                        created_sent = true;
                        let ev = Event::default()
                            .event("response.created")
                            .data(
                                json!({
                                    "type": "response.created",
                                    "response": {"id": resp_id, "model": model_name, "status": "in_progress"}
                                })
                                .to_string(),
                            );
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (rx, created_sent, done, acc, pending),
                        ));
                    }
                    loop {
                        match rx.recv().await {
                            Some(StreamEvent::Delta {
                                content, reasoning, ..
                            }) => {
                                if !reasoning.is_empty() {
                                    pending.push_back(
                                        Event::default()
                                            .event("response.reasoning_text.delta")
                                            .data(
                                                json!({
                                                    "type": "response.reasoning_text.delta",
                                                    "response_id": resp_id,
                                                    "delta": reasoning,
                                                })
                                                .to_string(),
                                            ),
                                    );
                                }
                                if !content.is_empty() {
                                    acc.push_str(&content);
                                    pending.push_back(
                                        Event::default()
                                            .event("response.output_text.delta")
                                            .data(
                                                json!({
                                                    "type": "response.output_text.delta",
                                                    "response_id": resp_id,
                                                    "delta": content,
                                                })
                                                .to_string(),
                                            ),
                                    );
                                }
                                if let Some(ev) = pending.pop_front() {
                                    return Some((Ok(ev), (rx, created_sent, done, acc, pending)));
                                }
                            }
                            Some(StreamEvent::Done {
                                prompt_tokens,
                                cached_prompt_tokens,
                                completion_tokens,
                                ..
                            }) => {
                                done = true;
                                let ev = Event::default()
                                    .event("response.completed")
                                    .data(
                                        json!({
                                            "type": "response.completed",
                                            "response": {
                                                "id": resp_id,
                                                "model": model_name,
                                                "status": "completed",
                                                "output_text": acc,
                                                "usage": {
                                                    "input_tokens": prompt_tokens,
                                                    "output_tokens": completion_tokens,
                                                    "input_tokens_details": {
                                                        "cached_tokens": cached_prompt_tokens,
                                                    }
                                                }
                                            }
                                        })
                                        .to_string(),
                                    );
                                return Some((Ok(ev), (rx, created_sent, done, acc, pending)));
                            }
                            Some(StreamEvent::Error { message, .. }) => {
                                done = true;
                                let ev = Event::default()
                                    .event("error")
                                    .data(json!({"type": "error", "message": message}).to_string());
                                return Some((Ok(ev), (rx, created_sent, done, acc, pending)));
                            }
                            None => return None,
                        }
                    }
                }
            },
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut text = String::new();
    let mut reasoning_acc = String::new();
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta {
                content, reasoning, ..
            } => {
                text.push_str(&content);
                reasoning_acc.push_str(&reasoning);
            }
            StreamEvent::Done {
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                ..
            } => {
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    let mut output_items = Vec::new();
    if !reasoning_acc.is_empty() {
        output_items.push(json!({
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": reasoning_acc}],
        }));
    }
    output_items.push(json!({
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }));

    Json(json!({
        "id": resp_id,
        "object": "response",
        "status": "completed",
        "model": model_name,
        "output_text": text,
        "output": output_items,
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "total_tokens": pt + ct,
            "input_tokens_details": {
                "cached_tokens": cached_pt,
            }
        }
    }))
    .into_response()
}

async fn responses_ws_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    ws.on_upgrade(move |socket| handle_responses_websocket(socket, engine))
}

async fn handle_responses_websocket(mut socket: WebSocket, engine: EngineHandle) {
    while let Some(Ok(msg)) = socket.recv().await {
        let text = match msg {
            WsMessage::Text(t) => t.to_string(),
            WsMessage::Close(_) => break,
            _ => continue,
        };
        let parsed: Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": format!("invalid JSON: {e}")})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let payload = parsed.get("response").unwrap_or(&parsed);
        let input = payload.get("input").cloned().unwrap_or(json!(""));
        let temp = payload
            .get("temperature")
            .and_then(Value::as_f64)
            .map(|v| v as f32);
        let sampling = match engine.resolve_sampling(temp, None, None, None, None, None, None) {
            Ok(s) => s,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let requested_cp: Option<BTreeMap<String, f32>> = match payload.get("core_parameters") {
            None | Some(Value::Null) => None,
            Some(v) => match serde_json::from_value(v.clone()) {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": format!("invalid core_parameters: {e}")})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    continue;
                }
            },
        };
        let core_parameters = match engine.resolve_core_parameters(requested_cp.as_ref()) {
            Ok(cp) => cp,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let msgs = input_value_to_messages(&input);
        let rendered = match engine
            .chat_template
            .render_with_cuts(&msgs, None, true, &engine.tokenizer)
        {
            Ok(r) => r,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let initial_start = detect_output_start(
            engine.info.frontend_contract.as_ref(),
            &rendered.text,
            &rendered.tokens,
            &engine.tokenizer,
        );
        let max_out = payload
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(128) as usize;
        let infer = InferenceRequest {
            prompt_tokens: rendered.tokens,
            message_cuts: rendered.message_cuts,
            initial_start,
            max_output_tokens: max_out.max(1),
            sampling,
            core_parameters,
            seed: 42,
            verbatim: false,
            stops: StopConfig::default(),
            grammar: None,
            image_tensor_bytes: None,
        };
        let ws_model_name = match resolve_requested_model(
            &engine,
            payload.get("model").and_then(Value::as_str),
        ) {
            Ok(m) => m,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let (req_id, mut rx) = match engine.submit(infer) {
            Ok(p) => p,
            Err(e) => {
                let _ = socket
                    .send(WsMessage::Text(
                        json!({"type": "error", "message": e.to_string()})
                            .to_string()
                            .into(),
                    ))
                    .await;
                continue;
            }
        };
        let resp_id = format!("resp_ws_{req_id}");
        let _ = socket
            .send(WsMessage::Text(
                json!({
                    "type": "response.created",
                    "response": {"id": resp_id, "model": ws_model_name, "status": "in_progress"}
                })
                .to_string()
                .into(),
            ))
            .await;

        let mut acc = String::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Delta {
                    content, reasoning, ..
                } => {
                    if !reasoning.is_empty() {
                        if socket
                            .send(WsMessage::Text(
                                json!({
                                    "type": "response.reasoning_text.delta",
                                    "response_id": resp_id,
                                    "delta": reasoning,
                                })
                                .to_string()
                                .into(),
                            ))
                            .await
                            .is_err()
                        {
                            engine.cancel(req_id);
                            return;
                        }
                    }
                    if !content.is_empty() {
                        acc.push_str(&content);
                        if socket
                            .send(WsMessage::Text(
                                json!({
                                    "type": "response.output_text.delta",
                                    "response_id": resp_id,
                                    "delta": content,
                                })
                                .to_string()
                                .into(),
                            ))
                            .await
                            .is_err()
                        {
                            engine.cancel(req_id);
                            return;
                        }
                    }
                }
                StreamEvent::Done {
                    prompt_tokens,
                    cached_prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({
                                "type": "response.completed",
                                "response": {
                                    "id": resp_id,
                                    "model": ws_model_name,
                                    "status": "completed",
                                    "output_text": acc,
                                    "usage": {
                                        "input_tokens": prompt_tokens,
                                        "output_tokens": completion_tokens,
                                        "input_tokens_details": {
                                            "cached_tokens": cached_prompt_tokens,
                                        }
                                    }
                                }
                            })
                            .to_string()
                            .into(),
                        ))
                        .await;
                    break;
                }
                StreamEvent::Error { message, .. } => {
                    let _ = socket
                        .send(WsMessage::Text(
                            json!({"type": "error", "message": message})
                                .to_string()
                                .into(),
                        ))
                        .await;
                    break;
                }
            }
        }
    }
}

// ============================================================================
// POST /v1/messages & POST /v1/messages/count_tokens (Anthropic Messages API)
// ============================================================================

#[derive(Debug, Deserialize)]
struct AnthropicMessage {
    role: String,
    content: Value,
}

#[derive(Debug, Deserialize)]
struct AnthropicMessagesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<String>,
    messages: Vec<AnthropicMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    core_parameters: Option<BTreeMap<String, f32>>,
}

fn anthropic_to_chat_messages(
    system: Option<&str>,
    messages: &[AnthropicMessage],
) -> Vec<ChatMessage> {
    let mut out = Vec::with_capacity(messages.len() + usize::from(system.is_some()));
    if let Some(sys) = system {
        out.push(ChatMessage {
            role: "system".to_string(),
            content: sys.to_string(),
            reasoning_content: None,
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    for m in messages {
        let mut reasoning_parts = String::new();
        let content = match &m.content {
            Value::String(s) => s.clone(),
            Value::Array(blocks) => {
                let mut text_buf = String::new();
                for b in blocks {
                    if b.get("type").and_then(Value::as_str) == Some("thinking") {
                        if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                            reasoning_parts.push_str(t);
                        }
                    } else if let Some(t) = b.get("text").and_then(Value::as_str) {
                        text_buf.push_str(t);
                    }
                }
                text_buf
            }
            other => other.to_string(),
        };
        out.push(ChatMessage {
            role: m.role.clone(),
            content,
            reasoning_content: (!reasoning_parts.is_empty()).then_some(reasoning_parts),
            name: None,
            tool_call_id: None,
            tool_calls: None,
        });
    }
    out
}

async fn messages_count_tokens_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let chat = anthropic_to_chat_messages(req.system.as_deref(), &req.messages);
    let rendered = match engine
        .chat_template
        .render_with_cuts(&chat, None, true, &engine.tokenizer)
    {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    Json(json!({
        "input_tokens": rendered.tokens.len(),
    }))
    .into_response()
}

async fn messages_handler(
    State(engine): State<EngineHandle>,
    headers: HeaderMap,
    Json(req): Json<AnthropicMessagesRequest>,
) -> Response {
    if let Err(e) = check_auth(&engine, &headers) {
        return error_response(e);
    }
    let sampling = match engine.resolve_sampling(
        req.temperature,
        req.top_k,
        req.top_p,
        None,
        None,
        None,
        None,
    ) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let core_parameters = match engine.resolve_core_parameters(req.core_parameters.as_ref()) {
        Ok(cp) => cp,
        Err(e) => return error_response(e),
    };
    let stops = match StopConfig::new(vec![], req.stop_sequences.unwrap_or_default()) {
        Ok(s) => s,
        Err(e) => return error_response(e),
    };
    let chat = anthropic_to_chat_messages(req.system.as_deref(), &req.messages);
    let rendered = match engine
        .chat_template
        .render_with_cuts(&chat, None, true, &engine.tokenizer)
    {
        Ok(r) => r,
        Err(e) => return error_response(e),
    };
    let model_name = match resolve_requested_model(&engine, req.model.as_deref()) {
        Ok(m) => m,
        Err(e) => return error_response(e),
    };
    let initial_start = detect_output_start(
        engine.info.frontend_contract.as_ref(),
        &rendered.text,
        &rendered.tokens,
        &engine.tokenizer,
    );
    let infer = InferenceRequest {
        prompt_tokens: rendered.tokens,
        message_cuts: rendered.message_cuts,
        initial_start,
        max_output_tokens: req.max_tokens.unwrap_or(256).max(1),
        sampling,
        core_parameters,
        seed: 42,
        verbatim: false,
        stops,
        grammar: None,
        image_tensor_bytes: None,
    };
    let (req_id, mut rx) = match engine.submit(infer) {
        Ok(p) => p,
        Err(e) => return error_response(e),
    };
    let msg_id = format!("msg_{req_id}");

    if req.stream {
        let stream = futures_util::stream::unfold(
            (rx, false, false, false, VecDeque::<Event>::new()),
            move |(mut rx, mut started, mut saw_thinking, mut done, mut pending)| {
                let msg_id = msg_id.clone();
                let model_name = model_name.clone();
                async move {
                    if let Some(ev) = pending.pop_front() {
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (rx, started, saw_thinking, done, pending),
                        ));
                    }
                    if done {
                        return None;
                    }
                    if !started {
                        started = true;
                        let ev = Event::default().event("message_start").data(
                            json!({
                                "type": "message_start",
                                "message": {
                                    "id": msg_id,
                                    "type": "message",
                                    "role": "assistant",
                                    "model": model_name,
                                    "content": [],
                                }
                            })
                            .to_string(),
                        );
                        return Some((
                            Ok::<Event, Infallible>(ev),
                            (rx, started, saw_thinking, done, pending),
                        ));
                    }
                    loop {
                        match rx.recv().await {
                            Some(StreamEvent::Delta {
                                content, reasoning, ..
                            }) => {
                                if !reasoning.is_empty() {
                                    saw_thinking = true;
                                    pending.push_back(
                                        Event::default().event("content_block_delta").data(
                                            json!({
                                                "type": "content_block_delta",
                                                "index": 0,
                                                "delta": {"type": "thinking_delta", "thinking": reasoning}
                                            })
                                            .to_string(),
                                        ),
                                    );
                                }
                                if !content.is_empty() {
                                    let text_idx = usize::from(saw_thinking);
                                    pending.push_back(
                                        Event::default().event("content_block_delta").data(
                                            json!({
                                                "type": "content_block_delta",
                                                "index": text_idx,
                                                "delta": {"type": "text_delta", "text": content}
                                            })
                                            .to_string(),
                                        ),
                                    );
                                }
                                if let Some(ev) = pending.pop_front() {
                                    return Some((
                                        Ok(ev),
                                        (rx, started, saw_thinking, done, pending),
                                    ));
                                }
                            }
                            Some(StreamEvent::Done {
                                cached_prompt_tokens,
                                completion_tokens,
                                finish_reason,
                                ..
                            }) => {
                                done = true;
                                let ev = Event::default().event("message_stop").data(
                                    json!({
                                        "type": "message_stop",
                                        "stop_reason": anthropic_stop_reason(finish_reason),
                                        "usage": {
                                            "output_tokens": completion_tokens,
                                            "cache_read_input_tokens": cached_prompt_tokens,
                                        },
                                    })
                                    .to_string(),
                                );
                                return Some((
                                    Ok(ev),
                                    (rx, started, saw_thinking, done, pending),
                                ));
                            }
                            Some(StreamEvent::Error { message, .. }) => {
                                done = true;
                                let ev = Event::default().event("error").data(
                                    json!({"type": "error", "error": {"message": message}})
                                        .to_string(),
                                );
                                return Some((
                                    Ok(ev),
                                    (rx, started, saw_thinking, done, pending),
                                ));
                            }
                            None => return None,
                        }
                    }
                }
            },
        );
        return Sse::new(stream)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
            .into_response();
    }

    let mut content = String::new();
    let mut thinking = String::new();
    let mut pt = 0;
    let mut cached_pt = 0;
    let mut ct = 0;
    let mut fr = FinishReason::Stop;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta {
                content: c,
                reasoning: r,
                ..
            } => {
                content.push_str(&c);
                thinking.push_str(&r);
            }
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
            } => {
                fr = finish_reason;
                pt = prompt_tokens;
                cached_pt = cached_prompt_tokens;
                ct = completion_tokens;
                break;
            }
            StreamEvent::Error { message, poisoned } => {
                return error_response(if poisoned {
                    ForgeError::Poisoned(message)
                } else {
                    ForgeError::Frontend(message)
                });
            }
        }
    }

    let mut content_blocks = Vec::new();
    if !thinking.is_empty() {
        content_blocks.push(json!({"type": "thinking", "thinking": thinking}));
    }
    content_blocks.push(json!({"type": "text", "text": content}));

    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content_blocks,
        "stop_reason": anthropic_stop_reason(fr),
        "usage": {
            "input_tokens": pt,
            "output_tokens": ct,
            "cache_read_input_tokens": cached_pt,
        }
    }))
    .into_response()
}

// ============================================================================
// Helpers
// ============================================================================

#[derive(Serialize)]
struct OpenAiToolCall<'a> {
    index: usize,
    id: &'a str,
    #[serde(rename = "type")]
    kind: &'static str,
    function: OpenAiToolFunction<'a>,
}

#[derive(Serialize)]
struct OpenAiToolFunction<'a> {
    name: &'a str,
    arguments: &'a str,
}

fn format_tool_calls_json(calls: &[ParsedToolCall]) -> Value {
    let items: Vec<OpenAiToolCall<'_>> = calls
        .iter()
        .map(|c| OpenAiToolCall {
            index: c.index,
            id: &c.id,
            kind: "function",
            function: OpenAiToolFunction {
                name: &c.name,
                arguments: &c.arguments,
            },
        })
        .collect();
    serde_json::to_value(items).unwrap_or_else(|_| json!([]))
}

fn finish_reason_str(fr: FinishReason, has_tool_calls: bool) -> &'static str {
    if has_tool_calls && fr == FinishReason::Stop {
        return "tool_calls";
    }
    match fr {
        FinishReason::Stop | FinishReason::Cancelled => "stop",
        FinishReason::Length => "length",
    }
}

fn anthropic_stop_reason(fr: FinishReason) -> &'static str {
    match fr {
        FinishReason::Stop | FinishReason::Cancelled => "end_turn",
        FinishReason::Length => "max_tokens",
    }
}

fn unix_timestamp_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
