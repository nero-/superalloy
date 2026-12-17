use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use chrono::Utc;
use tokio_util::sync::CancellationToken;

use crate::client::{ChatRequest, ForgeClient};
use crate::models::{ForgeMetricsDelta, ModelInfo, TetrisSuiteResult};
use crate::prompts;
use crate::suites::SuiteEvent;

/// Unbounded one-shot coding benchmark: ask the model to generate a complete HTML5 Tetris game
/// with visuals and synthesized Web Audio music/SFX.
pub async fn run_tetris_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    seed: u64,
    run_nonce: u64,
    temperature: Option<f64>,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> TetrisSuiteResult {
    emit(SuiteEvent::Status(
        "Tetris one-shot benchmark (unbounded HTML5 + Web Audio)...".into(),
    ));
    let (sys, usr) = prompts::tetris_prompts(run_nonce);
    let mut req = ChatRequest::unbounded(&model.id, sys, usr);
    req.temperature = temperature;
    req.seed = Some(seed);
    req.stream = true;

    let before = client.fetch_metrics().await.ok();
    let t0 = Instant::now();
    let obs = client.chat_completions(&req, Some(cancel)).await;
    let wall_s = t0.elapsed().as_secs_f64().max(0.001);
    let after = client.fetch_metrics().await.ok();
    let delta = match (before, after) {
        (Some(b), Some(a)) => Some(ForgeMetricsDelta::between(&b, &a, wall_s)),
        _ => None,
    };

    let html = extract_html(&obs.full_text);
    let lower = html.to_ascii_lowercase();
    let has_html_doc = lower.contains("<!doctype html") || lower.contains("<html");
    let has_canvas_or_svg = lower.contains("<canvas") || lower.contains("<svg");
    let has_web_audio = lower.contains("audiocontext") || lower.contains("createoscillator");
    let has_game_loop =
        lower.contains("requestanimationframe") || lower.contains("setinterval");

    let saved_html_path = if has_html_doc && html.len() > 256 {
        let fname = format!(
            "clink-tetris-{}.html",
            Utc::now().format("%Y%m%d-%H%M%S")
        );
        let path = PathBuf::from(&fname);
        fs::write(&path, &html).ok().map(|_| path.display().to_string())
    } else {
        None
    };

    let total_chunks = obs.reasoning_tokens_est + obs.answer_tokens_est;
    let answer_share_pct = (total_chunks > 0)
        .then_some((obs.answer_tokens_est as f64 / total_chunks as f64) * 100.0);

    let result = TetrisSuiteResult {
        ok: obs.ok,
        error: obs.error,
        finish_reason: obs.finish_reason,
        wall_s,
        prompt_tokens: obs.prompt_tokens,
        completion_tokens: obs.completion_tokens.unwrap_or(total_chunks as u64),
        reasoning_chunks: obs.reasoning_tokens_est,
        answer_chunks: obs.answer_tokens_est,
        answer_share_pct,
        ttft_ms: obs.ttft_ms,
        ttfa_ms: obs.ttfa_ms,
        decode_tok_s: obs.decode_tok_s,
        peak_1s_tok_s: obs.peak_1s_tok_s,
        peak_3s_tok_s: obs.peak_3s_tok_s,
        answer_decode_tok_s: obs.answer_decode_tok_s,
        answer_peak_1s_tok_s: obs.answer_peak_1s_tok_s,
        itl_ms: obs.itl_stats.unwrap_or_default(),
        verify_steps_per_sec: delta.as_ref().and_then(|d| d.verify_steps_per_sec),
        peak_1s_verify_steps_per_sec: None,
        draft_steps_per_sec: delta.as_ref().and_then(|d| d.draft_steps_per_sec),
        speculative_acceptance_rate: delta
            .as_ref()
            .and_then(|d| d.speculative_acceptance_rate),
        speculative_alpha: delta.as_ref().and_then(|d| d.speculative_alpha),
        tokens_per_verify_step: delta.as_ref().and_then(|d| d.tokens_per_verify_step),
        effective_weight_bandwidth_gb_s: delta
            .as_ref()
            .and_then(|d| d.effective_weight_bandwidth_gb_s),
        has_html_doc,
        has_canvas_or_svg,
        has_web_audio,
        has_game_loop,
        html_bytes: html.len(),
        saved_html_path,
        hygiene_clean: obs.hygiene.is_clean(),
        preview_lines: html.lines().take(20).map(str::to_owned).collect(),
        metrics_delta: delta,
    };
    emit(SuiteEvent::TetrisFinished(Box::new(result.clone())));
    result
}

fn extract_html(text: &str) -> String {
    if let Some(start) = text.find("```html") {
        let rest = &text[start + "```html".len()..];
        if let Some(end) = rest.find("```") {
            return rest[..end].trim().to_string();
        }
    }
    if let Some(start) = text.to_ascii_lowercase().find("<!doctype html") {
        return text[start..].trim().to_string();
    }
    text.trim().to_string()
}
