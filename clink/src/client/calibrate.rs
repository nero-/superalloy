use serde_json::json;

use crate::client::ForgeClient;
use crate::prompts::{self, ColdPrefillPrompt};

/// Constructs a prefix-cache-busting prompt calibrated as closely as possible to `target_tokens`
/// using `forge`'s `POST /v1/messages/count_tokens` endpoint (with automatic character-ratio
/// fallback if `count_tokens` is unavailable).
pub async fn build_calibrated_prefill_prompt(
    client: &ForgeClient,
    model: &str,
    seed: u64,
    salt: u64,
    run_nonce: u64,
    target_tokens: usize,
) -> (ColdPrefillPrompt, Option<usize>) {
    let effective_target = target_tokens.saturating_sub(14).max(32);

    let probe_small = prompts::build_cold_prefill_prompt(seed, salt, run_nonce, 8);
    let probe_large = prompts::build_cold_prefill_prompt(seed, salt, run_nonce, 64);

    let count_small = client
        .count_tokens(model, &[json!({"role": "user", "content": &probe_small.text})])
        .await;
    let count_large = client
        .count_tokens(model, &[json!({"role": "user", "content": &probe_large.text})])
        .await;

    let (Ok(c_small), Ok(c_large)) = (count_small, count_large) else {
        let approx_blocks = (effective_target.saturating_sub(64) / 20).max(1);
        return (
            prompts::build_cold_prefill_prompt(seed, salt, run_nonce, approx_blocks),
            None,
        );
    };

    let delta_tokens = c_large.saturating_sub(c_small).max(1) as f64;
    let tokens_per_block = (delta_tokens / 56.0).max(4.0);
    let overhead = c_small.saturating_sub((8.0 * tokens_per_block) as usize);

    let initial_blocks = if effective_target > overhead {
        ((effective_target - overhead) as f64 / tokens_per_block).round() as usize
    } else {
        1
    }
    .max(1);

    let mut lo = (initial_blocks / 2).max(1);
    let mut hi = (initial_blocks * 2).max(initial_blocks + 8);
    let mut best_blocks = initial_blocks;
    let mut best_count = 0usize;
    let mut best_err = usize::MAX;

    let mut candidate = prompts::build_cold_prefill_prompt(seed, salt, run_nonce, initial_blocks);
    if let Ok(cnt) = client
        .count_tokens(model, &[json!({"role": "user", "content": &candidate.text})])
        .await
    {
        best_count = cnt;
        best_err = cnt.abs_diff(effective_target);
        if best_err <= 2 {
            return (candidate, Some(cnt));
        }
        if cnt < effective_target {
            lo = initial_blocks;
            let needed = ((effective_target - cnt) as f64 / tokens_per_block).ceil() as usize;
            hi = initial_blocks + needed.max(4) * 2;
        } else {
            hi = initial_blocks;
        }
    }

    for _ in 0..6 {
        if lo >= hi {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        candidate = prompts::build_cold_prefill_prompt(seed, salt, run_nonce, mid);
        let Ok(cnt) = client
            .count_tokens(model, &[json!({"role": "user", "content": &candidate.text})])
            .await
        else {
            break;
        };
        let err = cnt.abs_diff(effective_target);
        if err < best_err {
            best_err = err;
            best_blocks = mid;
            best_count = cnt;
        }
        if err <= 2 {
            return (candidate, Some(cnt));
        }
        if cnt < effective_target {
            lo = mid + 1;
        } else {
            hi = mid.saturating_sub(1);
        }
    }

    let mut prompt = prompts::build_cold_prefill_prompt(seed, salt, run_nonce, best_blocks);

    if best_count > 0 && best_count + 2 < effective_target && effective_target - best_count <= 32 {
        let gap = effective_target - best_count;
        let pad: String = (0..gap)
            .map(|i| format!(" w{}", (seed ^ salt).wrapping_add(i as u64) % 997))
            .collect();
        prompt.text.insert_str(
            prompt.text.rfind("\n\nRecall").unwrap_or(prompt.text.len()),
            &pad,
        );
        if let Ok(cnt) = client
            .count_tokens(model, &[json!({"role": "user", "content": &prompt.text})])
            .await
        {
            best_count = cnt;
        }
    }

    (prompt, (best_count > 0).then_some(best_count))
}
