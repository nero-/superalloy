//! Pure-Rust OpenAI tool-call JSON-schema validation suite + optional `--tool-eval-bin` hook.
//! Zero Python dependency, zero venv creation.

use std::path::Path;
use std::process::Stdio;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{Value, json};
use tokio::process::Command;
use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::cli::EvalOptions;
use crate::client::{ChatRequest, ForgeClient};
use crate::models::{
    ModelInfo, ObservedToolCall, ToolEvalCategoryScore, ToolEvalNotPassed, ToolEvalResult,
};
use crate::suites::SuiteEvent;

#[derive(Clone, Debug)]
struct ToolScenario {
    id: &'static str,
    category: &'static str,
    prompt: &'static str,
    tools: Value,
    expected_tool: Option<&'static str>,
    required_keys: &'static [&'static str],
    enum_checks: &'static [(&'static str, &'static [&'static str])],
    type_checks: &'static [(&'static str, &'static str)],
    hardmode: bool,
}

fn builtin_scenarios(include_hardmode: bool) -> Vec<ToolScenario> {
    let mut list = vec![
        ToolScenario {
            id: "TC-01",
            category: "single_call",
            prompt: "Call get_foundry_telemetry for Kiln-Alpha in celsius.",
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "get_foundry_telemetry",
                    "description": "Read furnace temperature and quench pressure.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "site": { "type": "string" },
                            "unit": { "type": "string", "enum": ["celsius", "kelvin"] }
                        },
                        "required": ["site", "unit"]
                    }
                }
            }]),
            expected_tool: Some("get_foundry_telemetry"),
            required_keys: &["site", "unit"],
            enum_checks: &[("unit", &["celsius", "kelvin"])],
            type_checks: &[("site", "string"), ("unit", "string")],
            hardmode: false,
        },
        ToolScenario {
            id: "TC-02",
            category: "numeric_schema",
            prompt: "Schedule a quench cycle on alloy Inconel-718 at 1050 degrees for 45 minutes using schedule_heat_treat.",
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "schedule_heat_treat",
                    "description": "Schedule a controlled furnace heat-treatment cycle.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "alloy": { "type": "string" },
                            "temperature_c": { "type": "number" },
                            "duration_min": { "type": "integer" }
                        },
                        "required": ["alloy", "temperature_c", "duration_min"]
                    }
                }
            }]),
            expected_tool: Some("schedule_heat_treat"),
            required_keys: &["alloy", "temperature_c", "duration_min"],
            enum_checks: &[],
            type_checks: &[
                ("alloy", "string"),
                ("temperature_c", "number"),
                ("duration_min", "integer"),
            ],
            hardmode: false,
        },
        ToolScenario {
            id: "TC-03",
            category: "tool_selection",
            prompt: "Verify the Ed25519 signature of ingot file qwen4_35b_mxfp4.safetensors using the appropriate tool.",
            tools: json!([
                {
                    "type": "function",
                    "function": {
                        "name": "verify_ingot_signature",
                        "description": "Verify cryptographic signature of an ingot safetensors file.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": { "type": "string" },
                                "strict": { "type": "boolean" }
                            },
                            "required": ["path"]
                        }
                    }
                },
                {
                    "type": "function",
                    "function": {
                        "name": "purge_temper_cache",
                        "description": "Delete cached KV prefixes from NVMe.",
                        "parameters": {
                            "type": "object",
                            "properties": { "tier": { "type": "string" } },
                            "required": ["tier"]
                        }
                    }
                }
            ]),
            expected_tool: Some("verify_ingot_signature"),
            required_keys: &["path"],
            enum_checks: &[],
            type_checks: &[("path", "string")],
            hardmode: false,
        },
        ToolScenario {
            id: "TC-04",
            category: "abstention",
            prompt: "What is the atomic number of Nickel? Answer directly in plain text without calling any tool.",
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "purge_temper_cache",
                    "description": "Delete cached KV prefixes from NVMe.",
                    "parameters": {
                        "type": "object",
                        "properties": { "tier": { "type": "string" } },
                        "required": ["tier"]
                    }
                }
            }]),
            expected_tool: None,
            required_keys: &[],
            enum_checks: &[],
            type_checks: &[],
            hardmode: false,
        },
        ToolScenario {
            id: "TC-05",
            category: "nested_schema",
            prompt: "Launch a TP4 lattice job named studio-eval with ranks [0,1,2,3] and memory_limit_gib 224 using launch_lattice_job.",
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "launch_lattice_job",
                    "description": "Launch a multi-Mac lattice inference deployment.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "ranks": { "type": "array", "items": { "type": "integer" } },
                            "resources": {
                                "type": "object",
                                "properties": {
                                    "memory_limit_gib": { "type": "integer" }
                                },
                                "required": ["memory_limit_gib"]
                            }
                        },
                        "required": ["name", "ranks", "resources"]
                    }
                }
            }]),
            expected_tool: Some("launch_lattice_job"),
            required_keys: &["name", "ranks", "resources"],
            enum_checks: &[],
            type_checks: &[("name", "string"), ("ranks", "array"), ("resources", "object")],
            hardmode: true,
        },
        ToolScenario {
            id: "TC-06",
            category: "enum_strict",
            prompt: "Configure DUO steering profile warmind with strength 1.5 and mode additive using configure_duo_steering.",
            tools: json!([{
                "type": "function",
                "function": {
                    "name": "configure_duo_steering",
                    "description": "Configure runtime DUO steering parameters.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "profile": { "type": "string", "enum": ["jmni-cortex", "warmind"] },
                            "strength": { "type": "number" },
                            "mode": { "type": "string", "enum": ["additive", "disabled"] }
                        },
                        "required": ["profile", "strength", "mode"]
                    }
                }
            }]),
            expected_tool: Some("configure_duo_steering"),
            required_keys: &["profile", "strength", "mode"],
            enum_checks: &[
                ("profile", &["jmni-cortex", "warmind"]),
                ("mode", &["additive", "disabled"]),
            ],
            type_checks: &[
                ("profile", "string"),
                ("strength", "number"),
                ("mode", "string"),
            ],
            hardmode: true,
        },
    ];

    if !include_hardmode {
        list.retain(|s| !s.hardmode);
    }
    list
}

/// Validates an observed OpenAI tool call against a scenario's JSON-schema constraints.
pub fn validate_tool_call_schema(
    expected_tool: Option<&str>,
    required_keys: &[&str],
    enum_checks: &[(&str, &[&str])],
    type_checks: &[(&str, &str)],
    calls: &[ObservedToolCall],
) -> Result<(), String> {
    let Some(exp_name) = expected_tool else {
        return if calls.is_empty() {
            Ok(())
        } else {
            Err(format!(
                "expected no tool call, got {}",
                calls[0].name
            ))
        };
    };

    let Some(call) = calls.iter().find(|c| c.name == exp_name) else {
        let got: Vec<&str> = calls.iter().map(|c| c.name.as_str()).collect();
        return Err(format!("expected tool `{exp_name}`, got {got:?}"));
    };

    let parsed: Value = serde_json::from_str(&call.arguments)
        .map_err(|e| format!("tool arguments not valid JSON: {e}"))?;
    let Some(obj) = parsed.as_object() else {
        return Err("tool arguments root is not a JSON object".into());
    };

    for &req in required_keys {
        if !obj.contains_key(req) || obj[req].is_null() {
            return Err(format!("missing required key `{req}`"));
        }
    }

    for &(key, expected_type) in type_checks {
        if let Some(val) = obj.get(key) {
            let ok = match expected_type {
                "string" => val.is_string(),
                "number" => val.is_number(),
                "integer" => val.as_i64().is_some() || val.as_u64().is_some(),
                "boolean" => val.is_boolean(),
                "array" => val.is_array(),
                "object" => val.is_object(),
                _ => true,
            };
            if !ok {
                return Err(format!(
                    "key `{key}` failed type check (expected {expected_type}, got {val})"
                ));
            }
        }
    }

    for &(key, allowed) in enum_checks {
        if let Some(val) = obj.get(key) {
            let s = val.as_str().unwrap_or("");
            if !allowed.contains(&s) {
                return Err(format!(
                    "key `{key}` value `{s}` not in allowed enum {allowed:?}"
                ));
            }
        }
    }

    Ok(())
}

/// Runs either an explicitly configured `--tool-eval-bin` external binary OR the built-in
/// pure-Rust OpenAI tool-call JSON-schema validator against `forge`.
#[allow(clippy::too_many_arguments)]
pub async fn run_tool_eval_suite(
    client: &ForgeClient,
    model: &ModelInfo,
    api_key: Option<&str>,
    seed: u64,
    eval_opts: &EvalOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> ToolEvalResult {
    if let Some(ref bin_path) = eval_opts.tool_eval_bin {
        return run_external_tool_eval_bin(
            bin_path,
            client.base_url(),
            model,
            api_key,
            seed,
            eval_opts,
            cancel,
            emit,
        )
        .await;
    }

    let wall_start = Instant::now();
    let scenarios = builtin_scenarios(eval_opts.tool_eval_hardmode);
    let total = scenarios.len();
    emit(SuiteEvent::Status(format!(
        "Tool-Eval (built-in Rust JSON-schema validator): running {total} scenarios @ P{}...",
        eval_opts.tool_eval_parallel
    )));

    let sem = Arc::new(Semaphore::new(eval_opts.tool_eval_parallel.max(1)));
    let mut handles = Vec::with_capacity(total);

    for (idx, sc) in scenarios.into_iter().enumerate() {
        let permit_sem = Arc::clone(&sem);
        let c = client.clone();
        let model_id = model.id.clone();
        let tok = cancel.clone();
        let temp = eval_opts.tool_eval_temperature;

        handles.push(tokio::spawn(async move {
            let Ok(_permit) = permit_sem.acquire_owned().await else {
                return (sc, false, "semaphore closed".to_string(), 0.0, 0u64);
            };
            if tok.is_cancelled() {
                return (sc, false, "cancelled".to_string(), 0.0, 0u64);
            }
            let mut req = ChatRequest::simple(&model_id, sc.prompt, 256);
            req.stream = false;
            req.temperature = Some(temp);
            req.seed = Some(seed.wrapping_add(idx as u64));
            req.tools = sc.tools.as_array().cloned();
            let obs = c.chat_completions(&req, Some(&tok)).await;
            let tokens = obs.completion_tokens.unwrap_or(0) + obs.prompt_tokens.unwrap_or(0);
            if !obs.ok {
                return (
                    sc,
                    false,
                    obs.error.unwrap_or_else(|| format!("HTTP {}", obs.http_status)),
                    obs.total_ms,
                    tokens,
                );
            }
            match validate_tool_call_schema(
                sc.expected_tool,
                sc.required_keys,
                sc.enum_checks,
                sc.type_checks,
                &obs.tool_calls,
            ) {
                Ok(()) => (sc, true, "schema valid".into(), obs.total_ms, tokens),
                Err(reason) => (sc, false, reason, obs.total_ms, tokens),
            }
        }));
    }

    let mut pass_count = 0usize;
    let mut fail_count = 0usize;
    let mut total_tokens = 0u64;
    let mut turn_ms = Vec::new();
    let mut not_passed = Vec::new();
    let mut cat_map: std::collections::BTreeMap<String, ToolEvalCategoryScore> =
        std::collections::BTreeMap::new();

    for h in handles {
        let Ok((sc, ok, detail, ms, toks)) = h.await else {
            fail_count += 1;
            continue;
        };
        total_tokens += toks;
        turn_ms.push(ms);
        let cat = cat_map
            .entry(sc.category.to_string())
            .or_insert_with(|| ToolEvalCategoryScore {
                category: sc.category.to_string(),
                label: sc.category.to_string(),
                ..Default::default()
            });
        cat.max += 100;
        if ok {
            pass_count += 1;
            cat.earned += 100;
            cat.pass_count += 1;
        } else {
            fail_count += 1;
            cat.fail_count += 1;
            not_passed.push(ToolEvalNotPassed {
                scenario_id: sc.id.to_string(),
                status: "fail".into(),
                points: 0,
                summary: detail,
                failure_kind: Some("schema_mismatch".into()),
                safety_violation: false,
            });
        }
    }

    for cat in cat_map.values_mut() {
        cat.percent = if cat.max > 0 {
            (cat.earned as f64 / cat.max as f64) * 100.0
        } else {
            0.0
        };
    }

    let graded = pass_count + fail_count;
    let score_pct = if graded > 0 {
        (pass_count as f64 / graded as f64) * 100.0
    } else {
        0.0
    };
    let rating = if score_pct >= 90.0 {
        "A"
    } else if score_pct >= 75.0 {
        "B"
    } else if score_pct >= 50.0 {
        "C"
    } else {
        "D"
    };
    let median_ms = {
        let s = crate::stats::summarize(&turn_ms);
        (s.count > 0).then_some(s.p50)
    };

    let result = ToolEvalResult {
        ok: fail_count == 0,
        status: if fail_count == 0 {
            "passed".into()
        } else {
            "completed_with_failures".into()
        },
        error: None,
        final_score: Some(score_pct),
        rating: Some(rating.into()),
        total_points: Some((pass_count * 100) as u64),
        max_points: Some((graded * 100) as u64),
        scenarios_total: total,
        pass_count,
        partial_count: 0,
        fail_count,
        graded_count: graded,
        pass_rate_pct: Some(score_pct),
        completion_rate_pct: Some(100.0),
        median_turn_ms: median_ms,
        total_tokens: Some(total_tokens),
        wall_s: wall_start.elapsed().as_secs_f64(),
        runner_mode: "builtin-schema-validator".into(),
        hardmode: eval_opts.tool_eval_hardmode,
        parallel: eval_opts.tool_eval_parallel,
        report_path: None,
        safety_warnings: Vec::new(),
        categories: cat_map.into_values().collect(),
        capabilities: Vec::new(),
        not_passed,
    };
    emit(SuiteEvent::ToolEvalFinished(Box::new(result.clone())));
    result
}

#[allow(clippy::too_many_arguments)]
async fn run_external_tool_eval_bin(
    bin_path: &Path,
    base_url: &str,
    model: &ModelInfo,
    api_key: Option<&str>,
    seed: u64,
    eval_opts: &EvalOptions,
    cancel: &CancellationToken,
    emit: &(dyn Fn(SuiteEvent) + Send + Sync),
) -> ToolEvalResult {
    let start = Instant::now();
    emit(SuiteEvent::Status(format!(
        "Tool-Eval: launching external binary {}...",
        bin_path.display()
    )));

    let mut cmd = Command::new(bin_path);
    cmd.args([
        "--model",
        &model.id,
        "--base-url",
        base_url,
        "--seed",
        &seed.to_string(),
        "--parallel",
        &eval_opts.tool_eval_parallel.to_string(),
        "--max-turns",
        &eval_opts.tool_eval_max_turns.to_string(),
        "--timeout",
        &eval_opts.tool_eval_timeout.to_string(),
        "--temperature",
        &format!("{}", eval_opts.tool_eval_temperature),
    ]);
    if let Some(key) = api_key {
        cmd.args(["--api-key", key]);
    }
    if let Some(ref extra) = eval_opts.tool_eval_args {
        for tok in extra.split_whitespace() {
            cmd.arg(tok);
        }
    }
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

    let out = tokio::select! {
        _ = cancel.cancelled() => {
            let res = ToolEvalResult {
                ok: false,
                status: "cancelled".into(),
                error: Some("cancelled".into()),
                wall_s: start.elapsed().as_secs_f64(),
                runner_mode: "external-bin".into(),
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                ..Default::default()
            };
            emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
            return res;
        }
        r = cmd.output() => r,
    };

    let res = match out {
        Ok(o) if o.status.success() => {
            let stdout = String::from_utf8_lossy(&o.stdout);
            let parsed = serde_json::from_str::<Value>(stdout.trim()).ok();
            let score = parsed.as_ref().and_then(|v| v["final_score"].as_f64());
            ToolEvalResult {
                ok: true,
                status: "passed".into(),
                final_score: score,
                wall_s: start.elapsed().as_secs_f64(),
                runner_mode: "external-bin".into(),
                hardmode: eval_opts.tool_eval_hardmode,
                parallel: eval_opts.tool_eval_parallel,
                ..Default::default()
            }
        }
        Ok(o) => ToolEvalResult {
            ok: false,
            status: "failed".into(),
            error: Some(format!(
                "external tool-eval exited {}: {}",
                o.status,
                String::from_utf8_lossy(&o.stderr).trim()
            )),
            wall_s: start.elapsed().as_secs_f64(),
            runner_mode: "external-bin".into(),
            hardmode: eval_opts.tool_eval_hardmode,
            parallel: eval_opts.tool_eval_parallel,
            ..Default::default()
        },
        Err(e) => ToolEvalResult {
            ok: false,
            status: "failed".into(),
            error: Some(format!("failed launching {}: {e}", bin_path.display())),
            wall_s: start.elapsed().as_secs_f64(),
            runner_mode: "external-bin".into(),
            hardmode: eval_opts.tool_eval_hardmode,
            parallel: eval_opts.tool_eval_parallel,
            ..Default::default()
        },
    };
    emit(SuiteEvent::ToolEvalFinished(Box::new(res.clone())));
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_openai_tool_call_json_schema_constraints() {
        let valid = vec![ObservedToolCall {
            name: "get_foundry_telemetry".into(),
            arguments: r#"{"site":"Kiln-Alpha","unit":"celsius"}"#.into(),
        }];
        assert!(validate_tool_call_schema(
            Some("get_foundry_telemetry"),
            &["site", "unit"],
            &[("unit", &["celsius", "kelvin"])],
            &[("site", "string"), ("unit", "string")],
            &valid
        )
        .is_ok());

        let bad_enum = vec![ObservedToolCall {
            name: "get_foundry_telemetry".into(),
            arguments: r#"{"site":"Kiln-Alpha","unit":"fahrenheit"}"#.into(),
        }];
        assert!(validate_tool_call_schema(
            Some("get_foundry_telemetry"),
            &["site", "unit"],
            &[("unit", &["celsius", "kelvin"])],
            &[("site", "string"), ("unit", "string")],
            &bad_enum
        )
        .is_err());

        assert!(validate_tool_call_schema(None, &[], &[], &[], &[]).is_ok());
        assert!(validate_tool_call_schema(None, &[], &[], &[], &valid).is_err());
    }
}
