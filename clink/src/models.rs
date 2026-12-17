use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::cli::RunConfig;

pub const REPORT_SCHEMA_VERSION: u32 = 1;
pub const TOOL_NAME: &str = "clink";
pub const CORPUS_VERSION: &str = "clink-corpus-v1";

/// `forge` `GET /metrics` (Prometheus exposition 0.0.4 or JSON fallback) point-in-time snapshot.
/// Accepts both `superalloy_*` and legacy `helios_*` metric names.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ForgeMetrics {
    pub prefill_tokens: u64,
    pub generated_tokens: u64,
    pub draft_steps: u64,
    pub verify_steps: u64,
    pub speculative_drafted_tokens: u64,
    pub speculative_accepted_tokens: u64,
    pub speculative_steps: u64,
    pub verification_rounds: u64,
    pub draft_rounds: u64,
    pub active: u64,
    pub pending: u64,
    pub completed: u64,
    pub reasoning_budget_cuts: u64,
    pub failed: u64,
    pub replay_gpu_ns: u64,
    pub replay_readiness_wait_ns: u64,
    pub replay_readiness_samples: u64,
    pub reused_tokens: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub cached_pages: u64,
    pub free_pages: u64,
    pub total_pages: u64,
    pub kv_pages_used: u64,
    pub kv_used_bytes: u64,
    pub page_tokens: u64,
    pub temper_restores: u64,
    pub temper_spills: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    pub host_memory_records: u64,
    pub host_disk_records: u64,
    pub host_bytes_out: u64,
    pub host_bytes_in: u64,
    pub decode_weight_bytes: u64,
    pub residency_allocated_bytes: u64,
    pub constrained_max_inflight: u64,
    pub executor_poisoned: bool,
    pub learned_drafter: bool,
    pub scheduler_executions_total: u64,
}

/// Delta computed between two `forge` metric snapshots (after - before).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ForgeMetricsDelta {
    pub wall_s: f64,
    pub prefill_tokens: u64,
    pub generated_tokens: u64,
    pub draft_steps: u64,
    pub verify_steps: u64,
    pub speculative_drafted_tokens: u64,
    pub speculative_accepted_tokens: u64,
    pub speculative_steps: u64,
    pub verification_rounds: u64,
    pub draft_rounds: u64,
    pub completed: u64,
    pub reasoning_budget_cuts: u64,
    pub failed: u64,
    pub replay_gpu_ns: u64,
    pub reused_tokens: u64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub temper_restores: u64,
    pub temper_spills: u64,
    pub host_hits: u64,
    pub host_reused_tokens: u64,
    pub decode_weight_bytes: u64,
    pub constrained_max_inflight: u64,
    pub learned_drafter: bool,

    // Derived rates independent of vs with speculation (DFlash2 / MTP)
    pub verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    /// Speculative acceptance length `alpha` (`delta_accepted_tokens / delta_steps`).
    pub speculative_alpha: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub gpu_utilization_ratio: Option<f64>,
}

impl ForgeMetricsDelta {
    pub fn between(before: &ForgeMetrics, after: &ForgeMetrics, wall_s: f64) -> Self {
        let speculative_steps = after
            .speculative_steps
            .saturating_sub(before.speculative_steps);
        let raw_verify_steps = after.verify_steps.saturating_sub(before.verify_steps);
        let sched_steps = after
            .scheduler_executions_total
            .saturating_sub(before.scheduler_executions_total);
        let verify_steps = if raw_verify_steps > 0 {
            raw_verify_steps
        } else if speculative_steps > 0 {
            speculative_steps
        } else {
            sched_steps
        };

        let draft_steps = after.draft_steps.saturating_sub(before.draft_steps);
        let generated_tokens = after
            .generated_tokens
            .saturating_sub(before.generated_tokens);
        let speculative_drafted_tokens = after
            .speculative_drafted_tokens
            .saturating_sub(before.speculative_drafted_tokens);
        let speculative_accepted_tokens = after
            .speculative_accepted_tokens
            .saturating_sub(before.speculative_accepted_tokens);
        let replay_gpu_ns = after.replay_gpu_ns.saturating_sub(before.replay_gpu_ns);
        let decode_weight_bytes = after.decode_weight_bytes.max(before.decode_weight_bytes);

        let verify_steps_per_sec =
            (wall_s > 0.0 && verify_steps > 0).then_some(verify_steps as f64 / wall_s);
        let draft_steps_per_sec =
            (wall_s > 0.0 && draft_steps > 0).then_some(draft_steps as f64 / wall_s);
        let speculative_acceptance_rate = (speculative_drafted_tokens > 0)
            .then_some(speculative_accepted_tokens as f64 / speculative_drafted_tokens as f64);

        let tokens_per_verify_step =
            (verify_steps > 0 && generated_tokens > 0).then_some(generated_tokens as f64 / verify_steps as f64);

        // Speculative acceptance length alpha = accepted_tokens / steps (fallback to tokens_per_verify_step).
        let effective_spec_steps = if speculative_steps > 0 {
            speculative_steps
        } else {
            raw_verify_steps
        };
        let speculative_alpha = if effective_spec_steps > 0 && speculative_accepted_tokens > 0 {
            Some(speculative_accepted_tokens as f64 / effective_spec_steps as f64)
        } else {
            tokens_per_verify_step
        };

        let effective_weight_bandwidth_gb_s = match (verify_steps_per_sec, decode_weight_bytes) {
            (Some(sps), b) if b > 0 => Some((sps * b as f64) / 1e9),
            _ => None,
        };
        let gpu_utilization_ratio = (wall_s > 0.0 && replay_gpu_ns > 0)
            .then_some((replay_gpu_ns as f64 / 1e9) / wall_s);

        Self {
            wall_s,
            prefill_tokens: after.prefill_tokens.saturating_sub(before.prefill_tokens),
            generated_tokens,
            draft_steps,
            verify_steps,
            speculative_drafted_tokens,
            speculative_accepted_tokens,
            speculative_steps,
            verification_rounds: after
                .verification_rounds
                .saturating_sub(before.verification_rounds),
            draft_rounds: after.draft_rounds.saturating_sub(before.draft_rounds),
            completed: after.completed.saturating_sub(before.completed),
            reasoning_budget_cuts: after
                .reasoning_budget_cuts
                .saturating_sub(before.reasoning_budget_cuts),
            failed: after.failed.saturating_sub(before.failed),
            replay_gpu_ns,
            reused_tokens: after.reused_tokens.saturating_sub(before.reused_tokens),
            prefix_hits: after.prefix_hits.saturating_sub(before.prefix_hits),
            prefix_misses: after.prefix_misses.saturating_sub(before.prefix_misses),
            temper_restores: after.temper_restores.saturating_sub(before.temper_restores),
            temper_spills: after.temper_spills.saturating_sub(before.temper_spills),
            host_hits: after.host_hits.saturating_sub(before.host_hits),
            host_reused_tokens: after
                .host_reused_tokens
                .saturating_sub(before.host_reused_tokens),
            decode_weight_bytes,
            constrained_max_inflight: after
                .constrained_max_inflight
                .max(before.constrained_max_inflight),
            learned_drafter: after.learned_drafter || before.learned_drafter,
            verify_steps_per_sec,
            draft_steps_per_sec,
            speculative_acceptance_rate,
            speculative_alpha,
            tokens_per_verify_step,
            effective_weight_bandwidth_gb_s,
            gpu_utilization_ratio,
        }
    }
}

/// Server model metadata from `/v1/models`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelInfo {
    pub id: String,
    pub root: Option<String>,
    pub max_model_len: Option<usize>,
    pub allow_logprobs: bool,
    pub max_top_logprobs: Option<usize>,
    pub max_concurrency: Option<usize>,
    pub prefill_chunk_size: Option<usize>,
    pub default_max_tokens: Option<usize>,
    pub thinking_token_budget: Option<u32>,
    pub input_modalities: Vec<String>,
    pub vocab_size: Option<usize>,
    pub default_temperature: Option<f64>,
    pub temperature_range: Option<(f64, f64)>,
    pub has_sampling_ranges: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectiveTemperature {
    pub requested: Option<f64>,
    pub effective: Option<f64>,
    pub fixed_default: bool,
    pub clamped: bool,
    pub allowed_range: Option<(f64, f64)>,
}

fn fmt_temp(v: f64) -> String {
    let s = format!("{v:.2}");
    let trimmed = s.trim_end_matches('0');
    if trimmed.ends_with('.') {
        format!("{trimmed}0")
    } else {
        trimmed.to_string()
    }
}

impl EffectiveTemperature {
    pub fn header_label(&self) -> String {
        match (self.requested, self.effective) {
            (Some(req), Some(eff)) if self.clamped && self.fixed_default => format!(
                "T={} (clamped to core default; requested {})",
                fmt_temp(eff),
                fmt_temp(req)
            ),
            (Some(req), Some(eff)) if self.clamped => {
                if let Some((lo, hi)) = self.allowed_range {
                    format!(
                        "T={} (clamped to {}..{}; requested {})",
                        fmt_temp(eff),
                        fmt_temp(lo),
                        fmt_temp(hi),
                        fmt_temp(req)
                    )
                } else {
                    format!("T={} (clamped; requested {})", fmt_temp(eff), fmt_temp(req))
                }
            }
            (None, Some(eff)) if self.fixed_default => {
                format!("T={} (core default, fixed)", fmt_temp(eff))
            }
            (None, Some(eff)) => format!("T={} (core default)", fmt_temp(eff)),
            (None, None) => "T=core default".into(),
            (Some(req), _) => format!("T={}", fmt_temp(req)),
        }
    }

    pub fn discord_label(&self) -> Option<String> {
        match (self.requested, self.effective) {
            (_, Some(eff)) if self.clamped => Some(format!("T `{}` *(clamped)*", fmt_temp(eff))),
            (None, Some(eff)) if self.fixed_default => {
                Some(format!("T `{}` *(fixed)*", fmt_temp(eff)))
            }
            (None, Some(eff)) => Some(format!("T `{}`", fmt_temp(eff))),
            (Some(req), _) => Some(format!("T `{}`", fmt_temp(req))),
            (None, None) => None,
        }
    }

    pub fn discover_label(&self) -> Option<String> {
        match self.effective {
            Some(eff) if self.fixed_default => Some(format!("{}(fixed)", fmt_temp(eff))),
            Some(eff) => {
                if let Some((lo, hi)) = self.allowed_range {
                    Some(format!("{}({}..{})", fmt_temp(eff), fmt_temp(lo), fmt_temp(hi)))
                } else {
                    Some(fmt_temp(eff))
                }
            }
            None => None,
        }
    }
}

impl ModelInfo {
    pub fn supports_vision(&self) -> bool {
        self.input_modalities.iter().any(|m| m == "image")
    }

    pub fn resolve_temperature(&self, requested: Option<f64>) -> EffectiveTemperature {
        let (allowed_range, fixed_default) = if let Some((lo, hi)) = self.temperature_range {
            (Some((lo, hi)), (hi - lo).abs() < 1e-6)
        } else if self.has_sampling_ranges {
            match self.default_temperature {
                Some(d) => (Some((d, d)), true),
                None => (None, false),
            }
        } else {
            (None, false)
        };

        match requested {
            None => EffectiveTemperature {
                requested: None,
                effective: self.default_temperature,
                fixed_default,
                clamped: false,
                allowed_range,
            },
            Some(req) => {
                if let Some((lo, hi)) = allowed_range {
                    let eff = req.clamp(lo, hi);
                    EffectiveTemperature {
                        requested: Some(req),
                        effective: Some(eff),
                        fixed_default,
                        clamped: (eff - req).abs() > 1e-6,
                        allowed_range,
                    }
                } else {
                    EffectiveTemperature {
                        requested: Some(req),
                        effective: Some(req),
                        fixed_default: false,
                        clamped: false,
                        allowed_range: None,
                    }
                }
            }
        }
    }
}

/// How a `forge` endpoint was discovered.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscoverySource {
    Mdns,
    LocalProc,
    Lattice,
    Manual,
    PortProbe,
}

/// mDNS `_superalloy._tcp.local.` / `_ai-gateway._tcp.local.` advertisement record.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MdnsAdvertisement {
    pub service_type: String,
    pub instance_name: String,
    pub srv_target: String,
    pub addresses: Vec<String>,
    pub port: u16,
    pub product: Option<String>,
    pub path: String,
    pub tls: bool,
    pub auth_required: bool,
    pub protocols: Vec<String>,
    pub run_id: Option<String>,
}

/// Native Apple Silicon GPU + unified memory telemetry sample (local, remote SSH macOS, or `lattice`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuTelemetry {
    pub host: String,
    pub index: u32,
    pub uuid: String,
    pub name: String,
    /// Hardware model identifier (e.g. `Mac17,9`, `Apple10 NAX`).
    pub hardware_model: String,
    pub gpu_core_count: Option<u32>,
    pub perf_cpu_cores: Option<u32>,
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
    pub memory_wired_bytes: Option<u64>,
    pub memory_active_bytes: Option<u64>,
    pub memory_compressed_bytes: Option<u64>,
    pub gpu_in_use_bytes: Option<u64>,
    pub gpu_alloc_bytes: Option<u64>,
    pub recommended_working_set_bytes: Option<u64>,
    pub utilization_pct: Option<u32>,
    pub renderer_utilization_pct: Option<u32>,
    pub tiler_utilization_pct: Option<u32>,
    pub memory_utilization_pct: Option<u32>,
    pub supports_metal4: Option<bool>,
    pub supports_apple10_nax: Option<bool>,
    pub temperature_c: Option<u32>,
    pub clock_mhz: Option<u32>,
    pub max_clock_mhz: Option<u32>,
    pub power_watts: Option<f64>,
    pub throttle_reasons: Vec<String>,
    /// Whether this GPU is actively owned by the target `forge` instance / `lattice` rank.
    pub used_by_forge: bool,
    pub lattice_group: Option<String>,
    pub lattice_rank: Option<usize>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HostTopology {
    pub host: String,
    pub address: Option<String>,
    pub source: String,
    pub reachable: bool,
    pub error: Option<String>,
    pub gpus: Vec<GpuTelemetry>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ClusterTopology {
    /// `"apple-silicon"`, `"ssh-macos"`, `"lattice"`, or `"remote-http-only"`
    pub mode: String,
    pub cluster_name: Option<String>,
    pub group_name: Option<String>,
    pub group_id: Option<String>,
    pub hosts: Vec<HostTopology>,
}

impl ClusterTopology {
    pub fn active_forge_gpus(&self) -> Vec<&GpuTelemetry> {
        self.hosts
            .iter()
            .flat_map(|h| h.gpus.iter())
            .filter(|g| g.used_by_forge)
            .collect()
    }

    pub fn any_throttled(&self) -> bool {
        self.active_forge_gpus()
            .iter()
            .any(|g| !g.throttle_reasons.is_empty())
    }
}

/// Telemetry summary aggregated over the duration of a test run.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetrySummary {
    pub samples: usize,
    pub any_throttled: bool,
    pub throttle_events: Vec<String>,
    pub per_gpu: Vec<GpuRunAggregate>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuRunAggregate {
    pub host: String,
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub hardware_model: String,
    pub gpu_core_count: Option<u32>,
    pub used_by_forge: bool,
    pub avg_util_pct: Option<f64>,
    pub peak_util_pct: Option<u32>,
    pub peak_gpu_in_use_bytes: Option<u64>,
    pub peak_temp_c: Option<u32>,
    pub avg_power_w: Option<f64>,
    pub peak_power_w: Option<f64>,
    pub throttle_reasons_seen: Vec<String>,
}

/// Discovered `forge` server endpoint.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DiscoveredInstance {
    pub base_url: String,
    pub sources: Vec<DiscoverySource>,
    pub healthy: bool,
    pub auth_required: bool,
    pub local_pid: Option<u32>,
    pub local_cmdline: Option<String>,
    #[serde(default)]
    pub ssh_target: Option<String>,
    pub mdns: Option<MdnsAdvertisement>,
    pub model: Option<ModelInfo>,
    pub initial_metrics: Option<ForgeMetrics>,
    pub topology: ClusterTopology,
}

impl DiscoveredInstance {
    pub fn display_label(&self) -> String {
        let model_name = self
            .model
            .as_ref()
            .map(|m| m.id.as_str())
            .unwrap_or("<unknown model>");
        let tag = self
            .mdns
            .as_ref()
            .and_then(|m| m.run_id.as_deref())
            .map(|id| format!(" id:{}", &id[..id.len().min(8)]))
            .unwrap_or_default();
        format!("{} — {}{}", self.base_url, model_name, tag)
    }
}

/// Distribution summary with both classic summary stats and tail percentiles.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SummaryStats {
    pub count: usize,
    pub min: f64,
    pub mean: f64,
    pub stddev: f64,
    pub p50: f64,
    pub p75: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HygieneReport {
    pub replacement_char_count: usize,
    pub degenerate_repetition: bool,
    pub leaked_special_tokens: Vec<String>,
    pub empty_output: bool,
    pub notes: Vec<String>,
}

impl HygieneReport {
    pub fn is_clean(&self) -> bool {
        self.replacement_char_count == 0
            && !self.degenerate_repetition
            && self.leaked_special_tokens.is_empty()
            && !self.empty_output
    }
}

/// Host-level hardware & thermal readiness check (`clink hygiene`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct HostHygieneReport {
    pub clean: bool,
    pub status: String, // "CLEAN", "WARN", "NOISY"
    pub host: String,
    pub hardware_model: String,
    pub chip_name: String,
    pub gpu_core_count: Option<u32>,
    pub gpu_utilization_pct: Option<u32>,
    pub renderer_utilization_pct: Option<u32>,
    pub tiler_utilization_pct: Option<u32>,
    pub cpu_load_1m: Option<f64>,
    pub cpu_load_5m: Option<f64>,
    pub cpu_load_15m: Option<f64>,
    pub cpu_logical_cores: Option<u32>,
    pub memory_total_bytes: u64,
    pub memory_free_bytes: u64,
    pub memory_used_pct: Option<f64>,
    pub memory_wired_bytes: Option<u64>,
    pub memory_compressed_bytes: Option<u64>,
    pub thermal_throttled: bool,
    pub thermal_warnings: Vec<String>,
    pub warnings: Vec<String>,
    pub recommendations: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApiProtocol {
    Completions,
    ChatCompletions,
    AnthropicMessages,
    Responses,
}

impl ApiProtocol {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Completions => "/v1/completions",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::AnthropicMessages => "/v1/messages",
            Self::Responses => "/v1/responses",
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ObservedToolCall {
    pub name: String,
    pub arguments: String,
}

/// Per-request timing, token accounting, and hygiene output.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RequestObservation {
    pub protocol: Option<ApiProtocol>,
    pub streamed: bool,
    pub http_status: u16,
    pub ok: bool,
    pub error: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens_est: usize,
    pub answer_tokens_est: usize,
    pub ttft_ms: Option<f64>,
    pub ttfa_ms: Option<f64>,
    pub total_ms: f64,
    pub decode_tok_s: Option<f64>,
    pub answer_decode_tok_s: Option<f64>,
    pub peak_1s_tok_s: Option<f64>,
    pub answer_peak_1s_tok_s: Option<f64>,
    pub peak_3s_tok_s: Option<f64>,
    #[serde(skip)]
    pub token_instants: Vec<std::time::Instant>,
    #[serde(skip)]
    pub reasoning_instants: Vec<std::time::Instant>,
    #[serde(skip)]
    pub answer_instants: Vec<std::time::Instant>,
    pub itl_ms: Vec<f64>,
    pub itl_stats: Option<SummaryStats>,
    pub finish_reason: Option<String>,
    pub response_id: Option<String>,
    pub malformed_sse_chunks: usize,
    pub hygiene: HygieneReport,
    pub text_preview: String,
    pub full_text: String,
    pub reasoning_text: String,
    pub tool_calls_seen: usize,
    pub tool_calls: Vec<ObservedToolCall>,
    pub token_ids_seen: Vec<u64>,
    pub top_logprobs_sample: Vec<(String, f64)>,
}

/// One smoke check result.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmokeCheckResult {
    pub name: String,
    pub protocol: Option<ApiProtocol>,
    pub passed: bool,
    pub skipped: bool,
    pub soft_warning: bool,
    pub latency_ms: f64,
    pub detail: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SmokeSuiteResult {
    pub checks: Vec<SmokeCheckResult>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
}

/// One cold-prefill test point.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefillPointResult {
    pub label: String,
    pub category: String, // "power_of_2", "boundary", "random"
    pub target_tokens: usize,
    pub actual_prompt_tokens: Option<u64>,
    #[serde(default)]
    pub actual_prefilled_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub decode_steps_per_sec: Option<f64>,
    pub reused_tokens_delta: u64,
    pub host_reused_tokens_delta: u64,
    pub verified_cold: bool,
    pub needle_expected: String,
    pub needle_matched: bool,
    pub hygiene_clean: bool,
    pub ok: bool,
    pub error: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrefixCacheCheckResult {
    pub label: String,
    pub cold_ttft_ms: Option<f64>,
    pub warm_ttft_ms: Option<f64>,
    pub speedup_x: Option<f64>,
    pub warm_reused_tokens: u64,
    pub branch_turn_ok: bool,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepContextDecodePoint {
    pub context_tokens_target: usize,
    pub actual_prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    pub speculative_alpha: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub itl_stats: Option<SummaryStats>,
    pub ok: bool,
    pub error: Option<String>,
}

/// Retention ratios comparing deep-context decode throughput against the 8K reference rate.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepContextRetention {
    pub baseline_8k_tok_s: Option<f64>,
    pub decode_32k_tok_s: Option<f64>,
    pub decode_128k_tok_s: Option<f64>,
    pub retention_32k_vs_8k_pct: Option<f64>,
    pub retention_128k_vs_8k_pct: Option<f64>,
    /// True if measured 128K retention >= 90.0% of 8K rate (the `superalloy` long-context gate).
    pub gate_128k_pass: Option<bool>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct PrefillSuiteResult {
    pub points: Vec<PrefillPointResult>,
    pub prefix_cache_check: Option<PrefixCacheCheckResult>,
    pub deep_context_decode: Vec<DeepContextDecodePoint>,
    pub retention: Option<DeepContextRetention>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DecodeDomain {
    Prose,
    Stem,
    Business,
    Coding,
}

impl DecodeDomain {
    pub const ALL: [DecodeDomain; 4] = [
        DecodeDomain::Prose,
        DecodeDomain::Stem,
        DecodeDomain::Business,
        DecodeDomain::Coding,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            Self::Prose => "Prose",
            Self::Stem => "STEM",
            Self::Business => "Business",
            Self::Coding => "Coding",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeCellResult {
    pub domain: DecodeDomain,
    pub concurrency: usize,
    pub target_decode_tokens: usize,
    pub wall_s: f64,
    pub decode_window_s: f64,
    pub overlap_window_s: Option<f64>,
    pub requests_ok: usize,
    pub requests_failed: usize,
    pub early_stops: usize,
    pub total_completion_tokens: u64,
    pub total_reasoning_chunks: usize,
    pub total_answer_chunks: usize,
    pub answer_share_pct: Option<f64>,
    pub aggregate_tok_s: f64,
    pub overlap_agg_tok_s: Option<f64>,
    pub sustained_agg_tok_s: Option<f64>,
    pub peak_1s_agg_tok_s: Option<f64>,
    pub peak_3s_agg_tok_s: Option<f64>,
    pub answer_agg_tok_s: Option<f64>,
    pub answer_overlap_agg_tok_s: Option<f64>,
    pub answer_peak_1s_agg_tok_s: Option<f64>,
    pub peak_1s_req_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub ttfa_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub request_decode_tok_s: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    /// Speculative acceptance length `alpha` (`accepted_tokens / steps`).
    pub speculative_alpha: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub hygiene_issues: usize,
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
}

impl Default for DecodeCellResult {
    fn default() -> Self {
        Self {
            domain: DecodeDomain::Prose,
            concurrency: 1,
            target_decode_tokens: 0,
            wall_s: 0.0,
            decode_window_s: 0.0,
            overlap_window_s: None,
            requests_ok: 0,
            requests_failed: 0,
            early_stops: 0,
            total_completion_tokens: 0,
            total_reasoning_chunks: 0,
            total_answer_chunks: 0,
            answer_share_pct: None,
            aggregate_tok_s: 0.0,
            overlap_agg_tok_s: None,
            sustained_agg_tok_s: None,
            peak_1s_agg_tok_s: None,
            peak_3s_agg_tok_s: None,
            answer_agg_tok_s: None,
            answer_overlap_agg_tok_s: None,
            answer_peak_1s_agg_tok_s: None,
            peak_1s_req_tok_s: SummaryStats::default(),
            ttft_ms: SummaryStats::default(),
            ttfa_ms: SummaryStats::default(),
            itl_ms: SummaryStats::default(),
            request_decode_tok_s: SummaryStats::default(),
            verify_steps_per_sec: None,
            peak_1s_verify_steps_per_sec: None,
            draft_steps_per_sec: None,
            speculative_acceptance_rate: None,
            speculative_alpha: None,
            tokens_per_verify_step: None,
            effective_weight_bandwidth_gb_s: None,
            hygiene_issues: 0,
            error_samples: Vec::new(),
            metrics_delta: None,
        }
    }
}

impl DecodeCellResult {
    pub fn agg_for_mode(&self, mode: crate::cli::AggMode) -> f64 {
        match mode {
            crate::cli::AggMode::Overlap => self
                .overlap_agg_tok_s
                .or(self.sustained_agg_tok_s)
                .unwrap_or(self.aggregate_tok_s),
            crate::cli::AggMode::Sustained => {
                self.sustained_agg_tok_s.unwrap_or(self.aggregate_tok_s)
            }
        }
    }

    pub fn answer_agg_for_mode(&self, mode: crate::cli::AggMode) -> Option<f64> {
        match mode {
            crate::cli::AggMode::Overlap => self.answer_overlap_agg_tok_s.or(self.answer_agg_tok_s),
            crate::cli::AggMode::Sustained => self.answer_agg_tok_s,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeSuiteResult {
    pub cells: Vec<DecodeCellResult>,
}

/// One deterministic event in a replayable mixed-traffic JSONL trace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MixedTraceEvent {
    pub event_id: u64,
    pub session_id: String,
    pub turn_index: usize,
    pub arrival_offset_ms: u64,
    pub kind: String,
    pub protocol: ApiProtocol,
    pub max_tokens: usize,
    pub prompt_seed: u64,
    pub target_context_tokens: usize,
    pub messages: Vec<TraceMessage>,
    pub needle_expected: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TraceMessage {
    pub role: String,
    pub content: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MixedSuiteResult {
    pub concurrency: usize,
    pub trace_events_total: usize,
    pub trace_sha256: String,
    pub trace_path_used: Option<String>,
    pub wall_s: f64,
    pub requests_ok: usize,
    pub requests_failed: usize,
    pub http_429_5xx: usize,
    pub malformed_sse_chunks: usize,
    pub hygiene_issues: usize,
    pub needle_checks_total: usize,
    pub needle_checks_passed: usize,
    pub aggregate_tok_s: f64,
    pub peak_1s_agg_tok_s: Option<f64>,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub decode_tok_s: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    pub speculative_alpha: Option<f64>,
    pub peak_active: u64,
    pub peak_pending: u64,
    pub min_free_pages: Option<u64>,
    pub per_kind_itl_max_ms: BTreeMap<String, f64>,
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provenance {
    #[serde(default = "default_tool_name")]
    pub tool: String,
    pub schema_version: u32,
    #[serde(alias = "assay_version")]
    pub clink_version: String,
    pub corpus_version: String,
    #[serde(default)]
    pub run_nonce: u64,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub client_hostname: String,
    pub target_url: String,
    pub discovery_sources: Vec<DiscoverySource>,
    pub mdns_run_id: Option<String>,
    pub model: Option<ModelInfo>,
    pub topology: ClusterTopology,
    pub config: RunConfig,
    pub cancelled_early: bool,
}

fn default_tool_name() -> String {
    TOOL_NAME.to_string()
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LiveSnapshot {
    pub live_tok_s: f64,
    pub live_answer_tok_s: f64,
    pub live_prefill_tok_s: f64,
    pub live_steps_s: f64,
    pub live_spec_pct: Option<f64>,
    pub live_alpha: Option<f64>,
    pub active_requests: u64,
    pub server_active: u64,
    pub server_pending: u64,
    pub kv_used_pct: Option<f64>,
    pub cell_reasoning_tokens: u64,
    pub cell_answer_tokens: u64,
    pub cell_target_tokens: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TetrisSuiteResult {
    pub ok: bool,
    pub error: Option<String>,
    pub finish_reason: Option<String>,
    pub wall_s: f64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: u64,
    pub reasoning_chunks: usize,
    pub answer_chunks: usize,
    pub answer_share_pct: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub ttfa_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub peak_1s_tok_s: Option<f64>,
    pub peak_3s_tok_s: Option<f64>,
    pub answer_decode_tok_s: Option<f64>,
    pub answer_peak_1s_tok_s: Option<f64>,
    pub itl_ms: SummaryStats,
    pub verify_steps_per_sec: Option<f64>,
    pub peak_1s_verify_steps_per_sec: Option<f64>,
    pub draft_steps_per_sec: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    pub speculative_alpha: Option<f64>,
    pub tokens_per_verify_step: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub has_html_doc: bool,
    pub has_canvas_or_svg: bool,
    pub has_web_audio: bool,
    pub has_game_loop: bool,
    pub html_bytes: usize,
    pub saved_html_path: Option<String>,
    pub hygiene_clean: bool,
    pub preview_lines: Vec<String>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalSampleOutcome {
    pub run_index: usize,
    pub correct: bool,
    pub score_label: String,
    pub parsed_answer: String,
    pub detail: String,
    pub completion_tokens: u64,
    pub ttft_ms: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub finish_reason: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct EvalProfileResult {
    pub profile_id: String,
    pub label: String,
    pub prompt_sha256: String,
    pub prompt_chars: usize,
    pub prompt_tokens: Option<u64>,
    pub concurrency: usize,
    pub requested_runs: usize,
    pub completed_runs: usize,
    pub ok_runs: usize,
    pub failed_runs: usize,
    pub scout_ttft_ms: Option<f64>,
    pub scout_prefill_tok_s: Option<f64>,
    pub correct_count: usize,
    pub finished_count: usize,
    pub pass_rate_pct: f64,
    pub finished_pass_rate_pct: Option<f64>,
    pub wilson_ci_95: Option<(f64, f64)>,
    pub label_counts: BTreeMap<String, usize>,
    pub completion_tokens: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub decode_tok_s: SummaryStats,
    pub wall_s: f64,
    pub aggregate_tok_s: f64,
    pub verify_steps_per_sec: Option<f64>,
    pub speculative_alpha: Option<f64>,
    pub expected_summary: String,
    pub sample_runs: Vec<EvalSampleOutcome>,
    pub error_samples: Vec<String>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolEvalCategoryScore {
    pub category: String,
    pub label: String,
    pub earned: u64,
    pub max: u64,
    pub percent: f64,
    pub pass_count: usize,
    pub partial_count: usize,
    pub fail_count: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolEvalCapabilityScore {
    pub capability: String,
    pub label: String,
    pub earned: u64,
    pub max: u64,
    pub percent: f64,
    pub scenarios: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolEvalNotPassed {
    pub scenario_id: String,
    pub status: String,
    pub points: u64,
    pub summary: String,
    pub failure_kind: Option<String>,
    pub safety_violation: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolEvalResult {
    pub ok: bool,
    pub status: String,
    pub error: Option<String>,
    pub final_score: Option<f64>,
    pub rating: Option<String>,
    pub total_points: Option<u64>,
    pub max_points: Option<u64>,
    pub scenarios_total: usize,
    pub pass_count: usize,
    pub partial_count: usize,
    pub fail_count: usize,
    pub graded_count: usize,
    pub pass_rate_pct: Option<f64>,
    pub completion_rate_pct: Option<f64>,
    pub median_turn_ms: Option<f64>,
    pub total_tokens: Option<u64>,
    pub wall_s: f64,
    pub runner_mode: String, // "builtin-schema-validator" or "external-bin"
    pub hardmode: bool,
    pub parallel: usize,
    pub report_path: Option<String>,
    pub safety_warnings: Vec<String>,
    pub categories: Vec<ToolEvalCategoryScore>,
    pub capabilities: Vec<ToolEvalCapabilityScore>,
    pub not_passed: Vec<ToolEvalNotPassed>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeedBenchCategoryCell {
    pub category: String,
    pub prompts_total: usize,
    pub prompts_ok: usize,
    pub prompts_failed: usize,
    pub turns_completed: usize,
    pub concurrency: usize,
    pub wall_s: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub aggregate_tok_s: f64,
    pub prefill_tok_s: Option<f64>,
    pub request_decode_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    /// Mean speculative acceptance length `alpha` (`accepted_tokens / steps`).
    pub mean_acceptance_len: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
    pub error_samples: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeedBenchThroughputCell {
    pub isl_label: String,
    pub isl_target_tokens: usize,
    pub entropy_tier: String,
    pub concurrency: usize,
    pub prompts_total: usize,
    pub prompts_ok: usize,
    pub prompts_failed: usize,
    pub wall_s: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub aggregate_tok_s: f64,
    pub sustained_agg_tok_s: f64,
    pub request_decode_tok_s: SummaryStats,
    pub ttft_ms: SummaryStats,
    pub itl_ms: SummaryStats,
    pub mean_acceptance_len: Option<f64>,
    pub speculative_acceptance_rate: Option<f64>,
    pub verify_steps_per_sec: Option<f64>,
    pub effective_weight_bandwidth_gb_s: Option<f64>,
    pub metrics_delta: Option<ForgeMetricsDelta>,
    pub error_samples: Vec<String>,
}

impl SpeedBenchThroughputCell {
    pub fn agg_for_mode(&self, mode: crate::cli::AggMode) -> f64 {
        match mode {
            crate::cli::AggMode::Overlap => self.aggregate_tok_s,
            crate::cli::AggMode::Sustained => {
                if self.sustained_agg_tok_s > 0.0 {
                    self.sustained_agg_tok_s
                } else {
                    self.aggregate_tok_s
                }
            }
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeedBenchResult {
    pub ok: bool,
    pub error: Option<String>,
    pub dataset_source: String,
    pub learned_drafter: bool,
    pub max_tokens_per_turn: usize,
    pub per_category_cap: Option<usize>,
    pub skipped_isls: Vec<String>,
    pub wall_s: f64,
    pub macro_acceptance_len: Option<f64>,
    pub macro_spec_acceptance_rate: Option<f64>,
    pub macro_decode_tok_s: Option<f64>,
    pub c1_decode_tok_s: Option<f64>,
    pub c4_decode_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub qualitative: Vec<SpeedBenchCategoryCell>,
    pub throughput: Vec<SpeedBenchThroughputCell>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClinkReport {
    #[serde(default = "default_tool_name")]
    pub tool: String,
    pub provenance: Provenance,
    pub warmup_ms: Option<f64>,
    #[serde(default)]
    pub host_hygiene: Option<HostHygieneReport>,
    pub smoke: Option<SmokeSuiteResult>,
    pub prefill: Option<PrefillSuiteResult>,
    pub decode: Option<DecodeSuiteResult>,
    pub mixed: Option<MixedSuiteResult>,
    #[serde(default)]
    pub tetris: Option<TetrisSuiteResult>,
    #[serde(default)]
    pub evals: Vec<EvalProfileResult>,
    #[serde(default)]
    pub tool_eval: Option<ToolEvalResult>,
    #[serde(default)]
    pub speed_bench: Option<SpeedBenchResult>,
    pub telemetry: TelemetrySummary,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_speculative_alpha_from_metrics_delta() {
        let before = ForgeMetrics {
            prefill_tokens: 1000,
            generated_tokens: 500,
            speculative_drafted_tokens: 200,
            speculative_accepted_tokens: 150,
            speculative_steps: 100,
            ..Default::default()
        };
        let after = ForgeMetrics {
            prefill_tokens: 3048,
            generated_tokens: 900,
            speculative_drafted_tokens: 500,
            speculative_accepted_tokens: 450,
            speculative_steps: 200,
            ..Default::default()
        };
        let delta = ForgeMetricsDelta::between(&before, &after, 2.0);
        assert_eq!(delta.prefill_tokens, 2048);
        assert_eq!(delta.generated_tokens, 400);
        assert_eq!(delta.speculative_steps, 100);
        assert_eq!(delta.speculative_accepted_tokens, 300);
        assert_eq!(delta.speculative_drafted_tokens, 300);
        assert!((delta.speculative_alpha.unwrap() - 3.0).abs() < 1e-6);
        assert!((delta.speculative_acceptance_rate.unwrap() - 1.0).abs() < 1e-6);
        assert!((delta.verify_steps_per_sec.unwrap() - 50.0).abs() < 1e-6);
    }

    #[test]
    fn resolves_fixed_forge_sampling_temperature_and_clamping() {
        let model = ModelInfo {
            id: "Qwen4-35B-A3B".into(),
            default_temperature: Some(1.0),
            temperature_range: None,
            has_sampling_ranges: true,
            ..Default::default()
        };

        let def = model.resolve_temperature(None);
        assert_eq!(def.effective, Some(1.0));
        assert!(def.fixed_default);
        assert!(!def.clamped);

        let clamped = model.resolve_temperature(Some(0.0));
        assert_eq!(clamped.effective, Some(1.0));
        assert!(clamped.clamped);
    }
}
