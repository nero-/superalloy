//! Useful-work-per-second policy selection, dominance pruning, and plan freezing
//! (`helios/src/scheduler/policy.rs`).

use superalloy_ingot::proto::{GraphContract, ProgramKind};

use crate::scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey, DEFAULT_ESTIMATE_TTL_NS};
use crate::scheduler::learning::{optimistic_expected_output, AcceptanceProbeScore};
use crate::scheduler::refresh::RefreshLedgers;
use crate::scheduler::rounds::{
    select_fixed_speculative_cohort, select_speculative_cohort, SpeculativeLaneInput,
};
use crate::scheduler::service::RequestServiceState;
use crate::scheduler::speculation::AcceptanceProfile;
use crate::scheduler::utility::{normalize_value_scale, reference_interval_ms, useful_value_rate};

/// High-level scheduling policy preset (`--scheduler-policy balanced|throughput`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyPreset {
    Balanced,
    Throughput,
}

/// Complete scheduler policy configuration with exact Hyperflare defaults
/// (`scheduling-runtime-design.md`).
#[derive(Debug, Clone, Copy)]
pub struct PolicyConfig {
    pub output_token_value: f64,
    pub token_fairness: f64,
    pub delivery_fairness: f64,
    pub decode_age_price: f64,
    pub terminal_value: f64,
    pub terminal_age_price: f64,
    pub adaptation_ms: f64,
    pub estimate_ttl_ns: u64,
    pub adaptive_verification_alpha: f64,
    pub checkpoint_extra_work_fraction: f64,
    /// Optional runtime draft-token cap (`Some(0)` disables speculative program selection;
    /// `Some(k)` caps active draft width to `k.min(contract_draft_tokens)`).
    pub mtp_draft_tokens: Option<usize>,
    /// When `false` (`--no-mtp-adaptive-verification`), disables adaptive speculative fallback
    /// and always executes compiled speculative programs at full (or capped) width when active.
    pub mtp_adaptive_verification: bool,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self::balanced()
    }
}

impl PolicyConfig {
    pub fn balanced() -> Self {
        Self {
            output_token_value: 64.0,
            token_fairness: 16.0,
            delivery_fairness: 4.0,
            decode_age_price: 0.1,
            terminal_value: 256.0,
            terminal_age_price: 1.0,
            adaptation_ms: 100.0,
            estimate_ttl_ns: DEFAULT_ESTIMATE_TTL_NS,
            adaptive_verification_alpha: 1.0,
            checkpoint_extra_work_fraction: 0.05,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: true,
        }
    }

    pub fn throughput() -> Self {
        let mut cfg = Self::balanced();
        cfg.delivery_fairness = 0.0;
        cfg.decode_age_price = 0.0;
        cfg
    }

    pub fn for_preset(preset: PolicyPreset) -> Self {
        match preset {
            PolicyPreset::Balanced => Self::balanced(),
            PolicyPreset::Throughput => Self::throughput(),
        }
    }

    /// Apply optional runtime overrides from CLI / config files.
    pub fn with_overrides(
        mut self,
        terminal_value: Option<f64>,
        terminal_age_price: Option<f64>,
        checkpoint_extra_work_fraction: Option<f64>,
        mtp_draft_tokens: Option<usize>,
        mtp_adaptive_verification: Option<bool>,
        mtp_adaptive_verification_alpha: Option<f64>,
    ) -> Self {
        if let Some(v) = terminal_value {
            self.terminal_value = v;
        }
        if let Some(v) = terminal_age_price {
            self.terminal_age_price = v;
        }
        if let Some(v) = checkpoint_extra_work_fraction {
            self.checkpoint_extra_work_fraction = v;
        }
        if let Some(v) = mtp_draft_tokens {
            self.mtp_draft_tokens = Some(v);
        }
        if let Some(v) = mtp_adaptive_verification {
            self.mtp_adaptive_verification = v;
        }
        if let Some(v) = mtp_adaptive_verification_alpha {
            self.adaptive_verification_alpha = v;
        }
        self
    }
}

/// Reason a [`ScheduledPlan`] was selected (exposed in Prometheus metrics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionReason {
    Ordinary,
    Discovery,
    TimingRefresh,
    AcceptanceLearning,
}

impl SelectionReason {
    pub fn as_metric_label(self) -> &'static str {
        match self {
            SelectionReason::Ordinary => "ordinary",
            SelectionReason::Discovery => "discovery",
            SelectionReason::TimingRefresh => "timing_refresh",
            SelectionReason::AcceptanceLearning => "acceptance_learning",
        }
    }
}

/// Role assigned to an active lane inside a [`ScheduledPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlannedPhase {
    Init,
    Restore,
    Snapshot,
    Prefill { tokens: usize, terminal: bool },
    Decode { width: usize },
    Resume,
}

/// Frozen per-lane work entry inside a [`ScheduledPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedLane {
    pub request_id: u64,
    pub slot: usize,
    pub generation: u64,
    pub phase: PlannedPhase,
    pub expected_tokens: u32,
}

/// Immutable, frozen execution plan returned by `UsefulWorkScheduler::plan()`.
#[derive(Debug, Clone)]
pub struct ScheduledPlan {
    pub program_index: usize,
    pub program_name: String,
    pub kind: ProgramKind,
    pub cost_key: GraphCostKey,
    pub lanes: Vec<PlannedLane>,
    /// Index into `lanes` for `Mixed` prefill row, or `-1` when absent.
    pub prefill_row: i32,
    pub estimated_duration_ns: u64,
    pub reason: SelectionReason,
    pub requires_empty_window: bool,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    selection_value_rate: f64,
    selection_log_scale: f64,
    pub total_padding: u64,
}

impl ScheduledPlan {
    #[inline]
    pub fn selection_value_rate(&self) -> f64 {
        self.selection_value_rate
    }

    #[inline]
    pub fn selection_log_scale(&self) -> f64 {
        self.selection_log_scale
    }
}

/// Snapshot of one active request's runnable state fed into policy selection.
#[derive(Debug, Clone)]
pub struct RunnableRequestView {
    pub index: usize,
    pub request_id: u64,
    pub slot: usize,
    pub generation: u64,
    pub needs_init: bool,
    pub needs_restore: bool,
    pub needs_resume: bool,
    pub needs_terminal_snapshot: bool,
    pub terminal_since_ns: u64,
    pub consumed_tokens: usize,
    pub remaining_prompt_tokens: usize,
    pub next_checkpoint_target: Option<usize>,
    pub remaining_output_budget: usize,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    pub service: RequestServiceState,
    pub acceptance: AcceptanceProfile,
}

/// Descriptor of one loaded prepared program available for selection.
#[derive(Debug, Clone)]
pub struct CatalogProgram {
    pub program_index: usize,
    pub name: String,
    pub kind: ProgramKind,
    pub contract: GraphContract,
    pub cost_key: GraphCostKey,
}

#[derive(Debug, Clone)]
struct Candidate {
    plan: ScheduledPlan,
    freshness: EstimateFreshness,
    raw_value: f64,
    raw_rate: f64,
    last_activity_ns: u64,
}

/// Select the highest-useful-work-per-second [`ScheduledPlan`] across all loaded prepared
/// programs, honoring discovery, funded timing refresh, funded acceptance learning, dominance
/// pruning, and feedback-window gating.
#[allow(clippy::too_many_arguments)]
pub fn select_plan(
    catalog: &[CatalogProgram],
    requests: &[RunnableRequestView],
    costs: &CostCatalog,
    ledgers: &RefreshLedgers,
    policy: &PolicyConfig,
    now_ns: u64,
    inflight_count: usize,
) -> Option<ScheduledPlan> {
    if catalog.is_empty() || requests.is_empty() {
        return None;
    }

    // Partition requests by runnable role.
    let decoders: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| {
            !r.needs_init
                && !r.needs_restore
                && !r.needs_resume
                && !r.needs_terminal_snapshot
                && r.remaining_prompt_tokens == 0
                && r.remaining_output_budget > 0
        })
        .collect();
    let prefillers: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| {
            !r.needs_init
                && !r.needs_restore
                && !r.needs_resume
                && !r.needs_terminal_snapshot
                && r.remaining_prompt_tokens > 0
        })
        .collect();
    let resumers: Vec<&RunnableRequestView> = requests
        .iter()
        .filter(|r| !r.needs_init && !r.needs_restore && r.needs_resume && !r.needs_terminal_snapshot)
        .collect();
    let init_reqs: Vec<&RunnableRequestView> = requests.iter().filter(|r| r.needs_init).collect();
    let restore_reqs: Vec<&RunnableRequestView> =
        requests.iter().filter(|r| !r.needs_init && r.needs_restore).collect();
    let terminal_reqs: Vec<&RunnableRequestView> =
        requests.iter().filter(|r| r.needs_terminal_snapshot).collect();

    let sigma_decode = reference_interval_ms(
        decoders.len(),
        costs.fastest_delivery_ms_per_stream(decoders.len()),
    );
    let sigma_terminal = reference_interval_ms(
        terminal_reqs.len(),
        costs.fastest_snapshot_ms_per_stream(terminal_reqs.len()),
    );
    let total_active_age_coeff: f64 =
        (decoders.len() as f64) * policy.decode_age_price
            + (terminal_reqs.len() as f64) * policy.terminal_age_price;

    let speculation_enabled = policy.mtp_draft_tokens != Some(0)
        && catalog.iter().any(|c| c.kind == ProgramKind::Speculative);
    let force_speculative_decode = speculation_enabled
        && !policy.mtp_adaptive_verification
        && decoders
            .iter()
            .any(|r| !r.constrained && !r.has_host_stops && r.remaining_output_budget > 1);

    let best_fit_prefill_cap = |kind: ProgramKind, tokens_needed: usize| -> Option<usize> {
        let mut max_cap = 0usize;
        let mut min_ge: Option<usize> = None;
        for c in catalog {
            if c.kind != kind {
                continue;
            }
            let cap = (c.contract.token_capacity as usize).max(1);
            max_cap = max_cap.max(cap);
            if cap >= tokens_needed {
                min_ge = Some(min_ge.map_or(cap, |cur| cur.min(cap)));
            }
        }
        if max_cap == 0 {
            None
        } else if tokens_needed <= max_cap {
            min_ge
        } else {
            Some(max_cap)
        }
    };
    let max_terminal_prefill_cap: usize = catalog
        .iter()
        .filter(|c| c.kind == ProgramKind::TerminalPrefill)
        .map(|c| (c.contract.token_capacity as usize).max(1))
        .max()
        .unwrap_or(0);

    let mut candidates: Vec<Candidate> = Vec::new();

    for prog in catalog {
        let freshness = costs.freshness(&prog.cost_key, now_ns);
        let est_ns = costs
            .get(&prog.cost_key)
            .map(|e| e.estimated_duration_ns)
            .unwrap_or(0);
        let est_ms = (est_ns as f64) / 1_000_000.0;
        let last_activity_ns = costs
            .get(&prog.cost_key)
            .map(|e| e.last_activity_ns())
            .unwrap_or(0);

        match prog.kind {
            ProgramKind::Init => {
                if init_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let served = init_reqs.len().min(b);
                let lanes: Vec<PlannedLane> = init_reqs[..served]
                    .iter()
                    .map(|r| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Init,
                        expected_tokens: 0,
                    })
                    .collect();
                // Prerequisite continuation value: unlock prompt/decode value.
                let value: f64 = init_reqs[..served]
                    .iter()
                    .map(|r| {
                        let prompt_val = (r.remaining_prompt_tokens.min(512) as f64)
                            * r.service.prefill_token_price(policy.token_fairness);
                        prompt_val.max(policy.output_token_value)
                    })
                    .sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Restore => {
                if restore_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let served = restore_reqs.len().min(b);
                let lanes: Vec<PlannedLane> = restore_reqs[..served]
                    .iter()
                    .map(|r| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Restore,
                        expected_tokens: 0,
                    })
                    .collect();
                let value: f64 = restore_reqs[..served]
                    .iter()
                    .map(|r| {
                        r.service
                            .output_token_price(policy.output_token_value, policy.token_fairness)
                            * 2.0
                    })
                    .sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Snapshot => {
                if terminal_reqs.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let mut scored: Vec<(&RunnableRequestView, f64)> = terminal_reqs
                    .iter()
                    .map(|&r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.terminal_since_ns) as f64) / 1_000_000.0;
                        let val = policy.terminal_value
                            + policy.terminal_age_price * sigma_terminal * (age_ms + est_ms);
                        (r, val)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let served = scored.len().min(b);
                let lanes: Vec<PlannedLane> = scored[..served]
                    .iter()
                    .map(|(r, _)| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Snapshot,
                        expected_tokens: 0,
                    })
                    .collect();
                let value: f64 = scored[..served].iter().map(|(_, v)| *v).sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    false,
                    false,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Resume => {
                if resumers.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let mut scored: Vec<(&RunnableRequestView, f64)> = resumers
                    .iter()
                    .map(|&r| {
                        let v = r.service.output_token_price(
                            policy.output_token_value,
                            policy.token_fairness,
                        ) + r.service.delivery_price(policy.delivery_fairness);
                        (r, v)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let served = scored.len().min(b);
                let constrained = scored[..served].iter().any(|(r, _)| r.constrained);
                let has_stops = scored[..served].iter().any(|(r, _)| r.has_host_stops);
                let lanes: Vec<PlannedLane> = scored[..served]
                    .iter()
                    .map(|(r, _)| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Resume,
                        expected_tokens: 1,
                    })
                    .collect();
                let value: f64 = scored[..served].iter().map(|(_, v)| *v).sum();
                let rate = useful_value_rate(value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    value,
                    rate,
                    last_activity_ns,
                    true,
                    constrained,
                    has_stops,
                    false,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill => {
                if prefillers.is_empty() {
                    continue;
                }
                let cap = (prog.contract.token_capacity as usize).max(1);
                let is_terminal_prog = prog.kind == ProgramKind::TerminalPrefill;

                // Evaluate best prefiller for this capacity with checkpoint-target pausing and
                // best-fit multi-bucket selection (smallest bucket >= tokens_needed when
                // tokens_needed <= max_bucket_cap, largest bucket otherwise).
                let mut best_req: Option<(&RunnableRequestView, usize, f64)> = None;
                for &r in &prefillers {
                    let pending_target = r
                        .next_checkpoint_target
                        .filter(|&target| target > r.consumed_tokens);

                    let take = if is_terminal_prog {
                        // Never pick TerminalPrefill while an earlier page-aligned checkpoint
                        // target must be paused & snapshotted first.
                        if pending_target.is_some() {
                            continue;
                        }
                        let tokens_needed = r.remaining_prompt_tokens;
                        if cap < tokens_needed {
                            continue;
                        }
                        if best_fit_prefill_cap(ProgramKind::TerminalPrefill, tokens_needed)
                            != Some(cap)
                        {
                            continue;
                        }
                        tokens_needed
                    } else {
                        let tokens_needed = if let Some(target) = pending_target {
                            target.saturating_sub(r.consumed_tokens).min(r.remaining_prompt_tokens)
                        } else if max_terminal_prefill_cap > 0 {
                            if r.remaining_prompt_tokens <= max_terminal_prefill_cap {
                                // Let TerminalPrefill handle the final chunk directly so
                                // `state.prefill_last_normed` & first sampled token are produced.
                                continue;
                            }
                            r.remaining_prompt_tokens.saturating_sub(1)
                        } else {
                            r.remaining_prompt_tokens
                        };
                        if tokens_needed == 0 {
                            continue;
                        }
                        if best_fit_prefill_cap(prog.kind, tokens_needed) != Some(cap) {
                            continue;
                        }
                        tokens_needed.min(cap)
                    };

                    if take == 0 {
                        continue;
                    }
                    let mut val =
                        (take as f64) * r.service.prefill_token_price(policy.token_fairness);
                    if is_terminal_prog && r.remaining_output_budget > 0 {
                        val += r.service.output_token_price(
                            policy.output_token_value,
                            policy.token_fairness,
                        );
                    }
                    if best_req.map(|(_, _, bv)| val > bv).unwrap_or(true) {
                        best_req = Some((r, take, val));
                    }
                }
                if let Some((r, take, val)) = best_req {
                    let rate = useful_value_rate(val, 0.0, est_ms, total_active_age_coeff);
                    // Heavy prefill chunks stay at inflight == 1 (matching `ProgramExecutor::max_inflight`)
                    // so multi-second 2048-token prefill chunks never overlap in macOS's GPU watchdog.
                    let req_empty = true;
                    let lane = PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Prefill {
                            tokens: take,
                            terminal: is_terminal_prog,
                        },
                        expected_tokens: take as u32 + u32::from(is_terminal_prog),
                    };
                    candidates.push(make_candidate(
                        prog,
                        vec![lane],
                        0,
                        est_ns,
                        freshness,
                        val,
                        rate,
                        last_activity_ns,
                        req_empty,
                        r.constrained,
                        r.has_host_stops,
                        r.has_host_pending_tokens,
                        (cap - take) as u64,
                    ));
                }
            }
            ProgramKind::Decode => {
                if decoders.is_empty() || force_speculative_decode {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let mut scored: Vec<(&RunnableRequestView, f64, f64)> = decoders
                    .iter()
                    .map(|&r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                        let svc = r.service.output_token_price(
                            policy.output_token_value,
                            policy.token_fairness,
                        ) + r.service.delivery_price(policy.delivery_fairness);
                        let age_cont = policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                        (r, svc, age_cont)
                    })
                    .collect();
                scored.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));
                let served = scored.len().min(b);
                let constrained = scored[..served].iter().any(|(r, _, _)| r.constrained);
                let has_stops = scored[..served].iter().any(|(r, _, _)| r.has_host_stops);
                let has_pending = scored[..served]
                    .iter()
                    .any(|(r, _, _)| r.has_host_pending_tokens);
                let req_empty = constrained
                    || has_stops
                    || has_pending
                    || freshness != EstimateFreshness::Fresh;

                let lanes: Vec<PlannedLane> = scored[..served]
                    .iter()
                    .map(|(r, _, _)| PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Decode { width: 1 },
                        expected_tokens: 1,
                    })
                    .collect();
                let svc_sum: f64 = scored[..served].iter().map(|(_, s, _)| *s).sum();
                let age_sum: f64 = scored[..served].iter().map(|(_, _, a)| *a).sum();
                let rate = useful_value_rate(svc_sum, age_sum, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    svc_sum + age_sum,
                    rate,
                    last_activity_ns,
                    req_empty,
                    constrained,
                    has_stops,
                    has_pending,
                    (b - served) as u64,
                ));
            }
            ProgramKind::Speculative => {
                if decoders.is_empty() || policy.mtp_draft_tokens == Some(0) {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(1);
                let w = (prog.contract.token_capacity as usize).max(1);
                let contract_d = prog
                    .contract
                    .draft_tokens
                    .unwrap_or_else(|| {
                        prog.contract
                            .verify_tokens
                            .unwrap_or(1)
                            .saturating_sub(1)
                    }) as usize;
                let d = match policy.mtp_draft_tokens {
                    Some(cap) => contract_d.min(cap),
                    None => contract_d,
                };
                let verify_cap = prog
                    .contract
                    .verify_tokens
                    .map(|v| v as usize)
                    .unwrap_or(contract_d + 1)
                    .max(1);
                let p = if prog.contract.packed_token_capacity > 0 {
                    prog.contract.packed_token_capacity as usize
                } else {
                    b * w.max(verify_cap)
                };
                let max_w = (d + 1).min(w.max(verify_cap));
                let has_decode_prog = catalog.iter().any(|c| c.kind == ProgramKind::Decode);

                let inputs: Vec<SpeculativeLaneInput> = decoders
                    .iter()
                    .map(|r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                        let ceiling = if r.constrained || r.has_host_stops {
                            1
                        } else {
                            max_w.min(r.remaining_output_budget.max(1))
                        };
                        SpeculativeLaneInput {
                            request_index: r.index,
                            slot: r.slot,
                            ceiling,
                            output_token_price: r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            ) + r.service.delivery_price(policy.delivery_fairness),
                            delivery_and_age_value: policy.decode_age_price
                                * sigma_decode
                                * (age_ms + est_ms),
                            profile: r.acceptance.clone(),
                        }
                    })
                    .collect();
                if has_decode_prog && inputs.iter().all(|inp| inp.ceiling <= 1) {
                    continue;
                }

                let alloc = if policy.mtp_adaptive_verification {
                    select_speculative_cohort(&inputs, b, p, policy.adaptive_verification_alpha)
                } else {
                    select_fixed_speculative_cohort(
                        &inputs,
                        b,
                        p,
                        policy.adaptive_verification_alpha,
                    )
                };
                if alloc.lanes.is_empty() {
                    continue;
                }
                let mut lanes = Vec::with_capacity(alloc.lanes.len());
                let mut constrained = false;
                let mut has_stops = false;
                let mut has_pending = false;
                for (req_idx, width) in alloc.lanes {
                    let r = &requests[req_idx];
                    constrained |= r.constrained;
                    has_stops |= r.has_host_stops;
                    has_pending |= r.has_host_pending_tokens;
                    lanes.push(PlannedLane {
                        request_id: r.request_id,
                        slot: r.slot,
                        generation: r.generation,
                        phase: PlannedPhase::Decode { width },
                        expected_tokens: width as u32,
                    });
                }
                let req_empty = constrained
                    || has_stops
                    || has_pending
                    || freshness != EstimateFreshness::Fresh;
                let rate = useful_value_rate(alloc.total_value, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    -1,
                    est_ns,
                    freshness,
                    alloc.total_value,
                    rate,
                    last_activity_ns,
                    req_empty,
                    constrained,
                    has_stops,
                    has_pending,
                    p.saturating_sub(alloc.total_target_rows) as u64,
                ));
            }
            ProgramKind::Mixed => {
                if prefillers.is_empty() && decoders.is_empty() {
                    continue;
                }
                let b = (prog.contract.batch_capacity as usize).max(2);
                let raw_w = (prog.contract.token_capacity as usize).max(1);
                let w = match policy.mtp_draft_tokens {
                    Some(0) => 1,
                    Some(k) => raw_w.min(k.saturating_add(1)),
                    None => raw_w,
                };
                let pcap = (prog.contract.prefill_capacity as usize).max(1);

                // Compare best decode-only cohort vs best (1 prefiller + B-1 decoders) cohort.
                let mut scored_decoders: Vec<(&RunnableRequestView, f64, f64)> = decoders
                    .iter()
                    .map(|&r| {
                        let age_ms =
                            (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                        let eff_w = if r.constrained || r.has_host_stops {
                            1
                        } else {
                            w.min(r.remaining_output_budget.max(1))
                        };
                        let exp_toks = r.acceptance.expected_output(
                            eff_w,
                            policy.adaptive_verification_alpha,
                            eff_w,
                        );
                        let svc = exp_toks
                            * r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            )
                            + r.service.delivery_price(policy.delivery_fairness);
                        let age_cont = policy.decode_age_price * sigma_decode * (age_ms + est_ms);
                        (r, svc, age_cont)
                    })
                    .collect();
                scored_decoders.sort_by(|a, b| (b.1 + b.2).total_cmp(&(a.1 + a.2)));

                // Option A: decode-only
                let dec_only_n = scored_decoders.len().min(b);
                let dec_only_val: f64 = scored_decoders[..dec_only_n]
                    .iter()
                    .map(|(_, s, a)| s + a)
                    .sum();

                // Option B: 1 prefiller + up to B - 1 decoders
                let best_prefill = prefillers
                    .iter()
                    .map(|&r| {
                        let pending_target = r
                            .next_checkpoint_target
                            .filter(|&target| target > r.consumed_tokens);
                        let cap_limit = pending_target
                            .map(|t| t.saturating_sub(r.consumed_tokens))
                            .unwrap_or(r.remaining_prompt_tokens);
                        let take = r.remaining_prompt_tokens.min(pcap).min(cap_limit);
                        let terminal = pending_target.is_none() && take == r.remaining_prompt_tokens;
                        let mut val =
                            (take as f64) * r.service.prefill_token_price(policy.token_fairness);
                        if terminal && r.remaining_output_budget > 0 {
                            val += r.service.output_token_price(
                                policy.output_token_value,
                                policy.token_fairness,
                            );
                        }
                        (r, take, terminal, val)
                    })
                    .max_by(|a, b| a.3.total_cmp(&b.3));

                let (lanes, prefill_row, total_val, padding) =
                    if let Some((pr, take, terminal, pval)) = best_prefill {
                        let dec_n = scored_decoders.len().min(b - 1);
                        let with_prefill_val = pval
                            + scored_decoders[..dec_n]
                                .iter()
                                .map(|(_, s, a)| s + a)
                                .sum::<f64>();
                        if with_prefill_val >= dec_only_val || dec_only_n == 0 {
                            let mut ls = Vec::with_capacity(1 + dec_n);
                            ls.push(PlannedLane {
                                request_id: pr.request_id,
                                slot: pr.slot,
                                generation: pr.generation,
                                phase: PlannedPhase::Prefill {
                                    tokens: take,
                                    terminal,
                                },
                                expected_tokens: take as u32 + u32::from(terminal),
                            });
                            for (dr, _, _) in &scored_decoders[..dec_n] {
                                let eff_w = if dr.constrained || dr.has_host_stops {
                                    1
                                } else {
                                    w.min(dr.remaining_output_budget.max(1))
                                };
                                ls.push(PlannedLane {
                                    request_id: dr.request_id,
                                    slot: dr.slot,
                                    generation: dr.generation,
                                    phase: PlannedPhase::Decode { width: eff_w },
                                    expected_tokens: eff_w as u32,
                                });
                            }
                            let pad = ((b - 1 - dec_n) * w + (pcap - take)) as u64;
                            (ls, 0i32, with_prefill_val, pad)
                        } else {
                            let ls: Vec<PlannedLane> = scored_decoders[..dec_only_n]
                                .iter()
                                .map(|(dr, _, _)| PlannedLane {
                                    request_id: dr.request_id,
                                    slot: dr.slot,
                                    generation: dr.generation,
                                    phase: PlannedPhase::Decode { width: 1 },
                                    expected_tokens: 1,
                                })
                                .collect();
                            let pad = ((b - dec_only_n) * w + pcap) as u64;
                            (ls, -1i32, dec_only_val, pad)
                        }
                    } else {
                        let ls: Vec<PlannedLane> = scored_decoders[..dec_only_n]
                            .iter()
                            .map(|(dr, _, _)| PlannedLane {
                                request_id: dr.request_id,
                                slot: dr.slot,
                                generation: dr.generation,
                                phase: PlannedPhase::Decode { width: 1 },
                                expected_tokens: 1,
                            })
                            .collect();
                        let pad = ((b - dec_only_n) * w + pcap) as u64;
                        (ls, -1i32, dec_only_val, pad)
                    };

                if lanes.is_empty() {
                    continue;
                }
                let constrained = lanes
                    .iter()
                    .any(|l| requests.iter().any(|r| r.request_id == l.request_id && r.constrained));
                let has_stops = lanes.iter().any(|l| {
                    requests
                        .iter()
                        .any(|r| r.request_id == l.request_id && r.has_host_stops)
                });
                let rate = useful_value_rate(total_val, 0.0, est_ms, total_active_age_coeff);
                candidates.push(make_candidate(
                    prog,
                    lanes,
                    prefill_row,
                    est_ns,
                    freshness,
                    total_val,
                    rate,
                    last_activity_ns,
                    true, // Mixed always drains outstanding frames.
                    constrained,
                    has_stops,
                    false,
                    padding,
                ));
            }
            ProgramKind::Vision | ProgramKind::StartupTuning | ProgramKind::Unspecified => {}
        }
    }

    if candidates.is_empty() {
        return None;
    }

    // 1. Dominance pruning: discard physical shapes strictly dominated by smaller capacities
    //    for the exact same kind, cohort, and logical work.
    prune_dominated_candidates(&mut candidates);

    // 2. Discovery candidates (unknown duration) win over determinate candidates;
    //    tie-break by highest expected useful value, more served requests, smaller padding.
    let mut discovery: Vec<&Candidate> = candidates
        .iter()
        .filter(|c| c.freshness == EstimateFreshness::Unknown)
        .collect();
    if !discovery.is_empty() {
        discovery.sort_by(|a, b| {
            b.raw_value
                .total_cmp(&a.raw_value)
                .then_with(|| b.plan.lanes.len().cmp(&a.plan.lanes.len()))
                .then_with(|| a.plan.total_padding.cmp(&b.plan.total_padding))
        });
        let mut winner = discovery[0].plan.clone();
        winner.reason = SelectionReason::Discovery;
        winner.requires_empty_window = true;
        return gate_on_inflight(winner, inflight_count);
    }

    // 3. Ordinary measured winner by useful-work-per-second rate.
    candidates.sort_by(|a, b| {
        b.raw_rate
            .total_cmp(&a.raw_rate)
            .then_with(|| a.plan.estimated_duration_ns.cmp(&b.plan.estimated_duration_ns))
            .then_with(|| b.plan.lanes.len().cmp(&a.plan.lanes.len()))
            .then_with(|| a.plan.total_padding.cmp(&b.plan.total_padding))
    });
    let ordinary_winner = &candidates[0];

    // 4. Funded timing refresh (takes precedence over acceptance learning when full credit exists).
    if ledgers.can_refresh_timing() {
        let mut stale_alts: Vec<&Candidate> = candidates
            .iter()
            .skip(1)
            .filter(|c| c.freshness == EstimateFreshness::Stale)
            .collect();
        if !stale_alts.is_empty() {
            stale_alts.sort_by(|a, b| {
                a.last_activity_ns
                    .cmp(&b.last_activity_ns)
                    .then_with(|| b.raw_rate.total_cmp(&a.raw_rate))
            });
            let mut probe = stale_alts[0].plan.clone();
            probe.reason = SelectionReason::TimingRefresh;
            probe.requires_empty_window = true;
            return gate_on_inflight(probe, inflight_count);
        }
    }

    // 5. Funded acceptance learning UCB probe.
    if policy.mtp_adaptive_verification
        && policy.mtp_draft_tokens != Some(0)
        && ledgers.can_probe_acceptance()
    {
        let ord_width_map: std::collections::HashMap<u64, usize> = ordinary_winner
            .plan
            .lanes
            .iter()
            .filter_map(|l| match l.phase {
                PlannedPhase::Decode { width } => Some((l.request_id, width)),
                _ => None,
            })
            .collect();

        let mut best_probe: Option<(&Candidate, AcceptanceProbeScore)> = None;
        for cand in candidates.iter().skip(1) {
            if cand.plan.kind != ProgramKind::Speculative || cand.plan.estimated_duration_ns == 0 {
                continue;
            }
            let est_ms = (cand.plan.estimated_duration_ns as f64) / 1_000_000.0;
            let mut offers_deeper = false;
            let mut min_added_weight = f64::INFINITY;
            let mut optimistic_val = 0.0;

            for lane in &cand.plan.lanes {
                let PlannedPhase::Decode { width } = lane.phase else {
                    continue;
                };
                let Some(r) = requests.iter().find(|r| r.request_id == lane.request_id) else {
                    continue;
                };
                let ord_w = ord_width_map.get(&r.request_id).copied().unwrap_or(1);
                if width > ord_w && r.remaining_output_budget > width {
                    offers_deeper = true;
                    for d in (ord_w.saturating_sub(1))..(width - 1) {
                        min_added_weight = min_added_weight.min(r.acceptance.weight(d));
                    }
                }
                let opt_toks = optimistic_expected_output(
                    &r.acceptance,
                    width,
                    policy.adaptive_verification_alpha,
                    r.remaining_output_budget.max(1),
                );
                let age_ms =
                    (now_ns.saturating_sub(r.service.last_published_ns) as f64) / 1_000_000.0;
                optimistic_val += opt_toks
                    * (r.service
                        .output_token_price(policy.output_token_value, policy.token_fairness)
                        + r.service.delivery_price(policy.delivery_fairness))
                    + policy.decode_age_price * sigma_decode * (age_ms + est_ms);
            }

            if !offers_deeper {
                continue;
            }
            let opt_rate =
                useful_value_rate(optimistic_val, 0.0, est_ms, total_active_age_coeff);
            if opt_rate <= ordinary_winner.raw_rate {
                continue;
            }
            let score = AcceptanceProbeScore {
                improvement_per_ms: (opt_rate - ordinary_winner.raw_rate) / est_ms.max(1e-6),
                min_added_weight,
                duration_ms: est_ms,
                packed_tokens: cand.plan.cost_key.packed_token_capacity,
            };
            if best_probe
                .as_ref()
                .map(|(_, bs)| score.is_better_than(bs))
                .unwrap_or(true)
            {
                best_probe = Some((cand, score));
            }
        }

        if let Some((cand, _)) = best_probe {
            let mut probe = cand.plan.clone();
            probe.reason = SelectionReason::AcceptanceLearning;
            probe.requires_empty_window = true;
            return gate_on_inflight(probe, inflight_count);
        }
    }

    gate_on_inflight(ordinary_winner.plan.clone(), inflight_count)
}

/// Feedback-dependent winners suspend queueing until outstanding frames drain, rather than
/// letting lower-value queueable work displace them (`scheduling-runtime-design.md`).
fn gate_on_inflight(plan: ScheduledPlan, inflight_count: usize) -> Option<ScheduledPlan> {
    if plan.requires_empty_window && inflight_count > 0 {
        None
    } else if inflight_count >= 2 {
        None
    } else {
        Some(plan)
    }
}

#[allow(clippy::too_many_arguments)]
fn make_candidate(
    prog: &CatalogProgram,
    lanes: Vec<PlannedLane>,
    prefill_row: i32,
    estimated_duration_ns: u64,
    freshness: EstimateFreshness,
    raw_value: f64,
    raw_rate: f64,
    last_activity_ns: u64,
    requires_empty_window: bool,
    constrained: bool,
    has_host_stops: bool,
    has_host_pending_tokens: bool,
    total_padding: u64,
) -> Candidate {
    let (scaled, log_scale) = normalize_value_scale(raw_rate);
    Candidate {
        plan: ScheduledPlan {
            program_index: prog.program_index,
            program_name: prog.name.clone(),
            kind: prog.kind,
            cost_key: prog.cost_key,
            lanes,
            prefill_row,
            estimated_duration_ns,
            reason: SelectionReason::Ordinary,
            requires_empty_window: requires_empty_window
                || freshness != EstimateFreshness::Fresh,
            constrained,
            has_host_stops,
            has_host_pending_tokens,
            selection_value_rate: scaled,
            selection_log_scale: log_scale,
            total_padding,
        },
        freshness,
        raw_value,
        raw_rate,
        last_activity_ns,
    }
}

/// Remove candidates strictly dominated by a smaller physical shape executing the identical
/// kind, request cohort, logical per-lane work, and proposal depth.
fn prune_dominated_candidates(candidates: &mut Vec<Candidate>) {
    let mut keep = vec![true; candidates.len()];
    for i in 0..candidates.len() {
        for j in 0..candidates.len() {
            if i == j || !keep[j] {
                continue;
            }
            let a = &candidates[i].plan;
            let b = &candidates[j].plan;
            if a.kind != b.kind
                || a.prefill_row != b.prefill_row
                || a.cost_key.draft_tokens != b.cost_key.draft_tokens
                || a.lanes != b.lanes
            {
                continue;
            }
            let ka = &a.cost_key;
            let kb = &b.cost_key;
            let all_ge = ka.batch_capacity >= kb.batch_capacity
                && ka.token_capacity >= kb.token_capacity
                && ka.prefill_capacity >= kb.prefill_capacity
                && ka.packed_token_capacity >= kb.packed_token_capacity;
            let any_gt = ka.batch_capacity > kb.batch_capacity
                || ka.token_capacity > kb.token_capacity
                || ka.prefill_capacity > kb.prefill_capacity
                || ka.packed_token_capacity > kb.packed_token_capacity;
            if all_ge && any_gt {
                keep[i] = false;
                break;
            }
        }
    }
    let mut idx = 0usize;
    candidates.retain(|_| {
        let k = keep[idx];
        idx += 1;
        k
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::speculation::PopulationPrior;

    fn make_prog(
        idx: usize,
        name: &str,
        kind: ProgramKind,
        draft: Option<u32>,
        verify: Option<u32>,
    ) -> CatalogProgram {
        let contract = GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: verify.unwrap_or(1) as u64,
            prefill_capacity: 0,
            draft_tokens: draft,
            verify_tokens: verify,
            packed_token_capacity: verify.unwrap_or(1) as u64,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        };
        let cost_key = GraphCostKey::from_contract(&contract);
        CatalogProgram {
            program_index: idx,
            name: name.to_string(),
            kind,
            contract,
            cost_key,
        }
    }

    fn make_decoder(acceptance: AcceptanceProfile) -> RunnableRequestView {
        RunnableRequestView {
            index: 0,
            request_id: 1,
            slot: 1,
            generation: 1,
            needs_init: false,
            needs_restore: false,
            needs_resume: false,
            needs_terminal_snapshot: false,
            terminal_since_ns: 0,
            consumed_tokens: 0,
            remaining_prompt_tokens: 0,
            next_checkpoint_target: None,
            remaining_output_budget: 64,
            constrained: false,
            has_host_stops: false,
            has_host_pending_tokens: false,
            service: RequestServiceState::new(0),
            acceptance,
        }
    }

    #[test]
    fn speculative_runtime_controls_disable_cap_and_disable_adaptive_fallback() {
        let decode_p = make_prog(0, "decode_b1", ProgramKind::Decode, None, None);
        let spec_p = make_prog(1, "spec_dflash2", ProgramKind::Speculative, Some(7), Some(8));
        let catalog = vec![decode_p.clone(), spec_p.clone()];

        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        costs.register(decode_p.cost_key);
        costs.register(spec_p.cost_key);
        // Decode = 10 ms, Spec = 15 ms (so spec wins if expected_output > 1.5, loses if ~1.0).
        costs.observe(decode_p.cost_key, 10_000_000, 0, 1_000);
        costs.observe(spec_p.cost_key, 15_000_000, 0, 1_000);
        let ledgers = RefreshLedgers::new();

        // Strong acceptance profile (all 7 drafts accepted).
        let mut pop_good = PopulationPrior::new();
        for _ in 0..32 {
            for d in 0..7 {
                pop_good.observe(d, 1.0);
            }
        }
        let req_good = vec![make_decoder(AcceptanceProfile::from_population(&pop_good))];

        // 1. Default policy picks speculative at full width 8 (1 + 7 drafts).
        let plan_default = select_plan(
            &catalog,
            &req_good,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_default.kind, ProgramKind::Speculative);
        assert_eq!(plan_default.lanes[0].phase, PlannedPhase::Decode { width: 8 });

        // 2. mtp_draft_tokens = Some(0) completely disables speculation -> forces decode_b1!
        let policy_off = PolicyConfig::balanced().with_overrides(None, None, None, Some(0), None, None);
        let plan_off = select_plan(&catalog, &req_good, &costs, &ledgers, &policy_off, 2_000, 0)
            .unwrap();
        assert_eq!(plan_off.kind, ProgramKind::Decode);
        assert_eq!(plan_off.program_name, "decode_b1");

        // 3. mtp_draft_tokens = Some(2) caps active draft width to 2 (width = 3).
        let policy_cap = PolicyConfig::balanced().with_overrides(None, None, None, Some(2), None, None);
        let plan_cap = select_plan(&catalog, &req_good, &costs, &ledgers, &policy_cap, 2_000, 0)
            .unwrap();
        assert_eq!(plan_cap.kind, ProgramKind::Speculative);
        assert_eq!(plan_cap.lanes[0].phase, PlannedPhase::Decode { width: 3 });

        // 4. Poor acceptance profile (~0.0) on an active request: adaptive mode falls back to
        //    decode_b1, while `--no-mtp-adaptive-verification` keeps the speculative program active!
        //    Meanwhile, a fresh request initialized from a poisoned population prior still probes
        //    speculation first via the optimistic probe floor (`0.75^(d+1)`).
        let mut pop_bad = PopulationPrior::new();
        let mut req_profile_bad = AcceptanceProfile::from_population(&pop_bad);
        for _ in 0..16 {
            req_profile_bad.observe_binary(7, 0, false, &mut pop_bad);
        }
        let fresh_from_bad_pop = vec![make_decoder(AcceptanceProfile::from_population(&pop_bad))];
        let plan_fresh_probe = select_plan(
            &catalog,
            &fresh_from_bad_pop,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_fresh_probe.kind, ProgramKind::Speculative);

        let req_bad = vec![make_decoder(req_profile_bad)];
        let plan_adaptive_fallback = select_plan(
            &catalog,
            &req_bad,
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_adaptive_fallback.kind, ProgramKind::Decode);

        let policy_no_adapt =
            PolicyConfig::balanced().with_overrides(None, None, None, None, Some(false), None);
        let plan_forced = select_plan(
            &catalog,
            &req_bad,
            &costs,
            &ledgers,
            &policy_no_adapt,
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_forced.kind, ProgramKind::Speculative);
        assert_eq!(plan_forced.lanes[0].phase, PlannedPhase::Decode { width: 8 });
    }

    fn make_prefill_prog(idx: usize, name: &str, kind: ProgramKind, cap: u64) -> CatalogProgram {
        let contract = GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: 1,
            token_capacity: cap,
            prefill_capacity: cap,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: cap,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        };
        let cost_key = GraphCostKey::from_contract(&contract);
        CatalogProgram {
            program_index: idx,
            name: name.to_string(),
            kind,
            contract,
            cost_key,
        }
    }

    #[test]
    fn best_fit_multi_bucket_prefill_and_checkpoint_target_pausing() {
        let catalog = vec![
            make_prefill_prog(0, "prefill_32", ProgramKind::Prefill, 32),
            make_prefill_prog(1, "prefill_128", ProgramKind::Prefill, 128),
            make_prefill_prog(2, "prefill_512", ProgramKind::Prefill, 512),
            make_prefill_prog(3, "prefill_2048", ProgramKind::Prefill, 2048),
            make_prefill_prog(4, "terminal_32", ProgramKind::TerminalPrefill, 32),
            make_prefill_prog(5, "terminal_128", ProgramKind::TerminalPrefill, 128),
            make_prefill_prog(6, "terminal_512", ProgramKind::TerminalPrefill, 512),
            make_prefill_prog(7, "terminal_2048", ProgramKind::TerminalPrefill, 2048),
        ];
        let mut costs = CostCatalog::new(DEFAULT_ESTIMATE_TTL_NS);
        for (i, p) in catalog.iter().enumerate() {
            costs.register(p.cost_key);
            costs.observe(p.cost_key, ((i + 1) as u64) * 1_000_000, 0, 1_000);
        }
        let ledgers = RefreshLedgers::new();
        let pop = PopulationPrior::new();
        let make_prefiller = |consumed: usize, remaining: usize, target: Option<usize>| {
            vec![RunnableRequestView {
                index: 0,
                request_id: 1,
                slot: 1,
                generation: 1,
                needs_init: false,
                needs_restore: false,
                needs_resume: false,
                needs_terminal_snapshot: false,
                terminal_since_ns: 0,
                consumed_tokens: consumed,
                remaining_prompt_tokens: remaining,
                next_checkpoint_target: target,
                remaining_output_budget: 64,
                constrained: false,
                has_host_stops: false,
                has_host_pending_tokens: false,
                service: RequestServiceState::new(0),
                acceptance: AcceptanceProfile::from_population(&pop),
            }]
        };

        // 1. TerminalPrefill best-fit buckets (no pending checkpoint target):
        //    20 -> terminal_32, 100 -> terminal_128, 400 -> terminal_512, 1500 -> terminal_2048.
        for (rem, expected_name) in [
            (20, "terminal_32"),
            (32, "terminal_32"),
            (33, "terminal_128"),
            (100, "terminal_128"),
            (400, "terminal_512"),
            (1500, "terminal_2048"),
        ] {
            let plan = select_plan(
                &catalog,
                &make_prefiller(0, rem, None),
                &costs,
                &ledgers,
                &PolicyConfig::balanced(),
                2_000,
                0,
            )
            .unwrap();
            assert_eq!(plan.kind, ProgramKind::TerminalPrefill);
            assert_eq!(plan.program_name, expected_name, "rem={rem}");
            assert_eq!(
                plan.lanes[0].phase,
                PlannedPhase::Prefill {
                    tokens: rem,
                    terminal: true
                }
            );
        }

        // 2. Prompt larger than max bucket (3000 > 2048) -> picks largest Prefill bucket (2048).
        let plan_big = select_plan(
            &catalog,
            &make_prefiller(0, 3000, Some(2944)),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_big.kind, ProgramKind::Prefill);
        assert_eq!(plan_big.program_name, "prefill_2048");
        assert_eq!(
            plan_big.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 2048,
                terminal: false
            }
        );

        // 3. Checkpoint target pause: 80 tokens remaining, target at 64 (consumed=0) ->
        //    MUST pick Prefill (prefill_128 with take=64), NOT TerminalPrefill!
        let plan_pause = select_plan(
            &catalog,
            &make_prefiller(0, 80, Some(64)),
            &costs,
            &ledgers,
            &PolicyConfig::balanced(),
            2_000,
            0,
        )
        .unwrap();
        assert_eq!(plan_pause.kind, ProgramKind::Prefill);
        assert_eq!(plan_pause.program_name, "prefill_128");
        assert_eq!(
            plan_pause.lanes[0].phase,
            PlannedPhase::Prefill {
                tokens: 64,
                terminal: false
            }
        );
        // All Prefill chunks stay at inflight == 1 (macOS GPU watchdog safety).
        assert!(plan_pause.requires_empty_window);
    }
}
