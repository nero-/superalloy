//! Speculative round cohort selection & GPU causal confidence frontier allocation
//! (`helios/src/scheduler/rounds.rs`).
//!
//! - Supports both fixed host `QueryLength` allocation (summing `<= P`) and adaptive
//!   `SpeculativePrefixLimit` causal frontier allocation using FP64 joint prefix probabilities
//!   with deterministic tie-breaking (shorter prefix first, then original request slot).
//! - Evaluates bounded 3-ordering cohort searches: total lane value, pending-token delivery
//!   value, and value per target row.

use crate::scheduler::speculation::{survival_score, AcceptanceProfile};

/// Candidate decoder lane competing for speculative target rows.
#[derive(Debug, Clone)]
pub struct SpeculativeLaneInput {
    pub request_index: usize,
    pub slot: usize,
    /// Maximum target tokens this request can consume/emit (`<= min(D + 1, W, req_limit)`).
    pub ceiling: usize,
    /// Output token price `beta + f/x`.
    pub output_token_price: f64,
    /// Delivery price `g/z` plus decode-age continuation value `c_i * sigma_i * (A_i + T)`.
    pub delivery_and_age_value: f64,
    /// Survival profile for depths `0..D`.
    pub profile: AcceptanceProfile,
}

/// Allocated per-lane width and total expected value for a speculative round.
#[derive(Debug, Clone)]
pub struct SpeculativeAllocation {
    /// `(request_index, assigned_width)` pairs (each `assigned_width >= 1`).
    pub lanes: Vec<(usize, usize)>,
    pub total_value: f64,
    pub total_target_rows: usize,
}

/// Deterministic GPU causal confidence frontier allocator (`scheduling-runtime-design.md`):
///
/// Every active lane starts with width `1` (the pending token). Repeatedly admits the next
/// causal depth `w -> w + 1` with the highest joint prefix probability `s_{w-1}` while
/// `total_rows < packed_budget`, breaking ties by shorter prefix `w` then lower `slot`.
pub fn allocate_causal_frontier(
    cohort: &[&SpeculativeLaneInput],
    packed_budget: usize,
    alpha: f64,
) -> SpeculativeAllocation {
    let n = cohort.len();
    if n == 0 || packed_budget == 0 {
        return SpeculativeAllocation {
            lanes: Vec::new(),
            total_value: 0.0,
            total_target_rows: 0,
        };
    }

    let active_n = n.min(packed_budget);
    let mut widths = vec![1usize; active_n];
    let mut used = active_n;

    while used < packed_budget {
        let mut best_idx: Option<usize> = None;
        let mut best_prob = -1.0f64;
        let mut best_w = usize::MAX;
        let mut best_slot = usize::MAX;

        for i in 0..active_n {
            let lane = cohort[i];
            let w = widths[i];
            if w >= lane.ceiling {
                continue;
            }
            let prob = survival_score(lane.profile.mean(w - 1), alpha);
            let better = if (prob - best_prob).abs() > 1e-12 {
                prob > best_prob
            } else if w != best_w {
                w < best_w
            } else {
                lane.slot < best_slot
            };
            if better {
                best_idx = Some(i);
                best_prob = prob;
                best_w = w;
                best_slot = lane.slot;
            }
        }

        match best_idx {
            Some(i) if best_prob > 0.0 => {
                widths[i] += 1;
                used += 1;
            }
            _ => break,
        }
    }

    let mut total_value = 0.0;
    let mut lanes = Vec::with_capacity(active_n);
    for i in 0..active_n {
        let lane = cohort[i];
        let w = widths[i];
        let expected_toks = lane.profile.expected_output(w, alpha, lane.ceiling);
        total_value += expected_toks * lane.output_token_price + lane.delivery_and_age_value;
        lanes.push((lane.request_index, w));
    }

    SpeculativeAllocation {
        lanes,
        total_value,
        total_target_rows: used,
    }
}

/// Bounded 3-ordering cohort selection for a speculative physical program `(B, P)`:
/// evaluates prefixes ordered by (1) total lane value, (2) pending-token delivery value,
/// and (3) value per target row, returning the highest-value allocation.
pub fn select_speculative_cohort(
    candidates: &[SpeculativeLaneInput],
    batch_capacity: usize,
    packed_budget: usize,
    alpha: f64,
) -> SpeculativeAllocation {
    if candidates.is_empty() || batch_capacity == 0 || packed_budget == 0 {
        return SpeculativeAllocation {
            lanes: Vec::new(),
            total_value: 0.0,
            total_target_rows: 0,
        };
    }

    let max_b = batch_capacity.min(packed_budget).min(candidates.len());

    let mut order_total: Vec<usize> = (0..candidates.len()).collect();
    order_total.sort_by(|&a, &b| {
        let va = candidates[a]
            .profile
            .expected_output(candidates[a].ceiling, alpha, candidates[a].ceiling)
            * candidates[a].output_token_price
            + candidates[a].delivery_and_age_value;
        let vb = candidates[b]
            .profile
            .expected_output(candidates[b].ceiling, alpha, candidates[b].ceiling)
            * candidates[b].output_token_price
            + candidates[b].delivery_and_age_value;
        vb.total_cmp(&va)
    });

    let mut order_delivery: Vec<usize> = (0..candidates.len()).collect();
    order_delivery.sort_by(|&a, &b| {
        let va = candidates[a].output_token_price + candidates[a].delivery_and_age_value;
        let vb = candidates[b].output_token_price + candidates[b].delivery_and_age_value;
        vb.total_cmp(&va)
    });

    let mut order_per_row: Vec<usize> = (0..candidates.len()).collect();
    order_per_row.sort_by(|&a, &b| {
        let ra = candidates[a].ceiling.max(1) as f64;
        let rb = candidates[b].ceiling.max(1) as f64;
        let va = (candidates[a]
            .profile
            .expected_output(candidates[a].ceiling, alpha, candidates[a].ceiling)
            * candidates[a].output_token_price
            + candidates[a].delivery_and_age_value)
            / ra;
        let vb = (candidates[b]
            .profile
            .expected_output(candidates[b].ceiling, alpha, candidates[b].ceiling)
            * candidates[b].output_token_price
            + candidates[b].delivery_and_age_value)
            / rb;
        vb.total_cmp(&va)
    });

    let mut best = SpeculativeAllocation {
        lanes: Vec::new(),
        total_value: f64::NEG_INFINITY,
        total_target_rows: 0,
    };

    for ordering in [&order_total, &order_delivery, &order_per_row] {
        for k in 1..=max_b {
            let cohort: Vec<&SpeculativeLaneInput> =
                ordering[..k].iter().map(|&idx| &candidates[idx]).collect();
            let alloc = allocate_causal_frontier(&cohort, packed_budget, alpha);
            if alloc.total_value > best.total_value + 1e-12 {
                best = alloc;
            }
        }
    }

    if best.total_value == f64::NEG_INFINITY {
        best.total_value = 0.0;
    }
    best
}

/// Non-adaptive speculative cohort allocator (`--no-mtp-adaptive-verification`):
/// assigns full compiled/capped draft widths up to `packed_budget` regardless of estimated
/// survival probabilities so compiled speculative programs stay active without fallback.
pub fn select_fixed_speculative_cohort(
    candidates: &[SpeculativeLaneInput],
    batch_capacity: usize,
    packed_budget: usize,
    alpha: f64,
) -> SpeculativeAllocation {
    if candidates.is_empty() || batch_capacity == 0 || packed_budget == 0 {
        return SpeculativeAllocation {
            lanes: Vec::new(),
            total_value: 0.0,
            total_target_rows: 0,
        };
    }
    let max_b = batch_capacity.min(packed_budget).min(candidates.len());
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        let va = candidates[a].output_token_price + candidates[a].delivery_and_age_value;
        let vb = candidates[b].output_token_price + candidates[b].delivery_and_age_value;
        vb.total_cmp(&va).then_with(|| candidates[a].slot.cmp(&candidates[b].slot))
    });

    let active_n = max_b;
    let mut widths = vec![1usize; active_n];
    let mut used = active_n;
    for i in 0..active_n {
        let lane = &candidates[order[i]];
        let extra_wanted = lane.ceiling.saturating_sub(1);
        let extra_grant = extra_wanted.min(packed_budget.saturating_sub(used));
        widths[i] += extra_grant;
        used += extra_grant;
    }

    let mut total_value = 0.0;
    let mut lanes = Vec::with_capacity(active_n);
    for i in 0..active_n {
        let lane = &candidates[order[i]];
        let w = widths[i];
        let expected_toks = lane.profile.expected_output(w, alpha, lane.ceiling);
        total_value += expected_toks * lane.output_token_price + lane.delivery_and_age_value;
        lanes.push((lane.request_index, w));
    }

    SpeculativeAllocation {
        lanes,
        total_value,
        total_target_rows: used,
    }
}
