//! Funded acceptance-learning UCB probes (`helios/src/scheduler/learning.rs`).
//!
//! Uses the exact Hyperflare bounded optimistic estimate:
//! `optimistic_s(d) = min(1.0, mean + sqrt(ln(20.0) / (2.0 * aged_weight)))`.

use crate::scheduler::speculation::{AcceptanceProfile, MAX_DRAFT_DEPTH};

/// `ln(20.0)` constant from `scheduling-runtime-design.md`.
pub const UCB_LN_20: f64 = 2.995_732_273_553_991;

/// Bounded optimistic prefix-survival estimate for draft depth `depth_idx` (0-based).
#[inline]
pub fn optimistic_survival(mean: f64, aged_weight: f64) -> f64 {
    let w = aged_weight.max(1e-6);
    let bonus = (UCB_LN_20 / (2.0 * w)).sqrt();
    (mean + bonus).clamp(0.0, 1.0)
}

/// Optimistic expected emitted tokens at verification width `W` for a request profile.
pub fn optimistic_expected_output(
    profile: &AcceptanceProfile,
    width: usize,
    alpha: f64,
    max_emit: usize,
) -> f64 {
    if width == 0 || max_emit == 0 {
        return 0.0;
    }
    let mut expected = 1.0;
    let drafts = (width - 1).min(MAX_DRAFT_DEPTH);
    for d in 0..drafts {
        let ucb = optimistic_survival(profile.mean(d), profile.weight(d));
        expected += if (alpha - 1.0).abs() < 1e-9 {
            ucb
        } else {
            ucb.powf(alpha)
        };
    }
    expected.min(max_emit as f64)
}

/// Candidate metadata for ranking funded acceptance-learning probes.
#[derive(Debug, Clone, Copy)]
pub struct AcceptanceProbeScore {
    /// Optimistic score improvement over the ordinary winner per physical execution time.
    pub improvement_per_ms: f64,
    /// Lowest accumulated weight among added probe depths (least-informed tie-breaker).
    pub min_added_weight: f64,
    /// Physical execution duration in milliseconds.
    pub duration_ms: f64,
    /// Physical packed target geometry `P` (smaller geometry tie-breaker).
    pub packed_tokens: u64,
}

impl AcceptanceProbeScore {
    /// Strict comparison implementing Hyperflare's tie-breaking order:
    /// higher `improvement_per_ms`, then lower `min_added_weight`, then shorter `duration_ms`,
    /// then smaller `packed_tokens`.
    pub fn is_better_than(&self, other: &Self) -> bool {
        if (self.improvement_per_ms - other.improvement_per_ms).abs() > 1e-12 {
            return self.improvement_per_ms > other.improvement_per_ms;
        }
        if (self.min_added_weight - other.min_added_weight).abs() > 1e-12 {
            return self.min_added_weight < other.min_added_weight;
        }
        if (self.duration_ms - other.duration_ms).abs() > 1e-12 {
            return self.duration_ms < other.duration_ms;
        }
        self.packed_tokens < other.packed_tokens
    }
}
