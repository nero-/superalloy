//! Speculative prefix-survival estimation (`helios/src/scheduler/speculation.rs`).
//!
//! - Population prior begins at `0.5^d` for draft depth `d >= 1` and updates with EMA weight `1/64`.
//! - Per-request survival profiles start with weight `2.0`, cap at `128.0`, and age with a
//!   half-life of `128` generated tokens.
//! - Supports both binary accepted/rejected observations and exact `completion_speculative_survival`
//!   cumulative probabilities.

/// Maximum tracked speculative draft depth (`T - 1`, generous upper bound 16).
pub const MAX_DRAFT_DEPTH: usize = 16;
/// Population EMA smoothing weight (`1 / 64`).
pub const POPULATION_EMA_WEIGHT: f64 = 1.0 / 64.0;
/// Initial per-request prior weight (`2.0`).
pub const INITIAL_WEIGHT: f64 = 2.0;
/// Maximum per-request accumulated weight (`128.0`).
pub const MAX_WEIGHT: f64 = 128.0;
/// Aging half-life in generated tokens (`128`).
pub const HALF_LIFE_TOKENS: f64 = 128.0;

/// Apply adaptive verification survival exponent `alpha` (`< 1.0` favors longer speculative prefixes).
#[inline]
pub fn survival_score(raw_survival: f64, alpha: f64) -> f64 {
    let s = raw_survival.clamp(0.0, 1.0);
    if (alpha - 1.0).abs() < 1e-9 {
        s
    } else {
        s.powf(alpha)
    }
}

/// Population-wide prefix-survival prior across all recent speculative traffic.
///
/// Starts from the geometric `0.5^d` prior with pseudo-count [`INITIAL_WEIGHT`] (`2.0`) and
/// uses exact conjugate Beta-Bernoulli warmup (`weight = 1 / min(count + 1, 64)`) so cold-start
/// servers adapt to a model's true draft quality in 2–3 steps while smoothly converging to
/// Hyperflare's steady-state `POPULATION_EMA_WEIGHT = 1/64`.
#[derive(Debug, Clone)]
pub struct PopulationPrior {
    /// `means[d]` is the population survival estimate for draft position `d + 1` (`d = 0..MAX_DRAFT_DEPTH`).
    means: [f64; MAX_DRAFT_DEPTH],
    /// Accumulated effective sample weight per draft depth, capped at `1 / POPULATION_EMA_WEIGHT = 64.0`.
    counts: [f64; MAX_DRAFT_DEPTH],
}

impl Default for PopulationPrior {
    fn default() -> Self {
        Self::new()
    }
}

impl PopulationPrior {
    pub fn new() -> Self {
        let mut means = [0.0; MAX_DRAFT_DEPTH];
        for (i, slot) in means.iter_mut().enumerate() {
            *slot = 0.5f64.powi((i + 1) as i32);
        }
        Self {
            means,
            counts: [INITIAL_WEIGHT; MAX_DRAFT_DEPTH],
        }
    }

    #[inline]
    pub fn survival_at(&self, depth_idx: usize) -> f64 {
        self.means.get(depth_idx).copied().unwrap_or(0.0)
    }

    /// Update population prior with one observed prefix survival value at `depth_idx` (0-based).
    pub fn observe(&mut self, depth_idx: usize, value: f64) {
        if let Some(slot) = self.means.get_mut(depth_idx) {
            let clamped = value.clamp(0.0, 1.0);
            let max_count = 1.0 / POPULATION_EMA_WEIGHT;
            let new_count = (self.counts[depth_idx] + 1.0).min(max_count);
            let alpha = 1.0 / new_count;
            *slot = (1.0 - alpha) * (*slot) + alpha * clamped;
            self.counts[depth_idx] = new_count;
        }
    }
}

/// Per-request speculative prefix-survival estimator.
#[derive(Debug, Clone)]
pub struct AcceptanceProfile {
    means: [f64; MAX_DRAFT_DEPTH],
    weights: [f64; MAX_DRAFT_DEPTH],
}

impl AcceptanceProfile {
    /// Initialize from the population prior (non-GPU-confidence models) with weight `2.0`.
    ///
    /// Floors each new request's initial survival estimate at an optimistic probe prior
    /// (`0.75^(d+1)`) so short/random warmup prompts (e.g. `max_tokens=16` needle checks)
    /// can never permanently starve future real prompts from probing speculative decode.
    pub fn from_population(pop: &PopulationPrior) -> Self {
        let mut means = pop.means;
        for (i, slot) in means.iter_mut().enumerate() {
            let probe_floor = 0.75f64.powi((i + 1) as i32);
            if *slot < probe_floor {
                *slot = probe_floor;
            }
        }
        Self {
            means,
            weights: [INITIAL_WEIGHT; MAX_DRAFT_DEPTH],
        }
    }

    /// Initialize from geometric `0.5^d` prior (GPU-confidence or copy-proposal models) with weight `2.0`.
    pub fn geometric() -> Self {
        let pop = PopulationPrior::new();
        Self::from_population(&pop)
    }

    #[inline]
    pub fn mean(&self, depth_idx: usize) -> f64 {
        self.means.get(depth_idx).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn weight(&self, depth_idx: usize) -> f64 {
        self.weights
            .get(depth_idx)
            .copied()
            .unwrap_or(INITIAL_WEIGHT)
    }

    /// Age accumulated weights by `generated_delta` committed output tokens (`half-life = 128`).
    pub fn age(&mut self, generated_delta: u64) {
        if generated_delta == 0 {
            return;
        }
        let decay = 0.5f64.powf((generated_delta as f64) / HALF_LIFE_TOKENS);
        for w in &mut self.weights {
            *w = (*w * decay).max(1e-6);
        }
    }

    /// Expected emitted tokens for verification width `W >= 1`:
    /// `1 + sum_{d=0..W-1} s_d^alpha`, capped by `max_emit`.
    pub fn expected_output(&self, width: usize, alpha: f64, max_emit: usize) -> f64 {
        if width == 0 || max_emit == 0 {
            return 0.0;
        }
        let mut expected = 1.0;
        let drafts = (width - 1).min(MAX_DRAFT_DEPTH);
        for d in 0..drafts {
            expected += survival_score(self.means[d], alpha);
        }
        expected.min(max_emit as f64)
    }

    /// Update from binary verification outcome: `accepted_drafts` out of `offered_drafts`,
    /// with optional `terminated` flag censoring unobserved suffixes beyond rejection/EOS.
    pub fn observe_binary(
        &mut self,
        offered_drafts: usize,
        accepted_drafts: usize,
        terminated: bool,
        pop: &mut PopulationPrior,
    ) {
        let offered = offered_drafts.min(MAX_DRAFT_DEPTH);
        let accepted = accepted_drafts.min(offered);
        // Accepted prefixes supply 1.0.
        for d in 0..accepted {
            self.update_depth(d, 1.0);
            pop.observe(d, 1.0);
        }
        // Rejection supplies 0.0 to longer offered prefixes (unless censored by termination).
        if !terminated && accepted < offered {
            for d in accepted..offered {
                self.update_depth(d, 0.0);
                pop.observe(d, 0.0);
            }
        }
    }

    /// Update from exact `completion_speculative_survival` cumulative probabilities.
    pub fn observe_survival(&mut self, survivals: &[f64], pop: &mut PopulationPrior) {
        for (d, &val) in survivals.iter().take(MAX_DRAFT_DEPTH).enumerate() {
            if val.is_finite() {
                let c = val.clamp(0.0, 1.0);
                self.update_depth(d, c);
                pop.observe(d, c);
            }
        }
    }

    fn update_depth(&mut self, d: usize, obs: f64) {
        let w = self.weights[d];
        let new_w = (w + 1.0).min(MAX_WEIGHT);
        self.means[d] = (self.means[d] * w + obs) / (w + 1.0);
        self.weights[d] = new_w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn population_prior_warms_up_then_converges_to_steady_state_ema() {
        let mut pop = PopulationPrior::new();
        let expected_floor: f64 = 1.0 + (1..=7).map(|d| 0.75f64.powi(d)).sum::<f64>();
        let initial_exp = AcceptanceProfile::from_population(&pop).expected_output(8, 1.0, 8);
        assert!((initial_exp - expected_floor).abs() < 1e-9);

        // Even after a string of short/unfriendly warmup prompts drives the population prior
        // to zero, a fresh request still starts at the optimistic probe floor so speculation
        // is never permanently starved.
        for _ in 0..16 {
            for d in 0..7 {
                pop.observe(d, 0.0);
            }
        }
        assert!(pop.survival_at(0) < 0.1);
        let floored_exp = AcceptanceProfile::from_population(&pop).expected_output(8, 1.0, 8);
        assert!((floored_exp - expected_floor).abs() < 1e-9);

        // Reset to fresh population prior and verify 3 strong speculative steps quickly raise
        // expected output past 5.0 tok/step.
        let mut pop = PopulationPrior::new();
        for _ in 0..3 {
            for d in 0..7 {
                pop.observe(d, 1.0);
            }
        }
        let warm_exp = AcceptanceProfile::from_population(&pop).expected_output(8, 1.0, 8);
        assert!(warm_exp > 5.0, "expected rapid warmup > 5.0, got {warm_exp}");

        // After 64 observations, step weight equals exact POPULATION_EMA_WEIGHT (1/64).
        for _ in 0..64 {
            pop.observe(0, 1.0);
        }
        let before = pop.survival_at(0);
        pop.observe(0, 0.0);
        let after = pop.survival_at(0);
        assert!((after - before * (1.0 - POPULATION_EMA_WEIGHT)).abs() < 1e-12);
    }

    #[test]
    fn adaptive_verification_alpha_scales_survival_monotonically() {
        let pop = PopulationPrior::new(); // geometric 0.5^d
        let profile = AcceptanceProfile::from_population(&pop);
        let exp_alpha_1 = profile.expected_output(6, 1.0, 6);
        let exp_alpha_half = profile.expected_output(6, 0.5, 6);
        let exp_alpha_2 = profile.expected_output(6, 2.0, 6);
        assert!(
            exp_alpha_half > exp_alpha_1 && exp_alpha_1 > exp_alpha_2,
            "expected alpha < 1.0 to favor speculation: alpha=0.5 ({exp_alpha_half}) > alpha=1.0 ({exp_alpha_1}) > alpha=2.0 ({exp_alpha_2})"
        );
        assert!((survival_score(0.25, 0.5) - 0.5).abs() < 1e-12);
        assert!((survival_score(0.25, 1.0) - 0.25).abs() < 1e-12);
    }
}
