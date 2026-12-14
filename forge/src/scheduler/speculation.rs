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

/// Population-wide prefix-survival prior across all recent speculative traffic.
#[derive(Debug, Clone)]
pub struct PopulationPrior {
    /// `means[d]` is the population survival estimate for draft position `d + 1` (`d = 0..MAX_DRAFT_DEPTH`).
    means: [f64; MAX_DRAFT_DEPTH],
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
        Self { means }
    }

    #[inline]
    pub fn survival_at(&self, depth_idx: usize) -> f64 {
        self.means.get(depth_idx).copied().unwrap_or(0.0)
    }

    /// Update population prior with one observed prefix survival value at `depth_idx` (0-based).
    pub fn observe(&mut self, depth_idx: usize, value: f64) {
        if let Some(slot) = self.means.get_mut(depth_idx) {
            let clamped = value.clamp(0.0, 1.0);
            *slot = (1.0 - POPULATION_EMA_WEIGHT) * (*slot) + POPULATION_EMA_WEIGHT * clamped;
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
    pub fn from_population(pop: &PopulationPrior) -> Self {
        Self {
            means: pop.means,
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
            let s = self.means[d].clamp(0.0, 1.0);
            expected += if (alpha - 1.0).abs() < 1e-9 {
                s
            } else {
                s.powf(alpha)
            };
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
