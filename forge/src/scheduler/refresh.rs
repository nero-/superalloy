//! Funded exploration ledgers (`helios/src/scheduler/refresh.rs`).
//!
//! - Timing-refresh ledger: ordinary completions earn `0.002 / 0.998` of credited duration,
//!   capped at `5 ms`. Full credit (`>= 5 ms`) permits one stale alternative to displace the
//!   ordinary measured winner. Idle clears positive credit and preserves debt.
//! - Acceptance-learning ledger: ordinary completions earn `0.01 / 0.99` of raw execution time,
//!   capped at `5 ms`. Timing refresh takes precedence; only one probe episode can be active.

/// Credit cap in nanoseconds (`5 ms`).
pub const EXPLORATION_CREDIT_CAP_NS: f64 = 5_000_000.0;
/// Timing-refresh earning ratio: `0.002 / 0.998`.
pub const TIMING_REFRESH_RATIO: f64 = 0.002 / 0.998;
/// Acceptance-learning earning ratio: `0.01 / 0.99`.
pub const ACCEPTANCE_LEARNING_RATIO: f64 = 0.01 / 0.99;

/// Single exploration credit ledger enforcing `P <= ratio * O + D` with debt preservation on idle.
#[derive(Debug, Clone)]
pub struct ExplorationLedger {
    ratio: f64,
    cap_ns: f64,
    credit_ns: f64,
    episode_active: bool,
}

impl ExplorationLedger {
    pub fn new(ratio: f64, cap_ns: f64) -> Self {
        Self {
            ratio,
            cap_ns,
            credit_ns: 0.0,
            episode_active: false,
        }
    }

    #[inline]
    pub fn credit_ns(&self) -> f64 {
        self.credit_ns
    }

    #[inline]
    pub fn is_episode_active(&self) -> bool {
        self.episode_active
    }

    /// True when no probe episode is active and full credit (`>= cap_ns`) is available.
    #[inline]
    pub fn has_full_credit(&self) -> bool {
        !self.episode_active && self.credit_ns >= self.cap_ns
    }

    /// Earn credit from an ordinary execution interval (`credited_ns`).
    pub fn earn(&mut self, credited_ns: u64) {
        if credited_ns == 0 {
            return;
        }
        let delta = (credited_ns as f64) * self.ratio;
        self.credit_ns = (self.credit_ns + delta).min(self.cap_ns);
    }

    /// Begin a funded probe episode.
    pub fn start_episode(&mut self) {
        self.episode_active = true;
    }

    /// Pay for a completed probe episode (may incur debt below 0.0) and close the episode.
    pub fn finish_episode(&mut self, actual_duration_ns: u64) {
        self.credit_ns -= actual_duration_ns as f64;
        self.episode_active = false;
    }

    /// Idle discards positive credit while preserving any incurred debt.
    pub fn on_idle(&mut self) {
        if self.credit_ns > 0.0 {
            self.credit_ns = 0.0;
        }
        self.episode_active = false;
    }
}

/// Pair of independent ledgers: timing refresh (takes precedence) + acceptance learning.
#[derive(Debug, Clone)]
pub struct RefreshLedgers {
    pub timing: ExplorationLedger,
    pub acceptance: ExplorationLedger,
}

impl Default for RefreshLedgers {
    fn default() -> Self {
        Self::new()
    }
}

impl RefreshLedgers {
    pub fn new() -> Self {
        Self {
            timing: ExplorationLedger::new(TIMING_REFRESH_RATIO, EXPLORATION_CREDIT_CAP_NS),
            acceptance: ExplorationLedger::new(ACCEPTANCE_LEARNING_RATIO, EXPLORATION_CREDIT_CAP_NS),
        }
    }

    pub fn any_episode_active(&self) -> bool {
        self.timing.is_episode_active() || self.acceptance.is_episode_active()
    }

    pub fn can_refresh_timing(&self) -> bool {
        !self.any_episode_active() && self.timing.has_full_credit()
    }

    pub fn can_probe_acceptance(&self) -> bool {
        // Timing refresh takes precedence; only one probe episode may be active.
        !self.any_episode_active()
            && !self.timing.has_full_credit()
            && self.acceptance.has_full_credit()
    }

    /// Credit ordinary execution duration to both ledgers.
    pub fn record_ordinary(&mut self, credited_timing_ns: u64, raw_duration_ns: u64) {
        self.timing.earn(credited_timing_ns);
        self.acceptance.earn(raw_duration_ns);
    }

    pub fn on_idle(&mut self) {
        self.timing.on_idle();
        self.acceptance.on_idle();
    }
}
