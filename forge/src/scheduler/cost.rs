//! Median-of-9 GPU duration estimator with 30 s staleness TTL (`helios/src/scheduler/cost.rs`).
//!
//! - Native estimates start at `0` (indeterminate = discovery candidate).
//! - Keyed strictly by physical geometry `(kind, B, W, D, prefill_capacity, P)`.
//! - Fresh updates keep a sliding window of up to 9 positive GPU samples and compute the
//!   exact median (averaging the middle pair when an even count < 9 is present).
//! - After `estimate_ttl_ns` (default 30 s) without a valid observation, an entry becomes stale:
//!   its measured cost remains available for ranking & normalization, while the next valid
//!   observation replaces its window directly. Elapsed time NEVER turns a measured entry unknown.

use std::collections::{HashMap, VecDeque};

use superalloy_ingot::proto::{GraphContract, ProgramKind};

/// Default duration estimate staleness TTL: 30 seconds.
pub const DEFAULT_ESTIMATE_TTL_NS: u64 = 30_000_000_000;
/// Sliding sample window size for median-of-9 duration estimation.
pub const MEDIAN_WINDOW_SIZE: usize = 9;

/// Physical program identity key for cost estimation (active row count never alters identity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GraphCostKey {
    pub kind: ProgramKind,
    pub batch_capacity: u64,
    pub token_capacity: u64,
    pub draft_tokens: u32,
    pub prefill_capacity: u64,
    pub packed_token_capacity: u64,
}

impl GraphCostKey {
    pub fn from_contract(g: &GraphContract) -> Self {
        Self {
            kind: ProgramKind::try_from(g.kind).unwrap_or(ProgramKind::Unspecified),
            batch_capacity: g.batch_capacity,
            token_capacity: g.token_capacity,
            draft_tokens: g.draft_tokens.unwrap_or(0),
            prefill_capacity: g.prefill_capacity,
            packed_token_capacity: g.packed_token_capacity,
        }
    }
}

/// Freshness state of a duration entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimateFreshness {
    Unknown,
    Fresh,
    Stale,
}

#[derive(Debug, Clone)]
pub struct CostEntry {
    pub estimated_duration_ns: u64,
    samples: VecDeque<u64>,
    pub last_observed_ns: Option<u64>,
    pub last_attempt_ns: Option<u64>,
}

impl Default for CostEntry {
    fn default() -> Self {
        Self {
            estimated_duration_ns: 0,
            samples: VecDeque::with_capacity(MEDIAN_WINDOW_SIZE),
            last_observed_ns: None,
            last_attempt_ns: None,
        }
    }
}

impl CostEntry {
    pub fn freshness(&self, now_ns: u64, ttl_ns: u64) -> EstimateFreshness {
        if self.estimated_duration_ns == 0 {
            return EstimateFreshness::Unknown;
        }
        match self.last_observed_ns {
            Some(ts) if now_ns.saturating_sub(ts) <= ttl_ns => EstimateFreshness::Fresh,
            _ => EstimateFreshness::Stale,
        }
    }

    pub fn last_activity_ns(&self) -> u64 {
        match (self.last_observed_ns, self.last_attempt_ns) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => 0,
        }
    }

    pub fn record_attempt(&mut self, now_ns: u64) {
        self.last_attempt_ns = Some(now_ns);
    }

    /// Record a positive GPU replay duration sample (with readiness stall already subtracted).
    /// Zero samples are ignored and never mark an entry fresh.
    pub fn observe(&mut self, duration_ns: u64, now_ns: u64, ttl_ns: u64) {
        if duration_ns == 0 {
            return;
        }
        let was_stale = self.freshness(now_ns, ttl_ns) == EstimateFreshness::Stale;
        if self.estimated_duration_ns == 0 || was_stale {
            self.samples.clear();
            self.samples.push_back(duration_ns);
            self.estimated_duration_ns = duration_ns;
        } else {
            if self.samples.len() == MEDIAN_WINDOW_SIZE {
                self.samples.pop_front();
            }
            self.samples.push_back(duration_ns);
            self.estimated_duration_ns = compute_median_ns(&self.samples);
        }
        self.last_observed_ns = Some(now_ns);
    }
}

/// Compute exact median of 1..=9 positive samples, averaging the middle pair for even counts.
pub fn compute_median_ns(samples: &VecDeque<u64>) -> u64 {
    if samples.is_empty() {
        return 0;
    }
    let mut sorted: Vec<u64> = samples.iter().copied().collect();
    sorted.sort_unstable();
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        let lo = sorted[n / 2 - 1] as u128;
        let hi = sorted[n / 2] as u128;
        ((lo + hi) / 2) as u64
    }
}

/// Physical program duration catalog owned by [`crate::scheduler::UsefulWorkScheduler`].
#[derive(Debug, Clone)]
pub struct CostCatalog {
    ttl_ns: u64,
    entries: HashMap<GraphCostKey, CostEntry>,
}

impl CostCatalog {
    pub fn new(ttl_ns: u64) -> Self {
        Self {
            ttl_ns,
            entries: HashMap::new(),
        }
    }

    pub fn ttl_ns(&self) -> u64 {
        self.ttl_ns
    }

    pub fn set_ttl_ns(&mut self, ttl_ns: u64) {
        self.ttl_ns = ttl_ns;
    }

    /// Register a physical program key starting at `estimated_duration_ns = 0` (indeterminate).
    pub fn register(&mut self, key: GraphCostKey) {
        self.entries.entry(key).or_default();
    }

    /// Seed an explicit estimate (for unit tests and replay simulations).
    pub fn seed_estimate(&mut self, key: GraphCostKey, duration_ns: u64, now_ns: u64) {
        let e = self.entries.entry(key).or_default();
        e.observe(duration_ns, now_ns, self.ttl_ns);
    }

    pub fn get(&self, key: &GraphCostKey) -> Option<&CostEntry> {
        self.entries.get(key)
    }

    pub fn estimated_ms(&self, key: &GraphCostKey) -> Option<f64> {
        let ns = self.entries.get(key)?.estimated_duration_ns;
        if ns == 0 {
            None
        } else {
            Some((ns as f64) / 1_000_000.0)
        }
    }

    pub fn freshness(&self, key: &GraphCostKey, now_ns: u64) -> EstimateFreshness {
        self.entries
            .get(key)
            .map(|e| e.freshness(now_ns, self.ttl_ns))
            .unwrap_or(EstimateFreshness::Unknown)
    }

    pub fn record_attempt(&mut self, key: GraphCostKey, now_ns: u64) {
        self.entries.entry(key).or_default().record_attempt(now_ns);
    }

    /// Record a completed GPU replay observation, subtracting any exposed readiness stall.
    pub fn observe(
        &mut self,
        key: GraphCostKey,
        raw_gpu_duration_ns: u64,
        readiness_stall_ns: u64,
        now_ns: u64,
    ) {
        let net_ns = raw_gpu_duration_ns.saturating_sub(readiness_stall_ns);
        if net_ns == 0 {
            return;
        }
        self.entries
            .entry(key)
            .or_default()
            .observe(net_ns, now_ns, self.ttl_ns);
    }

    /// Fastest batch-feasible measured delivery interval `min(T_ms / min(B, k))` across
    /// decode / speculative / mixed programs.
    pub fn fastest_delivery_ms_per_stream(&self, active_decoders: usize) -> Option<f64> {
        if active_decoders == 0 {
            return None;
        }
        let mut best: Option<f64> = None;
        for (key, entry) in &self.entries {
            if entry.estimated_duration_ns == 0 {
                continue;
            }
            if !matches!(
                key.kind,
                ProgramKind::Decode | ProgramKind::Speculative | ProgramKind::Mixed
            ) {
                continue;
            }
            let b = (key.batch_capacity as usize).max(1);
            let denom = b.min(active_decoders) as f64;
            let rate = ((entry.estimated_duration_ns as f64) / 1_000_000.0) / denom;
            best = Some(match best {
                Some(cur) => cur.min(rate),
                None => rate,
            });
        }
        best
    }

    /// Fastest batch-feasible measured snapshot interval `min(T_ms / min(B, k))`.
    pub fn fastest_snapshot_ms_per_stream(&self, pending_terminals: usize) -> Option<f64> {
        if pending_terminals == 0 {
            return None;
        }
        let mut best: Option<f64> = None;
        for (key, entry) in &self.entries {
            if entry.estimated_duration_ns == 0 || key.kind != ProgramKind::Snapshot {
                continue;
            }
            let b = (key.batch_capacity as usize).max(1);
            let denom = b.min(pending_terminals) as f64;
            let rate = ((entry.estimated_duration_ns as f64) / 1_000_000.0) / denom;
            best = Some(match best {
                Some(cur) => cur.min(rate),
                None => rate,
            });
        }
        best
    }
}
