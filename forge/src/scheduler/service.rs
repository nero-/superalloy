//! Request service rates and linear utility-gradient prices (`helios/src/scheduler/service.rs`).
//!
//! For a request with smoothed token rate `x` (tokens/ms) and delivery rate `z` (deliveries/ms):
//! - prefill token price: `1 + f / x`
//! - output token price:  `beta + f / x`
//! - output delivery price: `g / z`
//!
//! Supports entropy-dual EWMA rate updates (`adaptation_ms`), visible delivery publication
//! correction (`published_output`), and projected copies for two-frame pipelined planning.

/// Per-request service rate history and last-interval correction state.
#[derive(Debug, Clone)]
pub struct RequestServiceState {
    /// Smoothed token service rate `x` (tokens / ms).
    pub token_rate_per_ms: f64,
    /// Smoothed visible delivery rate `z` (deliveries / ms); `None` until first decode delivery.
    pub delivery_rate_per_ms: Option<f64>,
    /// Last fence & interval recorded by `complete()` so `published_output()` can upgrade
    /// that interval's delivery count from `0` to `1` without rewinding later intervals.
    last_completed_fence: Option<u64>,
    last_interval_ms: f64,
    last_interval_is_decode: bool,
    last_interval_prev_delivery_rate: Option<f64>,
    last_interval_delivery_published: bool,
    /// Host timestamp (ns) of the last visible output publication (drives decode output age `A_i`).
    pub last_published_ns: u64,
}

impl RequestServiceState {
    pub fn new(admitted_ns: u64) -> Self {
        Self {
            token_rate_per_ms: 0.05, // Conservative initial positive floor (50 tok/s)
            delivery_rate_per_ms: None,
            last_completed_fence: None,
            last_interval_ms: 0.0,
            last_interval_is_decode: false,
            last_interval_prev_delivery_rate: None,
            last_interval_delivery_published: false,
            last_published_ns: admitted_ns,
        }
    }

    /// Prefill token price: `1 + token_fairness / x`.
    #[inline]
    pub fn prefill_token_price(&self, token_fairness: f64) -> f64 {
        1.0 + token_fairness / self.token_rate_per_ms.max(1e-6)
    }

    /// Output token price: `output_token_value + token_fairness / x`.
    #[inline]
    pub fn output_token_price(&self, output_token_value: f64, token_fairness: f64) -> f64 {
        output_token_value + token_fairness / self.token_rate_per_ms.max(1e-6)
    }

    /// Output delivery price: `delivery_fairness / z` (decoding requests only).
    #[inline]
    pub fn delivery_price(&self, delivery_fairness: f64) -> f64 {
        if delivery_fairness <= 0.0 {
            return 0.0;
        }
        let z = self.delivery_rate_per_ms.unwrap_or(0.06).max(1e-6);
        delivery_fairness / z
    }

    /// Record completed physical interval of `interval_ms` where this request earned
    /// `committed_tokens` (0 if unselected participant). Initially records `0` deliveries;
    /// `published_output()` corrects this to `1` when visible output is emitted.
    pub fn record_interval(
        &mut self,
        fence: u64,
        interval_ms: f64,
        committed_tokens: f64,
        is_decoding: bool,
        adaptation_ms: f64,
    ) {
        if interval_ms <= 0.0 {
            return;
        }
        let alpha = 1.0 - (-interval_ms / adaptation_ms.max(1.0)).exp();
        let inst_token_rate = committed_tokens / interval_ms;
        self.token_rate_per_ms =
            ((1.0 - alpha) * self.token_rate_per_ms + alpha * inst_token_rate).max(1e-6);

        self.last_completed_fence = Some(fence);
        self.last_interval_ms = interval_ms;
        self.last_interval_is_decode = is_decoding;
        self.last_interval_prev_delivery_rate = self.delivery_rate_per_ms;
        self.last_interval_delivery_published = false;

        if is_decoding {
            if let Some(prev_z) = self.delivery_rate_per_ms {
                self.delivery_rate_per_ms = Some(((1.0 - alpha) * prev_z).max(1e-6));
            }
        }
    }

    /// Correct the delivery update for `fence` from `0` to `1` visible delivery and reset
    /// host publication timestamp `now_ns`.
    pub fn published_output(&mut self, fence: u64, now_ns: u64, adaptation_ms: f64) {
        self.last_published_ns = now_ns;
        if !self.last_interval_is_decode
            || self.last_completed_fence != Some(fence)
            || self.last_interval_delivery_published
        {
            return;
        }
        self.last_interval_delivery_published = true;
        let dt = self.last_interval_ms.max(0.05);
        let inst_z = 1.0 / dt;
        let alpha = 1.0 - (-dt / adaptation_ms.max(1.0)).exp();
        self.delivery_rate_per_ms = Some(match self.last_interval_prev_delivery_rate {
            Some(prev) => ((1.0 - alpha) * prev + alpha * inst_z).max(1e-6),
            None => inst_z.max(1e-6),
        });
    }

    /// Return a projected copy of this service state after an in-flight queued frame finishes,
    /// without mutating observed history.
    pub fn projected(
        &self,
        expected_interval_ms: f64,
        expected_tokens: f64,
        expected_delivery: bool,
        projected_finish_ns: u64,
        adaptation_ms: f64,
    ) -> Self {
        let mut copy = self.clone();
        if expected_interval_ms > 0.0 {
            let alpha = 1.0 - (-expected_interval_ms / adaptation_ms.max(1.0)).exp();
            let inst_x = expected_tokens / expected_interval_ms;
            copy.token_rate_per_ms =
                ((1.0 - alpha) * copy.token_rate_per_ms + alpha * inst_x).max(1e-6);
            if expected_delivery {
                let inst_z = 1.0 / expected_interval_ms;
                copy.delivery_rate_per_ms = Some(match copy.delivery_rate_per_ms {
                    Some(prev) => ((1.0 - alpha) * prev + alpha * inst_z).max(1e-6),
                    None => inst_z.max(1e-6),
                });
                copy.last_published_ns = projected_finish_ns;
            }
        }
        copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_prefill_never_pollutes_delivery_rate() {
        let mut svc = RequestServiceState::new(0);
        // Simulate a 1,300 ms TerminalPrefill (is_decoding = false) that emits tok_0.
        svc.record_interval(1, 1_300.0, 2_049.0, false, 100.0);
        svc.published_output(1, 1_300_000_000, 100.0);
        assert!(
            svc.delivery_rate_per_ms.is_none(),
            "prefill interval must not set delivery_rate_per_ms (got {:?})",
            svc.delivery_rate_per_ms
        );
        // delivery_price stays at clean decode default (~66.7, NOT 4.0 / (1/1300) = 5200!).
        assert!((svc.delivery_price(4.0) - (4.0 / 0.06)).abs() < 1e-6);

        // Subsequent real decode interval (35 ms, is_decoding = true) updates delivery_rate_per_ms.
        svc.record_interval(2, 35.0, 4.0, true, 100.0);
        svc.published_output(2, 1_335_000_000, 100.0);
        let z = svc.delivery_rate_per_ms.expect("decode interval sets delivery_rate_per_ms");
        assert!((z - 1.0 / 35.0).abs() < 1e-6);
    }
}
