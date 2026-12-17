use crate::models::SummaryStats;

/// Compute full summary stats including min, mean, stddev, p50, p75, p95, p99, max.
/// Filters out non-finite values so NaN/Inf cannot corrupt reports.
pub fn summarize(values: &[f64]) -> SummaryStats {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return SummaryStats::default();
    }
    clean.sort_by(|a, b| a.total_cmp(b));
    let n = clean.len();
    let sum: f64 = clean.iter().sum();
    let mean = sum / n as f64;
    let variance = if n > 1 {
        clean.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64
    } else {
        0.0
    };

    SummaryStats {
        count: n,
        min: clean[0],
        mean,
        stddev: variance.sqrt(),
        p50: percentile_sorted(&clean, 50.0),
        p75: percentile_sorted(&clean, 75.0),
        p95: percentile_sorted(&clean, 95.0),
        p99: percentile_sorted(&clean, 99.0),
        max: clean[n - 1],
    }
}

/// Linear-interpolated percentile (NIST / R-7 method) over a non-empty sorted slice.
pub fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    if sorted.len() == 1 {
        return sorted[0];
    }
    let clamped = p.clamp(0.0, 100.0);
    let rank = (clamped / 100.0) * (sorted.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    let frac = rank - lo as f64;
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes the exact maximum rate (events * weight_per_event / window_s) over any continuous
/// `window_s` sliding window of event timestamps (in seconds).
///
/// Requires total active span >= `window_s` so short bursts (< 1s) cannot extrapolate artificial peaks;
/// for spans shorter than `window_s`, falls back to the actual span average when span > 0.05s.
pub fn peak_window_rate(
    timestamps_s: &[f64],
    weight_per_event: f64,
    window_s: f64,
) -> Option<f64> {
    if timestamps_s.len() < 2 || window_s <= 0.0 || weight_per_event <= 0.0 {
        return None;
    }
    let mut ts: Vec<f64> = timestamps_s
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.len() < 2 {
        return None;
    }
    ts.sort_by(|a, b| a.total_cmp(b));
    let span = ts[ts.len() - 1] - ts[0];
    if span <= 0.05 {
        return None;
    }
    if span < window_s {
        return Some(((ts.len() - 1) as f64 * weight_per_event) / span);
    }

    let mut left = 0usize;
    let mut best_count = 0usize;
    for right in 0..ts.len() {
        while ts[right] - ts[left] >= window_s {
            left += 1;
        }
        let in_window = right - left + 1;
        if in_window > best_count {
            best_count = in_window;
        }
    }
    Some((best_count as f64 * weight_per_event) / window_s)
}

/// Computes the peak rate over ~`window_s` from periodic monotonic counter snapshots `(t_s, count)`.
pub fn peak_counter_window_rate(samples: &[(f64, u64)], window_s: f64) -> Option<f64> {
    if samples.len() < 2 || window_s <= 0.0 {
        return None;
    }
    let mut best: Option<f64> = None;
    for i in 0..samples.len() {
        for j in (i + 1)..samples.len() {
            let dt = samples[j].0 - samples[i].0;
            if dt < window_s * 0.85 {
                continue;
            }
            let delta = samples[j].1.saturating_sub(samples[i].1);
            let rate = delta as f64 / dt;
            best = Some(best.map_or(rate, |b| b.max(rate)));
            if dt >= window_s * 1.5 {
                break;
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarizes_percentiles_and_max_accurately() {
        let data: Vec<f64> = (1..=100).map(|x| x as f64).collect();
        let s = summarize(&data);
        assert_eq!(s.count, 100);
        assert_eq!(s.min, 1.0);
        assert_eq!(s.max, 100.0);
        assert!((s.mean - 50.5).abs() < 1e-6);
        assert!((s.p50 - 50.5).abs() < 1e-6);
        assert!((s.p95 - 95.05).abs() < 1e-6);
        assert!((s.p99 - 99.01).abs() < 1e-6);
    }

    #[test]
    fn empty_and_single_values_do_not_panic() {
        assert_eq!(summarize(&[]).count, 0);
        let one = summarize(&[42.5]);
        assert_eq!(one.min, 42.5);
        assert_eq!(one.max, 42.5);
        assert_eq!(one.p99, 42.5);
        assert_eq!(one.stddev, 0.0);
    }

    #[test]
    fn computes_exact_1s_sliding_window_peak() {
        let mut ts = Vec::new();
        for i in 0..20 {
            ts.push(i as f64 * 0.1);
        }
        for i in 0..=50 {
            ts.push(2.0 + i as f64 * 0.02);
        }
        for i in 1..=10 {
            ts.push(3.0 + i as f64 * 0.1);
        }
        let peak = peak_window_rate(&ts, 1.0, 1.0).unwrap();
        assert!((49.0..=51.0).contains(&peak), "unexpected peak {peak}");
    }
}
