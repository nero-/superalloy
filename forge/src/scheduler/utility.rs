//! Value arithmetic, log-scaled stabilization, decode-age reference intervals, and exact
//! two-stage `(Prerequisite, Inference)` cohort prefix-sum solver (`helios/src/scheduler/utility.rs`).

/// Compute reference interval `sigma = K * fastest_ms_per_stream`.
#[inline]
pub fn reference_interval_ms(active_streams: usize, fastest_ms_per_stream: Option<f64>) -> f64 {
    if active_streams == 0 {
        return 0.0;
    }
    fastest_ms_per_stream.unwrap_or(0.0) * (active_streams as f64)
}

/// Core useful-work-per-second objective (`scheduling-runtime-design.md`):
/// `(expected_service + served_age_continuation) / T - (T / 2.0) * total_active_age_coeff`.
#[inline]
pub fn useful_value_rate(
    expected_service: f64,
    served_age_continuation: f64,
    duration_ms: f64,
    total_active_age_coeff: f64,
) -> f64 {
    if duration_ms <= 0.0 {
        return expected_service + served_age_continuation;
    }
    (expected_service + served_age_continuation) / duration_ms
        - 0.5 * duration_ms * total_active_age_coeff
}

/// Normalize a value score into `(scaled_value, log_scale)` so extreme prices remain finite
/// and comparable across a decision scope.
#[inline]
pub fn normalize_value_scale(raw_rate: f64) -> (f64, f64) {
    let abs = raw_rate.abs();
    if !abs.is_finite() || abs <= 1e6 {
        (raw_rate, 0.0)
    } else {
        let log_scale = abs.ln();
        let scale = log_scale.exp();
        (raw_rate / scale, log_scale)
    }
}

/// Exact two-stage `(Prerequisite, Inference)` cohort solver (`scheduling-runtime-design.md`):
///
/// Given sorted descending lane values:
/// - `newly_ready`: rows enabled by prerequisite that can run in the following inference graph
/// - `already_ready`: rows already ready for the following inference graph
/// - `terminal_fill`: terminal rows that can fill remaining prerequisite capacity
///
/// Sweeps `k` (number of newly ready rows served by the following graph, `1..=min(prereq_cap, follow_cap, newly_ready.len())`)
/// via O(n) prefix sums without enumerating exponential subsets.
#[derive(Debug, Clone)]
pub struct TwoStageSelection {
    pub newly_ready_indices: Vec<usize>,
    pub already_ready_indices: Vec<usize>,
    pub terminal_fill_indices: Vec<usize>,
    pub total_value: f64,
}

pub fn solve_two_stage_cohort(
    prereq_cap: usize,
    follow_cap: usize,
    newly_ready: &[(usize, f64)],
    already_ready: &[(usize, f64)],
    terminal_fill: &[(usize, f64)],
) -> Option<TwoStageSelection> {
    let max_k = prereq_cap.min(follow_cap).min(newly_ready.len());
    if max_k == 0 {
        return None;
    }

    let mut nr = newly_ready.to_vec();
    nr.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut ar = already_ready.to_vec();
    ar.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut tf = terminal_fill.to_vec();
    tf.sort_by(|a, b| b.1.total_cmp(&a.1));

    let prefix = |v: &[(usize, f64)]| -> Vec<f64> {
        let mut p = Vec::with_capacity(v.len() + 1);
        p.push(0.0);
        let mut acc = 0.0;
        for &(_, val) in v {
            acc += val;
            p.push(acc);
        }
        p
    };

    let p_nr = prefix(&nr);
    let p_ar = prefix(&ar);
    let p_tf = prefix(&tf);

    let mut best_k = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    let mut best_ar_count = 0usize;
    let mut best_tf_count = 0usize;

    for k in 1..=max_k {
        let ar_count = (follow_cap - k).min(ar.len());
        let tf_count = (prereq_cap - k).min(tf.len());
        let val = p_nr[k] + p_ar[ar_count] + p_tf[tf_count];
        if val > best_val + 1e-12
            || ((val - best_val).abs() <= 1e-12 && (k + tf_count) > (best_k + best_tf_count))
        {
            best_val = val;
            best_k = k;
            best_ar_count = ar_count;
            best_tf_count = tf_count;
        }
    }

    Some(TwoStageSelection {
        newly_ready_indices: nr[..best_k].iter().map(|&(idx, _)| idx).collect(),
        already_ready_indices: ar[..best_ar_count].iter().map(|&(idx, _)| idx).collect(),
        terminal_fill_indices: tf[..best_tf_count].iter().map(|&(idx, _)| idx).collect(),
        total_value: best_val,
    })
}
