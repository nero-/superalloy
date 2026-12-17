//! Cardinal-safe Prometheus metrics registry for `superalloy-forge` (`GET /metrics`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::executor::PoisonState;
use crate::scheduler::policy::SelectionReason;
use crate::scheduler::SchedulerMetricsSnapshot;

/// Atomic, lock-free Prometheus counters & gauges shared across the worker and Axum routes.
#[derive(Debug)]
pub struct ForgeMetrics {
    pub constrained_max_inflight: Arc<AtomicU64>,
    pub kv_pages_total: AtomicU64,
    pub kv_pages_used: AtomicU64,
    pub kv_used_bytes: AtomicU64,
    pub prefix_hits_total: AtomicU64,
    pub prefix_misses_total: AtomicU64,
    pub prefix_cache_reused_tokens_total: AtomicU64,
    pub temper_restores_total: AtomicU64,
    pub temper_spills_total: AtomicU64,
    pub preemptions_total: AtomicU64,
    pub requests_active: AtomicU64,
    pub requests_queued: AtomicU64,
    pub requests_completed_total: AtomicU64,
    pub requests_failed_total: AtomicU64,
    pub tokens_prompt_total: AtomicU64,
    pub tokens_generated_total: AtomicU64,
    pub prefill_tokens_total: AtomicU64,
    pub decode_tokens_total: AtomicU64,
    pub speculative_steps_total: AtomicU64,
    pub speculative_drafted_tokens_total: AtomicU64,
    pub speculative_accepted_tokens_total: AtomicU64,
    pub residency_allocated_bytes: AtomicU64,
    pub sched_exec_ordinary_total: AtomicU64,
    pub sched_exec_discovery_total: AtomicU64,
    pub sched_exec_timing_refresh_total: AtomicU64,
    pub sched_exec_acceptance_learning_total: AtomicU64,
    pub sched_ns_ordinary_total: AtomicU64,
    pub sched_ns_discovery_total: AtomicU64,
    pub sched_ns_timing_refresh_total: AtomicU64,
    pub sched_ns_acceptance_learning_total: AtomicU64,
}

impl ForgeMetrics {
    pub fn new(
        constrained_max_inflight: Arc<AtomicU64>,
        kv_pages_total: u32,
        residency_allocated_bytes: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            constrained_max_inflight,
            kv_pages_total: AtomicU64::new(u64::from(kv_pages_total)),
            kv_pages_used: AtomicU64::new(0),
            kv_used_bytes: AtomicU64::new(0),
            prefix_hits_total: AtomicU64::new(0),
            prefix_misses_total: AtomicU64::new(0),
            prefix_cache_reused_tokens_total: AtomicU64::new(0),
            temper_restores_total: AtomicU64::new(0),
            temper_spills_total: AtomicU64::new(0),
            preemptions_total: AtomicU64::new(0),
            requests_active: AtomicU64::new(0),
            requests_queued: AtomicU64::new(0),
            requests_completed_total: AtomicU64::new(0),
            requests_failed_total: AtomicU64::new(0),
            tokens_prompt_total: AtomicU64::new(0),
            tokens_generated_total: AtomicU64::new(0),
            prefill_tokens_total: AtomicU64::new(0),
            decode_tokens_total: AtomicU64::new(0),
            speculative_steps_total: AtomicU64::new(0),
            speculative_drafted_tokens_total: AtomicU64::new(0),
            speculative_accepted_tokens_total: AtomicU64::new(0),
            residency_allocated_bytes: AtomicU64::new(residency_allocated_bytes),
            sched_exec_ordinary_total: AtomicU64::new(0),
            sched_exec_discovery_total: AtomicU64::new(0),
            sched_exec_timing_refresh_total: AtomicU64::new(0),
            sched_exec_acceptance_learning_total: AtomicU64::new(0),
            sched_ns_ordinary_total: AtomicU64::new(0),
            sched_ns_discovery_total: AtomicU64::new(0),
            sched_ns_timing_refresh_total: AtomicU64::new(0),
            sched_ns_acceptance_learning_total: AtomicU64::new(0),
        })
    }

    pub fn update_scheduler_snapshot(&self, snap: SchedulerMetricsSnapshot) {
        self.requests_active
            .store(snap.active_requests as u64, Ordering::Relaxed);
        self.requests_queued
            .store(snap.queued_requests as u64, Ordering::Relaxed);
        self.kv_pages_total
            .store(u64::from(snap.kv_pages_total), Ordering::Relaxed);
        self.kv_pages_used
            .store(u64::from(snap.kv_pages_used), Ordering::Relaxed);
        self.kv_used_bytes
            .store(snap.kv_used_bytes, Ordering::Relaxed);
        self.prefix_hits_total
            .store(snap.prefix_hits_total, Ordering::Relaxed);
        self.prefix_misses_total
            .store(snap.prefix_misses_total, Ordering::Relaxed);
        self.prefix_cache_reused_tokens_total
            .store(snap.prefix_cache_reused_tokens_total, Ordering::Relaxed);
        self.prefill_tokens_total
            .store(snap.prefill_tokens_total, Ordering::Relaxed);
        self.decode_tokens_total
            .store(snap.decode_tokens_total, Ordering::Relaxed);
        self.speculative_steps_total
            .store(snap.speculative_steps_total, Ordering::Relaxed);
        self.speculative_drafted_tokens_total
            .store(snap.speculative_drafted_tokens_total, Ordering::Relaxed);
        self.speculative_accepted_tokens_total
            .store(snap.speculative_accepted_tokens_total, Ordering::Relaxed);
        self.temper_restores_total
            .store(snap.temper_restores_total, Ordering::Relaxed);
        self.temper_spills_total
            .store(snap.temper_spills_total, Ordering::Relaxed);
        self.preemptions_total
            .store(snap.preemptions_total, Ordering::Relaxed);
    }

    pub fn record_execution(&self, reason: SelectionReason, duration_ns: u64) {
        match reason {
            SelectionReason::Ordinary => {
                self.sched_exec_ordinary_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_ordinary_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::Discovery => {
                self.sched_exec_discovery_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_discovery_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::TimingRefresh => {
                self.sched_exec_timing_refresh_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_timing_refresh_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
            SelectionReason::AcceptanceLearning => {
                self.sched_exec_acceptance_learning_total
                    .fetch_add(1, Ordering::Relaxed);
                self.sched_ns_acceptance_learning_total
                    .fetch_add(duration_ns, Ordering::Relaxed);
            }
        }
    }

    /// Format all cardinal-safe Prometheus metrics in exposition format 0.0.4.
    pub fn render_prometheus(&self, poison: &PoisonState) -> String {
        let poisoned_val = u64::from(poison.is_poisoned());
        let active_reqs = self.requests_active.load(Ordering::Relaxed);
        format!(
            "# HELP superalloy_constrained_max_inflight Maximum in-flight frames observed during constrained execution (must be <= 1)\n\
             # TYPE superalloy_constrained_max_inflight gauge\n\
             superalloy_constrained_max_inflight {}\n\
             # HELP superalloy_kv_pages_used Currently allocated logical KV pages\n\
             # TYPE superalloy_kv_pages_used gauge\n\
             superalloy_kv_pages_used {}\n\
             # HELP superalloy_kv_pages_total Total dynamic KV pages in the pool\n\
             # TYPE superalloy_kv_pages_total gauge\n\
             superalloy_kv_pages_total {}\n\
             # HELP superalloy_kv_used_bytes Currently allocated KV cache bytes\n\
             # TYPE superalloy_kv_used_bytes gauge\n\
             superalloy_kv_used_bytes {}\n\
             # HELP superalloy_prefix_hits_total Total prefix cache hits\n\
             # TYPE superalloy_prefix_hits_total counter\n\
             superalloy_prefix_hits_total {}\n\
             # HELP superalloy_prefix_misses_total Total prefix cache misses\n\
             # TYPE superalloy_prefix_misses_total counter\n\
             superalloy_prefix_misses_total {}\n\
             # HELP superalloy_prefix_cache_reused_tokens_total Total prompt tokens satisfied from prefix cache\n\
             # TYPE superalloy_prefix_cache_reused_tokens_total counter\n\
             superalloy_prefix_cache_reused_tokens_total {}\n\
             # HELP superalloy_temper_restores_total Total NVMe temper prefix restores completed\n\
             # TYPE superalloy_temper_restores_total counter\n\
             superalloy_temper_restores_total {}\n\
             # HELP superalloy_temper_spills_total Total NVMe temper prefix spills committed\n\
             # TYPE superalloy_temper_spills_total counter\n\
             superalloy_temper_spills_total {}\n\
             # HELP superalloy_executor_poisoned 1 if the GPU executor is permanently poisoned\n\
             # TYPE superalloy_executor_poisoned gauge\n\
             superalloy_executor_poisoned {}\n\
             # HELP superalloy_active_requests Currently active resident requests\n\
             # TYPE superalloy_active_requests gauge\n\
             superalloy_active_requests {}\n\
             # HELP superalloy_requests_active Currently active resident requests\n\
             # TYPE superalloy_requests_active gauge\n\
             superalloy_requests_active {}\n\
             # HELP superalloy_requests_queued Currently queued waiting requests\n\
             # TYPE superalloy_requests_queued gauge\n\
             superalloy_requests_queued {}\n\
             # HELP superalloy_requests_completed_total Total completed requests\n\
             # TYPE superalloy_requests_completed_total counter\n\
             superalloy_requests_completed_total {}\n\
             # HELP superalloy_requests_failed_total Total failed requests\n\
             # TYPE superalloy_requests_failed_total counter\n\
             superalloy_requests_failed_total {}\n\
             # HELP superalloy_tokens_prompt_total Total prompt tokens processed\n\
             # TYPE superalloy_tokens_prompt_total counter\n\
             superalloy_tokens_prompt_total {}\n\
             # HELP superalloy_tokens_generated_total Total output tokens generated\n\
             # TYPE superalloy_tokens_generated_total counter\n\
             superalloy_tokens_generated_total {}\n\
             # HELP superalloy_prefill_tokens_total Total prefill prompt tokens executed on GPU\n\
             # TYPE superalloy_prefill_tokens_total counter\n\
             superalloy_prefill_tokens_total {}\n\
             # HELP superalloy_decode_tokens_total Total decode and speculative output tokens emitted\n\
             # TYPE superalloy_decode_tokens_total counter\n\
             superalloy_decode_tokens_total {}\n\
             # HELP superalloy_speculative_steps_total Total speculative verification steps executed\n\
             # TYPE superalloy_speculative_steps_total counter\n\
             superalloy_speculative_steps_total {}\n\
             # HELP superalloy_speculative_drafted_tokens_total Total speculative draft tokens proposed\n\
             # TYPE superalloy_speculative_drafted_tokens_total counter\n\
             superalloy_speculative_drafted_tokens_total {}\n\
             # HELP superalloy_speculative_accepted_tokens_total Total tokens accepted in speculative steps\n\
             # TYPE superalloy_speculative_accepted_tokens_total counter\n\
             superalloy_speculative_accepted_tokens_total {}\n\
             # HELP superalloy_residency_allocated_bytes Total bytes pinned in Metal 4 MTLResidencySet\n\
             # TYPE superalloy_residency_allocated_bytes gauge\n\
             superalloy_residency_allocated_bytes {}\n\
             # HELP superalloy_scheduler_executions_total Total scheduled program executions by reason\n\
             # TYPE superalloy_scheduler_executions_total counter\n\
             superalloy_scheduler_executions_total{{reason=\"ordinary\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"discovery\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"timing_refresh\"}} {}\n\
             superalloy_scheduler_executions_total{{reason=\"acceptance_learning\"}} {}\n\
             # HELP superalloy_scheduler_execution_nanoseconds_total Total scheduled GPU execution nanoseconds by reason\n\
             # TYPE superalloy_scheduler_execution_nanoseconds_total counter\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"ordinary\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"discovery\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"timing_refresh\"}} {}\n\
             superalloy_scheduler_execution_nanoseconds_total{{reason=\"acceptance_learning\"}} {}\n",
            self.constrained_max_inflight.load(Ordering::Acquire),
            self.kv_pages_used.load(Ordering::Relaxed),
            self.kv_pages_total.load(Ordering::Relaxed),
            self.kv_used_bytes.load(Ordering::Relaxed),
            self.prefix_hits_total.load(Ordering::Relaxed),
            self.prefix_misses_total.load(Ordering::Relaxed),
            self.prefix_cache_reused_tokens_total.load(Ordering::Relaxed),
            self.temper_restores_total.load(Ordering::Relaxed),
            self.temper_spills_total.load(Ordering::Relaxed),
            poisoned_val,
            active_reqs,
            active_reqs,
            self.requests_queued.load(Ordering::Relaxed),
            self.requests_completed_total.load(Ordering::Relaxed),
            self.requests_failed_total.load(Ordering::Relaxed),
            self.tokens_prompt_total.load(Ordering::Relaxed),
            self.tokens_generated_total.load(Ordering::Relaxed),
            self.prefill_tokens_total.load(Ordering::Relaxed),
            self.decode_tokens_total.load(Ordering::Relaxed),
            self.speculative_steps_total.load(Ordering::Relaxed),
            self.speculative_drafted_tokens_total.load(Ordering::Relaxed),
            self.speculative_accepted_tokens_total.load(Ordering::Relaxed),
            self.residency_allocated_bytes.load(Ordering::Relaxed),
            self.sched_exec_ordinary_total.load(Ordering::Relaxed),
            self.sched_exec_discovery_total.load(Ordering::Relaxed),
            self.sched_exec_timing_refresh_total.load(Ordering::Relaxed),
            self.sched_exec_acceptance_learning_total.load(Ordering::Relaxed),
            self.sched_ns_ordinary_total.load(Ordering::Relaxed),
            self.sched_ns_discovery_total.load(Ordering::Relaxed),
            self.sched_ns_timing_refresh_total.load(Ordering::Relaxed),
            self.sched_ns_acceptance_learning_total.load(Ordering::Relaxed),
        )
    }
}
