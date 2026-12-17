//! `UsefulWorkScheduler`: Complete request lifecycle, head-of-line-nonblocking KV-byte +
//! `SnapshotId` admission, 1-page-ahead growth, memory-repair preemption, GDSF-clock prefix
//! checkpoints (`superalloy-temper`), coalesced NVMe `RestoreTicket`s, and useful-work-per-second
//! plan selection.

pub mod cost;
pub mod learning;
pub mod policy;
pub mod refresh;
pub mod rounds;
pub mod service;
pub mod speculation;
pub mod utility;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::Duration;

use superalloy_ingot::proto::{CoreParameterSpec, GraphContract, ProgramKind};
use superalloy_ingot::ResolvedSamplingRequest;
use superalloy_temper::{
    CheckpointId, CheckpointPayload, Fence, HostHit, HostStore, OffloadIdentity, PageId,
    PrefixCheckpointTree, PrefixHistory, RequestId as TemperRequestId, RestoreTicketPool,
    RetentionRole, SnapshotId, StateMode, StoreEvent, StoreOffer, TicketAttach, TicketId,
    WaitBudgetPolicy,
};

use crate::error::ForgeError;
use crate::executor::{CompletionRecord, CompletionStatus, FrameTiming};
use crate::frontend::MessageCut;
use crate::scheduler::cost::{CostCatalog, GraphCostKey};
use crate::scheduler::policy::{
    select_plan, CatalogProgram, PlannedPhase, PolicyConfig, RunnableRequestView, ScheduledPlan,
    SelectionReason,
};
use crate::scheduler::refresh::RefreshLedgers;
use crate::scheduler::service::RequestServiceState;
use crate::scheduler::speculation::{AcceptanceProfile, PopulationPrior};

/// Unique handle identifying one admitted request generation inside the scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestHandle {
    pub id: u64,
    pub slot: usize,
    pub generation: u64,
}

/// Incoming request submitted to [`UsefulWorkScheduler::enqueue_request`].
#[derive(Debug, Clone)]
pub struct SchedulerRequest {
    pub id: u64,
    pub prompt_tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
    pub max_output_tokens: usize,
    pub seed: u64,
    pub sampling: Option<ResolvedSamplingRequest>,
    pub core_parameters: Vec<(String, f32)>,
    pub constrained: bool,
    pub has_host_stops: bool,
    pub arrival_ns: u64,
}

/// Pending UMA state-row snapshot queued when a non-terminal `Prefill` reaches a page-aligned
/// checkpoint target. Executed on the P-core worker immediately after frame completion before
/// any subsequent step mutates `src_slot`.
#[derive(Debug, Clone)]
pub struct PendingUmaSnapshot {
    pub dst_snapshot: SnapshotId,
    pub src_slot: usize,
    pub checkpoint_id: CheckpointId,
    pub tokens: Vec<u32>,
    pub core_parameters: Vec<(String, f32)>,
    pub full_pages: Vec<PageId>,
}

/// Read-only snapshot of an active resident request used by host-to-GPU input staging.
#[derive(Debug, Clone)]
pub struct ActiveRequestStageView {
    pub prompt_tokens: Vec<u32>,
    pub consumed_tokens: usize,
    pub generated_tokens: Vec<u32>,
    pub physical_pages: Vec<u32>,
    pub max_output_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: u64,
    /// Resolved per-request core parameter values indexed by `CoreParameterSpec.parameter_index`.
    pub core_parameters: Vec<f32>,
}

/// Per-request completed token burst emitted by [`UsefulWorkScheduler::complete`].
#[derive(Debug, Clone)]
pub struct GeneratedBurst {
    pub handle: RequestHandle,
    pub fence: u64,
    pub tokens: Vec<u32>,
    pub finished: bool,
    pub finish_reason: Option<FinishReason>,
    pub prompt_tokens_consumed: usize,
    pub cached_prompt_tokens: usize,
    pub total_generated: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// Active resident request occupying one execution slot (`1..=max_active`).
#[derive(Debug, Clone)]
struct ResidentRequest {
    handle: RequestHandle,
    prompt_tokens: Vec<u32>,
    #[allow(dead_code)]
    message_cuts: Vec<MessageCut>,
    generated_tokens: Vec<u32>,
    max_output_tokens: usize,
    seed: u64,
    sampling: Option<ResolvedSamplingRequest>,
    core_parameters: Vec<(String, f32)>,
    consumed_tokens: usize,
    cached_prompt_tokens: usize,
    checkpoint_targets: Vec<(usize, RetentionRole)>,
    constrained: bool,
    has_host_stops: bool,
    needs_init: bool,
    needs_restore: bool,
    needs_uma_restore: Option<SnapshotId>,
    needs_resume: bool,
    needs_terminal_snapshot: bool,
    preempting: bool,
    terminal_since_ns: u64,
    pinned_checkpoint: Option<CheckpointId>,
    owned_pages: Vec<PageId>,
    service: RequestServiceState,
    acceptance: AcceptanceProfile,
    last_submitted_fence: u64,
    cancelled: bool,
}

#[derive(Debug, Clone)]
struct WaitingRequest {
    req: SchedulerRequest,
    waiting_ticket: Option<TicketId>,
}

#[derive(Debug, Clone)]
struct CommittedExecution {
    plan: ScheduledPlan,
    fence: u64,
    participant_handles: Vec<RequestHandle>,
}

/// Summary counters exported to Prometheus metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct SchedulerMetricsSnapshot {
    pub active_requests: usize,
    pub queued_requests: usize,
    pub kv_pages_total: u32,
    pub kv_pages_used: u32,
    pub kv_used_bytes: u64,
    pub prefix_hits_total: u64,
    pub prefix_misses_total: u64,
    pub prefix_cache_reused_tokens_total: u64,
    pub prefill_tokens_total: u64,
    pub decode_tokens_total: u64,
    pub speculative_steps_total: u64,
    pub speculative_drafted_tokens_total: u64,
    pub speculative_accepted_tokens_total: u64,
    pub temper_restores_total: u64,
    pub temper_spills_total: u64,
    pub preemptions_total: u64,
}

/// Complete useful-work-per-second scheduler integrating `superalloy-temper` prefix cache,
/// GDSF-clock eviction, NVMe `HostStore`, and coalesced `RestoreTicketPool`.
pub struct UsefulWorkScheduler {
    pub policy: PolicyConfig,
    pub costs: CostCatalog,
    pub ledgers: RefreshLedgers,
    pub population_prior: PopulationPrior,
    pub prefix_tree: PrefixCheckpointTree,
    pub restore_tickets: RestoreTicketPool,
    pub wait_budget: WaitBudgetPolicy,
    host_store: Option<Box<dyn HostStore>>,
    offload_identity: OffloadIdentity,
    core_parameter_specs: Vec<CoreParameterSpec>,
    eos_token_ids: Vec<u32>,
    catalog: Vec<CatalogProgram>,
    max_active: usize,
    max_sequence_tokens: usize,
    page_tokens: usize,
    page_bytes: u64,
    max_decode_step_tokens: usize,
    queue_capacity: usize,
    next_generation: u64,
    now_ns: u64,
    free_slots: VecDeque<usize>,
    resident: BTreeMap<usize, ResidentRequest>,
    waiting: VecDeque<WaitingRequest>,
    inflight: VecDeque<CommittedExecution>,
    last_completed_fence: u64,
    /// Active restore payloads waiting for `NativeModel` memory writes (ticket_id -> payload).
    ready_restores: Vec<(TicketId, CheckpointPayload, Vec<PageId>, SnapshotId)>,
    /// Pending UMA state-row snapshots to execute right after `complete()` before next step.
    pending_uma_snapshots: Vec<PendingUmaSnapshot>,
    /// Whether prefix caching (lookup, page-aligned checkpoint pauses, UMA snapshot/restore) is enabled.
    prefix_cache_enabled: bool,
    prefix_hits_total: u64,
    prefix_misses_total: u64,
    prefix_cache_reused_tokens_total: u64,
    prefill_tokens_total: u64,
    decode_tokens_total: u64,
    speculative_steps_total: u64,
    speculative_drafted_tokens_total: u64,
    speculative_accepted_tokens_total: u64,
    temper_restores_total: u64,
    temper_spills_total: u64,
    preemptions_total: u64,
    /// Map of pending restore ticket -> prefix history metadata needed to publish on completion.
    ticket_meta: HashMap<TicketId, ([u8; 16], Option<CheckpointId>)>,
}

impl UsefulWorkScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_id: &str,
        graphs: &[GraphContract],
        max_active: usize,
        max_sequence_tokens: usize,
        page_tokens: usize,
        page_bytes: u64,
        row_bytes: u64,
        total_kv_pages: u32,
        first_snapshot_row: u32,
        total_snapshot_rows: u32,
        queue_capacity: usize,
        policy: PolicyConfig,
        host_store: Option<Box<dyn HostStore>>,
    ) -> Result<Self, ForgeError> {
        let mut costs = CostCatalog::new(policy.estimate_ttl_ns);
        let mut catalog = Vec::with_capacity(graphs.len());
        let mut has_spec = false;
        let mut max_decode_step_tokens = 1usize;
        for (idx, g) in graphs.iter().enumerate() {
            let kind = ProgramKind::try_from(g.kind).unwrap_or(ProgramKind::Unspecified);
            if kind == ProgramKind::Speculative && policy.mtp_draft_tokens != Some(0) {
                has_spec = true;
                let mut step_w = g
                    .verify_tokens
                    .map(|v| v as usize)
                    .or_else(|| g.draft_tokens.map(|d| (d as usize) + 1))
                    .unwrap_or(g.token_capacity as usize)
                    .max(1);
                if let Some(cap) = policy.mtp_draft_tokens {
                    step_w = step_w.min(cap.saturating_add(1));
                }
                max_decode_step_tokens = max_decode_step_tokens.max(step_w);
            }
            let key = GraphCostKey::from_contract(g);
            costs.register(key);
            catalog.push(CatalogProgram {
                program_index: idx,
                name: g.name.clone(),
                kind,
                contract: g.clone(),
                cost_key: key,
            });
        }

        let state_mode = if has_spec {
            StateMode::LearnedSpeculation
        } else {
            StateMode::Ordinary
        };
        let offload_identity = OffloadIdentity::derive(model_id, state_mode);
        let prefix_tree = PrefixCheckpointTree::new(
            page_tokens as u64,
            page_bytes.max(1),
            row_bytes.max(1),
            total_kv_pages,
            first_snapshot_row,
            total_snapshot_rows,
        )?;

        let free_slots: VecDeque<usize> = (1..=max_active).collect();

        Ok(Self {
            policy,
            costs,
            ledgers: RefreshLedgers::new(),
            population_prior: PopulationPrior::new(),
            prefix_tree,
            restore_tickets: RestoreTicketPool::new(),
            wait_budget: WaitBudgetPolicy::default(),
            host_store,
            offload_identity,
            core_parameter_specs: Vec::new(),
            eos_token_ids: Vec::new(),
            catalog,
            max_active,
            max_sequence_tokens,
            page_tokens: page_tokens.max(1),
            page_bytes,
            max_decode_step_tokens,
            queue_capacity,
            next_generation: 1,
            now_ns: 0,
            free_slots,
            resident: BTreeMap::new(),
            waiting: VecDeque::new(),
            inflight: VecDeque::new(),
            last_completed_fence: 0,
            ready_restores: Vec::new(),
            pending_uma_snapshots: Vec::new(),
            prefix_cache_enabled: total_snapshot_rows > 0,
            prefix_hits_total: 0,
            prefix_misses_total: 0,
            prefix_cache_reused_tokens_total: 0,
            prefill_tokens_total: 0,
            decode_tokens_total: 0,
            speculative_steps_total: 0,
            speculative_drafted_tokens_total: 0,
            speculative_accepted_tokens_total: 0,
            temper_restores_total: 0,
            temper_spills_total: 0,
            preemptions_total: 0,
            ticket_meta: HashMap::new(),
        })
    }

    pub fn offload_identity(&self) -> OffloadIdentity {
        self.offload_identity
    }

    /// Enable or disable prefix caching (disabled automatically for models with un-paged local KV).
    pub fn with_prefix_cache_enabled(mut self, enabled: bool) -> Self {
        self.prefix_cache_enabled = enabled && self.prefix_tree.snapshots.total_count() > 0;
        self
    }

    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_enabled
    }

    /// True when one or more resident requests require a UMA state-row restore before execution.
    pub fn has_pending_uma_restores(&self) -> bool {
        self.resident
            .values()
            .any(|r| !r.cancelled && r.needs_uma_restore.is_some())
    }

    /// Drain all pending `(slot, snapshot_id)` UMA restore copies, marking each resident ready.
    pub fn take_pending_uma_restores(&mut self) -> Vec<(usize, SnapshotId)> {
        let mut out = Vec::new();
        for (&slot, r) in &mut self.resident {
            if !r.cancelled {
                if let Some(snap) = r.needs_uma_restore.take() {
                    out.push((slot, snap));
                }
            }
        }
        out
    }

    /// Drain all pending UMA snapshot copies queued by [`Self::complete`].
    pub fn drain_pending_uma_snapshots(&mut self) -> Vec<PendingUmaSnapshot> {
        std::mem::take(&mut self.pending_uma_snapshots)
    }

    /// Evict unpinned GDSF-clock checkpoints until at least one `SnapshotId` row is free.
    pub fn ensure_free_snapshot(&mut self, fence: u64) -> bool {
        let fence = Fence(fence);
        self.prefix_tree.advance_completed(fence);
        while self.prefix_tree.snapshots.free_count() == 0 {
            match self.prefix_tree.evict_one(fence) {
                Ok(Some(_)) => {
                    self.prefix_tree.advance_completed(fence);
                }
                _ => break,
            }
        }
        self.prefix_tree.snapshots.free_count() > 0
    }

    /// Attach declared [`CoreParameterSpec`] metadata from `ServingContract` so prefix hashing
    /// honors `affects_prefix_cache` and stage views index values by `parameter_index`.
    pub fn with_core_parameter_specs(mut self, specs: Vec<CoreParameterSpec>) -> Self {
        self.core_parameter_specs = specs;
        self
    }

    /// Attach EOS token IDs from `VocabContract.eos_token_ids` so multi-token speculative
    /// bursts trim any tokens at/after the first EOS cleanly.
    pub fn with_eos_token_ids(mut self, eos_token_ids: Vec<u32>) -> Self {
        self.eos_token_ids = eos_token_ids;
        self
    }

    pub fn set_core_parameter_specs(&mut self, specs: Vec<CoreParameterSpec>) {
        self.core_parameter_specs = specs;
    }

    pub fn core_parameter_specs(&self) -> &[CoreParameterSpec] {
        &self.core_parameter_specs
    }

    /// Compute the [`PrefixHistory`] for `(tokens, core_parameters)`, salting only by
    /// parameters where `affects_prefix_cache == true` (or all provided parameters when no
    /// specs are registered).
    pub fn prefix_history_for(
        &self,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
    ) -> PrefixHistory {
        let prefix_params = self.prefix_cache_core_params(core_parameters);
        PrefixHistory::with_core_parameters(self.offload_identity, tokens, &prefix_params)
    }

    fn prefix_cache_core_params<'a>(
        &'a self,
        req_params: &'a [(String, f32)],
    ) -> Vec<(&'a str, f32)> {
        if self.core_parameter_specs.is_empty() {
            return req_params
                .iter()
                .map(|(name, val)| (name.as_str(), *val))
                .collect();
        }
        let mut out = Vec::new();
        for spec in &self.core_parameter_specs {
            if !spec.affects_prefix_cache {
                continue;
            }
            let val = req_params
                .iter()
                .find(|(n, _)| n == &spec.name)
                .map(|(_, v)| *v)
                .unwrap_or(spec.default_value);
            out.push((spec.name.as_str(), val));
        }
        out
    }

    fn stage_core_parameters(&self, req_params: &[(String, f32)]) -> Vec<f32> {
        if self.core_parameter_specs.is_empty() {
            return req_params.iter().map(|(_, v)| *v).collect();
        }
        let len = self
            .core_parameter_specs
            .iter()
            .map(|s| s.parameter_index as usize + 1)
            .max()
            .unwrap_or(0);
        let mut values = vec![0.0f32; len];
        for spec in &self.core_parameter_specs {
            let val = req_params
                .iter()
                .find(|(n, _)| n == &spec.name)
                .map(|(_, v)| *v)
                .unwrap_or(spec.default_value);
            values[spec.parameter_index as usize] = val;
        }
        values
    }

    pub fn active_count(&self) -> usize {
        self.resident.len()
    }

    pub fn queued_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    pub fn total_tracked_requests(&self) -> usize {
        self.resident.len() + self.waiting.len()
    }

    pub fn ingress_limit(&self) -> usize {
        self.queue_capacity + self.max_active
    }

    pub fn has_program_kind(&self, kind: ProgramKind) -> bool {
        self.catalog.iter().any(|p| p.kind == kind)
    }

    pub fn metrics_snapshot(&self) -> SchedulerMetricsSnapshot {
        let total = self.prefix_tree.pages.total_pages();
        let free = self.prefix_tree.pages.free_count() as u32;
        let used = total.saturating_sub(free);
        SchedulerMetricsSnapshot {
            active_requests: self.resident.len(),
            queued_requests: self.waiting.len(),
            kv_pages_total: total,
            kv_pages_used: used,
            kv_used_bytes: u64::from(used).saturating_mul(self.page_bytes),
            prefix_hits_total: self.prefix_hits_total,
            prefix_misses_total: self.prefix_misses_total,
            prefix_cache_reused_tokens_total: self.prefix_cache_reused_tokens_total,
            prefill_tokens_total: self.prefill_tokens_total,
            decode_tokens_total: self.decode_tokens_total,
            speculative_steps_total: self.speculative_steps_total,
            speculative_drafted_tokens_total: self.speculative_drafted_tokens_total,
            speculative_accepted_tokens_total: self.speculative_accepted_tokens_total,
            temper_restores_total: self.temper_restores_total,
            temper_spills_total: self.temper_spills_total,
            preemptions_total: self.preemptions_total,
        }
    }

    /// Enqueue a new incoming request, validating capacity bounds upfront.
    pub fn enqueue_request(&mut self, req: SchedulerRequest) -> Result<(), ForgeError> {
        if self.total_tracked_requests() >= self.ingress_limit() {
            return Err(ForgeError::Overloaded);
        }
        if req.prompt_tokens.is_empty() {
            return Err(ForgeError::InvalidRequest(
                "prompt must contain at least 1 token".to_string(),
            ));
        }
        let max_len = req.prompt_tokens.len() + req.max_output_tokens;
        if req.prompt_tokens.len() > self.max_sequence_tokens {
            return Err(ForgeError::Admission(format!(
                "prompt length {} exceeds max_sequence_tokens {}",
                req.prompt_tokens.len(),
                self.max_sequence_tokens
            )));
        }
        // Check initial reservation (prompt + 1 output page) cannot exceed entire pool!
        let required_pages = self.pages_for_tokens(req.prompt_tokens.len()) + 1;
        if required_pages > self.prefix_tree.pages.total_pages() as usize {
            return Err(ForgeError::Admission(format!(
                "request requires {required_pages} KV pages (prompt={} + 1 output page), exceeding total pool {}",
                req.prompt_tokens.len(),
                self.prefix_tree.pages.total_pages()
            )));
        }
        let _ = max_len;
        self.waiting.push_back(WaitingRequest {
            req,
            waiting_ticket: None,
        });
        Ok(())
    }

    /// Advance scheduler wall clock, poll `temper` NVMe restores, and run head-of-line-nonblocking
    /// admission into free slots.
    pub fn advance_to(&mut self, now_ns: u64) -> Result<(), ForgeError> {
        self.now_ns = self.now_ns.max(now_ns);
        self.poll_temper()?;
        self.try_admit_waiting()?;
        if self.resident.is_empty() && self.waiting.is_empty() && self.inflight.is_empty() {
            self.ledgers.on_idle();
        }
        Ok(())
    }

    /// Take ready NVMe-restored checkpoint payloads so the runtime can write them into GPU UMA
    /// `KV_PAGES` + `ContinuationPool` buffers before requests run against them.
    pub fn drain_ready_restores(
        &mut self,
    ) -> Vec<(TicketId, CheckpointPayload, Vec<PageId>, SnapshotId)> {
        std::mem::take(&mut self.ready_restores)
    }

    /// Poll `superalloy-temper` async `HostStore` events (`Stored`, `Fetched`, `FetchFailed`).
    pub fn poll_temper(&mut self) -> Result<(), ForgeError> {
        let Some(store) = self.host_store.as_mut() else {
            return Ok(());
        };
        let mut events = Vec::new();
        store.poll(&mut events)?;
        for ev in events {
            match ev {
                StoreEvent::Stored { .. } => {
                    self.temper_spills_total += 1;
                }
                StoreEvent::Deferred { .. } => {}
                StoreEvent::Fetched {
                    ticket_id,
                    key,
                    payload,
                } => {
                    if let Ok(completed) = self.restore_tickets.complete(ticket_id, Ok(payload)) {
                        let meta = self.ticket_meta.remove(&ticket_id);
                        if let Ok(payload) = completed.result {
                            let pages = completed.ticket.destination_pages.clone();
                            let snap = completed.ticket.destination_snapshot;
                            if let Some((bucket_digest, ancestor)) = meta {
                                let _ = self.prefix_tree.publish(
                                    ancestor,
                                    key,
                                    bucket_digest,
                                    pages.clone(),
                                    snap,
                                    RetentionRole::Message,
                                    Fence(self.last_completed_fence),
                                );
                            }
                            self.temper_restores_total += 1;
                            self.ready_restores.push((ticket_id, payload, pages, snap));
                        }
                        // Unblock any waiting requests attached to this ticket.
                        for w in &mut self.waiting {
                            if w.waiting_ticket == Some(ticket_id) {
                                w.waiting_ticket = None;
                            }
                        }
                    }
                }
                StoreEvent::FetchFailed {
                    ticket_id, error, ..
                } => {
                    let _ = self.ticket_meta.remove(&ticket_id);
                    if let Ok(completed) = self.restore_tickets.complete(ticket_id, Err(error)) {
                        self.prefix_tree.enqueue_retired(
                            superalloy_temper::RetiredResources {
                                pages: completed.ticket.destination_pages,
                                snapshot: Some(completed.ticket.destination_snapshot),
                                retire_after: Fence(self.last_completed_fence),
                            },
                        );
                    }
                    for w in &mut self.waiting {
                        if w.waiting_ticket == Some(ticket_id) {
                            w.waiting_ticket = None;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Head-of-line-nonblocking KV-byte + `SnapshotId` admission (`PLAN.md §4.C`).
    ///
    /// A blocked large prompt never stalls smaller queued requests behind it!
    fn try_admit_waiting(&mut self) -> Result<(), ForgeError> {
        let mut idx = 0usize;
        while idx < self.waiting.len() && !self.free_slots.is_empty() {
            if self.waiting[idx].waiting_ticket.is_some() {
                idx += 1;
                continue;
            }

            let prompt_len = self.waiting[idx].req.prompt_tokens.len();
            let history = self.prefix_history_for(
                &self.waiting[idx].req.prompt_tokens,
                &self.waiting[idx].req.core_parameters,
            );
            let max_lookup = if self.has_program_kind(ProgramKind::Resume) {
                prompt_len
            } else {
                prompt_len.saturating_sub(1)
            };

            // 1. Check UMA GPU prefix checkpoint tree first (capped to `prompt_len - 1` when no
            //    `Resume` program exists so `TerminalPrefill` always populates hidden state).
            let gpu_match = if self.prefix_cache_enabled && max_lookup > 0 {
                self.prefix_tree.lookup_up_to(&history, max_lookup)
            } else {
                None
            };
            let resident_consumed = gpu_match
                .as_ref()
                .map(|m| m.key.consumed_tokens)
                .unwrap_or(0);

            // 2. If `temper` NVMe store has a deeper prefix that passes WaitBudgetPolicy,
            //    attach/create a coalesced RestoreTicket instead of recomputing!
            if self.prefix_cache_enabled && max_lookup > 0 {
                if let Some(store) = self.host_store.as_mut() {
                    if let Some(hit) = store.lookup(&history, resident_consumed) {
                        if (hit.consumed_tokens as usize) <= max_lookup {
                            let replaced = hit.consumed_tokens.saturating_sub(resident_consumed);
                            if self.wait_budget.evaluate(hit.transfer_bytes, replaced).allowed {
                                if let Some(tid) = self.initiate_temper_restore(
                                    self.waiting[idx].req.id,
                                    &history,
                                    &hit,
                                    gpu_match.as_ref().map(|m| m.id),
                                )? {
                                    self.waiting[idx].waiting_ticket = Some(tid);
                                    idx += 1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 3. Reserve uncached prompt pages + 1 output page, evicting unpinned GDSF victims as needed.
            let pinned_pages = gpu_match
                .as_ref()
                .map(|m| m.full_page_chain.len())
                .unwrap_or(0);
            let needed_pages = (self.pages_for_tokens(prompt_len) + 1)
                .saturating_sub(pinned_pages)
                .max(1);
            if !self.ensure_free_pages(needed_pages)? {
                // Non-blocking: skip this request and inspect smaller requests behind it!
                idx += 1;
                continue;
            }

            let Some(owned_pages) = self.prefix_tree.pages.alloc(needed_pages) else {
                idx += 1;
                continue;
            };

            let waiting_item = self.waiting.remove(idx).expect("valid index");
            let slot = self.free_slots.pop_front().expect("checked non-empty");
            let generation = self.next_generation;
            self.next_generation += 1;

            let handle = RequestHandle {
                id: waiting_item.req.id,
                slot,
                generation,
            };

            let mut pinned_cp = None;
            let mut needs_restore = false;
            let mut needs_uma_restore = None;
            let mut needs_resume = false;
            if let Some(m) = gpu_match {
                self.prefix_tree.pin(m.id)?;
                let _ = self.prefix_tree.touch(m.id);
                pinned_cp = Some(m.id);
                self.prefix_hits_total += 1;
                self.prefix_cache_reused_tokens_total = self
                    .prefix_cache_reused_tokens_total
                    .saturating_add(resident_consumed);
                if self.has_program_kind(ProgramKind::Restore) {
                    needs_restore = true;
                } else {
                    needs_uma_restore = Some(m.snapshot);
                }
                if m.key.consumed_tokens as usize == prompt_len
                    && self.has_program_kind(ProgramKind::Resume)
                {
                    needs_resume = true;
                }
            } else {
                self.prefix_misses_total += 1;
            }

            let needs_init =
                !needs_restore && needs_uma_restore.is_none() && self.has_program_kind(ProgramKind::Init);
            let checkpoint_targets = self.compute_checkpoint_targets(
                prompt_len,
                resident_consumed as usize,
                &waiting_item.req.message_cuts,
            );
            let resident = ResidentRequest {
                handle,
                prompt_tokens: waiting_item.req.prompt_tokens,
                message_cuts: waiting_item.req.message_cuts,
                generated_tokens: Vec::new(),
                max_output_tokens: waiting_item.req.max_output_tokens,
                seed: waiting_item.req.seed,
                sampling: waiting_item.req.sampling,
                core_parameters: waiting_item.req.core_parameters,
                consumed_tokens: resident_consumed as usize,
                cached_prompt_tokens: resident_consumed as usize,
                checkpoint_targets,
                constrained: waiting_item.req.constrained,
                has_host_stops: waiting_item.req.has_host_stops,
                needs_init,
                needs_restore,
                needs_uma_restore,
                needs_resume,
                needs_terminal_snapshot: false,
                preempting: false,
                terminal_since_ns: 0,
                pinned_checkpoint: pinned_cp,
                owned_pages,
                service: RequestServiceState::new(self.now_ns),
                acceptance: AcceptanceProfile::from_population(&self.population_prior),
                last_submitted_fence: 0,
                cancelled: false,
            };
            self.resident.insert(slot, resident);
        }
        Ok(())
    }

    fn initiate_temper_restore(
        &mut self,
        request_id: u64,
        history: &PrefixHistory,
        hit: &HostHit,
        gpu_ancestor: Option<CheckpointId>,
    ) -> Result<Option<TicketId>, ForgeError> {
        let req_id = TemperRequestId(request_id);
        let needed_pages = hit.restore_pages;
        if self.restore_tickets.get_by_key(&hit.key).is_none() {
            if !self.ensure_free_pages(needed_pages)?
                || self.prefix_tree.snapshots.free_count() == 0
            {
                return Ok(None);
            }
        }
        let tree = &mut self.prefix_tree;
        let attach = self.restore_tickets.attach_or_create(
            req_id,
            hit.key,
            gpu_ancestor,
            hit.transfer_bytes,
            || {
                let pages = tree.pages.alloc(needed_pages).ok_or_else(|| {
                    superalloy_temper::TemperError::Checkpoint(
                        "insufficient pages for restore".to_string(),
                    )
                })?;
                let snap = match tree.snapshots.alloc() {
                    Some(s) => s,
                    None => {
                        tree.pages.free_pages(pages);
                        return Err(superalloy_temper::TemperError::Checkpoint(
                            "insufficient snapshots for restore".to_string(),
                        ));
                    }
                };
                Ok((pages, snap))
            },
        );
        match attach {
            Ok(TicketAttach::Created(tid)) => {
                if let Some(bucket) = history.bucket_digest_at(hit.consumed_tokens) {
                    self.ticket_meta.insert(tid, (bucket, gpu_ancestor));
                }
                if let Some(store) = self.host_store.as_mut() {
                    store.fetch(hit, tid)?;
                }
                Ok(Some(tid))
            }
            Ok(TicketAttach::JoinedExisting(tid)) => Ok(Some(tid)),
            Err(_) => Ok(None),
        }
    }

    /// Grow KV pages 1 page ahead of decode rounds; if memory is exhausted after GDSF eviction,
    /// preempt the newest eligible idle decoder via terminal checkpoint and re-enqueue at head.
    pub fn ensure_decode_page_growth(&mut self) -> Result<bool, ForgeError> {
        let mut need_growth: Vec<usize> = Vec::new();
        for (&slot, req) in &self.resident {
            if req.cancelled || req.needs_terminal_snapshot || req.remaining_prompt() > 0 {
                continue;
            }
            let total_tokens =
                req.consumed_tokens + req.generated_tokens.len() + self.max_decode_step_tokens;
            let needed = self.pages_for_tokens(total_tokens);
            let pinned_pages = req
                .pinned_checkpoint
                .and_then(|cid| self.prefix_tree.full_page_chain(cid).ok())
                .map(|c| c.len())
                .unwrap_or(0);
            if pinned_pages + req.owned_pages.len() < needed {
                need_growth.push(slot);
            }
        }

        let mut preempted_any = false;
        for slot in need_growth {
            if !self.ensure_free_pages(1)? {
                // Memory-repair preemption: pick newest idle decoder other than `slot`.
                if self.preempt_newest_decoder(Some(slot)) {
                    preempted_any = true;
                }
                continue;
            }
            if let Some(pages) = self.prefix_tree.pages.alloc(1) {
                if let Some(req) = self.resident.get_mut(&slot) {
                    req.owned_pages.extend(pages);
                } else {
                    self.prefix_tree.pages.free_pages(pages);
                }
            }
        }
        Ok(preempted_any)
    }

    /// Preempt the newest eligible decoder so its execution pages can be reclaimed via terminal
    /// checkpoint and readmitted at queue head with its full generated history.
    pub fn preempt_newest_decoder(&mut self, exclude_slot: Option<usize>) -> bool {
        let victim_slot = self
            .resident
            .values()
            .filter(|r| {
                Some(r.handle.slot) != exclude_slot
                    && !r.cancelled
                    && !r.needs_terminal_snapshot
                    && r.remaining_prompt() == 0
            })
            .max_by_key(|r| r.handle.generation)
            .map(|r| r.handle.slot);

        let Some(slot) = victim_slot else {
            return false;
        };

        if self.has_program_kind(ProgramKind::Snapshot) {
            if let Some(r) = self.resident.get_mut(&slot) {
                r.needs_terminal_snapshot = true;
                r.preempting = true;
                r.terminal_since_ns = self.now_ns;
                self.preemptions_total += 1;
                return true;
            }
            return false;
        }

        // If the loaded core has no Snapshot program, immediately release and re-enqueue at head.
        if let Some(r) = self.resident.remove(&slot) {
            self.release_resident_resources(&r, Fence(self.last_completed_fence));
            self.free_slots.push_back(slot);
            self.requeue_preempted(r);
            self.preemptions_total += 1;
            return true;
        }
        false
    }

    fn requeue_preempted(&mut self, r: ResidentRequest) {
        let mut full_prompt = r.prompt_tokens;
        full_prompt.extend_from_slice(&r.generated_tokens);
        let remaining_budget = r.max_output_tokens.saturating_sub(r.generated_tokens.len());
        // Derive deterministic continuation seed from `(seed, generated_count)`.
        let derived_seed = r
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(r.generated_tokens.len() as u64);
        self.waiting.push_front(WaitingRequest {
            req: SchedulerRequest {
                id: r.handle.id,
                prompt_tokens: full_prompt,
                message_cuts: Vec::new(),
                max_output_tokens: remaining_budget.max(1),
                seed: derived_seed,
                sampling: r.sampling,
                core_parameters: r.core_parameters,
                constrained: r.constrained,
                has_host_stops: r.has_host_stops,
                arrival_ns: self.now_ns,
            },
            waiting_ticket: None,
        });
    }

    /// Evict unpinned GDSF-clock checkpoints until at least `needed_pages` are free
    /// (subject to fence retirement).
    fn ensure_free_pages(&mut self, needed_pages: usize) -> Result<bool, ForgeError> {
        let fence = Fence(self.last_completed_fence);
        while self.prefix_tree.pages.free_count() < needed_pages {
            let Some(_action) = self.prefix_tree.evict_one(fence)? else {
                break;
            };
            self.prefix_tree.advance_completed(fence);
        }
        Ok(self.prefix_tree.pages.free_count() >= needed_pages)
    }

    /// Select the next [`ScheduledPlan`] using useful-work-per-second scoring, projected
    /// service states across any in-flight frame, and feedback gating.
    pub fn plan(&self) -> Option<ScheduledPlan> {
        if self.resident.is_empty() {
            return None;
        }

        // Project service states past any in-flight frame so 2-frame decode/speculative planning
        // reflects expected service and delivery without mutating observed history.
        let mut proj_now_ns = self.now_ns;
        let mut views: Vec<RunnableRequestView> = Vec::with_capacity(self.resident.len());

        for r in self.resident.values() {
            if r.cancelled || r.needs_uma_restore.is_some() {
                continue;
            }
            let mut svc = r.service.clone();
            let mut rem_output = r.remaining_output();
            let mut inflight_prefill_tokens = 0usize;
            let mut inflight_terminal_prefill = false;
            for inflight in &self.inflight {
                let dt_ms = (inflight.plan.estimated_duration_ns as f64) / 1_000_000.0;
                proj_now_ns = proj_now_ns.saturating_add(inflight.plan.estimated_duration_ns);
                if let Some(lane) = inflight
                    .plan
                    .lanes
                    .iter()
                    .find(|l| l.request_id == r.handle.id && l.generation == r.handle.generation)
                {
                    svc = svc.projected(
                        dt_ms,
                        lane.expected_tokens as f64,
                        matches!(lane.phase, PlannedPhase::Decode { .. }),
                        proj_now_ns,
                        self.policy.adaptation_ms,
                    );
                    match lane.phase {
                        PlannedPhase::Decode { width } => {
                            rem_output = rem_output.saturating_sub(width);
                        }
                        PlannedPhase::Prefill { tokens, terminal } => {
                            inflight_prefill_tokens = inflight_prefill_tokens.saturating_add(tokens);
                            if terminal {
                                inflight_terminal_prefill = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if inflight_terminal_prefill {
                continue;
            }

            let proj_consumed = (r.consumed_tokens + inflight_prefill_tokens).min(r.prompt_tokens.len());
            // If an in-flight Prefill frame will land on a checkpoint target, pause planning for
            // this slot until that frame completes and its UMA state row is safely snapshotted!
            let inflight_hits_checkpoint = inflight_prefill_tokens > 0
                && r.checkpoint_targets
                    .iter()
                    .any(|&(off, _)| off > r.consumed_tokens && off <= proj_consumed);
            if inflight_hits_checkpoint {
                continue;
            }

            let proj_remaining_prompt = r.prompt_tokens.len().saturating_sub(proj_consumed);
            let next_checkpoint_target = r
                .checkpoint_targets
                .iter()
                .map(|&(off, _)| off)
                .find(|&off| off > proj_consumed);

            let view_idx = views.len();
            views.push(RunnableRequestView {
                index: view_idx,
                request_id: r.handle.id,
                slot: r.handle.slot,
                generation: r.handle.generation,
                needs_init: r.needs_init,
                needs_restore: r.needs_restore,
                needs_resume: r.needs_resume,
                needs_terminal_snapshot: r.needs_terminal_snapshot,
                terminal_since_ns: r.terminal_since_ns,
                consumed_tokens: proj_consumed,
                remaining_prompt_tokens: proj_remaining_prompt,
                next_checkpoint_target,
                remaining_output_budget: rem_output,
                constrained: r.constrained,
                has_host_stops: r.has_host_stops,
                has_host_pending_tokens: false,
                service: svc,
                acceptance: r.acceptance.clone(),
            });
        }

        let plan = select_plan(
            &self.catalog,
            &views,
            &self.costs,
            &self.ledgers,
            &self.policy,
            proj_now_ns,
            self.inflight.len(),
        )?;
        // Phase transitions require draining outstanding frames first (matching executor guard).
        if let Some(last) = self.inflight.back() {
            if last.plan.kind != plan.kind {
                return None;
            }
        }
        Some(plan)
    }

    /// Commit an immutable [`ScheduledPlan`] at GPU fence `fence` without re-running selection.
    pub fn commit(&mut self, plan: &ScheduledPlan, fence: u64) -> Result<(), ForgeError> {
        if plan.requires_empty_window && !self.inflight.is_empty() {
            return Err(ForgeError::Contract(
                "cannot commit feedback-dependent plan with in-flight work".to_string(),
            ));
        }

        // Validate lane ownership and generations.
        for lane in &plan.lanes {
            let res = self.resident.get(&lane.slot).ok_or_else(|| {
                ForgeError::Contract(format!(
                    "committed lane slot {} is not resident",
                    lane.slot
                ))
            })?;
            if res.handle.id != lane.request_id || res.handle.generation != lane.generation {
                return Err(ForgeError::Contract(format!(
                    "committed lane generation mismatch on slot {}",
                    lane.slot
                )));
            }
        }

        for lane in &plan.lanes {
            if let Some(res) = self.resident.get_mut(&lane.slot) {
                res.last_submitted_fence = fence;
            }
        }

        self.costs.record_attempt(plan.cost_key, self.now_ns);
        match plan.reason {
            SelectionReason::TimingRefresh => self.ledgers.timing.start_episode(),
            SelectionReason::AcceptanceLearning => self.ledgers.acceptance.start_episode(),
            SelectionReason::Ordinary | SelectionReason::Discovery => {}
        }

        let participant_handles: Vec<RequestHandle> =
            self.resident.values().map(|r| r.handle).collect();
        self.inflight.push_back(CommittedExecution {
            plan: plan.clone(),
            fence,
            participant_handles,
        });
        Ok(())
    }

    /// Process validated GPU completion records for `fence`, updating cost estimates,
    /// acceptance profiles, exploration ledgers, service history, and returning generated bursts.
    pub fn complete(
        &mut self,
        fence: u64,
        records: &[CompletionRecord],
        timing: FrameTiming,
        now_ns: u64,
    ) -> Result<Vec<GeneratedBurst>, ForgeError> {
        self.now_ns = self.now_ns.max(now_ns);
        let committed = self.inflight.pop_front().ok_or_else(|| {
            ForgeError::Contract(format!("completion for fence {fence} with empty inflight queue"))
        })?;
        if committed.fence != fence {
            return Err(ForgeError::Contract(format!(
                "out-of-order completion: got fence {fence}, expected {}",
                committed.fence
            )));
        }

        self.last_completed_fence = self.last_completed_fence.max(fence);
        self.prefix_tree
            .advance_completed(Fence(self.last_completed_fence));

        // 1. Update duration estimator and exploration ledgers.
        let raw_gpu_ns = timing.gpu_duration_ns;
        let credited_ns = if timing.was_isolated {
            raw_gpu_ns.max(timing.wall_duration_ns)
        } else {
            raw_gpu_ns
        };
        if raw_gpu_ns > 0 {
            self.costs
                .observe(committed.plan.cost_key, raw_gpu_ns, 0, self.now_ns);
        }
        match committed.plan.reason {
            SelectionReason::Ordinary => {
                self.ledgers.record_ordinary(credited_ns, raw_gpu_ns.max(1));
            }
            SelectionReason::TimingRefresh => {
                self.ledgers.timing.finish_episode(credited_ns);
            }
            SelectionReason::AcceptanceLearning => {
                self.ledgers.acceptance.finish_episode(raw_gpu_ns.max(1));
            }
            SelectionReason::Discovery => {}
        }

        // 2. Apply lane transitions & collect committed token deltas per request.
        let mut committed_tokens_by_id: HashMap<u64, f64> = HashMap::new();
        let mut bursts = Vec::new();
        let mut slots_to_retire: Vec<(usize, bool)> = Vec::new();
        let mut checkpoints_to_publish: Vec<(usize, usize, RetentionRole)> = Vec::new();

        let has_snapshot_prog = self.has_program_kind(ProgramKind::Snapshot);
        let prefix_cache_enabled = self.prefix_cache_enabled;
        for (lane_idx, lane) in committed.plan.lanes.iter().enumerate() {
            let Some(res) = self.resident.get_mut(&lane.slot) else {
                continue;
            };
            if res.handle.generation != lane.generation {
                continue;
            }
            let rec = records
                .iter()
                .find(|r| r.lane == lane_idx && r.status != CompletionStatus::Inactive)
                .or_else(|| records.get(lane_idx));

            match lane.phase {
                PlannedPhase::Init => {
                    res.needs_init = false;
                }
                PlannedPhase::Restore => {
                    res.needs_restore = false;
                }
                PlannedPhase::Snapshot => {
                    let was_preempt = res.preempting;
                    res.needs_terminal_snapshot = false;
                    slots_to_retire.push((lane.slot, was_preempt));
                }
                PlannedPhase::Prefill { tokens, terminal } => {
                    res.consumed_tokens = (res.consumed_tokens + tokens).min(res.prompt_tokens.len());
                    self.prefill_tokens_total =
                        self.prefill_tokens_total.saturating_add(tokens as u64);
                    if !terminal && prefix_cache_enabled && !res.cancelled {
                        if let Some(pos) = res
                            .checkpoint_targets
                            .iter()
                            .position(|&(off, _)| off == res.consumed_tokens)
                        {
                            let (off, role) = res.checkpoint_targets[pos];
                            res.checkpoint_targets.retain(|&(t, _)| t > off);
                            checkpoints_to_publish.push((lane.slot, off, role));
                        }
                    }
                    let mut emitted = Vec::new();
                    let mut finished = false;
                    let mut finish_reason = None;
                    if terminal {
                        if let Some(r) = rec {
                            if r.status != CompletionStatus::Inactive && !r.tokens.is_empty() {
                                emitted = r.tokens.clone();
                                let rem = res.remaining_output();
                                if emitted.len() > rem {
                                    emitted.truncate(rem);
                                }
                                if !self.eos_token_ids.is_empty() {
                                    if let Some(eos_pos) =
                                        emitted.iter().position(|t| self.eos_token_ids.contains(t))
                                    {
                                        emitted.truncate(eos_pos);
                                        finished = true;
                                        finish_reason = Some(FinishReason::Stop);
                                    }
                                }
                                res.generated_tokens.extend_from_slice(&emitted);
                                self.decode_tokens_total = self
                                    .decode_tokens_total
                                    .saturating_add(emitted.len() as u64);
                            }
                            match r.status {
                                CompletionStatus::StoppedEos => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                                CompletionStatus::StoppedLength => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Length);
                                }
                                _ => {}
                            }
                        }
                        if res.generated_tokens.len() >= res.max_output_tokens {
                            finished = true;
                            finish_reason.get_or_insert(FinishReason::Length);
                        }
                    }
                    committed_tokens_by_id
                        .insert(res.handle.id, (tokens + emitted.len()) as f64);

                    if !emitted.is_empty() || finished {
                        bursts.push(GeneratedBurst {
                            handle: res.handle,
                            fence,
                            tokens: emitted,
                            finished,
                            finish_reason,
                            prompt_tokens_consumed: res.consumed_tokens,
                            cached_prompt_tokens: res.cached_prompt_tokens,
                            total_generated: res.generated_tokens.len(),
                        });
                    }
                    if finished {
                        if has_snapshot_prog {
                            res.needs_terminal_snapshot = true;
                            res.terminal_since_ns = self.now_ns;
                        } else {
                            slots_to_retire.push((lane.slot, false));
                        }
                    }
                }
                PlannedPhase::Decode { .. } | PlannedPhase::Resume => {
                    let planned_width = match lane.phase {
                        PlannedPhase::Decode { width } => width,
                        _ => 1,
                    };
                    res.needs_resume = false;
                    let mut emitted = Vec::new();
                    let mut finished = false;
                    let mut finish_reason = None;
                    let mut hit_eos = false;
                    let mut offered_drafts_in_step = 0u64;

                    if let Some(r) = rec {
                        if r.status != CompletionStatus::Inactive {
                            emitted = r.tokens.clone();
                            // Cap emitted tokens to remaining output budget.
                            let rem = res.remaining_output();
                            if emitted.len() > rem {
                                emitted.truncate(rem);
                            }
                            // Trim any tokens at/after the first EOS token in the burst.
                            if !self.eos_token_ids.is_empty() {
                                if let Some(eos_pos) =
                                    emitted.iter().position(|t| self.eos_token_ids.contains(t))
                                {
                                    emitted.truncate(eos_pos);
                                    hit_eos = true;
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                            }
                            res.generated_tokens.extend_from_slice(&emitted);
                            self.decode_tokens_total = self
                                .decode_tokens_total
                                .saturating_add(emitted.len() as u64);

                            let (eff_offered, eff_accepted) = if r.offered_drafts > 0 {
                                (r.offered_drafts as usize, r.accepted_drafts as usize)
                            } else if committed.plan.kind == ProgramKind::Speculative
                                && planned_width > 1
                            {
                                let drafted = planned_width - 1;
                                let total_valid = emitted.len() + usize::from(hit_eos);
                                let accepted = total_valid.saturating_sub(1).min(drafted);
                                (drafted, accepted)
                            } else {
                                (0, 0)
                            };
                            if eff_offered > 0 {
                                offered_drafts_in_step = eff_offered as u64;
                                res.acceptance.age(emitted.len() as u64);
                                res.acceptance.observe_binary(
                                    eff_offered,
                                    eff_accepted,
                                    hit_eos
                                        || matches!(
                                            r.status,
                                            CompletionStatus::StoppedEos
                                                | CompletionStatus::StoppedLength
                                        ),
                                    &mut self.population_prior,
                                );
                            }
                            match r.status {
                                CompletionStatus::StoppedEos => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Stop);
                                }
                                CompletionStatus::StoppedLength => {
                                    finished = true;
                                    finish_reason = Some(FinishReason::Length);
                                }
                                _ => {}
                            }
                        }
                    }
                    if committed.plan.kind == ProgramKind::Speculative {
                        self.speculative_steps_total =
                            self.speculative_steps_total.saturating_add(1);
                        let drafted = if offered_drafts_in_step > 0 {
                            offered_drafts_in_step
                        } else {
                            planned_width.saturating_sub(1) as u64
                        };
                        let accepted = (emitted.len() + usize::from(hit_eos)) as u64;
                        self.speculative_drafted_tokens_total = self
                            .speculative_drafted_tokens_total
                            .saturating_add(drafted);
                        self.speculative_accepted_tokens_total = self
                            .speculative_accepted_tokens_total
                            .saturating_add(accepted);
                    }
                    if res.generated_tokens.len() >= res.max_output_tokens {
                        finished = true;
                        finish_reason.get_or_insert(FinishReason::Length);
                    }
                    committed_tokens_by_id.insert(res.handle.id, emitted.len() as f64);
                    bursts.push(GeneratedBurst {
                        handle: res.handle,
                        fence,
                        tokens: emitted,
                        finished,
                        finish_reason,
                        prompt_tokens_consumed: res.consumed_tokens,
                        cached_prompt_tokens: res.cached_prompt_tokens,
                        total_generated: res.generated_tokens.len(),
                    });
                    if finished {
                        if has_snapshot_prog {
                            res.needs_terminal_snapshot = true;
                            res.terminal_since_ns = self.now_ns;
                        } else {
                            slots_to_retire.push((lane.slot, false));
                        }
                    }
                }
            }
        }

        // 2b. Publish page-aligned prefill checkpoints reached in this frame and queue UMA snapshots.
        for (slot, consumed, role) in checkpoints_to_publish {
            self.publish_resident_prefill_checkpoint(slot, consumed, role, fence)?;
        }

        // 3. Update service history across all participants of this interval.
        let interval_ms = (credited_ns.max(1) as f64) / 1_000_000.0;
        for h in committed.participant_handles {
            if let Some(res) = self.resident.get_mut(&h.slot) {
                if res.handle.generation == h.generation && !res.cancelled {
                    let toks = committed_tokens_by_id
                        .get(&h.id)
                        .copied()
                        .unwrap_or(0.0);
                    let is_decode_step = matches!(
                        committed.plan.kind,
                        ProgramKind::Decode | ProgramKind::Speculative
                    );
                    res.service.record_interval(
                        fence,
                        interval_ms,
                        toks,
                        is_decode_step,
                        self.policy.adaptation_ms,
                    );
                }
            }
        }

        // 4. Retire finished/preempted slots behind `fence`.
        for (slot, requeue) in slots_to_retire {
            if let Some(r) = self.resident.remove(&slot) {
                self.release_resident_resources(&r, Fence(fence));
                self.free_slots.push_back(slot);
                if requeue && !r.cancelled {
                    self.requeue_preempted(r);
                }
            }
        }

        // 5. Also release any cancelled requests whose last submitted fence has now completed.
        let cancelled_ready: Vec<usize> = self
            .resident
            .iter()
            .filter(|(_, r)| r.cancelled && r.last_submitted_fence <= fence)
            .map(|(&s, _)| s)
            .collect();
        for slot in cancelled_ready {
            if let Some(r) = self.resident.remove(&slot) {
                self.release_resident_resources(&r, Fence(fence));
                self.free_slots.push_back(slot);
            }
        }

        Ok(bursts)
    }

    /// Report visible output publication for `(handle, fence)` to correct the delivery rate
    /// and reset host output age (`scheduling-runtime-design.md`).
    pub fn published_output(&mut self, handle: RequestHandle, fence: u64, now_ns: u64) {
        if let Some(res) = self.resident.get_mut(&handle.slot) {
            if res.handle == handle {
                res.service
                    .published_output(fence, now_ns, self.policy.adaptation_ms);
            }
        }
    }

    /// Cancel a queued, restoring, or active resident request cleanly.
    ///
    /// Waiter-safe: cancelling a waiter on a coalesced `RestoreTicket` detaches it without
    /// aborting the transfer or disturbing peer waiters!
    pub fn cancel_request(&mut self, request_id: u64) -> bool {
        // 1. Check waiting queue.
        if let Some(pos) = self.waiting.iter().position(|w| w.req.id == request_id) {
            let item = self.waiting.remove(pos).unwrap();
            if item.waiting_ticket.is_some() {
                let _ = self.restore_tickets.cancel_waiter(TemperRequestId(request_id));
            }
            return true;
        }
        // 2. Check resident requests.
        let slot_opt = self
            .resident
            .values()
            .find(|r| r.handle.id == request_id)
            .map(|r| r.handle.slot);
        if let Some(slot) = slot_opt {
            let can_release_now = self
                .resident
                .get(&slot)
                .map(|r| r.last_submitted_fence <= self.last_completed_fence)
                .unwrap_or(false);
            if can_release_now {
                if let Some(r) = self.resident.remove(&slot) {
                    self.release_resident_resources(&r, Fence(self.last_completed_fence));
                    self.free_slots.push_back(slot);
                }
            } else if let Some(r) = self.resident.get_mut(&slot) {
                r.cancelled = true;
            }
            return true;
        }
        false
    }

    /// Publish a resident GPU prefix checkpoint into `prefix_tree` keyed by
    /// `PrefixHistory::with_core_parameters` (salted by `affects_prefix_cache` parameters).
    pub fn publish_checkpoint(
        &mut self,
        parent: Option<CheckpointId>,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
        tail_pages: Vec<PageId>,
        snapshot: SnapshotId,
        role: RetentionRole,
    ) -> Result<CheckpointId, ForgeError> {
        let hist = self.prefix_history_for(tokens, core_parameters);
        let consumed = tokens.len() as u64;
        let key = hist.key_at(consumed).ok_or_else(|| {
            ForgeError::Contract("prefix history key out of bounds".to_string())
        })?;
        let bucket_digest = hist.bucket_digest_at(consumed).ok_or_else(|| {
            ForgeError::Contract("prefix history bucket digest out of bounds".to_string())
        })?;
        let cid = self.prefix_tree.publish(
            parent,
            key,
            bucket_digest,
            tail_pages,
            snapshot,
            role,
            Fence(self.last_completed_fence),
        )?;
        Ok(cid)
    }

    /// Offer an immutable GPU prefix checkpoint to `temper`'s NVMe `HostStore` (background spill).
    pub fn offer_checkpoint_to_host(
        &mut self,
        tokens: &[u32],
        full_pages: Vec<Vec<u8>>,
        row: Vec<u8>,
    ) -> Result<bool, ForgeError> {
        self.offer_checkpoint_to_host_with_core_parameters(tokens, &[], full_pages, row)
    }

    /// Offer an immutable GPU prefix checkpoint with explicit `core_parameters` salting to
    /// `temper`'s NVMe `HostStore`.
    pub fn offer_checkpoint_to_host_with_core_parameters(
        &mut self,
        tokens: &[u32],
        core_parameters: &[(String, f32)],
        full_pages: Vec<Vec<u8>>,
        row: Vec<u8>,
    ) -> Result<bool, ForgeError> {
        if self.host_store.is_none() {
            return Ok(false);
        }
        let hist = self.prefix_history_for(tokens, core_parameters);
        let consumed = (tokens.len() / self.page_tokens) * self.page_tokens;
        if consumed == 0 {
            return Ok(false);
        }
        let Some(key) = hist.key_at(consumed as u64) else {
            return Ok(false);
        };
        let Some(bucket_digest) = hist.bucket_digest_at(consumed as u64) else {
            return Ok(false);
        };
        let Some(store) = self.host_store.as_mut() else {
            return Ok(false);
        };
        let outcome = store.store(StoreOffer {
            key,
            offered_ancestors: Vec::new(),
            bucket_digest,
            full_pages,
            row,
        })?;
        Ok(matches!(outcome, superalloy_temper::StoreOutcome::Queued))
    }

    /// Drain `temper` disk writes cleanly during shutdown (Gate G7).
    pub fn drain_temper(&mut self, timeout: Duration) -> Result<(), ForgeError> {
        if let Some(store) = self.host_store.as_mut() {
            store.close_with_drain(timeout)?;
        }
        Ok(())
    }

    /// Read prompt + generated tokens for an active resident slot.
    pub fn resident_tokens(&self, slot: usize) -> Option<(&[u32], &[u32])> {
        self.resident
            .get(&slot)
            .map(|r| (r.prompt_tokens.as_slice(), r.generated_tokens.as_slice()))
    }

    /// Read the active handle on `slot`.
    pub fn resident_handle(&self, slot: usize) -> Option<RequestHandle> {
        self.resident.get(&slot).map(|r| r.handle)
    }

    /// Read a lightweight staging snapshot of an active resident request by `request_id`.
    ///
    /// `physical_pages` are returned in logical page order (pinned prefix checkpoint chain
    /// followed by the request's owned execution pages).
    pub fn active_request_stage_view(&self, request_id: u64) -> Option<ActiveRequestStageView> {
        let r = self
            .resident
            .values()
            .find(|r| r.handle.id == request_id)?;
        let inflight_prefill: usize = self
            .inflight
            .iter()
            .flat_map(|c| c.plan.lanes.iter())
            .filter(|l| l.request_id == r.handle.id && l.generation == r.handle.generation)
            .map(|l| match l.phase {
                PlannedPhase::Prefill { tokens, .. } => tokens,
                _ => 0,
            })
            .sum();
        let staged_consumed = (r.consumed_tokens + inflight_prefill).min(r.prompt_tokens.len());
        let mut physical_pages = Vec::new();
        if let Some(cid) = r.pinned_checkpoint {
            if let Ok(chain) = self.prefix_tree.full_page_chain(cid) {
                physical_pages.extend(chain.into_iter().map(|p| p.0));
            }
        }
        physical_pages.extend(r.owned_pages.iter().map(|p| p.0));
        let (temperature, top_p, top_k) = r
            .sampling
            .map(|s| (s.temperature, s.top_p, s.top_k.max(0) as u32))
            .unwrap_or((1.0, 1.0, 0));
        Some(ActiveRequestStageView {
            prompt_tokens: r.prompt_tokens.clone(),
            consumed_tokens: staged_consumed,
            generated_tokens: r.generated_tokens.clone(),
            physical_pages,
            max_output_tokens: r.max_output_tokens,
            temperature,
            top_p,
            top_k,
            seed: r.seed,
            core_parameters: self.stage_core_parameters(&r.core_parameters),
        })
    }

    fn compute_checkpoint_targets(
        &self,
        prompt_len: usize,
        resident_consumed: usize,
        cuts: &[MessageCut],
    ) -> Vec<(usize, RetentionRole)> {
        if !self.prefix_cache_enabled || !self.has_program_kind(ProgramKind::Prefill) {
            return Vec::new();
        }
        let mut by_offset: BTreeMap<usize, RetentionRole> = BTreeMap::new();
        for cut in cuts {
            if cut.token_offset >= self.page_tokens {
                let aligned = (cut.token_offset / self.page_tokens) * self.page_tokens;
                if aligned > resident_consumed && aligned < prompt_len {
                    by_offset
                        .entry(aligned)
                        .and_modify(|existing| {
                            if cut.role > *existing {
                                *existing = cut.role;
                            }
                        })
                        .or_insert(cut.role);
                }
            }
        }
        let final_boundary = (prompt_len.saturating_sub(1) / self.page_tokens) * self.page_tokens;
        if final_boundary > resident_consumed && final_boundary < prompt_len {
            by_offset
                .entry(final_boundary)
                .or_insert(RetentionRole::Endpoint);
        }
        by_offset.into_iter().collect()
    }

    fn publish_resident_prefill_checkpoint(
        &mut self,
        slot: usize,
        consumed: usize,
        role: RetentionRole,
        fence: u64,
    ) -> Result<(), ForgeError> {
        if consumed == 0 || consumed % self.page_tokens != 0 {
            return Ok(());
        }
        let (old_pinned, pinned_consumed, tokens_prefix, core_params, owned_len) = {
            let Some(res) = self.resident.get(&slot) else {
                return Ok(());
            };
            if res.cancelled || res.consumed_tokens < consumed {
                return Ok(());
            }
            let pinned_consumed = res
                .pinned_checkpoint
                .and_then(|cid| self.prefix_tree.get(cid))
                .map(|n| n.key.consumed_tokens as usize)
                .unwrap_or(0);
            (
                res.pinned_checkpoint,
                pinned_consumed,
                res.prompt_tokens[..consumed].to_vec(),
                res.core_parameters.clone(),
                res.owned_pages.len(),
            )
        };
        if consumed <= pinned_consumed {
            return Ok(());
        }
        let delta_pages = (consumed - pinned_consumed) / self.page_tokens;
        if delta_pages == 0 || owned_len < delta_pages {
            return Ok(());
        }

        let hist = self.prefix_history_for(&tokens_prefix, &core_params);
        let Some(key) = hist.key_at(consumed as u64) else {
            return Ok(());
        };
        let Some(bucket_digest) = hist.bucket_digest_at(consumed as u64) else {
            return Ok(());
        };

        // Handle concurrent duplicate prefix cleanly: adopt the existing node and retire our
        // duplicate pages without allocating another snapshot row.
        if let Some(existing_id) = self.prefix_tree.id_for_key(&key) {
            self.prefix_tree.pin(existing_id)?;
            let _ = self.prefix_tree.touch(existing_id);
            if let Some(old_cid) = old_pinned {
                let _ = self.prefix_tree.unpin(old_cid);
            }
            let dup_pages: Vec<PageId> = {
                let res = self.resident.get_mut(&slot).expect("slot present");
                res.pinned_checkpoint = Some(existing_id);
                res.owned_pages.drain(..delta_pages).collect()
            };
            if !dup_pages.is_empty() {
                self.prefix_tree
                    .enqueue_retired(superalloy_temper::RetiredResources {
                        pages: dup_pages,
                        snapshot: None,
                        retire_after: Fence(fence),
                    });
            }
            return Ok(());
        }

        if !self.ensure_free_snapshot(fence) {
            return Ok(());
        }
        let Some(snap) = self.prefix_tree.snapshots.alloc() else {
            return Ok(());
        };

        let tail_pages: Vec<PageId> = {
            let res = self.resident.get_mut(&slot).expect("slot present");
            res.owned_pages.drain(..delta_pages).collect()
        };

        match self.prefix_tree.publish(
            old_pinned,
            key,
            bucket_digest,
            tail_pages.clone(),
            snap,
            role,
            Fence(fence),
        ) {
            Ok(new_cid) => {
                self.prefix_tree.pin(new_cid)?;
                if let Some(old_cid) = old_pinned {
                    let _ = self.prefix_tree.unpin(old_cid);
                }
                if let Some(res) = self.resident.get_mut(&slot) {
                    res.pinned_checkpoint = Some(new_cid);
                }
                let has_host_store = self.host_store.is_some();
                let full_pages = if has_host_store {
                    self.prefix_tree.full_page_chain(new_cid).unwrap_or_default()
                } else {
                    Vec::new()
                };
                self.pending_uma_snapshots.push(PendingUmaSnapshot {
                    dst_snapshot: snap,
                    src_slot: slot,
                    checkpoint_id: new_cid,
                    tokens: if has_host_store {
                        tokens_prefix
                    } else {
                        Vec::new()
                    },
                    core_parameters: if has_host_store {
                        core_params
                    } else {
                        Vec::new()
                    },
                    full_pages,
                });
            }
            Err(_) => {
                // Rollback cleanly so neither pages nor snapshot row are leaked.
                self.prefix_tree.snapshots.free(snap);
                if let Some(res) = self.resident.get_mut(&slot) {
                    let mut restored = tail_pages;
                    restored.append(&mut res.owned_pages);
                    res.owned_pages = restored;
                }
            }
        }
        Ok(())
    }

    fn release_resident_resources(&mut self, r: &ResidentRequest, fence: Fence) {
        if let Some(cid) = r.pinned_checkpoint {
            let _ = self.prefix_tree.unpin(cid);
        }
        if !r.owned_pages.is_empty() {
            self.prefix_tree
                .enqueue_retired(superalloy_temper::RetiredResources {
                    pages: r.owned_pages.clone(),
                    snapshot: None,
                    retire_after: fence,
                });
        }
    }

    #[inline]
    fn pages_for_tokens(&self, tokens: usize) -> usize {
        if tokens == 0 {
            0
        } else {
            tokens.div_ceil(self.page_tokens)
        }
    }
}

impl ResidentRequest {
    #[inline]
    fn remaining_prompt(&self) -> usize {
        self.prompt_tokens.len().saturating_sub(self.consumed_tokens)
    }

    #[inline]
    fn remaining_output(&self) -> usize {
        self.max_output_tokens
            .saturating_sub(self.generated_tokens.len())
    }
}
