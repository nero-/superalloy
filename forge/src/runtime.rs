//! Dedicated P-core-pinned OS model worker thread owning `ProgramExecutor` +
//! `UsefulWorkScheduler` + `SingleRankCoordinator`, bridged via bounded channels to Axum.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use superalloy_ingot::proto::{DefaultSamplingParameters, FrontendContract};
use superalloy_ingot::ResolvedSamplingRequest;
use superalloy_lattice::{RankConsensus, RankCoordinator, SingleRankCoordinator};
use superalloy_temper::HostStore;
use tokio::sync::mpsc as tokio_mpsc;

use crate::error::ForgeError;
use crate::executor::{PipeliningContext, PoisonState, ProgramExecutor};
use crate::frontend::{
    ChatTemplate, CompiledGrammar, NativeTokenizer, ParsedToolCall, StopConfig,
    StreamingOutputParser,
};
use crate::metrics::ForgeMetrics;
use crate::model::NativeModel;
use crate::scheduler::policy::{PolicyConfig, ScheduledPlan};
use crate::scheduler::{FinishReason, SchedulerRequest, UsefulWorkScheduler};

/// Engine-level runtime configuration.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub queue_capacity: usize,
    pub policy: PolicyConfig,
    pub api_key: Option<String>,
    pub drain_timeout: Duration,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            queue_capacity: 64,
            policy: PolicyConfig::balanced(),
            api_key: None,
            drain_timeout: Duration::from_secs(5),
        }
    }
}

/// Request submitted from an HTTP / SSE / WebSocket route into the P-core model worker.
#[derive(Debug)]
pub struct InferenceRequest {
    pub prompt_tokens: Vec<u32>,
    pub max_output_tokens: usize,
    pub sampling: ResolvedSamplingRequest,
    pub seed: u64,
    pub verbatim: bool,
    pub stops: StopConfig,
    pub grammar: Option<CompiledGrammar>,
}

/// Streamed event pushed from the P-core worker back to the Tokio HTTP/SSE/WS handler.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta {
        content: String,
        reasoning: String,
        tool_calls: Vec<ParsedToolCall>,
        token_ids: Vec<u32>,
        token_timestamps_ms: Vec<u64>,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
    Error {
        message: String,
        poisoned: bool,
    },
}

/// Static model metadata cached in [`EngineHandle`] for zero-lock HTTP `/v1/models` and `/api/show`.
#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub model_id: String,
    pub identity: String,
    pub deployment_id: String,
    pub max_active: usize,
    pub max_sequence_tokens: usize,
    pub effective_max_context: usize,
    pub page_tokens: usize,
    pub vocab_size: usize,
    pub sampling_defaults: DefaultSamplingParameters,
    pub frontend_contract: Option<FrontendContract>,
}

enum WorkerCommand {
    Submit {
        request_id: u64,
        req: InferenceRequest,
        tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    },
    Cancel {
        request_id: u64,
    },
    InjectFault {
        reason: String,
    },
    Shutdown {
        timeout: Duration,
    },
}

struct ActiveStreamState {
    parser: StreamingOutputParser,
    grammar: Option<CompiledGrammar>,
    tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    completion_tokens: usize,
    finished: bool,
}

/// Cloneable thread-safe handle passed into Axum routes & shutdown hooks.
#[derive(Clone)]
pub struct EngineHandle {
    cmd_tx: mpsc::Sender<WorkerCommand>,
    pub info: Arc<ModelInfo>,
    pub tokenizer: Arc<NativeTokenizer>,
    pub chat_template: Arc<ChatTemplate>,
    pub metrics: Arc<ForgeMetrics>,
    pub poison: Arc<PoisonState>,
    draining: Arc<AtomicBool>,
    next_request_id: Arc<AtomicU64>,
    tracked_ingress: Arc<AtomicU64>,
    ingress_limit: usize,
    api_key: Option<String>,
    worker_join: Arc<Mutex<Option<JoinHandle<()>>>>,
    drain_timeout: Duration,
}

impl EngineHandle {
    /// Start the dedicated P-core model worker thread owning `model`, `host_store`, and `scheduler`.
    pub fn start(
        model: NativeModel,
        tokenizer: NativeTokenizer,
        chat_template: ChatTemplate,
        host_store: Option<Box<dyn HostStore>>,
        config: EngineConfig,
    ) -> Result<Self, ForgeError> {
        let serving = model.serving_contract().clone();
        let max_active = serving.max_active as usize;
        let max_seq = serving.max_sequence_tokens as usize;
        let page_tokens = serving.page_tokens as usize;
        let vocab_size = serving
            .vocab
            .as_ref()
            .map(|v| v.vocabulary as usize)
            .unwrap_or(tokenizer.vocab_size());
        let sampling_defaults = serving
            .sampling_defaults
            .expect("validated ServingContract has sampling_defaults");

        let info = Arc::new(ModelInfo {
            model_id: serving.model_id.clone(),
            identity: serving.identity.clone(),
            deployment_id: model.deployment_id.clone(),
            max_active,
            max_sequence_tokens: max_seq,
            effective_max_context: model.sizing.effective_max_context as usize,
            page_tokens,
            vocab_size,
            sampling_defaults,
            frontend_contract: serving.frontend.clone(),
        });

        let poison = PoisonState::new();
        let constrained_max_inflight = Arc::new(AtomicU64::new(0));
        let metrics = ForgeMetrics::new(
            Arc::clone(&constrained_max_inflight),
            model.sizing.total_kv_pages,
            model.post_load_residency_bytes,
        );

        let scheduler = UsefulWorkScheduler::new(
            &serving.model_id,
            &serving.graphs,
            max_active,
            max_seq,
            page_tokens,
            model.sizing.page_bytes_total,
            model.sizing.state_row_bytes,
            model.sizing.total_kv_pages,
            model.sizing.first_snapshot_row,
            model.sizing.snapshot_rows,
            config.queue_capacity,
            config.policy,
            host_store,
        )?;
        let ingress_limit = scheduler.ingress_limit();
        let device_ordinal = model.config.device_ordinal;
        let executor = ProgramExecutor::new(
            model,
            Arc::clone(&poison),
            Arc::clone(&constrained_max_inflight),
        )?;

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let tokenizer_arc = Arc::new(tokenizer);
        let chat_template_arc = Arc::new(chat_template);
        let tracked_ingress = Arc::new(AtomicU64::new(0));
        let draining = Arc::new(AtomicBool::new(false));

        let worker_poison = Arc::clone(&poison);
        let worker_metrics = Arc::clone(&metrics);
        let worker_tok = Arc::clone(&tokenizer_arc);
        let worker_info = Arc::clone(&info);
        let worker_tracked = Arc::clone(&tracked_ingress);

        let handle = thread::Builder::new()
            .name("superalloy-forge-pcore".to_string())
            .spawn(move || {
                // Pin dedicated model worker thread to Apple Silicon P-core QoS (`flux`).
                let _ = superalloy_flux::pin_current_thread_pcore();

                let coordinator = SingleRankCoordinator::new(device_ordinal);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    run_worker_loop(
                        executor,
                        scheduler,
                        coordinator,
                        cmd_rx,
                        worker_tok,
                        worker_info,
                        worker_metrics,
                        worker_tracked,
                    );
                }));
                if let Err(payload) = result {
                    let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                        (*s).to_string()
                    } else if let Some(s) = payload.downcast_ref::<String>() {
                        s.clone()
                    } else {
                        "unknown panic in P-core model worker".to_string()
                    };
                    worker_poison.poison(format!("worker thread panicked: {msg}"));
                }
            })
            .map_err(ForgeError::Io)?;

        Ok(Self {
            cmd_tx,
            info,
            tokenizer: tokenizer_arc,
            chat_template: chat_template_arc,
            metrics,
            poison,
            draining,
            next_request_id: Arc::new(AtomicU64::new(1)),
            tracked_ingress,
            ingress_limit,
            api_key: config.api_key,
            worker_join: Arc::new(Mutex::new(Some(handle))),
            drain_timeout: config.drain_timeout,
        })
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_poisoned()
    }

    #[inline]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_healthy(&self) -> bool {
        !self.is_poisoned() && !self.is_draining()
    }

    pub fn poison_reason(&self) -> Option<String> {
        self.poison.reason()
    }

    /// Inject a permanent executor fault (for Gate G7 fail-stop verification).
    pub fn inject_fault(&self, reason: impl Into<String>) {
        let msg = reason.into();
        self.poison.poison(msg.clone());
        let _ = self.cmd_tx.send(WorkerCommand::InjectFault { reason: msg });
    }

    /// Validate sampling temperature strictly (`temperature == 0.0` rejected with `HTTP 400`).
    pub fn resolve_sampling(
        &self,
        temperature: Option<f32>,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
    ) -> Result<ResolvedSamplingRequest, ForgeError> {
        if let Some(t) = temperature {
            if !t.is_finite() || t <= 0.0 {
                return Err(ForgeError::InvalidRequest(
                    "temperature must be finite and > 0.0 (temperature == 0.0 is unsupported)"
                        .to_string(),
                ));
            }
        }
        Ok(self.info.sampling_defaults.resolve_request(
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        ))
    }

    /// Admit a request onto the bounded ingress queue (`<= queue_capacity + max_active`).
    pub fn submit(
        &self,
        req: InferenceRequest,
    ) -> Result<(u64, tokio_mpsc::UnboundedReceiver<StreamEvent>), ForgeError> {
        if self.is_poisoned() {
            return Err(ForgeError::Poisoned(
                self.poison_reason()
                    .unwrap_or_else(|| "executor poisoned".to_string()),
            ));
        }
        if self.is_draining() {
            return Err(ForgeError::Draining);
        }
        if req.prompt_tokens.is_empty() {
            return Err(ForgeError::InvalidRequest(
                "prompt must not be empty".to_string(),
            ));
        }
        if req.prompt_tokens.len() > self.info.effective_max_context {
            return Err(ForgeError::InvalidRequest(format!(
                "prompt length {} exceeds max context {}",
                req.prompt_tokens.len(),
                self.info.effective_max_context
            )));
        }

        // Atomic ingress bound check (`queue_capacity + max_active`).
        let prev = self.tracked_ingress.fetch_add(1, Ordering::AcqRel);
        if (prev as usize) >= self.ingress_limit {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Overloaded);
        }

        let request_id = self.next_request_id.fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = tokio_mpsc::unbounded_channel();
        if self
            .cmd_tx
            .send(WorkerCommand::Submit {
                request_id,
                req,
                tx,
            })
            .is_err()
        {
            self.tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            return Err(ForgeError::Poisoned("model worker channel closed".to_string()));
        }
        Ok((request_id, rx))
    }

    pub fn cancel(&self, request_id: u64) {
        let _ = self.cmd_tx.send(WorkerCommand::Cancel { request_id });
    }

    /// Initiate clean shutdown drain (`SIGTERM` handler): rejects new requests (`503`),
    /// drains active GPU fences and `temper` disk writes, and joins the P-core worker thread.
    pub fn shutdown_drain(&self) {
        self.draining.store(true, Ordering::Release);
        let _ = self.cmd_tx.send(WorkerCommand::Shutdown {
            timeout: self.drain_timeout,
        });
        if let Ok(mut guard) = self.worker_join.lock() {
            if let Some(jh) = guard.take() {
                let _ = jh.join();
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_worker_loop(
    mut executor: ProgramExecutor,
    mut scheduler: UsefulWorkScheduler,
    coordinator: SingleRankCoordinator,
    cmd_rx: mpsc::Receiver<WorkerCommand>,
    tokenizer: Arc<NativeTokenizer>,
    info: Arc<ModelInfo>,
    metrics: Arc<ForgeMetrics>,
    tracked_ingress: Arc<AtomicU64>,
) {
    let start_instant = Instant::now();
    let mut streams: HashMap<u64, ActiveStreamState> = HashMap::new();
    let mut shutting_down = false;
    let mut shutdown_timeout = Duration::from_secs(5);

    loop {
        let now_ns = start_instant.elapsed().as_nanos() as u64;

        // 1. Drain incoming commands (block briefly only when idle).
        let is_idle = scheduler.total_tracked_requests() == 0 && executor.inflight_count() == 0;
        let first_cmd = if is_idle && !shutting_down {
            match cmd_rx.recv_timeout(Duration::from_millis(5)) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    shutting_down = true;
                    None
                }
            }
        } else {
            match cmd_rx.try_recv() {
                Ok(c) => Some(c),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    shutting_down = true;
                    None
                }
            }
        };

        let mut cmds = Vec::new();
        if let Some(c) = first_cmd {
            cmds.push(c);
        }
        while let Ok(c) = cmd_rx.try_recv() {
            cmds.push(c);
        }

        for cmd in cmds {
            match cmd {
                WorkerCommand::Submit {
                    request_id,
                    req,
                    tx,
                } => {
                    if executor.is_poisoned() {
                        let _ = tx.send(StreamEvent::Error {
                            message: executor
                                .poison_state()
                                .reason()
                                .unwrap_or_else(|| "executor poisoned".to_string()),
                            poisoned: true,
                        });
                        metrics
                            .requests_failed_total
                            .fetch_add(1, Ordering::Relaxed);
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    let prompt_len = req.prompt_tokens.len();
                    let constrained = req.grammar.is_some();
                    let has_host_stops = req.stops.has_stops();
                    let parser = StreamingOutputParser::from_contract(
                        info.frontend_contract.as_ref(),
                        req.verbatim,
                        req.stops,
                    );
                    let sched_req = SchedulerRequest {
                        id: request_id,
                        prompt_tokens: req.prompt_tokens,
                        max_output_tokens: req.max_output_tokens,
                        seed: req.seed,
                        constrained,
                        has_host_stops,
                        arrival_ns: now_ns,
                    };
                    if let Err(e) = scheduler.enqueue_request(sched_req) {
                        let _ = tx.send(StreamEvent::Error {
                            message: e.to_string(),
                            poisoned: false,
                        });
                        metrics
                            .requests_failed_total
                            .fetch_add(1, Ordering::Relaxed);
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        continue;
                    }
                    metrics
                        .tokens_prompt_total
                        .fetch_add(prompt_len as u64, Ordering::Relaxed);
                    streams.insert(
                        request_id,
                        ActiveStreamState {
                            parser,
                            grammar: req.grammar,
                            tx,
                            prompt_tokens: prompt_len,
                            completion_tokens: 0,
                            finished: false,
                        },
                    );
                }
                WorkerCommand::Cancel { request_id } => {
                    scheduler.cancel_request(request_id);
                    if streams.remove(&request_id).is_some() {
                        tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                WorkerCommand::InjectFault { reason } => {
                    executor.inject_fault(reason);
                }
                WorkerCommand::Shutdown { timeout } => {
                    shutting_down = true;
                    shutdown_timeout = timeout;
                }
            }
        }

        // 2. If permanently poisoned, fail every active stream cleanly and wait for shutdown.
        if executor.is_poisoned() {
            let reason = executor
                .poison_state()
                .reason()
                .unwrap_or_else(|| "executor poisoned".to_string());
            for (req_id, st) in streams.drain() {
                let _ = st.tx.send(StreamEvent::Error {
                    message: reason.clone(),
                    poisoned: true,
                });
                scheduler.cancel_request(req_id);
                metrics
                    .requests_failed_total
                    .fetch_add(1, Ordering::Relaxed);
                tracked_ingress.fetch_sub(1, Ordering::AcqRel);
            }
            metrics.update_scheduler_snapshot(scheduler.metrics_snapshot());
            if shutting_down {
                break;
            }
            thread::sleep(Duration::from_millis(5));
            continue;
        }

        // 3. Advance scheduler, apply any restored NVMe checkpoints to UMA buffers, grow pages.
        if let Err(e) = scheduler.advance_to(now_ns) {
            executor.inject_fault(format!("scheduler advance failed: {e}"));
            continue;
        }
        for (_tid, payload, pages, snap) in scheduler.drain_ready_restores() {
            for (pid, pbytes) in pages.iter().zip(payload.pages.iter()) {
                let _ = executor.model_mut().write_kv_page_bytes(pid.0, pbytes);
            }
            if let Some(row_bytes) = payload.row {
                let _ = executor.model_mut().write_state_row_bytes(snap.0, &row_bytes);
            }
        }
        let _ = scheduler.ensure_decode_page_growth();

        // 4. Plan & submit next GPU step while pipeline slot is open.
        if !shutting_down || scheduler.active_count() > 0 {
            if let Some(plan) = scheduler.plan() {
                // Upload per-lane input bindings & optional grammar allowlist mask before dispatch.
                if let Err(e) = upload_plan_inputs(&mut executor, &plan, &streams, &tokenizer) {
                    executor.inject_fault(format!("input upload failed: {e}"));
                    continue;
                }

                let pipe_ctx = PipeliningContext {
                    program_kind: Some(plan.kind),
                    has_active_grammar: plan.constrained,
                    has_host_stops: plan.has_host_stops,
                    has_host_pending_tokens: plan.has_host_pending_tokens,
                    cost_unknown_or_stale: plan.estimated_duration_ns == 0,
                    is_phase_transition: false,
                };
                match executor.submit(plan.program_index, pipe_ctx) {
                    Ok(fence) => {
                        if let Err(e) = scheduler.commit(&plan, fence) {
                            executor.inject_fault(format!("scheduler commit failed: {e}"));
                            continue;
                        }
                    }
                    Err(e) => {
                        executor.inject_fault(format!("executor submit failed: {e}"));
                        continue;
                    }
                }
            }
        }

        // 5. Reap completed GPU frame(s) and deliver parsed UTF-8 / reasoning / tool deltas.
        let completed_res = if executor.inflight_count() > 0
            && (executor.inflight_count() >= 2 || scheduler.plan().is_none() || shutting_down)
        {
            executor.wait_next_completion(10_000)
        } else {
            executor.try_poll_completion()
        };

        match completed_res {
            Ok(Some(frame)) => {
                // Single-rank (M1) / multi-rank (M5) consensus vote check.
                let vote = RankConsensus {
                    sequence: frame.fence,
                    status_code: 0,
                    completion_digest: [0u8; 32],
                };
                if let Err(e) = coordinator.exchange_consensus(vote) {
                    executor.inject_fault(format!("rank consensus failed: {e}"));
                    continue;
                }

                let done_ns = start_instant.elapsed().as_nanos() as u64;
                let now_epoch_ms = unix_timestamp_ms();
                let plan_reason = scheduler
                    .complete(frame.fence, &frame.records, frame.timing, done_ns);
                match plan_reason {
                    Ok(bursts) => {
                        metrics.record_execution(
                            crate::scheduler::policy::SelectionReason::Ordinary,
                            frame.timing.gpu_duration_ns.max(1),
                        );

                        for burst in bursts {
                            let req_id = burst.handle.id;
                            let mut stream_finished = burst.finished;
                            let mut finish_reason = burst.finish_reason;

                            if let Some(st) = streams.get_mut(&req_id) {
                                let mut out_content = String::new();
                                let mut out_reasoning = String::new();
                                let mut out_tools = Vec::new();
                                let mut emitted_ids = Vec::new();
                                let mut emitted_ts = Vec::new();

                                for &tok in &burst.tokens {
                                    let tok_bytes = tokenizer.decode_token_bytes(tok);
                                    if let Some(g) = st.grammar.as_mut() {
                                        let _ = g.advance_bytes(tok_bytes);
                                    }
                                    match st.parser.push_token(tok, tok_bytes) {
                                        Ok(delta) => {
                                            emitted_ids.push(tok);
                                            emitted_ts.push(now_epoch_ms);
                                            st.completion_tokens += 1;
                                            metrics
                                                .tokens_generated_total
                                                .fetch_add(1, Ordering::Relaxed);
                                            out_content.push_str(&delta.content);
                                            out_reasoning.push_str(&delta.reasoning);
                                            out_tools.extend(delta.tool_calls);
                                            if delta.matched_stop {
                                                stream_finished = true;
                                                finish_reason = Some(FinishReason::Stop);
                                                scheduler.cancel_request(req_id);
                                                break;
                                            }
                                            if st
                                                .grammar
                                                .as_ref()
                                                .map(CompiledGrammar::is_complete)
                                                .unwrap_or(false)
                                            {
                                                stream_finished = true;
                                                finish_reason = Some(FinishReason::Stop);
                                                scheduler.cancel_request(req_id);
                                                break;
                                            }
                                        }
                                        Err(e) => {
                                            let _ = st.tx.send(StreamEvent::Error {
                                                message: e.to_string(),
                                                poisoned: false,
                                            });
                                            st.finished = true;
                                            scheduler.cancel_request(req_id);
                                            break;
                                        }
                                    }
                                }

                                if stream_finished && !st.finished {
                                    if let Ok(tail) = st.parser.finish() {
                                        out_content.push_str(&tail.content);
                                        out_reasoning.push_str(&tail.reasoning);
                                        out_tools.extend(tail.tool_calls);
                                    }
                                }

                                if !out_content.is_empty()
                                    || !out_reasoning.is_empty()
                                    || !out_tools.is_empty()
                                    || !emitted_ids.is_empty()
                                {
                                    scheduler.published_output(burst.handle, burst.fence, done_ns);
                                    let _ = st.tx.send(StreamEvent::Delta {
                                        content: out_content,
                                        reasoning: out_reasoning,
                                        tool_calls: out_tools,
                                        token_ids: emitted_ids,
                                        token_timestamps_ms: emitted_ts,
                                    });
                                }

                                if stream_finished && !st.finished {
                                    st.finished = true;
                                    let _ = st.tx.send(StreamEvent::Done {
                                        finish_reason: finish_reason.unwrap_or(FinishReason::Stop),
                                        prompt_tokens: st.prompt_tokens,
                                        completion_tokens: st.completion_tokens,
                                    });
                                    metrics
                                        .requests_completed_total
                                        .fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }

                        // Prune completed streams and decrement ingress counter.
                        let done_ids: Vec<u64> = streams
                            .iter()
                            .filter(|(_, s)| s.finished)
                            .map(|(&id, _)| id)
                            .collect();
                        for id in done_ids {
                            streams.remove(&id);
                            tracked_ingress.fetch_sub(1, Ordering::AcqRel);
                        }
                    }
                    Err(e) => {
                        executor.inject_fault(format!("scheduler complete failed: {e}"));
                        continue;
                    }
                }
            }
            Ok(None) => {}
            Err(e) => {
                executor.inject_fault(format!("executor completion failed: {e}"));
                continue;
            }
        }

        metrics.update_scheduler_snapshot(scheduler.metrics_snapshot());

        if shutting_down && scheduler.active_count() == 0 && executor.inflight_count() == 0 {
            break;
        }
    }

    // Clean Gate G7 shutdown: drain `temper` NVMe writes and GPU fences before exiting.
    let _ = scheduler.drain_temper(shutdown_timeout);
    coordinator.shutdown();
    let _ = executor.shutdown_drain(shutdown_timeout);
}

/// Stage per-lane host input bindings (`ValueSource::RequestSlot`, `RequestGeneration`,
/// `GrammarMask`, `PrefillRow`) into the upcoming frame's disjoint staging buffer so 2-frame
/// pipelining is 100% race-free on shared UMA buffers.
fn upload_plan_inputs(
    executor: &mut ProgramExecutor,
    plan: &ScheduledPlan,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
) -> Result<(), ForgeError> {
    use superalloy_ingot::proto::ValueSource;

    let inputs = executor.model().programs()[plan.program_index]
        .contract
        .inputs
        .clone();
    let lane_cap = executor.model().transport.lane_capacity;

    for binding in inputs {
        let src = ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified);
        match src {
            ValueSource::RequestSlot => {
                let mut slots = vec![0i32; lane_cap];
                for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                    slots[i] = lane.slot as i32;
                }
                let bytes: Vec<u8> = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
                executor.stage_input_write(binding.allocation_id, binding.byte_offset, &bytes)?;
            }
            ValueSource::RequestGeneration => {
                let mut gens = vec![0i64; lane_cap];
                for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                    gens[i] = lane.generation as i64;
                }
                let bytes: Vec<u8> = gens.iter().flat_map(|v| v.to_le_bytes()).collect();
                executor.stage_input_write(binding.allocation_id, binding.byte_offset, &bytes)?;
            }
            ValueSource::PrefillRow => {
                executor.stage_input_write(
                    binding.allocation_id,
                    binding.byte_offset,
                    &plan.prefill_row.to_le_bytes(),
                )?;
            }
            ValueSource::GrammarMask => {
                let max_len = executor
                    .model()
                    .allocation(binding.allocation_id)
                    .map(|a| a.buffer.len().saturating_sub(binding.byte_offset as usize))
                    .unwrap_or(0);
                if max_len > 0 {
                    let mask_bytes: Vec<u8> = if let Some(grammar) = plan
                        .lanes
                        .first()
                        .and_then(|l| streams.get(&l.request_id))
                        .and_then(|st| st.grammar.as_ref())
                    {
                        grammar
                            .compute_token_mask(tokenizer)
                            .iter()
                            .flat_map(|w| w.to_le_bytes())
                            .collect()
                    } else {
                        vec![0xFFu8; tokenizer.vocab_size().div_ceil(32) * 4]
                    };
                    let write_len = mask_bytes.len().min(max_len);
                    if write_len > 0 {
                        executor.stage_input_write(
                            binding.allocation_id,
                            binding.byte_offset,
                            &mask_bytes[..write_len],
                        )?;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn unix_timestamp_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}
