//! Dedicated P-core-pinned OS model worker thread owning `ProgramExecutor` +
//! `UsefulWorkScheduler` + `SingleRankCoordinator`, bridged via bounded channels to Axum.

use std::collections::{BTreeMap, HashMap};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use superalloy_ingot::proto::{
    CoreParameterSpec, DefaultSamplingParameters, FrontendContract, InputIndexing, ProgramKind,
    ValueSource, VisionCapacity,
};
use superalloy_ingot::ResolvedSamplingRequest;
use superalloy_lattice::{RankConsensus, RankCoordinator, SingleRankCoordinator};
use superalloy_temper::HostStore;
use tokio::sync::mpsc as tokio_mpsc;

use crate::error::ForgeError;
use crate::executor::{PipeliningContext, PoisonState, ProgramExecutor};
use crate::frontend::{
    ChatTemplate, CompiledGrammar, MessageCut, NativeTokenizer, OutputStart, ParsedToolCall,
    StopConfig, StreamingOutputParser,
};
use crate::limits::{parse_pool_address, KvCacheLimit, MemoryLimit};
use crate::metrics::ForgeMetrics;
use crate::model::NativeModel;
use crate::scheduler::policy::{PlannedLane, PlannedPhase, PolicyConfig, ScheduledPlan};
use crate::scheduler::{
    ActiveRequestStageView, FinishReason, SchedulerRequest, UsefulWorkScheduler,
};

/// Engine-level runtime configuration.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub queue_capacity: usize,
    pub policy: PolicyConfig,
    pub api_key: Option<String>,
    pub drain_timeout: Duration,
    /// Optional primary serving alias advertised in `/v1/models` (canonical `model_id` remains accepted).
    pub served_model_name: Option<String>,
    /// Optional runtime draft-token cap (`Some(0)` disables speculation; `Some(k)` caps to `k`).
    pub mtp_draft_tokens: Option<usize>,
    /// Optional override for adaptive speculative verification (`Some(false)` disables fallback).
    pub mtp_adaptive_verification: Option<bool>,
    /// Optional survival exponent applied to speculative acceptance scoring (`< 1.0` favors longer drafts).
    pub mtp_adaptive_verification_alpha: Option<f64>,
    /// Configured prefix-cache warm host-RAM budget in bytes (`0` on Apple Silicon UMA).
    pub prefix_cache_memory_bytes: u64,
    /// Configured prefix-cache disk retention limit in bytes.
    pub prefix_cache_disk_limit_bytes: u64,
    /// Optional host prefix-cache record expiration since last use.
    pub prefix_cache_max_age: Option<Duration>,
    /// Optional shutdown drain budget for prefix-cache flush.
    pub prefix_cache_drain_on_shutdown: Option<Duration>,
    /// Optional shared prefix-cache pool address (`unix:PATH`, `HOST:PORT`, or `tls:HOST:PORT`).
    pub prefix_cache_pool: Option<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            queue_capacity: 64,
            policy: PolicyConfig::balanced(),
            api_key: None,
            drain_timeout: Duration::from_secs(5),
            served_model_name: None,
            mtp_draft_tokens: None,
            mtp_adaptive_verification: None,
            mtp_adaptive_verification_alpha: None,
            prefix_cache_memory_bytes: 0,
            prefix_cache_disk_limit_bytes: 0,
            prefix_cache_max_age: None,
            prefix_cache_drain_on_shutdown: None,
            prefix_cache_pool: None,
        }
    }
}

/// Request submitted from an HTTP / SSE / WebSocket route into the P-core model worker.
#[derive(Debug)]
pub struct InferenceRequest {
    pub prompt_tokens: Vec<u32>,
    pub message_cuts: Vec<MessageCut>,
    pub initial_start: OutputStart,
    pub max_output_tokens: usize,
    pub sampling: ResolvedSamplingRequest,
    pub core_parameters: Vec<(String, f32)>,
    pub seed: u64,
    pub verbatim: bool,
    pub stops: StopConfig,
    pub grammar: Option<CompiledGrammar>,
    /// Optional CPU-packed vision tensor bytes fed into `VALUE_SOURCE_IMAGE_TENSOR = 20`.
    pub image_tensor_bytes: Option<Vec<u8>>,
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
        cached_prompt_tokens: usize,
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
    pub served_model_name: Option<String>,
    pub identity: String,
    pub deployment_id: String,
    pub max_active: usize,
    pub max_sequence_tokens: usize,
    pub effective_max_context: usize,
    pub total_kv_pages: u32,
    pub kv_cache_limit: KvCacheLimit,
    pub memory_limit: Option<MemoryLimit>,
    pub prefill_chunk_size: usize,
    pub page_tokens: usize,
    pub vocab_size: usize,
    pub speculative_method: String,
    pub draft_tokens: u32,
    pub mtp_adaptive_verification: bool,
    pub vision_capacity: VisionCapacity,
    pub sampling_defaults: DefaultSamplingParameters,
    pub frontend_contract: Option<FrontendContract>,
    pub core_parameters: Vec<CoreParameterSpec>,
}

impl ModelInfo {
    /// Primary model identifier advertised in `/v1/models` (`served_model_name` if set, else canonical `model_id`).
    #[inline]
    pub fn primary_model_id(&self) -> &str {
        self.served_model_name.as_deref().unwrap_or(&self.model_id)
    }

    /// True if `requested` matches the served alias, the canonical `model_id`, or `identity`.
    #[inline]
    pub fn matches_model_name(&self, requested: &str) -> bool {
        requested == self.model_id
            || requested == self.identity
            || self.served_model_name.as_deref() == Some(requested)
    }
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
    sampling: ResolvedSamplingRequest,
    image_tensor_bytes: Option<Vec<u8>>,
    tx: tokio_mpsc::UnboundedSender<StreamEvent>,
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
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
        if let Some(ref alias) = config.served_model_name {
            if alias.trim().is_empty() {
                return Err(ForgeError::InvalidRequest(
                    "served_model_name must not be empty".to_string(),
                ));
            }
        }
        if let Some(ref pool) = config.prefix_cache_pool {
            parse_pool_address(pool).map_err(ForgeError::InvalidRequest)?;
        }
        if let Some(alpha) = config.mtp_adaptive_verification_alpha {
            if !alpha.is_finite() || alpha <= 0.0 {
                return Err(ForgeError::InvalidRequest(
                    "mtp_adaptive_verification_alpha must be finite and > 0.0".to_string(),
                ));
            }
        }

        let effective_policy = config.policy.with_overrides(
            None,
            None,
            None,
            config.mtp_draft_tokens,
            config.mtp_adaptive_verification,
            config.mtp_adaptive_verification_alpha,
        );
        let effective_drain_timeout = config
            .prefix_cache_drain_on_shutdown
            .unwrap_or(config.drain_timeout);

        let serving = model.serving_contract().clone();
        let max_active = model.sizing.effective_max_active as usize;
        let max_seq = serving.max_sequence_tokens as usize;
        let effective_max_ctx = model.sizing.effective_max_context as usize;
        let page_tokens = serving.page_tokens as usize;
        let vocab_size = serving
            .vocab
            .as_ref()
            .map(|v| v.vocabulary as usize)
            .unwrap_or(tokenizer.vocab_size());
        let eos_token_ids = serving
            .vocab
            .as_ref()
            .map(|v| v.eos_token_ids.clone())
            .unwrap_or_else(|| tokenizer.eos_token_ids().to_vec());
        let sampling_defaults = serving
            .sampling_defaults
            .expect("validated ServingContract has sampling_defaults");
        let (contract_spec_method, contract_draft_tokens) = match serving.speculative.as_ref() {
            Some(sc) => (sc.normalized_method().to_string(), sc.draft_tokens),
            None => {
                // Infer draft_tokens from any Speculative graph if SpeculativeContract was omitted.
                let inferred_k = serving
                    .graphs
                    .iter()
                    .filter(|g| ProgramKind::try_from(g.kind) == Ok(ProgramKind::Speculative))
                    .filter_map(|g| {
                        g.draft_tokens
                            .or_else(|| g.verify_tokens.map(|v| v.saturating_sub(1)))
                    })
                    .max()
                    .unwrap_or(0);
                if inferred_k > 0 {
                    ("mtp".to_string(), inferred_k)
                } else {
                    ("none".to_string(), 0)
                }
            }
        };
        let (speculative_method, draft_tokens) = match effective_policy.mtp_draft_tokens {
            Some(0) => ("none".to_string(), 0),
            Some(cap) => (
                contract_spec_method,
                contract_draft_tokens.min(cap as u32),
            ),
            None => (contract_spec_method, contract_draft_tokens),
        };
        let vision_capacity = serving
            .vision
            .clone()
            .unwrap_or_else(VisionCapacity::text_only);

        let info = Arc::new(ModelInfo {
            model_id: serving.model_id.clone(),
            served_model_name: config.served_model_name.clone(),
            identity: serving.identity.clone(),
            deployment_id: model.deployment_id.clone(),
            max_active,
            max_sequence_tokens: max_seq,
            effective_max_context: effective_max_ctx,
            total_kv_pages: model.sizing.total_kv_pages,
            kv_cache_limit: model.sizing.kv_cache_limit,
            memory_limit: model.config.memory_limit,
            prefill_chunk_size: serving.prefill_chunk_size as usize,
            page_tokens,
            vocab_size,
            speculative_method,
            draft_tokens,
            mtp_adaptive_verification: effective_policy.mtp_adaptive_verification,
            vision_capacity,
            sampling_defaults,
            frontend_contract: serving.frontend.clone(),
            core_parameters: serving.core_parameters.clone(),
        });

        let poison = PoisonState::new();
        let constrained_max_inflight = Arc::new(AtomicU64::new(0));
        let metrics = ForgeMetrics::new(
            Arc::clone(&constrained_max_inflight),
            model.sizing.total_kv_pages,
            model.post_load_residency_bytes,
        );

        let prefix_cache_enabled = !model.has_unpaged_local_kv() && model.sizing.snapshot_rows > 0;
        let scheduler = UsefulWorkScheduler::new(
            &serving.model_id,
            &serving.graphs,
            max_active,
            effective_max_ctx,
            page_tokens,
            model.sizing.page_bytes_total,
            model.sizing.state_row_bytes,
            model.sizing.total_kv_pages,
            model.sizing.first_snapshot_row,
            model.sizing.snapshot_rows,
            config.queue_capacity,
            effective_policy,
            host_store,
        )?
        .with_prefix_cache_enabled(prefix_cache_enabled)
        .with_core_parameter_specs(serving.core_parameters.clone())
        .with_eos_token_ids(eos_token_ids);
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
            drain_timeout: effective_drain_timeout,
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

    /// Validate and resolve per-request `core_parameters` against the serving contract's
    /// declared [`CoreParameterSpec`] table.
    pub fn resolve_core_parameters(
        &self,
        requested: Option<&BTreeMap<String, f32>>,
    ) -> Result<Vec<(String, f32)>, ForgeError> {
        resolve_core_parameters(&self.info.core_parameters, requested)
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

/// Validate requested `core_parameters` against `specs`:
/// - Unknown parameter names return [`ForgeError::InvalidRequest`] (`HTTP 400`).
/// - Non-finite or out-of-range (`< min_value || > max_value`) values return
///   [`ForgeError::InvalidRequest`] (`HTTP 400`).
/// - Omitted declared parameters default to `spec.default_value`.
pub fn resolve_core_parameters(
    specs: &[CoreParameterSpec],
    requested: Option<&BTreeMap<String, f32>>,
) -> Result<Vec<(String, f32)>, ForgeError> {
    if let Some(req_map) = requested {
        for (name, &val) in req_map {
            let Some(spec) = specs.iter().find(|s| s.name == *name) else {
                return Err(ForgeError::InvalidRequest(format!(
                    "unknown core parameter `{name}`"
                )));
            };
            if !val.is_finite() {
                return Err(ForgeError::InvalidRequest(format!(
                    "core parameter `{name}` value must be finite"
                )));
            }
            if val < spec.min_value || val > spec.max_value {
                return Err(ForgeError::InvalidRequest(format!(
                    "core parameter `{name}` value {val} out of allowed range [{}, {}]",
                    spec.min_value, spec.max_value
                )));
            }
        }
    }

    let mut resolved = Vec::with_capacity(specs.len());
    for spec in specs {
        let val = requested
            .and_then(|m| m.get(&spec.name).copied())
            .unwrap_or(spec.default_value);
        resolved.push((spec.name.clone(), val));
    }
    Ok(resolved)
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
                        req.initial_start,
                        Some(&tokenizer),
                    );
                    let sched_req = SchedulerRequest {
                        id: request_id,
                        prompt_tokens: req.prompt_tokens,
                        message_cuts: req.message_cuts,
                        max_output_tokens: req.max_output_tokens,
                        seed: req.seed,
                        sampling: Some(req.sampling),
                        core_parameters: req.core_parameters,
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
                            sampling: req.sampling,
                            image_tensor_bytes: req.image_tensor_bytes,
                            tx,
                            prompt_tokens: prompt_len,
                            cached_prompt_tokens: 0,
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

        // 3b. Execute any pending UMA prefix state-row restores cleanly once GPU pipeline is idle.
        let mut waiting_for_uma_restore = false;
        if scheduler.has_pending_uma_restores() {
            if executor.inflight_count() == 0 {
                let mut restore_failed = false;
                for (slot, snap) in scheduler.take_pending_uma_restores() {
                    if let Err(e) = executor.model_mut().copy_state_row(slot as u32, snap.0) {
                        executor.inject_fault(format!("UMA prefix restore failed: {e}"));
                        restore_failed = true;
                        break;
                    }
                }
                if restore_failed {
                    continue;
                }
            } else {
                waiting_for_uma_restore = true;
            }
        }

        // 4. Plan & submit next GPU step while pipeline slot is open.
        let mut waiting_for_host_staged_decode = false;
        if !waiting_for_uma_restore && (!shutting_down || scheduler.active_count() > 0) {
            if let Some(plan) = scheduler.plan() {
                let host_staged_decode = plan_binds_host_decode_tokens(&plan, executor.model());
                if host_staged_decode && executor.inflight_count() > 0 {
                    // A decode program that reads host-staged next-token / position inputs must
                    // wait for the in-flight frame to complete before staging the next step,
                    // preventing stale duplicate token submission under 2-frame pipelining.
                    waiting_for_host_staged_decode = true;
                } else {
                    // Upload per-lane input bindings & optional grammar allowlist mask before dispatch.
                    if let Err(e) =
                        upload_plan_inputs(&mut executor, &plan, &scheduler, &streams, &tokenizer)
                    {
                        executor.inject_fault(format!("input upload failed: {e}"));
                        continue;
                    }

                    let pipe_ctx = PipeliningContext {
                        program_kind: Some(plan.kind),
                        has_active_grammar: plan.constrained,
                        has_host_stops: plan.has_host_stops,
                        has_host_pending_tokens: plan.has_host_pending_tokens || host_staged_decode,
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
        }

        // 5. Reap completed GPU frame(s) and deliver parsed UTF-8 / reasoning / tool deltas.
        let completed_res = if executor.inflight_count() > 0
            && (executor.inflight_count() >= 2
                || waiting_for_host_staged_decode
                || waiting_for_uma_restore
                || scheduler.plan().is_none()
                || shutting_down)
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
                        // Execute any UMA prefix state-row snapshots queued by `complete()`
                        // immediately after frame completion and before any next step mutates `slot`.
                        let pending_snaps = scheduler.drain_pending_uma_snapshots();
                        let mut snap_failed = false;
                        for snap_req in pending_snaps {
                            if let Err(e) = executor
                                .model_mut()
                                .copy_state_row(snap_req.dst_snapshot.0, snap_req.src_slot as u32)
                            {
                                executor.inject_fault(format!("UMA prefix snapshot failed: {e}"));
                                snap_failed = true;
                                break;
                            }
                            if !snap_req.full_pages.is_empty() {
                                let mut full_page_bytes =
                                    Vec::with_capacity(snap_req.full_pages.len());
                                let mut pages_ok = true;
                                for pid in &snap_req.full_pages {
                                    match executor.model().read_kv_page_bytes(pid.0) {
                                        Ok(b) => full_page_bytes.push(b),
                                        Err(_) => {
                                            pages_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if pages_ok {
                                    if let Ok(row_bytes) = executor
                                        .model()
                                        .read_state_row_bytes(snap_req.dst_snapshot.0)
                                    {
                                        let _ = scheduler
                                            .offer_checkpoint_to_host_with_core_parameters(
                                                &snap_req.tokens,
                                                &snap_req.core_parameters,
                                                full_page_bytes,
                                                row_bytes,
                                            );
                                    }
                                }
                            }
                        }
                        if snap_failed {
                            continue;
                        }

                        metrics.record_execution(
                            crate::scheduler::policy::SelectionReason::Ordinary,
                            frame.timing.gpu_duration_ns.max(1),
                        );

                        for burst in bursts {
                            let req_id = burst.handle.id;
                            let mut stream_finished = burst.finished;
                            let mut finish_reason = burst.finish_reason;

                            if let Some(st) = streams.get_mut(&req_id) {
                                st.cached_prompt_tokens = burst.cached_prompt_tokens;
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
                                        cached_prompt_tokens: st.cached_prompt_tokens,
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

/// Returns true when a `Decode` or `Speculative` program consumes host-staged token/position
/// inputs rather than reading its next autoregressive token solely from GPU-resident state.
#[inline]
fn plan_binds_host_decode_tokens(plan: &ScheduledPlan, model: &NativeModel) -> bool {
    if !matches!(plan.kind, ProgramKind::Decode | ProgramKind::Speculative) {
        return false;
    }
    model
        .programs()
        .get(plan.program_index)
        .map(|prog| {
            prog.contract.inputs.iter().any(|b| {
                matches!(
                    ValueSource::try_from(b.source).unwrap_or(ValueSource::Unspecified),
                    ValueSource::PromptToken
                        | ValueSource::PendingToken
                        | ValueSource::PromptPosition
                        | ValueSource::SpeculativePrefixLimit
                )
            })
        })
        .unwrap_or(false)
}

#[inline]
fn lane_query_len(lane: &PlannedLane, view: &ActiveRequestStageView) -> usize {
    match lane.phase {
        PlannedPhase::Prefill { tokens, .. } => {
            let rem = view.prompt_tokens.len().saturating_sub(view.consumed_tokens);
            tokens.min(rem)
        }
        PlannedPhase::Decode { width } => width.max(1),
        PlannedPhase::Resume => 1,
        PlannedPhase::Init | PlannedPhase::Restore | PlannedPhase::Snapshot => 0,
    }
}

/// Number of tokens already written into KV cache prior to executing the upcoming step.
///
/// - During `Prefill` / `TerminalPrefill`, `generated_tokens` is empty and `consumed_tokens`
///   holds the prefix already in KV cache (`0` on the first chunk).
/// - Once `TerminalPrefill` finishes prompt length `P` and emits `tok_0`, the scheduler holds
///   `consumed_tokens == P` and `generated_tokens == [tok_0]`. `Decode` step 1 feeds `tok_0`
///   at position `P` and writes KV slot `P`, so `P` tokens are already cached (`P + 1 - 1`).
/// - On `Decode` step `k`, `generated_tokens` has length `k` and `tok_{k-1}` is the pending
///   input token at position `P + k - 1`, with `P + k - 1` tokens already in KV cache.
#[inline]
fn kv_consumed_before_step(view: &ActiveRequestStageView) -> usize {
    view.consumed_tokens + view.generated_tokens.len().saturating_sub(1)
}

/// Encode the host-to-GPU staging payload for a single `ValueSource` binding.
#[allow(clippy::too_many_arguments)]
fn encode_value_source_bytes(
    src: ValueSource,
    core_parameter_index: u32,
    avail_bytes: usize,
    lane_cap: usize,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
) -> Option<Vec<u8>> {
    match src {
        ValueSource::RequestSlot => {
            let mut slots = vec![0i32; lane_cap];
            for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                slots[i] = lane.slot as i32;
            }
            let bytes: Vec<u8> = slots.iter().flat_map(|v| v.to_le_bytes()).collect();
            Some(bytes)
        }
        ValueSource::RequestGeneration => {
            let mut gens = vec![0i64; lane_cap];
            for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                gens[i] = lane.generation as i64;
            }
            let bytes: Vec<u8> = gens.iter().flat_map(|v| v.to_le_bytes()).collect();
            Some(bytes)
        }
        ValueSource::PrefillRow => Some(plan.prefill_row.to_le_bytes().to_vec()),
        ValueSource::PromptToken | ValueSource::PendingToken => {
            let max_elems = avail_bytes / 4;
            if max_elems == 0 {
                return None;
            }
            let is_prefill_prog = src == ValueSource::PromptToken
                && matches!(
                    plan.kind,
                    ProgramKind::Prefill
                        | ProgramKind::TerminalPrefill
                        | ProgramKind::ScoredPrefill
                )
                && plan.lanes.len() == 1;
            if is_prefill_prog {
                let lane = &plan.lanes[0];
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    let query_len = lane_query_len(lane, &view);
                    if max_elems >= query_len {
                        let mut tokens = vec![0i32; max_elems];
                        let slice = &view.prompt_tokens
                            [view.consumed_tokens..view.consumed_tokens + query_len];
                        for (dst, &tok) in tokens.iter_mut().zip(slice) {
                            *dst = tok as i32;
                        }
                        return Some(tokens.iter().flat_map(|v| v.to_le_bytes()).collect());
                    }
                }
            }
            let n = lane_cap.min(max_elems);
            let mut tokens = vec![0i32; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    let next_tok = view
                        .generated_tokens
                        .last()
                        .copied()
                        .or_else(|| view.prompt_tokens.last().copied())
                        .unwrap_or(0);
                    tokens[i] = next_tok as i32;
                }
            }
            Some(tokens.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::PromptPosition => {
            let max_elems = avail_bytes / 4;
            if max_elems == 0 {
                return None;
            }
            let is_prefill_prog = matches!(
                plan.kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) && plan.lanes.len() == 1;
            if is_prefill_prog {
                let lane = &plan.lanes[0];
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    let query_len = lane_query_len(lane, &view);
                    if max_elems >= query_len {
                        let mut positions = vec![-1i32; max_elems];
                        for (i, dst) in positions.iter_mut().take(query_len).enumerate() {
                            *dst = (view.consumed_tokens + i) as i32;
                        }
                        return Some(positions.iter().flat_map(|v| v.to_le_bytes()).collect());
                    }
                }
            }
            let n = lane_cap.min(max_elems);
            let mut positions = vec![-1i32; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    positions[i] = kv_consumed_before_step(&view) as i32;
                }
            }
            Some(positions.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::QueryLength => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return None;
            }
            let mut qlen = vec![0i32; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                qlen[i] = if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    lane_query_len(lane, &view) as i32
                } else {
                    lane.expected_tokens as i32
                };
            }
            Some(qlen.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::ConsumedTokens => {
            let n = lane_cap.min(avail_bytes / 8);
            if n == 0 {
                return None;
            }
            let mut consumed = vec![0i64; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    consumed[i] = kv_consumed_before_step(&view) as i64;
                }
            }
            Some(consumed.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::PageTable => {
            if lane_cap == 0 {
                return None;
            }
            let max_pages_per_seq = avail_bytes / (4 * lane_cap);
            if max_pages_per_seq == 0 {
                return None;
            }
            let mut table = vec![0i32; lane_cap * max_pages_per_seq];
            for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    let row_base = i * max_pages_per_seq;
                    let count = view.physical_pages.len().min(max_pages_per_seq);
                    for p in 0..count {
                        table[row_base + p] = view.physical_pages[p] as i32;
                    }
                }
            }
            Some(table.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::SamplingSeed => {
            let n = lane_cap.min(avail_bytes / 8);
            if n == 0 {
                return None;
            }
            let mut seeds = vec![0u64; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    seeds[i] = view.seed;
                }
            }
            Some(seeds.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::SamplingParameters => {
            if avail_bytes == 0 || lane_cap == 0 {
                return None;
            }
            let mut buf = vec![0u8; 32 * lane_cap];
            for (i, lane) in plan.lanes.iter().enumerate().take(lane_cap) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    let stream_sampling = streams.get(&lane.request_id).map(|st| st.sampling);
                    let temperature = stream_sampling
                        .map(|s| s.temperature)
                        .unwrap_or(view.temperature);
                    let top_p = stream_sampling.map(|s| s.top_p).unwrap_or(view.top_p);
                    let min_p = stream_sampling.map(|s| s.min_p).unwrap_or(0.0);
                    let repetition_penalty = stream_sampling
                        .map(|s| s.repetition_penalty)
                        .unwrap_or(1.0);
                    let presence_penalty =
                        stream_sampling.map(|s| s.presence_penalty).unwrap_or(0.0);
                    let frequency_penalty =
                        stream_sampling.map(|s| s.frequency_penalty).unwrap_or(0.0);
                    let top_k = stream_sampling
                        .map(|s| s.top_k.max(0) as u32)
                        .unwrap_or(view.top_k);
                    let max_output_tokens = view.max_output_tokens as u32;

                    let off = i * 32;
                    buf[off..off + 4].copy_from_slice(&temperature.to_le_bytes());
                    buf[off + 4..off + 8].copy_from_slice(&top_p.to_le_bytes());
                    buf[off + 8..off + 12].copy_from_slice(&min_p.to_le_bytes());
                    buf[off + 12..off + 16].copy_from_slice(&repetition_penalty.to_le_bytes());
                    buf[off + 16..off + 20].copy_from_slice(&presence_penalty.to_le_bytes());
                    buf[off + 20..off + 24].copy_from_slice(&frequency_penalty.to_le_bytes());
                    buf[off + 24..off + 28].copy_from_slice(&top_k.to_le_bytes());
                    buf[off + 28..off + 32].copy_from_slice(&max_output_tokens.to_le_bytes());
                }
            }
            buf.truncate(avail_bytes);
            Some(buf)
        }
        ValueSource::GrammarMask => {
            if avail_bytes == 0 {
                return None;
            }
            let mut mask_bytes: Vec<u8> = if let Some(grammar) = plan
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
            mask_bytes.truncate(avail_bytes);
            if mask_bytes.is_empty() {
                None
            } else {
                Some(mask_bytes)
            }
        }
        ValueSource::SpeculativePrefixLimit => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return None;
            }
            let mut limits = vec![0i32; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                let width = match lane.phase {
                    PlannedPhase::Decode { width } => width.max(1),
                    _ => 0,
                };
                let capped = if let Some(view) = scheduler.active_request_stage_view(lane.request_id)
                {
                    let rem = view
                        .max_output_tokens
                        .saturating_sub(view.generated_tokens.len());
                    width.min(rem.max(1))
                } else {
                    width
                };
                limits[i] = capped as i32;
            }
            Some(limits.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        ValueSource::ImageTensor => {
            if avail_bytes == 0 {
                return None;
            }
            let first_img = plan
                .lanes
                .iter()
                .find_map(|l| {
                    streams
                        .get(&l.request_id)
                        .and_then(|st| st.image_tensor_bytes.as_ref())
                })?;
            let copy_len = first_img.len().min(avail_bytes);
            if copy_len == 0 {
                return None;
            }
            Some(first_img[..copy_len].to_vec())
        }
        ValueSource::CoreParameter => {
            let n = lane_cap.min(avail_bytes / 4);
            if n == 0 {
                return None;
            }
            let param_idx = core_parameter_index as usize;
            let mut values = vec![0.0f32; n];
            for (i, lane) in plan.lanes.iter().enumerate().take(n) {
                if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                    if let Some(&v) = view.core_parameters.get(param_idx) {
                        values[i] = v;
                    }
                }
            }
            Some(values.iter().flat_map(|v| v.to_le_bytes()).collect())
        }
        _ => None,
    }
}

/// Stage per-lane host input bindings (`RequestSlot`, `RequestGeneration`, `QueryLength`,
/// `PromptToken`, `PendingToken`, `PromptPosition`, `PageTable`, `ConsumedTokens`, `PrefillRow`,
/// `SamplingSeed`, `SamplingParameters`, `GrammarMask`, `CoreParameter`) into the upcoming
/// frame's disjoint staging buffer so 2-frame pipelining is 100% race-free on shared UMA buffers.
fn upload_plan_inputs(
    executor: &mut ProgramExecutor,
    plan: &ScheduledPlan,
    scheduler: &UsefulWorkScheduler,
    streams: &HashMap<u64, ActiveStreamState>,
    tokenizer: &NativeTokenizer,
) -> Result<(), ForgeError> {
    let inputs = executor.model().programs()[plan.program_index]
        .contract
        .inputs
        .clone();
    let lane_cap = executor.model().transport.lane_capacity;

    for binding in inputs {
        let src = ValueSource::try_from(binding.source).unwrap_or(ValueSource::Unspecified);
        let indexing = InputIndexing::try_from(binding.indexing).unwrap_or(InputIndexing::Unspecified);
        let avail_bytes = executor
            .model()
            .allocation(binding.allocation_id)
            .map(|a| a.buffer.len().saturating_sub(binding.byte_offset as usize))
            .unwrap_or(0);
        let bytes_opt = if src == ValueSource::PromptPosition
            && plan.kind == ProgramKind::Speculative
            && indexing == InputIndexing::PackedToken
        {
            let max_elems = avail_bytes / 4;
            if max_elems == 0 {
                None
            } else {
                let mut positions = vec![-1i32; max_elems];
                let mut cursor = 0usize;
                for lane in &plan.lanes {
                    let width = match lane.phase {
                        PlannedPhase::Decode { width } => width.max(1),
                        _ => 1,
                    };
                    if let Some(view) = scheduler.active_request_stage_view(lane.request_id) {
                        let base_pos = kv_consumed_before_step(&view);
                        for k in 0..width {
                            if cursor >= max_elems {
                                break;
                            }
                            positions[cursor] = (base_pos + k) as i32;
                            cursor += 1;
                        }
                    }
                }
                Some(positions.iter().flat_map(|v| v.to_le_bytes()).collect())
            }
        } else {
            encode_value_source_bytes(
                src,
                binding.core_parameter_index,
                avail_bytes,
                lane_cap,
                plan,
                scheduler,
                streams,
                tokenizer,
            )
        };
        if let Some(bytes) = bytes_opt {
            if !bytes.is_empty() {
                executor.stage_input_write(binding.allocation_id, binding.byte_offset, &bytes)?;
            }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{CompletionRecord, CompletionStatus, FrameTiming};
    use superalloy_ingot::proto::GraphContract;

    fn make_graph(name: &str, kind: ProgramKind, batch_cap: u64, token_cap: u64) -> GraphContract {
        GraphContract {
            name: name.to_string(),
            kind: kind as i32,
            batch_capacity: batch_cap,
            token_capacity: token_cap,
            prefill_capacity: if matches!(
                kind,
                ProgramKind::Prefill | ProgramKind::TerminalPrefill | ProgramKind::ScoredPrefill
            ) {
                token_cap
            } else {
                0
            },
            packed_token_capacity: token_cap,
            state_rows_per_request: 1,
            ..GraphContract::default()
        }
    }

    fn decode_i32s(bytes: &[u8]) -> Vec<i32> {
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_i64s(bytes: &[u8]) -> Vec<i64> {
        bytes
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn decode_u64s(bytes: &[u8]) -> Vec<u64> {
        bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn value_source_staging_terminal_prefill_to_decode_lifecycle() {
        let graphs = vec![
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-model",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let sampling = ResolvedSamplingRequest {
            temperature: 0.75,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.1,
            presence_penalty: 0.2,
            frequency_penalty: 0.15,
        };
        sched
            .enqueue_request(SchedulerRequest {
                id: 101,
                prompt_tokens: vec![11, 22, 33, 44, 55],
                message_cuts: Vec::new(),
                max_output_tokens: 16,
                seed: 0xDEAD_BEEF_1234_5678,
                sampling: Some(sampling),
                core_parameters: Vec::new(),
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(1_000).unwrap();

        let view0 = sched.active_request_stage_view(101).expect("active view");
        assert_eq!(view0.prompt_tokens, vec![11, 22, 33, 44, 55]);
        assert_eq!(view0.consumed_tokens, 0);
        assert!(view0.generated_tokens.is_empty());
        assert_eq!(view0.physical_pages.len(), 2); // ceil(5/64)=1 prompt page + 1 output page
        assert_eq!(view0.max_output_tokens, 16);
        assert_eq!(view0.temperature, 0.75);
        assert_eq!(view0.top_p, 0.9);
        assert_eq!(view0.top_k, 40);
        assert_eq!(view0.seed, 0xDEAD_BEEF_1234_5678);

        let (tx, _rx) = tokio_mpsc::unbounded_channel();
        let mut streams = HashMap::new();
        streams.insert(
            101,
            ActiveStreamState {
                parser: StreamingOutputParser::from_contract(
                    None,
                    true,
                    StopConfig::default(),
                    OutputStart::Content,
                    None,
                ),
                grammar: None,
                sampling,
                image_tensor_bytes: None,
                tx,
                prompt_tokens: 5,
                cached_prompt_tokens: 0,
                completion_tokens: 0,
                finished: false,
            },
        );
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        // 1. TerminalPrefill step: prompt length 5 inside 8-token buffer.
        let plan_tp = sched.plan().expect("TerminalPrefill plan");
        assert_eq!(plan_tp.kind, ProgramKind::TerminalPrefill);

        let pt_bytes = encode_value_source_bytes(
            ValueSource::PromptToken,
            0,
            8 * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&pt_bytes), vec![11, 22, 33, 44, 55, 0, 0, 0]);

        let pos_bytes = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            8 * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&pos_bytes), vec![0, 1, 2, 3, 4, -1, -1, -1]);

        let qlen_bytes = encode_value_source_bytes(
            ValueSource::QueryLength,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&qlen_bytes), vec![5, 0, 0, 0]);

        let cons_bytes = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&cons_bytes), vec![0, 0, 0, 0]);

        let ptab_bytes = encode_value_source_bytes(
            ValueSource::PageTable,
            0,
            lane_cap * 4 * 4, // 4 pages per seq
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let ptab = decode_i32s(&ptab_bytes);
        assert_eq!(ptab.len(), lane_cap * 4);
        assert_eq!(ptab[0], view0.physical_pages[0] as i32);
        assert_eq!(ptab[1], view0.physical_pages[1] as i32);
        assert_eq!(ptab[2], 0);
        assert_eq!(ptab[3], 0);
        assert!(ptab[4..].iter().all(|&x| x == 0));

        let seed_bytes = encode_value_source_bytes(
            ValueSource::SamplingSeed,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_u64s(&seed_bytes), vec![0xDEAD_BEEF_1234_5678, 0, 0, 0]);

        let sp_bytes = encode_value_source_bytes(
            ValueSource::SamplingParameters,
            0,
            lane_cap * 32,
            lane_cap,
            &plan_tp,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(sp_bytes.len(), lane_cap * 32);
        assert_eq!(f32::from_le_bytes(sp_bytes[0..4].try_into().unwrap()), 0.75);
        assert_eq!(f32::from_le_bytes(sp_bytes[4..8].try_into().unwrap()), 0.9);
        assert_eq!(f32::from_le_bytes(sp_bytes[8..12].try_into().unwrap()), 0.05);
        assert_eq!(f32::from_le_bytes(sp_bytes[12..16].try_into().unwrap()), 1.1);
        assert_eq!(f32::from_le_bytes(sp_bytes[16..20].try_into().unwrap()), 0.2);
        assert_eq!(f32::from_le_bytes(sp_bytes[20..24].try_into().unwrap()), 0.15);
        assert_eq!(u32::from_le_bytes(sp_bytes[24..28].try_into().unwrap()), 40);
        assert_eq!(u32::from_le_bytes(sp_bytes[28..32].try_into().unwrap()), 16);
        assert!(sp_bytes[32..].iter().all(|&b| b == 0));

        // Commit & complete TerminalPrefill emitting first generated token `77`.
        sched.commit(&plan_tp, 1).unwrap();
        let tp_rec = CompletionRecord {
            lane: 0,
            generation: plan_tp.lanes[0].generation as i64,
            submission_sequence: 1,
            consumed_tokens: 5,
            generated_tokens: 1,
            token_id: 77,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![77],
        };
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 1_000_000,
            wall_duration_ns: 1_000_000,
            was_isolated: true,
        };
        let bursts = sched.complete(1, &[tp_rec], timing, 2_000).unwrap();
        assert_eq!(bursts.len(), 1);
        assert_eq!(bursts[0].tokens, vec![77]);

        // 2. Decode step 1: must feed `77` at position `5` (`prompt_len`) with `ConsumedTokens = 5`!
        let plan_d1 = sched.plan().expect("Decode step 1 plan");
        assert_eq!(plan_d1.kind, ProgramKind::Decode);

        let d1_toks = encode_value_source_bytes(
            ValueSource::PromptToken,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_toks), vec![77, 0, 0, 0]);

        let d1_pos = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_pos), vec![5, -1, -1, -1]);

        let d1_qlen = encode_value_source_bytes(
            ValueSource::QueryLength,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d1_qlen), vec![1, 0, 0, 0]);

        let d1_cons = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_d1,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&d1_cons), vec![5, 0, 0, 0]);

        // Complete Decode step 1 emitting `88`.
        sched.commit(&plan_d1, 2).unwrap();
        let d1_rec = CompletionRecord {
            lane: 0,
            generation: plan_d1.lanes[0].generation as i64,
            submission_sequence: 2,
            consumed_tokens: 6,
            generated_tokens: 2,
            token_id: 88,
            status: CompletionStatus::Running,
            error_code: 0,
            emitted_count: 1,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            draft_cache_consumed: -1,
            verification_width: 1,
            tokens: vec![88],
        };
        sched.complete(2, &[d1_rec], timing, 3_000).unwrap();

        // 3. Decode step 2: must feed `88` at position `6` with `ConsumedTokens = 6`!
        let plan_d2 = sched.plan().expect("Decode step 2 plan");
        assert_eq!(plan_d2.kind, ProgramKind::Decode);
        let d2_toks = encode_value_source_bytes(
            ValueSource::PendingToken,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d2_toks), vec![88, 0, 0, 0]);
        let d2_pos = encode_value_source_bytes(
            ValueSource::PromptPosition,
            0,
            lane_cap * 4,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i32s(&d2_pos), vec![6, -1, -1, -1]);
        let d2_cons = encode_value_source_bytes(
            ValueSource::ConsumedTokens,
            0,
            lane_cap * 8,
            lane_cap,
            &plan_d2,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        assert_eq!(decode_i64s(&d2_cons), vec![6, 0, 0, 0]);
    }

    #[test]
    fn value_source_staging_chunked_prefill_advances_slice_and_consumed_tokens() {
        let graphs = vec![
            make_graph("prefill_4", ProgramKind::Prefill, 1, 4),
            make_graph("terminal_prefill_4", ProgramKind::TerminalPrefill, 1, 4),
            make_graph("decode_b2", ProgramKind::Decode, 2, 2),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-chunked",
            &graphs,
            2,
            64,
            64,
            1024,
            256,
            16,
            3,
            4,
            8,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 7,
                prompt_tokens: vec![10, 20, 30, 40, 50, 60],
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 99,
                sampling: None,
                core_parameters: Vec::new(),
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Chunk 1: non-terminal Prefill of 4 tokens (indices 0..4).
        let p1 = sched.plan().expect("chunk 1 prefill");
        assert_eq!(p1.kind, ProgramKind::Prefill);
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptToken, 0, 4 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![10, 20, 30, 40]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 4 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![0, 1, 2, 3]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::QueryLength, 0, 2 * 4, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 0]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 2 * 8, 2, &p1, &sched, &streams, &tok).unwrap()
            ),
            vec![0, 0]
        );

        sched.commit(&p1, 1).unwrap();
        sched.complete(1, &[], timing, 200).unwrap();

        // Chunk 2: TerminalPrefill of remaining 2 tokens (indices 4..6) with consumed=4.
        let p2 = sched.plan().expect("chunk 2 terminal prefill");
        assert_eq!(p2.kind, ProgramKind::TerminalPrefill);
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptToken, 0, 4 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![50, 60, 0, 0]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::PromptPosition, 0, 4 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 5, -1, -1]
        );
        assert_eq!(
            decode_i32s(
                &encode_value_source_bytes(ValueSource::QueryLength, 0, 2 * 4, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![2, 0]
        );
        assert_eq!(
            decode_i64s(
                &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, 2 * 8, 2, &p2, &sched, &streams, &tok).unwrap()
            ),
            vec![4, 0]
        );
    }

    #[test]
    fn value_source_staging_multi_lane_decode_batch() {
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-multilane",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap();

        let s1 = ResolvedSamplingRequest {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.85,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        };
        let s2 = ResolvedSamplingRequest {
            temperature: 1.2,
            top_k: 50,
            top_p: 0.95,
            min_p: 0.02,
            repetition_penalty: 1.05,
            presence_penalty: 0.1,
            frequency_penalty: 0.05,
        };
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![1, 2, 3],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 111,
                sampling: Some(s1),
                core_parameters: Vec::new(),
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: vec![4, 5, 6, 7, 8],
                message_cuts: Vec::new(),
                max_output_tokens: 12,
                seed: 222,
                sampling: Some(s2),
                core_parameters: Vec::new(),
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Advance until both requests have finished prefill and enter a 2-lane Decode batch.
        let mut fence = 0u64;
        let plan = loop {
            let plan = sched.plan().expect("plan");
            if plan.kind == ProgramKind::Decode && plan.lanes.len() == 2 {
                break plan;
            }
            fence += 1;
            assert!(fence <= 8, "did not reach 2-lane Decode batch");
            sched.commit(&plan, fence).unwrap();
            let recs: Vec<CompletionRecord> = plan
                .lanes
                .iter()
                .enumerate()
                .map(|(idx, lane)| {
                    let v = sched.active_request_stage_view(lane.request_id).unwrap();
                    let next_tok = if lane.request_id == 1 {
                        101u32 + v.generated_tokens.len() as u32
                    } else {
                        202u32 + v.generated_tokens.len() as u32
                    };
                    CompletionRecord {
                        lane: idx,
                        generation: lane.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: (v.consumed_tokens + v.generated_tokens.len() + 1) as i64,
                        generated_tokens: (v.generated_tokens.len() + 1) as i64,
                        token_id: next_tok as i64,
                        status: CompletionStatus::Running,
                        error_code: 0,
                        emitted_count: 1,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![next_tok],
                    }
                })
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
        };

        assert_eq!(plan.kind, ProgramKind::Decode);
        assert_eq!(plan.lanes.len(), 2);

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        let toks = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptToken, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let poss = decode_i32s(
            &encode_value_source_bytes(ValueSource::PromptPosition, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let qlens = decode_i32s(
            &encode_value_source_bytes(ValueSource::QueryLength, 0, lane_cap * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let conss = decode_i64s(
            &encode_value_source_bytes(ValueSource::ConsumedTokens, 0, lane_cap * 8, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let seeds = decode_u64s(
            &encode_value_source_bytes(ValueSource::SamplingSeed, 0, lane_cap * 8, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );
        let ptab = decode_i32s(
            &encode_value_source_bytes(ValueSource::PageTable, 0, lane_cap * 4 * 4, lane_cap, &plan, &sched, &streams, &tok).unwrap()
        );

        for (i, lane) in plan.lanes.iter().enumerate() {
            let v = sched.active_request_stage_view(lane.request_id).unwrap();
            let exp_tok = *v.generated_tokens.last().unwrap() as i32;
            let exp_pos = (v.consumed_tokens + v.generated_tokens.len() - 1) as i32;
            let exp_seed = if lane.request_id == 1 { 111u64 } else { 222u64 };
            assert_eq!(toks[i], exp_tok);
            assert_eq!(poss[i], exp_pos);
            assert_eq!(qlens[i], 1);
            assert_eq!(conss[i], exp_pos as i64);
            assert_eq!(seeds[i], exp_seed);
            for (p, &phys) in v.physical_pages.iter().enumerate() {
                assert_eq!(ptab[i * 4 + p], phys as i32);
            }
        }
        // Inactive lanes 2 & 3 are properly zeroed / -1 for positions.
        assert_eq!(&toks[2..], &[0, 0]);
        assert_eq!(&poss[2..], &[-1, -1]);
        assert_eq!(&qlens[2..], &[0, 0]);
        assert_eq!(&conss[2..], &[0, 0]);
        assert_eq!(&seeds[2..], &[0, 0]);
        assert!(ptab[8..].iter().all(|&x| x == 0));
    }

    fn decode_f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    #[test]
    fn core_parameters_validation_ranges_defaults_and_unknown_rejection() {
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.25,
                min_value: -1.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];

        // Omitted -> declared defaults.
        let defaults = resolve_core_parameters(&specs, None).unwrap();
        assert_eq!(
            defaults,
            vec![
                ("steering_scale".to_string(), 0.0),
                ("alpha".to_string(), 0.25),
            ]
        );

        // Valid values 0.0 / 0.5 / 1.0 accepted.
        for val in [0.0f32, 0.5, 1.0] {
            let mut map = BTreeMap::new();
            map.insert("steering_scale".to_string(), val);
            let res = resolve_core_parameters(&specs, Some(&map)).unwrap();
            assert_eq!(res[0], ("steering_scale".to_string(), val));
            assert_eq!(res[1], ("alpha".to_string(), 0.25));
        }

        // Out-of-range (1.5 > max 1.0, -0.1 < min 0.0) -> InvalidRequest (HTTP 400).
        for bad in [1.5f32, -0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut map = BTreeMap::new();
            map.insert("steering_scale".to_string(), bad);
            let err = resolve_core_parameters(&specs, Some(&map)).unwrap_err();
            assert!(matches!(err, ForgeError::InvalidRequest(_)), "got {err:?}");
        }

        // Unknown parameter name -> InvalidRequest (HTTP 400).
        let mut unknown = BTreeMap::new();
        unknown.insert("nonexistent_param".to_string(), 0.5);
        let err = resolve_core_parameters(&specs, Some(&unknown)).unwrap_err();
        assert!(matches!(err, ForgeError::InvalidRequest(_)), "got {err:?}");
    }

    #[test]
    fn scheduler_prefix_cache_isolates_core_parameters_0_vs_1() {
        let graphs = vec![
            make_graph("terminal_prefill_128", ProgramKind::TerminalPrefill, 1, 128),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.5,
                min_value: 0.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-core-params-cache",
            &graphs,
            4,
            256,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_core_parameter_specs(specs);

        let prompt: Vec<u32> = (10..74).collect(); // 64 tokens = 1 full page
        let pages = sched.prefix_tree.pages.alloc(1).unwrap();
        let snap = sched.prefix_tree.snapshots.alloc().unwrap();
        sched
            .publish_checkpoint(
                None,
                &prompt,
                &[
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 0.5),
                ],
                pages,
                snap,
                superalloy_temper::RetentionRole::Message,
            )
            .unwrap();

        let mut extended_prompt = prompt.clone();
        extended_prompt.push(99);

        // Request 1: steering_scale=0.0, different non-prefix-affecting alpha=1.5 -> MUST HIT!
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: extended_prompt.clone(),
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 1,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 1.5),
                ],
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();

        // Request 2: steering_scale=1.0 -> MUST MISS (never shares checkpoint with 0.0)!
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: extended_prompt,
                message_cuts: Vec::new(),
                max_output_tokens: 8,
                seed: 2,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 1.0),
                    ("alpha".to_string(), 0.5),
                ],
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();

        sched.advance_to(100).unwrap();
        let snap_metrics = sched.metrics_snapshot();
        assert_eq!(snap_metrics.prefix_hits_total, 1);
        assert_eq!(snap_metrics.prefix_misses_total, 1);

        let v1 = sched.active_request_stage_view(1).unwrap();
        let v2 = sched.active_request_stage_view(2).unwrap();
        assert_eq!(v1.consumed_tokens, 64);
        assert_eq!(v2.consumed_tokens, 0);
        assert_eq!(v1.core_parameters, vec![0.0, 1.5]);
        assert_eq!(v2.core_parameters, vec![1.0, 0.5]);
    }

    #[test]
    fn value_source_staging_core_parameter_mixed_batch() {
        let graphs = vec![
            make_graph("terminal_prefill_8", ProgramKind::TerminalPrefill, 1, 8),
            make_graph("decode_b4", ProgramKind::Decode, 4, 4),
        ];
        let specs = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];
        let mut sched = UsefulWorkScheduler::new(
            "unit-test-mixed-core-param",
            &graphs,
            4,
            128,
            64,
            1024,
            256,
            32,
            5,
            8,
            16,
            PolicyConfig::balanced(),
            None,
        )
        .unwrap()
        .with_core_parameter_specs(specs);

        // Request 1: steering_scale = 0.0, alpha = 0.25
        sched
            .enqueue_request(SchedulerRequest {
                id: 1,
                prompt_tokens: vec![1, 2, 3],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 10,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 0.0),
                    ("alpha".to_string(), 0.25),
                ],
                constrained: false,
                has_host_stops: false,
                arrival_ns: 0,
            })
            .unwrap();
        // Request 2: steering_scale = 1.0, alpha = 1.75
        sched
            .enqueue_request(SchedulerRequest {
                id: 2,
                prompt_tokens: vec![4, 5, 6, 7],
                message_cuts: Vec::new(),
                max_output_tokens: 10,
                seed: 20,
                sampling: None,
                core_parameters: vec![
                    ("steering_scale".to_string(), 1.0),
                    ("alpha".to_string(), 1.75),
                ],
                constrained: false,
                has_host_stops: false,
                arrival_ns: 1,
            })
            .unwrap();
        sched.advance_to(100).unwrap();

        let timing = FrameTiming {
            fence: 1,
            frame_index: 0,
            gpu_duration_ns: 500_000,
            wall_duration_ns: 500_000,
            was_isolated: true,
        };

        // Drive both requests through prefill into the SAME 2-lane Decode batch!
        let mut fence = 0u64;
        let plan = loop {
            let plan = sched.plan().expect("plan");
            if plan.kind == ProgramKind::Decode && plan.lanes.len() == 2 {
                break plan;
            }
            fence += 1;
            assert!(fence <= 8, "did not reach 2-lane mixed-parameter Decode batch");
            sched.commit(&plan, fence).unwrap();
            let recs: Vec<CompletionRecord> = plan
                .lanes
                .iter()
                .enumerate()
                .map(|(idx, lane)| {
                    let v = sched.active_request_stage_view(lane.request_id).unwrap();
                    CompletionRecord {
                        lane: idx,
                        generation: lane.generation as i64,
                        submission_sequence: fence as i64,
                        consumed_tokens: (v.consumed_tokens + v.generated_tokens.len() + 1) as i64,
                        generated_tokens: (v.generated_tokens.len() + 1) as i64,
                        token_id: 42,
                        status: CompletionStatus::Running,
                        error_code: 0,
                        emitted_count: 1,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![42],
                    }
                })
                .collect();
            sched.complete(fence, &recs, timing, fence * 1_000).unwrap();
        };

        let streams = HashMap::new();
        let tok = NativeTokenizer::byte_fallback(300, vec![256]);
        let lane_cap = 4usize;

        // Parameter index 0 (steering_scale): [lane0=0.0, lane1=1.0, inactive=0.0, inactive=0.0]
        let cp0_bytes = encode_value_source_bytes(
            ValueSource::CoreParameter,
            0,
            lane_cap * 4,
            lane_cap,
            &plan,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let cp0 = decode_f32s(&cp0_bytes);
        let expected_p0: Vec<f32> = plan
            .lanes
            .iter()
            .map(|l| if l.request_id == 1 { 0.0 } else { 1.0 })
            .chain(std::iter::repeat_n(0.0, lane_cap - plan.lanes.len()))
            .collect();
        assert_eq!(cp0, expected_p0);
        // Verify both 0.0 and 1.0 are concurrently present in the same GPU decode step!
        assert!(cp0[..2].contains(&0.0) && cp0[..2].contains(&1.0));
        assert_eq!(&cp0[2..], &[0.0, 0.0]);

        // Parameter index 1 (alpha): [lane0=0.25, lane1=1.75, inactive=0.0, inactive=0.0]
        let cp1_bytes = encode_value_source_bytes(
            ValueSource::CoreParameter,
            1,
            lane_cap * 4,
            lane_cap,
            &plan,
            &sched,
            &streams,
            &tok,
        )
        .unwrap();
        let cp1 = decode_f32s(&cp1_bytes);
        let expected_p1: Vec<f32> = plan
            .lanes
            .iter()
            .map(|l| if l.request_id == 1 { 0.25 } else { 1.75 })
            .chain(std::iter::repeat_n(0.0, lane_cap - plan.lanes.len()))
            .collect();
        assert_eq!(cp1, expected_p1);
        assert_eq!(&cp1[2..], &[0.0, 0.0]);
    }
}
