//! `ProgramExecutor`: Double-buffered 2-frame Metal 4 replay executor, strict pipelining
//! guard (`inflight == 1` for constrained / non-pipelineable ops), ABI 6 `(16 + T)` completion
//! record validator, GPU timestamping, permanent `Poisoned` fail-stop, and unconfirmed-drain
//! resource retention (`std::mem::forget`).

use std::collections::VecDeque;
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use superalloy_ingot::proto::ProgramKind;
use superalloy_quench::ffi::QuenchStatus;
use superalloy_quench::{
    ticks_to_us, Buffer, CommandAllocator, CommandBuffer, CounterHeap, Program, ResidencySet,
    SharedEvent,
};

use crate::error::ForgeError;
use crate::model::NativeModel;

/// Execution ABI 6 double-buffer frame count.
pub const COMPLETION_FRAMES: usize = 2;
/// Fixed ABI 6 metadata words per completion record lane before `tokens[0..T]`.
pub const COMPLETION_HEADER_WORDS: usize = 16;

/// Execution ABI 6 lane completion status (`int64` field index 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i64)]
pub enum CompletionStatus {
    Inactive = 0,
    Running = 1,
    StoppedEos = 2,
    StoppedLength = 3,
    Error = 4,
}

impl CompletionStatus {
    pub fn from_i64(raw: i64) -> Option<Self> {
        match raw {
            0 => Some(Self::Inactive),
            1 => Some(Self::Running),
            2 => Some(Self::StoppedEos),
            3 => Some(Self::StoppedLength),
            4 => Some(Self::Error),
            _ => None,
        }
    }
}

/// Validated Execution ABI 6 completion record for one request lane (`int64[16 + T]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletionRecord {
    pub lane: usize,
    pub generation: i64,
    pub submission_sequence: i64,
    pub consumed_tokens: i64,
    pub generated_tokens: i64,
    pub token_id: i64,
    pub status: CompletionStatus,
    pub error_code: i64,
    pub emitted_count: usize,
    pub offered_drafts: i64,
    pub accepted_drafts: i64,
    pub copy_offered_mask: i64,
    pub draft_cache_consumed: i64,
    pub verification_width: i64,
    pub tokens: Vec<u32>,
}

impl CompletionRecord {
    /// Encode this record into an ABI 6 `int64[16 + T]` slice (used by tests & diagnostics).
    pub fn encode_into(&self, token_capacity: usize, out: &mut [i64]) {
        assert!(out.len() >= COMPLETION_HEADER_WORDS + token_capacity);
        out[0] = self.generation;
        out[1] = self.submission_sequence;
        out[2] = self.consumed_tokens;
        out[3] = self.generated_tokens;
        out[4] = self.token_id;
        out[5] = self.status as i64;
        out[6] = self.error_code;
        out[7] = 0; // reserved_7
        out[8] = self.emitted_count as i64;
        out[9] = self.offered_drafts;
        out[10] = self.accepted_drafts;
        out[11] = self.copy_offered_mask;
        out[12] = -1; // contract_reserved
        out[13] = self.draft_cache_consumed;
        out[14] = 0; // reserved_14
        out[15] = self.verification_width;
        for i in 0..token_capacity {
            out[COMPLETION_HEADER_WORDS + i] = self.tokens.get(i).copied().map(i64::from).unwrap_or(-1);
        }
    }
}

/// Parse and strictly validate all `C` lanes from an ABI 6 completion record frame (`int64[C, 16 + T]`).
pub fn validate_completion_frame(
    raw_words: &[i64],
    lane_capacity: usize,
    token_capacity: usize,
    expected_sequence: u64,
    vocabulary: u64,
) -> Result<Vec<CompletionRecord>, ForgeError> {
    let stride = COMPLETION_HEADER_WORDS + token_capacity;
    let required = lane_capacity * stride;
    if raw_words.len() < required {
        return Err(ForgeError::Poisoned(format!(
            "ABI 6 completion buffer too short: {} words < required {required}",
            raw_words.len()
        )));
    }

    let mut out = Vec::with_capacity(lane_capacity);
    for lane in 0..lane_capacity {
        let row = &raw_words[lane * stride..(lane + 1) * stride];
        let generation = row[0];
        let submission_sequence = row[1];
        let consumed_tokens = row[2];
        let generated_tokens = row[3];
        let token_id = row[4];
        let status_raw = row[5];
        let error_code = row[6];
        let reserved_7 = row[7];
        let emitted_raw = row[8];
        let offered_drafts = row[9];
        let accepted_drafts = row[10];
        let copy_offered_mask = row[11];
        let contract_reserved = row[12];
        let draft_cache_consumed = row[13];
        let reserved_14 = row[14];
        let verification_width = row[15];

        let status = CompletionStatus::from_i64(status_raw).ok_or_else(|| {
            ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid status {status_raw} at seq {expected_sequence}"
            ))
        })?;

        if status == CompletionStatus::Inactive {
            out.push(CompletionRecord {
                lane,
                generation,
                submission_sequence,
                consumed_tokens,
                generated_tokens,
                token_id,
                status,
                error_code,
                emitted_count: 0,
                offered_drafts: 0,
                accepted_drafts: 0,
                copy_offered_mask: 0,
                draft_cache_consumed: -1,
                verification_width: 0,
                tokens: Vec::new(),
            });
            continue;
        }

        if submission_sequence != expected_sequence as i64 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} submission_sequence mismatch: got {submission_sequence}, expected {expected_sequence}"
            )));
        }
        if reserved_7 != 0 || reserved_14 != 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} non-zero reserved words ({reserved_7}, {reserved_14})"
            )));
        }
        if contract_reserved != -1 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} contract_reserved={contract_reserved} (expected -1)"
            )));
        }
        if status == CompletionStatus::Error || error_code != 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} reported GPU error status={status:?} error_code={error_code}"
            )));
        }
        if consumed_tokens < 0 || generated_tokens < 0 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} negative token counters (consumed={consumed_tokens}, generated={generated_tokens})"
            )));
        }
        if draft_cache_consumed < -1 {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid draft_cache_consumed={draft_cache_consumed} (< -1)"
            )));
        }
        if verification_width < 0 || verification_width as usize > token_capacity {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid verification_width={verification_width} (T={token_capacity})"
            )));
        }
        if emitted_raw < 0 || emitted_raw as usize > token_capacity {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} emitted_count={emitted_raw} out of bounds 0..={token_capacity}"
            )));
        }
        let emitted_count = emitted_raw as usize;
        if verification_width > 0 && emitted_count > verification_width as usize {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} emitted_count={emitted_count} > verification_width={verification_width}"
            )));
        }
        if accepted_drafts < 0 || offered_drafts < 0 || accepted_drafts > offered_drafts {
            return Err(ForgeError::Poisoned(format!(
                "ABI 6 lane {lane} invalid draft counts (accepted={accepted_drafts}, offered={offered_drafts})"
            )));
        }

        let mut tokens = Vec::with_capacity(emitted_count);
        for t in 0..emitted_count {
            let tok = row[COMPLETION_HEADER_WORDS + t];
            if tok < 0 || (tok as u64) >= vocabulary {
                return Err(ForgeError::Poisoned(format!(
                    "ABI 6 lane {lane} emitted token[{t}]={tok} out of vocabulary [0, {vocabulary})"
                )));
            }
            tokens.push(tok as u32);
        }

        out.push(CompletionRecord {
            lane,
            generation,
            submission_sequence,
            consumed_tokens,
            generated_tokens,
            token_id,
            status,
            error_code,
            emitted_count,
            offered_drafts,
            accepted_drafts,
            copy_offered_mask,
            draft_cache_consumed,
            verification_width,
            tokens,
        });
    }
    Ok(out)
}

/// Shared permanent poison flag readable by the HTTP health check, metrics, and worker loop.
#[derive(Debug, Default)]
pub struct PoisonState {
    poisoned: AtomicBool,
    reason: Mutex<Option<String>>,
}

impl PoisonState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<String> {
        self.reason.lock().ok().and_then(|g| g.clone())
    }

    /// Permanently transition the executor into `Poisoned`. Idempotent; preserves first cause.
    pub fn poison(&self, detail: impl Into<String>) {
        let msg = detail.into();
        if !self.poisoned.swap(true, Ordering::AcqRel) {
            if let Ok(mut guard) = self.reason.lock() {
                *guard = Some(msg);
            }
        }
    }
}

/// Pipelining constraint flags checked before every submission (`PLAN.md §4.A`).
#[derive(Debug, Clone, Copy, Default)]
pub struct PipeliningContext {
    pub program_kind: Option<ProgramKind>,
    pub has_active_grammar: bool,
    pub has_host_stops: bool,
    pub has_host_pending_tokens: bool,
    pub cost_unknown_or_stale: bool,
    pub is_phase_transition: bool,
}

impl PipeliningContext {
    /// Strict two-frame pipelining rule:
    /// `inflight = 2` is allowed ONLY for unconstrained `Decode` and `Speculative`.
    /// All other operations, constraints, host stops, unknown/stale costs, and phase
    /// transitions enforce `inflight == 1` (and non-pipelineable ops require draining to 0 first).
    pub fn max_inflight(&self) -> usize {
        let kind_allows_two = matches!(
            self.program_kind,
            Some(ProgramKind::Decode | ProgramKind::Speculative)
        );
        if kind_allows_two
            && !self.has_active_grammar
            && !self.has_host_stops
            && !self.has_host_pending_tokens
            && !self.cost_unknown_or_stale
            && !self.is_phase_transition
        {
            2
        } else {
            1
        }
    }

    /// Whether outstanding in-flight work MUST drain to 0 before submitting this step.
    pub fn requires_empty_window(&self) -> bool {
        self.max_inflight() == 1
    }
}

/// GPU & host timing captured for one completed execution frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameTiming {
    pub fence: u64,
    pub frame_index: usize,
    pub gpu_duration_ns: u64,
    pub wall_duration_ns: u64,
    pub was_isolated: bool,
}

/// Completed frame returned by [`ProgramExecutor::wait_next_completion`].
#[derive(Debug, Clone)]
pub struct CompletedFrame {
    pub fence: u64,
    pub program_index: usize,
    pub records: Vec<CompletionRecord>,
    pub timing: FrameTiming,
}

#[derive(Debug, Clone)]
struct InflightFrame {
    frame_index: usize,
    fence: u64,
    program_index: usize,
    submitted_at: Instant,
    was_isolated: bool,
    was_constrained: bool,
}

/// Staged host-to-GPU copy queued into a frame's command buffer so 2-frame pipelining
/// never races on shared UMA input buffers (`frame_index`, `submission_sequence`, slots, masks).
#[derive(Debug, Clone, Copy)]
struct StagedCopy {
    src_offset: u32,
    dst_alloc_id: u32,
    dst_offset: u32,
    size: u32,
}

const FRAME_STAGING_BYTES: usize = 1024 * 1024;

/// Double-buffered Metal 4 program replay executor owning `NativeModel` and all Metal 4 sync objects.
pub struct ProgramExecutor {
    model: Option<NativeModel>,
    allocators: [CommandAllocator; COMPLETION_FRAMES],
    cmd_bufs: [Vec<CommandBuffer>; COMPLETION_FRAMES],
    cmd_buf_ptrs: [Vec<*mut superalloy_quench::ffi::QuenchCmdBuf>; COMPLETION_FRAMES],
    /// Per-frame host-to-GPU staging buffers (allocated once in `new()`, zero steady-state allocs).
    staging_bufs: [Buffer; COMPLETION_FRAMES],
    /// Dedicated residency set for executor-owned staging & timestamp buffers.
    _exec_residency: ResidencySet,
    /// Pending staged copies for the next frame submission.
    pending_copies: Vec<StagedCopy>,
    staging_cursor: usize,
    shared_event: SharedEvent,
    counter_heap: CounterHeap,
    timestamp_buf: Buffer,
    next_fence: u64,
    completed_fence: u64,
    next_frame: usize,
    inflight: VecDeque<InflightFrame>,
    poison: Arc<PoisonState>,
    /// Shared atomic error callback pointer (boxed & kept alive across commits).
    async_err_ctx: Box<AsyncErrorContext>,
    /// High-water mark of in-flight depth observed during any constrained submission
    /// (must NEVER exceed `1`; exported as `superalloy_constrained_max_inflight`).
    constrained_max_inflight: Arc<AtomicU64>,
    last_program_kind: Option<ProgramKind>,
}

struct AsyncErrorContext {
    poison: Arc<PoisonState>,
}

extern "C" fn metal_commit_error_cb(status: QuenchStatus, msg: *const c_char, ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let detail = if msg.is_null() {
        format!("Metal 4 async commit error: {status:?}")
    } else {
        // SAFETY: `quench` guarantees a valid NUL-terminated string during callback invocation.
        let s = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
        format!("Metal 4 async commit error ({status:?}): {s}")
    };
    // SAFETY: `async_err_ctx` outlives all committed command buffers (or is leaked on failed drain).
    let ctx_ref = unsafe { &*(ctx as *const AsyncErrorContext) };
    ctx_ref.poison.poison(detail);
}

// SAFETY: ProgramExecutor is moved once onto the dedicated P-core model thread.
unsafe impl Send for ProgramExecutor {}

impl ProgramExecutor {
    /// Construct a double-buffered `ProgramExecutor` around a loaded [`NativeModel`].
    ///
    /// Performs all Metal sync-object allocations upfront here; zero allocations occur after return!
    pub fn new(
        model: NativeModel,
        poison: Arc<PoisonState>,
        constrained_max_inflight: Arc<AtomicU64>,
    ) -> Result<Self, ForgeError> {
        let alloc0 = model.device.create_allocator("superalloy.forge.alloc.f0")?;
        let alloc1 = model.device.create_allocator("superalloy.forge.alloc.f1")?;

        let max_ops = model
            .programs()
            .iter()
            .map(|p| p.quench_program.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let split = model.config.ops_per_cb_split;
        let cbs_per_frame = if split == 0 {
            1
        } else {
            max_ops.div_ceil(split as usize).clamp(1, 128)
        };

        let mut cbs0 = Vec::with_capacity(cbs_per_frame);
        let mut cbs1 = Vec::with_capacity(cbs_per_frame);
        for i in 0..cbs_per_frame {
            cbs0.push(
                model
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f0.{i}"))?,
            );
            cbs1.push(
                model
                    .device
                    .create_command_buffer(&format!("superalloy.forge.cb.f1.{i}"))?,
            );
        }
        let ptrs0: Vec<*mut superalloy_quench::ffi::QuenchCmdBuf> =
            cbs0.iter().map(CommandBuffer::raw_ptr).collect();
        let ptrs1: Vec<*mut superalloy_quench::ffi::QuenchCmdBuf> =
            cbs1.iter().map(CommandBuffer::raw_ptr).collect();

        let shared_event = model.device.create_shared_event(0)?;
        // 4 timestamp slots: [0, 1] for frame 0 start/end, [2, 3] for frame 1 start/end.
        let counter_heap = model
            .device
            .create_counter_heap(4, "superalloy.forge.timestamps")?;
        let mut timestamp_buf = model.device.alloc_buffer(64)?;
        timestamp_buf.as_bytes_mut().fill(0);

        let mut staging0 = model.device.alloc_buffer(FRAME_STAGING_BYTES)?;
        staging0.as_bytes_mut().fill(0);
        let mut staging1 = model.device.alloc_buffer(FRAME_STAGING_BYTES)?;
        staging1.as_bytes_mut().fill(0);

        let exec_residency =
            model
                .device
                .create_residency_set(8, "superalloy.forge.exec_residency")?;
        exec_residency.add_buffers(&[&timestamp_buf, &staging0, &staging1])?;
        exec_residency.commit()?;
        exec_residency.request_residency()?;
        model.queue.add_residency_set(&exec_residency)?;

        let async_err_ctx = Box::new(AsyncErrorContext {
            poison: Arc::clone(&poison),
        });

        Ok(Self {
            model: Some(model),
            allocators: [alloc0, alloc1],
            cmd_bufs: [cbs0, cbs1],
            cmd_buf_ptrs: [ptrs0, ptrs1],
            staging_bufs: [staging0, staging1],
            _exec_residency: exec_residency,
            pending_copies: Vec::with_capacity(16),
            staging_cursor: 0,
            shared_event,
            counter_heap,
            timestamp_buf,
            next_fence: 0,
            completed_fence: 0,
            next_frame: 0,
            inflight: VecDeque::with_capacity(COMPLETION_FRAMES),
            poison,
            async_err_ctx,
            constrained_max_inflight,
            last_program_kind: None,
        })
    }

    pub fn model(&self) -> &NativeModel {
        self.model.as_ref().expect("NativeModel present while active")
    }

    pub fn model_mut(&mut self) -> &mut NativeModel {
        self.model.as_mut().expect("NativeModel present while active")
    }

    pub fn poison_state(&self) -> &Arc<PoisonState> {
        &self.poison
    }

    #[inline]
    pub fn is_poisoned(&self) -> bool {
        self.poison.is_poisoned()
    }

    /// Explicitly inject a fault (used by Gate G7 fail-stop tests).
    pub fn inject_fault(&self, reason: impl Into<String>) {
        self.poison.poison(reason);
    }

    #[inline]
    pub fn inflight_count(&self) -> usize {
        self.inflight.len()
    }

    #[inline]
    pub fn completed_fence(&self) -> u64 {
        self.completed_fence
    }

    #[inline]
    pub fn last_submitted_fence(&self) -> u64 {
        self.next_fence
    }

    pub fn constrained_max_inflight_observed(&self) -> u64 {
        self.constrained_max_inflight.load(Ordering::Acquire)
    }

    fn check_not_poisoned(&self) -> Result<(), ForgeError> {
        if self.poison.is_poisoned() {
            return Err(ForgeError::Poisoned(
                self.poison
                    .reason()
                    .unwrap_or_else(|| "executor poisoned".to_string()),
            ));
        }
        Ok(())
    }

    /// Stage a host-to-GPU input write into the upcoming frame's disjoint staging buffer.
    ///
    /// Copies are executed in-order at the start of the frame's `MTL4ComputeCommandEncoder`
    /// after any previous frame's GPU fence completes, making 2-frame pipelining 100% race-free!
    pub fn stage_input_write(
        &mut self,
        allocation_id: u32,
        byte_offset: u64,
        data: &[u8],
    ) -> Result<(), ForgeError> {
        if data.is_empty() {
            return Ok(());
        }
        let aligned_start = (self.staging_cursor + 15) & !15;
        let end = aligned_start + data.len();
        if end > FRAME_STAGING_BYTES {
            return Err(ForgeError::Capacity(format!(
                "frame staging buffer overflow ({end} > {FRAME_STAGING_BYTES})"
            )));
        }
        let frame_idx = self.next_frame;
        self.staging_bufs[frame_idx].as_bytes_mut()[aligned_start..end].copy_from_slice(data);
        self.staging_cursor = end;
        self.pending_copies.push(StagedCopy {
            src_offset: aligned_start as u32,
            dst_alloc_id: allocation_id,
            dst_offset: byte_offset as u32,
            size: data.len() as u32,
        });
        Ok(())
    }

    /// Submit one prepared `Program` by index, enforcing two-frame pipelining rules,
    /// `--poison-scratch`, ABI 6 `frame_index`/`submission_sequence` binding, and Metal 4 fencing.
    ///
    /// Returns the monotonic fence value assigned to this submission.
    pub fn submit(
        &mut self,
        program_index: usize,
        mut ctx: PipeliningContext,
    ) -> Result<u64, ForgeError> {
        self.check_not_poisoned()?;

        let kind = self
            .model()
            .programs()
            .get(program_index)
            .ok_or_else(|| {
                ForgeError::Contract(format!("invalid program_index {program_index}"))
            })?
            .kind;
        ctx.program_kind = Some(kind);
        if let Some(prev) = self.last_program_kind {
            if prev != kind {
                ctx.is_phase_transition = true;
            }
        }

        let max_inflight = ctx.max_inflight();
        let was_constrained = ctx.has_active_grammar || ctx.has_host_stops;

        // Enforce strict pipelining rules:
        // - If requires_empty_window (max_inflight == 1) OR an in-flight frame is constrained,
        //   caller MUST drain outstanding frames first so constrained max_inflight NEVER exceeds 1.
        if (max_inflight == 1 || self.inflight.iter().any(|f| f.was_constrained))
            && !self.inflight.is_empty()
        {
            return Err(ForgeError::Contract(format!(
                "pipelining violation: program kind {kind:?} (grammar={}, stops={}) requires empty window, but {} frames are in flight",
                ctx.has_active_grammar,
                ctx.has_host_stops,
                self.inflight.len()
            )));
        }
        if self.inflight.len() >= COMPLETION_FRAMES {
            return Err(ForgeError::Contract(
                "pipelining violation: both execution frames already occupied".to_string(),
            ));
        }

        let frame_index = self.next_frame;
        self.next_frame = (self.next_frame + 1) % COMPLETION_FRAMES;

        // Safe allocator reset ONLY when no in-flight frame is using `frame_index`.
        if let Err(e) = self.allocators[frame_index].reset() {
            self.poison.poison(format!("allocator reset failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        let prev_fence = self.next_fence;
        self.next_fence += 1;
        let fence = self.next_fence;
        let was_isolated = self.inflight.is_empty();

        // Stage ABI 6 `frame_index: int32[1]` and `submission_sequence: int64[1]` into this frame's
        // disjoint staging buffer so they are copied on GPU strictly after `prev_fence`!
        let (frame_alloc, seq_alloc, poison_scratch, ops_split) = {
            let m = self.model();
            (
                m.transport.frame_index_alloc,
                m.transport.submission_seq_alloc,
                m.config.poison_scratch,
                m.config.ops_per_cb_split,
            )
        };
        if let Some((alloc_id, off)) = frame_alloc {
            let aligned_start = (self.staging_cursor + 15) & !15;
            let end = aligned_start + 4;
            if end <= FRAME_STAGING_BYTES {
                self.staging_bufs[frame_index].as_bytes_mut()[aligned_start..end]
                    .copy_from_slice(&(frame_index as i32).to_le_bytes());
                self.staging_cursor = end;
                self.pending_copies.push(StagedCopy {
                    src_offset: aligned_start as u32,
                    dst_alloc_id: alloc_id,
                    dst_offset: off as u32,
                    size: 4,
                });
            }
        }
        if let Some((alloc_id, off)) = seq_alloc {
            let aligned_start = (self.staging_cursor + 15) & !15;
            let end = aligned_start + 8;
            if end <= FRAME_STAGING_BYTES {
                self.staging_bufs[frame_index].as_bytes_mut()[aligned_start..end]
                    .copy_from_slice(&(fence as i64).to_le_bytes());
                self.staging_cursor = end;
                self.pending_copies.push(StagedCopy {
                    src_offset: aligned_start as u32,
                    dst_alloc_id: alloc_id,
                    dst_offset: off as u32,
                    size: 8,
                });
            }
        }

        // Gate G4: overwrite every byte of every ScratchArena buffer with 0x7FC0_DEAD before replay
        // (wait for GPU idle first if an earlier frame is still in flight so CPU fill never races).
        if poison_scratch {
            if !was_isolated && prev_fence > 0 {
                if let Err(e) = self.shared_event.wait(prev_fence, 10_000) {
                    self.poison
                        .poison(format!("GPU wait before scratch poison failed: {e}"));
                    return Err(ForgeError::Poisoned(e.to_string()));
                }
            }
            self.model_mut().poison_scratch_arenas();
        }

        // Order pipelined GPU frames strictly via SharedEvent wait on the queue (zero CPU stall!).
        if !was_isolated && prev_fence > 0 {
            let model = self.model.as_ref().unwrap();
            if let Err(e) = model.queue.wait_event(&self.shared_event, prev_fence) {
                self.poison
                    .poison(format!("Metal 4 queue wait_event failed: {e}"));
                return Err(ForgeError::Poisoned(e.to_string()));
            }
        }

        let copies = std::mem::take(&mut self.pending_copies);
        self.staging_cursor = 0;

        let ts_start_idx = (frame_index as u32) * 2;
        let ts_resolve_addr = self.timestamp_buf.gpu_address() + (frame_index as u64) * 16;
        let err_ctx_ptr = (&*self.async_err_ctx as *const AsyncErrorContext) as *mut c_void;

        let submit_res = {
            let model = self.model.as_ref().unwrap();
            let base_prog = &model.programs()[program_index].quench_program;
            if base_prog.is_empty() {
                // Empty synthetic program (no GPU ops): signal event directly on queue.
                model.queue.signal_event(&self.shared_event, fence)
            } else if copies.is_empty() {
                let n_cbs = self.cmd_buf_ptrs[frame_index].len().max(1);
                let eff_split = if ops_split == 0 {
                    0
                } else {
                    ops_split.max(base_prog.len().div_ceil(n_cbs) as u32)
                };
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    eff_split,
                    model.pipeline_ptrs(),
                    base_prog,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            } else {
                // Build combined program with GPU-side staged BufferCopies + DeviceFlush barrier
                // preceding the prepared model ops (zero Metal allocations!).
                let combined = build_staged_program(
                    &self.staging_bufs[frame_index],
                    &copies,
                    model,
                    base_prog,
                )?;
                let n_cbs = self.cmd_buf_ptrs[frame_index].len().max(1);
                let eff_split = if ops_split == 0 {
                    0
                } else {
                    ops_split.max(combined.len().div_ceil(n_cbs) as u32)
                };
                model.queue.submit_program_raw(
                    &self.allocators[frame_index],
                    &self.cmd_buf_ptrs[frame_index],
                    eff_split,
                    model.pipeline_ptrs(),
                    &combined,
                    Some((&self.counter_heap, ts_start_idx, ts_resolve_addr)),
                    Some((&self.shared_event, fence)),
                    Some((metal_commit_error_cb, err_ctx_ptr)),
                )
            }
        };

        if let Err(e) = submit_res {
            self.poison.poison(format!("Metal 4 submit failed: {e}"));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        self.last_program_kind = Some(kind);
        self.inflight.push_back(InflightFrame {
            frame_index,
            fence,
            program_index,
            submitted_at: Instant::now(),
            was_isolated,
            was_constrained,
        });

        if was_constrained {
            let depth = self.inflight.len() as u64;
            debug_assert!(depth <= 1, "constrained inflight depth exceeded 1");
            self.constrained_max_inflight
                .fetch_max(depth, Ordering::AcqRel);
        }

        Ok(fence)
    }

    /// Wait for the oldest in-flight frame to finish on GPU, resolve its GPU timestamp interval,
    /// verify null-row immutability (in poisoned-scratch mode), and strictly validate all ABI 6
    /// completion records.
    pub fn wait_next_completion(&mut self, timeout_ms: u64) -> Result<Option<CompletedFrame>, ForgeError> {
        self.check_not_poisoned()?;
        let Some(entry) = self.inflight.pop_front() else {
            return Ok(None);
        };

        if let Err(e) = self.shared_event.wait(entry.fence, timeout_ms) {
            self.poison
                .poison(format!("GPU fence {} wait failed: {e}", entry.fence));
            return Err(ForgeError::Poisoned(e.to_string()));
        }

        // Check if Metal async commit feedback handler observed a GPU error.
        self.check_not_poisoned()?;
        self.completed_fence = self.completed_fence.max(entry.fence);

        let wall_duration_ns = entry.submitted_at.elapsed().as_nanos() as u64;

        // Resolve GPU duration from counter heap / timestamp buffer.
        let freq_hz = self.model().device_info.timestamp_frequency_hz;
        let ts_start_idx = (entry.frame_index as u32) * 2;
        let gpu_duration_ns = match self.counter_heap.resolve_cpu(ts_start_idx, 2) {
            Ok(ts) if ts.len() == 2 && ts[1] >= ts[0] => {
                let us = ticks_to_us(ts[1] - ts[0], freq_hz);
                (us * 1_000.0) as u64
            }
            _ => 0,
        };

        // Gate G4: verify ContinuationPool null row 0 is still all zeros.
        if self.model().config.poison_scratch {
            if let Err(e) = self.model().verify_null_state_row_zero() {
                self.poison.poison(e.to_string());
                return Err(e);
            }
        }

        // Read & strictly validate ABI 6 completion records for `entry.frame_index`.
        let records = self.read_and_validate_frame(entry.frame_index, entry.fence)?;

        Ok(Some(CompletedFrame {
            fence: entry.fence,
            program_index: entry.program_index,
            records,
            timing: FrameTiming {
                fence: entry.fence,
                frame_index: entry.frame_index,
                gpu_duration_ns,
                wall_duration_ns,
                was_isolated: entry.was_isolated,
            },
        }))
    }

    /// Non-blocking poll: returns `Ok(Some(..))` only if the oldest in-flight frame's GPU fence
    /// has already been signaled.
    pub fn try_poll_completion(&mut self) -> Result<Option<CompletedFrame>, ForgeError> {
        self.check_not_poisoned()?;
        let Some(front) = self.inflight.front() else {
            return Ok(None);
        };
        if self.shared_event.signaled_value() < front.fence {
            return Ok(None);
        }
        self.wait_next_completion(1_000)
    }

    /// Drain all in-flight frames in order.
    pub fn drain_all(&mut self, timeout_ms: u64) -> Result<Vec<CompletedFrame>, ForgeError> {
        let mut completed = Vec::with_capacity(self.inflight.len());
        while !self.inflight.is_empty() {
            if let Some(frame) = self.wait_next_completion(timeout_ms)? {
                completed.push(frame);
            }
        }
        Ok(completed)
    }

    /// Read and validate ABI 6 completion records for `frame_index` (`int64[2, C, 16 + T]`).
    fn read_and_validate_frame(
        &self,
        frame_index: usize,
        expected_sequence: u64,
    ) -> Result<Vec<CompletionRecord>, ForgeError> {
        let model = self.model();
        let c = model.transport.lane_capacity;
        let t = model.transport.completion_token_capacity;
        let frame_words = c * (COMPLETION_HEADER_WORDS + t);
        let vocab = model
            .serving_contract()
            .vocab
            .as_ref()
            .map(|v| v.vocabulary)
            .unwrap_or(1);

        let buf = model.completion_records_buffer();
        let all_words: Vec<i64> = buf.read_vec(COMPLETION_FRAMES * frame_words)?;
        let start = frame_index * frame_words;
        let slice = &all_words[start..start + frame_words];

        match validate_completion_frame(slice, c, t, expected_sequence, vocab) {
            Ok(recs) => Ok(recs),
            Err(e) => {
                self.poison.poison(e.to_string());
                Err(e)
            }
        }
    }

    /// Clean shutdown drain (Gate G7): waits for the last submitted GPU fence up to `timeout`.
    ///
    /// **Unconfirmed-drain safety rule (`PLAN.md §2`):** If GPU completion cannot be confirmed
    /// within `timeout`, intentionally retains (`std::mem::forget`) the `NativeModel` and Metal
    /// handles until OS process exit so no in-flight GPU work can ever touch freed buffers.
    pub fn shutdown_drain(mut self, timeout: Duration) -> bool {
        let target_fence = self.next_fence;
        let confirmed = if target_fence == 0 || self.shared_event.signaled_value() >= target_fence {
            true
        } else {
            self.shared_event
                .wait(target_fence, timeout.as_millis().max(1) as u64)
                .is_ok()
        };

        if confirmed {
            self.inflight.clear();
            // Safe to drop NativeModel + Metal handles cleanly.
            drop(self);
            true
        } else {
            self.poison.poison(format!(
                "unconfirmed GPU drain for fence {target_fence} within {} ms; retaining Metal resources until process exit",
                timeout.as_millis()
            ));
            // Keep all Metal buffers, residency sets, allocators, cmd_bufs, and device alive
            // until process exit so in-flight GPU work never dereferences freed memory!
            std::mem::forget(self);
            false
        }
    }
}

/// Keep `_cmd_bufs` field read to prevent dead_code warnings while preserving handle lifetime.
impl ProgramExecutor {
    pub fn command_buffers_per_frame(&self) -> usize {
        self.cmd_bufs[0].len()
    }
}

fn build_staged_program(
    staging_buf: &Buffer,
    copies: &[StagedCopy],
    model: &NativeModel,
    base_prog: &Program,
) -> Result<Program, ForgeError> {
    use superalloy_quench::{ArgBinding, BarrierMode, OpType};

    let mut prog = Program::with_capacity(
        copies.len() + base_prog.ops().len(),
        copies.len() * 2 + base_prog.bindings().len(),
    );
    for c in copies {
        let dst = model.allocation(c.dst_alloc_id).ok_or_else(|| {
            ForgeError::Contract(format!("staged copy target allocation {} missing", c.dst_alloc_id))
        })?;
        prog.push_buffer_copy(
            staging_buf,
            c.src_offset,
            &dst.buffer,
            c.dst_offset,
            c.size,
            BarrierMode::None,
        );
    }
    let raw_bindings = base_prog.bindings();
    for (idx, op) in base_prog.ops().iter().enumerate() {
        let barrier = if idx == 0 {
            BarrierMode::DeviceFlush
        } else {
            match op.barrier_before {
                1 => BarrierMode::ExecOnly,
                2 => BarrierMode::DeviceFlush,
                _ => BarrierMode::None,
            }
        };
        let b_start = op.arg_offset as usize;
        let b_end = b_start + (op.arg_count as usize);
        let slice = &raw_bindings[b_start..b_end];
        if op.op_type == OpType::ComputeDispatch as u32 {
            let mut args = Vec::with_capacity(slice.len());
            for rb in slice {
                if rb.kind == superalloy_quench::ArgKind::ResourceId as u8 {
                    if let Some(t) = model.tensor_by_resource_id(rb.value) {
                        args.push(ArgBinding::tensor(rb.slot, t));
                    } else {
                        args.push(ArgBinding::gpu_address(rb.slot, rb.value));
                    }
                } else {
                    args.push(ArgBinding::gpu_address(rb.slot, rb.value));
                }
            }
            prog.push_dispatch(
                op.pipeline_idx,
                op.grid,
                op.tg,
                op.tg_mem_bytes,
                barrier,
                &args,
            );
        }
    }
    Ok(prog)
}
