//! `qualification`-gated in-process native Metal 4 replay diagnostics (`ReplaySession`).
//!
//! Opens an exported `ingot`'s fat `.mtl4archive` strictly via `quench_archive_open`
//! (zero `QuenchCompiler`, zero MSL source, zero shader JIT), binds symbolic buffers,
//! poisons `ScratchArena` buffers with `0x7FC0_DEAD` before replay, executes programs on
//! Metal 4, and returns raw readback bytes for Python-vs-native bitwise verification.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use ed25519_dalek::VerifyingKey;
use prost::Message;
use serde::{Deserialize, Serialize};
use superalloy_ingot::proto::{
    CoreBody, DeploymentBody, ExecutableKind, RankBody, StorageClass,
};
use superalloy_ingot::{
    materialize_allocation, sha256_bytes, verify_and_decode_executable, CoreClaim, IngotContainer,
    PreparedContract, PublisherProfile, PublisherTrustStore, VerifiedCore,
};
use superalloy_quench::ffi::QuenchStatus;
use superalloy_quench::{
    ticks_to_us, Archive, ArgBinding, BarrierMode, Buffer, CommandAllocator, CommandBuffer,
    CounterHeap, Device, Pipeline, Program, Queue, ResidencySet, SharedEvent,
};

use crate::error::CrucibleError;

/// Default qualification scratch poison word (`NaN` / `0x7FC0_DEAD`, little-endian).
pub const DEFAULT_POISON_PATTERN_U32: u32 = 0x7FC0_DEAD;

static SESSION_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Deserialize)]
pub struct ReplayArgBindingSpec {
    pub slot: u8,
    pub allocation_id: u32,
    #[serde(default)]
    pub byte_offset: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ReplayOpSpec {
    #[serde(default = "default_op_type")]
    pub op_type: String,
    #[serde(default)]
    pub pipeline_idx: Option<u32>,
    #[serde(default)]
    pub pipeline_label: Option<String>,
    #[serde(default = "default_dim3")]
    pub grid: [u32; 3],
    #[serde(default = "default_dim3")]
    pub tg: [u32; 3],
    #[serde(default)]
    pub tg_mem_bytes: u32,
    #[serde(default)]
    pub barrier_before: String,
    #[serde(default)]
    pub bindings: Vec<ReplayArgBindingSpec>,
    // BufferCopy / BufferFill fields
    #[serde(default)]
    pub src_allocation_id: Option<u32>,
    #[serde(default)]
    pub src_offset: u32,
    #[serde(default)]
    pub dst_allocation_id: Option<u32>,
    #[serde(default)]
    pub dst_offset: u32,
    #[serde(default)]
    pub nbytes: u32,
    #[serde(default)]
    pub fill_value: u8,
}

fn default_op_type() -> String {
    "compute_dispatch".to_string()
}

fn default_dim3() -> [u32; 3] {
    [1, 1, 1]
}

#[derive(Debug, Clone, Serialize)]
pub struct PipelineLoadReport {
    pub pipeline_idx: u32,
    pub fn_name: String,
    pub archive_label: String,
    pub load_us: f64,
    pub max_total_threads: u32,
    pub simd_width: u32,
    pub zero_jit_archive: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReplayStepReport {
    pub fence_value: u64,
    pub op_count: usize,
    pub gpu_elapsed_us: f64,
    pub host_encode_us: f64,
    pub scratch_poisoned: bool,
    pub poisoned_allocations: Vec<u32>,
    pub zero_jit_archive: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkProgramReport {
    pub name: String,
    pub op_count: usize,
    pub ops_per_cb_split: u32,
    pub cb_count: usize,
    pub warmup_iters: u32,
    pub timed_iters: u32,
    pub gpu_median_us: f64,
    pub gpu_p95_us: f64,
    pub gpu_min_us: f64,
    pub host_encode_median_us: f64,
    pub host_encode_p95_us: f64,
    pub host_encode_min_us: f64,
    pub residency_allocated_bytes: u64,
    pub zero_jit_archive: bool,
}

/// Native Metal 4 zero-JIT replay session for qualification & bitwise parity tests.
pub struct ReplaySession {
    device: Device,
    queue: Queue,
    allocator: CommandAllocator,
    cmd_bufs: Vec<CommandBuffer>,
    shared_event: SharedEvent,
    counter_heap: CounterHeap,
    ts_buf: Buffer,
    archive: Archive,
    pipelines: Vec<Pipeline>,
    pipeline_by_label: HashMap<String, u32>,
    buffers: BTreeMap<u32, Buffer>,
    scratch_ids: HashSet<u32>,
    registered_programs: HashMap<String, Program>,
    program_bundle_json: Option<String>,
    residency_set: Option<ResidencySet>,
    residency_dirty: bool,
    fence_seq: u64,
    timestamp_frequency_hz: u64,
    temp_archive_dir: Option<PathBuf>,
}

impl ReplaySession {
    /// Open a raw `.mtl4archive` file directly via `quench_archive_open` (zero `QuenchCompiler`).
    pub fn from_archive(archive_path: &Path) -> Result<Self, CrucibleError> {
        let device = Device::open(0)?;
        let info = device.info()?;
        let queue = device.create_queue("crucible.qualify.queue")?;
        let allocator = device.create_allocator("crucible.qualify.alloc")?;
        let cmd_buf = device.create_command_buffer("crucible.qualify.cb")?;
        let shared_event = device.create_shared_event(0)?;
        let counter_heap = device.create_counter_heap(4, "crucible.qualify.ts")?;
        let ts_buf = device.alloc_buffer(64)?;
        let archive = device.open_archive(archive_path)?;

        let mut session = Self {
            device,
            queue,
            allocator,
            cmd_bufs: vec![cmd_buf],
            shared_event,
            counter_heap,
            ts_buf,
            archive,
            pipelines: Vec::new(),
            pipeline_by_label: HashMap::new(),
            buffers: BTreeMap::new(),
            scratch_ids: HashSet::new(),
            registered_programs: HashMap::new(),
            program_bundle_json: None,
            residency_set: None,
            residency_dirty: true,
            fence_seq: 0,
            timestamp_frequency_hz: info.timestamp_frequency_hz,
            temp_archive_dir: None,
        };
        session.rebuild_residency()?;
        Ok(session)
    }

    /// Open an exported `ingot` (directory or packed), authenticate & decode its embedded
    /// fat `.mtl4archive` via `superalloy-ingot`, load it strictly via `quench_archive_open`
    /// (zero `QuenchCompiler`), and materialize all rank static allocations & initializers.
    pub fn from_ingot(
        ingot_path: &Path,
        public_key_hex: Option<&str>,
        deployment_id: Option<&str>,
        rank: u32,
    ) -> Result<Self, CrucibleError> {
        let container = IngotContainer::open(ingot_path)?;
        let claim = CoreClaim::read(container.protected_core())?;

        let (rank_body, decoded_archive, decoded_bundle_json, container_ref) =
            if let Some(pk_hex) = public_key_hex.map(str::trim).filter(|s| !s.is_empty()) {
                let pk_bytes = hex::decode(pk_hex).map_err(|e| {
                    CrucibleError::InvalidArg(format!("invalid public_key_hex: {e}"))
                })?;
                let pk_arr: [u8; 32] = pk_bytes.as_slice().try_into().map_err(|_| {
                    CrucibleError::InvalidArg("public_key_hex must be 32 bytes".to_string())
                })?;
                let _ = VerifyingKey::from_bytes(&pk_arr).map_err(|e| {
                    CrucibleError::InvalidArg(format!("invalid Ed25519 public key: {e}"))
                })?;

                let mut trust = PublisherTrustStore::new();
                trust.add_profile(PublisherProfile {
                    name: claim.namespace.clone(),
                    namespace: claim.namespace.clone(),
                    public_key: pk_arr,
                    development: claim.development,
                })?;
                let verified = VerifiedCore::verify_container(container, &trust)?;
                let authorized = verified.authorize(&claim.namespace, true)?;

                let target_dep = match deployment_id {
                    Some(id) => id.to_string(),
                    None => authorized
                        .deployments()
                        .first()
                        .map(|d| d.deployment.deployment_id.clone())
                        .ok_or_else(|| {
                            CrucibleError::Replay("ingot contains no deployments".to_string())
                        })?,
                };
                let res = authorized.find_mtl4_archive_resource(&target_dep, rank)?;
                let raw_archive = authorized.decode_executable(res)?;
                let rb = authorized
                    .deployments()
                    .iter()
                    .find(|d| d.deployment.deployment_id == target_dep)
                    .and_then(|d| d.ranks.iter().find(|r| r.rank == rank))
                    .cloned()
                    .ok_or_else(|| {
                        CrucibleError::Replay(format!(
                            "rank {rank} not found in deployment `{target_dep}`"
                        ))
                    })?;
                let bundle_json = if let Some(prog_res) = rb
                    .resources
                    .iter()
                    .find(|r| ExecutableKind::try_from(r.kind) == Ok(ExecutableKind::Program))
                {
                    let raw = authorized.decode_executable(prog_res)?;
                    Some(String::from_utf8(raw).map_err(|e| {
                        CrucibleError::Replay(format!("Program resource not UTF-8 JSON: {e}"))
                    })?)
                } else {
                    None
                };
                (rb, raw_archive, bundle_json, authorized.verified().container.form())
            } else {
                // Structural verification without external public key.
                let protected = container.protected_core();
                let core_body = CoreBody::decode(protected.core_body.as_slice())
                    .map_err(superalloy_ingot::IngotError::from)?;
                let mut found: Option<(RankBody, Vec<u8>, Option<String>)> = None;
                for (dep_pos, signed_dep) in protected.deployments.iter().enumerate() {
                    let dep_body = DeploymentBody::decode(signed_dep.body.as_slice())
                        .map_err(superalloy_ingot::IngotError::from)?;
                    if let Some(want) = deployment_id {
                        if dep_body.deployment_id != want {
                            continue;
                        }
                    }
                    let serving = dep_body.contract.clone().ok_or_else(|| {
                        CrucibleError::Replay("deployment missing ServingContract".to_string())
                    })?;
                    for signed_rank in protected
                        .ranks
                        .iter()
                        .filter(|r| r.deployment == dep_pos as u32 && r.rank == rank)
                    {
                        let rb = RankBody::decode(signed_rank.body.as_slice())
                            .map_err(superalloy_ingot::IngotError::from)?;
                        PreparedContract::new(
                            serving.clone(),
                            rb.allocations.clone(),
                            rb.initializers.clone(),
                        )
                        .validate()?;
                        let res = rb
                            .resources
                            .iter()
                            .find(|r| {
                                ExecutableKind::try_from(r.kind)
                                    == Ok(ExecutableKind::Mtl4Archive)
                            })
                            .ok_or_else(|| {
                                CrucibleError::Replay(format!(
                                    "no MTL4Archive resource in deployment `{}` rank {rank}",
                                    dep_body.deployment_id
                                ))
                            })?;
                        let slice = res.stored.as_ref().ok_or_else(|| {
                            CrucibleError::Replay("ExecutableResource missing stored slice".to_string())
                        })?;
                        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
                            CrucibleError::Replay("ExecutableResource payload_id != 32 B".to_string())
                        })?;
                        let stored = container.read_payload_slice(&pid, slice.offset, slice.nbytes)?;
                        let raw_archive = verify_and_decode_executable(res, &stored)?;

                        let bundle_json = if let Some(prog_res) = rb
                            .resources
                            .iter()
                            .find(|r| ExecutableKind::try_from(r.kind) == Ok(ExecutableKind::Program))
                        {
                            let pslice = prog_res.stored.as_ref().ok_or_else(|| {
                                CrucibleError::Replay(
                                    "Program resource missing stored slice".to_string(),
                                )
                            })?;
                            let ppid: [u8; 32] =
                                pslice.payload_id.as_slice().try_into().map_err(|_| {
                                    CrucibleError::Replay(
                                        "Program resource payload_id != 32 B".to_string(),
                                    )
                                })?;
                            let pstored =
                                container.read_payload_slice(&ppid, pslice.offset, pslice.nbytes)?;
                            let raw_bundle = verify_and_decode_executable(prog_res, &pstored)?;
                            Some(String::from_utf8(raw_bundle).map_err(|e| {
                                CrucibleError::Replay(format!(
                                    "Program resource not UTF-8 JSON: {e}"
                                ))
                            })?)
                        } else {
                            None
                        };

                        found = Some((rb, raw_archive, bundle_json));
                        break;
                    }
                    if found.is_some() {
                        break;
                    }
                }
                let _ = core_body;
                let (rb, raw_archive, bundle_json) = found.ok_or_else(|| {
                    CrucibleError::Replay("matching deployment/rank with MTL4Archive not found".to_string())
                })?;
                (rb, raw_archive, bundle_json, container.form())
            };
        let _ = container_ref;

        // Materialize authenticated `.mtl4archive` into an isolated temp directory for `newArchiveWithURL:`.
        let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
        let temp_dir = std::env::temp_dir().join(format!(
            "superalloy_crucible_qualify_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&temp_dir)
            .map_err(|e| CrucibleError::io("create qualify archive dir", e))?;
        let arch_hash = hex::encode(sha256_bytes(&decoded_archive));
        let arch_path = temp_dir.join(format!("{arch_hash}.mtl4archive"));
        fs::write(&arch_path, &decoded_archive)
            .map_err(|e| CrucibleError::io("write materialized mtl4archive", e))?;

        let mut session = Self::from_archive(&arch_path)?;
        session.temp_archive_dir = Some(temp_dir);
        session.program_bundle_json = decoded_bundle_json;

        // Re-open container to materialize static allocations & initializers into Metal 4 shared buffers.
        let reopen = IngotContainer::open(ingot_path)?;
        for alloc in &rank_body.allocations {
            if alloc.sizing.is_some() || alloc.nbytes == 0 {
                continue;
            }
            let is_scratch =
                StorageClass::try_from(alloc.storage_class) == Ok(StorageClass::ScratchArena);
            let bytes = materialize_allocation(alloc, &rank_body.initializers, &reopen)?;
            session.allocate_buffer(alloc.id, bytes.len(), is_scratch)?;
            if !bytes.is_empty() {
                session.write_buffer(alloc.id, &bytes, 0)?;
            }
        }
        session.rebuild_residency()?;
        Ok(session)
    }

    /// Load a compute pipeline strictly from the precompiled `MTL4Archive` (zero JIT).
    pub fn load_pipeline(
        &mut self,
        fn_name: &str,
        archive_label: &str,
        req_threads_x: u32,
        support_icb: bool,
    ) -> Result<PipelineLoadReport, CrucibleError> {
        let label = if archive_label.is_empty() {
            fn_name
        } else {
            archive_label
        };
        if let Some(&existing_idx) = self.pipeline_by_label.get(label) {
            let pso = &self.pipelines[existing_idx as usize];
            return Ok(PipelineLoadReport {
                pipeline_idx: existing_idx,
                fn_name: fn_name.to_string(),
                archive_label: label.to_string(),
                load_us: 0.0,
                max_total_threads: pso.max_total_threads(),
                simd_width: pso.simd_width(),
                zero_jit_archive: true,
            });
        }
        let t0 = Instant::now();
        let pso = self
            .archive
            .load_pipeline(fn_name, label, req_threads_x, support_icb)?;
        let load_us = t0.elapsed().as_secs_f64() * 1e6;
        let max_total_threads = pso.max_total_threads();
        let simd_width = pso.simd_width();
        let idx = self.pipelines.len() as u32;
        self.pipelines.push(pso);
        self.pipeline_by_label.insert(label.to_string(), idx);
        Ok(PipelineLoadReport {
            pipeline_idx: idx,
            fn_name: fn_name.to_string(),
            archive_label: label.to_string(),
            load_us,
            max_total_threads,
            simd_width,
            zero_jit_archive: true,
        })
    }

    /// Allocate or replace a Metal 4 shared buffer bound to symbolic `allocation_id`.
    pub fn allocate_buffer(
        &mut self,
        allocation_id: u32,
        nbytes: usize,
        is_scratch: bool,
    ) -> Result<u64, CrucibleError> {
        if allocation_id == 0 {
            return Err(CrucibleError::InvalidArg(
                "allocation_id must be > 0".to_string(),
            ));
        }
        if nbytes == 0 {
            return Err(CrucibleError::InvalidArg(
                "buffer nbytes must be > 0".to_string(),
            ));
        }
        let buf = self.device.alloc_buffer(nbytes)?;
        let addr = buf.gpu_address();
        self.buffers.insert(allocation_id, buf);
        if is_scratch {
            self.scratch_ids.insert(allocation_id);
        } else {
            self.scratch_ids.remove(&allocation_id);
        }
        self.residency_dirty = true;
        Ok(addr)
    }

    /// Mark or unmark an existing allocation as scratch for pre-replay poisoning.
    pub fn set_scratch(&mut self, allocation_id: u32, is_scratch: bool) -> Result<(), CrucibleError> {
        if !self.buffers.contains_key(&allocation_id) {
            return Err(CrucibleError::InvalidArg(format!(
                "unknown allocation_id {allocation_id}"
            )));
        }
        if is_scratch {
            self.scratch_ids.insert(allocation_id);
        } else {
            self.scratch_ids.remove(&allocation_id);
        }
        Ok(())
    }

    /// Write raw bytes into a bound buffer at `offset`.
    pub fn write_buffer(
        &mut self,
        allocation_id: u32,
        data: &[u8],
        offset: usize,
    ) -> Result<(), CrucibleError> {
        let buf = self.buffers.get_mut(&allocation_id).ok_or_else(|| {
            CrucibleError::InvalidArg(format!("unknown allocation_id {allocation_id}"))
        })?;
        let end = offset
            .checked_add(data.len())
            .ok_or_else(|| CrucibleError::InvalidArg("write offset overflow".to_string()))?;
        if end > buf.len() {
            return Err(CrucibleError::InvalidArg(format!(
                "write [{offset}, {end}) exceeds allocation {allocation_id} length {}",
                buf.len()
            )));
        }
        buf.as_bytes_mut()[offset..end].copy_from_slice(data);
        Ok(())
    }

    /// Read raw bytes back from a bound buffer after GPU execution.
    pub fn read_buffer(
        &self,
        allocation_id: u32,
        offset: usize,
        len: Option<usize>,
    ) -> Result<Vec<u8>, CrucibleError> {
        let buf = self.buffers.get(&allocation_id).ok_or_else(|| {
            CrucibleError::InvalidArg(format!("unknown allocation_id {allocation_id}"))
        })?;
        let slice = buf.as_bytes();
        let read_len = len.unwrap_or_else(|| slice.len().saturating_sub(offset));
        let end = offset
            .checked_add(read_len)
            .ok_or_else(|| CrucibleError::InvalidArg("read offset overflow".to_string()))?;
        if end > slice.len() {
            return Err(CrucibleError::InvalidArg(format!(
                "read [{offset}, {end}) exceeds allocation {allocation_id} length {}",
                slice.len()
            )));
        }
        Ok(slice[offset..end].to_vec())
    }

    /// Fill every scratch allocation with repeating little-endian `pattern_u32` (`0x7FC0_DEAD`).
    pub fn poison_scratch(&mut self, pattern_u32: u32) -> Vec<u32> {
        let pat = pattern_u32.to_le_bytes();
        let mut poisoned: Vec<u32> = self.scratch_ids.iter().copied().collect();
        poisoned.sort_unstable();
        for &aid in &poisoned {
            if let Some(buf) = self.buffers.get_mut(&aid) {
                let bytes = buf.as_bytes_mut();
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = pat[i & 3];
                }
            }
        }
        poisoned
    }

    /// Return the decoded `SerializedProgramBundle` JSON string if present in the ingot.
    pub fn program_bundle_json(&self) -> Option<&str> {
        self.program_bundle_json.as_deref()
    }

    fn ensure_cmd_bufs(&mut self, needed: usize) -> Result<(), CrucibleError> {
        let target = needed.clamp(1, 32);
        while self.cmd_bufs.len() < target {
            let idx = self.cmd_bufs.len();
            let cb = self
                .device
                .create_command_buffer(&format!("crucible.qualify.cb.{idx}"))?;
            self.cmd_bufs.push(cb);
        }
        Ok(())
    }

    fn build_program(&self, ops: &[ReplayOpSpec]) -> Result<Program, CrucibleError> {
        if ops.is_empty() {
            return Err(CrucibleError::InvalidArg(
                "replay program requires at least one op".to_string(),
            ));
        }
        let mut program = Program::with_capacity(ops.len(), ops.len() * 4);
        for op in ops {
            let barrier = parse_barrier_mode(&op.barrier_before)?;
            match op.op_type.trim().to_ascii_lowercase().as_str() {
                "compute_dispatch" | "dispatch" | "0" => {
                    let pso_idx = if let Some(idx) = op.pipeline_idx {
                        idx
                    } else if let Some(lbl) = op.pipeline_label.as_deref() {
                        *self.pipeline_by_label.get(lbl).ok_or_else(|| {
                            CrucibleError::Replay(format!(
                                "pipeline label `{lbl}` has not been loaded from archive"
                            ))
                        })?
                    } else {
                        return Err(CrucibleError::InvalidArg(
                            "compute_dispatch requires `pipeline_idx` or `pipeline_label`"
                                .to_string(),
                        ));
                    };
                    if (pso_idx as usize) >= self.pipelines.len() {
                        return Err(CrucibleError::InvalidArg(format!(
                            "pipeline_idx {pso_idx} out of bounds (loaded: {})",
                            self.pipelines.len()
                        )));
                    }
                    let mut args = Vec::with_capacity(op.bindings.len());
                    for b in &op.bindings {
                        let buf = self.buffers.get(&b.allocation_id).ok_or_else(|| {
                            CrucibleError::InvalidArg(format!(
                                "binding slot {} references unknown allocation_id {}",
                                b.slot, b.allocation_id
                            ))
                        })?;
                        if b.byte_offset >= buf.len() as u64 {
                            return Err(CrucibleError::InvalidArg(format!(
                                "binding byte_offset {} >= allocation {} size {}",
                                b.byte_offset,
                                b.allocation_id,
                                buf.len()
                            )));
                        }
                        args.push(ArgBinding::buffer(b.slot, buf, b.byte_offset));
                    }
                    program.push_dispatch(
                        pso_idx,
                        op.grid,
                        op.tg,
                        op.tg_mem_bytes,
                        barrier,
                        &args,
                    );
                }
                "buffer_copy" | "copy" | "1" => {
                    let src_id = op.src_allocation_id.ok_or_else(|| {
                        CrucibleError::InvalidArg("buffer_copy requires src_allocation_id".to_string())
                    })?;
                    let dst_id = op.dst_allocation_id.ok_or_else(|| {
                        CrucibleError::InvalidArg("buffer_copy requires dst_allocation_id".to_string())
                    })?;
                    let src = self.buffers.get(&src_id).ok_or_else(|| {
                        CrucibleError::InvalidArg(format!("unknown src_allocation_id {src_id}"))
                    })?;
                    let dst = self.buffers.get(&dst_id).ok_or_else(|| {
                        CrucibleError::InvalidArg(format!("unknown dst_allocation_id {dst_id}"))
                    })?;
                    program.push_buffer_copy(src, op.src_offset, dst, op.dst_offset, op.nbytes, barrier);
                }
                "buffer_fill" | "fill" | "2" => {
                    let dst_id = op.dst_allocation_id.ok_or_else(|| {
                        CrucibleError::InvalidArg("buffer_fill requires dst_allocation_id".to_string())
                    })?;
                    let dst = self.buffers.get(&dst_id).ok_or_else(|| {
                        CrucibleError::InvalidArg(format!("unknown dst_allocation_id {dst_id}"))
                    })?;
                    program.push_buffer_fill(dst, op.dst_offset, op.nbytes, op.fill_value, barrier);
                }
                other => {
                    return Err(CrucibleError::InvalidArg(format!(
                        "unknown replay op_type `{other}`"
                    )))
                }
            }
        }
        Ok(program)
    }

    /// Pre-rebase a named `Program` once onto live GPU addresses for zero-overhead replay & G8 timing.
    pub fn register_program(
        &mut self,
        name: &str,
        ops: &[ReplayOpSpec],
    ) -> Result<usize, CrucibleError> {
        if self.residency_dirty {
            self.rebuild_residency()?;
        }
        let prog = self.build_program(ops)?;
        let n = prog.len();
        self.registered_programs.insert(name.to_string(), prog);
        Ok(n)
    }

    fn execute_quench_program(
        &mut self,
        program: &Program,
        ops_per_cb_split: u32,
        timeout_ms: u64,
    ) -> Result<(u64, f64, f64), CrucibleError> {
        let n_cbs = if ops_per_cb_split == 0 {
            1
        } else {
            program.len().div_ceil(ops_per_cb_split as usize).clamp(1, 32)
        };
        self.ensure_cmd_bufs(n_cbs)?;

        // Previous fence_seq is guaranteed complete before resetting allocator.
        self.allocator.reset()?;
        let next_seq = self.fence_seq + 1;

        let err_slot: Mutex<Option<String>> = Mutex::new(None);
        extern "C" fn on_gpu_err(status: QuenchStatus, msg: *const c_char, ctx: *mut c_void) {
            let slot = unsafe { &*(ctx as *const Mutex<Option<String>>) };
            let detail = if msg.is_null() {
                format!("{status:?}")
            } else {
                unsafe { CStr::from_ptr(msg) }
                    .to_string_lossy()
                    .into_owned()
            };
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(format!("GPU commit error ({status:?}): {detail}"));
            }
        }

        let pso_refs: Vec<&Pipeline> = self.pipelines.iter().collect();
        let cb_refs: Vec<&CommandBuffer> = self.cmd_bufs.iter().take(n_cbs).collect();
        let t_enc = Instant::now();
        self.queue.submit_program(
            &self.allocator,
            &cb_refs,
            ops_per_cb_split,
            &pso_refs,
            program,
            Some((&self.counter_heap, 0, self.ts_buf.gpu_address())),
            Some((&self.shared_event, next_seq)),
            Some((
                on_gpu_err,
                (&err_slot as *const Mutex<Option<String>>) as *mut c_void,
            )),
        )?;
        let host_encode_us = t_enc.elapsed().as_secs_f64() * 1e6;

        self.shared_event.wait(next_seq, timeout_ms)?;
        self.fence_seq = next_seq;

        if let Ok(guard) = err_slot.lock() {
            if let Some(msg) = guard.as_ref() {
                return Err(CrucibleError::Replay(msg.clone()));
            }
        }

        let ts_ticks = self.counter_heap.resolve_cpu(0, 2)?;
        let delta = ts_ticks[1].saturating_sub(ts_ticks[0]);
        let gpu_elapsed_us = ticks_to_us(delta, self.timestamp_frequency_hz);
        Ok((next_seq, gpu_elapsed_us, host_encode_us))
    }

    /// Replay a sequence of symbolic Metal 4 ops on GPU, optionally poisoning scratch first.
    pub fn replay_program(
        &mut self,
        ops: &[ReplayOpSpec],
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
        ops_per_cb_split: u32,
    ) -> Result<ReplayStepReport, CrucibleError> {
        if self.residency_dirty {
            self.rebuild_residency()?;
        }

        let poisoned_allocations = if poison_scratch {
            self.poison_scratch(poison_pattern)
        } else {
            Vec::new()
        };

        let program = self.build_program(ops)?;
        let op_count = program.len();
        let (fence_value, gpu_elapsed_us, host_encode_us) =
            self.execute_quench_program(&program, ops_per_cb_split, timeout_ms)?;

        Ok(ReplayStepReport {
            fence_value,
            op_count,
            gpu_elapsed_us,
            host_encode_us,
            scratch_poisoned: poison_scratch,
            poisoned_allocations,
            zero_jit_archive: true,
        })
    }

    /// Execute a pre-registered `Program` for `warmup_iters` + `timed_iters` purely in Rust/C-ABI
    /// (zero Python overhead per iteration) and return median/p95 GPU and host-encode timings.
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_registered_program(
        &mut self,
        name: &str,
        ops_per_cb_split: u32,
        warmup_iters: u32,
        timed_iters: u32,
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
    ) -> Result<BenchmarkProgramReport, CrucibleError> {
        if timed_iters == 0 {
            return Err(CrucibleError::InvalidArg(
                "timed_iters must be > 0".to_string(),
            ));
        }
        if self.residency_dirty {
            self.rebuild_residency()?;
        }
        let program = self.registered_programs.remove(name).ok_or_else(|| {
            CrucibleError::InvalidArg(format!("unknown registered program `{name}`"))
        })?;
        let op_count = program.len();
        let cb_count = if ops_per_cb_split == 0 {
            1
        } else {
            op_count.div_ceil(ops_per_cb_split as usize).clamp(1, 32)
        };

        let run_result = (|| -> Result<(Vec<f64>, Vec<f64>), CrucibleError> {
            for _ in 0..warmup_iters {
                if poison_scratch {
                    self.poison_scratch(poison_pattern);
                }
                let _ = self.execute_quench_program(&program, ops_per_cb_split, timeout_ms)?;
            }
            let mut gpu_us = Vec::with_capacity(timed_iters as usize);
            let mut enc_us = Vec::with_capacity(timed_iters as usize);
            for _ in 0..timed_iters {
                if poison_scratch {
                    self.poison_scratch(poison_pattern);
                }
                let (_, g, e) =
                    self.execute_quench_program(&program, ops_per_cb_split, timeout_ms)?;
                gpu_us.push(g);
                enc_us.push(e);
            }
            Ok((gpu_us, enc_us))
        })();

        // Always restore the registered program even on error.
        self.registered_programs.insert(name.to_string(), program);
        let (mut gpu_us, mut enc_us) = run_result?;

        gpu_us.sort_by(|a, b| a.total_cmp(b));
        enc_us.sort_by(|a, b| a.total_cmp(b));
        let n = gpu_us.len();
        let med_idx = n / 2;
        let p95_idx = ((n as f64) * 0.95).ceil() as usize;
        let p95_idx = p95_idx.saturating_sub(1).min(n - 1);

        Ok(BenchmarkProgramReport {
            name: name.to_string(),
            op_count,
            ops_per_cb_split,
            cb_count,
            warmup_iters,
            timed_iters,
            gpu_median_us: gpu_us[med_idx],
            gpu_p95_us: gpu_us[p95_idx],
            gpu_min_us: gpu_us[0],
            host_encode_median_us: enc_us[med_idx],
            host_encode_p95_us: enc_us[p95_idx],
            host_encode_min_us: enc_us[0],
            residency_allocated_bytes: self.residency_allocated_bytes(),
            zero_jit_archive: true,
        })
    }

    pub fn buffer_ids(&self) -> Vec<u32> {
        self.buffers.keys().copied().collect()
    }

    pub fn scratch_ids(&self) -> Vec<u32> {
        let mut out: Vec<u32> = self.scratch_ids.iter().copied().collect();
        out.sort_unstable();
        out
    }

    pub fn pipeline_labels(&self) -> Vec<String> {
        let mut pairs: Vec<(u32, String)> = self
            .pipeline_by_label
            .iter()
            .map(|(k, &v)| (v, k.clone()))
            .collect();
        pairs.sort_by_key(|(idx, _)| *idx);
        pairs.into_iter().map(|(_, k)| k).collect()
    }

    pub fn residency_allocated_bytes(&self) -> u64 {
        self.residency_set
            .as_ref()
            .map(ResidencySet::allocated_bytes)
            .unwrap_or(0)
    }

    fn rebuild_residency(&mut self) -> Result<(), CrucibleError> {
        if let Some(old) = self.residency_set.take() {
            let _ = self.queue.remove_residency_set(&old);
        }
        let cap = (self.buffers.len() + 2).max(8) as u32;
        let set = self
            .device
            .create_residency_set(cap, "crucible.qualify.residency")?;
        let mut refs: Vec<&Buffer> = Vec::with_capacity(self.buffers.len() + 1);
        refs.push(&self.ts_buf);
        for buf in self.buffers.values() {
            refs.push(buf);
        }
        set.add_buffers(&refs)?;
        set.commit()?;
        self.queue.add_residency_set(&set)?;
        self.residency_set = Some(set);
        self.residency_dirty = false;
        Ok(())
    }
}

impl Drop for ReplaySession {
    fn drop(&mut self) {
        if let Some(set) = self.residency_set.take() {
            let _ = self.queue.remove_residency_set(&set);
        }
        if let Some(dir) = self.temp_archive_dir.take() {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

fn parse_barrier_mode(raw: &str) -> Result<BarrierMode, CrucibleError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "0" => Ok(BarrierMode::None),
        "exec_only" | "exec" | "1" => Ok(BarrierMode::ExecOnly),
        "device_flush" | "device" | "2" => Ok(BarrierMode::DeviceFlush),
        other => Err(CrucibleError::InvalidArg(format!(
            "unknown barrier_before `{other}` (expected none, exec_only, or device_flush)"
        ))),
    }
}
