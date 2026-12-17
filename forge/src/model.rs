//! `NativeModel`: Zero-JIT Metal 4 loader, 4-class `CoreStorage` allocator, dynamic
//! `STATE_ROWS` / `KV_PAGES` sizer, symbolic `(AllocationId, offset)` & `TensorDescId` relocator,
//! `TypedRelocation` patcher, queue-level `MTLResidencySet` owner, and zero-recapture sleep/wake.
//!
//! Strictly ZERO `QuenchCompiler` and ZERO shader source strings!

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::ptr;

use superalloy_flux::{align_up, PAGE_SIZE_BYTES};
use superalloy_ingot::proto::{
    Allocation, CoreParameterSpec, DynamicCapacityGroup, ExecutableKind, GraphContract,
    ProgramKind, RelocationKind, ServingContract, StorageClass, TensorDType, TensorDescriptor,
    ValueSource,
};
use superalloy_ingot::{
    materialize_allocation_into, AuthorizedCore, PreparedContract, VerifiedBlobCache, INGOT_ALIGNMENT,
};
use superalloy_quench::{
    Archive, ArgBinding, BarrierMode, Buffer, Device, DeviceInfo, Pipeline, Program, Queue,
    ResidencySet, Tensor, TensorDataType, TensorDesc,
};

use crate::error::ForgeError;
use crate::program_format::{
    SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp, PROGRAM_BUNDLE_VERSION,
};

/// Metal driver safety margin preserved when sizing dynamic `STATE_ROWS` and `KV_PAGES` (64 MiB).
pub const METAL_DRIVER_MARGIN_BYTES: u64 = 64 * 1024 * 1024;
/// Default minimum cached tokens required per active request slot (`PLAN.md §2`).
pub const DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE: u64 = 8_192;
/// Default M0.4 winning command-buffer split cadence (`direct_cb_split_250`).
pub const DEFAULT_OPS_PER_CB_SPLIT: u32 = 250;

/// Well-known allocation names for executor ABI 6 transport buffers.
pub const ALLOC_FRAME_INDEX: &str = "executor.frame_index";
pub const ALLOC_SUBMISSION_SEQUENCE: &str = "executor.submission_sequence";
pub const ALLOC_COMPLETION_RECORDS: &str = "executor.completion_records";

/// Load-time configuration for [`NativeModel::load`].
///
/// Every parameter comes from explicit CLI flags, config structs, or tests — zero env vars.
#[derive(Debug, Clone)]
pub struct ModelLoadConfig {
    pub device_ordinal: u32,
    pub deployment_id: Option<String>,
    pub rank: u32,
    pub cache_dir: PathBuf,
    pub reserve_bytes_override: Option<u64>,
    pub max_context_override: Option<u64>,
    /// Minimum cached tokens per active request (defaults to `8_192`; explicit test override allowed).
    pub min_cached_tokens_per_active: u64,
    /// Explicit override for `KV_PAGES` count (for deterministic bounded tests).
    pub kv_pages_override: Option<u32>,
    /// Explicit override for `STATE_ROWS` count (for deterministic bounded tests).
    pub state_rows_override: Option<u32>,
    /// Number of ops per command buffer split (`250` default from M0.4).
    pub ops_per_cb_split: u32,
    /// When true, `ProgramExecutor` fills all `ScratchArena` buffers with `0x7FC0_DEAD` before every step.
    pub poison_scratch: bool,
}

impl Default for ModelLoadConfig {
    fn default() -> Self {
        Self {
            device_ordinal: 0,
            deployment_id: None,
            rank: 0,
            cache_dir: std::env::temp_dir().join("superalloy_verified_cache"),
            reserve_bytes_override: None,
            max_context_override: None,
            min_cached_tokens_per_active: DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE,
            kv_pages_override: None,
            state_rows_override: None,
            ops_per_cb_split: DEFAULT_OPS_PER_CB_SPLIT,
            poison_scratch: false,
        }
    }
}

/// Live Metal 4 allocation backing one `Allocation` descriptor from the signed `ingot`.
pub struct LiveAllocation {
    pub id: u32,
    pub name: String,
    pub storage_class: StorageClass,
    pub dynamic_group: Option<DynamicCapacityGroup>,
    pub unit_bytes: u64,
    pub logical_bytes: u64,
    pub zero_copy_mmap: bool,
    pub buffer: Buffer,
}

/// Rebased, zero-allocation prepared serving program ready for direct replay on `MTL4CommandQueue`.
pub struct PreparedProgram {
    pub contract: GraphContract,
    pub kind: ProgramKind,
    pub quench_program: Program,
}

/// Resolved dynamic cache capacities sized once at `NativeModel::load`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DynamicCacheSizing {
    /// Total rows in `ContinuationPool` (row `0` = immutable zeroed null row,
    /// `1..=execution_rows` = live request slots, rest = snapshot rows).
    pub total_state_rows: u32,
    pub execution_state_rows: u32,
    pub first_snapshot_row: u32,
    pub snapshot_rows: u32,
    pub state_row_bytes: u64,
    /// Total logical `PageId`s across every `KV_PAGES` plane.
    pub total_kv_pages: u32,
    pub page_tokens: u64,
    pub page_bytes_total: u64,
    pub effective_max_context: u64,
}

/// Resolved ABI 6 transport buffer locations (`frame_index`, `submission_sequence`, `completion_records`).
#[derive(Debug, Clone, Copy)]
pub struct TransportLayout {
    pub frame_index_alloc: Option<(u32, u64)>,
    pub submission_seq_alloc: Option<(u32, u64)>,
    pub completion_records_alloc: Option<u32>,
    pub lane_capacity: usize,
    pub completion_token_capacity: usize,
}

/// Loaded, relocated, and resident Metal 4 model owned exclusively by the serving thread.
///
/// Zero `MTLBuffer`/`MTLHeap` allocations occur after [`NativeModel::load`] returns.
pub struct NativeModel {
    pub device: Device,
    pub device_info: DeviceInfo,
    pub queue: Queue,
    pub contract: PreparedContract,
    pub deployment_id: String,
    pub rank: u32,
    pub sizing: DynamicCacheSizing,
    pub transport: TransportLayout,
    pub config: ModelLoadConfig,
    /// Keep archive alive for the lifetime of loaded pipelines.
    _archive: Option<Archive>,
    pub pipelines: Vec<Pipeline>,
    pipeline_ptrs: Vec<*mut superalloy_quench::ffi::QuenchPipeline>,
    /// All live buffers indexed by `AllocationId`.
    allocations: HashMap<u32, LiveAllocation>,
    /// Deterministic allocation ID lists by class/group.
    scratch_alloc_ids: Vec<u32>,
    state_row_alloc_ids: Vec<u32>,
    kv_page_alloc_ids: Vec<u32>,
    /// Live `MTLTensor` handles indexed by `TensorDescriptor.id`.
    tensors: HashMap<u32, Tensor>,
    /// Queue-level residency set pinning all weights, state, KV planes, tensors, and pipelines.
    residency_set: ResidencySet,
    /// Rebased serving programs indexed by `GraphContract.name`.
    programs: Vec<PreparedProgram>,
    program_index_by_name: HashMap<String, usize>,
    /// Fallback executor-owned completion buffer if the core did not declare one in allocations.
    fallback_completion_buf: Option<Buffer>,
    /// Snapshot of `device.info().current_allocated_bytes` & `residency_set.allocated_bytes()`
    /// captured immediately after load completes (proves 0 B steady-state drift).
    pub post_load_residency_bytes: u64,
    pub post_load_device_allocated_bytes: u64,
    sleeping: bool,
}

// SAFETY: NativeModel is moved once onto the dedicated P-core model worker thread and owned
// exclusively there. All inner Metal handles are `Send`.
unsafe impl Send for NativeModel {}

impl NativeModel {
    /// Load, verify, allocate, tune, relocate, and make resident a signed `ingot` core.
    ///
    /// **Zero `QuenchCompiler` / Zero shader JIT:** opens the authenticated `.mtl4archive`
    /// materialized in `VerifiedBlobCache` via `Device::open_archive`.
    pub fn load(authorized: &AuthorizedCore, config: ModelLoadConfig) -> Result<Self, ForgeError> {
        // 1. Select deployment & rank and validate PreparedContract.
        let dep = match &config.deployment_id {
            Some(id) => authorized
                .deployments()
                .iter()
                .find(|d| d.deployment.deployment_id == *id)
                .ok_or_else(|| ForgeError::Contract(format!("deployment `{id}` not found")))?,
            None => authorized
                .deployments()
                .first()
                .ok_or_else(|| ForgeError::Contract("core contains zero deployments".to_string()))?,
        };
        let deployment_id = dep.deployment.deployment_id.clone();
        let rank_body = dep
            .ranks
            .iter()
            .find(|r| r.rank == config.rank)
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "rank {} not found in deployment `{deployment_id}`",
                    config.rank
                ))
            })?;
        let serving = dep
            .deployment
            .contract
            .clone()
            .ok_or_else(|| ForgeError::Contract("deployment missing ServingContract".to_string()))?;
        let prepared = PreparedContract::new(
            serving.clone(),
            rank_body.allocations.clone(),
            rank_body.initializers.clone(),
        );
        prepared.validate()?;

        // 2. Open Metal 4 device & command queue.
        let device = Device::open(config.device_ordinal)?;
        let device_info = device.info()?;
        if !device_info.supports_metal4 {
            return Err(ForgeError::Capacity(format!(
                "device `{}` does not support Metal 4",
                device_info.name
            )));
        }
        let queue = device.create_queue("superalloy.forge.queue")?;

        // 3. Materialize & open authenticated `.mtl4archive` (ZERO QuenchCompiler!).
        let blob_cache = VerifiedBlobCache::open(&config.cache_dir)?;
        let program_bundle = decode_program_bundle(authorized, rank_body)?;

        let mut archive_opt: Option<Archive> = None;
        let mut pipelines: Vec<Pipeline> = Vec::new();
        if let Some(bundle) = &program_bundle {
            if !bundle.pipelines.is_empty() {
                let archive_path =
                    blob_cache.materialize_verified_archive(authorized, &deployment_id, config.rank)?;
                let archive = device.open_archive(&archive_path)?;
                for spec in &bundle.pipelines {
                    let pso = archive.load_pipeline(
                        &spec.fn_name,
                        &spec.archive_label,
                        spec.req_threads_x,
                        spec.support_icb,
                    )?;
                    pipelines.push(pso);
                }
                archive_opt = Some(archive);
            }
        }
        let pipeline_ptrs: Vec<*mut superalloy_quench::ffi::QuenchPipeline> =
            pipelines.iter().map(Pipeline::raw_ptr).collect();

        // 4. Allocate fixed 4-class CoreStorage (PersistentWeights, RetainedStorage, ScratchArena;
        //    skip Transient).
        let mut allocations: HashMap<u32, LiveAllocation> = HashMap::new();
        let mut scratch_alloc_ids: Vec<u32> = Vec::new();
        let mut dynamic_specs: Vec<&Allocation> = Vec::new();
        let mut fixed_bytes: u64 = 0;

        for alloc in &rank_body.allocations {
            let class = StorageClass::try_from(alloc.storage_class).map_err(|_| {
                ForgeError::Contract(format!("unknown storage_class {}", alloc.storage_class))
            })?;
            if class == StorageClass::Transient {
                // Transient preparation pools are never resident during serving.
                continue;
            }
            if alloc.sizing.is_some() {
                dynamic_specs.push(alloc);
                continue;
            }
            let live = allocate_fixed_buffer(
                &device,
                alloc,
                class,
                &rank_body.initializers,
                authorized,
            )?;
            fixed_bytes = fixed_bytes.saturating_add(live.buffer.allocated_size());
            if class == StorageClass::ScratchArena {
                scratch_alloc_ids.push(alloc.id);
            }
            allocations.insert(alloc.id, live);
        }

        // 5. Compute dynamic STATE_ROWS & KV_PAGES sizing respecting reserve_bytes + 64 MiB margin
        //    and >= min_cached_tokens_per_active per active request.
        let sizing = compute_dynamic_sizing(
            &serving,
            &dynamic_specs,
            &device_info,
            fixed_bytes,
            &config,
        )?;

        // 6. Allocate dynamic STATE_ROWS (ContinuationPool, row 0 explicitly zeroed) & KV_PAGES planes.
        let mut state_row_alloc_ids: Vec<u32> = Vec::new();
        let mut kv_page_alloc_ids: Vec<u32> = Vec::new();

        for alloc in &dynamic_specs {
            let dyn_sizing = alloc.sizing.expect("checked is_some");
            let group = DynamicCapacityGroup::try_from(dyn_sizing.group).map_err(|_| {
                ForgeError::Contract(format!("unknown dynamic group {}", dyn_sizing.group))
            })?;
            let (count, is_state) = match group {
                DynamicCapacityGroup::StateRows => (u64::from(sizing.total_state_rows), true),
                DynamicCapacityGroup::KvPages => (u64::from(sizing.total_kv_pages), false),
                DynamicCapacityGroup::Unspecified => {
                    return Err(ForgeError::Contract(
                        "DynamicCapacityGroup::Unspecified".to_string(),
                    ));
                }
            };
            let logical_bytes = count
                .checked_mul(dyn_sizing.unit_bytes)
                .ok_or_else(|| ForgeError::Capacity("dynamic allocation byte overflow".to_string()))?;
            let alloc_len = align_up(logical_bytes.max(256) as usize, PAGE_SIZE_BYTES);
            let mut buffer = device.alloc_buffer(alloc_len)?;
            // Zero-initialize ContinuationPool (row 0 = immutable zeroed null row) & KV planes.
            buffer.as_bytes_mut().fill(0);

            if is_state {
                state_row_alloc_ids.push(alloc.id);
            } else {
                kv_page_alloc_ids.push(alloc.id);
            }
            allocations.insert(
                alloc.id,
                LiveAllocation {
                    id: alloc.id,
                    name: alloc.name.clone(),
                    storage_class: StorageClass::RetainedStorage,
                    dynamic_group: Some(group),
                    unit_bytes: dyn_sizing.unit_bytes,
                    logical_bytes,
                    zero_copy_mmap: false,
                    buffer,
                },
            );
        }

        // 7. Create all declared `MTLTensor` handles (single-plane & multi-plane UE8M0).
        let mut tensors: HashMap<u32, Tensor> = HashMap::new();
        for td in &serving.tensors {
            let tensor = build_live_tensor(&device, td, &allocations)?;
            tensors.insert(td.id, tensor);
        }

        // 8. Apply all TypedRelocation patches (`GpuAddress64` / `TensorResourceId64`) into live buffers.
        apply_typed_relocations(&rank_body.allocations, &mut allocations, &tensors)?;

        // 9. Resolve ABI 6 transport buffer locations & allocate fallback completion buffer if needed.
        let transport = resolve_transport_layout(&serving, &allocations);
        let fallback_completion_buf = if transport.completion_records_alloc.is_none() {
            let words = 2 * transport.lane_capacity * (16 + transport.completion_token_capacity);
            let byte_len = align_up(words * 8, 256);
            let mut buf = device.alloc_buffer(byte_len)?;
            buf.as_bytes_mut().fill(0);
            Some(buf)
        } else {
            None
        };

        // 10. Register EVERY buffer, tensor, and pipeline on a queue-level `MTLResidencySet`.
        let total_res_items =
            (allocations.len() + tensors.len() + pipelines.len() + 2) as u32;
        let residency_set =
            device.create_residency_set(total_res_items.max(16), "superalloy.forge.residency")?;
        {
            let mut buf_refs: Vec<&Buffer> = allocations.values().map(|a| &a.buffer).collect();
            if let Some(fb) = &fallback_completion_buf {
                buf_refs.push(fb);
            }
            if !buf_refs.is_empty() {
                residency_set.add_buffers(&buf_refs)?;
            }
            let tensor_refs: Vec<&Tensor> = tensors.values().collect();
            if !tensor_refs.is_empty() {
                residency_set.add_tensors(&tensor_refs)?;
            }
            let pso_refs: Vec<&Pipeline> = pipelines.iter().collect();
            if !pso_refs.is_empty() {
                residency_set.add_pipelines(&pso_refs)?;
            }
            residency_set.commit()?;
            residency_set.request_residency()?;
            queue.add_residency_set(&residency_set)?;
        }

        // 11. Rebase symbolic programs onto live GPU addresses / MTLResourceIDs.
        let serialized_by_name: HashMap<&str, &SerializedProgram> = program_bundle
            .as_ref()
            .map(|b| b.programs.iter().map(|p| (p.name.as_str(), p)).collect())
            .unwrap_or_default();

        // 12. Execute any `StartupTuningProgram`s once at load time and validate status == 0.
        if !serving.startup_tuning.is_empty() {
            let tune_alloc = device.create_allocator("superalloy.forge.startup_tune.alloc")?;
            let tune_cb = device.create_command_buffer("superalloy.forge.startup_tune.cb")?;
            let tune_ev = device.create_shared_event(0)?;
            let mut tune_seq = 0u64;

            for tp in &serving.startup_tuning {
                if let Some(sym_prog) = serialized_by_name.get(tp.name.as_str()) {
                    let live_prog = rebase_symbolic_program(sym_prog, &allocations, &tensors, pipelines.len())?;
                    tune_seq += 1;
                    queue.submit_program_raw(
                        &tune_alloc,
                        &[tune_cb.raw_ptr()],
                        config.ops_per_cb_split,
                        &pipeline_ptrs,
                        &live_prog,
                        None,
                        Some((&tune_ev, tune_seq)),
                        None,
                    )?;
                    tune_ev.wait(tune_seq, 30_000)?;
                    tune_alloc.reset()?;
                }
                // Validate int32[1] status == 0.
                let status_alloc = allocations.get(&tp.status_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "StartupTuning `{}` missing status allocation {}",
                        tp.name, tp.status_allocation_id
                    ))
                })?;
                let off = tp.status_offset as usize;
                let bytes = status_alloc.buffer.as_bytes();
                if off + 4 > bytes.len() {
                    return Err(ForgeError::Contract(format!(
                        "StartupTuning `{}` status offset {off} out of bounds",
                        tp.name
                    )));
                }
                let status = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
                if status != 0 {
                    return Err(ForgeError::Contract(format!(
                        "StartupTuning `{}` failed with non-zero status {status}",
                        tp.name
                    )));
                }
            }
        }

        // 13. Build the rebased serving Program catalog matching every `GraphContract`.
        let mut programs = Vec::with_capacity(serving.graphs.len());
        let mut program_index_by_name = HashMap::with_capacity(serving.graphs.len());
        for graph in &serving.graphs {
            let kind = ProgramKind::try_from(graph.kind).map_err(|_| {
                ForgeError::Contract(format!(
                    "graph `{}` has unknown ProgramKind {}",
                    graph.name, graph.kind
                ))
            })?;
            let quench_program = if let Some(sym_prog) = serialized_by_name.get(graph.name.as_str()) {
                rebase_symbolic_program(sym_prog, &allocations, &tensors, pipelines.len())?
            } else {
                // Rebase any graph-level symbolic arg bindings (validated contract metadata).
                validate_graph_arg_bindings(graph, &allocations, &tensors)?;
                Program::new()
            };
            let idx = programs.len();
            program_index_by_name.insert(graph.name.clone(), idx);
            programs.push(PreparedProgram {
                contract: graph.clone(),
                kind,
                quench_program,
            });
        }

        let post_load_residency_bytes = residency_set.allocated_bytes();
        let post_load_device_allocated_bytes = device.info()?.current_allocated_bytes;

        Ok(Self {
            device,
            device_info,
            queue,
            contract: prepared,
            deployment_id,
            rank: config.rank,
            sizing,
            transport,
            config,
            _archive: archive_opt,
            pipelines,
            pipeline_ptrs,
            allocations,
            scratch_alloc_ids,
            state_row_alloc_ids,
            kv_page_alloc_ids,
            tensors,
            residency_set,
            programs,
            program_index_by_name,
            fallback_completion_buf,
            post_load_residency_bytes,
            post_load_device_allocated_bytes,
            sleeping: false,
        })
    }

    pub fn contract(&self) -> &PreparedContract {
        &self.contract
    }

    pub fn serving_contract(&self) -> &ServingContract {
        &self.contract.serving
    }

    pub fn core_parameters(&self) -> &[CoreParameterSpec] {
        &self.contract.serving.core_parameters
    }

    pub fn programs(&self) -> &[PreparedProgram] {
        &self.programs
    }

    pub fn program_by_name(&self, name: &str) -> Option<&PreparedProgram> {
        self.program_index_by_name
            .get(name)
            .and_then(|&i| self.programs.get(i))
    }

    pub fn program_index(&self, name: &str) -> Option<usize> {
        self.program_index_by_name.get(name).copied()
    }

    pub fn pipeline_ptrs(&self) -> &[*mut superalloy_quench::ffi::QuenchPipeline] {
        &self.pipeline_ptrs
    }

    pub fn allocation(&self, id: u32) -> Option<&LiveAllocation> {
        self.allocations.get(&id)
    }

    pub fn allocation_mut(&mut self, id: u32) -> Option<&mut LiveAllocation> {
        self.allocations.get_mut(&id)
    }

    pub fn allocation_by_name(&self, name: &str) -> Option<&LiveAllocation> {
        self.allocations.values().find(|a| a.name == name)
    }

    pub fn allocation_by_name_mut(&mut self, name: &str) -> Option<&mut LiveAllocation> {
        self.allocations.values_mut().find(|a| a.name == name)
    }

    pub fn tensor(&self, id: u32) -> Option<&Tensor> {
        self.tensors.get(&id)
    }

    pub fn tensor_by_resource_id(&self, resource_id: u64) -> Option<&Tensor> {
        self.tensors.values().find(|t| t.resource_id() == resource_id)
    }

    pub fn scratch_alloc_ids(&self) -> &[u32] {
        &self.scratch_alloc_ids
    }

    pub fn state_row_alloc_ids(&self) -> &[u32] {
        &self.state_row_alloc_ids
    }

    pub fn kv_page_alloc_ids(&self) -> &[u32] {
        &self.kv_page_alloc_ids
    }

    pub fn residency_allocated_bytes(&self) -> u64 {
        self.residency_set.allocated_bytes()
    }

    pub fn is_sleeping(&self) -> bool {
        self.sleeping
    }

    /// Mutable access to the ABI 6 completion records buffer (`int64[2, C, 16 + T]`).
    pub fn completion_records_buffer(&self) -> &Buffer {
        if let Some(id) = self.transport.completion_records_alloc {
            &self.allocations[&id].buffer
        } else {
            self.fallback_completion_buf
                .as_ref()
                .expect("fallback completion buffer exists when not declared in allocations")
        }
    }

    pub fn completion_records_buffer_mut(&mut self) -> &mut Buffer {
        if let Some(id) = self.transport.completion_records_alloc {
            &mut self.allocations.get_mut(&id).unwrap().buffer
        } else {
            self.fallback_completion_buf
                .as_mut()
                .expect("fallback completion buffer exists when not declared in allocations")
        }
    }

    /// Fill every byte of every `ScratchArena` buffer with repeating `0x7FC0_DEAD` (`NaN` / poison)
    /// for Gate G4 qualification.
    pub fn poison_scratch_arenas(&mut self) {
        const PATTERN: [u8; 4] = 0x7FC0_DEADu32.to_le_bytes();
        for &id in &self.scratch_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                let bytes = alloc.buffer.as_bytes_mut();
                for chunk in bytes.chunks_mut(4) {
                    let n = chunk.len();
                    chunk.copy_from_slice(&PATTERN[..n]);
                }
            }
        }
    }

    /// Verify `ContinuationPool` row `0` (immutable zeroed null row) has not been mutated by any kernel.
    pub fn verify_null_state_row_zero(&self) -> Result<(), ForgeError> {
        let row_bytes = self.sizing.state_row_bytes as usize;
        for &id in &self.state_row_alloc_ids {
            if let Some(alloc) = self.allocations.get(&id) {
                let bytes = alloc.buffer.as_bytes();
                let check_len = row_bytes.min(bytes.len());
                if bytes[..check_len].iter().any(|&b| b != 0) {
                    return Err(ForgeError::Poisoned(format!(
                        "ContinuationPool null row 0 corrupted in allocation `{}` (id={id})",
                        alloc.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Zero-recapture sleep (`#905`): release GPU residency commitment without destroying
    /// weights, buffers, or prepared programs.
    pub fn sleep(&mut self) -> Result<(), ForgeError> {
        if !self.sleeping {
            self.residency_set.end_residency()?;
            self.sleeping = true;
        }
        Ok(())
    }

    /// Zero-recapture wake (`#905`): re-acquire residency commitment for the existing buffers
    /// and programs without recompiling or recapturing.
    pub fn wake(&mut self) -> Result<(), ForgeError> {
        if self.sleeping {
            self.residency_set.request_residency()?;
            self.sleeping = false;
        }
        Ok(())
    }

    /// Zero-recapture cache reset (`#935`): clear dynamic `KV_PAGES` and `ContinuationPool`
    /// state rows while preserving weights, null-row invariant, and all prepared programs.
    pub fn reset_cache(&mut self) {
        for &id in &self.state_row_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                alloc.buffer.as_bytes_mut().fill(0);
            }
        }
        for &id in &self.kv_page_alloc_ids {
            if let Some(alloc) = self.allocations.get_mut(&id) {
                alloc.buffer.as_bytes_mut().fill(0);
            }
        }
    }

    /// Copy one logical `PageId` out of all `KV_PAGES` planes into contiguous page bytes
    /// (for spilling an immutable checkpoint to `superalloy-temper` NVMe `DiskStore`).
    pub fn read_kv_page_bytes(&self, page_id: u32) -> Result<Vec<u8>, ForgeError> {
        let mut out = Vec::with_capacity(self.sizing.page_bytes_total as usize);
        for &id in &self.kv_page_alloc_ids {
            let alloc = &self.allocations[&id];
            let unit = alloc.unit_bytes as usize;
            let off = (page_id as usize)
                .checked_mul(unit)
                .ok_or_else(|| ForgeError::Capacity("kv page offset overflow".to_string()))?;
            let bytes = alloc.buffer.as_bytes();
            if off + unit > bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "kv page {page_id} out of bounds for plane `{}`",
                    alloc.name
                )));
            }
            out.extend_from_slice(&bytes[off..off + unit]);
        }
        Ok(out)
    }

    /// Write contiguous page bytes back into all `KV_PAGES` planes at `page_id`
    /// (on `superalloy-temper` NVMe restore).
    pub fn write_kv_page_bytes(&mut self, page_id: u32, page_bytes: &[u8]) -> Result<(), ForgeError> {
        let mut cursor = 0usize;
        for &id in &self.kv_page_alloc_ids {
            let alloc = self.allocations.get_mut(&id).unwrap();
            let unit = alloc.unit_bytes as usize;
            if cursor + unit > page_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "restored page bytes too short ({} < {})",
                    page_bytes.len(),
                    cursor + unit
                )));
            }
            let off = (page_id as usize) * unit;
            let dst = alloc.buffer.as_bytes_mut();
            if off + unit > dst.len() {
                return Err(ForgeError::Capacity(format!(
                    "kv page {page_id} out of bounds for plane `{}`",
                    alloc.name
                )));
            }
            dst[off..off + unit].copy_from_slice(&page_bytes[cursor..cursor + unit]);
            cursor += unit;
        }
        Ok(())
    }

    /// Read a `ContinuationPool` snapshot row (`row_idx >= 1`).
    pub fn read_state_row_bytes(&self, row_idx: u32) -> Result<Vec<u8>, ForgeError> {
        if row_idx == 0 {
            return Err(ForgeError::Contract(
                "cannot snapshot immutable null row 0".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(self.sizing.state_row_bytes as usize);
        for &id in &self.state_row_alloc_ids {
            let alloc = &self.allocations[&id];
            let unit = alloc.unit_bytes as usize;
            let off = (row_idx as usize) * unit;
            let bytes = alloc.buffer.as_bytes();
            if off + unit > bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "state row {row_idx} out of bounds for `{}`",
                    alloc.name
                )));
            }
            out.extend_from_slice(&bytes[off..off + unit]);
        }
        Ok(out)
    }

    /// Write a `ContinuationPool` snapshot row (`row_idx >= 1`; refuses row 0).
    pub fn write_state_row_bytes(&mut self, row_idx: u32, row_bytes: &[u8]) -> Result<(), ForgeError> {
        if row_idx == 0 {
            return Err(ForgeError::Contract(
                "cannot overwrite immutable null row 0".to_string(),
            ));
        }
        let mut cursor = 0usize;
        for &id in &self.state_row_alloc_ids {
            let alloc = self.allocations.get_mut(&id).unwrap();
            let unit = alloc.unit_bytes as usize;
            if cursor + unit > row_bytes.len() {
                return Err(ForgeError::Capacity(format!(
                    "restored state row too short ({} < {})",
                    row_bytes.len(),
                    cursor + unit
                )));
            }
            let off = (row_idx as usize) * unit;
            let dst = alloc.buffer.as_bytes_mut();
            if off + unit > dst.len() {
                return Err(ForgeError::Capacity(format!(
                    "state row {row_idx} out of bounds for `{}`",
                    alloc.name
                )));
            }
            dst[off..off + unit].copy_from_slice(&row_bytes[cursor..cursor + unit]);
            cursor += unit;
        }
        Ok(())
    }
}

fn decode_program_bundle(
    authorized: &AuthorizedCore,
    rank_body: &superalloy_ingot::proto::RankBody,
) -> Result<Option<SerializedProgramBundle>, ForgeError> {
    let prog_res = rank_body
        .resources
        .iter()
        .find(|r| ExecutableKind::try_from(r.kind) == Ok(ExecutableKind::Program));
    let Some(res) = prog_res else {
        return Ok(None);
    };
    let decoded = authorized.decode_executable(res)?;
    let bundle = SerializedProgramBundle::from_bytes(&decoded)?;
    if bundle.version != PROGRAM_BUNDLE_VERSION {
        return Err(ForgeError::Contract(format!(
            "unsupported SerializedProgramBundle version {} (expected {PROGRAM_BUNDLE_VERSION})",
            bundle.version
        )));
    }
    Ok(Some(bundle))
}

fn allocate_fixed_buffer(
    device: &Device,
    alloc: &Allocation,
    class: StorageClass,
    initializers: &[superalloy_ingot::proto::Initializer],
    authorized: &AuthorizedCore,
) -> Result<LiveAllocation, ForgeError> {
    let matching: Vec<&superalloy_ingot::proto::Initializer> = initializers
        .iter()
        .filter(|i| i.allocation_id == alloc.id)
        .collect();

    // Fast path for PersistentWeights with zero relocations and a single full-tensor 16 KiB-aligned
    // primary payload: zero-copy `mmap` + `wrap_mapped_region` (no duplicate RAM copy!).
    if class == StorageClass::PersistentWeights
        && alloc.relocations.is_empty()
        && matching.len() == 1
    {
        let init = matching[0];
        if init.destination_offset == 0 {
            if let Some(slice) = init.source.as_ref().and_then(|u| u.slice.as_ref()) {
                if slice.offset == 0 && slice.nbytes == alloc.nbytes {
                    if let Ok(pid) = <[u8; 32]>::try_from(slice.payload_id.as_slice()) {
                        if let Some(buf) =
                            try_zero_copy_mmap_payload(device, authorized, &pid, alloc.nbytes)?
                        {
                            return Ok(LiveAllocation {
                                id: alloc.id,
                                name: alloc.name.clone(),
                                storage_class: class,
                                dynamic_group: None,
                                unit_bytes: alloc.nbytes,
                                logical_bytes: alloc.nbytes,
                                zero_copy_mmap: true,
                                buffer: buf,
                            });
                        }
                    }
                }
            }
        }
    }

    // Standard initializer-authoritative path: stream directly into the Metal shared buffer
    // via F_NOCACHE pread without allocating an intermediate multi-GiB Vec<u8> copy.
    let alloc_len = align_up(
        alloc.nbytes.max(1) as usize,
        (alloc.alignment as usize).max(256),
    );
    let mut buffer = device.alloc_buffer(alloc_len)?;
    if matching.is_empty() {
        buffer.as_bytes_mut().fill(0);
    } else {
        materialize_allocation_into(
            alloc,
            initializers,
            authorized.container(),
            buffer.as_bytes_mut(),
        )?;
    }

    Ok(LiveAllocation {
        id: alloc.id,
        name: alloc.name.clone(),
        storage_class: class,
        dynamic_group: None,
        unit_bytes: alloc.nbytes,
        logical_bytes: alloc.nbytes,
        zero_copy_mmap: false,
        buffer,
    })
}

fn try_zero_copy_mmap_payload(
    device: &Device,
    authorized: &AuthorizedCore,
    payload_id: &[u8; 32],
    expected_len: u64,
) -> Result<Option<Buffer>, ForgeError> {
    let container = authorized.container();
    let loc = container
        .location_set()
        .locations
        .iter()
        .find(|l| l.payload_id.as_slice() == payload_id.as_slice());
    let Some(loc) = loc else {
        return Ok(None);
    };
    // Only zero-copy map tensors directly inside the primary safetensors when aligned to 16 KiB.
    if !loc.file.is_empty() {
        return Ok(None);
    }
    let (mapped, logical_len) = container.primary().mmap_tensor_readonly(&loc.tensor)?;
    if logical_len as u64 != expected_len || (mapped.as_ptr() as usize) % INGOT_ALIGNMENT != 0 {
        // Release page cache cleanly if we decline the mapping.
        let _ = mapped.release_page_cache();
        return Ok(None);
    }
    let buf = device.wrap_mapped_region(mapped)?;
    Ok(Some(buf))
}

fn compute_dynamic_sizing(
    serving: &ServingContract,
    dynamic_specs: &[&Allocation],
    device_info: &DeviceInfo,
    fixed_bytes: u64,
    config: &ModelLoadConfig,
) -> Result<DynamicCacheSizing, ForgeError> {
    let continuation = serving
        .continuation
        .as_ref()
        .ok_or_else(|| ForgeError::Contract("missing ContinuationLayout".to_string()))?;
    let max_active = serving.max_active;
    let state_rows_per_req = continuation.state_rows_per_request.max(1);
    let execution_state_rows = (max_active * state_rows_per_req) as u32;
    let first_snapshot_row = 1 + execution_state_rows;

    let mut state_row_bytes: u64 = 0;
    let mut state_row_max: u64 = u64::MAX;
    let mut page_bytes_total: u64 = 0;
    let mut kv_pages_max: u64 = u64::MAX;

    for alloc in dynamic_specs {
        let dyn_s = alloc.sizing.expect("dynamic_specs only contains Some(sizing)");
        match DynamicCapacityGroup::try_from(dyn_s.group) {
            Ok(DynamicCapacityGroup::StateRows) => {
                state_row_bytes = state_row_bytes.saturating_add(dyn_s.unit_bytes);
                if dyn_s.maximum > 0 {
                    state_row_max = state_row_max.min(dyn_s.maximum);
                }
            }
            Ok(DynamicCapacityGroup::KvPages) => {
                page_bytes_total = page_bytes_total.saturating_add(dyn_s.unit_bytes);
                if dyn_s.maximum > 0 {
                    kv_pages_max = kv_pages_max.min(dyn_s.maximum);
                }
            }
            _ => {}
        }
    }
    if state_row_bytes == 0 {
        state_row_bytes = continuation.row_bytes;
    }

    let reserve_bytes = config
        .reserve_bytes_override
        .or(serving.reserve_bytes)
        .unwrap_or(0);
    let working_set = device_info.recommended_max_working_set_bytes;
    let available = working_set
        .saturating_sub(fixed_bytes)
        .saturating_sub(reserve_bytes)
        .saturating_sub(METAL_DRIVER_MARGIN_BYTES);

    // Minimum required state rows: row 0 (null) + execution rows + at least max_active snapshot rows.
    let min_state_rows = (1 + execution_state_rows + max_active as u32).max(2);
    let default_state_rows = (min_state_rows * 4)
        .min(state_row_max.min(u64::from(u32::MAX)) as u32)
        .max(min_state_rows);
    let total_state_rows = config.state_rows_override.unwrap_or(default_state_rows);
    if total_state_rows < 2 || total_state_rows <= execution_state_rows {
        return Err(ForgeError::Capacity(format!(
            "STATE_ROWS capacity {total_state_rows} must exceed null + {execution_state_rows} execution rows"
        )));
    }
    let state_bytes_needed = u64::from(total_state_rows).saturating_mul(state_row_bytes);

    let kv_budget = available.saturating_sub(state_bytes_needed);
    let effective_max_context = config
        .max_context_override
        .unwrap_or(serving.max_sequence_tokens)
        .min(serving.max_sequence_tokens);

    let total_kv_pages = if let Some(explicit_pages) = config.kv_pages_override {
        explicit_pages
    } else if page_bytes_total == 0 {
        0
    } else {
        let budget_pages = kv_budget / page_bytes_total;
        let capped = budget_pages.min(kv_pages_max).min(u64::from(u32::MAX));
        capped as u32
    };

    // Enforce >= min_cached_tokens_per_active tokens per active request (8,192 default).
    if page_bytes_total > 0 {
        let min_required_tokens = max_active.saturating_mul(config.min_cached_tokens_per_active);
        let actual_cached_tokens = u64::from(total_kv_pages).saturating_mul(serving.page_tokens);
        if actual_cached_tokens < min_required_tokens {
            return Err(ForgeError::Capacity(format!(
                "KV_PAGES budget yields {actual_cached_tokens} cached tokens ({total_kv_pages} pages x {} tok/page), below required {} tokens ({} active x {} tok/active)",
                serving.page_tokens,
                min_required_tokens,
                max_active,
                config.min_cached_tokens_per_active
            )));
        }
    }

    let snapshot_rows = total_state_rows - first_snapshot_row;

    Ok(DynamicCacheSizing {
        total_state_rows,
        execution_state_rows,
        first_snapshot_row,
        snapshot_rows,
        state_row_bytes,
        total_kv_pages,
        page_tokens: serving.page_tokens,
        page_bytes_total,
        effective_max_context,
    })
}

fn map_tensor_dtype(dtype: TensorDType) -> Result<TensorDataType, ForgeError> {
    match dtype {
        TensorDType::Bf16 => Ok(TensorDataType::BFloat16),
        TensorDType::Fp16 => Ok(TensorDataType::Float16),
        TensorDType::Fp32 => Ok(TensorDataType::Float32),
        TensorDType::Fp8E4m3 => Ok(TensorDataType::MetalFp8E4M3),
        TensorDType::Fp4E2m1 => Ok(TensorDataType::MetalFp4E2M1),
        TensorDType::Int8 => Ok(TensorDataType::Int8),
        TensorDType::Int4 => Ok(TensorDataType::Int4),
        TensorDType::Int2 => Ok(TensorDataType::Int2),
        TensorDType::Ue8m0 => Ok(TensorDataType::MetalFp8UE8M0),
        TensorDType::Int32 => Ok(TensorDataType::Int32),
        TensorDType::Uint32 => Ok(TensorDataType::UInt32),
        TensorDType::Int64 | TensorDType::Unspecified => Err(ForgeError::Contract(format!(
            "TensorDType {dtype:?} is not supported as an MTLTensor"
        ))),
    }
}

fn build_live_tensor(
    device: &Device,
    td: &TensorDescriptor,
    allocations: &HashMap<u32, LiveAllocation>,
) -> Result<Tensor, ForgeError> {
    let dtype = TensorDType::try_from(td.dtype)
        .map_err(|_| ForgeError::Contract(format!("unknown TensorDType {}", td.dtype)))?;
    let q_dtype = map_tensor_dtype(dtype)?;
    let data_alloc = allocations.get(&td.data_allocation_id).ok_or_else(|| {
        ForgeError::Contract(format!(
            "tensor `{}` references unknown data allocation {}",
            td.name, td.data_allocation_id
        ))
    })?;
    let dims: Vec<i64> = td.dimensions.iter().map(|&d| d as i64).collect();
    let strides: Vec<i64> = td.strides.iter().map(|&s| s as i64).collect();
    let scales_plane = match &td.scale_plane {
        Some(sp) => {
            let scale_alloc = allocations.get(&sp.scale_allocation_id).ok_or_else(|| {
                ForgeError::Contract(format!(
                    "tensor `{}` references unknown scale allocation {}",
                    td.name, sp.scale_allocation_id
                ))
            })?;
            Some((&scale_alloc.buffer, sp.scale_byte_offset))
        }
        None => None,
    };

    let tensor = device.create_tensor(&TensorDesc {
        data_type: q_dtype,
        dimensions: &dims,
        strides: &strides,
        data_buffer: &data_alloc.buffer,
        data_offset: td.data_byte_offset,
        scales_plane,
    })?;
    Ok(tensor)
}

fn apply_typed_relocations(
    alloc_descs: &[Allocation],
    allocations: &mut HashMap<u32, LiveAllocation>,
    tensors: &HashMap<u32, Tensor>,
) -> Result<(), ForgeError> {
    // Snapshot live GPU addresses first so self- or cross-buffer relocations borrow cleanly.
    let gpu_addrs: HashMap<u32, u64> = allocations
        .iter()
        .map(|(&id, a)| (id, a.buffer.gpu_address()))
        .collect();

    for desc in alloc_descs {
        if desc.relocations.is_empty() {
            continue;
        }
        let target_live = allocations.get_mut(&desc.id).ok_or_else(|| {
            ForgeError::Contract(format!(
                "relocation owner allocation {} (`{}`) not allocated",
                desc.id, desc.name
            ))
        })?;
        let bytes = target_live.buffer.as_bytes_mut();
        for reloc in &desc.relocations {
            let kind = RelocationKind::try_from(reloc.kind).map_err(|_| {
                ForgeError::Contract(format!("unknown RelocationKind {}", reloc.kind))
            })?;
            let value: u64 = match kind {
                RelocationKind::GpuAddress64 => {
                    let base = gpu_addrs.get(&reloc.target_allocation_id).ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "relocation targets missing allocation {}",
                            reloc.target_allocation_id
                        ))
                    })?;
                    base.checked_add(reloc.target_offset).ok_or_else(|| {
                        ForgeError::Contract("relocation GPU address overflow".to_string())
                    })?
                }
                RelocationKind::TensorResourceId64 => {
                    let tensor = tensors.get(&reloc.target_allocation_id).ok_or_else(|| {
                        ForgeError::Contract(format!(
                            "relocation targets missing tensor {}",
                            reloc.target_allocation_id
                        ))
                    })?;
                    tensor.resource_id()
                }
                RelocationKind::Unspecified => {
                    return Err(ForgeError::Contract(
                        "RelocationKind::Unspecified".to_string(),
                    ));
                }
            };
            let off = reloc.offset as usize;
            if off + 8 > bytes.len() {
                return Err(ForgeError::Contract(format!(
                    "relocation offset {off} exceeds buffer length {}",
                    bytes.len()
                )));
            }
            bytes[off..off + 8].copy_from_slice(&value.to_le_bytes());
        }
    }
    Ok(())
}

fn barrier_from_u16(raw: u16) -> Result<BarrierMode, ForgeError> {
    match raw {
        0 => Ok(BarrierMode::None),
        1 => Ok(BarrierMode::ExecOnly),
        2 => Ok(BarrierMode::DeviceFlush),
        other => Err(ForgeError::Contract(format!(
            "invalid BarrierMode {other}"
        ))),
    }
}

fn rebase_symbolic_program(
    sym: &SerializedProgram,
    allocations: &HashMap<u32, LiveAllocation>,
    tensors: &HashMap<u32, Tensor>,
    pipeline_count: usize,
) -> Result<Program, ForgeError> {
    let mut prog = Program::with_capacity(sym.ops.len(), sym.ops.len() * 4);
    for op in &sym.ops {
        match op {
            SymbolicOp::ComputeDispatch {
                pipeline_idx,
                grid,
                tg,
                tg_mem_bytes,
                barrier_before,
                bindings,
            } => {
                if (*pipeline_idx as usize) >= pipeline_count {
                    return Err(ForgeError::Contract(format!(
                        "program `{}` dispatch references pipeline_idx {pipeline_idx} >= {pipeline_count}",
                        sym.name
                    )));
                }
                let mut resolved_args = Vec::with_capacity(bindings.len());
                let mut used_slots = HashSet::with_capacity(bindings.len());
                for b in bindings {
                    match *b {
                        SymbolicArg::BufferOffset {
                            slot,
                            allocation_id,
                            byte_offset,
                        } => {
                            if slot > 30 {
                                return Err(ForgeError::Contract(format!(
                                    "program `{}` arg slot {slot} exceeds Metal 31-slot cap",
                                    sym.name
                                )));
                            }
                            used_slots.insert(slot);
                            let live = allocations.get(&allocation_id).ok_or_else(|| {
                                ForgeError::Contract(format!(
                                    "program `{}` references unknown allocation {allocation_id}",
                                    sym.name
                                ))
                            })?;
                            if byte_offset > live.buffer.len() as u64 {
                                return Err(ForgeError::Contract(format!(
                                    "program `{}` byte_offset {byte_offset} exceeds allocation `{}` len {}",
                                    sym.name,
                                    live.name,
                                    live.buffer.len()
                                )));
                            }
                            resolved_args.push(ArgBinding::buffer(slot, &live.buffer, byte_offset));
                        }
                        SymbolicArg::TensorDesc {
                            slot,
                            tensor_desc_id,
                        } => {
                            if slot > 30 {
                                return Err(ForgeError::Contract(format!(
                                    "program `{}` arg slot {slot} exceeds Metal 31-slot cap",
                                    sym.name
                                )));
                            }
                            used_slots.insert(slot);
                            let tensor = tensors.get(&tensor_desc_id).ok_or_else(|| {
                                ForgeError::Contract(format!(
                                    "program `{}` references unknown TensorDesc {tensor_desc_id}",
                                    sym.name
                                ))
                            })?;
                            resolved_args.push(ArgBinding::tensor(slot, tensor));
                        }
                    }
                }
                prog.push_dispatch(
                    *pipeline_idx,
                    *grid,
                    *tg,
                    *tg_mem_bytes,
                    barrier_from_u16(*barrier_before)?,
                    &resolved_args,
                );
            }
            SymbolicOp::BufferCopy {
                src_allocation_id,
                src_offset,
                dst_allocation_id,
                dst_offset,
                size,
                barrier_before,
            } => {
                let src = allocations.get(src_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` copy src allocation {src_allocation_id} missing",
                        sym.name
                    ))
                })?;
                let dst = allocations.get(dst_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` copy dst allocation {dst_allocation_id} missing",
                        sym.name
                    ))
                })?;
                prog.push_buffer_copy(
                    &src.buffer,
                    *src_offset,
                    &dst.buffer,
                    *dst_offset,
                    *size,
                    barrier_from_u16(*barrier_before)?,
                );
            }
            SymbolicOp::BufferFill {
                dst_allocation_id,
                dst_offset,
                size,
                byte_value,
                barrier_before,
            } => {
                let dst = allocations.get(dst_allocation_id).ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "program `{}` fill dst allocation {dst_allocation_id} missing",
                        sym.name
                    ))
                })?;
                prog.push_buffer_fill(
                    &dst.buffer,
                    *dst_offset,
                    *size,
                    *byte_value,
                    barrier_from_u16(*barrier_before)?,
                );
            }
        }
    }
    Ok(prog)
}

fn validate_graph_arg_bindings(
    graph: &GraphContract,
    allocations: &HashMap<u32, LiveAllocation>,
    tensors: &HashMap<u32, Tensor>,
) -> Result<(), ForgeError> {
    use superalloy_ingot::proto::ArgBindingTarget;
    for binding in &graph.arg_bindings {
        match binding.target {
            Some(ArgBindingTarget::BufferOffset(ao)) => {
                if !allocations.contains_key(&ao.allocation_id) {
                    return Err(ForgeError::Contract(format!(
                        "graph `{}` arg binding references missing allocation {}",
                        graph.name, ao.allocation_id
                    )));
                }
            }
            Some(ArgBindingTarget::TensorDescId(tid)) => {
                if !tensors.contains_key(&tid) {
                    return Err(ForgeError::Contract(format!(
                        "graph `{}` arg binding references missing tensor {tid}",
                        graph.name
                    )));
                }
            }
            None => {}
        }
    }
    Ok(())
}

fn resolve_transport_layout(
    serving: &ServingContract,
    allocations: &HashMap<u32, LiveAllocation>,
) -> TransportLayout {
    let mut frame_index_alloc: Option<(u32, u64)> = None;
    let mut submission_seq_alloc: Option<(u32, u64)> = None;

    for g in &serving.graphs {
        for inp in &g.inputs {
            match ValueSource::try_from(inp.source) {
                Ok(ValueSource::FrameIndex) if frame_index_alloc.is_none() => {
                    frame_index_alloc = Some((inp.allocation_id, inp.byte_offset));
                }
                Ok(ValueSource::SubmissionSequence) if submission_seq_alloc.is_none() => {
                    submission_seq_alloc = Some((inp.allocation_id, inp.byte_offset));
                }
                _ => {}
            }
        }
    }

    if frame_index_alloc.is_none() {
        if let Some(a) = allocations.values().find(|a| a.name == ALLOC_FRAME_INDEX) {
            frame_index_alloc = Some((a.id, 0));
        }
    }
    if submission_seq_alloc.is_none() {
        if let Some(a) = allocations
            .values()
            .find(|a| a.name == ALLOC_SUBMISSION_SEQUENCE)
        {
            submission_seq_alloc = Some((a.id, 0));
        }
    }
    let completion_records_alloc = allocations
        .values()
        .find(|a| a.name == ALLOC_COMPLETION_RECORDS || a.name == "completion_records")
        .map(|a| a.id);

    let lane_capacity = (serving.max_active as usize).next_power_of_two();
    let completion_token_capacity =
        superalloy_ingot::resolve_completion_token_capacity(serving.completion_token_capacity)
            as usize;

    TransportLayout {
        frame_index_alloc,
        submission_seq_alloc,
        completion_records_alloc,
        lane_capacity,
        completion_token_capacity,
    }
}

/// Write a little-endian scalar into a live allocation at `byte_offset`.
pub fn write_allocation_bytes(
    model: &mut NativeModel,
    allocation_id: u32,
    byte_offset: u64,
    src: &[u8],
) -> Result<(), ForgeError> {
    let alloc = model.allocation_mut(allocation_id).ok_or_else(|| {
        ForgeError::Contract(format!("allocation {allocation_id} not found"))
    })?;
    let off = byte_offset as usize;
    let dst = alloc.buffer.as_bytes_mut();
    if off + src.len() > dst.len() {
        return Err(ForgeError::Contract(format!(
            "write [{off}, {}) exceeds allocation `{}` length {}",
            off + src.len(),
            alloc.name,
            dst.len()
        )));
    }
    // SAFETY: bounds checked above; shared UMA buffer is CPU-writable.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().add(off), src.len());
    }
    Ok(())
}
