//! Structural `PreparedContract` validator enforcing all three independent version domains,
//! mandatory `VisionCapacity`, `CompletionTokenCapacity` (0 -> 8), 256-byte continuation
//! alignment, 128-byte blockwise tensor strides, disjoint initializer spans, embedding-table
//! index bounds, and startup-tuning isolation.

use std::collections::{HashMap, HashSet};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;

use crate::error::IngotError;
use crate::proto::{
    Allocation, ArgBindingTarget, CacheGeometry, ContinuationLayout, CoreParameterSpec,
    DefaultSamplingParameters, DynamicCapacityGroup, FrontendContract, GraphContract,
    ImageLayoutKind, ImagePreprocessorKind, Initializer, InputIndexing, ProgramKind,
    ReasoningParserKind, RelocationKind, SamplingFloatRange, SamplingIntRange, ServingContract,
    SpeculativeContract, StateAccessKind, StorageClass, TensorDType, TensorDescriptor,
    ToolParserKind, ValueSource, VisionCapacity, VocabContract,
};

pub const MIN_MODEL_CONTRACT_VERSION: u32 = 1;
pub const MAX_MODEL_CONTRACT_VERSION: u32 = 3;
pub const SUPPORTED_PAYLOAD_FORMAT_VERSION: u32 = 2;
pub const DEFAULT_COMPLETION_TOKEN_CAPACITY: u32 = 8;
pub const STATE_ALIGNMENT_BYTES: u64 = 256;
pub const METAL_ARG_TABLE_MAX_SLOT: u32 = 30;
pub const TENSOR_STRIDE_ALIGN_BYTES: u64 = 128;

/// Clamped numeric request sampling parameters derived from `DefaultSamplingParameters`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedSamplingRequest {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

/// A validated serving contract paired with its rank allocations and initializers.
#[derive(Debug, Clone)]
pub struct PreparedContract {
    pub serving: ServingContract,
    pub allocations: Vec<Allocation>,
    pub initializers: Vec<Initializer>,
}

impl PreparedContract {
    pub fn new(
        serving: ServingContract,
        allocations: Vec<Allocation>,
        initializers: Vec<Initializer>,
    ) -> Self {
        Self {
            serving,
            allocations,
            initializers,
        }
    }

    /// Construct and validate a [`PreparedContract`] from a [`ServingContract`], rank
    /// allocations, and initializers.
    pub fn from_serving_contract(
        serving: ServingContract,
        allocations: Vec<Allocation>,
        initializers: Vec<Initializer>,
    ) -> Result<Self, IngotError> {
        let contract = Self::new(serving, allocations, initializers);
        contract.validate()?;
        Ok(contract)
    }

    /// Resolve `completion_token_capacity`: absent or `0` resolves to `8`.
    pub fn resolved_completion_token_capacity(&self) -> u32 {
        resolve_completion_token_capacity(self.serving.completion_token_capacity)
    }

    /// Validate all structural invariants of the prepared contract, allocations, and initializers.
    pub fn validate(&self) -> Result<(), IngotError> {
        let s = &self.serving;

        // 1. Independent version domains:
        //    - execution_abi is strictly descriptive and NEVER gates loading.
        //    - model_contract_version must be in 1..=3.
        //    - payload_format_version must be 2.
        if !(MIN_MODEL_CONTRACT_VERSION..=MAX_MODEL_CONTRACT_VERSION)
            .contains(&s.model_contract_version)
        {
            return Err(IngotError::ContractValidation(format!(
                "unsupported model_contract_version {} (supported: {}..={})",
                s.model_contract_version, MIN_MODEL_CONTRACT_VERSION, MAX_MODEL_CONTRACT_VERSION
            )));
        }
        if s.payload_format_version != SUPPORTED_PAYLOAD_FORMAT_VERSION {
            return Err(IngotError::ContractValidation(format!(
                "unsupported payload_format_version {} (supported: {})",
                s.payload_format_version, SUPPORTED_PAYLOAD_FORMAT_VERSION
            )));
        }
        if s.model_id.is_empty() {
            return Err(IngotError::ContractValidation(
                "model_id must be non-empty".to_string(),
            ));
        }
        if s.identity.is_empty() {
            return Err(IngotError::ContractValidation(
                "identity must be non-empty".to_string(),
            ));
        }
        if s.max_active == 0 {
            return Err(IngotError::ContractValidation(
                "max_active must be > 0".to_string(),
            ));
        }
        if s.max_sequence_tokens == 0 {
            return Err(IngotError::ContractValidation(
                "max_sequence_tokens must be > 0".to_string(),
            ));
        }
        if !matches!(s.page_tokens, 16 | 32 | 64 | 128 | 256) {
            return Err(IngotError::ContractValidation(format!(
                "invalid page_tokens {} (must be one of 16, 32, 64, 128, 256)",
                s.page_tokens
            )));
        }

        // 2. Vocab contract.
        let vocab = s.vocab.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing required VocabContract".to_string())
        })?;
        validate_vocab(vocab)?;

        // 3. Sampling defaults and optional clamp ranges.
        let sampling = s.sampling_defaults.as_ref().ok_or_else(|| {
            IngotError::ContractValidation(
                "missing required DefaultSamplingParameters".to_string(),
            )
        })?;
        validate_sampling_defaults(sampling)?;

        // 4. Mandatory non-null VisionCapacity (text-only encodes explicit all-zeros).
        let vision = s.vision.as_ref().ok_or_else(|| {
            IngotError::ContractValidation(
                "invalid type: null, expected struct VisionCapacity".to_string(),
            )
        })?;
        validate_vision_capacity(vision)?;

        // 5. Frontend contract & 4 independent typed enum selectors (0 = Unspecified rejected).
        if let Some(frontend) = s.frontend.as_ref() {
            validate_frontend_contract(frontend, vision.is_vision_enabled())?;
        } else if vision.is_vision_enabled() {
            return Err(IngotError::ContractValidation(
                "vision-enabled core requires FrontendContract with image_preprocessor and image_layout"
                    .to_string(),
            ));
        }

        // 6. CacheGeometry & ContinuationLayout consistency.
        let cache_geo = s.cache_geometry.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing required CacheGeometry".to_string())
        })?;
        validate_cache_geometry(cache_geo, s.page_tokens)?;

        let continuation = s.continuation.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing required ContinuationLayout".to_string())
        })?;
        validate_continuation_layout(continuation, cache_geo.row_bytes)?;

        // 7. Allocations (4 storage classes + 2 dynamic groups + unique IDs/names).
        let mut alloc_by_id: HashMap<u32, &Allocation> = HashMap::new();
        let mut alloc_names: HashSet<&str> = HashSet::new();
        let mut state_row_allocs: HashSet<u32> = HashSet::new();
        let mut kv_page_allocs: HashSet<u32> = HashSet::new();

        for alloc in &self.allocations {
            if alloc.name.is_empty() {
                return Err(IngotError::ContractValidation(format!(
                    "allocation id {} has empty name",
                    alloc.id
                )));
            }
            if !alloc_names.insert(alloc.name.as_str()) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate allocation name `{}`",
                    alloc.name
                )));
            }
            if alloc_by_id.insert(alloc.id, alloc).is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate allocation id {}",
                    alloc.id
                )));
            }
            let storage_class = StorageClass::try_from(alloc.storage_class).map_err(|_| {
                IngotError::ContractValidation(format!(
                    "allocation `{}` has unknown storage_class {}",
                    alloc.name, alloc.storage_class
                ))
            })?;
            if storage_class == StorageClass::Unspecified {
                return Err(IngotError::ContractValidation(format!(
                    "allocation `{}` cannot use StorageClass::Unspecified",
                    alloc.name
                )));
            }
            if alloc.alignment == 0 || !alloc.alignment.is_power_of_two() {
                return Err(IngotError::ContractValidation(format!(
                    "allocation `{}` alignment {} must be a power of two",
                    alloc.name, alloc.alignment
                )));
            }
            if let Some(sizing) = alloc.sizing {
                let group = DynamicCapacityGroup::try_from(sizing.group).map_err(|_| {
                    IngotError::ContractValidation(format!(
                        "allocation `{}` has unknown dynamic sizing group {}",
                        alloc.name, sizing.group
                    ))
                })?;
                if group == DynamicCapacityGroup::Unspecified {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` cannot use DynamicCapacityGroup::Unspecified",
                        alloc.name
                    )));
                }
                if sizing.unit_bytes == 0 {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` dynamic sizing unit_bytes must be > 0",
                        alloc.name
                    )));
                }
                match group {
                    DynamicCapacityGroup::StateRows => {
                        state_row_allocs.insert(alloc.id);
                    }
                    DynamicCapacityGroup::KvPages => {
                        kv_page_allocs.insert(alloc.id);
                    }
                    DynamicCapacityGroup::Unspecified => unreachable!(),
                }
            } else if alloc.nbytes == 0 {
                return Err(IngotError::ContractValidation(format!(
                    "static allocation `{}` must have nbytes > 0",
                    alloc.name
                )));
            }
        }

        // Validate TypedRelocations now that all allocation IDs are known.
        for alloc in &self.allocations {
            for reloc in &alloc.relocations {
                let kind = RelocationKind::try_from(reloc.kind).map_err(|_| {
                    IngotError::ContractValidation(format!(
                        "allocation `{}` has unknown relocation kind {}",
                        alloc.name, reloc.kind
                    ))
                })?;
                if kind == RelocationKind::Unspecified {
                    return Err(IngotError::ContractValidation(format!(
                        "allocation `{}` has RelocationKind::Unspecified",
                        alloc.name
                    )));
                }
                let patch_end = reloc.offset.checked_add(8).ok_or_else(|| {
                    IngotError::ContractValidation("relocation offset overflow".to_string())
                })?;
                if alloc.sizing.is_none() && patch_end > alloc.nbytes {
                    return Err(IngotError::ContractValidation(format!(
                        "relocation at offset {} exceeds allocation `{}` size {}",
                        reloc.offset, alloc.name, alloc.nbytes
                    )));
                }
                let target = alloc_by_id.get(&reloc.target_allocation_id).ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "relocation in `{}` targets unknown allocation id {}",
                        alloc.name, reloc.target_allocation_id
                    ))
                })?;
                if target.sizing.is_none() && reloc.target_offset > target.nbytes {
                    return Err(IngotError::ContractValidation(format!(
                        "relocation target offset {} exceeds allocation `{}` size {}",
                        reloc.target_offset, target.name, target.nbytes
                    )));
                }
            }
        }

        // 8. Validate initializer spans: valid allocation, non-dynamic, in-bounds, disjoint.
        let mut init_spans_by_alloc: HashMap<u32, Vec<(u64, u64)>> = HashMap::new();
        for init in &self.initializers {
            let alloc = alloc_by_id.get(&init.allocation_id).ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "initializer references unknown allocation id {}",
                    init.allocation_id
                ))
            })?;
            if alloc.sizing.is_some() {
                return Err(IngotError::ContractValidation(format!(
                    "runtime-sized dynamic allocation `{}` cannot carry static initializers",
                    alloc.name
                )));
            }
            let src = init
                .source
                .as_ref()
                .and_then(|u| u.slice.as_ref())
                .ok_or_else(|| {
                    IngotError::ContractValidation(format!(
                        "initializer for allocation `{}` missing source PayloadSlice",
                        alloc.name
                    ))
                })?;
            let end = init
                .destination_offset
                .checked_add(src.nbytes)
                .ok_or_else(|| {
                    IngotError::ContractValidation("initializer destination overflow".to_string())
                })?;
            if end > alloc.nbytes {
                return Err(IngotError::ContractValidation(format!(
                    "initializer span [{}, {}) exceeds allocation `{}` length {}",
                    init.destination_offset, end, alloc.name, alloc.nbytes
                )));
            }
            init_spans_by_alloc
                .entry(init.allocation_id)
                .or_default()
                .push((init.destination_offset, end));
        }
        for (alloc_id, mut spans) in init_spans_by_alloc {
            spans.sort_unstable_by_key(|&(start, end)| (start, end));
            for w in spans.windows(2) {
                let (s0, e0) = w[0];
                let (s1, _e1) = w[1];
                if s1 < e0 {
                    let name = alloc_by_id[&alloc_id].name.as_str();
                    return Err(IngotError::ContractValidation(format!(
                        "overlapping initializer spans in allocation `{name}`: [{s0}, {e0}) overlaps with start {s1}"
                    )));
                }
            }
        }

        // 9. Validate TensorDescriptors (unique IDs, valid allocations, 128 B stride & scale law).
        let mut tensor_ids: HashSet<u32> = HashSet::new();
        for td in &s.tensors {
            if !tensor_ids.insert(td.id) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate TensorDescriptor id {}",
                    td.id
                )));
            }
            validate_tensor_descriptor(td, &alloc_by_id)?;
        }

        // 9b. Validate declared CoreParameterSpecs (unique non-empty names, finite ordered bounds,
        //     unique parameter_index).
        let core_param_indices = validate_core_parameters(&s.core_parameters)?;

        // 9c. Validate optional SpeculativeContract (tag 23).
        if let Some(spec) = s.speculative.as_ref() {
            validate_speculative_contract(
                spec,
                self.resolved_completion_token_capacity(),
                vocab.vocabulary,
            )?;
        }

        // 10. Validate graphs & collect request input/state allocation IDs for startup-tuning isolation.
        let mut graph_names: HashSet<&str> = HashSet::new();
        let mut request_input_or_state_allocs: HashSet<u32> = HashSet::new();
        request_input_or_state_allocs.extend(state_row_allocs.iter().copied());
        request_input_or_state_allocs.extend(kv_page_allocs.iter().copied());

        let embedding_catalog_len = s.embedding_tables.len();
        let mut tuning_names: HashSet<&str> = HashSet::new();
        for tp in &s.startup_tuning {
            if tp.name.is_empty() {
                return Err(IngotError::ContractValidation(
                    "StartupTuningProgram name must be non-empty".to_string(),
                ));
            }
            if !tuning_names.insert(tp.name.as_str()) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate StartupTuningProgram name `{}`",
                    tp.name
                )));
            }
        }

        let resolved_t = self.resolved_completion_token_capacity() as u64;
        for graph in &s.graphs {
            if graph.name.is_empty() {
                return Err(IngotError::ContractValidation(
                    "graph name must be non-empty".to_string(),
                ));
            }
            if !graph_names.insert(graph.name.as_str()) {
                return Err(IngotError::ContractValidation(format!(
                    "duplicate graph name `{}`",
                    graph.name
                )));
            }
            validate_graph_contract(
                graph,
                embedding_catalog_len,
                resolved_t,
                &alloc_by_id,
                &tensor_ids,
                &tuning_names,
                &core_param_indices,
            )?;
            for inp in &graph.inputs {
                request_input_or_state_allocs.insert(inp.allocation_id);
            }
            for st in &graph.state {
                request_input_or_state_allocs.insert(st.allocation_id);
            }
        }

        // 11. Validate StartupTuning programs do not overlap request inputs or state buffers.
        for tp in &s.startup_tuning {
            if !alloc_by_id.contains_key(&tp.status_allocation_id) {
                return Err(IngotError::ContractValidation(format!(
                    "StartupTuningProgram `{}` status_allocation_id {} does not exist",
                    tp.name, tp.status_allocation_id
                )));
            }
            if request_input_or_state_allocs.contains(&tp.status_allocation_id) {
                return Err(IngotError::ContractValidation(format!(
                    "StartupTuningProgram `{}` status buffer allocation {} overlaps request inputs or state",
                    tp.name, tp.status_allocation_id
                )));
            }
            for &out_id in &tp.output_allocations {
                if !alloc_by_id.contains_key(&out_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "StartupTuningProgram `{}` output allocation {} does not exist",
                        tp.name, out_id
                    )));
                }
                if request_input_or_state_allocs.contains(&out_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "StartupTuningProgram `{}` output allocation {} overlaps request inputs or state",
                        tp.name, out_id
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Resolve `completion_token_capacity`: absent or `0` resolves to `8`.
#[inline]
pub const fn resolve_completion_token_capacity(raw: u32) -> u32 {
    if raw == 0 {
        DEFAULT_COMPLETION_TOKEN_CAPACITY
    } else {
        raw
    }
}

/// Compute the deterministic 16-byte BLAKE2b-128 geometry fingerprint over
/// `(page_tokens, ordered planes [(name, unit_bytes)], row_plane_name, row_bytes)`.
pub fn cache_geometry_fingerprint(geo: &CacheGeometry) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 output size is valid");
    hasher.update(b"superalloy-cache-geometry-v1");
    hasher.update(&geo.page_tokens.to_le_bytes());
    let mut ordered_planes: Vec<(&str, u64)> = geo
        .planes
        .iter()
        .map(|p| (p.name.as_str(), p.unit_bytes))
        .collect();
    ordered_planes.sort_unstable_by(|a, b| a.0.cmp(b.0));
    hasher.update(&(ordered_planes.len() as u64).to_le_bytes());
    for (name, unit_bytes) in ordered_planes {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&unit_bytes.to_le_bytes());
    }
    hasher.update(&(geo.row_plane_name.len() as u64).to_le_bytes());
    hasher.update(geo.row_plane_name.as_bytes());
    hasher.update(&geo.row_bytes.to_le_bytes());

    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

impl CacheGeometry {
    pub fn geometry_fingerprint(&self) -> [u8; 16] {
        cache_geometry_fingerprint(self)
    }
}

fn validate_vocab(v: &VocabContract) -> Result<(), IngotError> {
    if v.vocabulary == 0 {
        return Err(IngotError::ContractValidation(
            "VocabContract.vocabulary must be > 0".to_string(),
        ));
    }
    if v.input_vocabulary == 0 {
        return Err(IngotError::ContractValidation(
            "VocabContract.input_vocabulary must be > 0".to_string(),
        ));
    }
    for &tok in &v.eos_token_ids {
        if u64::from(tok) >= v.vocabulary {
            return Err(IngotError::ContractValidation(format!(
                "eos_token_id {tok} out of vocabulary bounds {}",
                v.vocabulary
            )));
        }
    }
    for &tok in &v.rejected_tokens {
        if u64::from(tok) >= v.vocabulary {
            return Err(IngotError::ContractValidation(format!(
                "rejected_token {tok} out of vocabulary bounds {}",
                v.vocabulary
            )));
        }
    }
    Ok(())
}

pub fn validate_sampling_defaults(p: &DefaultSamplingParameters) -> Result<(), IngotError> {
    if !p.temperature.is_finite() || p.temperature <= 0.0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.temperature ({}) must be finite and > 0.0",
            p.temperature
        )));
    }
    if p.top_k < 0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.top_k ({}) must be >= 0",
            p.top_k
        )));
    }
    if !p.top_p.is_finite() || !(p.top_p > 0.0 && p.top_p <= 1.0) {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.top_p ({}) must be in (0.0, 1.0]",
            p.top_p
        )));
    }
    if !p.min_p.is_finite() || !(0.0..=1.0).contains(&p.min_p) {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.min_p ({}) must be in [0.0, 1.0]",
            p.min_p
        )));
    }
    if !p.repetition_penalty.is_finite() || p.repetition_penalty <= 0.0 {
        return Err(IngotError::ContractValidation(format!(
            "DefaultSamplingParameters.repetition_penalty ({}) must be > 0.0",
            p.repetition_penalty
        )));
    }
    if !p.presence_penalty.is_finite() {
        return Err(IngotError::ContractValidation(
            "DefaultSamplingParameters.presence_penalty must be finite".to_string(),
        ));
    }
    if !p.frequency_penalty.is_finite() {
        return Err(IngotError::ContractValidation(
            "DefaultSamplingParameters.frequency_penalty must be finite".to_string(),
        ));
    }

    if let Some(ranges) = p.ranges {
        if let Some(r) = ranges.temperature {
            validate_float_range("temperature", r, p.temperature, |v| v > 0.0)?;
        }
        if let Some(r) = ranges.top_k {
            validate_int_range("top_k", r, p.top_k, |v| v >= 0)?;
        }
        if let Some(r) = ranges.top_p {
            validate_float_range("top_p", r, p.top_p, |v| v > 0.0 && v <= 1.0)?;
        }
        if let Some(r) = ranges.min_p {
            validate_float_range("min_p", r, p.min_p, |v| (0.0..=1.0).contains(&v))?;
        }
        if let Some(r) = ranges.repetition_penalty {
            validate_float_range("repetition_penalty", r, p.repetition_penalty, |v| v > 0.0)?;
        }
        if let Some(r) = ranges.presence_penalty {
            validate_float_range("presence_penalty", r, p.presence_penalty, f32::is_finite)?;
        }
        if let Some(r) = ranges.frequency_penalty {
            validate_float_range("frequency_penalty", r, p.frequency_penalty, f32::is_finite)?;
        }
    }
    Ok(())
}

fn validate_float_range(
    name: &str,
    range: SamplingFloatRange,
    default_val: f32,
    valid: impl Fn(f32) -> bool,
) -> Result<(), IngotError> {
    let min = range.min.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing min bound"))
    })?;
    let max = range.max.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing max bound"))
    })?;
    if !min.is_finite() || !max.is_finite() || !valid(min) || !valid(max) {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` [{min}, {max}] contains invalid endpoint"
        )));
    }
    if min > max {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` has min {min} > max {max}"
        )));
    }
    if default_val < min || default_val > max {
        return Err(IngotError::ContractValidation(format!(
            "default `{name}` ({default_val}) falls outside declared range [{min}, {max}]"
        )));
    }
    Ok(())
}

fn validate_int_range(
    name: &str,
    range: SamplingIntRange,
    default_val: i32,
    valid: impl Fn(i32) -> bool,
) -> Result<(), IngotError> {
    let min = range.min.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing min bound"))
    })?;
    let max = range.max.ok_or_else(|| {
        IngotError::ContractValidation(format!("sampling range `{name}` missing max bound"))
    })?;
    if !valid(min) || !valid(max) || min > max {
        return Err(IngotError::ContractValidation(format!(
            "sampling range `{name}` [{min}, {max}] is invalid"
        )));
    }
    if default_val < min || default_val > max {
        return Err(IngotError::ContractValidation(format!(
            "default `{name}` ({default_val}) falls outside declared range [{min}, {max}]"
        )));
    }
    Ok(())
}

impl DefaultSamplingParameters {
    /// Clamp optional caller-provided sampling values into declared ranges.
    /// Omitted ranges fix parameters at their declared defaults.
    pub fn resolve_request(
        &self,
        temperature: Option<f32>,
        top_k: Option<i32>,
        top_p: Option<f32>,
        min_p: Option<f32>,
        repetition_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        frequency_penalty: Option<f32>,
    ) -> ResolvedSamplingRequest {
        let clamp_f = |req: Option<f32>, def: f32, range: Option<SamplingFloatRange>| -> f32 {
            match (req, range) {
                (Some(v), Some(SamplingFloatRange { min: Some(lo), max: Some(hi) })) => {
                    v.clamp(lo, hi)
                }
                _ => def,
            }
        };
        let clamp_i = |req: Option<i32>, def: i32, range: Option<SamplingIntRange>| -> i32 {
            match (req, range) {
                (Some(v), Some(SamplingIntRange { min: Some(lo), max: Some(hi) })) => {
                    v.clamp(lo, hi)
                }
                _ => def,
            }
        };
        let r = self.ranges;
        ResolvedSamplingRequest {
            temperature: clamp_f(temperature, self.temperature, r.and_then(|x| x.temperature)),
            top_k: clamp_i(top_k, self.top_k, r.and_then(|x| x.top_k)),
            top_p: clamp_f(top_p, self.top_p, r.and_then(|x| x.top_p)),
            min_p: clamp_f(min_p, self.min_p, r.and_then(|x| x.min_p)),
            repetition_penalty: clamp_f(
                repetition_penalty,
                self.repetition_penalty,
                r.and_then(|x| x.repetition_penalty),
            ),
            presence_penalty: clamp_f(
                presence_penalty,
                self.presence_penalty,
                r.and_then(|x| x.presence_penalty),
            ),
            frequency_penalty: clamp_f(
                frequency_penalty,
                self.frequency_penalty,
                r.and_then(|x| x.frequency_penalty),
            ),
        }
    }
}

pub fn validate_vision_capacity(v: &VisionCapacity) -> Result<(), IngotError> {
    if v.max_images == 0 {
        if v.feature_slots != 0
            || v.features_per_request != 0
            || v.patches_per_feature != 0
            || !v.patch_capacities.is_empty()
        {
            return Err(IngotError::ContractValidation(
                "text-only VisionCapacity must encode all zeros with empty patch_capacities"
                    .to_string(),
            ));
        }
        return Ok(());
    }
    if v.patches_per_feature == 0 {
        return Err(IngotError::ContractValidation(
            "VisionCapacity.patches_per_feature must be > 0 when max_images > 0".to_string(),
        ));
    }
    if v.patch_capacities.is_empty() {
        return Err(IngotError::ContractValidation(
            "VisionCapacity.patch_capacities must be non-empty when max_images > 0".to_string(),
        ));
    }
    let mut prev = 0u64;
    for &cap in &v.patch_capacities {
        if cap == 0 || cap % v.patches_per_feature != 0 {
            return Err(IngotError::ContractValidation(format!(
                "VisionCapacity patch_capacity {cap} must be a positive multiple of patches_per_feature ({})",
                v.patches_per_feature
            )));
        }
        if cap <= prev {
            return Err(IngotError::ContractValidation(
                "VisionCapacity.patch_capacities must be strictly sorted ascending".to_string(),
            ));
        }
        prev = cap;
    }
    Ok(())
}

pub fn validate_frontend_contract(
    f: &FrontendContract,
    vision_enabled: bool,
) -> Result<(), IngotError> {
    if let Some(tools) = &f.tools {
        let kind = ToolParserKind::try_from(tools.kind).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ToolParserKind {}", tools.kind))
        })?;
        if kind == ToolParserKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ToolParserKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    }
    if let Some(reasoning) = &f.reasoning {
        let kind = ReasoningParserKind::try_from(reasoning.kind).map_err(|_| {
            IngotError::ContractValidation(format!(
                "unknown ReasoningParserKind {}",
                reasoning.kind
            ))
        })?;
        if kind == ReasoningParserKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ReasoningParserKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    }
    if let Some(raw_prep) = f.image_preprocessor {
        let kind = ImagePreprocessorKind::try_from(raw_prep).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ImagePreprocessorKind {raw_prep}"))
        })?;
        if kind == ImagePreprocessorKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ImagePreprocessorKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    } else if vision_enabled {
        return Err(IngotError::ContractValidation(
            "vision-enabled core must declare image_preprocessor".to_string(),
        ));
    }
    if let Some(raw_layout) = f.image_layout {
        let kind = ImageLayoutKind::try_from(raw_layout).map_err(|_| {
            IngotError::ContractValidation(format!("unknown ImageLayoutKind {raw_layout}"))
        })?;
        if kind == ImageLayoutKind::Unspecified {
            return Err(IngotError::ContractValidation(
                "ImageLayoutKind::Unspecified (0) is rejected".to_string(),
            ));
        }
    } else if vision_enabled {
        return Err(IngotError::ContractValidation(
            "vision-enabled core must declare image_layout".to_string(),
        ));
    }
    Ok(())
}

fn validate_cache_geometry(geo: &CacheGeometry, expected_page_tokens: u64) -> Result<(), IngotError> {
    if geo.page_tokens != expected_page_tokens {
        return Err(IngotError::ContractValidation(format!(
            "CacheGeometry.page_tokens ({}) does not match ServingContract.page_tokens ({expected_page_tokens})",
            geo.page_tokens
        )));
    }
    if geo.planes.is_empty() {
        return Err(IngotError::ContractValidation(
            "CacheGeometry.planes must be non-empty".to_string(),
        ));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    for plane in &geo.planes {
        if plane.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "CacheGeometry page plane name must be non-empty".to_string(),
            ));
        }
        if !seen.insert(plane.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CacheGeometry plane name `{}`",
                plane.name
            )));
        }
        if plane.unit_bytes == 0 {
            return Err(IngotError::ContractValidation(format!(
                "CacheGeometry plane `{}` unit_bytes must be > 0",
                plane.name
            )));
        }
    }
    if geo.row_plane_name.is_empty() {
        return Err(IngotError::ContractValidation(
            "CacheGeometry.row_plane_name must be non-empty".to_string(),
        ));
    }
    if geo.row_bytes == 0 || geo.row_bytes % STATE_ALIGNMENT_BYTES != 0 {
        return Err(IngotError::ContractValidation(format!(
            "CacheGeometry.row_bytes ({}) must be a positive multiple of {STATE_ALIGNMENT_BYTES}",
            geo.row_bytes
        )));
    }
    Ok(())
}

fn validate_continuation_layout(
    layout: &ContinuationLayout,
    expected_row_bytes: u64,
) -> Result<(), IngotError> {
    if layout.state_rows_per_request == 0 {
        return Err(IngotError::ContractValidation(
            "ContinuationLayout.state_rows_per_request must be >= 1".to_string(),
        ));
    }
    if layout.row_bytes == 0 || layout.row_bytes % STATE_ALIGNMENT_BYTES != 0 {
        return Err(IngotError::ContractValidation(format!(
            "ContinuationLayout.row_bytes ({}) must be a positive multiple of {STATE_ALIGNMENT_BYTES}",
            layout.row_bytes
        )));
    }
    if layout.row_bytes != expected_row_bytes {
        return Err(IngotError::ContractValidation(format!(
            "ContinuationLayout.row_bytes ({}) != CacheGeometry.row_bytes ({expected_row_bytes})",
            layout.row_bytes
        )));
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut spans: Vec<(u64, u64, &str)> = Vec::with_capacity(layout.regions.len());
    for reg in &layout.regions {
        if reg.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "StateRegion.name must be non-empty".to_string(),
            ));
        }
        if !seen.insert(reg.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate StateRegion name `{}`",
                reg.name
            )));
        }
        if reg.offset_bytes % STATE_ALIGNMENT_BYTES != 0 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` offset {} is not {STATE_ALIGNMENT_BYTES}-byte aligned",
                reg.name, reg.offset_bytes
            )));
        }
        if reg.size_bytes == 0 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` size_bytes must be > 0",
                reg.name
            )));
        }
        let end = reg
            .offset_bytes
            .checked_add(reg.size_bytes)
            .ok_or_else(|| {
                IngotError::ContractValidation("StateRegion offset + size overflow".to_string())
            })?;
        if end > layout.row_bytes {
            return Err(IngotError::ContractValidation(format!(
                "StateRegion `{}` end {end} exceeds row_bytes {}",
                reg.name, layout.row_bytes
            )));
        }
        spans.push((reg.offset_bytes, end, reg.name.as_str()));
    }
    spans.sort_unstable_by_key(|&(s, e, _)| (s, e));
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(IngotError::ContractValidation(format!(
                "StateRegions `{}` [{}, {}) and `{}` [{}, {}) overlap",
                w[0].2, w[0].0, w[0].1, w[1].2, w[1].0, w[1].1
            )));
        }
    }
    Ok(())
}

fn validate_tensor_descriptor(
    td: &TensorDescriptor,
    allocs: &HashMap<u32, &Allocation>,
) -> Result<(), IngotError> {
    if td.name.is_empty() {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor id {} has empty name",
            td.id
        )));
    }
    let dtype = TensorDType::try_from(td.dtype).map_err(|_| {
        IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` has unknown dtype {}",
            td.name, td.dtype
        ))
    })?;
    if dtype == TensorDType::Unspecified {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` cannot use TensorDType::Unspecified",
            td.name
        )));
    }
    if td.rank == 0 || td.dimensions.len() != td.rank as usize || td.strides.len() != td.rank as usize
    {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` rank/dimensions/strides length mismatch",
            td.name
        )));
    }
    if !allocs.contains_key(&td.data_allocation_id) {
        return Err(IngotError::ContractValidation(format!(
            "TensorDescriptor `{}` references unknown data_allocation_id {}",
            td.name, td.data_allocation_id
        )));
    }

    // Verify silicon-verified 128-byte outer stride & coupled UE8M0 scale-stride law for
    // sub-byte / 1-byte blockwise tensors.
    if let Some(scale) = td.scale_plane {
        if !allocs.contains_key(&scale.scale_allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "TensorDescriptor `{}` references unknown scale_allocation_id {}",
                td.name, scale.scale_allocation_id
            )));
        }
        if td.data_byte_offset % TENSOR_STRIDE_ALIGN_BYTES != 0
            || scale.scale_byte_offset % TENSOR_STRIDE_ALIGN_BYTES != 0
        {
            return Err(IngotError::ContractValidation(format!(
                "blockwise TensorDescriptor `{}` data/scale byte offsets must be {TENSOR_STRIDE_ALIGN_BYTES}-byte aligned",
                td.name
            )));
        }
        if scale.block_size == 0 {
            return Err(IngotError::ContractValidation(format!(
                "TensorDescriptor `{}` scale block_size must be > 0",
                td.name
            )));
        }
        if td.rank >= 2 {
            let k = td.dimensions[0];
            let s_elems = td.strides[1];
            if k % 32 != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` K={k} must be a multiple of 32",
                    td.name
                )));
            }
            let min_stride_elems = match dtype {
                TensorDType::Fp4E2m1 | TensorDType::Int4 => 256u64,
                TensorDType::Fp8E4m3 | TensorDType::Int8 => 128u64,
                TensorDType::Int2 => 512u64,
                _ => 1u64,
            };
            if s_elems < k || s_elems % min_stride_elems != 0 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` strides[1]={s_elems} must be >= K ({k}) and a multiple of {min_stride_elems} elements (128 B)",
                    td.name
                )));
            }
            if scale.block_size == 32 && scale.scale_row_stride_bytes != s_elems / 32 {
                return Err(IngotError::ContractValidation(format!(
                    "blockwise TensorDescriptor `{}` scale_row_stride_bytes ({}) must equal strides[1]/32 ({})",
                    td.name,
                    scale.scale_row_stride_bytes,
                    s_elems / 32
                )));
            }
        }
    }
    Ok(())
}

/// Validate declared [`CoreParameterSpec`] entries: unique non-empty names, finite
/// `min_value <= default_value <= max_value`, and unique `parameter_index`.
///
/// Returns the set of declared `parameter_index` values for `ValueSource::CoreParameter` checks.
pub fn validate_core_parameters(params: &[CoreParameterSpec]) -> Result<HashSet<u32>, IngotError> {
    let mut names: HashSet<&str> = HashSet::with_capacity(params.len());
    let mut indices: HashSet<u32> = HashSet::with_capacity(params.len());
    for spec in params {
        if spec.name.is_empty() {
            return Err(IngotError::ContractValidation(
                "CoreParameterSpec.name must be non-empty".to_string(),
            ));
        }
        if !names.insert(spec.name.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CoreParameterSpec name `{}`",
                spec.name
            )));
        }
        if !spec.min_value.is_finite()
            || !spec.default_value.is_finite()
            || !spec.max_value.is_finite()
        {
            return Err(IngotError::ContractValidation(format!(
                "CoreParameterSpec `{}` min_value/default_value/max_value must be finite",
                spec.name
            )));
        }
        if spec.min_value > spec.default_value || spec.default_value > spec.max_value {
            return Err(IngotError::ContractValidation(format!(
                "CoreParameterSpec `{}` must satisfy min_value ({}) <= default_value ({}) <= max_value ({})",
                spec.name, spec.min_value, spec.default_value, spec.max_value
            )));
        }
        if !indices.insert(spec.parameter_index) {
            return Err(IngotError::ContractValidation(format!(
                "duplicate CoreParameterSpec parameter_index {}",
                spec.parameter_index
            )));
        }
    }
    Ok(indices)
}

/// Validate [`SpeculativeContract`] (tag 23 on `ServingContract`):
/// - `method` must be in `{"", "none", "mtp", "dflash2"}`.
/// - `ple_storage` must be in `{"", "none", "uma", "ssd"}`.
/// - When `method` is enabled (`!= ""` and `!= "none"`):
///   - `draft_tokens` must be in `1..=resolved_completion_token_capacity`.
///   - When `ring_entries > 0`, `ring_entries >= draft_tokens + 2`.
/// - When `valid_vocabulary > 0`, `valid_vocabulary <= vocabulary`.
pub fn validate_speculative_contract(
    spec: &SpeculativeContract,
    resolved_completion_tokens: u32,
    vocabulary: u64,
) -> Result<(), IngotError> {
    if !matches!(spec.method.as_str(), "" | "none" | "mtp" | "dflash2") {
        return Err(IngotError::ContractValidation(format!(
            "invalid SpeculativeContract.method `{}` (expected one of \"\", \"none\", \"mtp\", \"dflash2\")",
            spec.method
        )));
    }
    if !matches!(spec.ple_storage.as_str(), "" | "none" | "uma" | "ssd") {
        return Err(IngotError::ContractValidation(format!(
            "invalid SpeculativeContract.ple_storage `{}` (expected one of \"\", \"none\", \"uma\", \"ssd\")",
            spec.ple_storage
        )));
    }
    if spec.is_enabled() {
        if spec.draft_tokens < 1 || spec.draft_tokens > resolved_completion_tokens {
            return Err(IngotError::ContractValidation(format!(
                "SpeculativeContract.draft_tokens ({}) must be in 1..={resolved_completion_tokens} when method is `{}`",
                spec.draft_tokens, spec.method
            )));
        }
        if spec.ring_entries > 0 {
            let min_ring = spec.draft_tokens.saturating_add(2);
            if spec.ring_entries < min_ring {
                return Err(IngotError::ContractValidation(format!(
                    "SpeculativeContract.ring_entries ({}) must be >= draft_tokens + 2 ({min_ring})",
                    spec.ring_entries
                )));
            }
        }
    }
    if spec.valid_vocabulary > 0 && u64::from(spec.valid_vocabulary) > vocabulary {
        return Err(IngotError::ContractValidation(format!(
            "SpeculativeContract.valid_vocabulary ({}) exceeds VocabContract.vocabulary ({vocabulary})",
            spec.valid_vocabulary
        )));
    }
    Ok(())
}

fn validate_graph_contract(
    g: &GraphContract,
    embedding_catalog_len: usize,
    resolved_completion_tokens: u64,
    allocs: &HashMap<u32, &Allocation>,
    tensor_ids: &HashSet<u32>,
    tuning_names: &HashSet<&str>,
    core_param_indices: &HashSet<u32>,
) -> Result<(), IngotError> {
    let kind = ProgramKind::try_from(g.kind).map_err(|_| {
        IngotError::ContractValidation(format!(
            "graph `{}` has unknown ProgramKind {}",
            g.name, g.kind
        ))
    })?;
    if kind == ProgramKind::Unspecified {
        return Err(IngotError::ContractValidation(format!(
            "graph `{}` cannot use ProgramKind::Unspecified",
            g.name
        )));
    }
    if g.state_rows_per_request == 0 {
        return Err(IngotError::ContractValidation(format!(
            "graph `{}` state_rows_per_request must be >= 1",
            g.name
        )));
    }
    // Embedding-table catalog bounds validation.
    for &idx in &g.embedding_tables {
        if (idx as usize) >= embedding_catalog_len {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` requires an absent embedding-table resource (index {idx}, catalog len {embedding_catalog_len})",
                g.name
            )));
        }
    }
    if kind == ProgramKind::Mixed {
        if g.batch_capacity < 2 || !g.batch_capacity.is_power_of_two() {
            return Err(IngotError::ContractValidation(format!(
                "Mixed graph `{}` requires power-of-two batch_capacity >= 2 (got {})",
                g.name, g.batch_capacity
            )));
        }
        if g.prefill_capacity == 0 || g.prefill_capacity % 64 != 0 {
            return Err(IngotError::ContractValidation(format!(
                "Mixed graph `{}` prefill_capacity ({}) must be a positive multiple of 64",
                g.name, g.prefill_capacity
            )));
        }
    }
    if kind == ProgramKind::Speculative {
        let verify = u64::from(g.verify_tokens.unwrap_or(1));
        if verify == 0 || verify > resolved_completion_tokens {
            return Err(IngotError::ContractValidation(format!(
                "Speculative graph `{}` verify_tokens ({verify}) must be in 1..={resolved_completion_tokens}",
                g.name
            )));
        }
    }
    for inp in &g.inputs {
        if !allocs.contains_key(&inp.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` input references unknown allocation id {}",
                g.name, inp.allocation_id
            )));
        }
        let src = ValueSource::try_from(inp.source).unwrap_or(ValueSource::Unspecified);
        let idx = InputIndexing::try_from(inp.indexing).unwrap_or(InputIndexing::Unspecified);
        if src == ValueSource::Unspecified || idx == InputIndexing::Unspecified {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` input binding has unspecified ValueSource or InputIndexing",
                g.name
            )));
        }
        if src == ValueSource::CoreParameter && !core_param_indices.contains(&inp.core_parameter_index)
        {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` CoreParameter binding references undeclared core_parameter_index {}",
                g.name, inp.core_parameter_index
            )));
        }
    }
    for st in &g.state {
        if !allocs.contains_key(&st.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` state access references unknown allocation id {}",
                g.name, st.allocation_id
            )));
        }
        let acc = StateAccessKind::try_from(st.access).unwrap_or(StateAccessKind::Unspecified);
        if acc == StateAccessKind::Unspecified {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` state access has StateAccessKind::Unspecified",
                g.name
            )));
        }
    }
    for tb in &g.tuned_bindings {
        if !allocs.contains_key(&tb.allocation_id) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` tuned binding references unknown allocation {}",
                g.name, tb.allocation_id
            )));
        }
        if !tuning_names.contains(tb.tuning_program.as_str()) {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` tuned binding references unknown startup tuning program `{}`",
                g.name, tb.tuning_program
            )));
        }
    }
    for arg in &g.arg_bindings {
        if arg.slot > METAL_ARG_TABLE_MAX_SLOT {
            return Err(IngotError::ContractValidation(format!(
                "graph `{}` arg binding slot {} exceeds Metal 4 argument table cap ({METAL_ARG_TABLE_MAX_SLOT})",
                g.name, arg.slot
            )));
        }
        match arg.target {
            Some(ArgBindingTarget::BufferOffset(ao)) => {
                if !allocs.contains_key(&ao.allocation_id) {
                    return Err(IngotError::ContractValidation(format!(
                        "graph `{}` arg slot {} references unknown allocation {}",
                        g.name, arg.slot, ao.allocation_id
                    )));
                }
            }
            Some(ArgBindingTarget::TensorDescId(tid)) => {
                if !tensor_ids.contains(&tid) {
                    return Err(IngotError::ContractValidation(format!(
                        "graph `{}` arg slot {} references unknown TensorDescriptor {}",
                        g.name, arg.slot, tid
                    )));
                }
            }
            None => {
                return Err(IngotError::ContractValidation(format!(
                    "graph `{}` arg slot {} missing target",
                    g.name, arg.slot
                )));
            }
        }
    }
    Ok(())
}
