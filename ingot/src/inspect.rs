//! Machine-readable JSON inspection summary for `superalloy inspect --json`.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::contract::{cache_geometry_fingerprint, resolve_completion_token_capacity};
use crate::error::IngotError;
use crate::proto::{
    CoreParameterSpec, DefaultSamplingParameters, DynamicCapacityGroup, EmbeddingTableDesc,
    FrontendContract, ProgramKind, SpeculativeContract, StorageClass, TensorDType, VisionCapacity,
    VocabContract,
};
use crate::safetensors::ContainerForm;
use crate::signing::{CoreClaim, VerifiedCore};

/// Detail sections selectable for `superalloy inspect` (`--memory-map`, `--graphs`, `--frontend`, `--all`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InspectOptions {
    pub memory_map: bool,
    pub graphs: bool,
    pub frontend: bool,
    pub all: bool,
}

impl InspectOptions {
    #[inline]
    pub fn include_memory_map(self) -> bool {
        self.all || self.memory_map
    }

    #[inline]
    pub fn include_graphs(self) -> bool {
        self.all || self.graphs
    }

    #[inline]
    pub fn include_frontend(self) -> bool {
        self.all || self.frontend
    }
}

/// Top-level JSON report emitted by `inspect_json` / `inspect_json_with_options`.
#[derive(Debug, Clone, Serialize)]
pub struct InspectReport {
    pub verified: bool,
    pub container_form: String,
    pub claim: CoreClaim,
    pub deployments: Vec<DeploymentInspect>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SpeculativeInspect {
    pub method: String,
    pub draft_tokens: u32,
    pub ring_entries: u32,
    pub target_layer_ids: Vec<u32>,
    pub ple_storage: String,
    pub valid_vocabulary: u32,
}

impl SpeculativeInspect {
    pub fn from_contract(spec: Option<&SpeculativeContract>) -> Self {
        match spec {
            Some(s) => Self {
                method: s.normalized_method().to_string(),
                draft_tokens: s.draft_tokens,
                ring_entries: s.ring_entries,
                target_layer_ids: s.target_layer_ids.clone(),
                ple_storage: s.normalized_ple_storage().to_string(),
                valid_vocabulary: s.valid_vocabulary,
            },
            None => Self {
                method: "none".to_string(),
                draft_tokens: 0,
                ring_entries: 0,
                target_layer_ids: Vec::new(),
                ple_storage: "none".to_string(),
                valid_vocabulary: 0,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct AllocationInspect {
    pub id: u32,
    pub name: String,
    pub storage_class: String,
    pub nbytes: u64,
    pub alignment: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_group: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_unit_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dynamic_maximum: Option<u64>,
    pub relocation_count: usize,
    pub initializer_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorInspect {
    pub id: u32,
    pub name: String,
    pub dtype: String,
    pub dimensions: Vec<u64>,
    pub strides: Vec<u64>,
    pub data_allocation_id: u32,
    pub data_byte_offset: u64,
    pub has_scale_plane: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct GraphInspect {
    pub name: String,
    pub kind: String,
    pub batch_capacity: u64,
    pub token_capacity: u64,
    pub prefill_capacity: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verify_tokens: Option<u32>,
    pub packed_token_capacity: u64,
    pub state_rows_per_request: u64,
    pub input_count: usize,
    pub state_access_count: usize,
    pub arg_binding_count: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedding_tables: Vec<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FrontendInspect {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vocab: Option<VocabContract>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampling_defaults: Option<DefaultSamplingParameters>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionCapacity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontend_contract: Option<FrontendContract>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embedding_tables: Vec<EmbeddingTableDesc>,
    pub asset_names: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DeploymentInspect {
    pub deployment_id: String,
    pub tensor_parallel: u32,
    pub model_id: String,
    pub identity: String,
    pub execution_abi: u32,
    pub model_contract_version: u32,
    pub payload_format_version: u32,
    pub max_active: u64,
    pub max_sequence_tokens: u64,
    pub prefill_chunk_size: u64,
    pub page_tokens: u64,
    pub resolved_completion_token_capacity: u32,
    pub vision_enabled: bool,
    pub cache_geometry_fingerprint: String,
    pub continuation_row_bytes: u64,
    pub state_rows_per_request: u64,
    pub program_counts_by_kind: BTreeMap<String, usize>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub core_parameters: Vec<CoreParameterSpec>,
    pub speculative: SpeculativeInspect,
    pub ranks: Vec<RankInspect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub graphs: Option<Vec<GraphInspect>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensors: Option<Vec<TensorInspect>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frontend: Option<FrontendInspect>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RankInspect {
    pub rank: u32,
    pub allocation_count: usize,
    pub initializer_count: usize,
    pub executable_resource_count: usize,
    pub bytes_by_storage_class: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allocations: Option<Vec<AllocationInspect>>,
}

/// Build a structured [`InspectReport`] from a cryptographically [`VerifiedCore`].
pub fn build_inspect_report(verified: &VerifiedCore) -> Result<InspectReport, IngotError> {
    build_inspect_report_with_options(verified, InspectOptions::default())
}

/// Build a structured [`InspectReport`] with optional detail sections (`--memory-map`, `--graphs`, `--frontend`, `--all`).
pub fn build_inspect_report_with_options(
    verified: &VerifiedCore,
    options: InspectOptions,
) -> Result<InspectReport, IngotError> {
    let claim = CoreClaim::read(verified.container.protected_core())?;
    let container_form = match verified.container.form() {
        ContainerForm::Packed => "packed".to_string(),
        ContainerForm::Directory => "directory".to_string(),
    };
    let asset_names: Vec<String> = verified
        .core_body
        .assets
        .iter()
        .map(|a| a.name.clone())
        .collect();

    let mut deployments = Vec::with_capacity(verified.deployments.len());
    for dep in &verified.deployments {
        let contract = dep.deployment.contract.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("verified deployment missing ServingContract".to_string())
        })?;
        let geo = contract.cache_geometry.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing CacheGeometry".to_string())
        })?;
        let cont = contract.continuation.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing ContinuationLayout".to_string())
        })?;
        let vision = contract.vision.as_ref().ok_or_else(|| {
            IngotError::ContractValidation("missing VisionCapacity".to_string())
        })?;

        let mut program_counts: BTreeMap<String, usize> = BTreeMap::new();
        for g in &contract.graphs {
            let kind_name = ProgramKind::try_from(g.kind)
                .map(|k| format!("{k:?}"))
                .unwrap_or_else(|_| "Unknown".to_string());
            *program_counts.entry(kind_name).or_insert(0) += 1;
        }

        let mut ranks = Vec::with_capacity(dep.ranks.len());
        for rb in &dep.ranks {
            let mut by_class: BTreeMap<String, u64> = BTreeMap::new();
            for alloc in &rb.allocations {
                let class_name = StorageClass::try_from(alloc.storage_class)
                    .map(|c| format!("{c:?}"))
                    .unwrap_or_else(|_| "Unknown".to_string());
                *by_class.entry(class_name).or_insert(0) += alloc.nbytes;
            }
            let allocations = if options.include_memory_map() {
                let mut init_counts: BTreeMap<u32, usize> = BTreeMap::new();
                for init in &rb.initializers {
                    *init_counts.entry(init.allocation_id).or_insert(0) += 1;
                }
                Some(
                    rb.allocations
                        .iter()
                        .map(|alloc| {
                            let class_name = StorageClass::try_from(alloc.storage_class)
                                .map(|c| format!("{c:?}"))
                                .unwrap_or_else(|_| "Unknown".to_string());
                            let (dynamic_group, dynamic_unit_bytes, dynamic_maximum) =
                                match alloc.sizing {
                                    Some(s) => (
                                        Some(
                                            DynamicCapacityGroup::try_from(s.group)
                                                .map(|g| format!("{g:?}"))
                                                .unwrap_or_else(|_| "Unknown".to_string()),
                                        ),
                                        Some(s.unit_bytes),
                                        Some(s.maximum),
                                    ),
                                    None => (None, None, None),
                                };
                            AllocationInspect {
                                id: alloc.id,
                                name: alloc.name.clone(),
                                storage_class: class_name,
                                nbytes: alloc.nbytes,
                                alignment: alloc.alignment,
                                dynamic_group,
                                dynamic_unit_bytes,
                                dynamic_maximum,
                                relocation_count: alloc.relocations.len(),
                                initializer_count: init_counts.get(&alloc.id).copied().unwrap_or(0),
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
            ranks.push(RankInspect {
                rank: rb.rank,
                allocation_count: rb.allocations.len(),
                initializer_count: rb.initializers.len(),
                executable_resource_count: rb.resources.len(),
                bytes_by_storage_class: by_class,
                allocations,
            });
        }

        let graphs = if options.include_graphs() {
            Some(
                contract
                    .graphs
                    .iter()
                    .map(|g| GraphInspect {
                        name: g.name.clone(),
                        kind: ProgramKind::try_from(g.kind)
                            .map(|k| format!("{k:?}"))
                            .unwrap_or_else(|_| "Unknown".to_string()),
                        batch_capacity: g.batch_capacity,
                        token_capacity: g.token_capacity,
                        prefill_capacity: g.prefill_capacity,
                        draft_tokens: g.draft_tokens,
                        verify_tokens: g.verify_tokens,
                        packed_token_capacity: g.packed_token_capacity,
                        state_rows_per_request: g.state_rows_per_request,
                        input_count: g.inputs.len(),
                        state_access_count: g.state.len(),
                        arg_binding_count: g.arg_bindings.len(),
                        embedding_tables: g.embedding_tables.clone(),
                    })
                    .collect(),
            )
        } else {
            None
        };

        let tensors = if options.include_memory_map() {
            Some(
                contract
                    .tensors
                    .iter()
                    .map(|t| TensorInspect {
                        id: t.id,
                        name: t.name.clone(),
                        dtype: TensorDType::try_from(t.dtype)
                            .map(|d| format!("{d:?}"))
                            .unwrap_or_else(|_| "Unknown".to_string()),
                        dimensions: t.dimensions.clone(),
                        strides: t.strides.clone(),
                        data_allocation_id: t.data_allocation_id,
                        data_byte_offset: t.data_byte_offset,
                        has_scale_plane: t.scale_plane.is_some(),
                    })
                    .collect(),
            )
        } else {
            None
        };

        let frontend = if options.include_frontend() {
            Some(FrontendInspect {
                vocab: contract.vocab.clone(),
                sampling_defaults: contract.sampling_defaults,
                vision: contract.vision.clone(),
                frontend_contract: contract.frontend.clone(),
                embedding_tables: contract.embedding_tables.clone(),
                asset_names: asset_names.clone(),
            })
        } else {
            None
        };

        deployments.push(DeploymentInspect {
            deployment_id: dep.deployment.deployment_id.clone(),
            tensor_parallel: dep.deployment.tensor_parallel,
            model_id: contract.model_id.clone(),
            identity: contract.identity.clone(),
            execution_abi: contract.execution_abi,
            model_contract_version: contract.model_contract_version,
            payload_format_version: contract.payload_format_version,
            max_active: contract.max_active,
            max_sequence_tokens: contract.max_sequence_tokens,
            prefill_chunk_size: contract.prefill_chunk_size,
            page_tokens: contract.page_tokens,
            resolved_completion_token_capacity: resolve_completion_token_capacity(
                contract.completion_token_capacity,
            ),
            vision_enabled: vision.is_vision_enabled(),
            cache_geometry_fingerprint: hex::encode(cache_geometry_fingerprint(geo)),
            continuation_row_bytes: cont.row_bytes,
            state_rows_per_request: cont.state_rows_per_request,
            program_counts_by_kind: program_counts,
            core_parameters: contract.core_parameters.clone(),
            speculative: SpeculativeInspect::from_contract(contract.speculative.as_ref()),
            ranks,
            graphs,
            tensors,
            frontend,
        });
    }

    Ok(InspectReport {
        verified: true,
        container_form,
        claim,
        deployments,
    })
}

/// Produce pretty-printed machine-readable JSON contract summary for `superalloy inspect --json`.
pub fn inspect_json(verified: &VerifiedCore) -> Result<String, IngotError> {
    inspect_json_with_options(verified, InspectOptions::default())
}

/// Produce pretty-printed machine-readable JSON contract summary including selected detail sections.
pub fn inspect_json_with_options(
    verified: &VerifiedCore,
    options: InspectOptions,
) -> Result<String, IngotError> {
    let report = build_inspect_report_with_options(verified, options)?;
    Ok(serde_json::to_string_pretty(&report)?)
}
