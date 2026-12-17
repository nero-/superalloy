//! Machine-readable JSON inspection summary for `superalloy inspect --json`.

use std::collections::BTreeMap;

use serde::Serialize;

use crate::contract::{cache_geometry_fingerprint, resolve_completion_token_capacity};
use crate::error::IngotError;
use crate::proto::{CoreParameterSpec, ProgramKind, SpeculativeContract, StorageClass};
use crate::safetensors::ContainerForm;
use crate::signing::{CoreClaim, VerifiedCore};

/// Top-level JSON report emitted by `inspect_json`.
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
}

#[derive(Debug, Clone, Serialize)]
pub struct RankInspect {
    pub rank: u32,
    pub allocation_count: usize,
    pub initializer_count: usize,
    pub executable_resource_count: usize,
    pub bytes_by_storage_class: BTreeMap<String, u64>,
}

/// Build a structured [`InspectReport`] from a cryptographically [`VerifiedCore`].
pub fn build_inspect_report(verified: &VerifiedCore) -> Result<InspectReport, IngotError> {
    let claim = CoreClaim::read(verified.container.protected_core())?;
    let container_form = match verified.container.form() {
        ContainerForm::Packed => "packed".to_string(),
        ContainerForm::Directory => "directory".to_string(),
    };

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
            ranks.push(RankInspect {
                rank: rb.rank,
                allocation_count: rb.allocations.len(),
                initializer_count: rb.initializers.len(),
                executable_resource_count: rb.resources.len(),
                bytes_by_storage_class: by_class,
            });
        }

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
    let report = build_inspect_report(verified)?;
    Ok(serde_json::to_string_pretty(&report)?)
}
