//! Serializable symbolic Metal 4 program bundle stored inside `ExecutableKind::Program`
//! resources in an `ingot`.
//!
//! All buffer bindings are encoded symbolically as `(allocation_id, byte_offset)` and tensor
//! bindings as `tensor_desc_id`. `NativeModel::load` rebases every binding once onto live
//! `MTLGPUAddress` / `MTLResourceID` handles, performing zero steady-state allocations or
//! relocations during serving.

use serde::{Deserialize, Serialize};

/// Format version for `SerializedProgramBundle`.
pub const PROGRAM_BUNDLE_VERSION: u32 = 1;

/// Pipeline entry resolved from the authenticated `.mtl4archive` via `Archive::load_pipeline`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineSpec {
    /// Entry point function name inside the archive's `air64` MetalLib.
    pub fn_name: String,
    /// Archive label recorded at preparation time.
    pub archive_label: String,
    /// Optional `requiredThreadsPerThreadgroup.width` (0 = unconstrained).
    #[serde(default)]
    pub req_threads_x: u32,
    /// Whether the pipeline supports `MTLIndirectCommandBuffer`.
    #[serde(default)]
    pub support_icb: bool,
}

/// Symbolic argument binding for a compute dispatch op (`slot` in `0..=30`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SymbolicArg {
    BufferOffset {
        slot: u8,
        allocation_id: u32,
        byte_offset: u64,
    },
    TensorDesc {
        slot: u8,
        tensor_desc_id: u32,
    },
}

/// Symbolic GPU operation inside a prepared `Program`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum SymbolicOp {
    ComputeDispatch {
        pipeline_idx: u32,
        grid: [u32; 3],
        tg: [u32; 3],
        #[serde(default)]
        tg_mem_bytes: u32,
        /// 0 = None, 1 = ExecOnly, 2 = DeviceFlush.
        #[serde(default)]
        barrier_before: u16,
        bindings: Vec<SymbolicArg>,
    },
    BufferCopy {
        src_allocation_id: u32,
        src_offset: u32,
        dst_allocation_id: u32,
        dst_offset: u32,
        size: u32,
        #[serde(default)]
        barrier_before: u16,
    },
    BufferFill {
        dst_allocation_id: u32,
        dst_offset: u32,
        size: u32,
        byte_value: u8,
        #[serde(default)]
        barrier_before: u16,
    },
}

/// One prepared named program (matching either a `GraphContract.name` or `StartupTuningProgram.name`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedProgram {
    pub name: String,
    pub ops: Vec<SymbolicOp>,
}

/// Complete rank-local serialized program bundle decoded from an `ExecutableKind::Program` resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SerializedProgramBundle {
    pub version: u32,
    pub pipelines: Vec<PipelineSpec>,
    pub programs: Vec<SerializedProgram>,
}

impl SerializedProgramBundle {
    pub fn to_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(self)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        serde_json::from_slice(bytes)
    }
}
