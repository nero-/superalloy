//! 1:1 `prost::Message` / `prost::Enumeration` Rust definitions matching
//! `ingot/proto/runtime_core.proto` (`superalloy.runtime`) and
//! `ingot/proto/core.proto` (`superalloy.core`).

use prost::{Enumeration, Message, Oneof};
use serde::Serialize;

// ============================================================================
// superalloy.runtime
// ============================================================================

#[derive(Clone, PartialEq, Message, Serialize)]
pub struct VocabContract {
    #[prost(uint64, tag = "1")]
    pub vocabulary: u64,
    #[prost(uint64, tag = "2")]
    pub input_vocabulary: u64,
    #[prost(uint32, repeated, tag = "3")]
    pub eos_token_ids: Vec<u32>,
    #[prost(uint32, repeated, tag = "4")]
    pub rejected_tokens: Vec<u32>,
}

#[derive(Clone, Copy, PartialEq, Message, Serialize)]
pub struct SamplingFloatRange {
    #[prost(float, optional, tag = "1")]
    pub min: Option<f32>,
    #[prost(float, optional, tag = "2")]
    pub max: Option<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct SamplingIntRange {
    #[prost(int32, optional, tag = "1")]
    pub min: Option<i32>,
    #[prost(int32, optional, tag = "2")]
    pub max: Option<i32>,
}

#[derive(Clone, Copy, PartialEq, Message, Serialize)]
pub struct SamplingRanges {
    #[prost(message, optional, tag = "1")]
    pub temperature: Option<SamplingFloatRange>,
    #[prost(message, optional, tag = "2")]
    pub top_k: Option<SamplingIntRange>,
    #[prost(message, optional, tag = "3")]
    pub top_p: Option<SamplingFloatRange>,
    #[prost(message, optional, tag = "4")]
    pub min_p: Option<SamplingFloatRange>,
    #[prost(message, optional, tag = "5")]
    pub repetition_penalty: Option<SamplingFloatRange>,
    #[prost(message, optional, tag = "6")]
    pub presence_penalty: Option<SamplingFloatRange>,
    #[prost(message, optional, tag = "7")]
    pub frequency_penalty: Option<SamplingFloatRange>,
}

#[derive(Clone, Copy, PartialEq, Message, Serialize)]
pub struct DefaultSamplingParameters {
    #[prost(uint64, optional, tag = "1")]
    pub seed: Option<u64>,
    #[prost(float, tag = "2")]
    pub temperature: f32,
    #[prost(int32, tag = "3")]
    pub top_k: i32,
    #[prost(float, tag = "4")]
    pub top_p: f32,
    #[prost(float, tag = "5")]
    pub min_p: f32,
    #[prost(float, tag = "6")]
    pub repetition_penalty: f32,
    #[prost(float, tag = "7")]
    pub presence_penalty: f32,
    #[prost(float, tag = "8")]
    pub frequency_penalty: f32,
    #[prost(message, optional, tag = "9")]
    pub ranges: Option<SamplingRanges>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct VisionCapacity {
    #[prost(uint64, tag = "1")]
    pub feature_slots: u64,
    #[prost(uint64, tag = "2")]
    pub features_per_request: u64,
    #[prost(uint64, tag = "3")]
    pub max_images: u64,
    #[prost(uint64, tag = "4")]
    pub patches_per_feature: u64,
    #[prost(uint64, repeated, tag = "5")]
    pub patch_capacities: Vec<u64>,
}

impl VisionCapacity {
    /// Explicit all-zeros contract required for text-only cores.
    pub fn text_only() -> Self {
        Self {
            feature_slots: 0,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: Vec::new(),
        }
    }

    pub fn is_vision_enabled(&self) -> bool {
        self.max_images > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ToolParserKind {
    Unspecified = 0,
    XmlFunctionCall = 1,
    ArgumentTags = 2,
    Dsml = 3,
    Xtml = 4,
    MinimaxXml = 5,
    CallBlock = 6,
    Atem = 7,
    TmlJson = 8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ReasoningParserKind {
    Unspecified = 0,
    ThinkTags = 1,
    XtmlThink = 2,
    MmThink = 3,
    ChannelThought = 4,
    RecipientHeaders = 5,
    ContentHeaders = 6,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ImagePreprocessorKind {
    Unspecified = 0,
    StandardRgbResize = 1,
    DynamicPatchGrid = 2,
    RowMajorGrid = 3,
    PatchMerge = 4,
    PaddedGrid = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ImageLayoutKind {
    Unspecified = 0,
    PatchFlatNhwc = 1,
    MergedSpatial2x2 = 2,
    BracketedTokens = 3,
    ClassToken = 4,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct ToolParser {
    #[prost(enumeration = "ToolParserKind", tag = "1")]
    pub kind: i32,
    #[prost(uint32, tag = "2")]
    pub wrapping_newlines: u32,
    #[prost(string, tag = "3")]
    pub tag_separator: String,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct ReasoningParser {
    #[prost(enumeration = "ReasoningParserKind", tag = "1")]
    pub kind: i32,
    #[prost(string, tag = "2")]
    pub open: String,
    #[prost(string, tag = "3")]
    pub close: String,
    #[prost(uint32, tag = "4")]
    pub wrapping_newlines: u32,
    #[prost(string, repeated, tag = "5")]
    pub terminal_markers: Vec<String>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct FrontendContract {
    #[prost(message, optional, tag = "1")]
    pub tools: Option<ToolParser>,
    #[prost(message, optional, tag = "2")]
    pub reasoning: Option<ReasoningParser>,
    #[prost(enumeration = "ImagePreprocessorKind", optional, tag = "3")]
    pub image_preprocessor: Option<i32>,
    #[prost(enumeration = "ImageLayoutKind", optional, tag = "4")]
    pub image_layout: Option<i32>,
    #[prost(uint32, tag = "5")]
    pub position_dimensions: u32,
    #[prost(string, tag = "6")]
    pub assistant_marker: String,
    #[prost(string, repeated, tag = "7")]
    pub message_end_markers: Vec<String>,
}

/// All 11 serving program kinds plus `StartupTuning` producer programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ProgramKind {
    Unspecified = 0,
    Init = 1,
    Restore = 2,
    Snapshot = 3,
    Prefill = 4,
    TerminalPrefill = 5,
    ScoredPrefill = 6,
    Decode = 7,
    Speculative = 8,
    Mixed = 9,
    Resume = 10,
    Vision = 11,
    StartupTuning = 12,
}

/// The 4 explicit `CoreStorage` preparation/fixed lifetime classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum StorageClass {
    Unspecified = 0,
    PersistentWeights = 1,
    RetainedStorage = 2,
    ScratchArena = 3,
    Transient = 4,
}

/// The 2 runtime-sized dynamic allocation groups.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum DynamicCapacityGroup {
    Unspecified = 0,
    StateRows = 1,
    KvPages = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct DynamicSizing {
    #[prost(enumeration = "DynamicCapacityGroup", tag = "1")]
    pub group: i32,
    #[prost(uint64, tag = "2")]
    pub unit_bytes: u64,
    #[prost(uint64, tag = "3")]
    pub maximum: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum RelocationKind {
    Unspecified = 0,
    GpuAddress64 = 1,
    TensorResourceId64 = 2,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct TypedRelocation {
    #[prost(uint64, tag = "1")]
    pub offset: u64,
    #[prost(uint32, tag = "2")]
    pub target_allocation_id: u32,
    #[prost(uint64, tag = "3")]
    pub target_offset: u64,
    #[prost(enumeration = "RelocationKind", tag = "4")]
    pub kind: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum TensorDType {
    Unspecified = 0,
    Bf16 = 1,
    Fp16 = 2,
    Fp32 = 3,
    Fp8E4m3 = 4,
    Fp4E2m1 = 5,
    Int8 = 6,
    Int4 = 7,
    Int2 = 8,
    Ue8m0 = 9,
    Int32 = 10,
    Int64 = 11,
    Uint32 = 12,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct ScalePlaneDescriptor {
    #[prost(uint32, tag = "1")]
    pub scale_allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub scale_byte_offset: u64,
    #[prost(uint64, tag = "3")]
    pub scale_row_stride_bytes: u64,
    #[prost(uint32, tag = "4")]
    pub block_size: u32,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct TensorDescriptor {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(enumeration = "TensorDType", tag = "3")]
    pub dtype: i32,
    #[prost(uint32, tag = "4")]
    pub rank: u32,
    #[prost(uint64, repeated, tag = "5")]
    pub dimensions: Vec<u64>,
    #[prost(uint64, repeated, tag = "6")]
    pub strides: Vec<u64>,
    #[prost(uint32, tag = "7")]
    pub data_allocation_id: u32,
    #[prost(uint64, tag = "8")]
    pub data_byte_offset: u64,
    #[prost(message, optional, tag = "9")]
    pub scale_plane: Option<ScalePlaneDescriptor>,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct AllocationOffset {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub byte_offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Oneof, Serialize)]
pub enum ArgBindingTarget {
    #[prost(message, tag = "2")]
    BufferOffset(AllocationOffset),
    #[prost(uint32, tag = "3")]
    TensorDescId(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct ArgBinding {
    #[prost(uint32, tag = "1")]
    pub slot: u32,
    #[prost(oneof = "ArgBindingTarget", tags = "2, 3")]
    pub target: Option<ArgBindingTarget>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PagePlane {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint64, tag = "2")]
    pub unit_bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct CacheGeometry {
    #[prost(uint64, tag = "1")]
    pub page_tokens: u64,
    #[prost(message, repeated, tag = "2")]
    pub planes: Vec<PagePlane>,
    #[prost(string, tag = "3")]
    pub row_plane_name: String,
    #[prost(uint64, tag = "4")]
    pub row_bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct StateRegion {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint64, tag = "2")]
    pub offset_bytes: u64,
    #[prost(uint64, tag = "3")]
    pub size_bytes: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct ContinuationLayout {
    #[prost(uint64, tag = "1")]
    pub row_bytes: u64,
    #[prost(message, repeated, tag = "2")]
    pub regions: Vec<StateRegion>,
    #[prost(uint64, tag = "3")]
    pub state_rows_per_request: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ValueSource {
    Unspecified = 0,
    Constant = 1,
    RequestSlot = 2,
    RequestGeneration = 3,
    LiveRows = 4,
    QueryLength = 5,
    SampleEnabled = 6,
    PromptToken = 7,
    PendingToken = 8,
    PromptPosition = 9,
    PageTable = 10,
    LiveStateRows = 11,
    PrefixStateRow = 12,
    SnapshotStateRow = 13,
    ConsumedTokens = 14,
    PrefillRow = 15,
    SamplingSeed = 16,
    SamplingParameters = 17,
    GrammarMask = 18,
    SpeculativePrefixLimit = 19,
    ImageTensor = 20,
    FrameIndex = 21,
    SubmissionSequence = 22,
    CoreParameter = 43,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum InputIndexing {
    Unspecified = 0,
    Scalar = 1,
    SubmissionRow = 2,
    RequestRow = 3,
    PackedToken = 4,
    ActiveRow = 5,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct ValueBinding {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub byte_offset: u64,
    #[prost(enumeration = "ValueSource", tag = "3")]
    pub source: i32,
    #[prost(enumeration = "InputIndexing", tag = "4")]
    pub indexing: i32,
    #[prost(sint64, tag = "5")]
    pub value_offset: i64,
    #[prost(sint64, tag = "6")]
    pub padding: i64,
    #[prost(uint32, tag = "7")]
    pub core_parameter_index: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum StateAccessKind {
    Unspecified = 0,
    Read = 1,
    Write = 2,
    ReadWrite = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct StateAccess {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub offset_bytes: u64,
    #[prost(uint64, tag = "3")]
    pub stride_bytes: u64,
    #[prost(uint64, tag = "4")]
    pub nbytes: u64,
    #[prost(enumeration = "StateAccessKind", tag = "5")]
    pub access: i32,
}

#[derive(Clone, Copy, PartialEq, Eq, Message, Serialize)]
pub struct CompletionCursor {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub offset_bytes: u64,
    #[prost(uint64, tag = "3")]
    pub lag_tokens: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct TunedBinding {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(string, tag = "2")]
    pub tuning_program: String,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct GraphContract {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(enumeration = "ProgramKind", tag = "2")]
    pub kind: i32,
    #[prost(uint64, tag = "3")]
    pub batch_capacity: u64,
    #[prost(uint64, tag = "4")]
    pub token_capacity: u64,
    #[prost(uint64, tag = "5")]
    pub prefill_capacity: u64,
    #[prost(uint32, optional, tag = "6")]
    pub draft_tokens: Option<u32>,
    #[prost(uint32, optional, tag = "7")]
    pub verify_tokens: Option<u32>,
    #[prost(uint64, tag = "8")]
    pub packed_token_capacity: u64,
    #[prost(uint64, tag = "9")]
    pub state_rows_per_request: u64,
    #[prost(message, repeated, tag = "10")]
    pub inputs: Vec<ValueBinding>,
    #[prost(message, repeated, tag = "11")]
    pub state: Vec<StateAccess>,
    #[prost(message, optional, tag = "12")]
    pub draft_cursor: Option<CompletionCursor>,
    #[prost(uint32, repeated, tag = "13")]
    pub embedding_tables: Vec<u32>,
    #[prost(message, repeated, tag = "14")]
    pub tuned_bindings: Vec<TunedBinding>,
    #[prost(message, repeated, tag = "15")]
    pub arg_bindings: Vec<ArgBinding>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct StartupTuningProgram {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint32, repeated, tag = "2")]
    pub output_allocations: Vec<u32>,
    #[prost(uint32, tag = "3")]
    pub status_allocation_id: u32,
    #[prost(uint64, tag = "4")]
    pub status_offset: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct EmbeddingTableDesc {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(uint64, tag = "3")]
    pub rows: u64,
    #[prost(uint32, tag = "4")]
    pub embedding_width: u32,
    #[prost(uint32, tag = "5")]
    pub scale_block: u32,
}

#[derive(Clone, PartialEq, Message, Serialize)]
pub struct CoreParameterSpec {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(float, tag = "2")]
    pub default_value: f32,
    #[prost(float, tag = "3")]
    pub min_value: f32,
    #[prost(float, tag = "4")]
    pub max_value: f32,
    #[prost(bool, tag = "5")]
    pub affects_prefix_cache: bool,
    #[prost(uint32, tag = "6")]
    pub parameter_index: u32,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct SpeculativeContract {
    /// Speculative decoding method: `"none"` (or `""`), `"mtp"`, or `"dflash2"`.
    #[prost(string, tag = "1")]
    pub method: String,
    /// Draft token count `K` (e.g., `0`, `1`, `3`, `7`).
    #[prost(uint32, tag = "2")]
    pub draft_tokens: u32,
    /// Rotated ring verify entry count (e.g., `10` for rotated ring verify `#120`, or `0`).
    #[prost(uint32, tag = "3")]
    pub ring_entries: u32,
    /// Target hidden-state tap layer indices used by the speculative drafter.
    #[prost(uint32, repeated, tag = "4")]
    pub target_layer_ids: Vec<u32>,
    /// Per-layer embedding storage backend: `"none"` (or `""`), `"uma"`, or `"ssd"`.
    #[prost(string, tag = "5")]
    pub ple_storage: String,
    /// Optional unpadded valid vocabulary size (`0` means `vocab.vocabulary`).
    #[prost(uint32, tag = "6")]
    pub valid_vocabulary: u32,
}

impl SpeculativeContract {
    /// Explicit disabled speculative contract (`method = "none"`).
    pub fn none() -> Self {
        Self {
            method: "none".to_string(),
            draft_tokens: 0,
            ring_entries: 0,
            target_layer_ids: Vec::new(),
            ple_storage: "none".to_string(),
            valid_vocabulary: 0,
        }
    }

    /// Normalized method string (`""` -> `"none"`).
    pub fn normalized_method(&self) -> &str {
        if self.method.is_empty() {
            "none"
        } else {
            self.method.as_str()
        }
    }

    /// Normalized PLE storage string (`""` -> `"none"`).
    pub fn normalized_ple_storage(&self) -> &str {
        if self.ple_storage.is_empty() {
            "none"
        } else {
            self.ple_storage.as_str()
        }
    }

    /// Whether speculative decoding is enabled (`method != ""` and `method != "none"`).
    pub fn is_enabled(&self) -> bool {
        !matches!(self.method.as_str(), "" | "none")
    }
}

#[derive(Clone, PartialEq, Message, Serialize)]
pub struct ServingContract {
    #[prost(string, tag = "1")]
    pub model_id: String,
    #[prost(string, tag = "2")]
    pub identity: String,
    /// Descriptive execution ABI number (never a loading gate).
    #[prost(uint32, tag = "3")]
    pub execution_abi: u32,
    /// Structural model contract version (`1..=3` accepted).
    #[prost(uint32, tag = "4")]
    pub model_contract_version: u32,
    /// Container payload format version (`2` accepted).
    #[prost(uint32, tag = "5")]
    pub payload_format_version: u32,
    #[prost(message, optional, tag = "6")]
    pub vocab: Option<VocabContract>,
    #[prost(message, optional, tag = "7")]
    pub sampling_defaults: Option<DefaultSamplingParameters>,
    /// Mandatory non-null submessage; text-only cores encode explicit all-zeros.
    #[prost(message, optional, tag = "8")]
    pub vision: Option<VisionCapacity>,
    #[prost(message, optional, tag = "9")]
    pub frontend: Option<FrontendContract>,
    #[prost(message, optional, tag = "10")]
    pub cache_geometry: Option<CacheGeometry>,
    #[prost(message, optional, tag = "11")]
    pub continuation: Option<ContinuationLayout>,
    #[prost(uint64, tag = "12")]
    pub max_active: u64,
    #[prost(uint64, tag = "13")]
    pub max_sequence_tokens: u64,
    #[prost(uint64, tag = "14")]
    pub prefill_chunk_size: u64,
    #[prost(uint64, tag = "15")]
    pub page_tokens: u64,
    /// Absent or 0 resolves to 8.
    #[prost(uint32, tag = "16")]
    pub completion_token_capacity: u32,
    #[prost(uint64, optional, tag = "17")]
    pub reserve_bytes: Option<u64>,
    #[prost(message, repeated, tag = "18")]
    pub embedding_tables: Vec<EmbeddingTableDesc>,
    #[prost(message, repeated, tag = "19")]
    pub graphs: Vec<GraphContract>,
    #[prost(message, repeated, tag = "20")]
    pub startup_tuning: Vec<StartupTuningProgram>,
    #[prost(message, repeated, tag = "21")]
    pub tensors: Vec<TensorDescriptor>,
    #[prost(message, repeated, tag = "22")]
    pub core_parameters: Vec<CoreParameterSpec>,
    #[prost(message, optional, tag = "23")]
    pub speculative: Option<SpeculativeContract>,
}

// ============================================================================
// superalloy.core
// ============================================================================

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PayloadDescriptor {
    #[prost(bytes = "vec", tag = "1")]
    pub id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    pub nbytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum PayloadRole {
    Unspecified = 0,
    Weights = 1,
    TunedWeights = 2,
    InitialState = 3,
    Mtl4Archive = 4,
    Programs = 5,
    Frontend = 6,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PayloadSlice {
    #[prost(bytes = "vec", tag = "1")]
    pub payload_id: Vec<u8>,
    #[prost(uint64, tag = "2")]
    pub offset: u64,
    #[prost(uint64, tag = "3")]
    pub nbytes: u64,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PayloadUse {
    #[prost(message, optional, tag = "1")]
    pub slice: Option<PayloadSlice>,
    #[prost(enumeration = "PayloadRole", tag = "2")]
    pub role: i32,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PayloadLocation {
    #[prost(bytes = "vec", tag = "1")]
    pub payload_id: Vec<u8>,
    #[prost(string, tag = "2")]
    pub file: String,
    #[prost(string, tag = "3")]
    pub tensor: String,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct LocationSet {
    #[prost(uint32, tag = "1")]
    pub version: u32,
    #[prost(message, repeated, tag = "2")]
    pub locations: Vec<PayloadLocation>,
    #[prost(string, repeated, tag = "3")]
    pub available_deployments: Vec<String>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct PublisherMetadata {
    #[prost(string, tag = "1")]
    pub namespace: String,
    #[prost(string, tag = "2")]
    pub official_source: String,
    #[prost(bool, tag = "3")]
    pub development: bool,
    #[prost(string, tag = "4")]
    pub license_name: String,
    #[prost(string, tag = "5")]
    pub license_link: String,
    #[prost(uint32, tag = "6")]
    pub ranks: u32,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct FrontendAsset {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub payload: Option<PayloadUse>,
    #[prost(bytes = "vec", tag = "3")]
    pub sha256: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct DeploymentCommitment {
    #[prost(string, tag = "1")]
    pub deployment_id: String,
    #[prost(bytes = "vec", tag = "2")]
    pub body_digest: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct RankCommitment {
    #[prost(uint32, tag = "1")]
    pub rank: u32,
    #[prost(bytes = "vec", tag = "2")]
    pub body_digest: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct Allocation {
    #[prost(uint32, tag = "1")]
    pub id: u32,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(enumeration = "StorageClass", tag = "3")]
    pub storage_class: i32,
    #[prost(uint64, tag = "4")]
    pub nbytes: u64,
    #[prost(uint64, tag = "5")]
    pub alignment: u64,
    #[prost(message, optional, tag = "6")]
    pub sizing: Option<DynamicSizing>,
    #[prost(message, repeated, tag = "7")]
    pub relocations: Vec<TypedRelocation>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct Initializer {
    #[prost(uint32, tag = "1")]
    pub allocation_id: u32,
    #[prost(uint64, tag = "2")]
    pub destination_offset: u64,
    #[prost(message, optional, tag = "3")]
    pub source: Option<PayloadUse>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Enumeration, Serialize)]
#[repr(i32)]
pub enum ExecutableKind {
    Unspecified = 0,
    Mtl4Archive = 1,
    Program = 2,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct ExecutableResource {
    #[prost(uint64, tag = "1")]
    pub resource_id: u64,
    #[prost(enumeration = "ExecutableKind", tag = "2")]
    pub kind: i32,
    #[prost(message, optional, tag = "3")]
    pub stored: Option<PayloadSlice>,
    #[prost(uint64, tag = "4")]
    pub decoded_nbytes: u64,
    #[prost(uint32, tag = "5")]
    pub chunk_nbytes: u32,
    #[prost(bytes = "vec", repeated, tag = "6")]
    pub chunk_sha256: Vec<Vec<u8>>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct CoreBody {
    #[prost(uint32, tag = "1")]
    pub format_version: u32,
    #[prost(bytes = "vec", tag = "2")]
    pub core_id: Vec<u8>,
    #[prost(string, tag = "3")]
    pub model_identity: String,
    #[prost(string, tag = "4")]
    pub hardware_identity: String,
    #[prost(message, optional, tag = "5")]
    pub publisher: Option<PublisherMetadata>,
    #[prost(message, repeated, tag = "6")]
    pub payloads: Vec<PayloadDescriptor>,
    #[prost(message, repeated, tag = "7")]
    pub assets: Vec<FrontendAsset>,
    #[prost(message, repeated, tag = "8")]
    pub deployments: Vec<DeploymentCommitment>,
}

#[derive(Clone, PartialEq, Message, Serialize)]
pub struct DeploymentBody {
    #[prost(string, tag = "1")]
    pub deployment_id: String,
    #[prost(uint32, tag = "2")]
    pub tensor_parallel: u32,
    #[prost(message, optional, tag = "3")]
    pub contract: Option<ServingContract>,
    #[prost(message, repeated, tag = "4")]
    pub payloads: Vec<PayloadDescriptor>,
    #[prost(message, repeated, tag = "5")]
    pub ranks: Vec<RankCommitment>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct RankBody {
    #[prost(uint32, tag = "1")]
    pub rank: u32,
    #[prost(string, tag = "2")]
    pub deployment_id: String,
    #[prost(message, repeated, tag = "3")]
    pub allocations: Vec<Allocation>,
    #[prost(message, repeated, tag = "4")]
    pub initializers: Vec<Initializer>,
    #[prost(message, repeated, tag = "5")]
    pub payloads: Vec<PayloadDescriptor>,
    #[prost(message, repeated, tag = "6")]
    pub resources: Vec<ExecutableResource>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct ProtectedCore {
    #[prost(uint32, tag = "1")]
    pub version: u32,
    #[prost(bytes = "vec", tag = "2")]
    pub core_id: Vec<u8>,
    #[prost(bytes = "vec", tag = "3")]
    pub signer: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    pub core_body: Vec<u8>,
    #[prost(bytes = "vec", tag = "5")]
    pub core_signature: Vec<u8>,
    #[prost(message, repeated, tag = "6")]
    pub deployments: Vec<SignedDeployment>,
    #[prost(message, repeated, tag = "7")]
    pub ranks: Vec<SignedRank>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct SignedDeployment {
    #[prost(uint32, tag = "1")]
    pub index: u32,
    #[prost(bytes = "vec", tag = "2")]
    pub body: Vec<u8>,
    #[prost(bytes = "vec", tag = "3")]
    pub signature: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Message, Serialize)]
pub struct SignedRank {
    #[prost(uint32, tag = "1")]
    pub deployment: u32,
    #[prost(uint32, tag = "2")]
    pub rank: u32,
    #[prost(bytes = "vec", tag = "3")]
    pub body: Vec<u8>,
    #[prost(bytes = "vec", tag = "4")]
    pub signature: Vec<u8>,
}
