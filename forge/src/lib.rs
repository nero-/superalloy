//! `superalloy-forge`: Zero-Python Metal 4 serving runtime (1:1 mirror of Hyperflare's `helios`).
//!
//! Strictly ZERO Python, ZERO `MTL4Compiler`, ZERO shader source strings in serving paths,
//! ZERO environment-variable behavior toggles, and ZERO model/recipe policy branches.

pub mod error;
pub mod executor;
pub mod frontend;
pub mod limits;
pub mod metrics;
pub mod model;
pub mod ple_store;
pub mod program_format;
pub mod runtime;
pub mod scheduler;
pub mod server;

pub use error::ForgeError;
pub use executor::{
    validate_completion_frame, CompletedFrame, CompletionRecord, CompletionStatus, FrameTiming,
    PipeliningContext, PoisonState, ProgramExecutor, COMPLETION_FRAMES, COMPLETION_HEADER_WORDS,
};
pub use frontend::{
    apply_exif_orientation, decode_image_bytes, detect_output_start, is_tml_contract,
    pack_image_data_uris, parse_image_data_uri, parse_jpeg_exif_orientation, ChatMessage,
    ChatTemplate, CompiledGrammar, MessageCut, NativeTokenizer, OutputStart, PackedVisionInput,
    ParsedToolCall, ParserDelta, RenderedPrompt, RgbImage, StopConfig, StreamingOutputParser,
};
pub use limits::{
    parse_drain_on_shutdown, parse_duration, parse_pool_address, parse_pool_address_kind,
    parse_size, EmbeddingTableStorage, KvCacheLimit, MemoryLimit, PoolAddress,
    DEFAULT_DRAIN_ON_SHUTDOWN,
};
pub use metrics::ForgeMetrics;
pub use ple_store::{
    write_ple_shard, EmbeddingTableRuntimeConfig, EmbeddingTableShard, EmbeddingTableStore,
    PleHeader, MAX_PLE_STAGING_BYTES, PLE_ALIGNMENT_BYTES, PLE_MAGIC,
};
pub use model::{
    plan_dynamic_sizing, DynamicCacheSizing, LiveAllocation, ModelLoadConfig, NativeModel,
    PreparedProgram, TransportLayout, ALLOC_COMPLETION_RECORDS, ALLOC_FRAME_INDEX,
    ALLOC_SUBMISSION_SEQUENCE, DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT,
    METAL_DRIVER_MARGIN_BYTES, UMA_RUNTIME_HEADROOM_BYTES,
};
pub use program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
pub use runtime::{
    resolve_core_parameters, EngineConfig, EngineHandle, InferenceRequest, ModelInfo, StreamEvent,
};
pub use scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey, DEFAULT_ESTIMATE_TTL_NS};
pub use scheduler::policy::{PolicyConfig, PolicyPreset, ScheduledPlan, SelectionReason};
pub use scheduler::{
    ActiveRequestStageView, FinishReason, GeneratedBurst, PendingUmaSnapshot, RequestHandle,
    SchedulerRequest, UsefulWorkScheduler,
};
pub use server::{build_router, serve};
