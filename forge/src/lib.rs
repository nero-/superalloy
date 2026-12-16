//! `superalloy-forge`: Zero-Python Metal 4 serving runtime (1:1 mirror of Hyperflare's `helios`).
//!
//! Strictly ZERO Python, ZERO `MTL4Compiler`, ZERO shader source strings in serving paths,
//! ZERO environment-variable behavior toggles, and ZERO model/recipe policy branches.

pub mod error;
pub mod executor;
pub mod frontend;
pub mod metrics;
pub mod model;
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
    ChatMessage, ChatTemplate, CompiledGrammar, MessageCut, NativeTokenizer, ParsedToolCall,
    ParserDelta, RenderedPrompt, StopConfig, StreamingOutputParser,
};
pub use metrics::ForgeMetrics;
pub use model::{
    DynamicCacheSizing, LiveAllocation, ModelLoadConfig, NativeModel, PreparedProgram,
    TransportLayout, ALLOC_COMPLETION_RECORDS, ALLOC_FRAME_INDEX, ALLOC_SUBMISSION_SEQUENCE,
    DEFAULT_MIN_CACHED_TOKENS_PER_ACTIVE, DEFAULT_OPS_PER_CB_SPLIT, METAL_DRIVER_MARGIN_BYTES,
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
    ActiveRequestStageView, FinishReason, GeneratedBurst, RequestHandle, SchedulerRequest,
    UsefulWorkScheduler,
};
pub use server::{build_router, serve};
