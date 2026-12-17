//! Comprehensive end-to-end M1 integration suite for `superalloy-forge` on real Metal 4 hardware.
//!
//! Builds a real Ed25519-signed `ingot` containing a real compiled MSL 4.1 (`MTLLanguageVersion4_1`)
//! fat `.mtl4archive` binary, loads it through `NativeModel::load` (ZERO `QuenchCompiler`!),
//! executes on the M5 Pro GPU via `ProgramExecutor` + `UsefulWorkScheduler` + P-core worker,
//! and verifies every HTTP / SSE / WebSocket / grammar / UTF-8 / fail-stop / drain gate.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ed25519_dalek::SigningKey;
use futures_util::{SinkExt, StreamExt};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use superalloy_forge::frontend::{
    ChatMessage, ChatTemplate, CompiledGrammar, NativeTokenizer, OutputStart, StopConfig,
    StreamingOutputParser,
};
use superalloy_forge::program_format::{
    PipelineSpec, SerializedProgram, SerializedProgramBundle, SymbolicArg, SymbolicOp,
    PROGRAM_BUNDLE_VERSION,
};
use superalloy_forge::scheduler::cost::{CostCatalog, EstimateFreshness, GraphCostKey};
use superalloy_forge::scheduler::learning::optimistic_survival;
use superalloy_forge::scheduler::policy::{PolicyConfig, PolicyPreset};
use superalloy_forge::scheduler::refresh::RefreshLedgers;
use superalloy_forge::scheduler::rounds::{allocate_causal_frontier, SpeculativeLaneInput};
use superalloy_forge::scheduler::speculation::{AcceptanceProfile, PopulationPrior};
use superalloy_forge::scheduler::{SchedulerRequest, UsefulWorkScheduler};
use superalloy_forge::{
    build_router, validate_completion_frame, CompletionRecord, CompletionStatus, EngineConfig,
    EngineHandle, ModelLoadConfig, NativeModel, PipeliningContext, PoisonState, ProgramExecutor,
    ALLOC_COMPLETION_RECORDS, ALLOC_FRAME_INDEX, ALLOC_SUBMISSION_SEQUENCE,
    COMPLETION_HEADER_WORDS,
};
use superalloy_ingot::proto::*;
use superalloy_ingot::{
    encode_executable, sha256_bytes, sign_protected_core, write_packed_ingot, NamedPayload,
    PublisherProfile, PublisherTrustStore, VerifiedCore, SUPPORTED_PAYLOAD_FORMAT_VERSION,
};
use superalloy_quench::Device;
use superalloy_temper::{
    CacheGeometry as TemperCacheGeometry, DiskStoreConfig, HostStoreBuilder, PagePlaneSpec,
    StoreConfig,
};
use tokio::net::TcpListener;
use tokio_tungstenite::tungstenite::Message as TungMessage;
use tower::ServiceExt;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "superalloy_forge_test_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

struct TempCleanup(PathBuf);
impl Drop for TempCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Real MSL 4.1 test kernels compiled strictly during test-fixture creation into an `.mtl4archive`.
/// Runtime serving (`superalloy-forge`) NEVER sees this source and NEVER invokes `QuenchCompiler`.
const TEST_FIXTURE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void startup_tune_probe(
    device uint* tuned_out [[buffer(0)]],
    device int* status_out [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0) {
        tuned_out[0] = 0x5A5A1234u;
        status_out[0] = 0;
    }
}

// Synthetic ABI 6 serving kernel writing valid `int64[2, C, 16 + T]` completion records
// directly on the M5 Pro GPU using the relocated weights table (containing our token script)
// and per-lane request metadata.
kernel void synthetic_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device uint* scratch_buf [[buffer(6)]],
    device ulong* step_counters [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    // C = 4, T = 8 -> stride = 24 int64 words per lane, 96 words per frame.
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    // Exercise scratch writes (never reading uninitialized scratch; safe under 0x7FC0_DEAD poison).
    scratch_buf[tid] = tid + 1u;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }

    if (slot <= 0) {
        completion_records[base + 5] = 0; // Inactive
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    // Read scripted token count & tokens from `token_script` (format: [len, tok0, tok1, ...]).
    uint script_len = token_script[0];
    ulong counter = step_counters[tid];
    // Reset counter if generation changed (stored in upper half of step_counters[C + tid]).
    if (step_counters[C + tid] != ulong(gen)) {
        counter = 0;
        step_counters[C + tid] = ulong(gen);
    }

    uint tok_idx = uint(counter % max(script_len, 1u));
    uint tok = token_script[1u + tok_idx];
    counter += 1;
    step_counters[tid] = counter;

    long status = (counter >= ulong(script_len)) ? 2 : 1; // StoppedEos when script finishes, else Running

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = status;
    completion_records[base + 6] = 0;  // error_code
    completion_records[base + 7] = 0;  // reserved_7
    completion_records[base + 8] = 1;  // emitted_count
    completion_records[base + 9] = 0;  // offered_drafts
    completion_records[base + 10] = 0; // accepted_drafts
    completion_records[base + 11] = 0; // copy_offered_mask
    completion_records[base + 12] = -1; // contract_reserved
    completion_records[base + 13] = -1; // draft_cache_consumed
    completion_records[base + 14] = 0;  // reserved_14
    completion_records[base + 15] = 1;  // verification_width
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}
"#;

/// Build a real signed packed `ingot` on disk with a real compiled MSL 4.1 `.mtl4archive`.
fn build_real_metal4_ingot(
    dir: &PathBuf,
    script_bytes: &[u8],
) -> (PathBuf, PublisherTrustStore, String) {
    // 1. Compile real MSL 4.1 archive via `quench::Compiler` (preparation phase ONLY).
    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(TEST_FIXTURE_MSL, None)
        .expect("compile MSL 4.1 fixture");
    let _p0 = comp
        .build_pipeline(&lib, "startup_tune_probe", "startup_tune_probe", 0, false)
        .expect("build startup_tune_probe");
    let _p1 = comp
        .build_pipeline(&lib, "synthetic_step", "synthetic_step", 0, false)
        .expect("build synthetic_step");
    let archive_tmp = dir.join("fixture.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // 2. Build token script payload (16 KiB-aligned weight tensor).
    // Layout: u32 script_len, followed by u32 token IDs (each byte of `script_bytes` is its byte token ID).
    let mut weight_buf = vec![0u8; 16_384];
    let len_u32 = script_bytes.len() as u32;
    weight_buf[0..4].copy_from_slice(&len_u32.to_le_bytes());
    for (i, &b) in script_bytes.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&u32::from(b).to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);

    // 3. Encode `.mtl4archive` and `SerializedProgramBundle` as signed `ExecutableResource`s.
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    // Allocation IDs:
    // 1: PersistentWeights (token_script, 16 KiB)
    // 2: RetainedStorage (executor.frame_index, 256 B)
    // 3: RetainedStorage (executor.submission_sequence, 256 B)
    // 4: RetainedStorage (request_slots, 256 B)
    // 5: RetainedStorage (request_gens, 256 B)
    // 6: RetainedStorage (executor.completion_records, 2 * 4 * 24 * 8 = 1536 -> 4096 B)
    // 7: ScratchArena (scratch, 16 KiB)
    // 8: RetainedStorage (step_counters, 1024 B)
    // 9: RetainedStorage (dynamic STATE_ROWS, unit 1024 B)
    // 10: RetainedStorage (dynamic KV_PAGES K plane, unit 4096 B)
    // 11: RetainedStorage (dynamic KV_PAGES V plane, unit 4096 B)
    // 12: RetainedStorage (startup_tune output, 256 B)
    // 13: RetainedStorage (startup_tune status, 256 B)
    // 14: RetainedStorage (relocation_table, 256 B — patched via TypedRelocation to alloc 1!)
    // 15: RetainedStorage (grammar_mask, 256 B)
    let step_bindings = vec![
        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 6, allocation_id: 7, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 7, allocation_id: 8, byte_offset: 0 },
    ];
    let step_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 1,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: step_bindings,
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "startup_tune_probe".to_string(),
                archive_label: "startup_tune_probe".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "synthetic_step".to_string(),
                archive_label: "synthetic_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "tune_startup".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [1, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: vec![
                        SymbolicArg::BufferOffset { slot: 0, allocation_id: 12, byte_offset: 0 },
                        SymbolicArg::BufferOffset { slot: 1, allocation_id: 13, byte_offset: 0 },
                    ],
                }],
            },
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![step_op.clone()],
            },
            SerializedProgram {
                name: "decode_b4".to_string(),
                ops: vec![step_op],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize program bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let common_inputs = vec![
        ValueBinding {
            allocation_id: 2,
            byte_offset: 0,
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 3,
            byte_offset: 0,
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 4,
            byte_offset: 0,
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 5,
            byte_offset: 0,
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 15,
            byte_offset: 0,
            source: ValueSource::GrammarMask as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
    ];

    let serving = ServingContract {
        model_id: "org/synthetic-metal4-test".to_string(),
        identity: "synthetic-metal4-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![256],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(42),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: Some(SamplingRanges {
                temperature: Some(SamplingFloatRange {
                    min: Some(0.05),
                    max: Some(2.0),
                }),
                top_k: Some(SamplingIntRange {
                    min: Some(0),
                    max: Some(128),
                }),
                top_p: Some(SamplingFloatRange {
                    min: Some(0.1),
                    max: Some(1.0),
                }),
                min_p: None,
                repetition_penalty: None,
                presence_penalty: None,
                frequency_penalty: None,
            }),
        }),
        vision: Some(VisionCapacity::text_only()),
        frontend: Some(FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::XmlFunctionCall as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines: 1,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
        }),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 64,
            planes: vec![
                PagePlane {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 4096,
                },
                PagePlane {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 4096,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "final_hidden".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 256,
        page_tokens: 64,
        completion_token_capacity: 0, // resolves to 8
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![TunedBinding {
                    allocation_id: 12,
                    tuning_program: "tune_startup".to_string(),
                }],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b4".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 4,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![StartupTuningProgram {
            name: "tune_startup".to_string(),
            output_allocations: vec![12],
            status_allocation_id: 13,
            status_offset: 0,
        }],
        tensors: vec![],
        core_parameters: vec![CoreParameterSpec {
            name: "steering_scale".to_string(),
            default_value: 0.0,
            min_value: 0.0,
            max_value: 1.0,
            affects_prefix_cache: true,
            parameter_index: 0,
        }],
        speculative: None,
    };

    let allocations = vec![
        Allocation {
            id: 1,
            name: "weights.script".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 16_384,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 2,
            name: ALLOC_FRAME_INDEX.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 3,
            name: ALLOC_SUBMISSION_SEQUENCE.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 4,
            name: "retained.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "retained.request_gens".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 6,
            name: ALLOC_COMPLETION_RECORDS.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 7,
            name: "scratch.arena".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: 16_384,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 8,
            name: "retained.step_counters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 1024,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 9,
            name: "continuation.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 1024,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.layer0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 1024,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 12,
            name: "retained.tuned_out".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 13,
            name: "retained.tune_status".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 14,
            name: "retained.reloc_table".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![TypedRelocation {
                offset: 0,
                target_allocation_id: 1,
                target_offset: 64,
                kind: RelocationKind::GpuAddress64 as i32,
            }],
        },
        Allocation {
            id: 15,
            name: "retained.grammar_mask".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-tp1".to_string(),
        allocations,
        initializers: vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: weight_id.to_vec(),
                    offset: 0,
                    nbytes: 16_384,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }],
        payloads: vec![
            PayloadDescriptor {
                id: weight_id.to_vec(),
                nbytes: weight_buf.len() as u64,
            },
            PayloadDescriptor {
                id: enc_archive.payload_id.to_vec(),
                nbytes: enc_archive.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
        resources: vec![enc_archive.resource, enc_prog.resource],
    };

    let dep_body = DeploymentBody {
        deployment_id: "apple10-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };

    let namespace = "superalloy-test".to_string();
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x55; 32],
        model_identity: "synthetic-metal4-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: namespace.clone(),
            official_source: "https://example.invalid/superalloy-test/synthetic".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };

    let key = SigningKey::from_bytes(&[0x2Au8; 32]);
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).expect("sign");

    let ingot_path = dir.join("synthetic.safetensors");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-tp1".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.script".to_string(),
                bytes: &weight_buf,
            },
            NamedPayload {
                payload_id: enc_archive.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.archive".to_string(),
                bytes: &enc_archive.compressed_bytes,
            },
            NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program".to_string(),
                bytes: &enc_prog.compressed_bytes,
            },
        ],
    )
    .expect("write_packed_ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: namespace.clone(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");

    (ingot_path, trust, namespace)
}

#[test]
fn native_model_zero_jit_relocations_poison_scratch_sleep_wake_and_zero_alloc_drift() {
    let dir = temp_dir("native_model");
    let _cleanup = TempCleanup(dir.clone());

    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, b"Hi!");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, true).expect("authorize core");

    let cfg = ModelLoadConfig {
        cache_dir: dir.join("verified_cache"),
        poison_scratch: true,
        ..ModelLoadConfig::default()
    };
    let mut model = NativeModel::load(&authorized, cfg).expect("NativeModel::load zero-JIT");

    // 1. Verify zero-copy mmap was used for 16 KiB-aligned PersistentWeights!
    assert!(model.allocation(1).unwrap().zero_copy_mmap);
    // 2. Verify StartupTuning ran once on GPU and wrote 0x5A5A1234 + status 0!
    let tuned_words: Vec<u32> = model.allocation(12).unwrap().buffer.read_vec(1).unwrap();
    assert_eq!(tuned_words[0], 0x5A5A_1234);
    // 3. Verify TypedRelocation patched live 64-bit GPU address of alloc 1 + 64 into alloc 14!
    let expected_addr = model.allocation(1).unwrap().buffer.gpu_address() + 64;
    let reloc_words: Vec<u64> = model.allocation(14).unwrap().buffer.read_vec(1).unwrap();
    assert_eq!(reloc_words[0], expected_addr);
    // 4. Verify zero-recapture sleep/wake & cache reset (`#905`, `#935`).
    model.sleep().expect("sleep");
    assert!(model.is_sleeping());
    model.wake().expect("wake");
    assert!(!model.is_sleeping());
    model.reset_cache();
    model.verify_null_state_row_zero().expect("null row 0 zero");

    let res_bytes_before = model.residency_allocated_bytes();

    // 5. Execute real GPU steps with `--poison-scratch` active and verify 0 B residency drift.
    let poison = PoisonState::new();
    let constrained_max = std::sync::Arc::new(AtomicU64::new(0));
    let mut exec =
        ProgramExecutor::new(model, poison.clone(), constrained_max.clone()).expect("executor");

    // Activate lane 0 (slot 1, gen 1).
    exec.model_mut()
        .allocation_mut(4)
        .unwrap()
        .buffer
        .write_slice(&[1i32, 0, 0, 0])
        .unwrap();
    exec.model_mut()
        .allocation_mut(5)
        .unwrap()
        .buffer
        .write_slice(&[1i64, 0, 0, 0])
        .unwrap();

    let decode_idx = exec.model().program_index("decode_b1").unwrap();
    for step in 0..3 {
        let fence = exec
            .submit(
                decode_idx,
                PipeliningContext {
                    has_active_grammar: true,
                    ..Default::default()
                },
            )
            .expect("submit decode");
        let done = exec
            .wait_next_completion(5_000)
            .expect("wait")
            .expect("completed frame");
        assert_eq!(done.fence, fence);
        assert_eq!(done.records[0].emitted_count, 1);
        assert_eq!(done.records[0].tokens[0], u32::from(b"Hi!"[step]));
        if step == 2 {
            assert_eq!(done.records[0].status, CompletionStatus::StoppedEos);
        }
    }

    assert_eq!(constrained_max.load(Ordering::Acquire), 1);
    assert_eq!(
        exec.model().residency_allocated_bytes(),
        res_bytes_before,
        "steady-state residency must have 0 B drift"
    );
    assert!(exec.shutdown_drain(Duration::from_secs(5)));
}

#[test]
fn executor_pipelining_rules_and_abi6_validation() {
    // Unconstrained Decode & Speculative allow inflight = 2.
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Decode),
            ..Default::default()
        }
        .max_inflight(),
        2
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Speculative),
            ..Default::default()
        }
        .max_inflight(),
        2
    );
    // Grammar constraint, host stops, Prefill, Mixed, unknown cost, phase transition enforce 1!
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Decode),
            has_active_grammar: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Speculative),
            has_host_stops: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Prefill),
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    assert_eq!(
        PipeliningContext {
            program_kind: Some(ProgramKind::Prefill),
            is_phase_transition: true,
            ..Default::default()
        }
        .max_inflight(),
        1
    );
    for kind in [
        ProgramKind::TerminalPrefill,
        ProgramKind::Mixed,
        ProgramKind::Resume,
        ProgramKind::Init,
        ProgramKind::Restore,
        ProgramKind::Snapshot,
    ] {
        assert_eq!(
            PipeliningContext {
                program_kind: Some(kind),
                ..Default::default()
            }
            .max_inflight(),
            1
        );
    }

    // ABI 6 completion record validation catches bad sequence, bad reserved, and OOB token IDs.
    let stride = COMPLETION_HEADER_WORDS + 8;
    let mut words = vec![0i64; 2 * stride];
    let good = CompletionRecord {
        lane: 0,
        generation: 1,
        submission_sequence: 7,
        consumed_tokens: 10,
        generated_tokens: 1,
        token_id: 42,
        status: CompletionStatus::Running,
        error_code: 0,
        emitted_count: 1,
        offered_drafts: 0,
        accepted_drafts: 0,
        copy_offered_mask: 0,
        draft_cache_consumed: -1,
        verification_width: 1,
        tokens: vec![42],
    };
    good.encode_into(8, &mut words[0..stride]);
    words[stride + 5] = 0; // lane 1 inactive
    let parsed = validate_completion_frame(&words, 2, 8, 7, 100).expect("valid ABI 6");
    assert_eq!(parsed[0].tokens, vec![42]);

    // Wrong sequence rejected
    assert!(validate_completion_frame(&words, 2, 8, 8, 100).is_err());
    // Out-of-vocab token rejected
    let mut bad_tok = words.clone();
    bad_tok[16] = 100;
    assert!(validate_completion_frame(&bad_tok, 2, 8, 7, 100).is_err());
    // Non-zero reserved_7 rejected
    let mut bad_res = words.clone();
    bad_res[7] = 1;
    assert!(validate_completion_frame(&bad_res, 2, 8, 7, 100).is_err());
}

#[test]
fn scheduler_median9_ledgers_speculation_preemption_and_temper_integration() {
    // 1. Median-of-9 + 30 s staleness TTL
    let mut costs = CostCatalog::new(30_000_000_000);
    let key = GraphCostKey {
        kind: ProgramKind::Decode,
        batch_capacity: 1,
        token_capacity: 1,
        draft_tokens: 0,
        prefill_capacity: 0,
        packed_token_capacity: 0,
    };
    costs.register(key);
    assert_eq!(costs.freshness(&key, 0), EstimateFreshness::Unknown);
    for (i, sample) in [100u64, 500, 120, 110, 130, 900, 115, 125, 105]
        .iter()
        .enumerate()
    {
        costs.observe(key, *sample * 1_000_000, 0, (i as u64 + 1) * 1_000_000);
    }
    // Sorted: 100, 105, 110, 115, [120], 125, 130, 500, 900 -> median = 120 ms!
    assert_eq!(costs.get(&key).unwrap().estimated_duration_ns, 120_000_000);
    assert_eq!(
        costs.freshness(&key, 10_000_000_000),
        EstimateFreshness::Fresh
    );
    // Past 30 s TTL -> Stale, but measured cost is NEVER forgotten!
    assert_eq!(
        costs.freshness(&key, 40_000_000_000),
        EstimateFreshness::Stale
    );
    assert_eq!(costs.get(&key).unwrap().estimated_duration_ns, 120_000_000);

    // 2. Funded ledgers: 0.002/0.998 timing refresh & 0.01/0.99 acceptance learning
    let mut ledgers = RefreshLedgers::new();
    ledgers.record_ordinary(600_000_000, 600_000_000); // 600 ms -> acceptance reaches 5 ms cap!
    assert!(ledgers.can_probe_acceptance());
    assert!(!ledgers.can_refresh_timing());
    ledgers.record_ordinary(2_500_000_000, 2_500_000_000); // timing reaches 5 ms cap -> takes precedence!
    assert!(ledgers.can_refresh_timing());
    assert!(!ledgers.can_probe_acceptance());
    ledgers.timing.start_episode();
    ledgers.timing.finish_episode(12_000_000); // incurs -7 ms debt
    ledgers.on_idle(); // preserves debt, clears positive acceptance credit!
    assert!(ledgers.timing.credit_ns() < 0.0);
    assert_eq!(ledgers.acceptance.credit_ns(), 0.0);

    // 3. UCB optimistic survival & causal frontier allocation
    assert!(optimistic_survival(0.5, 2.0) > 0.5);
    let pop = PopulationPrior::new();
    let lane_a = SpeculativeLaneInput {
        request_index: 0,
        slot: 1,
        ceiling: 4,
        output_token_price: 64.0,
        delivery_and_age_value: 10.0,
        profile: AcceptanceProfile::from_population(&pop),
    };
    let lane_b = SpeculativeLaneInput {
        request_index: 1,
        slot: 2,
        ceiling: 4,
        output_token_price: 64.0,
        delivery_and_age_value: 10.0,
        profile: AcceptanceProfile::from_population(&pop),
    };
    let alloc = allocate_causal_frontier(&[&lane_a, &lane_b], 5, 1.0);
    assert_eq!(alloc.total_target_rows, 5);
    assert_eq!(alloc.lanes, vec![(0, 3), (1, 2)]);

    // 4. Head-of-line-nonblocking admission + preemption + temper NVMe DiskStore wiring
    let dir = temp_dir("sched_temper");
    let _cleanup = TempCleanup(dir.clone());
    let geo = TemperCacheGeometry {
        ranks: 1,
        page_tokens: 64,
        planes: vec![
            PagePlaneSpec {
                name: "kv.k".to_string(),
                unit_bytes: 4096,
            },
            PagePlaneSpec {
                name: "kv.v".to_string(),
                unit_bytes: 4096,
            },
        ],
        row_plane_name: "continuation.rows".to_string(),
        row_bytes: 1024,
    };
    let offload_id = superalloy_temper::OffloadIdentity::derive(
        "org/sched-test",
        superalloy_temper::StateMode::Ordinary,
    );
    let host_store = HostStoreBuilder::build(
        StoreConfig {
            memory_bytes: 0,
            allow_non_uma_memory_store: false,
            disk: Some(DiskStoreConfig {
                base_dir: dir.clone(),
                disk_limit_bytes: 32 * 1024 * 1024,
                max_wave_pages: 16,
                max_inflight_writes: 4,
            }),
        },
        offload_id,
        geo,
    )
    .expect("build temper store");

    let graphs = vec![
        GraphContract {
            name: "terminal_prefill_256".to_string(),
            kind: ProgramKind::TerminalPrefill as i32,
            batch_capacity: 1,
            token_capacity: 256,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        },
        GraphContract {
            name: "decode_b2".to_string(),
            kind: ProgramKind::Decode as i32,
            batch_capacity: 2,
            token_capacity: 1,
            prefill_capacity: 0,
            draft_tokens: None,
            verify_tokens: None,
            packed_token_capacity: 0,
            state_rows_per_request: 1,
            inputs: vec![],
            state: vec![],
            draft_cursor: None,
            embedding_tables: vec![],
            tuned_bindings: vec![],
            arg_bindings: vec![],
        },
    ];
    let mut sched = UsefulWorkScheduler::new(
        "org/sched-test",
        &graphs,
        2,
        1024,
        64,
        8192,
        1024,
        8, // Only 8 KV pages total!
        3,
        8,
        16,
        PolicyConfig::for_preset(PolicyPreset::Balanced),
        host_store,
    )
    .expect("scheduler");

    // Request 1 takes 5 pages (256 prompt -> 4 + 1 output = 5 pages).
    // Request 2 wants 5 pages (blocked!), Request 3 wants 2 pages (MUST bypass HoL block!).
    sched
        .enqueue_request(SchedulerRequest {
            id: 1,
            prompt_tokens: vec![1; 256],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 1,
            sampling: None,
            core_parameters: Vec::new(),
            constrained: false,
            has_host_stops: false,
            arrival_ns: 0,
        })
        .unwrap();
    sched
        .enqueue_request(SchedulerRequest {
            id: 2,
            prompt_tokens: vec![2; 256],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 2,
            sampling: None,
            core_parameters: Vec::new(),
            constrained: false,
            has_host_stops: false,
            arrival_ns: 1,
        })
        .unwrap();
    sched
        .enqueue_request(SchedulerRequest {
            id: 3,
            prompt_tokens: vec![3; 32],
            message_cuts: Vec::new(),
            max_output_tokens: 16,
            seed: 3,
            sampling: None,
            core_parameters: Vec::new(),
            constrained: false,
            has_host_stops: false,
            arrival_ns: 2,
        })
        .unwrap();

    sched.advance_to(1_000).unwrap();
    // Request 1 (5 pages) AND Request 3 (2 pages) admitted; Request 2 waits without blocking #3!
    assert_eq!(sched.active_count(), 2);
    assert_eq!(sched.queued_count(), 1);
    sched.drain_temper(Duration::from_secs(2)).unwrap();
}

#[test]
fn frontend_utf8_retraction_free_streaming_reasoning_tools_stops_and_grammar() {
    let fc = FrontendContract {
        tools: Some(ToolParser {
            kind: ToolParserKind::XmlFunctionCall as i32,
            wrapping_newlines: 1,
            tag_separator: "\n".to_string(),
        }),
        reasoning: Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags as i32,
            open: "<think>".to_string(),
            close: "</think>".to_string(),
            wrapping_newlines: 1,
            terminal_markers: vec![],
        }),
        image_preprocessor: None,
        image_layout: None,
        position_dimensions: 1,
        assistant_marker: String::new(),
        message_end_markers: vec![],
    };

    // Stream byte-by-byte across multi-byte UTF-8 (`🦀` = 4 B, `你好` = 6 B), split `<think>` tags,
    // split `<tool_call>` JSON envelope, and a string stop `"STOP_HERE"`!
    let full = "<think>plan 🦀</think>Hi 你好!<tool_call>{\"name\":\"calc\",\"arguments\":{\"x\":7}}</tool_call>tailSTOP_HEREignored";
    let stops = StopConfig::new(vec![], vec!["STOP_HERE".to_string()]).unwrap();
    let mut parser = StreamingOutputParser::from_contract(
        Some(&fc),
        false,
        stops,
        OutputStart::Content,
        None,
    );

    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tools = Vec::new();
    for &b in full.as_bytes() {
        let d = parser.push_token(u32::from(b), &[b]).unwrap();
        assert!(!d.content.contains('\u{FFFD}'), "UTF-8 replacement leaked!");
        assert!(
            !d.reasoning.contains('\u{FFFD}'),
            "UTF-8 replacement leaked in reasoning!"
        );
        content.push_str(&d.content);
        reasoning.push_str(&d.reasoning);
        tools.extend(d.tool_calls);
        if d.matched_stop {
            break;
        }
    }
    let tail = parser.finish().unwrap();
    content.push_str(&tail.content);
    reasoning.push_str(&tail.reasoning);
    tools.extend(tail.tool_calls);

    assert_eq!(reasoning, "plan 🦀");
    assert_eq!(content, "Hi 你好!tail");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "calc");
    assert_eq!(tools[0].arguments, "{\"x\":7}");

    // Strict JSON-schema grammar compiler & token bitmask test
    let schema = json!({
        "type": "object",
        "properties": {
            "x": {"type": "integer", "minimum": 1, "maximum": 10}
        },
        "required": ["x"],
        "additionalProperties": false
    });
    let tok = NativeTokenizer::byte_fallback(300, vec![256]);
    let mut grammar = CompiledGrammar::from_json_schema(schema).unwrap();
    let mask0 = grammar.compute_token_mask(&tok);
    // At start of an object schema, '{' (0x7B) is allowed, '[' (0x5B) and 'a' (0x61) are forbidden!
    let is_allowed = |mask: &[u32], byte: u8| -> bool {
        let id = byte as usize;
        (mask[id / 32] & (1u32 << (id % 32))) != 0
    };
    assert!(is_allowed(&mask0, b'{'));
    assert!(!is_allowed(&mask0, b'['));
    assert!(!is_allowed(&mask0, b'a'));
    assert!(!grammar.is_complete());

    for &b in br#"{"x":7}"# {
        grammar.advance_bytes(&[b]).unwrap();
    }
    assert!(grammar.is_complete());
    // Out-of-range value rejected by schema!
    let mut bad_g = CompiledGrammar::from_json_schema(json!({
        "type": "object",
        "properties": {"x": {"type": "integer", "maximum": 5}},
        "required": ["x"]
    }))
    .unwrap();
    assert!(bad_g.advance_bytes(br#"{"x":99}"#).is_err());

    // Exact message cuts via ChatTemplate
    let tmpl = ChatTemplate::new(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}".to_string(),
    )
    .unwrap();
    let rendered = tmpl
        .render_with_cuts(
            &[
                ChatMessage {
                    role: "system".into(),
                    content: "sys".into(),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                },
                ChatMessage {
                    role: "user".into(),
                    content: "hi".into(),
                    reasoning_content: None,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                },
            ],
            None,
            true,
            &tok,
        )
        .unwrap();
    assert!(rendered.message_cuts.len() >= 2);
}

#[tokio::test]
async fn e2e_real_metal4_http_sse_ws_grammar_poison_and_drain() {
    let dir = temp_dir("http_e2e");
    let _cleanup = TempCleanup(dir.clone());

    // Script valid JSON containing a 4-byte UTF-8 emoji (`🦀`) so it works for BOTH
    // UTF-8 streaming tests AND strict JSON-schema grammar tests!
    let script = r#"{"msg":"ok 🦀"}"#.as_bytes();
    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, script);
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, true).expect("authorize core");

    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            poison_scratch: true,
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load");
    let tok = NativeTokenizer::from_authorized_core(&authorized, 512, vec![256]).unwrap();
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();

    let engine = EngineHandle::start(
        model,
        tok,
        tmpl,
        None,
        EngineConfig {
            queue_capacity: 16,
            policy: PolicyConfig::balanced(),
            api_key: Some("secret-token".to_string()),
            drain_timeout: Duration::from_secs(5),
            ..EngineConfig::default()
        },
    )
    .expect("EngineHandle::start");

    let app = build_router(engine.clone());

    // 1. GET /health -> 200 OK
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 2. Auth gate: missing API key -> 401 Unauthorized
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

    // 3. GET /v1/models, /v1/models/{model}, /api/tags, POST /api/show with Bearer auth -> 200
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value = serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["data"][0]["id"], "org/synthetic-metal4-test");

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/tags")
                .header("authorization", "Bearer secret-token")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/show")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(json!({"model": "org/synthetic-metal4-test"}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // 4. temperature == 0.0 -> 400 Bad Request
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": 0.0
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

    // 5. POST /v1/chat/completions (JSON + strict JSON-schema grammar + return_token_ids/timestamps)
    let resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "say ok"}],
                        "temperature": 0.7,
                        "return_token_ids": true,
                        "return_token_timestamps": true,
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "reply",
                                "schema": {
                                    "type": "object",
                                    "properties": {"msg": {"type": "string"}},
                                    "required": ["msg"]
                                }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let chat_json: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(chat_json["choices"][0]["message"]["content"], r#"{"msg":"ok 🦀"}"#);
    assert!(!chat_json["choices"][0]["token_ids"].as_array().unwrap().is_empty());
    assert!(!chat_json["choices"][0]["token_timestamps"].as_array().unwrap().is_empty());

    // Verify `superalloy_constrained_max_inflight 1` in Prometheus `/metrics`!
    let metrics_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text =
        String::from_utf8(metrics_resp.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(
        metrics_text.contains("superalloy_constrained_max_inflight 1"),
        "expected superalloy_constrained_max_inflight 1 in metrics:\n{metrics_text}"
    );
    assert!(metrics_text.contains("superalloy_executor_poisoned 0"));

    // 6. POST /v1/chat/completions SSE (retraction-free UTF-8 + delayed role + [DONE])
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "stream"}],
                        "stream": true,
                        "temperature": 0.7
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text =
        String::from_utf8(sse_resp.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(sse_text.contains("\"role\":\"assistant\""));
    assert!(sse_text.contains("🦀"), "multi-byte UTF-8 emoji must stream cleanly: {sse_text}");
    assert!(!sse_text.contains('\u{FFFD}'));
    assert!(sse_text.contains("data: [DONE]"));

    // 7. POST /v1/completions
    let cmpl_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"prompt": "hello", "temperature": 0.8}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cmpl_resp.status(), StatusCode::OK);

    // 8. POST /v1/messages & POST /v1/messages/count_tokens
    let cnt_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("x-api-key", "secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "count me"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(cnt_resp.status(), StatusCode::OK);
    let cnt_json: Value =
        serde_json::from_slice(&cnt_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(cnt_json["input_tokens"].as_u64().unwrap() > 0);

    let msg_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("x-api-key", "secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 32})
                        .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(msg_resp.status(), StatusCode::OK);
    let msg_json: Value =
        serde_json::from_slice(&msg_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(msg_json["content"][0]["text"], r#"{"msg":"ok 🦀"}"#);

    // 9. POST /v1/responses SSE + real WebSocket `GET /v1/responses` over live TCP listener!
    let resp_sse = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"input": "ws test", "stream": true}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_sse.status(), StatusCode::OK);
    let resp_sse_text =
        String::from_utf8(resp_sse.into_body().collect().await.unwrap().to_bytes().to_vec())
            .unwrap();
    assert!(resp_sse_text.contains("response.created"));
    assert!(resp_sse_text.contains("response.completed"));

    // Spawn real TCP listener for WebSocket `/v1/responses` test.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_app = build_router(engine.clone());
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, ws_app).await;
    });

    let ws_req = tokio_tungstenite::tungstenite::http::Request::builder()
        .uri(format!("ws://{addr}/v1/responses"))
        .header("host", addr.to_string())
        .header("authorization", "Bearer secret-token")
        .header("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==")
        .header("sec-websocket-version", "13")
        .header("connection", "Upgrade")
        .header("upgrade", "websocket")
        .body(())
        .unwrap();
    let (mut ws_stream, _) = tokio_tungstenite::connect_async(ws_req)
        .await
        .expect("connect WS /v1/responses");
    ws_stream
        .send(TungMessage::Text(
            json!({"type": "response.create", "response": {"input": "hello ws"}})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();

    let mut saw_completed = false;
    while let Some(Ok(frame)) = ws_stream.next().await {
        if let TungMessage::Text(txt) = frame {
            let v: Value = serde_json::from_str(&txt).unwrap();
            if v["type"] == "response.completed" {
                assert_eq!(v["response"]["output_text"], r#"{"msg":"ok 🦀"}"#);
                saw_completed = true;
                break;
            }
        }
    }
    assert!(saw_completed, "WebSocket /v1/responses must emit response.completed");
    let _ = ws_stream.close(None).await;
    server_task.abort();

    // 9b. HTTP `core_parameters` validation across all 4 endpoints:
    //     valid 0.0 / 0.5 / 1.0 -> 200 OK; out-of-range 1.5 -> 400; unknown name -> 400.
    for val in [0.0f32, 0.5, 1.0] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("authorization", "Bearer secret-token")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "messages": [{"role": "user", "content": "hi"}],
                            "core_parameters": {"steering_scale": val}
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "valid steering_scale={val} must succeed");
    }

    let bad_range_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_range_chat.status(), StatusCode::BAD_REQUEST);

    let unknown_param_chat = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"unknown_param": 0.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(unknown_param_chat.status(), StatusCode::BAD_REQUEST);

    let ok_completions = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "hello",
                        "core_parameters": {"steering_scale": 0.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_completions.status(), StatusCode::OK);

    let bad_completions = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "prompt": "hello",
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_completions.status(), StatusCode::BAD_REQUEST);

    let bad_responses = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "input": "hello",
                        "core_parameters": {"unknown_param": 0.1}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_responses.status(), StatusCode::BAD_REQUEST);

    let ok_messages = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.0}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(ok_messages.status(), StatusCode::OK);

    let bad_messages = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "core_parameters": {"steering_scale": 1.5}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(bad_messages.status(), StatusCode::BAD_REQUEST);

    // 10. Gate G7: Permanent `Poisoned` fail-stop -> /health 503, inference 500, metrics poisoned=1!
    engine.inject_fault("synthetic GPU fault injection");
    let health_poisoned = app
        .clone()
        .oneshot(Request::builder().uri("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health_poisoned.status(), StatusCode::SERVICE_UNAVAILABLE);

    let chat_poisoned = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("authorization", "Bearer secret-token")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({"messages": [{"role": "user", "content": "after poison"}]}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_poisoned.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let metrics_poisoned = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let mp_text = String::from_utf8(
        metrics_poisoned
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert!(mp_text.contains("superalloy_executor_poisoned 1"));

    // 11. Clean shutdown drain finishes promptly (< 5 s).
    let t0 = std::time::Instant::now();
    engine.shutdown_drain();
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "shutdown drain must complete within 5 s"
    );
}

/// Real MSL 4.1 speculative multi-token kernel fixture for M3 E2E verification.
const TEST_SPECULATIVE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void spec_prefill_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device uint* scratch_buf [[buffer(6)]],
    device ulong* step_counters [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    scratch_buf[tid] = tid + 1u;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    if (step_counters[C + tid] != ulong(gen)) {
        step_counters[tid] = 0;
        step_counters[C + tid] = ulong(gen);
    }
    ulong counter = step_counters[tid];
    uint tok = token_script[1u + uint(counter % max(script_len, 1u))];
    counter += 1;
    step_counters[tid] = counter;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = 1; // Running
    completion_records[base + 6] = 0;
    completion_records[base + 7] = 0;
    completion_records[base + 8] = 1; // emitted_count
    completion_records[base + 9] = 0; // offered_drafts
    completion_records[base + 10] = 0; // accepted_drafts
    completion_records[base + 11] = 0;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 14] = 0;
    completion_records[base + 15] = 1; // verification_width
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}

kernel void spec_verify_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device uint* scratch_buf [[buffer(6)]],
    device ulong* step_counters [[buffer(7)]],
    device const int* spec_limits [[buffer(8)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    if (tid >= C) return;

    scratch_buf[tid] = tid + 100u;
    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    if (step_counters[C + tid] != ulong(gen)) {
        step_counters[tid] = 0;
        step_counters[C + tid] = ulong(gen);
    }
    ulong counter = step_counters[tid];

    int raw_lim = spec_limits[tid];
    uint width = uint(clamp(raw_lim, 1, 4));
    uint remaining = (ulong(script_len) > counter) ? uint(ulong(script_len) - counter) : 1u;
    // Emit up to `width` tokens (including any EOS + trailing token so host EOS-trimming is proven!).
    uint emit_n = min(width, remaining);
    uint last_tok = 0u;
    for (uint k = 0; k < T; ++k) {
        if (k < emit_n) {
            uint tok = token_script[1u + uint(counter + ulong(k))];
            completion_records[base + 16 + k] = long(tok);
            last_tok = tok;
        } else {
            completion_records[base + 16 + k] = -1;
        }
    }
    counter += ulong(emit_n);
    step_counters[tid] = counter;

    long offered = long(width > 0u ? (width - 1u) : 0u);
    long accepted = long(emit_n > 0u ? (emit_n - 1u) : 0u);
    if (accepted > offered) accepted = offered;
    long status = (counter >= ulong(script_len)) ? 2 : 1;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(last_tok);
    completion_records[base + 5] = status;
    completion_records[base + 6] = 0;
    completion_records[base + 7] = 0;
    completion_records[base + 8] = long(emit_n);
    completion_records[base + 9] = offered;
    completion_records[base + 10] = accepted;
    completion_records[base + 11] = 0;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 14] = 0;
    completion_records[base + 15] = long(width);
}
"#;

fn parse_prometheus_metric(body: &str, name: &str) -> Option<u64> {
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix(name) {
            if let Some(val_str) = rest.strip_prefix(' ') {
                if let Ok(v) = val_str.trim().parse::<u64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

#[tokio::test]
async fn e2e_metal4_speculative_multi_token_eos_trim_and_metrics() {
    let dir = temp_dir("e2e_speculative");
    let _c = TempCleanup(dir.clone());

    // Script: "SpecOK!" followed by EOS (256) followed by trailing junk "JUNK" that MUST be trimmed!
    let mut script_tokens: Vec<u32> = b"SpecOK!".iter().map(|&b| u32::from(b)).collect();
    script_tokens.push(256); // EOS
    script_tokens.extend(b"JUNK".iter().map(|&b| u32::from(b)));

    // 1. Compile real MSL 4.1 archive.
    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(TEST_SPECULATIVE_MSL, None)
        .expect("compile speculative MSL 4.1");
    let _p0 = comp
        .build_pipeline(&lib, "spec_prefill_step", "spec_prefill_step", 0, false)
        .expect("build spec_prefill_step");
    let _p1 = comp
        .build_pipeline(&lib, "spec_verify_step", "spec_verify_step", 0, false)
        .expect("build spec_verify_step");
    let archive_tmp = dir.join("spec.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    // 2. Pack scripted tokens into 16 KiB-aligned weight buffer.
    let mut weight_buf = vec![0u8; 16_384];
    weight_buf[0..4].copy_from_slice(&(script_tokens.len() as u32).to_le_bytes());
    for (i, &tok) in script_tokens.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let prefill_bindings = vec![
        SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 6, allocation_id: 7, byte_offset: 0 },
        SymbolicArg::BufferOffset { slot: 7, allocation_id: 8, byte_offset: 0 },
    ];
    let mut spec_bindings = prefill_bindings.clone();
    spec_bindings.push(SymbolicArg::BufferOffset {
        slot: 8,
        allocation_id: 12,
        byte_offset: 0,
    });

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "spec_prefill_step".to_string(),
                archive_label: "spec_prefill_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "spec_verify_step".to_string(),
                archive_label: "spec_verify_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: prefill_bindings.clone(),
                }],
            },
            SerializedProgram {
                name: "decode_b4".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 0,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: prefill_bindings,
                }],
            },
            SerializedProgram {
                name: "speculative_b4_k3".to_string(),
                ops: vec![SymbolicOp::ComputeDispatch {
                    pipeline_idx: 1,
                    grid: [1, 1, 1],
                    tg: [4, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: 0,
                    bindings: spec_bindings,
                }],
            },
        ],
    };
    let enc_prog = encode_executable(2, ExecutableKind::Program, &bundle.to_bytes().unwrap())
        .expect("encode bundle");

    let common_inputs = vec![
        ValueBinding {
            allocation_id: 2,
            byte_offset: 0,
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 3,
            byte_offset: 0,
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 4,
            byte_offset: 0,
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 5,
            byte_offset: 0,
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
    ];
    let mut spec_inputs = common_inputs.clone();
    spec_inputs.push(ValueBinding {
        allocation_id: 12,
        byte_offset: 0,
        source: ValueSource::SpeculativePrefixLimit as i32,
        indexing: InputIndexing::ActiveRow as i32,
        value_offset: 0,
        padding: 0,
        core_parameter_index: 0,
    });

    let serving = ServingContract {
        model_id: "org/synthetic-speculative-test".to_string(),
        identity: "synthetic-speculative-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![256],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(42),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: None,
        }),
        vision: Some(VisionCapacity::text_only()),
        frontend: Some(FrontendContract {
            tools: None,
            reasoning: None,
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
        }),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 64,
            planes: vec![
                PagePlane {
                    name: "kv.layer0.k".to_string(),
                    unit_bytes: 4096,
                },
                PagePlane {
                    name: "kv.layer0.v".to_string(),
                    unit_bytes: 4096,
                },
            ],
            row_plane_name: "continuation.rows".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "final_hidden".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 256,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(64 * 1024 * 1024),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b4".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 4,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 0,
                state_rows_per_request: 1,
                inputs: common_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "speculative_b4_k3".to_string(),
                kind: ProgramKind::Speculative as i32,
                batch_capacity: 4,
                token_capacity: 4,
                prefill_capacity: 0,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                packed_token_capacity: 16,
                state_rows_per_request: 1,
                inputs: spec_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: Some(SpeculativeContract {
            method: "dflash2".to_string(),
            draft_tokens: 3,
            ring_entries: 10,
            target_layer_ids: vec![2, 6],
            ple_storage: "none".to_string(),
            valid_vocabulary: 512,
        }),
    };

    let allocations = vec![
        Allocation {
            id: 1,
            name: "weights.script".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: 16_384,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 2,
            name: ALLOC_FRAME_INDEX.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 3,
            name: ALLOC_SUBMISSION_SEQUENCE.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 4,
            name: "inputs.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "inputs.request_gens".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 6,
            name: ALLOC_COMPLETION_RECORDS.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 7,
            name: "scratch.main".to_string(),
            storage_class: StorageClass::ScratchArena as i32,
            nbytes: 16_384,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 8,
            name: "retained.step_counters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 1024,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 9,
            name: "continuation.rows".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.layer0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 256,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.layer0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 16_384,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 256,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 12,
            name: "inputs.spec_prefix_limit".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
    ];

    let initializers = vec![Initializer {
        allocation_id: 1,
        destination_offset: 0,
        source: Some(PayloadUse {
            slice: Some(PayloadSlice {
                payload_id: weight_id.to_vec(),
                offset: 0,
                nbytes: 16_384,
            }),
            role: PayloadRole::Weights as i32,
        }),
    }];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "apple10-spec-tp1".to_string(),
        allocations,
        initializers,
        payloads: vec![
            PayloadDescriptor {
                id: weight_id.to_vec(),
                nbytes: weight_buf.len() as u64,
            },
            PayloadDescriptor {
                id: enc_archive.payload_id.to_vec(),
                nbytes: enc_archive.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
        resources: vec![enc_archive.resource, enc_prog.resource],
    };

    let dep_body = DeploymentBody {
        deployment_id: "apple10-spec-tp1".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };

    let key = SigningKey::from_bytes(&[0x71; 32]);
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0xD5; 32],
        model_identity: "synthetic-speculative-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: "superalloy-test".to_string(),
            official_source: "https://example.invalid/spec".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        payloads: vec![],
        assets: vec![],
        deployments: vec![],
    };
    let protected =
        sign_protected_core(&key, core_body, vec![(dep_body, vec![rank_body])]).unwrap();

    let ingot_path = dir.join("spec_core.safetensors");
    let named = vec![
        NamedPayload {
            payload_id: weight_id,
            directory_rel_path: "weights/script.safetensors".to_string(),
            packed_tensor_name: "weights.script".to_string(),
            bytes: &weight_buf,
        },
        NamedPayload {
            payload_id: enc_archive.payload_id,
            directory_rel_path: "deployments/apple10-spec-tp1/rank-0/archive.safetensors"
                .to_string(),
            packed_tensor_name: "deployments.apple10-spec-tp1.rank-0.archive".to_string(),
            bytes: &enc_archive.compressed_bytes,
        },
        NamedPayload {
            payload_id: enc_prog.payload_id,
            directory_rel_path: "deployments/apple10-spec-tp1/rank-0/programs.safetensors"
                .to_string(),
            packed_tensor_name: "deployments.apple10-spec-tp1.rank-0.programs".to_string(),
            bytes: &enc_prog.compressed_bytes,
        },
    ];
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["apple10-spec-tp1".to_string()],
        &named,
    )
    .unwrap();

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Test Spec".to_string(),
            namespace: "superalloy-test".to_string(),
            public_key: key.verifying_key().to_bytes(),
            development: true,
        })
        .unwrap();

    let verified = VerifiedCore::open(&ingot_path, &trust).unwrap();
    let authorized = verified.authorize("superalloy-test", true).unwrap();

    let mut load_cfg = ModelLoadConfig::default();
    load_cfg.cache_dir = dir.join("verified_cache");
    load_cfg.min_cached_tokens_per_active = 256;
    load_cfg.kv_pages_override = Some(32);
    load_cfg.state_rows_override = Some(16);

    let model = NativeModel::load(&authorized, load_cfg).expect("load speculative NativeModel");
    let tokenizer = NativeTokenizer::byte_fallback(512, vec![256]);
    let chat_template = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(model, tokenizer, chat_template, None, EngineConfig::default())
        .expect("start speculative engine");
    let app = build_router(engine.clone());

    // 1. Verify GET /v1/models surfaces speculative_method, draft_tokens, prefill_chunk_size, page_tokens.
    let models_resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    let models_json: Value = serde_json::from_slice(
        &models_resp.into_body().collect().await.unwrap().to_bytes(),
    )
    .unwrap();
    let m0 = &models_json["data"][0];
    assert_eq!(m0["speculative_method"], "dflash2");
    assert_eq!(m0["draft_tokens"], 3);
    assert_eq!(m0["prefill_chunk_size"], 256);
    assert_eq!(m0["page_tokens"], 64);
    assert!(m0["max_model_len"].as_u64().unwrap() >= 256);

    // 2. Non-streaming chat completion: must emit "SpecOK!" and TRIM "JUNK" after EOS (256)!
    let chat_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "run speculative"}],
                        "max_tokens": 32,
                        "return_token_ids": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(chat_resp.status(), StatusCode::OK);
    let chat_json: Value =
        serde_json::from_slice(&chat_resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(
        chat_json["choices"][0]["message"]["content"],
        "SpecOK!",
        "EOS trimming must exclude EOS and all trailing tokens after EOS"
    );
    assert_eq!(chat_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(chat_json["usage"]["completion_tokens"], 7);

    // 3. SSE streaming chat completion + max_tokens cap (4 tokens -> "Spec", finish_reason=length).
    let sse_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [{"role": "user", "content": "stream speculative"}],
                        "max_tokens": 4,
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), StatusCode::OK);
    let sse_text = String::from_utf8(
        sse_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    let mut streamed_content = String::new();
    let mut saw_length_finish = false;
    for line in sse_text.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    streamed_content.push_str(c);
                }
                if v["choices"][0]["finish_reason"] == "length" {
                    saw_length_finish = true;
                }
            }
        }
    }
    assert_eq!(streamed_content, "Spec");
    assert!(saw_length_finish);

    // 4. Verify Prometheus /metrics exposes all 9 M3 metrics and proves multi-token speculative acceptance!
    let metrics_resp = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(metrics_resp.status(), StatusCode::OK);
    let metrics_text = String::from_utf8(
        metrics_resp
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();

    for required in [
        "superalloy_prefill_tokens_total",
        "superalloy_decode_tokens_total",
        "superalloy_speculative_steps_total",
        "superalloy_speculative_drafted_tokens_total",
        "superalloy_speculative_accepted_tokens_total",
        "superalloy_prefix_cache_reused_tokens_total",
        "superalloy_active_requests",
        "superalloy_kv_used_bytes",
        "superalloy_constrained_max_inflight",
    ] {
        assert!(
            parse_prometheus_metric(&metrics_text, required).is_some(),
            "missing required Prometheus metric `{required}` in:\n{metrics_text}"
        );
    }

    let spec_steps = parse_prometheus_metric(&metrics_text, "superalloy_speculative_steps_total").unwrap();
    let spec_drafted = parse_prometheus_metric(&metrics_text, "superalloy_speculative_drafted_tokens_total").unwrap();
    let spec_accepted = parse_prometheus_metric(&metrics_text, "superalloy_speculative_accepted_tokens_total").unwrap();
    let prefill_toks = parse_prometheus_metric(&metrics_text, "superalloy_prefill_tokens_total").unwrap();
    let decode_toks = parse_prometheus_metric(&metrics_text, "superalloy_decode_tokens_total").unwrap();

    assert!(spec_steps >= 2, "expected >= 2 speculative steps, got {spec_steps}");
    assert!(spec_drafted >= 4, "expected >= 4 drafted tokens, got {spec_drafted}");
    assert!(
        spec_accepted > spec_steps,
        "expected multi-token speculative emission (accepted {spec_accepted} > steps {spec_steps})"
    );
    assert!(prefill_toks > 0, "expected prefill_tokens_total > 0");
    assert_eq!(decode_toks, 11, "7 tokens from first request + 4 from second");

    engine.shutdown_drain();
}

#[tokio::test]
async fn tier1_served_model_name_verify_weights_and_kv_limit_e2e() {
    use superalloy_forge::{KvCacheLimit, MemoryLimit};

    let dir = temp_dir("tier1_flags_e2e");
    let _cleanup = TempCleanup(dir.clone());

    let (ingot_path, trust, ns) = build_real_metal4_ingot(&dir, b"Alias OK!");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify core");
    let authorized = verified.authorize(&ns, false).expect("authorize core");

    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("verified_cache"),
            memory_limit: Some(MemoryLimit::Fraction(0.8)),
            kv_cache_limit: KvCacheLimit::Context,
            max_concurrency_override: Some(1),
            max_context_override: Some(512),
            verify_weights: true,
            ..ModelLoadConfig::default()
        },
    )
    .expect("NativeModel::load with Tier 1 limits and verify_weights");
    assert_eq!(model.sizing.effective_max_active, 1);
    assert_eq!(model.sizing.effective_max_context, 512);
    assert_eq!(model.sizing.total_kv_pages, (512u64.div_ceil(model.sizing.page_tokens)) as u32);

    let tok = NativeTokenizer::from_authorized_core(&authorized, 512, vec![256]).unwrap();
    let tmpl = ChatTemplate::from_authorized_core(&authorized).unwrap();
    let engine = EngineHandle::start(
        model,
        tok,
        tmpl,
        None,
        EngineConfig {
            served_model_name: Some("my-custom-alias".to_string()),
            mtp_draft_tokens: Some(0),
            ..EngineConfig::default()
        },
    )
    .expect("EngineHandle::start");
    let app = build_router(engine.clone());

    // 1. /v1/models advertises `my-custom-alias`, `max_model_len = 512`, `max_concurrency = 1`, `speculative_method = none`.
    let resp = app
        .clone()
        .oneshot(Request::builder().uri("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["data"][0]["id"], "my-custom-alias");
    assert_eq!(body["data"][0]["canonical_model_id"], "org/synthetic-metal4-test");
    assert_eq!(body["data"][0]["max_model_len"], 512);
    assert_eq!(body["data"][0]["max_concurrency"], 1);
    assert_eq!(body["data"][0]["speculative_method"], "none");
    assert_eq!(body["data"][0]["draft_tokens"], 0);

    // 2. BOTH served alias AND canonical model ID are accepted on /v1/chat/completions,
    //    /v1/completions, /v1/responses, and /v1/messages; unknown model is rejected!
    for model_name in ["my-custom-alias", "org/synthetic-metal4-test"] {
        let r_chat = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": model_name,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_chat.status(), StatusCode::OK, "chat failed for {model_name}");

        let r_cmpl = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": model_name, "prompt": "hi", "max_tokens": 16}).to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_cmpl.status(), StatusCode::OK, "completions failed for {model_name}");

        let r_resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({"model": model_name, "input": "hi", "max_output_tokens": 16})
                            .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_resp.status(), StatusCode::OK, "responses failed for {model_name}");

        let r_msg = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": model_name,
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 16
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(r_msg.status(), StatusCode::OK, "messages failed for {model_name}");
    }

    let r_bad = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "nonexistent-model",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r_bad.status(), StatusCode::BAD_REQUEST);

    engine.shutdown_drain();
}

const PREFIX_CACHE_AND_THINK_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// Non-terminal Prefill step: writes a deterministic marker into ContinuationPool[slot]
// and emits a valid Running ABI 6 completion record with 0 emitted tokens.
kernel void prefill_stamp_step(
    device const int* frame_index_buf [[buffer(0)]],
    device const long* submission_seq_buf [[buffer(1)]],
    device const int* request_slots [[buffer(2)]],
    device const long* request_gens [[buffer(3)]],
    device long* completion_records [[buffer(4)]],
    device uint* continuation_pool [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    const uint ROW_WORDS = 256u; // 1024 B / 4 B
    if (tid >= C) return;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0; // Inactive
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    // Stamp ContinuationPool[slot] with 0xC0FFEE42 so UMA snapshot -> restore can be verified!
    continuation_pool[uint(slot) * ROW_WORDS] = 0xC0FFEE42u;

    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = 64;
    completion_records[base + 3] = 0;
    completion_records[base + 4] = 0;
    completion_records[base + 5] = 1; // Running
    completion_records[base + 8] = 0; // emitted_count = 0 for non-terminal Prefill
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 0;
    for (uint k = 0; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}

// TerminalPrefill / Decode step: verifies ContinuationPool[slot] has the 0xC0FFEE42 stamp
// (written by Prefill on Turn 1, and restored via UMA copy_state_row on Turn 2+!). If missing,
// returns status=Error (poisoning the test immediately so silent UMA restore failure is impossible).
kernel void verify_stamp_emit_step(
    device const uint* token_script [[buffer(0)]],
    device const int* frame_index_buf [[buffer(1)]],
    device const long* submission_seq_buf [[buffer(2)]],
    device const int* request_slots [[buffer(3)]],
    device const long* request_gens [[buffer(4)]],
    device long* completion_records [[buffer(5)]],
    device ulong* step_counters [[buffer(6)]],
    device uint* continuation_pool [[buffer(7)]],
    uint tid [[thread_position_in_grid]])
{
    const uint C = 4u;
    const uint T = 8u;
    const uint STRIDE = 16u + T;
    const uint ROW_WORDS = 256u;
    if (tid >= C) return;

    int frame = frame_index_buf[0] & 1;
    long seq = submission_seq_buf[0];
    int slot = request_slots[tid];
    long gen = request_gens[tid];

    uint base = (uint(frame) * C + tid) * STRIDE;
    for (uint i = 0; i < STRIDE; ++i) {
        completion_records[base + i] = 0;
    }
    if (slot <= 0) {
        completion_records[base + 5] = 0;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint stamp = continuation_pool[uint(slot) * ROW_WORDS];
    if (stamp != 0xC0FFEE42u) {
        completion_records[base + 0] = gen;
        completion_records[base + 1] = seq;
        completion_records[base + 5] = 4; // CompletionStatus::Error!
        completion_records[base + 6] = 99;
        completion_records[base + 12] = -1;
        completion_records[base + 13] = -1;
        return;
    }

    uint script_len = token_script[0];
    ulong counter = step_counters[tid];
    if (step_counters[C + tid] != ulong(gen)) {
        counter = 0;
        step_counters[C + tid] = ulong(gen);
    }
    uint tok_idx = uint(counter % max(script_len, 1u));
    uint tok = token_script[1u + tok_idx];
    counter += 1;
    step_counters[tid] = counter;

    long status = (counter >= ulong(script_len)) ? 2 : 1;
    completion_records[base + 0] = gen;
    completion_records[base + 1] = seq;
    completion_records[base + 2] = long(counter);
    completion_records[base + 3] = long(counter);
    completion_records[base + 4] = long(tok);
    completion_records[base + 5] = status;
    completion_records[base + 8] = 1;
    completion_records[base + 12] = -1;
    completion_records[base + 13] = -1;
    completion_records[base + 15] = 1;
    completion_records[base + 16] = long(tok);
    for (uint k = 1; k < T; ++k) {
        completion_records[base + 16 + k] = -1;
    }
}
"#;

#[tokio::test]
async fn e2e_metal4_prompt_opened_think_and_multiturn_prefix_cache_hit() {
    let dir = temp_dir("prefix_cache_think_e2e");
    let _cleanup = TempCleanup(dir.clone());

    // Script simulates tagged-reasoning output when `<think>` was already opened in the prompt:
    // generates reasoning text, then `</think>\n`, then clean content!
    let script_bytes = b"step 1: add 2+2</think>\nThe answer is 4.";

    let dev = Device::open(0).expect("Metal 4 device required on M5 Pro");
    let comp = dev.create_compiler(true).expect("create compiler");
    let lib = comp
        .compile_library(PREFIX_CACHE_AND_THINK_MSL, None)
        .expect("compile prefix cache MSL");
    let _p0 = comp
        .build_pipeline(&lib, "prefill_stamp_step", "prefill_stamp_step", 0, false)
        .expect("build prefill_stamp_step");
    let _p1 = comp
        .build_pipeline(
            &lib,
            "verify_stamp_emit_step",
            "verify_stamp_emit_step",
            0,
            false,
        )
        .expect("build verify_stamp_emit_step");
    let archive_tmp = dir.join("prefix_cache.mtl4archive");
    comp.flush_archive(&archive_tmp).expect("flush archive");
    let archive_bytes = fs::read(&archive_tmp).expect("read archive");

    let mut weight_buf = vec![0u8; 16_384];
    weight_buf[0..4].copy_from_slice(&(script_bytes.len() as u32).to_le_bytes());
    for (i, &b) in script_bytes.iter().enumerate() {
        let off = 4 + i * 4;
        weight_buf[off..off + 4].copy_from_slice(&u32::from(b).to_le_bytes());
    }
    let weight_id = sha256_bytes(&weight_buf);
    let enc_archive =
        encode_executable(1, ExecutableKind::Mtl4Archive, &archive_bytes).expect("encode archive");

    let prefill_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 0,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: vec![
            SymbolicArg::BufferOffset { slot: 0, allocation_id: 2, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 1, allocation_id: 3, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 2, allocation_id: 4, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 3, allocation_id: 5, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 4, allocation_id: 6, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 5, allocation_id: 9, byte_offset: 0 },
        ],
    };
    let emit_op = SymbolicOp::ComputeDispatch {
        pipeline_idx: 1,
        grid: [1, 1, 1],
        tg: [4, 1, 1],
        tg_mem_bytes: 0,
        barrier_before: 0,
        bindings: vec![
            SymbolicArg::BufferOffset { slot: 0, allocation_id: 1, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 1, allocation_id: 2, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 2, allocation_id: 3, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 3, allocation_id: 4, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 4, allocation_id: 5, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 5, allocation_id: 6, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 6, allocation_id: 8, byte_offset: 0 },
            SymbolicArg::BufferOffset { slot: 7, allocation_id: 9, byte_offset: 0 },
        ],
    };

    let bundle = SerializedProgramBundle {
        version: PROGRAM_BUNDLE_VERSION,
        pipelines: vec![
            PipelineSpec {
                fn_name: "prefill_stamp_step".to_string(),
                archive_label: "prefill_stamp_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
            PipelineSpec {
                fn_name: "verify_stamp_emit_step".to_string(),
                archive_label: "verify_stamp_emit_step".to_string(),
                req_threads_x: 0,
                support_icb: false,
            },
        ],
        programs: vec![
            SerializedProgram {
                name: "prefill_64".to_string(),
                ops: vec![prefill_op],
            },
            SerializedProgram {
                name: "terminal_prefill_256".to_string(),
                ops: vec![emit_op.clone()],
            },
            SerializedProgram {
                name: "decode_b1".to_string(),
                ops: vec![emit_op],
            },
        ],
    };
    let bundle_bytes = bundle.to_bytes().expect("serialize bundle");
    let enc_prog =
        encode_executable(2, ExecutableKind::Program, &bundle_bytes).expect("encode program");

    let common_inputs = vec![
        ValueBinding {
            allocation_id: 2,
            byte_offset: 0,
            source: ValueSource::FrameIndex as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 3,
            byte_offset: 0,
            source: ValueSource::SubmissionSequence as i32,
            indexing: InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 4,
            byte_offset: 0,
            source: ValueSource::RequestSlot as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
        ValueBinding {
            allocation_id: 5,
            byte_offset: 0,
            source: ValueSource::RequestGeneration as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        },
    ];

    let serving = ServingContract {
        model_id: "org/tagged-prefix-think-e2e".to_string(),
        identity: "tagged-prefix-think-e2e-v1".to_string(),
        execution_abi: 6,
        model_contract_version: 3,
        payload_format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        vocab: Some(VocabContract {
            vocabulary: 512,
            input_vocabulary: 512,
            eos_token_ids: vec![256],
            rejected_tokens: vec![],
        }),
        sampling_defaults: Some(DefaultSamplingParameters {
            seed: Some(42),
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ranges: Some(SamplingRanges {
                temperature: Some(SamplingFloatRange { min: Some(0.01), max: Some(2.0) }),
                top_k: Some(SamplingIntRange { min: Some(0), max: Some(512) }),
                top_p: Some(SamplingFloatRange { min: Some(0.01), max: Some(1.0) }),
                min_p: Some(SamplingFloatRange { min: Some(0.0), max: Some(1.0) }),
                repetition_penalty: Some(SamplingFloatRange { min: Some(0.5), max: Some(2.0) }),
                presence_penalty: Some(SamplingFloatRange { min: Some(-2.0), max: Some(2.0) }),
                frequency_penalty: Some(SamplingFloatRange { min: Some(-2.0), max: Some(2.0) }),
            }),
        }),
        vision: Some(VisionCapacity::text_only()),
        frontend: Some(FrontendContract {
            tools: Some(ToolParser {
                kind: ToolParserKind::XmlFunctionCall as i32,
                wrapping_newlines: 1,
                tag_separator: "\n".to_string(),
            }),
            reasoning: Some(ReasoningParser {
                kind: ReasoningParserKind::ThinkTags as i32,
                open: "<think>".to_string(),
                close: "</think>".to_string(),
                wrapping_newlines: 1,
                terminal_markers: vec![],
            }),
            image_preprocessor: None,
            image_layout: None,
            position_dimensions: 1,
            assistant_marker: "<|im_start|>assistant\n".to_string(),
            message_end_markers: vec!["<|im_end|>".to_string()],
        }),
        cache_geometry: Some(CacheGeometry {
            page_tokens: 64,
            planes: vec![
                PagePlane { name: "kv.L0.k".to_string(), unit_bytes: 4096 },
                PagePlane { name: "kv.L0.v".to_string(), unit_bytes: 4096 },
            ],
            row_plane_name: "state.continuation_pool".to_string(),
            row_bytes: 1024,
        }),
        continuation: Some(ContinuationLayout {
            row_bytes: 1024,
            regions: vec![StateRegion {
                name: "stamp".to_string(),
                offset_bytes: 0,
                size_bytes: 1024,
            }],
            state_rows_per_request: 1,
        }),
        max_active: 4,
        max_sequence_tokens: 4096,
        prefill_chunk_size: 64,
        page_tokens: 64,
        completion_token_capacity: 8,
        reserve_bytes: Some(0),
        embedding_tables: vec![],
        graphs: vec![
            GraphContract {
                name: "prefill_64".to_string(),
                kind: ProgramKind::Prefill as i32,
                batch_capacity: 1,
                token_capacity: 64,
                prefill_capacity: 64,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 64,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "terminal_prefill_256".to_string(),
                kind: ProgramKind::TerminalPrefill as i32,
                batch_capacity: 1,
                token_capacity: 256,
                prefill_capacity: 256,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 256,
                state_rows_per_request: 1,
                inputs: common_inputs.clone(),
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
            GraphContract {
                name: "decode_b1".to_string(),
                kind: ProgramKind::Decode as i32,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                draft_tokens: None,
                verify_tokens: None,
                packed_token_capacity: 1,
                state_rows_per_request: 1,
                inputs: common_inputs,
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                tuned_bindings: vec![],
                arg_bindings: vec![],
            },
        ],
        startup_tuning: vec![],
        tensors: vec![],
        core_parameters: vec![],
        speculative: None,
    };

    let allocations = vec![
        Allocation {
            id: 1,
            name: "weights.token_script".to_string(),
            storage_class: StorageClass::PersistentWeights as i32,
            nbytes: weight_buf.len() as u64,
            alignment: 16_384,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 2,
            name: ALLOC_FRAME_INDEX.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 3,
            name: ALLOC_SUBMISSION_SEQUENCE.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 4,
            name: "inputs.request_slots".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 5,
            name: "inputs.request_gens".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 256,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 6,
            name: ALLOC_COMPLETION_RECORDS.to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 4096,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 8,
            name: "state.step_counters".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 1024,
            alignment: 256,
            sizing: None,
            relocations: vec![],
        },
        Allocation {
            id: 9,
            name: "state.continuation_pool".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 256,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::StateRows as i32,
                unit_bytes: 1024,
                maximum: 32,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 10,
            name: "kv.L0.k".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 4096,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 64,
            }),
            relocations: vec![],
        },
        Allocation {
            id: 11,
            name: "kv.L0.v".to_string(),
            storage_class: StorageClass::RetainedStorage as i32,
            nbytes: 0,
            alignment: 4096,
            sizing: Some(DynamicSizing {
                group: DynamicCapacityGroup::KvPages as i32,
                unit_bytes: 4096,
                maximum: 64,
            }),
            relocations: vec![],
        },
    ];

    let rank_body = RankBody {
        rank: 0,
        deployment_id: "m5pro-prefix-cache-e2e".to_string(),
        allocations,
        initializers: vec![Initializer {
            allocation_id: 1,
            destination_offset: 0,
            source: Some(PayloadUse {
                slice: Some(PayloadSlice {
                    payload_id: weight_id.to_vec(),
                    offset: 0,
                    nbytes: weight_buf.len() as u64,
                }),
                role: PayloadRole::Weights as i32,
            }),
        }],
        resources: vec![enc_archive.resource, enc_prog.resource],
        payloads: vec![
            PayloadDescriptor { id: weight_id.to_vec(), nbytes: weight_buf.len() as u64 },
            PayloadDescriptor {
                id: enc_archive.payload_id.to_vec(),
                nbytes: enc_archive.compressed_bytes.len() as u64,
            },
            PayloadDescriptor {
                id: enc_prog.payload_id.to_vec(),
                nbytes: enc_prog.compressed_bytes.len() as u64,
            },
        ],
    };

    let dep_body = DeploymentBody {
        deployment_id: "m5pro-prefix-cache-e2e".to_string(),
        tensor_parallel: 1,
        contract: Some(serving),
        payloads: vec![],
        ranks: vec![],
    };
    let core_body = CoreBody {
        format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
        core_id: vec![0x66; 32],
        model_identity: "tagged-prefix-think-e2e-v1".to_string(),
        hardware_identity: "apple10".to_string(),
        publisher: Some(PublisherMetadata {
            namespace: "org".to_string(),
            official_source: "https://example.org/tagged-model".to_string(),
            development: true,
            license_name: "Apache-2.0".to_string(),
            license_link: "https://apache.org/licenses/LICENSE-2.0".to_string(),
            ranks: 1,
        }),
        assets: vec![],
        payloads: vec![],
        deployments: vec![],
    };

    let signing_key = SigningKey::from_bytes(&[0x55u8; 32]);
    let protected = sign_protected_core(&signing_key, core_body, vec![(dep_body, vec![rank_body])])
        .expect("sign core");
    let ingot_path = dir.join("prefix_think.ingot");
    write_packed_ingot(
        &ingot_path,
        &protected,
        vec!["m5pro-prefix-cache-e2e".to_string()],
        &[
            NamedPayload {
                payload_id: weight_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "weights.token_script".to_string(),
                bytes: &weight_buf,
            },
            NamedPayload {
                payload_id: enc_archive.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.archive".to_string(),
                bytes: &enc_archive.compressed_bytes,
            },
            NamedPayload {
                payload_id: enc_prog.payload_id,
                directory_rel_path: String::new(),
                packed_tensor_name: "exec.program".to_string(),
                bytes: &enc_prog.compressed_bytes,
            },
        ],
    )
    .expect("write ingot");

    let mut trust = PublisherTrustStore::new();
    trust
        .add_profile(PublisherProfile {
            name: "Local Test".to_string(),
            namespace: "org".to_string(),
            public_key: signing_key.verifying_key().to_bytes(),
            development: true,
        })
        .expect("add profile");
    let verified = VerifiedCore::open(&ingot_path, &trust).expect("verify ingot");
    let authorized = verified.authorize("org", true).expect("authorize ingot");
    let model = NativeModel::load(
        &authorized,
        ModelLoadConfig {
            cache_dir: dir.join("cache"),
            kv_pages_override: Some(32),
            state_rows_override: Some(16),
            min_cached_tokens_per_active: 64,
            ..Default::default()
        },
    )
    .expect("load model");
    assert!(!model.has_unpaged_local_kv());

    // ChatML-style chat template that appends `<think>\n` at the end of the prompt when
    // `enable_thinking` is not false, and renders prior `reasoning_content` verbatim!
    let tmpl = ChatTemplate::new(
        r#"{%- for m in messages -%}
<|im_start|>{{ m.role }}
{%- if m.role == "assistant" and m.reasoning_content %}
<think>
{{ m.reasoning_content }}
</think>
{% endif %}{{ m.content }}<|im_end|>
{% endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% if enable_thinking is defined and not enable_thinking %}<think>

</think>

{% else %}<think>
{% endif %}{%- endif -%}"#
            .to_string(),
    )
    .expect("compile tagged template");
    let tok = NativeTokenizer::byte_fallback(512, vec![256]);

    let engine = EngineHandle::start(model, tok, tmpl, None, EngineConfig::default())
        .expect("start engine");
    let app = build_router(engine.clone());

    let long_sys = "You are a careful mathematical assistant who explains every step clearly and verifies arithmetic.";

    // Turn 1 (JSON): cold prefill > 64 tokens -> pauses at page boundary, snapshots slot -> snap,
    // emits prompt-opened `<think>` reasoning into `reasoning_content` with zero `</think>` leak!
    let r1 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "What is 2+2?"}
                        ],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r1.status(), StatusCode::OK);
    let j1: Value = serde_json::from_slice(&r1.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j1["choices"][0]["message"]["reasoning_content"], "step 1: add 2+2");
    assert_eq!(j1["choices"][0]["message"]["content"], "The answer is 4.");
    assert!(!j1["choices"][0]["message"]["content"].as_str().unwrap().contains("</think>"));
    assert_eq!(j1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    // Turn 2 (JSON): shares Turn 1's 128-token system prefix on a FRESH slot (`slot = 2`, whose
    // ContinuationPool row starts all-zero!), with `< 64` uncached tail tokens so `prefill_64`
    // does NOT run at all! `verify_stamp_emit_step` ONLY succeeds if Turn 1 snapshotted
    // `slot 1 -> snap` AND Turn 2 restored `snap -> slot 2` via UMA `copy_state_row`!
    let r2 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "3+3?"}
                        ],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let s2 = r2.status();
    let b2 = r2.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(s2, StatusCode::OK, "Turn 2 failed: {}", String::from_utf8_lossy(&b2));
    let j2: Value = serde_json::from_slice(&b2).unwrap();
    assert_eq!(j2["choices"][0]["message"]["reasoning_content"], "step 1: add 2+2");
    assert_eq!(j2["choices"][0]["message"]["content"], "The answer is 4.");
    let cached2 = j2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .expect("cached_tokens present");
    assert!(cached2 >= 64, "Turn 2 expected cached_tokens >= 64, got {cached2}");

    // Turn 3 (SSE): verifies streaming `reasoning_content` + clean `content` + SSE `cached_tokens`!
    let r3 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "What is 2+2?"},
                            {
                                "role": "assistant",
                                "reasoning_content": "step 1: add 2+2",
                                "content": "The answer is 4."
                            },
                            {"role": "user", "content": "And 4+4?"}
                        ],
                        "stream": true,
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r3.status(), StatusCode::OK);
    let sse_text = String::from_utf8(r3.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let mut sse_reasoning = String::new();
    let mut sse_content = String::new();
    let mut sse_cached = 0u64;
    for line in sse_text.lines() {
        if let Some(payload) = line.strip_prefix("data: ") {
            if payload == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(payload) {
                if let Some(r) = v["choices"][0]["delta"]["reasoning_content"].as_str() {
                    sse_reasoning.push_str(r);
                }
                if let Some(c) = v["choices"][0]["delta"]["content"].as_str() {
                    sse_content.push_str(c);
                }
                if let Some(ct) = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64() {
                    sse_cached = ct;
                }
            }
        }
    }
    assert_eq!(sse_reasoning, "step 1: add 2+2");
    assert_eq!(sse_content, "The answer is 4.");
    assert!(sse_cached >= 64, "SSE Turn 3 expected cached_tokens >= 64, got {sse_cached}");

    // Turn 4 (/v1/messages JSON): verifies Anthropic `thinking` block + `cache_read_input_tokens`!
    let r4 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "system": long_sys,
                        "messages": [{"role": "user", "content": "What is 2+2? And 5+5?"}],
                        "max_tokens": 64
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r4.status(), StatusCode::OK);
    let j4: Value = serde_json::from_slice(&r4.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(j4["content"][0]["type"], "thinking");
    assert_eq!(j4["content"][0]["thinking"], "step 1: add 2+2");
    assert_eq!(j4["content"][1]["type"], "text");
    assert_eq!(j4["content"][1]["text"], "The answer is 4.");
    assert!(
        j4["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0) >= 64,
        "expected cache_read_input_tokens >= 64: {j4}"
    );

    // Check Prometheus `/metrics` reports `superalloy_prefix_hits_total >= 3`!
    let rm = app
        .clone()
        .oneshot(Request::builder().uri("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(rm.status(), StatusCode::OK);
    let mtext = String::from_utf8(rm.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let hits: u64 = mtext
        .lines()
        .find_map(|l| l.strip_prefix("superalloy_prefix_hits_total "))
        .and_then(|v| v.trim().parse().ok())
        .expect("superalloy_prefix_hits_total metric");
    assert!(hits >= 3, "expected prefix_hits_total >= 3, got {hits}\n{mtext}");

    engine.shutdown_drain();
}
