//! `superalloy-ingot`: Signed 16 KiB-aligned `.safetensors` runtime core format,
//! Protobuf `PreparedContract` validator, chunked zstd `MTL4Archive` codec,
//! Ed25519 `ProtectedCore` signing & offline `publisher.json` trust, and content-addressed
//! hardlinked `.verified` blob cache.

pub mod cache;
pub mod contract;
pub mod error;
pub mod executable;
pub mod inspect;
pub mod proto;
pub mod safetensors;
pub mod signing;

pub use cache::{CachedIngotEntry, VerifiedBlobCache, VERIFIED_MARKER_FILENAME};
pub use contract::{
    cache_geometry_fingerprint, resolve_completion_token_capacity, validate_core_parameters,
    validate_frontend_contract, validate_sampling_defaults, validate_speculative_contract,
    validate_vision_capacity, PreparedContract, ResolvedSamplingRequest,
    DEFAULT_COMPLETION_TOKEN_CAPACITY, MAX_MODEL_CONTRACT_VERSION, METAL_ARG_TABLE_MAX_SLOT,
    MIN_MODEL_CONTRACT_VERSION, STATE_ALIGNMENT_BYTES, SUPPORTED_PAYLOAD_FORMAT_VERSION,
    TENSOR_STRIDE_ALIGN_BYTES,
};
pub use error::IngotError;
pub use executable::{
    encode_executable, verify_and_decode_executable, EncodedExecutable, EXECUTABLE_CHUNK_NBYTES,
    EXECUTABLE_MAX_WINDOW_LOG, MAX_EXECUTABLE_NBYTES,
};
pub use inspect::{
    build_inspect_report, build_inspect_report_with_options, inspect_json,
    inspect_json_with_options, AllocationInspect, DeploymentInspect, FrontendInspect,
    GraphInspect, InspectOptions, InspectReport, RankInspect, SpeculativeInspect, TensorInspect,
};
pub use safetensors::{
    materialize_allocation, materialize_allocation_into, write_aligned_safetensors,
    write_directory_ingot, write_packed_ingot,
    ContainerForm, IngotContainer, NamedPayload, SafetensorsFile, SafetensorsHeader, TensorEntry,
    FORMAT_METADATA_VALUE, INGOT_ALIGNMENT, MAX_HEADER_BYTES,
};
pub use signing::{
    key_fingerprint, sha256_bytes, sign_protected_core, AuthorizedCore, CoreClaim,
    PublisherProfile, PublisherTrustFile, PublisherTrustStore, VerifiedCore, VerifiedDeployment,
    SIGNATURE_DOMAIN,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proto::*;
    use ed25519_dalek::SigningKey;
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ingot_test_{}_{}_{}",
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

    fn test_signing_key(seed_byte: u8) -> SigningKey {
        SigningKey::from_bytes(&[seed_byte; 32])
    }

    fn sample_serving_contract() -> ServingContract {
        ServingContract {
            model_id: "org/test-dense-model".to_string(),
            identity: "test-dense-v1".to_string(),
            execution_abi: 6,
            model_contract_version: 3,
            payload_format_version: 2,
            vocab: Some(VocabContract {
                vocabulary: 32_768,
                input_vocabulary: 32_768,
                eos_token_ids: vec![2],
                rejected_tokens: vec![],
            }),
            sampling_defaults: Some(DefaultSamplingParameters {
                seed: None,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.05,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                ranges: Some(SamplingRanges {
                    temperature: Some(SamplingFloatRange {
                        min: Some(0.1),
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
                assistant_marker: "<|assistant|>".to_string(),
                message_end_markers: vec!["<|im_end|>".to_string()],
            }),
            cache_geometry: Some(CacheGeometry {
                page_tokens: 64,
                planes: vec![
                    PagePlane {
                        name: "kv.layer0.k".to_string(),
                        unit_bytes: 65_536,
                    },
                    PagePlane {
                        name: "kv.layer0.v".to_string(),
                        unit_bytes: 65_536,
                    },
                ],
                row_plane_name: "continuation.rows".to_string(),
                row_bytes: 1024,
            }),
            continuation: Some(ContinuationLayout {
                row_bytes: 1024,
                regions: vec![
                    StateRegion {
                        name: "tail_partial".to_string(),
                        offset_bytes: 0,
                        size_bytes: 512,
                    },
                    StateRegion {
                        name: "final_hidden".to_string(),
                        offset_bytes: 512,
                        size_bytes: 512,
                    },
                ],
                state_rows_per_request: 1,
            }),
            max_active: 4,
            max_sequence_tokens: 32_768,
            prefill_chunk_size: 2048,
            page_tokens: 64,
            completion_token_capacity: 0, // Must resolve to 8.
            reserve_bytes: Some(256 * 1024 * 1024),
            embedding_tables: vec![],
            graphs: vec![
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
                    inputs: vec![ValueBinding {
                        allocation_id: 2,
                        byte_offset: 0,
                        source: ValueSource::PendingToken as i32,
                        indexing: InputIndexing::ActiveRow as i32,
                        value_offset: 0,
                        padding: 0,
                        core_parameter_index: 0,
                    }],
                    state: vec![StateAccess {
                        allocation_id: 4,
                        offset_bytes: 0,
                        stride_bytes: 1024,
                        nbytes: 1024,
                        access: StateAccessKind::ReadWrite as i32,
                    }],
                    draft_cursor: None,
                    embedding_tables: vec![],
                    tuned_bindings: vec![TunedBinding {
                        allocation_id: 6,
                        tuning_program: "tune_gemm".to_string(),
                    }],
                    arg_bindings: vec![
                        ArgBinding {
                            slot: 0,
                            target: Some(ArgBindingTarget::BufferOffset(AllocationOffset {
                                allocation_id: 1,
                                byte_offset: 0,
                            })),
                        },
                        ArgBinding {
                            slot: 1,
                            target: Some(ArgBindingTarget::TensorDescId(10)),
                        },
                    ],
                },
                GraphContract {
                    name: "mixed_b2_p128".to_string(),
                    kind: ProgramKind::Mixed as i32,
                    batch_capacity: 2,
                    token_capacity: 1,
                    prefill_capacity: 128,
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
            ],
            startup_tuning: vec![StartupTuningProgram {
                name: "tune_gemm".to_string(),
                output_allocations: vec![6],
                status_allocation_id: 7,
                status_offset: 0,
            }],
            tensors: vec![TensorDescriptor {
                id: 10,
                name: "layer0.w_proj".to_string(),
                dtype: TensorDType::Fp4E2m1 as i32,
                rank: 2,
                dimensions: vec![2880, 4096],
                strides: vec![1, 3072],
                data_allocation_id: 1,
                data_byte_offset: 0,
                scale_plane: Some(ScalePlaneDescriptor {
                    scale_allocation_id: 1,
                    scale_byte_offset: 128 * 1024,
                    scale_row_stride_bytes: 96, // 3072 / 32
                    block_size: 32,
                }),
            }],
            core_parameters: vec![],
            speculative: None,
        }
    }

    fn sample_allocations() -> Vec<Allocation> {
        vec![
            Allocation {
                id: 1,
                name: "weights.layer0".to_string(),
                storage_class: StorageClass::PersistentWeights as i32,
                nbytes: 512 * 1024,
                alignment: 16_384,
                sizing: None,
                relocations: vec![TypedRelocation {
                    offset: 0,
                    target_allocation_id: 2,
                    target_offset: 0,
                    kind: RelocationKind::GpuAddress64 as i32,
                }],
            },
            Allocation {
                id: 2,
                name: "retained.inputs".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 3,
                name: "scratch.arena".to_string(),
                storage_class: StorageClass::ScratchArena as i32,
                nbytes: 1024 * 1024,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 4,
                name: "continuation.rows".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 256,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::StateRows as i32,
                    unit_bytes: 1024,
                    maximum: 128,
                }),
                relocations: vec![],
            },
            Allocation {
                id: 5,
                name: "kv.layer0.k".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 0,
                alignment: 16_384,
                sizing: Some(DynamicSizing {
                    group: DynamicCapacityGroup::KvPages as i32,
                    unit_bytes: 65_536,
                    maximum: 2048,
                }),
                relocations: vec![],
            },
            Allocation {
                id: 6,
                name: "retained.tuned_out".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 4096,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
            Allocation {
                id: 7,
                name: "retained.tune_status".to_string(),
                storage_class: StorageClass::RetainedStorage as i32,
                nbytes: 256,
                alignment: 256,
                sizing: None,
                relocations: vec![],
            },
        ]
    }

    fn build_signed_fixture(
        key: &SigningKey,
    ) -> (ProtectedCore, Vec<(String, String, [u8; 32], Vec<u8>)>, Vec<u8>) {
        let weight_bytes: Vec<u8> = (0..40_000).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let weight_id = sha256_bytes(&weight_bytes);

        let fake_mtl4_archive: Vec<u8> = (0..131_072)
            .map(|i| ((i * 73 + 5) ^ (i >> 3)) as u8)
            .collect();
        let encoded_archive =
            encode_executable(1, ExecutableKind::Mtl4Archive, &fake_mtl4_archive)
                .expect("encode_executable");

        let allocs = sample_allocations();
        let initializers = vec![
            Initializer {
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
            },
            Initializer {
                allocation_id: 1,
                destination_offset: 32_768,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: weight_id.to_vec(),
                        offset: 16_384,
                        nbytes: 8_192,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
        ];

        let rank_body = RankBody {
            rank: 0,
            deployment_id: "apple10-tp1".to_string(),
            allocations: allocs,
            initializers,
            payloads: vec![
                PayloadDescriptor {
                    id: weight_id.to_vec(),
                    nbytes: weight_bytes.len() as u64,
                },
                PayloadDescriptor {
                    id: encoded_archive.payload_id.to_vec(),
                    nbytes: encoded_archive.compressed_bytes.len() as u64,
                },
            ],
            resources: vec![encoded_archive.resource.clone()],
        };

        let dep_body = DeploymentBody {
            deployment_id: "apple10-tp1".to_string(),
            tensor_parallel: 1,
            contract: Some(sample_serving_contract()),
            payloads: vec![],
            ranks: vec![],
        };

        let core_body = CoreBody {
            format_version: SUPPORTED_PAYLOAD_FORMAT_VERSION,
            core_id: vec![0xAB; 32],
            model_identity: "test-dense-v1".to_string(),
            hardware_identity: "apple10".to_string(),
            publisher: Some(PublisherMetadata {
                namespace: "superalloy-official".to_string(),
                official_source: "https://example.invalid/superalloy-official/test-dense".to_string(),
                development: false,
                license_name: "Apache-2.0".to_string(),
                license_link: "https://www.apache.org/licenses/LICENSE-2.0".to_string(),
                ranks: 1,
            }),
            payloads: vec![],
            assets: vec![],
            deployments: vec![],
        };

        let protected = sign_protected_core(key, core_body, vec![(dep_body, vec![rank_body])])
            .expect("sign_protected_core");

        let payloads = vec![
            (
                "weights/layer-000.safetensors".to_string(),
                "weights.layer-000".to_string(),
                weight_id,
                weight_bytes,
            ),
            (
                "deployments/apple10-tp1/rank-0/archive.safetensors".to_string(),
                "deployments.apple10-tp1.rank-0.archive".to_string(),
                encoded_archive.payload_id,
                encoded_archive.compressed_bytes,
            ),
        ];

        (protected, payloads, fake_mtl4_archive)
    }

    #[test]
    fn prepared_contract_validation_and_error_paths() {
        let base_serving = sample_serving_contract();
        let base_allocs = sample_allocations();

        // Valid baseline passes and resolves completion_token_capacity 0 -> 8.
        let valid = PreparedContract::new(base_serving.clone(), base_allocs.clone(), vec![]);
        valid.validate().expect("valid contract must pass");
        assert_eq!(valid.resolved_completion_token_capacity(), 8);

        // Positive literal completion_token_capacity is preserved.
        let mut s = base_serving.clone();
        s.completion_token_capacity = 12;
        assert_eq!(
            PreparedContract::new(s, base_allocs.clone(), vec![]).resolved_completion_token_capacity(),
            12
        );

        // execution_abi is strictly descriptive and NEVER gates loading.
        let mut s = base_serving.clone();
        s.execution_abi = 999;
        PreparedContract::new(s, base_allocs.clone(), vec![])
            .validate()
            .expect("unrecognized execution_abi must NOT block loading");

        // Bad model_contract_version (0 or 4) rejected.
        for bad_ver in [0, 4] {
            let mut s = base_serving.clone();
            s.model_contract_version = bad_ver;
            assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());
        }

        // Bad payload_format_version rejected.
        let mut s = base_serving.clone();
        s.payload_format_version = 3;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Missing VisionCapacity rejected.
        let mut s = base_serving.clone();
        s.vision = None;
        let err = PreparedContract::new(s, base_allocs.clone(), vec![])
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("VisionCapacity"));

        // Non-zero text-only VisionCapacity rejected.
        let mut s = base_serving.clone();
        s.vision = Some(VisionCapacity {
            feature_slots: 4,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: vec![],
        });
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Invalid embedding_tables index rejected.
        let mut s = base_serving.clone();
        s.graphs[0].embedding_tables.push(0);
        let err = PreparedContract::new(s, base_allocs.clone(), vec![])
            .validate()
            .unwrap_err();
        assert!(err.to_string().contains("absent embedding-table"));

        // Zero state_rows_per_request rejected.
        let mut s = base_serving.clone();
        s.continuation.as_mut().unwrap().state_rows_per_request = 0;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Unaligned 256 B state region rejected.
        let mut s = base_serving.clone();
        s.continuation.as_mut().unwrap().regions[1].offset_bytes = 384;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Duplicate graph name rejected.
        let mut s = base_serving.clone();
        let dup = s.graphs[0].clone();
        s.graphs.push(dup);
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Duplicate plane name rejected.
        let mut s = base_serving.clone();
        let dup_plane = s.cache_geometry.as_ref().unwrap().planes[0].clone();
        s.cache_geometry.as_mut().unwrap().planes.push(dup_plane);
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Overlapping initializer spans rejected.
        let overlapping = vec![
            Initializer {
                allocation_id: 1,
                destination_offset: 0,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: vec![1; 32],
                        offset: 0,
                        nbytes: 1024,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
            Initializer {
                allocation_id: 1,
                destination_offset: 512,
                source: Some(PayloadUse {
                    slice: Some(PayloadSlice {
                        payload_id: vec![1; 32],
                        offset: 0,
                        nbytes: 1024,
                    }),
                    role: PayloadRole::Weights as i32,
                }),
            },
        ];
        assert!(PreparedContract::new(base_serving.clone(), base_allocs.clone(), overlapping)
            .validate()
            .is_err());

        // StartupTuning overlapping request input buffer (allocation 2) rejected.
        let mut s = base_serving.clone();
        s.startup_tuning[0].output_allocations.push(2);
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // StartupTuning status overlapping STATE_ROWS (allocation 4) rejected.
        let mut s = base_serving.clone();
        s.startup_tuning[0].status_allocation_id = 4;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Sampling temperature <= 0 rejected; range clamping verified.
        let mut s = base_serving.clone();
        s.sampling_defaults.as_mut().unwrap().temperature = 0.0;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());
        let clamped = base_serving
            .sampling_defaults
            .as_ref()
            .unwrap()
            .resolve_request(Some(9.0), Some(999), Some(0.01), Some(0.9), None, None, None);
        assert_eq!(clamped.temperature, 2.0);
        assert_eq!(clamped.top_k, 128);
        assert_eq!(clamped.top_p, 0.1);
        assert_eq!(clamped.min_p, 0.05); // No range declared -> fixed at default.

        // Frontend enum 0 rejected.
        let mut s = base_serving.clone();
        s.frontend.as_mut().unwrap().tools.as_mut().unwrap().kind =
            ToolParserKind::Unspecified as i32;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Coupled UE8M0 scale stride mismatch (90 instead of 96 for S_elems=3072) rejected.
        let mut s = base_serving.clone();
        s.tensors[0]
            .scale_plane
            .as_mut()
            .unwrap()
            .scale_row_stride_bytes = 90;
        assert!(PreparedContract::new(s, base_allocs.clone(), vec![]).validate().is_err());

        // Geometry fingerprint is deterministic regardless of plane declaration order.
        let g1 = base_serving.cache_geometry.clone().unwrap();
        let mut g2 = g1.clone();
        g2.planes.reverse();
        assert_eq!(g1.geometry_fingerprint(), g2.geometry_fingerprint());
    }

    #[test]
    fn safetensors_16k_directory_and_packed_roundtrip_and_signing() {
        let dir = temp_dir("roundtrip");
        let _cleanup = TempCleanup(dir.clone());

        let key = test_signing_key(0x42);
        let (protected, payloads, raw_archive) = build_signed_fixture(&key);

        let named: Vec<NamedPayload<'_>> = payloads
            .iter()
            .map(|(rel, tname, pid, bytes)| NamedPayload {
                payload_id: *pid,
                directory_rel_path: rel.clone(),
                packed_tensor_name: tname.clone(),
                bytes: bytes.as_slice(),
            })
            .collect();

        let dir_core = dir.join("dir_core");
        write_directory_ingot(
            &dir_core,
            &protected,
            vec!["apple10-tp1".to_string()],
            &named,
        )
        .expect("write_directory_ingot");

        let packed_core = dir.join("packed.safetensors");
        write_packed_ingot(
            &packed_core,
            &protected,
            vec!["apple10-tp1".to_string()],
            &named,
        )
        .expect("write_packed_ingot");

        // Build offline publisher.json trust store.
        let trust_file = PublisherTrustFile {
            publishers: vec![PublisherProfile {
                name: "Superalloy Official".to_string(),
                namespace: "superalloy-official".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: false,
            }],
            revoked_fingerprints: vec![],
        };
        let trust_path = dir.join("publisher.json");
        fs::write(&trust_path, serde_json::to_vec_pretty(&trust_file).unwrap()).unwrap();
        let trust = PublisherTrustStore::from_json_file(&trust_path).expect("load publisher.json");

        // Verify directory core + inspect_json + zero-copy mmap + initializer zero-fill.
        let verified_dir = VerifiedCore::open(&dir_core, &trust).expect("verify directory core");
        assert_eq!(verified_dir.container.form(), ContainerForm::Directory);
        assert_eq!(
            verified_dir.container.primary().header().data_start as usize % INGOT_ALIGNMENT,
            0
        );

        let report_json = inspect_json(&verified_dir).expect("inspect_json");
        let parsed: serde_json::Value = serde_json::from_str(&report_json).expect("valid json");
        assert_eq!(parsed["verified"], true);
        assert_eq!(parsed["container_form"], "directory");
        assert_eq!(
            parsed["deployments"][0]["resolved_completion_token_capacity"],
            8
        );

        // Initializer-authoritative materialization: [0..16384] filled, [16384..32768] ZERO, [32768..40960] filled.
        let alloc0 = &verified_dir.deployments[0].ranks[0].allocations[0];
        let inits = &verified_dir.deployments[0].ranks[0].initializers;
        let materialized =
            materialize_allocation(alloc0, inits, &verified_dir.container).expect("materialize");
        assert_eq!(materialized.len(), 512 * 1024);
        assert_eq!(&materialized[0..16_384], &payloads[0].3[0..16_384]);
        assert!(materialized[16_384..32_768].iter().all(|&b| b == 0));
        assert_eq!(&materialized[32_768..40_960], &payloads[0].3[16_384..24_576]);
        assert!(materialized[40_960..].iter().all(|&b| b == 0));

        // Keyless pack & unpack conversions preserve signatures without any signing key.
        let repacked = dir.join("repacked.safetensors");
        verified_dir
            .container
            .pack_to_file(&repacked)
            .expect("pack_to_file");
        let verified_repacked =
            VerifiedCore::open(&repacked, &trust).expect("verify repacked core");
        assert_eq!(verified_repacked.container.form(), ContainerForm::Packed);

        let unpacked = dir.join("unpacked_dir");
        verified_repacked
            .container
            .unpack_to_directory(&unpacked)
            .expect("unpack_to_directory");
        let verified_unpacked =
            VerifiedCore::open(&unpacked, &trust).expect("verify unpacked core");
        assert_eq!(verified_unpacked.container.form(), ContainerForm::Directory);

        // Verify packed core authorization, .verified cache install, and .mtl4archive materialization.
        let verified_packed = VerifiedCore::open(&packed_core, &trust).expect("verify packed core");
        // Wrong namespace rejected.
        assert!(
            VerifiedCore::open(&packed_core, &trust)
                .unwrap()
                .authorize("wrong-namespace", true)
                .is_err()
        );
        let authorized = verified_packed
            .authorize("superalloy-official", true)
            .expect("authorize");

        // Zero-copy mmap of aligned tensor in packed container succeeds with 16 KiB pointer alignment.
        let (mapped, logical_len) = authorized
            .container()
            .primary()
            .mmap_tensor_readonly("weights.layer-000")
            .expect("mmap_tensor_readonly");
        assert_eq!((mapped.as_ptr() as usize) % INGOT_ALIGNMENT, 0);
        assert_eq!(logical_len, payloads[0].3.len());
        assert_eq!(&mapped.as_slice()[..logical_len], payloads[0].3.as_slice());

        // Install into hardlinked .verified blob cache and materialize verified .mtl4archive.
        let cache = VerifiedBlobCache::open(dir.join("blob_cache")).expect("open cache");
        let entry = cache
            .install_authorized("test-dense", "v1", &authorized)
            .expect("install_authorized");
        assert!(entry.verified_marker.is_file());
        let reopened = cache
            .open_verified_entry("test-dense", "v1", &trust)
            .expect("open_verified_entry");
        assert_eq!(reopened.core_body.model_identity, "test-dense-v1");

        let archive_path = cache
            .materialize_verified_archive(&authorized, "apple10-tp1", 0)
            .expect("materialize_verified_archive");
        assert!(archive_path.is_file());
        assert_eq!(fs::read(&archive_path).unwrap(), raw_archive);
    }

    #[test]
    fn tamper_bad_signature_revoked_key_and_bad_chunk_count_rejected() {
        let dir = temp_dir("tamper");
        let _cleanup = TempCleanup(dir.clone());

        let key = test_signing_key(0x77);
        let other_key = test_signing_key(0x88);
        let (protected, payloads, raw_archive) = build_signed_fixture(&key);

        let named: Vec<NamedPayload<'_>> = payloads
            .iter()
            .map(|(rel, tname, pid, bytes)| NamedPayload {
                payload_id: *pid,
                directory_rel_path: rel.clone(),
                packed_tensor_name: tname.clone(),
                bytes: bytes.as_slice(),
            })
            .collect();

        let packed_path = dir.join("core.safetensors");
        write_packed_ingot(
            &packed_path,
            &protected,
            vec!["apple10-tp1".to_string()],
            &named,
        )
        .expect("write_packed_ingot");

        let mut trust = PublisherTrustStore::new();
        trust
            .add_profile(PublisherProfile {
                name: "Official".to_string(),
                namespace: "superalloy-official".to_string(),
                public_key: key.verifying_key().to_bytes(),
                development: false,
            })
            .unwrap();

        // 1. Revoked key in publisher trust store is rejected immediately.
        let mut revoked_trust = trust.clone();
        revoked_trust.revoke_fingerprint(key_fingerprint(&key.verifying_key()));
        assert!(VerifiedCore::open(&packed_path, &revoked_trust).is_err());

        // 2. Wrong signing key rejected.
        let mut wrong_trust = PublisherTrustStore::new();
        wrong_trust
            .add_profile(PublisherProfile {
                name: "Other".to_string(),
                namespace: "superalloy-official".to_string(),
                public_key: other_key.verifying_key().to_bytes(),
                development: false,
            })
            .unwrap();
        assert!(VerifiedCore::open(&packed_path, &wrong_trust).is_err());

        // 3. Flip a single byte in the weight payload -> `authorize(..., verify_all_payloads=true)` MUST fail.
        let sf = SafetensorsFile::open(&packed_path).unwrap();
        let entry = sf.header().tensor("weights.layer-000").unwrap();
        let tamper_offset = sf.header().data_start + entry.offset + 123;
        drop(sf);

        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&packed_path)
            .unwrap();
        f.seek(SeekFrom::Start(tamper_offset)).unwrap();
        let mut b = [0u8; 1];
        std::io::Read::read_exact(&mut f, &mut b).unwrap();
        b[0] ^= 0xFF;
        f.seek(SeekFrom::Start(tamper_offset)).unwrap();
        f.write_all(&b).unwrap();
        f.sync_data().unwrap();
        drop(f);

        let v = VerifiedCore::open(&packed_path, &trust).expect("metadata signature still intact");
        let err = v
            .authorize("superalloy-official", true)
            .expect_err("tampered payload byte must fail SHA-256 verification");
        assert!(err.to_string().contains("tampered"));

        // 4. Executable chunk-count mismatch fails BEFORE decoder runs, and tampered chunk fails.
        let enc = encode_executable(9, ExecutableKind::Mtl4Archive, &raw_archive).unwrap();
        let mut bad_count = enc.resource.clone();
        bad_count.chunk_sha256.clear();
        let err = verify_and_decode_executable(&bad_count, &enc.compressed_bytes).unwrap_err();
        assert!(err.to_string().contains("chunk commitment count mismatch"));

        let mut bad_bytes = enc.compressed_bytes.clone();
        bad_bytes[0] ^= 0x01;
        let err = verify_and_decode_executable(&enc.resource, &bad_bytes).unwrap_err();
        assert!(err.to_string().contains("SHA-256 verification failed"));

        // 5. Duplicate JSON key in safetensors header rejected.
        let dup_path = dir.join("dup_header.safetensors");
        let bad_json = br#"{"a":{"dtype":"U8","shape":[16384],"data_offsets":[0,16384]},"a":{"dtype":"U8","shape":[16384],"data_offsets":[0,16384]}}"#;
        let padded_len = superalloy_flux::align_up(8 + bad_json.len(), INGOT_ALIGNMENT) - 8;
        let mut hdr = bad_json.to_vec();
        hdr.resize(padded_len, b' ');
        let mut df = fs::File::create(&dup_path).unwrap();
        df.write_all(&(padded_len as u64).to_le_bytes()).unwrap();
        df.write_all(&hdr).unwrap();
        df.write_all(&vec![0u8; INGOT_ALIGNMENT]).unwrap();
        assert!(SafetensorsFile::open(&dup_path).is_err());

        // 6. Unaligned safetensors header rejected.
        let unaligned_path = dir.join("unaligned.safetensors");
        let ok_json = br#"{"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}}"#;
        let mut uf = fs::File::create(&unaligned_path).unwrap();
        uf.write_all(&(ok_json.len() as u64).to_le_bytes()).unwrap();
        uf.write_all(ok_json).unwrap();
        uf.write_all(&[0u8; 16]).unwrap();
        assert!(SafetensorsFile::open(&unaligned_path).is_err());

        // 7. Empty metadata container still obeys 16 KiB header alignment.
        let empty_meta = BTreeMap::new();
        let simple_path = dir.join("simple.safetensors");
        write_aligned_safetensors(&simple_path, &empty_meta, &[("t0", &[1u8; 100]), ("t1", &[2u8; 200])])
            .unwrap();
        let opened = SafetensorsFile::open(&simple_path).unwrap();
        assert_eq!(opened.header().tensor("t0").unwrap().offset, 0);
        assert_eq!(opened.header().tensor("t1").unwrap().offset, INGOT_ALIGNMENT as u64);
    }

    #[test]
    fn vision_frontend_enums_path_security_and_zstd_single_frame() {
        let dir = temp_dir("extra_gates");
        let _cleanup = TempCleanup(dir.clone());

        // Vision-enabled contract requires non-zero ImagePreprocessorKind & ImageLayoutKind.
        let mut s = sample_serving_contract();
        s.vision = Some(VisionCapacity {
            feature_slots: 16,
            features_per_request: 4,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![64, 128, 256],
        });
        // Missing image_preprocessor/image_layout fails.
        assert!(PreparedContract::new(s.clone(), sample_allocations(), vec![])
            .validate()
            .is_err());

        // Unspecified (0) image_preprocessor fails.
        s.frontend.as_mut().unwrap().image_preprocessor =
            Some(ImagePreprocessorKind::Unspecified as i32);
        s.frontend.as_mut().unwrap().image_layout = Some(ImageLayoutKind::PatchFlatNhwc as i32);
        assert!(PreparedContract::new(s.clone(), sample_allocations(), vec![])
            .validate()
            .is_err());

        // Valid vision frontend passes.
        s.frontend.as_mut().unwrap().image_preprocessor =
            Some(ImagePreprocessorKind::StandardRgbResize as i32);
        PreparedContract::new(s.clone(), sample_allocations(), vec![])
            .validate()
            .expect("valid vision contract must pass");

        // Unsorted or non-multiple patch_capacities rejected.
        s.vision.as_mut().unwrap().patch_capacities = vec![256, 64];
        assert!(PreparedContract::new(s.clone(), sample_allocations(), vec![])
            .validate()
            .is_err());

        // Path traversal rejected on directory companion resolution.
        assert!(crate::safetensors::resolve_safe_relative_path(&dir, "../escape.safetensors").is_err());
        assert!(crate::safetensors::resolve_safe_relative_path(&dir, "/abs/escape.safetensors").is_err());

        // Extra trailing bytes appended after a valid zstd frame (even with updated SHA-256) rejected.
        let raw = vec![0x55u8; 4096];
        let enc = encode_executable(42, ExecutableKind::Program, &raw).unwrap();
        let mut with_trailing = enc.compressed_bytes.clone();
        with_trailing.extend_from_slice(&[0x00, 0x01, 0x02, 0x03]);
        let mut res_trailing = enc.resource.clone();
        res_trailing.stored.as_mut().unwrap().nbytes = with_trailing.len() as u64;
        res_trailing.chunk_sha256 = vec![sha256_bytes(&with_trailing).to_vec()];
        assert!(verify_and_decode_executable(&res_trailing, &with_trailing).is_err());

        // Sweep arbitrary payload lengths across 16 KiB boundaries (0, 1, 16383, 16384, 16385, 49152).
        let lengths = [0usize, 1, 7, 16_383, 16_384, 16_385, 32_769];
        let bufs: Vec<(String, Vec<u8>)> = lengths
            .iter()
            .enumerate()
            .map(|(i, &len)| (format!("tensor_{i}"), vec![(i as u8).wrapping_add(1); len]))
            .collect();
        let pairs: Vec<(&str, &[u8])> = bufs
            .iter()
            .map(|(n, b)| (n.as_str(), b.as_slice()))
            .collect();
        let sweep_path = dir.join("sweep.safetensors");
        write_aligned_safetensors(&sweep_path, &BTreeMap::new(), &pairs).expect("sweep write");
        let sf = SafetensorsFile::open(&sweep_path).expect("sweep open");
        for (name, expected) in &bufs {
            let entry = sf.header().tensor(name).expect("tensor present");
            assert_eq!(entry.offset as usize % INGOT_ALIGNMENT, 0);
            assert_eq!(sf.read_tensor(name).unwrap(), *expected);
        }
    }

    #[test]
    fn core_parameter_spec_validation_and_protobuf_roundtrip() {
        use prost::Message;

        // 1. Valid core parameters + ValueSource::CoreParameter (43) binding pass validation
        //    and round-trip cleanly through Protobuf wire format.
        assert_eq!(ValueSource::CoreParameter as i32, 43);

        let mut s = sample_serving_contract();
        s.core_parameters = vec![
            CoreParameterSpec {
                name: "steering_scale".to_string(),
                default_value: 0.0,
                min_value: 0.0,
                max_value: 1.0,
                affects_prefix_cache: true,
                parameter_index: 0,
            },
            CoreParameterSpec {
                name: "alpha".to_string(),
                default_value: 0.5,
                min_value: -1.0,
                max_value: 2.0,
                affects_prefix_cache: false,
                parameter_index: 1,
            },
        ];
        s.graphs[0].inputs.push(ValueBinding {
            allocation_id: 2,
            byte_offset: 64,
            source: ValueSource::CoreParameter as i32,
            indexing: InputIndexing::ActiveRow as i32,
            value_offset: 0,
            padding: 0,
            core_parameter_index: 0,
        });

        let prepared =
            PreparedContract::from_serving_contract(s.clone(), sample_allocations(), vec![])
                .expect("valid core parameters must pass");
        let encoded = prepared.serving.encode_to_vec();
        let decoded = ServingContract::decode(encoded.as_slice()).expect("decode contract");
        assert_eq!(decoded.core_parameters, s.core_parameters);
        assert_eq!(decoded.graphs[0].inputs[1].source, 43);
        assert_eq!(decoded.graphs[0].inputs[1].core_parameter_index, 0);

        // 2. Empty name rejected.
        let mut bad_empty = s.clone();
        bad_empty.core_parameters[0].name = String::new();
        assert!(
            PreparedContract::from_serving_contract(bad_empty, sample_allocations(), vec![])
                .is_err()
        );

        // 3. Duplicate name rejected.
        let mut bad_dup_name = s.clone();
        bad_dup_name.core_parameters[1].name = "steering_scale".to_string();
        assert!(
            PreparedContract::from_serving_contract(bad_dup_name, sample_allocations(), vec![])
                .is_err()
        );

        // 4. Duplicate parameter_index rejected.
        let mut bad_dup_idx = s.clone();
        bad_dup_idx.core_parameters[1].parameter_index = 0;
        assert!(
            PreparedContract::from_serving_contract(bad_dup_idx, sample_allocations(), vec![])
                .is_err()
        );

        // 5. Non-finite bounds/defaults rejected.
        for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bad_nan = s.clone();
            bad_nan.core_parameters[0].default_value = bad_val;
            assert!(
                PreparedContract::from_serving_contract(bad_nan, sample_allocations(), vec![])
                    .is_err()
            );
        }

        // 6. Out-of-order bounds (min > default or default > max) rejected.
        let mut bad_range1 = s.clone();
        bad_range1.core_parameters[0].min_value = 0.5;
        bad_range1.core_parameters[0].default_value = 0.25;
        assert!(
            PreparedContract::from_serving_contract(bad_range1, sample_allocations(), vec![])
                .is_err()
        );

        let mut bad_range2 = s.clone();
        bad_range2.core_parameters[0].default_value = 1.5;
        bad_range2.core_parameters[0].max_value = 1.0;
        assert!(
            PreparedContract::from_serving_contract(bad_range2, sample_allocations(), vec![])
                .is_err()
        );

        // 7. ValueSource::CoreParameter referencing undeclared core_parameter_index rejected.
        let mut bad_binding = s.clone();
        bad_binding.graphs[0].inputs[1].core_parameter_index = 7;
        assert!(
            PreparedContract::from_serving_contract(bad_binding, sample_allocations(), vec![])
                .is_err()
        );

        // 8. Legacy v1..v3 contract with empty core_parameters passes cleanly.
        let legacy = sample_serving_contract();
        assert!(legacy.core_parameters.is_empty());
        PreparedContract::from_serving_contract(legacy, sample_allocations(), vec![])
            .expect("legacy contract without core_parameters must pass");
    }

    #[test]
    fn speculative_contract_validation_protobuf_and_inspect() {
        use prost::Message;

        // 1. Valid dflash2 with rotated ring verify (#120) and SSD PLE.
        let mut s = sample_serving_contract();
        s.speculative = Some(SpeculativeContract {
            method: "dflash2".to_string(),
            draft_tokens: 7,
            ring_entries: 10,
            target_layer_ids: vec![2, 10, 18, 26],
            ple_storage: "ssd".to_string(),
            valid_vocabulary: 32_000,
        });
        let prepared =
            PreparedContract::from_serving_contract(s.clone(), sample_allocations(), vec![])
                .expect("valid dflash2 contract must pass");
        let encoded = prepared.serving.encode_to_vec();
        let decoded = ServingContract::decode(encoded.as_slice()).expect("decode contract");
        assert_eq!(decoded.speculative, s.speculative);

        // 2. Valid mtp without ring verify and UMA PLE.
        let mut s_mtp = sample_serving_contract();
        s_mtp.speculative = Some(SpeculativeContract {
            method: "mtp".to_string(),
            draft_tokens: 3,
            ring_entries: 0,
            target_layer_ids: vec![31],
            ple_storage: "uma".to_string(),
            valid_vocabulary: 0,
        });
        PreparedContract::from_serving_contract(s_mtp, sample_allocations(), vec![])
            .expect("valid mtp contract must pass");

        // 3. Valid disabled ("none" and "").
        for m in ["none", ""] {
            let mut s_none = sample_serving_contract();
            s_none.speculative = Some(SpeculativeContract {
                method: m.to_string(),
                draft_tokens: 0,
                ring_entries: 0,
                target_layer_ids: vec![],
                ple_storage: "none".to_string(),
                valid_vocabulary: 0,
            });
            PreparedContract::from_serving_contract(s_none, sample_allocations(), vec![])
                .expect("disabled speculative contract must pass");
        }

        // 4. Invalid method rejected.
        let mut bad_method = s.clone();
        bad_method.speculative.as_mut().unwrap().method = "eagle".to_string();
        assert!(
            PreparedContract::from_serving_contract(bad_method, sample_allocations(), vec![])
                .is_err()
        );

        // 5. Invalid ple_storage rejected.
        let mut bad_ple = s.clone();
        bad_ple.speculative.as_mut().unwrap().ple_storage = "ramdisk".to_string();
        assert!(
            PreparedContract::from_serving_contract(bad_ple, sample_allocations(), vec![])
                .is_err()
        );

        // 6. Enabled with draft_tokens == 0 or > completion_token_capacity (8) rejected.
        for bad_k in [0u32, 9u32] {
            let mut bad = s.clone();
            bad.speculative.as_mut().unwrap().draft_tokens = bad_k;
            assert!(
                PreparedContract::from_serving_contract(bad, sample_allocations(), vec![])
                    .is_err()
            );
        }

        // 7. ring_entries > 0 but < draft_tokens + 2 rejected.
        let mut bad_ring = s.clone();
        bad_ring.speculative.as_mut().unwrap().ring_entries = 8; // < 7 + 2 = 9
        assert!(
            PreparedContract::from_serving_contract(bad_ring, sample_allocations(), vec![])
                .is_err()
        );

        // 8. valid_vocabulary > vocab.vocabulary rejected.
        let mut bad_vocab = s.clone();
        bad_vocab.speculative.as_mut().unwrap().valid_vocabulary = 99_999;
        assert!(
            PreparedContract::from_serving_contract(bad_vocab, sample_allocations(), vec![])
                .is_err()
        );

        // 9. Inspect summary surfaces speculative fields accurately.
        let insp = SpeculativeInspect::from_contract(s.speculative.as_ref());
        assert_eq!(insp.method, "dflash2");
        assert_eq!(insp.draft_tokens, 7);
        assert_eq!(insp.ring_entries, 10);
        assert_eq!(insp.ple_storage, "ssd");
        assert_eq!(insp.valid_vocabulary, 32_000);
        let default_insp = SpeculativeInspect::from_contract(None);
        assert_eq!(default_insp.method, "none");
        assert_eq!(default_insp.ple_storage, "none");
    }
}
