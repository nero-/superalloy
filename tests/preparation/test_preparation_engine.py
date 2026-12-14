"""Comprehensive unit tests for the recipe-free M1 ``smelt`` preparation engine."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.cli import main as smelt_cli_main
from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.completion import COMPLETION_HEADER_WORDS, CompletionFieldIndex
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.direct import DirectRequest, DirectRunner, philox4x32_10
from smelt.preparation import (
    EXECUTION_ABI_VERSION,
    INGOT_PAGE_ALIGN_BYTES,
    METAL4_STRIDE_ALIGN_BYTES,
    MODEL_CONTRACT_VERSION,
    ORDERED_STAGES,
    PAYLOAD_FORMAT_VERSION,
    POISON_PATTERN_BYTES,
    STATE_ALIGN_BYTES,
    ArgBindingKind,
    BarrierKind,
    CacheGeometryContract,
    CheckpointContractError,
    CoreStorage,
    DeviceProfile,
    DirectWeightLoader,
    DynamicCapacityGroup,
    FrontendContract,
    ImageLayoutKind,
    ImagePreprocessorKind,
    IngotOutputFormat,
    InputIndexingKind,
    KernelTacticSelector,
    M5_PRO_ROOFLINE_PROFILE,
    OpType,
    PagePlaneContract,
    PreparedBuildArtifacts,
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    ReasoningParserContract,
    ReasoningParserKind,
    RebuildManifest,
    RelocationKind,
    RuntimeCoreExporter,
    ScalePlaneDescRecord,
    ScratchArenaPlanner,
    ScratchTensorRequest,
    ServingContractSpec,
    Sizing,
    StateAccessKind,
    StorageClass,
    SymbolicArgBinding,
    TensorDescRecord,
    ToolParserContract,
    ToolParserKind,
    TuningCache,
    TypedRelocation,
    ValueSourceKind,
    VocabContract,
    WeightTensorHandle,
    compute_compile_cache_key,
    iter_weight_handles,
    make_poison_buffer,
    persistent_copy,
    persistent_empty,
    persistent_zeros,
    plan_catalog_scratch,
    total_weight_bytes,
    validate_program_kind,
    validate_quant_contract_shapes,
    weight_container,
    write_aligned_ingot_safetensors,
)


def test_core_storage_four_classes_and_transient_retirement() -> None:
    storage = CoreStorage(rank=0)
    w = storage.allocate_persistent("w0", 4096)
    assert w.alignment == INGOT_PAGE_ALIGN_BYTES
    assert w.aligned_nbytes == INGOT_PAGE_ALIGN_BYTES

    r = storage.allocate_retained("r0", 512)
    assert r.alignment == STATE_ALIGN_BYTES

    s = storage.allocate_scratch_arena("scratch_arena", 1024)
    assert s.storage_class is StorageClass.SCRATCH_ARENA
    assert s.nbytes == 1024

    # Alignment enforcement per class
    with pytest.raises(ValueError, match="16384"):
        storage.allocate_persistent("bad_w", 1024, alignment=256)
    with pytest.raises(ValueError, match="256"):
        storage.allocate_retained("bad_r", 1024, alignment=128)

    # Dynamic groups: 1 STATE_ROWS per rank, 1+ KV_PAGES planes
    state_alloc = storage.allocate_dynamic(
        "state.pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
        planned_units=16,
    )
    assert state_alloc.nbytes == 16 * 512
    with pytest.raises(ValueError, match="Only one STATE_ROWS"):
        storage.allocate_dynamic(
            "state.pool2",
            Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
        )

    kv0 = storage.allocate_dynamic(
        "kv.k", Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64), planned_units=8
    )
    kv1 = storage.allocate_dynamic(
        "kv.v", Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64), planned_units=8
    )
    assert len(storage.kv_plane_allocations) == 2
    assert (kv0.id, kv1.id) == tuple(a.id for a in storage.kv_plane_allocations)

    # Transient allocations only inside context manager and retired on exit.
    with pytest.raises(RuntimeError, match="transient_scope"):
        storage._allocate_transient_internal(
            name="leaked", nbytes=256, alignment=128, dtype="u8", shape=()
        )

    with storage.transient_scope("load_weights") as scope:
        t1 = scope.allocate("tmp_buf", 8192, alignment=METAL4_STRIDE_ALIGN_BYTES)
        assert t1.storage_class is StorageClass.TRANSIENT
        assert not t1.retired
        assert storage.summary().active_transient_bytes == 8192
        with pytest.raises(RuntimeError, match="Unretired TRANSIENT"):
            storage.exportable_allocations()

    assert t1.retired
    assert storage.summary().active_transient_bytes == 0
    assert storage.summary().peak_transient_bytes == 8192
    assert storage.summary().retired_transient_count == 1
    exportable = storage.exportable_allocations()
    assert all(a.storage_class is not StorageClass.TRANSIENT for a in exportable)

    # Typed relocation validation
    storage.add_relocation(r.id, TypedRelocation(0, w.id, 0, RelocationKind.GPU_ADDRESS_64))
    assert len(storage.get(r.id).relocations) == 1
    with pytest.raises(ValueError, match="transient/retired"):
        storage.add_relocation(r.id, TypedRelocation(8, t1.id, 0))


def test_scratch_arena_strip_packing_and_poison_guards() -> None:
    planner = ScratchArenaPlanner("test_prog")
    planner.add("residual", 4096, first_op=0, last_op=10)
    # Disjoint per-layer temporaries should reuse the exact same offsets.
    for layer in range(6):
        op_base = 1 + layer
        planner.add(f"L{layer}.q", 2048, first_op=op_base, last_op=op_base)
        planner.add(f"L{layer}.k", 1024, first_op=op_base, last_op=op_base)

    plan = planner.plan(allocation_id=7)
    plan.verify_non_overlapping()
    assert plan.peak_bytes == 4096 + 2048 + 1024
    assert plan.naive_sum_bytes == 4096 + 6 * (2048 + 1024)
    assert plan.compression_ratio > 2.5
    for b in plan.bindings:
        assert b.allocation_id == 7
        assert b.byte_offset % STATE_ALIGN_BYTES == 0

    # Poison guard redzones for qualification
    guarded = planner.plan(allocation_id=7, poison_guard_bytes=256)
    guarded.verify_non_overlapping()
    assert guarded.peak_bytes > plan.peak_bytes
    for b in guarded.bindings:
        assert b.poison_before_offset == b.byte_offset - 256
        assert b.poison_after_offset == b.byte_offset + b.aligned_nbytes

    # Poison pattern buffer
    pbuf = make_poison_buffer(16)
    assert bytes(pbuf[:4]) == POISON_PATTERN_BYTES
    assert bytes(pbuf[12:16]) == POISON_PATTERN_BYTES

    # Multi-program catalog strip-packing
    cat = plan_catalog_scratch(
        {
            "small": [ScratchTensorRequest("a", 1024, 0, 1)],
            "large": [
                ScratchTensorRequest("x", 8192, 0, 2),
                ScratchTensorRequest("y", 4096, 1, 1),
            ],
        },
        allocation_id=7,
    )
    cat.verify_all()
    assert cat.peak_bytes == 12_288
    assert cat.peak_program_name == "large"


def test_persistent_weight_container_and_direct_weight_loader(tmp_path: Path) -> None:
    @weight_container
    @dataclass
    class ToyWeights:
        embed: WeightTensorHandle
        proj: WeightTensorHandle
        bias: WeightTensorHandle

    storage = CoreStorage()
    tw = ToyWeights(
        embed=persistent_empty(storage, "embed", (16, 32), "bf16"),
        proj=persistent_zeros(storage, "proj", (32, 32), "fp32"),
        bias=persistent_copy(storage, "bias", np.arange(32, dtype=np.float32)),
    )
    handles = list(iter_weight_handles(tw))
    assert [h.name for h in handles] == ["embed", "proj", "bias"]
    assert total_weight_bytes(tw, aligned=True) == 3 * INGOT_PAGE_ALIGN_BYTES
    assert total_weight_bytes(tw, aligned=False) == (16 * 32 * 2) + (32 * 32 * 4) + (32 * 4)

    # Write a 16 KiB aligned ingot safetensors file + config.json and test lazy DirectWeightLoader.
    w_arr = np.zeros((16, 32), dtype=np.uint32)  # 4-bit packed for K=256 -> w_cols=32
    s_arr = np.ones((16, 4), dtype=np.float32)   # group_size=64 -> scales_cols=4
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    st_path = write_aligned_ingot_safetensors(
        ckpt_dir / "model.safetensors",
        {
            "layer0.weight": ("U32", w_arr.shape, w_arr.tobytes()),
            "layer0.scales": ("F32", s_arr.shape, s_arr.tobytes()),
        },
        metadata={"format": "test-ingot"},
    )

    with DirectWeightLoader(st_path, is_ingot_core=True, require_16k_alignment=True) as loader:
        qinfo = loader.validate_config_quant_contract()
        assert qinfo["quantized"] is True
        assert qinfo["validated_pairs"] == 1
        loaded_s = loader.get_tensor("layer0.scales")
        np.testing.assert_array_equal(loaded_s, s_arr)

    # Shape refutation catches bits*group mismatch and .g_idx rejection
    validate_quant_contract_shapes(
        bits=4, group_size=64, weight_shape=(16, 32), scales_shape=(16, 4), in_features=256
    )
    with pytest.raises(CheckpointContractError, match="Quant contract mismatch"):
        validate_quant_contract_shapes(
            bits=4, group_size=64, weight_shape=(16, 32), scales_shape=(16, 2)
        )
    with pytest.raises(CheckpointContractError, match="g_idx"):
        validate_quant_contract_shapes(
            bits=4,
            group_size=64,
            weight_shape=(16, 32),
            scales_shape=(16, 4),
            tensor_names=("layer0.g_idx",),
        )


def test_programs_recorder_catalog_validation_and_banned_kinds() -> None:
    for banned in ("proposal", "verification", "packed_speculative"):
        with pytest.raises(ValueError, match="Banned program kind"):
            validate_program_kind(banned)

    # All 11 serving kinds + StartupTuning validate cleanly.
    assert len(list(ProgramKind)) == 12
    for kind in ProgramKind:
        assert validate_program_kind(kind.value) is kind

    # 31-slot MTL4ArgumentTable cap enforced.
    with pytest.raises(ValueError, match="out of range"):
        SymbolicArgBinding.buffer(31, allocation_id=1)

    # Coupled UE8M0 scale-stride check on TensorDescRecord (K=2880 -> S_elems=3072 -> 96 B, not 90 B).
    with pytest.raises(ValueError, match="Coupled UE8M0 scale-stride mismatch"):
        TensorDescRecord(
            id=1,
            name="bad_mxfp4",
            dtype="fp4_e2m1",
            dimensions=(2880, 128),
            strides=(1, 3072),
            data_allocation_id=1,
            scale_plane=ScalePlaneDescRecord(
                scale_allocation_id=2, scale_byte_offset=0, scale_row_stride_bytes=90
            ),
        )

    storage = CoreStorage()
    buf_a = storage.allocate_retained("buf_a", 4096)
    buf_b = storage.allocate_retained("buf_b", 4096)
    frame_a = storage.allocate_retained("frame_idx", 256)
    seq_a = storage.allocate_retained("sub_seq", 256)

    sig = ProgramSignature(
        name="decode_b1",
        kind=ProgramKind.DECODE,
        batch_capacity=1,
        token_capacity=1,
        allows_dual_frame_pipeline=True,
    )
    rec = ProgramRecorder(sig)
    rec.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
    rec.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
    rec.dispatch(
        "gemm_bf16",
        "gemm_bf16_32x32",
        grid=(4, 1, 1),
        tg=(128, 1, 1),
        bindings=(
            SymbolicArgBinding.buffer(0, buf_a.id, 0),
            SymbolicArgBinding.buffer(1, buf_b.id, 0),
        ),
        barrier_before=BarrierKind.DEVICE_FLUSH,
    )
    rec.buffer_copy(
        SymbolicArgBinding.buffer(0, buf_b.id, 0),
        SymbolicArgBinding.buffer(1, buf_a.id, 0),
        nbytes=512,
        barrier_before=BarrierKind.EXEC_ONLY,
    )
    rec.buffer_fill(SymbolicArgBinding.buffer(0, buf_a.id, 0), nbytes=256, value=0)
    prog = rec.finalize()
    assert [op.op_type for op in prog.ops] == [
        OpType.COMPUTE_DISPATCH,
        OpType.BUFFER_COPY,
        OpType.BUFFER_FILL,
    ]

    catalog = ProgramCatalog()
    catalog.add_program(prog)
    catalog.validate(storage)


def _make_minimal_artifacts() -> PreparedBuildArtifacts:
    storage = CoreStorage(rank=0)
    w = storage.allocate_persistent("w.embed", 16_384, dtype="bf16")
    frame_a = storage.allocate_retained("abi.frame_index", 256, dtype="i32")
    seq_a = storage.allocate_retained("abi.submission_sequence", 256, dtype="i64")
    prefill_row = storage.allocate_retained("abi.prefill_row", 256, dtype="i32")
    cont_alloc = storage.allocate_dynamic(
        "state.continuation_pool",
        Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=16),
        planned_units=16,
    )
    storage.allocate_dynamic(
        "kv.k",
        Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64),
        planned_units=16,
    )
    arena = storage.allocate_scratch_arena("scratch_arena", 4096)

    catalog = ProgramCatalog()
    specs = [
        ProgramSignature("init_b1", ProgramKind.INIT, batch_capacity=1),
        ProgramSignature("snapshot_b1", ProgramKind.SNAPSHOT, batch_capacity=1),
        ProgramSignature("restore_b1", ProgramKind.RESTORE, batch_capacity=1),
        ProgramSignature(
            "prefill_128",
            ProgramKind.PREFILL,
            batch_capacity=1,
            prefill_capacity=128,
            skips_lm_head=True,
        ),
        ProgramSignature(
            "terminal_prefill_128",
            ProgramKind.TERMINAL_PREFILL,
            batch_capacity=1,
            prefill_capacity=128,
            skips_lm_head=False,
        ),
        ProgramSignature(
            "decode_b1",
            ProgramKind.DECODE,
            batch_capacity=1,
            token_capacity=1,
            allows_dual_frame_pipeline=True,
        ),
        ProgramSignature(
            "decode_b4",
            ProgramKind.DECODE,
            batch_capacity=4,
            token_capacity=4,
            allows_dual_frame_pipeline=True,
        ),
        ProgramSignature(
            "mixed_b2_p128",
            ProgramKind.MIXED,
            batch_capacity=2,
            prefill_capacity=128,
            binds_prefill_row=True,
        ),
        ProgramSignature(
            "mixed_b4_p128",
            ProgramKind.MIXED,
            batch_capacity=4,
            prefill_capacity=128,
            binds_prefill_row=True,
        ),
    ]
    for sig in specs:
        rec = ProgramRecorder(sig)
        rec.bind_input(frame_a.id, ValueSourceKind.FRAME_INDEX)
        rec.bind_input(seq_a.id, ValueSourceKind.SUBMISSION_SEQUENCE)
        if sig.binds_prefill_row:
            rec.bind_input(prefill_row.id, ValueSourceKind.PREFILL_ROW)
        rec.dispatch(
            "gemm_bf16",
            "gemm_bf16_32x32",
            grid=(1, 1, 1),
            tg=(128, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, w.id, 0),
                SymbolicArgBinding.buffer(1, arena.id, 0),
            ),
        )
        rec.register_scratch_interval("tmp", 2048, 0, 0)
        rec.record_state_access(cont_alloc.id, 0, 512, 512, StateAccessKind.READ_WRITE)
        catalog.add_program(rec.finalize())

    contract = ServingContractSpec(
        model_id="toy/model",
        identity="toy-v1",
        vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
        sampling_defaults=DefaultSamplingParameters(temperature=0.6, top_p=0.95, top_k=20),
        vision=VisionCapacity(),
        frontend=FrontendContract(
            tools=ToolParserContract(kind=ToolParserKind.XML_FUNCTION_CALL),
            reasoning=ReasoningParserContract(kind=ReasoningParserKind.THINK_TAGS),
        ),
        cache_geometry=CacheGeometryContract(
            page_tokens=64,
            planes=(PagePlaneContract("k_bf16", 4096),),
            row_plane_name="state.continuation_pool",
            row_bytes=512,
        ),
        continuation=ContinuationPoolLayout(
            total_rows=16,
            execution_rows=4,
            row_bytes=512,
            regions=(StateRegion("final_hidden", 0, 256),),
        ),
        max_active=4,
        max_sequence_tokens=8192,
        prefill_chunk_size=128,
        page_tokens=64,
        catalog=catalog,
        rebuild_manifest=RebuildManifest(
            reproduction_args=("export", "--recipe", "toy"),
            recipe_name="toy",
            arm_name="bf16",
            model_id="toy/model",
            hardware_identity=M5_PRO_ROOFLINE_PROFILE.hardware_identity,
        ),
        completion_token_capacity=0,  # verifies default resolution -> 8
    )
    return PreparedBuildArtifacts(
        storage=storage,
        catalog=catalog,
        contract=contract,
        weight_payloads={"w.embed": bytes(16_384)},
        inspection_summary={"serving_residency_limit_bytes": 1024**3},
    )


def test_serving_contract_validation_and_protobuf_wire_encoding() -> None:
    artifacts = _make_minimal_artifacts()
    c = artifacts.contract
    c.validate(artifacts.storage)
    assert c.execution_abi == EXECUTION_ABI_VERSION
    assert c.model_contract_version == MODEL_CONTRACT_VERSION
    assert c.payload_format_version == PAYLOAD_FORMAT_VERSION
    assert c.resolved_completion_token_capacity() == 8

    pb1 = c.to_protobuf_bytes()
    pb2 = c.to_protobuf_bytes()
    assert len(pb1) > 100
    assert pb1 == pb2  # deterministic wire bytes

    # Frontend enum 0 strictly rejected
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(tools=ToolParserContract(kind=ToolParserKind.UNSPECIFIED)).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(reasoning=ReasoningParserContract(kind=ReasoningParserKind.UNSPECIFIED)).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(image_preprocessor=ImagePreprocessorKind.UNSPECIFIED).validate()
    with pytest.raises(ValueError, match="UNSPECIFIED"):
        FrontendContract(image_layout=ImageLayoutKind.UNSPECIFIED).validate()


def test_tuning_selector_m0_roofline_and_compile_cache_keys(tmp_path: Path) -> None:
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)
    assert selector.profile.submission.mode == "direct_cb_split_250"
    assert selector.profile.submission.ops_per_cb_split == 250

    # MXFP4: qmv4_mxfp4 at M <= M_cross; act_prescale_half + gemm_mxfp4_a16_inline at prefill
    dec_mx = selector.select_linear(precision="mxfp4", m=1, n=4096, k=2560)
    assert dec_mx.kernel_name == "qmv4_mxfp4"
    assert dec_mx.entry_point == "qmv4_mxfp4_bm1"
    assert dec_mx.prepass_kernel is None

    pref_mx = selector.select_linear(precision="mxfp4", m=512, n=9728, k=2560)
    assert pref_mx.kernel_name == "gemm_mxfp4_a16"
    assert pref_mx.entry_point == "gemm_mxfp4_a16_inline_64x64"
    assert pref_mx.prepass_kernel == "act_prescale_half"

    # QA8: qmv4_qa8 at M <= M_cross; bf16_int4_tgdequant at prefill
    dec_qa = selector.select_linear(precision="int4_qa8", m=4, n=4096, k=2560)
    assert dec_qa.kernel_name == "qmv4_qa8"
    assert dec_qa.entry_point == "qmv4_qa8_bm4"

    pref_qa = selector.select_linear(precision="int4_qa8", m=512, n=9728, k=2560)
    assert pref_qa.kernel_name == "gemm_bf16_int4"
    assert pref_qa.entry_point == "gemm_bf16_int4_tgdequant_128x64"

    # Compile cache key sensitivity: source, options, device identity
    k1 = compute_compile_cache_key(
        kernel_name="gemm_bf16", entry_point="gemm_bf16_128x64", required_threads_per_threadgroup=128
    )
    k2 = compute_compile_cache_key(
        kernel_name="gemm_bf16",
        entry_point="gemm_bf16_128x64",
        required_threads_per_threadgroup=128,
        compiler_options=("-ffast-math",),
    )
    k3 = compute_compile_cache_key(
        kernel_name="gemm_bf16",
        entry_point="gemm_bf16_128x64",
        required_threads_per_threadgroup=128,
        device=DeviceProfile(name="Apple M5 Ultra"),
    )
    assert len({k1, k2, k3}) == 3

    cache = TuningCache(tmp_path / "cache")
    cache.put(k1, {"tile": "128x64"})
    assert TuningCache(tmp_path / "cache").get(k1) == {"tile": "128x64"}


def test_nine_stage_runtime_core_exporter_directory_and_packed(tmp_path: Path) -> None:
    exporter = RuntimeCoreExporter(device=M5_PRO_ROOFLINE_PROFILE)

    # Directory export
    dir_res = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "out_dir",
        output_format=IngotOutputFormat.DIRECTORY,
    )
    assert tuple(s.stage for s in dir_res.stages) == ORDERED_STAGES
    assert (tmp_path / "out_dir" / "contract.pb").is_file()
    assert (tmp_path / "out_dir" / "weights.safetensors").is_file()
    # Verify emitted weights.safetensors strictly satisfies 16 KiB ingot alignment!
    with DirectWeightLoader(
        tmp_path / "out_dir" / "weights.safetensors",
        is_ingot_core=True,
        require_16k_alignment=True,
    ) as loader:
        assert loader.has_tensor("w.embed")

    # Packed single-file .safetensors export
    packed_res = exporter.export(
        recipe_name="toy",
        arm_name="bf16",
        build_fn=lambda _loader, _dev: _make_minimal_artifacts(),
        output_path=tmp_path / "toy_packed.safetensors",
        output_format=IngotOutputFormat.PACKED,
    )
    assert packed_res.output_path.is_file()
    with DirectWeightLoader(
        packed_res.output_path, is_ingot_core=True, require_16k_alignment=True
    ) as loader:
        assert loader.has_tensor("ingot.contract.pb")
        assert loader.has_tensor("ingot.archive.mtl4")
        assert loader.has_tensor("weights.w.embed")


def test_direct_runner_poison_scratch_and_philox_batch_invariance() -> None:
    # Philox subsequence=0 guard
    assert philox4x32_10(0, 42, subsequence=0) == philox4x32_10(0, 42, subsequence=0)
    with pytest.raises(ValueError, match="subsequence"):
        philox4x32_10(0, 42, subsequence=1)

    # Run target request solo (B=1)
    art1 = _make_minimal_artifacts()
    r1 = DirectRunner(
        contract=art1.contract,
        storage=art1.storage,
        catalog=art1.catalog,
        eager=True,
        poison_scratch=True,
    )
    req_solo = DirectRequest(
        request_id="target",
        prompt_tokens=tuple(range(10, 150)),  # forces chunked Prefill -> TerminalPrefill -> Decode
        max_new_tokens=5,
        seed=1337,
    )
    r1.admit(req_solo)
    steps1 = r1.run_until_complete()
    assert len(req_solo.emitted_tokens) == 5
    assert all(s.null_row_intact and s.inactive_lanes_intact for s in steps1)
    assert all(s.plan.scratch_poisoned for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.PREFILL for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.TERMINAL_PREFILL for s in steps1)
    assert any(s.plan.program_kind is ProgramKind.DECODE and s.plan.inflight_frames == 2 for s in steps1)

    # Snapshot + Restore check
    snap_step = r1.snapshot_request(req_solo, "ckpt0")
    rest_step = r1.restore_request(req_solo, "ckpt0")
    assert snap_step.plan.program_kind is ProgramKind.SNAPSHOT and snap_step.null_row_intact
    assert rest_step.plan.program_kind is ProgramKind.RESTORE and rest_step.null_row_intact

    # Verify Execution ABI 6 (2, C, 16 + T) completion record shape
    assert r1.completion_records.shape == (2, 4, COMPLETION_HEADER_WORDS + 8)
    last_step = steps1[-1]
    lane0_rec = last_step.completion_record_slice[0]
    assert lane0_rec[CompletionFieldIndex.GENERATED_TOKENS] == 5

    # Run identical seeded request co-scheduled with 3 noisy peers (B=4): MUST produce bit-identical tokens!
    art4 = _make_minimal_artifacts()
    r4 = DirectRunner(
        contract=art4.contract,
        storage=art4.storage,
        catalog=art4.catalog,
        eager=True,
        poison_scratch=True,
    )
    req_target_b4 = DirectRequest(
        request_id="target",
        prompt_tokens=tuple(range(10, 150)),
        max_new_tokens=5,
        seed=1337,
    )
    r4.admit(req_target_b4)
    for peer_idx in range(3):
        r4.admit(
            DirectRequest(
                request_id=f"noise-{peer_idx}",
                prompt_tokens=tuple(range(200 + peer_idx * 5, 250 + peer_idx * 5)),
                max_new_tokens=5,
                seed=9000 + peer_idx,
            )
        )
    steps4 = r4.run_until_complete()
    assert all(s.null_row_intact for s in steps4)
    assert req_target_b4.emitted_tokens == req_solo.emitted_tokens


def test_smelt_cli_plan_export_debug_serve_with_explicit_recipe(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    class ExplicitToyRecipe:
        name = "toy"
        is_implemented = True

        def build_prepared_artifacts(self, **_kwargs: Any) -> PreparedBuildArtifacts:
            return _make_minimal_artifacts()

    recipes = (ExplicitToyRecipe(),)

    assert smelt_cli_main(["plan", "--recipe", "toy", "--arm", "bf16", "--json"], recipes=recipes) == 0
    plan_data = json.loads(capsys.readouterr().out)
    assert plan_data["program_count"] == 9

    out_dir = tmp_path / "cli_ingot"
    assert (
        smelt_cli_main(
            ["export", "--recipe", "toy", "--arm", "bf16", "--output", str(out_dir), "--json"],
            recipes=recipes,
        )
        == 0
    )
    exp_data = json.loads(capsys.readouterr().out)
    assert len(exp_data["stages"]) == 9
    assert (out_dir / "contract.pb").is_file()

    assert (
        smelt_cli_main(
            [
                "debug-serve",
                "--recipe",
                "toy",
                "--arm",
                "bf16",
                "--direct",
                "--eager",
                "--prompt-tokens",
                "64",
                "--decode-steps",
                "3",
                "--json",
            ],
            recipes=recipes,
        )
        == 0
    )
    dbg_data = json.loads(capsys.readouterr().out)
    assert dbg_data["all_null_rows_intact"] is True
    assert len(dbg_data["requests"]["diag-0"]) == 3
