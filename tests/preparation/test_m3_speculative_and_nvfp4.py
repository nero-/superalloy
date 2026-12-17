"""Comprehensive M3 preparation tests: recipe-free speculative contracts, DFlash2/MTP-DSpark
configs, zero-copy rotated ring verify geometry (#120), FP64 softcap + valid-vocabulary masking,
fused 3D NVFP4 expert stack + MXFP8 MTP sidecar loading, and end-to-end crucible export.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.components.capacity import ProgramKind, VisionCapacity
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout, StateRegion
from smelt.preparation.contract import (
    CacheGeometryContract,
    FrontendContract,
    PagePlaneContract,
    RebuildManifest,
    ServingContractSpec,
    VocabContract,
)
from smelt.preparation.core_storage import CoreStorage, DynamicCapacityGroup, Sizing
from smelt.preparation.loaders.nvfp4_modelopt import (
    DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR,
    Nvfp4ConversionRefusedError,
    e4m3_to_fp64,
    is_nvfp4_modelopt_checkpoint,
    open_nvfp4_modelopt,
    pack_nvfp4,
    quantize_fp8_e4m3,
)
from smelt.preparation.programs import (
    ProgramCatalog,
    ProgramRecorder,
    ProgramSignature,
    StateAccessKind,
    SymbolicArgBinding,
    ValueSourceKind,
)
from smelt.preparation.runtime_core import (
    IngotOutputFormat,
    PreparedBuildArtifacts,
    RuntimeCoreExporter,
)
from smelt.preparation.speculative import (
    DEFAULT_RING_ENTRIES,
    DFlash2PrepConfig,
    MtpDsparkPrepConfig,
    PleStorageMode,
    RingVerifyLayout,
    SpeculativeContractSpec,
    SpeculativeMethod,
    apply_post_softcap_fp64,
    apply_valid_vocabulary_mask_fp64,
    verify_dflash2_logits_fp64,
)


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = dict(metadata)
    chunks: list[bytes] = []
    cursor = 0
    for name in sorted(tensors.keys()):
        dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [cursor, cursor + len(raw)],
        }
        chunks.append(raw)
        cursor += len(raw)
    raw_hdr = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw_hdr)))
        f.write(raw_hdr)
        for c in chunks:
            f.write(c)
    return path


def test_speculative_configs_and_contract_validation() -> None:
    dflash = DFlash2PrepConfig(
        block_size=8,
        target_layer_ids=(2, 10, 18, 26),
        mask_token_id=200_000,
        selector_rank=256,
        selector_top_k=256,
        final_logit_softcapping=30.0,
        selector_softcap_mode="post_softcap",
        valid_vocabulary=200_058,
        require_embed_norm=True,
    )
    dflash.validate()
    assert dflash.draft_tokens == 7
    spec_df = dflash.to_speculative_contract(
        ring_entries=DEFAULT_RING_ENTRIES,
        ple_storage=PleStorageMode.SSD,
    )
    assert spec_df.normalized_method == "dflash2"
    assert spec_df.draft_tokens == 7
    assert spec_df.ring_entries == 10
    assert spec_df.normalized_ple_storage == "ssd"
    assert spec_df.valid_vocabulary == 200_058
    spec_df.validate(completion_token_capacity=8, vocabulary=200_704)

    mtp = MtpDsparkPrepConfig(
        block_size=4,
        markov_rank=256,
        markov_head_type="dspark",
        target_layer_ids=(37, 38, 39),
        num_hidden_layers=40,
    )
    mtp.validate()
    assert mtp.draft_tokens == 3
    spec_mtp = mtp.to_speculative_contract(ple_storage=PleStorageMode.UMA)
    assert spec_mtp.normalized_method == "mtp"
    assert spec_mtp.draft_tokens == 3
    assert spec_mtp.normalized_ple_storage == "uma"

    # Negative validation checks.
    with pytest.raises(ValueError, match="method"):
        SpeculativeContractSpec(method="unsupported", draft_tokens=1).validate()
    with pytest.raises(ValueError, match="ple_storage"):
        SpeculativeContractSpec(method="mtp", draft_tokens=1, ple_storage="ramdisk").validate()
    with pytest.raises(ValueError, match="draft_tokens"):
        SpeculativeContractSpec(method="dflash2", draft_tokens=0).validate()
    with pytest.raises(ValueError, match="ring_entries"):
        SpeculativeContractSpec(method="dflash2", draft_tokens=7, ring_entries=8).validate()
    with pytest.raises(ValueError, match="valid_vocabulary"):
        SpeculativeContractSpec(
            method="dflash2", draft_tokens=3, valid_vocabulary=5000
        ).validate(vocabulary=4096)


def test_ring_verify_layout_zero_copy_geometry_and_rank_costs() -> None:
    layout = RingVerifyLayout(
        num_sliding_layers=18,
        num_kv_heads=8,
        head_dim=128,
        window_size=1024,
        draft_tokens=7,
        ring_entries=10,
        kv_dtype_bytes=2,
        max_active=4,
    )
    layout.validate()

    # Exact modular rotation across steps & draft offsets.
    seen = {layout.verify_rotation_index(step=13, draft_offset=d) for d in range(8)}
    assert len(seen) == 8
    assert seen == {3, 4, 5, 6, 7, 8, 9, 0}

    tp1 = layout.rank_costs(tensor_parallel=1)
    tp2 = layout.rank_costs(tensor_parallel=2)
    assert tp1.zero_copy_verified is True
    assert tp1.staging_copy_bytes == 0
    assert tp1.retain_copy_bytes == 0
    assert tp1.saved_copy_bytes_per_step > tp1.total_ring_bytes
    assert tp1.entry_bytes_per_layer == 2 * 8 * 128 * 2 * 4  # 16384 B (256-aligned)
    assert tp1.ring_bytes_per_layer == tp1.entry_bytes_per_layer * 10
    assert tp1.total_ring_bytes == tp1.ring_bytes_per_layer * 18
    assert tp2.kv_heads_per_rank == 4
    assert tp2.total_ring_bytes == tp1.total_ring_bytes // 2

    # Insufficient ring entries (< draft_tokens + 2) must fail closed.
    bad_layout = RingVerifyLayout(
        num_sliding_layers=4,
        num_kv_heads=4,
        head_dim=64,
        window_size=512,
        draft_tokens=7,
        ring_entries=8,
    )
    with pytest.raises(ValueError, match="ring_entries"):
        bad_layout.validate()


def test_dflash2_fp64_post_softcap_preserves_neg_inf_and_valid_vocab_mask() -> None:
    logits = np.array(
        [
            [-120.0, -30.0, 0.0, 15.0, 30.0, 120.0, -np.inf, 9.0, 42.0],
        ],
        dtype=np.float64,
    )
    masked = apply_valid_vocabulary_mask_fp64(logits, valid_vocabulary=7)
    assert np.all(np.isneginf(masked[0, 7:]))
    assert np.isneginf(masked[0, 6])

    capped = apply_post_softcap_fp64(masked, cap=30.0)
    expected_finite = 30.0 * np.tanh(logits[0, :6] / 30.0)
    np.testing.assert_allclose(capped[0, :6], expected_finite, rtol=0.0, atol=1e-14)
    assert np.all(np.isneginf(capped[0, 6:]))
    assert not np.any(np.isnan(capped))

    combined = verify_dflash2_logits_fp64(
        logits,
        final_logit_softcapping=30.0,
        valid_vocabulary=7,
        selector_softcap_mode="post_softcap",
    )
    np.testing.assert_array_equal(combined, capped)


def test_nvfp4_modelopt_loader_supports_2d_and_fused_3d_experts_and_mxfp8_sidecar(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(20261216)

    # 1. Dense 2D NVFP4 layer (K=272 -> Metal 4 stride S_elems=512, zero padding tail).
    w_dense_f32 = rng.standard_normal((16, 272), dtype=np.float32) * 0.5
    p_dense = pack_nvfp4(w_dense_f32)
    ref_dense = p_dense.dequantize_fp64()
    raw_dense_p = p_dense.packed[:, : 272 // 2]
    raw_dense_s = p_dense.scales[:, : 272 // 16]

    # 2. Fused 3D NVFP4 expert stacks (w13_weight & w2_weight) with per-expert amax & outer_scale_denominator!
    num_experts = 4
    w13_packed_list: list[np.ndarray] = []
    w13_scales_list: list[np.ndarray] = []
    w13_amax = np.empty((num_experts,), dtype=np.float32)
    ref_w13 = np.empty((num_experts, 32, 256), dtype=np.float64)
    for e in range(num_experts):
        w_e = rng.standard_normal((32, 256), dtype=np.float32) * (0.25 * (e + 1))
        pe = pack_nvfp4(w_e)
        w13_packed_list.append(pe.packed)
        w13_scales_list.append(pe.scales)
        w13_amax[e] = np.float32(pe.global_scale * DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR)
        ref_w13[e] = pe.dequantize_fp64()

    w2_f32 = rng.standard_normal((num_experts, 16, 128), dtype=np.float32) * 0.4
    p_w2 = pack_nvfp4(w2_f32)
    ref_w2 = p_w2.dequantize_fp64()
    w2_amax_scalar = np.array(
        p_w2.global_scale * DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR, dtype=np.float32
    )
    outer_denom = np.array(DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR, dtype=np.float32)

    main_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        # Standard 2D NVFP4
        "model.layers.0.self_attn.q_proj.weight": ("U8", raw_dense_p.shape, raw_dense_p.tobytes()),
        "model.layers.0.self_attn.q_proj.weight_scale": (
            "F8_E4M3",
            raw_dense_s.shape,
            raw_dense_s.tobytes(),
        ),
        "model.layers.0.self_attn.q_proj.weight_scale_2": (
            "F32",
            (),
            np.array(p_dense.global_scale, dtype=np.float32).tobytes(),
        ),
        # Fused 3D expert w13 (per-expert amax + outer_scale_denominator)
        "model.layers.0.mlp.experts.w13_weight": (
            "U8",
            (num_experts, 32, 128),
            np.stack(w13_packed_list, axis=0).tobytes(),
        ),
        "model.layers.0.mlp.experts.w13_weight_scale": (
            "F8_E4M3",
            (num_experts, 32, 16),
            np.stack(w13_scales_list, axis=0).tobytes(),
        ),
        "model.layers.0.mlp.experts.w13_weight_amax": (
            "F32",
            (num_experts,),
            w13_amax.tobytes(),
        ),
        "model.layers.0.mlp.experts.w13_weight_outer_scale_denominator": (
            "F32",
            (),
            outer_denom.tobytes(),
        ),
        # Fused 3D expert w2 (K=128 -> padded to 256, scalar amax + outer_scale_denominator)
        "model.layers.0.mlp.experts.w2_weight": (
            "U8",
            (num_experts, 16, 64),
            p_w2.packed[:, :, :64].tobytes(),
        ),
        "model.layers.0.mlp.experts.w2_weight_scale": (
            "F8_E4M3",
            (num_experts, 16, 8),
            p_w2.scales[:, :, :8].tobytes(),
        ),
        "model.layers.0.mlp.experts.w2_weight_amax": (
            "F32",
            (),
            w2_amax_scalar.tobytes(),
        ),
        "model.layers.0.mlp.experts.w2_weight_outer_scale_denominator": (
            "F32",
            (),
            outer_denom.tobytes(),
        ),
    }

    ckpt_dir = tmp_path / "fused_nvfp4_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_algo": "NVFP4"}}),
        encoding="utf-8",
    )
    _write_safetensors(ckpt_dir / "model.safetensors", main_tensors)

    # 3. MXFP8 sidecar shard (`mtp.safetensors`) with F8_E4M3 + UE8M0 block-32 scales!
    mtp_w_f64 = rng.standard_normal((8, 64)) * 2.0
    mtp_blocks = mtp_w_f64.reshape(8, 2, 32)
    mtp_amax = np.max(np.abs(mtp_blocks), axis=-1)
    mtp_exp = np.ceil(np.log2(np.maximum(mtp_amax / 448.0, 2.0**-126))).astype(np.int32)
    mtp_ue8m0 = np.clip(mtp_exp + 127, 1, 254).astype(np.uint8)
    mtp_scale_f64 = np.exp2(mtp_ue8m0.astype(np.float64) - 127.0)
    mtp_q_u8 = quantize_fp8_e4m3(mtp_blocks / mtp_scale_f64[..., None]).reshape(8, 64)
    expected_mtp_f64 = (
        e4m3_to_fp64(mtp_q_u8).reshape(8, 2, 32) * mtp_scale_f64[..., None]
    ).reshape(8, 64)

    _write_safetensors(
        ckpt_dir / "mtp.safetensors",
        {
            "mtp.0.fc.weight": ("F8_E4M3", (8, 64), mtp_q_u8.tobytes()),
            "mtp.0.fc.weight_scale": ("U8", (8, 2), mtp_ue8m0.tobytes()),
            "mtp.0.norm.weight": ("F32", (64,), np.ones(64, dtype=np.float32).tobytes()),
        },
    )

    assert is_nvfp4_modelopt_checkpoint(None, main_tensors.keys()) is True

    with open_nvfp4_modelopt(ckpt_dir) as loader:
        layers = loader.quantized_layer_names()
        assert "model.layers.0.self_attn.q_proj" in layers
        assert "model.layers.0.mlp.experts.w13_weight" in layers
        assert "model.layers.0.mlp.experts.w2_weight" in layers

        # Verify 2D layer parity + Metal 4 256-aligned stride.
        r_dense = loader.repack_layer("model.layers.0.self_attn.q_proj")
        assert r_dense.packed.s_elems == 512
        assert r_dense.packed.scale_stride == 32
        np.testing.assert_allclose(r_dense.dequantize_fp64(), ref_dense, rtol=1e-6, atol=1e-6)

        # Verify fused 3D w13 per-expert global scales parity.
        r_w13 = loader.repack_layer("model.layers.0.mlp.experts.w13_weight")
        assert r_w13.packed.num_experts == num_experts
        assert r_w13.packed.expert_global_scales is not None
        assert r_w13.metadata["is_fused_expert_stack"] is True
        assert r_w13.metadata["per_expert_global_scale"] is True
        np.testing.assert_allclose(r_w13.dequantize_fp64(), ref_w13, rtol=1e-5, atol=1e-5)

        # Verify fused 3D w2 padding (K=128 -> s_elems=256) + parity.
        r_w2 = loader.repack_layer("model.layers.0.mlp.experts.w2_weight")
        assert r_w2.packed.num_experts == num_experts
        assert r_w2.packed.s_elems == 256
        assert r_w2.packed.scale_stride == 16
        np.testing.assert_allclose(r_w2.dequantize_fp64(), ref_w2, rtol=1e-5, atol=1e-5)

        # Affine conversion remains strictly refused.
        with pytest.raises(Nvfp4ConversionRefusedError):
            loader.repack_layer("model.layers.0.mlp.experts.w13_weight", target_format="pqa8")

        # Verify MXFP8 MTP sidecar discovery & exact FP64 dequantization!
        assert "mtp.safetensors" in loader.sidecar_files
        assert loader.mxfp8_sidecar_layers() == ("mtp.0.fc",)
        assert "mtp.0.norm.weight" in loader.sidecar_tensor_names()
        deq_mtp = loader.dequantize_mxfp8_layer_fp64("mtp.0.fc")
        np.testing.assert_allclose(deq_mtp, expected_mtp_f64, rtol=0.0, atol=1e-12)


def test_runtime_core_exporter_wires_speculative_contract_through_crucible(
    tmp_path: Path,
) -> None:
    crucible = pytest.importorskip("superalloy_crucible")
    sk_hex, pk_hex = crucible.generate_ed25519_keypair()

    spec_cfg = DFlash2PrepConfig(
        block_size=4,
        target_layer_ids=(1, 3, 5),
        mask_token_id=250,
        selector_rank=64,
        selector_top_k=64,
        final_logit_softcapping=30.0,
        selector_softcap_mode="post_softcap",
        valid_vocabulary=900,
        require_embed_norm=True,
    )
    spec_contract = spec_cfg.to_speculative_contract(
        ring_entries=10,
        ple_storage=PleStorageMode.SSD,
    )

    def build_fn(_loader: Any, device: Any) -> PreparedBuildArtifacts:
        storage = CoreStorage(rank=0)
        w_alloc = storage.allocate_persistent("w.main", 16_384, dtype="fp32")
        frame_alloc = storage.allocate_retained("abi.frame_index", 256, dtype="i32")
        seq_alloc = storage.allocate_retained("abi.submission_sequence", 256, dtype="i64")
        cont_alloc = storage.allocate_dynamic(
            "state.continuation_pool",
            Sizing(DynamicCapacityGroup.STATE_ROWS, unit_bytes=512, maximum=32),
            planned_units=32,
        )
        storage.allocate_dynamic(
            "kv.layer0.k",
            Sizing(DynamicCapacityGroup.KV_PAGES, unit_bytes=4096, maximum=64),
            planned_units=16,
        )
        scratch_alloc = storage.allocate_scratch_arena("scratch_arena", 4096)

        rec = ProgramRecorder(
            ProgramSignature(
                name="speculative_b1_k3",
                kind=ProgramKind.SPECULATIVE,
                batch_capacity=1,
                token_capacity=4,
                draft_tokens=3,
                verify_tokens=4,
                packed_token_capacity=4,
                state_rows_per_request=1,
            ),
        )
        rec.bind_input(frame_alloc.id, ValueSourceKind.FRAME_INDEX)
        rec.bind_input(seq_alloc.id, ValueSourceKind.SUBMISSION_SEQUENCE)
        rec.dispatch(
            "dummy_spec",
            "dummy_spec",
            grid=(1, 1, 1),
            tg=(1, 1, 1),
            bindings=(
                SymbolicArgBinding.buffer(0, w_alloc.id, 0),
                SymbolicArgBinding.buffer(1, scratch_alloc.id, 0),
            ),
        )
        rec.record_state_access(cont_alloc.id, 0, 512, 512, StateAccessKind.READ_WRITE)
        catalog = ProgramCatalog()
        catalog.add_program(rec.finalize())

        contract = ServingContractSpec(
            model_id="org/test-speculative-export",
            identity="test-speculative-export-v1",
            vocab=VocabContract(vocabulary=1024, input_vocabulary=1024, eos_token_ids=(2,)),
            sampling_defaults=DefaultSamplingParameters(temperature=0.7, top_p=0.95),
            vision=VisionCapacity(),
            frontend=FrontendContract(position_dimensions=1),
            cache_geometry=CacheGeometryContract(
                page_tokens=64,
                planes=(PagePlaneContract("kv.layer0.k", 4096),),
                row_plane_name="state.continuation_pool",
                row_bytes=512,
            ),
            continuation=ContinuationPoolLayout(
                total_rows=32,
                execution_rows=4,
                row_bytes=512,
                regions=(StateRegion("final_hidden", 0, 256),),
            ),
            max_active=4,
            max_sequence_tokens=8192,
            prefill_chunk_size=128,
            page_tokens=64,
            completion_token_capacity=8,
            catalog=catalog,
            rebuild_manifest=RebuildManifest(
                reproduction_args=("--speculative", "dflash2"),
                recipe_name="unit_test_recipe",
                arm_name="mxfp4_dflash2",
                model_id="org/test-speculative-export",
                hardware_identity=device.hardware_identity,
            ),
            speculative=spec_contract,
        )
        return PreparedBuildArtifacts(
            storage=storage,
            catalog=catalog,
            contract=contract,
            weight_payloads={"w.main": bytes([0x5A]) * 16_384},
            signing_key_hex=sk_hex,
            publisher_id="superalloy-test",
        )

    exporter = RuntimeCoreExporter()
    res = exporter.export(
        recipe_name="unit_test_recipe",
        arm_name="mxfp4_dflash2",
        build_fn=build_fn,
        output_path=tmp_path / "spec_core.safetensors",
        output_format=IngotOutputFormat.PACKED,
        use_crucible=True,
    )
    assert res.used_crucible is True

    verified = crucible.verify_ingot(str(res.output_path), pk_hex)
    assert verified["signature_verified"] is True
    spec_out = verified["deployments"][0]["speculative"]
    assert spec_out["method"] == SpeculativeMethod.DFLASH2.value
    assert spec_out["draft_tokens"] == 3
    assert spec_out["ring_entries"] == 10
    assert spec_out["target_layer_ids"] == [1, 3, 5]
    assert spec_out["ple_storage"] == "ssd"
    assert spec_out["valid_vocabulary"] == 900
