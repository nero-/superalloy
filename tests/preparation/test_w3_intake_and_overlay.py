"""Comprehensive Week 3 tests for NVFP4 ModelOpt, MXFP4 Quark/GPT-OSS/CSF, CheckpointOverlay, and tuning."""

from __future__ import annotations

import ast
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.preparation.loaders import (
    FP8_E4M3_LUT,
    MXFP4_VARIANT_CSF,
    MXFP4_VARIANT_GPT_OSS,
    MXFP4_VARIANT_QUARK,
    CheckpointFormat,
    CheckpointOverlayLoader,
    CheckpointOverlaySpec,
    Nvfp4ConversionRefusedError,
    OverlayContractError,
    OverlayEntry,
    PackedMxfp4,
    PackedMxfp4MoE,
    PackedNvfp4,
    compute_file_sha256,
    dequantize_fp4_e2m1,
    dequantize_mxfp4_tensor,
    dequantize_nvfp4,
    e4m3_to_fp64,
    f32_to_bf16_u16,
    inspect_checkpoint,
    open_checkpoint_overlay,
    open_mxfp4_checkpoint,
    open_nvfp4_modelopt,
    pack_mxfp4,
    pack_nvfp4,
    quantize_fp8_e4m3,
    refuse_nvfp4_to_affine_conversion,
    repack_mxfp4_to_metal4,
    repack_nvfp4_to_metal4,
    ue8m0_to_fp64,
    unpack_nibbles_even_low,
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.preparation.tuning import KernelTacticSelector, M5_PRO_ROOFLINE_PROFILE
from smelt.quant.csf import (
    CSF_ENCODING_32X2_V1,
    CSF_ENCODING_SLAB,
    encode_csf_32x2_v1,
    encode_csf_slab,
)


def _write_safetensors(
    path: Path,
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> Path:
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    chunks: list[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return path


def _numpy_dtype_to_st(dtype: np.dtype[Any]) -> str:
    return {
        np.dtype(np.uint8): "U8",
        np.dtype(np.uint16): "U16",
        np.dtype(np.uint32): "U32",
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int8): "I8",
    }[np.dtype(dtype)]


def _csf_to_st_entries(prefix: str, encoded: Any) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    out: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for key, arr in encoded.to_tensors(prefix).items():
        out[key] = (_numpy_dtype_to_st(arr.dtype), arr.shape, np.ascontiguousarray(arr).tobytes())
    return out


# ---------------------------------------------------------------------------
# 0. Dependency & Boundary Hygiene (Zero PyTorch / CUDA / MLX / alloys)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "smelt/preparation/loaders/nvfp4_modelopt.py",
        "smelt/preparation/loaders/mxfp4_quark.py",
        "smelt/preparation/overlay.py",
    ],
)
def test_w3_modules_are_pure_numpy_without_torch_cuda_mlx_or_alloys(rel_path: str) -> None:
    path = Path(__file__).resolve().parents[2] / rel_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"torch", "cuda", "triton", "mlx", "alloys", "qualify"})


# ---------------------------------------------------------------------------
# 1. OpenAI gpt-oss 3D MoE MXFP4 (K=2880 -> S_elems=3072, scale_stride=96 B)
#    & AMD Quark MXFP4 + MXFP4+CSF Lossless Intake
# ---------------------------------------------------------------------------


def test_repack_mxfp4_gpt_oss_3d_moe_k2880_exact_padding_and_fp64_parity() -> None:
    rng = np.random.default_rng(2880)
    num_experts, n_rows, k_logical = 4, 64, 2880
    num_blocks = k_logical // 32  # 90

    # Exact OpenAI gpt-oss 4D layout: blocks [E=4, N=64, 90, 16] + scales [E=4, N=64, 90] (UE8M0)
    blocks_u8 = rng.integers(0, 256, size=(num_experts, n_rows, num_blocks, 16), dtype=np.uint8)
    scales_u8 = rng.integers(115, 136, size=(num_experts, n_rows, num_blocks), dtype=np.uint8)

    # Independent FP64 reference directly from raw gpt-oss blocks + UE8M0 scales
    ref_nibbles = unpack_nibbles_even_low(blocks_u8)  # [4, 64, 90, 32]
    ref_fp64 = (
        dequantize_fp4_e2m1(ref_nibbles) * ue8m0_to_fp64(scales_u8)[..., None]
    ).reshape(num_experts, n_rows, k_logical)

    repacked = repack_mxfp4_to_metal4(blocks_u8, scales_u8, k_logical=k_logical)
    assert isinstance(repacked, PackedMxfp4MoE)
    assert repacked.num_experts == 4
    assert repacked.n_rows == 64
    assert repacked.k_logical == 2880
    assert repacked.s_elems == 3072
    assert repacked.scale_stride == 96
    assert repacked.packed.dtype == np.uint8
    assert repacked.scales.dtype == np.uint8
    assert repacked.packed.shape == (4, 64, 1536)
    assert repacked.scales.shape == (4, 64, 96)

    # Zero-filled padding tails [1440..1536) and [90..96)
    assert np.all(repacked.packed[:, :, 1440:1536] == 0)
    assert np.all(repacked.scales[:, :, 90:96] == 0)

    # Exact bit-identity on logical region
    np.testing.assert_array_equal(
        repacked.packed[:, :, :1440], blocks_u8.reshape(num_experts, n_rows, 1440)
    )
    np.testing.assert_array_equal(repacked.scales[:, :, :90], scales_u8)

    got_fp64 = repacked.dequantize_fp64()
    assert got_fp64.shape == (4, 64, 2880)
    assert float(np.max(np.abs(got_fp64 - ref_fp64))) < 1e-12


def test_open_mxfp4_gpt_oss_and_quark_checkpoints(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)

    # --- 1. OpenAI gpt-oss checkpoint ---
    gpt_dir = tmp_path / "gpt_oss_ckpt"
    gpt_dir.mkdir()
    (gpt_dir / "config.json").write_text(
        json.dumps(
            {
                "hidden_size": 2880,
                "num_local_experts": 2,
                "quantization_config": {"quant_method": "mxfp4"},
            }
        ),
        encoding="utf-8",
    )
    blocks = rng.integers(0, 256, size=(2, 16, 90, 16), dtype=np.uint8)
    scales = rng.integers(118, 134, size=(2, 16, 90), dtype=np.uint8)
    router = f32_to_bf16_u16(rng.standard_normal((2, 2880)).astype(np.float32))
    _write_safetensors(
        gpt_dir / "model.safetensors",
        {
            "model.layers.0.mlp.experts.down_proj_blocks": ("U8", blocks.shape, blocks.tobytes()),
            "model.layers.0.mlp.experts.down_proj_scales": ("U8", scales.shape, scales.tobytes()),
            "model.layers.0.mlp.router.weight": ("BF16", router.shape, router.tobytes()),
        },
    )

    insp_gpt = inspect_checkpoint(gpt_dir)
    assert insp_gpt.format is CheckpointFormat.MXFP4_GPT_OSS

    with open_mxfp4_checkpoint(gpt_dir) as loader:
        assert loader.variant == MXFP4_VARIANT_GPT_OSS
        assert loader.quantized_layer_names() == ("model.layers.0.mlp.experts.down_proj",)
        assert loader.unquantized_tensor_names() == ("model.layers.0.mlp.router.weight",)
        layer = loader.repack_layer("model.layers.0.mlp.experts.down_proj")
        assert isinstance(layer.packed, PackedMxfp4MoE)
        assert layer.packed.s_elems == 3072 and layer.packed.scale_stride == 96
        assert layer.csf_reconstructed is False
        ref = (
            dequantize_fp4_e2m1(unpack_nibbles_even_low(blocks))
            * ue8m0_to_fp64(scales)[..., None]
        ).reshape(2, 16, 2880)
        assert float(np.max(np.abs(layer.dequantize_fp64() - ref))) < 1e-12

    # --- 2. AMD Quark / OCP MXFP4 2D checkpoint ---
    quark_dir = tmp_path / "quark_mxfp4"
    quark_dir.mkdir()
    (quark_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "quark",
                    "global_quant_config": {
                        "weight": {"dtype": "fp4", "group_size": 32, "scale_format": "e8m0"}
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    w_f32 = rng.standard_normal((32, 2880)).astype(np.float32) * 0.1
    ref_mx = pack_mxfp4(w_f32)
    q_w = np.ascontiguousarray(ref_mx.packed[:, :1440])
    q_s = np.ascontiguousarray(ref_mx.scales[:, :90])
    _write_safetensors(
        quark_dir / "model.safetensors",
        {
            "model.layers.0.mlp.up_proj.weight": ("U8", q_w.shape, q_w.tobytes()),
            "model.layers.0.mlp.up_proj.weight_scale": ("U8", q_s.shape, q_s.tobytes()),
        },
    )

    insp_q = inspect_checkpoint(quark_dir)
    assert insp_q.format is CheckpointFormat.MXFP4_QUARK

    with open_mxfp4_checkpoint(quark_dir) as loader:
        assert loader.variant == MXFP4_VARIANT_QUARK
        repacked_q = loader.repack_layer("model.layers.0.mlp.up_proj")
        assert isinstance(repacked_q.packed, PackedMxfp4)
        assert repacked_q.packed.s_elems == 3072
        assert repacked_q.packed.scale_stride == 96
        np.testing.assert_array_equal(repacked_q.packed.packed, ref_mx.packed)
        np.testing.assert_array_equal(repacked_q.packed.scales, ref_mx.scales)
        assert (
            float(np.max(np.abs(repacked_q.dequantize_fp64() - dequantize_mxfp4_tensor(ref_mx))))
            < 1e-12
        )


@pytest.mark.parametrize("encoding", [CSF_ENCODING_32X2_V1, CSF_ENCODING_SLAB])
def test_mxfp4_csf_checkpoint_intake_bit_exact_scale_reconstruction(
    tmp_path: Path, encoding: str
) -> None:
    rng = np.random.default_rng(303 if encoding == CSF_ENCODING_32X2_V1 else 404)
    n_rows, k_logical = 140, 2880
    w_f32 = rng.standard_normal((n_rows, k_logical)).astype(np.float32) * 0.08
    ref_mx = pack_mxfp4(w_f32)
    raw_w = np.ascontiguousarray(ref_mx.packed[:, : k_logical // 2])
    raw_scales = np.ascontiguousarray(ref_mx.scales[:, : k_logical // 32])  # [140, 90]

    csf_encoded = (
        encode_csf_32x2_v1(raw_scales, offset_bits=1)
        if encoding == CSF_ENCODING_32X2_V1
        else encode_csf_slab(raw_scales, offset_bits=1)
    )

    ckpt = tmp_path / f"mxfp4_{encoding}"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "mxfp4", "weight_scale_encoding": encoding}}),
        encoding="utf-8",
    )
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.layers.0.mlp.gate_proj.weight": ("U8", raw_w.shape, raw_w.tobytes()),
    }
    tensors.update(_csf_to_st_entries("model.layers.0.mlp.gate_proj.weight_scale", csf_encoded))
    _write_safetensors(ckpt / "model.safetensors", tensors)

    insp = inspect_checkpoint(ckpt)
    assert insp.format is CheckpointFormat.MXFP4_CSF
    assert insp.quantization["csf_encoding"] == encoding

    with open_mxfp4_checkpoint(ckpt) as loader:
        assert loader.variant == MXFP4_VARIANT_CSF
        assert loader.csf_encoding == encoding
        layer = loader.repack_layer("model.layers.0.mlp.gate_proj")
        assert layer.csf_reconstructed is True
        assert isinstance(layer.packed, PackedMxfp4)
        assert layer.packed.s_elems == 3072
        assert layer.packed.scale_stride == 96
        # Bit-exact match against uncompressed UE8M0 scales + zero tail!
        np.testing.assert_array_equal(layer.packed.scales[:, :90], raw_scales)
        assert np.all(layer.packed.scales[:, 90:96] == 0)
        assert np.all(layer.packed.packed[:, 1440:1536] == 0)
        assert (
            float(np.max(np.abs(layer.dequantize_fp64() - dequantize_mxfp4_tensor(ref_mx))))
            < 1e-12
        )


# ---------------------------------------------------------------------------
# 2. ModelOpt & compressed-tensors NVFP4 (+ CSF 4-bit) & Affine Refusal
# ---------------------------------------------------------------------------


def test_fp8_e4m3_reference_and_pack_nvfp4_k2880_contract() -> None:
    # Check key FP8 E4M3FN constants (max=448.0, min subnormal=2^-9, NaN=0x7F/0xFF)
    assert FP8_E4M3_LUT[0x00] == 0.0
    assert FP8_E4M3_LUT[0x01] == 2.0**-9
    assert FP8_E4M3_LUT[0x08] == 2.0**-6
    assert FP8_E4M3_LUT[0x38] == 1.0
    assert FP8_E4M3_LUT[0x7E] == 448.0
    assert np.isnan(FP8_E4M3_LUT[0x7F])
    assert np.isnan(FP8_E4M3_LUT[0xFF])

    # Exact round-trip for every finite E4M3 byte
    finite_bytes = np.array([b for b in range(256) if b not in (0x7F, 0xFF)], dtype=np.uint8)
    vals = e4m3_to_fp64(finite_bytes)
    re_encoded = quantize_fp8_e4m3(vals)
    np.testing.assert_array_equal(e4m3_to_fp64(re_encoded), vals)

    # Pack/dequantize NVFP4 on non-256-aligned K = 2880 -> S_elems = 3072, scale_stride = 192
    rng = np.random.default_rng(505)
    w = rng.standard_normal((16, 2880)).astype(np.float32) * 0.25
    w[0, :] = 0.0
    packed = pack_nvfp4(w)
    assert isinstance(packed, PackedNvfp4)
    assert packed.n_rows == 16
    assert packed.k_logical == 2880
    assert packed.s_elems == 3072
    assert packed.scale_stride == 192  # 3072 // 16
    assert packed.packed.shape == (16, 1536)
    assert packed.scales.shape == (16, 192)
    assert np.all(packed.packed[:, 1440:1536] == 0)
    assert np.all(packed.scales[:, 180:192] == 0)

    recon = dequantize_nvfp4(packed)
    assert recon.dtype == np.float64
    assert recon.shape == (16, 2880)
    np.testing.assert_array_equal(recon[0], np.zeros(2880, dtype=np.float64))
    assert float(np.corrcoef(w[1:].ravel(), recon[1:].ravel())[0, 1]) > 0.99


def test_nvfp4_modelopt_and_csf_4bit_intake_and_affine_refusal(tmp_path: Path) -> None:
    rng = np.random.default_rng(606)
    n_rows, k_logical = 32, 2880
    w = rng.standard_normal((n_rows, k_logical)).astype(np.float32) * 0.2
    ref_nv = pack_nvfp4(w)
    ref_fp64 = dequantize_nvfp4(ref_nv)

    raw_w = np.ascontiguousarray(ref_nv.packed[:, : k_logical // 2])
    raw_s = np.ascontiguousarray(ref_nv.scales[:, : k_logical // 16])  # [32, 180]
    gs_f32 = np.array(ref_nv.global_scale, dtype=np.float32)

    # --- 1. Standard ModelOpt NVFP4 (weight_scale F8_E4M3 + weight_scale_2 F32) ---
    mo_dir = tmp_path / "modelopt_nvfp4"
    mo_dir.mkdir()
    (mo_dir / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_algo": "NVFP4", "group_size": 16}}),
        encoding="utf-8",
    )
    _write_safetensors(
        mo_dir / "model.safetensors",
        {
            "model.layers.0.mlp.down_proj.weight": ("U8", raw_w.shape, raw_w.tobytes()),
            "model.layers.0.mlp.down_proj.weight_scale": ("F8_E4M3", raw_s.shape, raw_s.tobytes()),
            "model.layers.0.mlp.down_proj.weight_scale_2": ("F32", (), gs_f32.tobytes()),
        },
    )

    insp_mo = inspect_checkpoint(mo_dir)
    assert insp_mo.format is CheckpointFormat.NVFP4_MODELOPT

    with open_nvfp4_modelopt(mo_dir) as loader:
        assert loader.quantized_layer_names() == ("model.layers.0.mlp.down_proj",)
        layer = loader.repack_layer("model.layers.0.mlp.down_proj")
        assert layer.target_format == "nvfp4"
        assert layer.csf_reconstructed is False
        assert layer.packed.s_elems == 3072
        assert layer.packed.scale_stride == 192
        assert layer.packed.packed.shape == (32, 1536)
        assert layer.packed.scales.shape == (32, 192)
        assert np.all(layer.packed.packed[:, 1440:1536] == 0)
        assert np.all(layer.packed.scales[:, 180:192] == 0)
        assert float(np.max(np.abs(layer.dequantize_fp64() - ref_fp64))) < 1e-12

        # Hard refusal on ANY attempt to convert NVFP4 to integer affine (VERDICT.md rule)
        for bad_target in ("qa8", "pqa8", "affine", "int4_qa8", "mlx_affine", "q4_0"):
            with pytest.raises(Nvfp4ConversionRefusedError):
                loader.repack_layer("model.layers.0.mlp.down_proj", target_format=bad_target)

    with pytest.raises(Nvfp4ConversionRefusedError):
        repack_nvfp4_to_metal4(raw_w, raw_s, ref_nv.global_scale, target_format="qa8")
    with pytest.raises(Nvfp4ConversionRefusedError):
        refuse_nvfp4_to_affine_conversion("affine")

    # --- 2. compressed-tensors NVFP4 (weight_global_scale reciprocal) ---
    ct_dir = tmp_path / "compressed_tensors_nvfp4"
    ct_dir.mkdir()
    (ct_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                }
            }
        ),
        encoding="utf-8",
    )
    recip_gs = np.array([1.0 / ref_nv.global_scale], dtype=np.float32)
    _write_safetensors(
        ct_dir / "model.safetensors",
        {
            "proj.weight": ("U8", raw_w.shape, raw_w.tobytes()),
            "proj.weight_scale": ("F8_E4M3", raw_s.shape, raw_s.tobytes()),
            "proj.weight_global_scale": ("F32", (1,), recip_gs.tobytes()),
        },
    )
    assert inspect_checkpoint(ct_dir).format is CheckpointFormat.NVFP4_MODELOPT
    with open_nvfp4_modelopt(ct_dir) as loader:
        ct_layer = loader.repack_layer("proj")
        # Reciprocal FP32 round-trip introduces at most ~1e-7 float32 ULP in scalar global_scale
        assert float(np.max(np.abs(ct_layer.dequantize_fp64() - ref_fp64))) < 1e-6

    # --- 3. NVFP4 + CSF 4-bit (csf_32x2_v1) ---
    csf_dir = tmp_path / "nvfp4_csf4"
    csf_dir.mkdir()
    (csf_dir / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                    "weight_scale_encoding": CSF_ENCODING_32X2_V1,
                }
            }
        ),
        encoding="utf-8",
    )
    csf_nv = encode_csf_32x2_v1(raw_s, offset_bits=4)
    st_entries: dict[str, tuple[str, tuple[int, ...], bytes]] = {
        "model.layers.0.mlp.up_proj.weight": ("U8", raw_w.shape, raw_w.tobytes()),
        "model.layers.0.mlp.up_proj.weight_scale_2": ("F32", (), gs_f32.tobytes()),
    }
    st_entries.update(_csf_to_st_entries("model.layers.0.mlp.up_proj.weight_scale", csf_nv))
    _write_safetensors(csf_dir / "model.safetensors", st_entries)

    insp_csf = inspect_checkpoint(csf_dir)
    assert insp_csf.format is CheckpointFormat.NVFP4_MODELOPT
    assert insp_csf.quantization["csf_encoding"] == CSF_ENCODING_32X2_V1

    with open_nvfp4_modelopt(csf_dir) as loader:
        csf_layer = loader.repack_layer("model.layers.0.mlp.up_proj")
        assert csf_layer.csf_reconstructed is True
        assert csf_layer.packed.s_elems == 3072
        assert csf_layer.packed.scale_stride == 192
        np.testing.assert_array_equal(csf_layer.packed.scales[:, :180], raw_s)
        assert np.all(csf_layer.packed.scales[:, 180:192] == 0)
        assert float(np.max(np.abs(csf_layer.dequantize_fp64() - ref_fp64))) < 1e-12


# ---------------------------------------------------------------------------
# 3. Declarative CheckpointOverlay (#475 / #802)
# ---------------------------------------------------------------------------


def test_checkpoint_overlay_merge_sha256_tamper_and_csf_expansion(tmp_path: Path) -> None:
    rng = np.random.default_rng(707)

    # Base carrier checkpoint
    carrier_dir = tmp_path / "carrier"
    carrier_dir.mkdir()
    (carrier_dir / "config.json").write_text(json.dumps({"hidden_size": 256}), encoding="utf-8")
    (carrier_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")

    w_unchanged = rng.standard_normal((8, 16)).astype(np.float32)
    w_dense_orig = rng.standard_normal((8, 16)).astype(np.float32)
    w_dense_patch = rng.standard_normal((8, 16)).astype(np.float32)

    mx_ref = pack_mxfp4(rng.standard_normal((64, 256)).astype(np.float32) * 0.1)
    mx_w = mx_ref.packed
    mx_s_orig = mx_ref.scales  # [64, 8]
    mx_s_new = rng.integers(118, 132, size=(64, 8), dtype=np.uint8)
    csf_ov = encode_csf_32x2_v1(mx_s_new, offset_bits=1)

    _write_safetensors(
        carrier_dir / "model.safetensors",
        {
            "embed.weight": ("F32", w_unchanged.shape, w_unchanged.tobytes()),
            "attn.o_proj.weight": ("F32", w_dense_orig.shape, w_dense_orig.tobytes()),
            "mlp.gate.weight": ("U8", mx_w.shape, mx_w.tobytes()),
            "mlp.gate.weight_scale": ("U8", mx_s_orig.shape, mx_s_orig.tobytes()),
        },
    )

    # Overlay 1: calibrated dense patch + one added metadata tensor
    extra_bias = rng.standard_normal((8,)).astype(np.float32)
    ov1_path = _write_safetensors(
        tmp_path / "overlays" / "dense_patch.safetensors",
        {
            "attn.o_proj.weight": ("F32", w_dense_patch.shape, w_dense_patch.tobytes()),
            "attn.o_proj.bias": ("F32", extra_bias.shape, extra_bias.tobytes()),
        },
    )
    ov1_sha = compute_file_sha256(ov1_path)

    # Overlay 2: CSF-encoded scale sidecar replacing mlp.gate.weight_scale
    ov2_path = _write_safetensors(
        tmp_path / "overlays" / "csf_scales.safetensors",
        _csf_to_st_entries("mlp.gate.weight_scale", csf_ov),
    )
    ov2_sha = compute_file_sha256(ov2_path)

    spec = CheckpointOverlaySpec(
        carrier_path="carrier",
        required_files=("config.json", "tokenizer.json"),
        expand_csf=True,
        overlays=(
            OverlayEntry(
                path="overlays/dense_patch.safetensors",
                sha256=ov1_sha,
                role="dense_trunk",
                allow_new_keys=True,
                require_shape_match=True,
                require_dtype_match=True,
                expected_shapes={"attn.o_proj.weight": (8, 16)},
                expected_dtypes={"attn.o_proj.weight": "F32"},
            ),
            OverlayEntry(
                path="overlays/csf_scales.safetensors",
                sha256=ov2_sha,
                role="csf_scales",
                require_shape_match=True,
            ),
        ),
        metadata={"note": "week3-overlay-test"},
    )
    manifest_path = spec.to_json(tmp_path / "overlay_manifest.json")

    with open_checkpoint_overlay(manifest_path) as loader:
        assert loader.list_tensors() == (
            "attn.o_proj.bias",
            "attn.o_proj.weight",
            "embed.weight",
            "mlp.gate.weight",
            "mlp.gate.weight_scale",
        )
        assert loader.overridden_tensors() == ("attn.o_proj.weight", "mlp.gate.weight_scale")
        assert loader.added_tensors() == ("attn.o_proj.bias",)
        assert loader.tensor_source("embed.weight") == "carrier"
        assert loader.tensor_source("attn.o_proj.weight") == "overlay:overlays/dense_patch.safetensors"
        assert loader.tensor_source("mlp.gate.weight_scale") == "overlay_csf:overlays/csf_scales.safetensors"
        assert loader.verified_digests["overlays/dense_patch.safetensors"] == ov1_sha
        assert loader.verified_digests["overlays/csf_scales.safetensors"] == ov2_sha

        # Unchanged carrier weights read lazily without duplication
        np.testing.assert_array_equal(loader.read_tensor("embed.weight"), w_unchanged)
        # Patched dense tensor resolves from overlay
        np.testing.assert_array_equal(loader.read_tensor("attn.o_proj.weight"), w_dense_patch)
        np.testing.assert_array_equal(loader.read_tensor("attn.o_proj.bias"), extra_bias)
        # CSF scale overlay auto-expands bit-exactly!
        expanded_scales = loader.read_tensor("mlp.gate.weight_scale")
        assert expanded_scales.dtype == np.uint8
        np.testing.assert_array_equal(expanded_scales, mx_s_new)

    # Tamper 1 byte in ov1 -> SHA-256 verification MUST fail closed!
    raw = bytearray(ov1_path.read_bytes())
    raw[-1] ^= 0x01
    ov1_path.write_bytes(bytes(raw))
    with pytest.raises(OverlayContractError, match="SHA-256 digest mismatch"):
        open_checkpoint_overlay(manifest_path)


def test_checkpoint_overlay_fail_closed_guards(tmp_path: Path) -> None:
    carrier_dir = tmp_path / "carrier"
    carrier_dir.mkdir()
    base = np.zeros((8, 16), dtype=np.float32)
    _write_safetensors(
        carrier_dir / "model.safetensors",
        {"layer0.weight": ("F32", base.shape, base.tobytes())},
    )

    # 1. Duplicate key across two overlays -> fail closed
    ov_a = _write_safetensors(
        tmp_path / "ov_a.safetensors",
        {"layer0.weight": ("F32", base.shape, base.tobytes())},
    )
    ov_b = _write_safetensors(
        tmp_path / "ov_b.safetensors",
        {"layer0.weight": ("F32", base.shape, base.tobytes())},
    )
    dup_spec = CheckpointOverlaySpec(
        carrier_path="carrier",
        overlays=(OverlayEntry(path=ov_a.name), OverlayEntry(path=ov_b.name)),
    )
    with pytest.raises(OverlayContractError, match="Conflicting duplicate overlay tensor"):
        CheckpointOverlayLoader(dup_spec, root_dir=tmp_path)

    # 2. Shape mismatch against carrier -> fail closed
    bad_shape_arr = np.zeros((4, 16), dtype=np.float32)
    ov_bad_shape = _write_safetensors(
        tmp_path / "ov_bad_shape.safetensors",
        {"layer0.weight": ("F32", bad_shape_arr.shape, bad_shape_arr.tobytes())},
    )
    bad_shape_spec = CheckpointOverlaySpec(
        carrier_path="carrier",
        overlays=(OverlayEntry(path=ov_bad_shape.name, require_shape_match=True),),
    )
    with pytest.raises(OverlayContractError, match="does not match carrier shape"):
        CheckpointOverlayLoader(bad_shape_spec, root_dir=tmp_path)

    # 3. Unknown key with allow_new_keys=False -> fail closed
    extra = np.ones((4,), dtype=np.float32)
    ov_extra = _write_safetensors(
        tmp_path / "ov_extra.safetensors",
        {"unknown.tensor": ("F32", extra.shape, extra.tobytes())},
    )
    no_new_spec = CheckpointOverlaySpec(
        carrier_path="carrier",
        overlays=(OverlayEntry(path=ov_extra.name, allow_new_keys=False),),
    )
    with pytest.raises(OverlayContractError, match="unknown tensor"):
        CheckpointOverlayLoader(no_new_spec, root_dir=tmp_path)

    # 4. Path traversal & missing required_files -> fail closed
    with pytest.raises(OverlayContractError, match="traversal|relative"):
        CheckpointOverlaySpec(
            carrier_path="carrier",
            overlays=(OverlayEntry(path="../escape.safetensors"),),
        ).validate()
    with pytest.raises(OverlayContractError, match="Missing required checkpoint file"):
        CheckpointOverlayLoader(
            CheckpointOverlaySpec(carrier_path="carrier", required_files=("missing.json",)),
            root_dir=tmp_path,
        )


# ---------------------------------------------------------------------------
# 4. Tuning Tactics: nvfp4, Grouped MoE, and Sliding-Window + Sink Attention
# ---------------------------------------------------------------------------


def test_tuning_nvfp4_moe_and_sliding_sink_tactics() -> None:
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)

    # 1. NVFP4 linear tactics (decode qmv4_nvfp4_bm* vs prefill gemm_nvfp4_w4a16_*)
    for m, expected_bm in ((1, 1), (2, 2), (3, 4), (4, 4)):
        t = selector.select_linear(precision="nvfp4", m=m, n=4096, k=2880)
        assert t.kernel_name == "nvfp4_w4a16"
        assert t.entry_point == f"qmv4_nvfp4_bm{expected_bm}"
        assert t.prepass_kernel is None

    pref_nv_64 = selector.select_linear(precision="nvfp4", m=16, n=4096, k=2880)
    assert pref_nv_64.kernel_name == "nvfp4_w4a16"
    assert pref_nv_64.entry_point == "gemm_nvfp4_w4a16_64x64"
    assert pref_nv_64.prepass_kernel is None

    pref_nv_512 = selector.select_linear(precision="nvfp4", m=512, n=4096, k=2880)
    assert pref_nv_512.kernel_name == "nvfp4_w4a16"
    assert pref_nv_512.entry_point == "gemm_nvfp4_w4a16_128x64"

    # 2. Grouped MoE tactics (GPT-OSS-20B E=32/top-4 and Qwen4 E=256/top-8)
    moe_dec = selector.select_moe(
        precision="mxfp4",
        total_tokens=1,
        num_experts=32,
        top_k=4,
        out_features=2880,
        in_features=2880,
    )
    assert moe_dec.kernel_name == "moe_mxfp4"
    assert moe_dec.entry_point == "moe_mxfp4_decode_bm1"
    assert moe_dec.prepass_kernel is None

    moe_pref = selector.select_moe(
        precision="mxfp4",
        total_tokens=512,
        num_experts=32,
        top_k=4,
        out_features=2880,
        in_features=2880,
        is_fc2=True,
    )
    assert moe_pref.kernel_name == "moe_mxfp4"
    assert moe_pref.entry_point == "moe_mxfp4_prefill"
    assert moe_pref.prepass_kernel is None
    assert "fc2_scatter" in moe_pref.reason

    moe_pqa8_dec = selector.select_moe(
        precision="pqa8",
        total_tokens=1,
        num_experts=32,
        top_k=4,
        out_features=2880,
        in_features=2880,
    )
    assert moe_pqa8_dec.kernel_name == "moe_w4a8_longk"
    assert moe_pqa8_dec.entry_point == "moe_w4a8_longk_decode"

    moe_pqa8_pref = selector.select_moe(
        precision="pqa8",
        total_tokens=512,
        num_experts=32,
        top_k=4,
        out_features=2880,
        in_features=2880,
    )
    assert moe_pqa8_pref.kernel_name == "moe_w4a8_longk"
    assert moe_pqa8_pref.entry_point == "moe_w4a8_longk_prefill"
    assert moe_pqa8_pref.prepass_kernel == "act_quant_int8_per_row"

    moe_nv_dec = selector.select_moe(
        precision="nvfp4",
        total_tokens=4,
        num_experts=256,
        top_k=8,
        out_features=512,
        in_features=2048,
    )
    assert moe_nv_dec.kernel_name == "moe_nvfp4"
    assert moe_nv_dec.entry_point == "moe_nvfp4_qmv"

    with pytest.raises(ValueError, match="Invalid MoE shape"):
        selector.select_moe(
            precision="mxfp4",
            total_tokens=1,
            num_experts=4,
            top_k=8,
            out_features=64,
            in_features=64,
        )

    # 3. Sliding-window + learned sink attention tactics (GPT-OSS-20B alternating layers)
    dec_ss = selector.select_sliding_sink_attention(
        total_query_tokens=1,
        num_q_heads=64,
        head_dim=64,
        sliding_window=128,
        has_sinks=True,
        kv_precision="4o6kv",
    )
    assert dec_ss.kernel_name == "sliding_sink_attn"
    assert dec_ss.entry_point == "sliding_sink_decode_4o6"

    ext_sink = selector.select_sliding_sink_attention(
        total_query_tokens=32,
        num_q_heads=64,
        head_dim=64,
        sliding_window=None,
        has_sinks=True,
        kv_precision="bf16",
    )
    assert ext_sink.kernel_name == "sliding_sink_attn"
    assert ext_sink.entry_point == "sliding_sink_extend_bf16"

    pref_ss = selector.select_sliding_sink_attention(
        total_query_tokens=512,
        num_q_heads=64,
        head_dim=64,
        sliding_window=128,
        has_sinks=True,
        kv_precision="fp8",
    )
    assert pref_ss.kernel_name == "sliding_sink_attn"
    assert pref_ss.entry_point == "sliding_sink_extend_fp8"

    # Full causal without sinks delegates cleanly to standard attention
    std = selector.select_sliding_sink_attention(
        total_query_tokens=1,
        num_q_heads=64,
        head_dim=64,
        sliding_window=None,
        has_sinks=False,
        kv_precision="4o6",
    )
    assert std.kernel_name == "paged_decode"
    assert std.entry_point == "paged_decode_4o6"

    with pytest.raises(ValueError, match="sliding_window must be positive"):
        selector.select_sliding_sink_attention(
            total_query_tokens=1, num_q_heads=8, head_dim=64, sliding_window=0, has_sinks=True
        )
    with pytest.raises(CheckpointContractError):
        repack_mxfp4_to_metal4(
            np.zeros((4, 16), dtype=np.uint8),
            np.zeros((4, 2), dtype=np.uint8),  # mismatched scales cols
        )
