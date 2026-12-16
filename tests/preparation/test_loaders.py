"""Tests for Week 1 ``smelt`` tuning fixes, strict checkpoint loaders, and canonical packers."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders import (
    CheckpointFormat,
    GgufQuantType,
    GgufValueType,
    MlxRepackedLayer,
    PackedBlockInt8,
    PackedMxfp4,
    PackedPqa8,
    PackedQa8,
    PackedW8A8,
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    UnsupportedGgufQuantError,
    UnsupportedMlxQuantError,
    bf16_u16_to_f32,
    dequantize_mlx_affine_reference_fp64,
    dequantize_mxfp4,
    dequantize_pqa8,
    dequantize_qa8_signed,
    dequantize_w8a8_int8,
    f32_to_bf16_u16,
    inspect_checkpoint,
    open_gguf,
    open_hf_safetensors,
    open_mlx_affine,
    pack_mxfp4,
    pack_pqa8,
    pack_qa8_signed,
    pack_w8a8_int8,
    unpack_nibbles_even_low,
    unpack_pqa8_int8,
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.preparation.tuning import (
    DeviceProfile,
    KernelTacticSelector,
    M5_PRO_ROOFLINE_PROFILE,
)

# ---------------------------------------------------------------------------
# Helpers: synthetic safetensors, MLX uint32 packer, and GGUF v3 binary writer
# ---------------------------------------------------------------------------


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
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in chunks:
            f.write(chunk)
    return path


def _pack_mlx_u32(q_u: np.ndarray, *, bits: int) -> np.ndarray:
    """Reference MLX little-endian LSB-first uint32 packer for bits in (4, 5, 6, 8)."""
    q = np.asarray(q_u, dtype=np.uint32)
    n_rows, k_cols = q.shape
    assert (k_cols * bits) % 32 == 0
    w_cols = (k_cols * bits) // 32
    out = np.zeros((n_rows, w_cols), dtype=np.uint32)
    mask = np.uint32((1 << bits) - 1)
    for col in range(k_cols):
        bit_pos = col * bits
        word_idx = bit_pos // 32
        bit_off = bit_pos % 32
        val = q[:, col] & mask
        out[:, word_idx] |= val << np.uint32(bit_off)
        if bit_off + bits > 32:
            out[:, word_idx + 1] |= val >> np.uint32(32 - bit_off)
    return out


def _encode_gguf_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_gguf_kv(key: str, vtype: GgufValueType, value: Any) -> bytes:
    out = bytearray()
    out.extend(_encode_gguf_string(key))
    out.extend(struct.pack("<I", int(vtype)))
    if vtype is GgufValueType.STRING:
        out.extend(_encode_gguf_string(str(value)))
    elif vtype is GgufValueType.UINT32:
        out.extend(struct.pack("<I", int(value)))
    elif vtype is GgufValueType.INT32:
        out.extend(struct.pack("<i", int(value)))
    elif vtype is GgufValueType.FLOAT32:
        out.extend(struct.pack("<f", float(value)))
    elif vtype is GgufValueType.BOOL:
        out.extend(struct.pack("<B", 1 if value else 0))
    elif vtype is GgufValueType.ARRAY:
        elem_type, items = value
        out.extend(struct.pack("<IQ", int(elem_type), len(items)))
        for item in items:
            if elem_type is GgufValueType.STRING:
                out.extend(_encode_gguf_string(str(item)))
            elif elem_type is GgufValueType.UINT32:
                out.extend(struct.pack("<I", int(item)))
            elif elem_type is GgufValueType.FLOAT32:
                out.extend(struct.pack("<f", float(item)))
            else:
                raise ValueError(f"Unsupported helper array elem_type {elem_type}")
    else:
        raise ValueError(f"Unsupported helper kv vtype {vtype}")
    return bytes(out)


def _write_gguf_v3(
    path: Path,
    *,
    tensors: list[tuple[str, tuple[int, ...], GgufQuantType, bytes]],
    kv: list[tuple[str, GgufValueType, Any]] | None = None,
    alignment: int = 32,
) -> Path:
    """Write a valid GGUF v3 binary file (``gguf_dims`` in ggml order ``(ne0=K, ne1=N, ...)``)."""
    kv_entries = list(kv or [])
    if alignment != 32:
        kv_entries.append(("general.alignment", GgufValueType.UINT32, alignment))

    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(kv_entries)))
    for k, vt, val in kv_entries:
        buf.extend(_encode_gguf_kv(k, vt, val))

    # Assign aligned relative offsets for tensor payloads.
    rel_offsets: list[int] = []
    cursor = 0
    for _name, _dims, _qt, raw in tensors:
        cursor = align_up(cursor, alignment)
        rel_offsets.append(cursor)
        cursor += len(raw)

    for (name, dims, qtype, _raw), rel_off in zip(tensors, rel_offsets, strict=True):
        buf.extend(_encode_gguf_string(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", int(qtype), rel_off))

    data_start = align_up(len(buf), alignment)
    buf.extend(b"\x00" * (data_start - len(buf)))

    for (_name, _dims, _qt, raw), rel_off in zip(tensors, rel_offsets, strict=True):
        target = data_start + rel_off
        if len(buf) < target:
            buf.extend(b"\x00" * (target - len(buf)))
        buf.extend(raw)

    path.write_bytes(bytes(buf))
    return path


def _encode_k4_scales_mins(sc: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Pack 8x6-bit ``sc[8]`` and ``m[8]`` (0..63) into 12-byte llama.cpp ``scales`` header."""
    s = np.asarray(sc, dtype=np.uint8) & np.uint8(63)
    mn = np.asarray(m, dtype=np.uint8) & np.uint8(63)
    out = np.zeros((*s.shape[:-1], 12), dtype=np.uint8)
    for j in range(4):
        out[..., j] = s[..., j] | ((s[..., j + 4] >> np.uint8(4)) << np.uint8(6))
        out[..., j + 4] = mn[..., j] | ((mn[..., j + 4] >> np.uint8(4)) << np.uint8(6))
        out[..., j + 8] = (s[..., j + 4] & np.uint8(0x0F)) | ((mn[..., j + 4] & np.uint8(0x0F)) << np.uint8(4))
    return out


# ---------------------------------------------------------------------------
# 1. Strict Safetensors Framing & Lazy HF Loader Tests
# ---------------------------------------------------------------------------


def test_safetensors_hf_single_sharded_and_aux_discovery(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w0_f32 = rng.standard_normal((8, 16)).astype(np.float32)
    w0_bf16_u16 = f32_to_bf16_u16(w0_f32)
    w1_f32 = rng.standard_normal((16,)).astype(np.float32)

    # Single-file checkpoint with auxiliary files
    single_dir = tmp_path / "hf_single"
    single_dir.mkdir()
    (single_dir / "config.json").write_text(json.dumps({"model_type": "toy", "hidden_size": 16}), encoding="utf-8")
    (single_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (single_dir / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>"}), encoding="utf-8")
    (single_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    _write_safetensors(
        single_dir / "model.safetensors",
        {
            "layer0.weight": ("BF16", w0_bf16_u16.shape, w0_bf16_u16.tobytes()),
            "layer0.norm": ("F32", w1_f32.shape, w1_f32.tobytes()),
        },
        metadata={"format": "pt"},
    )

    insp = inspect_checkpoint(single_dir)
    assert insp.format is CheckpointFormat.HF_SAFETENSORS
    assert insp.tensor_count == 2
    assert set(insp.auxiliary_files.keys()) == {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    }

    with open_hf_safetensors(single_dir) as loader:
        assert loader.tensor_names() == ("layer0.norm", "layer0.weight")
        assert loader.config["hidden_size"] == 16
        assert loader.tokenizer_path == single_dir / "tokenizer.json"
        assert loader.tokenizer_config_path == single_dir / "tokenizer_config.json"
        assert loader.chat_template_path == single_dir / "chat_template.jinja"

        raw_u16 = loader.get_bf16_raw("layer0.weight")
        np.testing.assert_array_equal(raw_u16, w0_bf16_u16)
        np.testing.assert_array_equal(loader.get_tensor_f32("layer0.weight"), bf16_u16_to_f32(w0_bf16_u16))
        np.testing.assert_array_equal(loader.get_tensor("layer0.norm"), w1_f32)
        yielded = dict(loader.iter_tensors(as_float32=True))
        assert set(yielded.keys()) == {"layer0.norm", "layer0.weight"}
        assert yielded["layer0.weight"].dtype == np.float32

    # Sharded checkpoint via model.safetensors.index.json
    sharded_dir = tmp_path / "hf_sharded"
    sharded_dir.mkdir()
    (sharded_dir / "config.json").write_text(json.dumps({"hidden_size": 16}), encoding="utf-8")
    _write_safetensors(
        sharded_dir / "model-00001-of-00002.safetensors",
        {"a.weight": ("BF16", w0_bf16_u16.shape, w0_bf16_u16.tobytes())},
    )
    _write_safetensors(
        sharded_dir / "model-00002-of-00002.safetensors",
        {"b.norm": ("F32", w1_f32.shape, w1_f32.tobytes())},
    )
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": w0_bf16_u16.nbytes + w1_f32.nbytes},
                "weight_map": {
                    "a.weight": "model-00001-of-00002.safetensors",
                    "b.norm": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )

    sharded_insp = inspect_checkpoint(sharded_dir)
    assert sharded_insp.format is CheckpointFormat.HF_SAFETENSORS
    assert len(sharded_insp.files) == 2
    assert sharded_insp.tensor_count == 2
    with open_hf_safetensors(sharded_dir) as loader:
        np.testing.assert_array_equal(loader.get_bf16_raw("a.weight"), w0_bf16_u16)
        np.testing.assert_array_equal(loader.get_tensor("b.norm"), w1_f32)


def test_safetensors_strict_framing_rejects_corrupt_files(tmp_path: Path) -> None:
    # 1. Header > 100 MiB cap
    huge_hdr = tmp_path / "huge_header.safetensors"
    huge_hdr.write_bytes(struct.pack("<Q", SAFETENSORS_STANDARD_HEADER_CAP_BYTES + 1) + b"{}" + b"\x00" * 16)
    with pytest.raises(CheckpointContractError, match="100 MiB"):
        open_hf_safetensors(huge_hdr)

    # 2. Overlapping spans
    overlap = tmp_path / "overlap.safetensors"
    hdr = json.dumps(
        {
            "t0": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "t1": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]},
        }
    ).encode("utf-8")
    overlap.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(24))
    with pytest.raises(CheckpointContractError, match="overlapping"):
        open_hf_safetensors(overlap)

    # 3. Gap in spans
    gap = tmp_path / "gap.safetensors"
    hdr_gap = json.dumps(
        {
            "t0": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            "t1": {"dtype": "F32", "shape": [4], "data_offsets": [20, 36]},
        }
    ).encode("utf-8")
    gap.write_bytes(struct.pack("<Q", len(hdr_gap)) + hdr_gap + bytes(36))
    with pytest.raises(CheckpointContractError, match="gap"):
        open_hf_safetensors(gap)

    # 4. Truncated file
    trunc = tmp_path / "truncated.safetensors"
    hdr_trunc = json.dumps(
        {"t0": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    trunc.write_bytes(struct.pack("<Q", len(hdr_trunc)) + hdr_trunc + bytes(12))
    with pytest.raises(CheckpointContractError, match="outside payload"):
        open_hf_safetensors(trunc)

    # 5. Trailing unreferenced bytes
    trailing = tmp_path / "trailing.safetensors"
    trailing.write_bytes(struct.pack("<Q", len(hdr_trunc)) + hdr_trunc + bytes(20))
    with pytest.raises(CheckpointContractError, match="file size mismatch"):
        open_hf_safetensors(trailing)

    # 6. Exact dtype byte-length mismatch
    bad_len = tmp_path / "bad_len.safetensors"
    hdr_bad_len = json.dumps(
        {"t0": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}
    ).encode("utf-8")
    bad_len.write_bytes(struct.pack("<Q", len(hdr_bad_len)) + hdr_bad_len + bytes(8))
    with pytest.raises(CheckpointContractError, match="byte length mismatch"):
        open_hf_safetensors(bad_len)


# ---------------------------------------------------------------------------
# 2. Canonical Packers Tests (W8A8, PQA8, MXFP4, QA8)
# ---------------------------------------------------------------------------


def test_pack_w8a8_int8_layout_and_accuracy() -> None:
    rng = np.random.default_rng(11)
    w = rng.standard_normal((16, 200)).astype(np.float32) * 3.0
    w[3, :] = 0.0  # all-zero row edge case

    packed = pack_w8a8_int8(w)
    assert isinstance(packed, PackedW8A8)
    assert packed.weights.dtype == np.int8
    assert packed.scales.dtype == np.float32
    assert packed.b_stride == 256  # align_up(200, 128)
    assert packed.weights.shape == (16, 256)
    assert packed.scales.shape == (16,)
    assert np.all(packed.weights[:, 200:] == 0)
    assert int(packed.weights.min()) >= -127
    assert int(packed.weights.max()) <= 127

    recon = dequantize_w8a8_int8(packed)
    assert recon.dtype == np.float64
    assert recon.shape == w.shape
    np.testing.assert_array_equal(recon[3], np.zeros(200, dtype=np.float64))
    max_err = float(np.max(np.abs(recon - w.astype(np.float64))))
    max_step = float(np.max(packed.scales)) * 0.501
    assert max_err <= max_step


def test_pack_pqa8_protective_range_no_overflow_and_k2880_padding() -> None:
    rng = np.random.default_rng(42)

    # Standard K=512, group_size=128 with adversarial rows (outliers, zeros, one-sided, exact +/-119)
    w = rng.standard_normal((12, 512)).astype(np.float32)
    w[0, :] = 0.0
    w[1, :128] = np.linspace(100.0, 119.0, 128, dtype=np.float32)
    w[2, :128] = np.linspace(-119.0, -100.0, 128, dtype=np.float32)
    w[3, 0] = -1000.0
    w[3, 1] = 1000.0
    w[4, :64] = -119.0
    w[4, 64:128] = 119.0

    p128 = pack_pqa8(w, group_size=128)
    assert isinstance(p128, PackedPqa8)
    assert p128.s1.dtype == np.float32
    assert p128.s2.dtype == np.uint8
    assert p128.z2.dtype == np.uint8
    assert p128.q_u4.dtype == np.uint8
    assert p128.s_elems == 512
    assert p128.num_groups == 4
    assert p128.padded_groups == 4
    assert np.all(p128.z2 <= 15)

    # Verify Level-1 w_s8 lies strictly in [-119, 119]
    s1_f64 = p128.s1.astype(np.float64)[:, None]
    w_s8 = np.where(s1_f64 > 0.0, np.clip(np.rint(w.astype(np.float64) / np.where(s1_f64 > 0.0, s1_f64, 1.0)), -119, 119), 0)
    assert int(w_s8.min()) >= -119 and int(w_s8.max()) <= 119

    # Explicitly verify integer unpack (q_u4 - z2) * s2 NEVER overflows int8_t and stays in [-119, 119]
    raw_nibbles = unpack_nibbles_even_low(p128.q_u4).reshape(12, 4, 128).astype(np.int32)
    unpacked_i32 = (raw_nibbles - p128.z2.astype(np.int32)[..., None]) * p128.s2.astype(np.int32)[..., None]
    assert int(unpacked_i32.min()) >= -119
    assert int(unpacked_i32.max()) <= 119
    assert int(unpacked_i32.min()) >= -127 and int(unpacked_i32.max()) <= 127

    unpacked_i8 = unpack_pqa8_int8(p128)
    np.testing.assert_array_equal(unpacked_i8.astype(np.int32), unpacked_i32.reshape(12, 512))

    recon = dequantize_pqa8(p128)
    assert recon.dtype == np.float64
    np.testing.assert_array_equal(recon[0], np.zeros(512, dtype=np.float64))
    # Correlation on normal Gaussian rows should be very high (> 0.99)
    corr = float(np.corrcoef(w[5].astype(np.float64), recon[5])[0, 1])
    assert corr > 0.99

    # Non-256-aligned K = 2880 (GPT-OSS-20B geometry) with G = 64 -> padded stride 3072
    w_2880 = rng.standard_normal((8, 2880)).astype(np.float32) * 0.5
    p64 = pack_pqa8(w_2880, group_size=64)
    assert p64.k_logical == 2880
    assert p64.s_elems == 3072
    assert p64.group_size == 64
    assert p64.num_groups == 45
    assert p64.padded_groups == 48
    assert p64.q_u4.shape == (8, 1536)
    assert p64.s2.shape == (8, 48)
    assert p64.z2.shape == (8, 48)
    assert np.all(unpack_nibbles_even_low(p64.q_u4)[:, 2880:] == 0)
    assert np.all(p64.s2[:, 45:] == 0)
    assert np.all(p64.z2[:, 45:] == 0)

    unpacked_2880 = unpack_pqa8_int8(p64, include_padding=True)
    assert unpacked_2880.shape == (8, 3072)
    assert np.all(unpacked_2880[:, 2880:] == 0)
    assert int(unpacked_2880.min()) >= -119 and int(unpacked_2880.max()) <= 119


def test_pack_mxfp4_and_qa8_k2880_stride_rules() -> None:
    rng = np.random.default_rng(19)
    w = rng.standard_normal((8, 2880)).astype(np.float32)

    mx = pack_mxfp4(w)
    assert isinstance(mx, PackedMxfp4)
    assert mx.k_logical == 2880
    assert mx.s_elems == 3072
    assert mx.scale_stride == 96
    assert mx.packed.shape == (8, 1536)
    assert mx.scales.shape == (8, 96)
    assert np.all(unpack_nibbles_even_low(mx.packed)[:, 2880:] == 0)
    assert np.all(mx.scales[:, 90:] == 0)

    mx_recon = dequantize_mxfp4(mx)
    assert mx_recon.shape == (8, 2880)
    assert float(np.corrcoef(w.ravel(), mx_recon.ravel())[0, 1]) > 0.98

    qa = pack_qa8_signed(w, group_size=64)
    assert isinstance(qa, PackedQa8)
    assert qa.k_logical == 2880
    assert qa.s_elems == 3072
    assert qa.num_groups == 45
    assert qa.padded_groups == 48
    assert qa.packed.shape == (8, 1536)
    assert qa.scales.shape == (8, 48)
    assert qa.biases.shape == (8, 48)
    assert np.all(unpack_nibbles_even_low(qa.packed)[:, 2880:] == 0)

    qa_recon = dequantize_qa8_signed(qa)
    assert qa_recon.shape == (8, 2880)
    assert float(np.corrcoef(w.ravel(), qa_recon.ravel())[0, 1]) > 0.99


# ---------------------------------------------------------------------------
# 3. MLX Affine Lossless Intake Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "group_size,expected_target_g,expected_split",
    [(32, 32, False), (64, 64, False), (128, 64, True)],
)
def test_mlx_affine_4bit_lossless_repack(
    tmp_path: Path, group_size: int, expected_target_g: int, expected_split: bool
) -> None:
    rng = np.random.default_rng(100 + group_size)
    n_rows, k_cols = 12, 256
    q_u = rng.integers(0, 16, size=(n_rows, k_cols), dtype=np.uint8)
    w_u32 = _pack_mlx_u32(q_u, bits=4)
    scales = rng.uniform(0.01, 0.25, size=(n_rows, k_cols // group_size)).astype(np.float16)
    biases = rng.uniform(-2.0, 2.0, size=(n_rows, k_cols // group_size)).astype(np.float16)
    norm = rng.standard_normal((n_rows,)).astype(np.float32)

    ckpt = tmp_path / f"mlx_4b_g{group_size}"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"quantization": {"mode": "affine", "bits": 4, "group_size": group_size}}),
        encoding="utf-8",
    )
    _write_safetensors(
        ckpt / "model.safetensors",
        {
            "layers.0.proj.weight": ("U32", w_u32.shape, w_u32.tobytes()),
            "layers.0.proj.scales": ("F16", scales.shape, scales.tobytes()),
            "layers.0.proj.biases": ("F16", biases.shape, biases.tobytes()),
            "layers.0.norm.weight": ("F32", norm.shape, norm.tobytes()),
        },
    )

    insp = inspect_checkpoint(ckpt)
    assert insp.format is CheckpointFormat.MLX_AFFINE

    with open_mlx_affine(ckpt) as loader:
        assert loader.quantized_layer_names() == ("layers.0.proj",)
        assert loader.unquantized_tensor_names() == ("layers.0.norm.weight",)
        np.testing.assert_array_equal(loader.get_unquantized_tensor("layers.0.norm.weight"), norm)

        repacked = loader.repack_layer("layers.0.proj")
        assert isinstance(repacked, MlxRepackedLayer)
        assert repacked.target_format == "qa8"
        assert repacked.promoted is False
        assert repacked.metadata["split_g128_to_g64"] is expected_split
        assert isinstance(repacked.packed, PackedQa8)
        assert repacked.packed.group_size == expected_target_g
        assert repacked.packed.s_elems == 256

        ref_fp64 = dequantize_mlx_affine_reference_fp64(
            w_u32, scales, biases, bits=4, group_size=group_size
        )
        got_fp64 = repacked.dequantize_fp64()
        max_abs_err = float(np.max(np.abs(got_fp64 - ref_fp64)))
        assert max_abs_err < 1e-6


def test_mlx_affine_8bit_lossless_and_w8a8_promotion(tmp_path: Path) -> None:
    rng = np.random.default_rng(208)
    n_rows, k_cols, group_size = 8, 192, 64
    q_u8 = rng.integers(0, 256, size=(n_rows, k_cols), dtype=np.uint8)
    w_u32 = _pack_mlx_u32(q_u8, bits=8)
    scales = rng.uniform(0.002, 0.05, size=(n_rows, k_cols // group_size)).astype(np.float16)
    biases = rng.uniform(-1.5, 1.5, size=(n_rows, k_cols // group_size)).astype(np.float16)

    ckpt = tmp_path / "mlx_8b"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"quantization": {"mode": "affine", "bits": 8, "group_size": group_size}}),
        encoding="utf-8",
    )
    _write_safetensors(
        ckpt / "model.safetensors",
        {
            "proj.weight": ("U32", w_u32.shape, w_u32.tobytes()),
            "proj.scales": ("F16", scales.shape, scales.tobytes()),
            "proj.biases": ("F16", biases.shape, biases.tobytes()),
        },
    )

    ref_fp64 = dequantize_mlx_affine_reference_fp64(w_u32, scales, biases, bits=8, group_size=group_size)
    with open_mlx_affine(ckpt) as loader:
        lossless = loader.repack_layer("proj")
        assert lossless.target_format == "block_int8"
        assert lossless.promoted is False
        assert isinstance(lossless.packed, PackedBlockInt8)
        assert lossless.packed.b_stride == 256  # align_up(192, 128)
        assert float(np.max(np.abs(lossless.dequantize_fp64() - ref_fp64))) < 1e-6

        promoted = loader.repack_layer("proj", promote_8bit_to_w8a8=True)
        assert promoted.target_format == "w8a8_int8"
        assert promoted.promoted is True
        assert isinstance(promoted.packed, PackedW8A8)
        assert float(np.corrcoef(ref_fp64.ravel(), promoted.dequantize_fp64().ravel())[0, 1]) > 0.999


def test_mlx_affine_shape_refusal_and_5bit_6bit_policy(tmp_path: Path) -> None:
    rng = np.random.default_rng(305)

    # 1. Shape mismatch refusal (claims bits=4, group_size=64, but scales have wrong cols)
    bad_shape = tmp_path / "mlx_bad_shape"
    bad_shape.mkdir()
    (bad_shape / "config.json").write_text(
        json.dumps({"quantization": {"mode": "affine", "bits": 4, "group_size": 64}}),
        encoding="utf-8",
    )
    w_u32 = np.zeros((8, 32), dtype=np.uint32)  # K=256
    bad_scales = np.ones((8, 2), dtype=np.float16)  # claims g=128, not g=64!
    _write_safetensors(
        bad_shape / "model.safetensors",
        {
            "proj.weight": ("U32", w_u32.shape, w_u32.tobytes()),
            "proj.scales": ("F16", bad_scales.shape, bad_scales.tobytes()),
            "proj.biases": ("F16", bad_scales.shape, bad_scales.tobytes()),
        },
    )
    with pytest.raises(CheckpointContractError, match="Quant contract mismatch"):
        open_mlx_affine(bad_shape)

    # 2. 5-bit and 6-bit default refusal + opt-in promotion to W8A8 INT8
    for bits in (5, 6):
        ckpt = tmp_path / f"mlx_{bits}bit"
        ckpt.mkdir()
        n_rows, k_cols, group_size = 6, 128, 64
        q_u = rng.integers(0, 1 << bits, size=(n_rows, k_cols), dtype=np.uint8)
        packed_u32 = _pack_mlx_u32(q_u, bits=bits)
        scales = rng.uniform(0.01, 0.05, size=(n_rows, k_cols // group_size)).astype(np.float16)
        biases = rng.uniform(-1.0, 1.0, size=(n_rows, k_cols // group_size)).astype(np.float16)

        (ckpt / "config.json").write_text(
            json.dumps({"quantization": {"mode": "affine", "bits": bits, "group_size": group_size}}),
            encoding="utf-8",
        )
        _write_safetensors(
            ckpt / "model.safetensors",
            {
                "proj.weight": ("U32", packed_u32.shape, packed_u32.tobytes()),
                "proj.scales": ("F16", scales.shape, scales.tobytes()),
                "proj.biases": ("F16", biases.shape, biases.tobytes()),
            },
        )

        # Default fails closed
        with pytest.raises(UnsupportedMlxQuantError, match=f"{bits}-bit"):
            open_mlx_affine(ckpt)

        # Explicit opt-in promotes cleanly to W8A8 INT8
        ref = dequantize_mlx_affine_reference_fp64(packed_u32, scales, biases, bits=bits, group_size=group_size)
        with open_mlx_affine(ckpt, promote_unsupported_bits_to_int8=True) as loader:
            layer = loader.repack_layer("proj")
            assert layer.promoted is True
            assert layer.target_format == "w8a8_int8"
            assert layer.source_bits == bits
            assert layer.metadata["promotion_reason"] == f"promoted_unsupported_mlx_{bits}bit_to_w8a8_int8"
            assert isinstance(layer.packed, PackedW8A8)
            assert float(np.corrcoef(ref.ravel(), layer.dequantize_fp64().ravel())[0, 1]) > 0.999

    # 3. 3-bit and unknown mode always fail closed
    for label, qcfg in (
        ("3bit", {"mode": "affine", "bits": 3, "group_size": 64}),
        ("badmode", {"mode": "mxfp4", "bits": 4, "group_size": 32}),
    ):
        d = tmp_path / f"mlx_{label}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"quantization": qcfg}), encoding="utf-8")
        arr = np.zeros((4, 4), dtype=np.float32)
        _write_safetensors(d / "model.safetensors", {"norm.weight": ("F32", arr.shape, arr.tobytes())})
        with pytest.raises(UnsupportedMlxQuantError):
            open_mlx_affine(d, promote_unsupported_bits_to_int8=True)


# ---------------------------------------------------------------------------
# 4. GGUF v2/v3 Binary Parser, Lossless Repacks & Hard Refusals
# ---------------------------------------------------------------------------


def test_gguf_v3_all_five_lossless_formats_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(777)
    n_rows, k_cols = 4, 256

    # --- Build synthetic Q4_0 blocks (18 B / 32 elems) + independent reference ---
    q4_0_blocks = k_cols // 32
    d_q4_0 = rng.uniform(0.02, 0.2, size=(n_rows, q4_0_blocks)).astype(np.float16)
    q_q4_0 = rng.integers(0, 16, size=(n_rows, q4_0_blocks, 32), dtype=np.uint8)
    qs_q4_0 = q_q4_0[:, :, :16] | (q_q4_0[:, :, 16:] << np.uint8(4))
    raw_q4_0 = np.concatenate(
        [d_q4_0.view(np.uint8).reshape(n_rows, q4_0_blocks, 2), qs_q4_0], axis=-1
    ).tobytes()
    ref_q4_0 = ((q_q4_0.astype(np.float64) - 8.0) * d_q4_0.astype(np.float64)[..., None]).reshape(n_rows, k_cols)

    # --- Build synthetic Q4_1 blocks (20 B / 32 elems) + independent reference ---
    d_q4_1 = rng.uniform(0.02, 0.2, size=(n_rows, q4_0_blocks)).astype(np.float16)
    m_q4_1 = rng.uniform(-1.0, 1.0, size=(n_rows, q4_0_blocks)).astype(np.float16)
    q_q4_1 = rng.integers(0, 16, size=(n_rows, q4_0_blocks, 32), dtype=np.uint8)
    qs_q4_1 = q_q4_1[:, :, :16] | (q_q4_1[:, :, 16:] << np.uint8(4))
    raw_q4_1 = np.concatenate(
        [
            d_q4_1.view(np.uint8).reshape(n_rows, q4_0_blocks, 2),
            m_q4_1.view(np.uint8).reshape(n_rows, q4_0_blocks, 2),
            qs_q4_1,
        ],
        axis=-1,
    ).tobytes()
    ref_q4_1 = (
        q_q4_1.astype(np.float64) * d_q4_1.astype(np.float64)[..., None]
        + m_q4_1.astype(np.float64)[..., None]
    ).reshape(n_rows, k_cols)

    # --- Build synthetic Q8_0 blocks (34 B / 32 elems) + independent reference ---
    d_q8_0 = rng.uniform(0.005, 0.05, size=(n_rows, q4_0_blocks)).astype(np.float16)
    q_q8_0 = rng.integers(-127, 128, size=(n_rows, q4_0_blocks, 32), dtype=np.int8)
    raw_q8_0 = np.concatenate(
        [d_q8_0.view(np.uint8).reshape(n_rows, q4_0_blocks, 2), q_q8_0.view(np.uint8)], axis=-1
    ).tobytes()
    ref_q8_0 = (q_q8_0.astype(np.float64) * d_q8_0.astype(np.float64)[..., None]).reshape(n_rows, k_cols)

    # --- Build synthetic Q4_K superblocks (144 B / 256 elems) + independent reference ---
    n_super = k_cols // 256
    d_q4k = rng.uniform(0.01, 0.1, size=(n_rows, n_super)).astype(np.float16)
    dmin_q4k = rng.uniform(0.01, 0.1, size=(n_rows, n_super)).astype(np.float16)
    sc_q4k = rng.integers(0, 64, size=(n_rows, n_super, 8), dtype=np.uint8)
    m_q4k = rng.integers(0, 64, size=(n_rows, n_super, 8), dtype=np.uint8)
    scales12_q4k = _encode_k4_scales_mins(sc_q4k, m_q4k)
    q_q4k = rng.integers(0, 16, size=(n_rows, n_super, 8, 32), dtype=np.uint8)
    qs_q4k = np.empty((n_rows, n_super, 4, 32), dtype=np.uint8)
    for c in range(4):
        qs_q4k[:, :, c, :] = q_q4k[:, :, 2 * c, :] | (q_q4k[:, :, 2 * c + 1, :] << np.uint8(4))
    raw_q4k = np.concatenate(
        [
            d_q4k.view(np.uint8).reshape(n_rows, n_super, 2),
            dmin_q4k.view(np.uint8).reshape(n_rows, n_super, 2),
            scales12_q4k,
            qs_q4k.reshape(n_rows, n_super, 128),
        ],
        axis=-1,
    ).tobytes()
    ref_q4k = (
        q_q4k.astype(np.float64) * (d_q4k.astype(np.float64)[..., None] * sc_q4k.astype(np.float64))[..., None]
        - (dmin_q4k.astype(np.float64)[..., None] * m_q4k.astype(np.float64))[..., None]
    ).reshape(n_rows, k_cols)

    # --- Build synthetic Q5_K superblocks (176 B / 256 elems) + independent reference ---
    d_q5k = rng.uniform(0.01, 0.1, size=(n_rows, n_super)).astype(np.float16)
    dmin_q5k = rng.uniform(0.01, 0.1, size=(n_rows, n_super)).astype(np.float16)
    sc_q5k = rng.integers(0, 64, size=(n_rows, n_super, 8), dtype=np.uint8)
    m_q5k = rng.integers(0, 64, size=(n_rows, n_super, 8), dtype=np.uint8)
    scales12_q5k = _encode_k4_scales_mins(sc_q5k, m_q5k)
    q_q5k = rng.integers(0, 32, size=(n_rows, n_super, 8, 32), dtype=np.uint8)
    qh_q5k = np.zeros((n_rows, n_super, 32), dtype=np.uint8)
    qs_q5k = np.empty((n_rows, n_super, 4, 32), dtype=np.uint8)
    for c in range(4):
        lo_g = q_q5k[:, :, 2 * c, :]
        hi_g = q_q5k[:, :, 2 * c + 1, :]
        qs_q5k[:, :, c, :] = (lo_g & np.uint8(0x0F)) | ((hi_g & np.uint8(0x0F)) << np.uint8(4))
        qh_q5k |= ((lo_g >> np.uint8(4)) & np.uint8(1)) << np.uint8(2 * c)
        qh_q5k |= ((hi_g >> np.uint8(4)) & np.uint8(1)) << np.uint8(2 * c + 1)
    raw_q5k = np.concatenate(
        [
            d_q5k.view(np.uint8).reshape(n_rows, n_super, 2),
            dmin_q5k.view(np.uint8).reshape(n_rows, n_super, 2),
            scales12_q5k,
            qh_q5k,
            qs_q5k.reshape(n_rows, n_super, 128),
        ],
        axis=-1,
    ).tobytes()
    ref_q5k = (
        q_q5k.astype(np.float64) * (d_q5k.astype(np.float64)[..., None] * sc_q5k.astype(np.float64))[..., None]
        - (dmin_q5k.astype(np.float64)[..., None] * m_q5k.astype(np.float64))[..., None]
    ).reshape(n_rows, k_cols)

    # Also include an unquantized F32 norm tensor and a BF16 tensor
    norm_f32 = rng.standard_normal((k_cols,)).astype(np.float32)
    embed_bf16_u16 = f32_to_bf16_u16(rng.standard_normal((n_rows, k_cols)).astype(np.float32))

    gguf_path = _write_gguf_v3(
        tmp_path / "synthetic_v3.gguf",
        kv=[
            ("general.architecture", GgufValueType.STRING, "toy"),
            ("toy.block_count", GgufValueType.UINT32, 1),
            ("toy.attention.layer_norm_rms_epsilon", GgufValueType.FLOAT32, 1e-6),
            ("toy.is_test", GgufValueType.BOOL, True),
            ("tokenizer.ggml.tokens", GgufValueType.ARRAY, (GgufValueType.STRING, ["<s>", "a", "b"])),
        ],
        tensors=[
            ("blk.0.q4_0.weight", (k_cols, n_rows), GgufQuantType.Q4_0, raw_q4_0),
            ("blk.0.q4_1.weight", (k_cols, n_rows), GgufQuantType.Q4_1, raw_q4_1),
            ("blk.0.q8_0.weight", (k_cols, n_rows), GgufQuantType.Q8_0, raw_q8_0),
            ("blk.0.q4_k.weight", (k_cols, n_rows), GgufQuantType.Q4_K, raw_q4k),
            ("blk.0.q5_k.weight", (k_cols, n_rows), GgufQuantType.Q5_K, raw_q5k),
            ("blk.0.norm.weight", (k_cols,), GgufQuantType.F32, norm_f32.tobytes()),
            ("token_embd.weight", (k_cols, n_rows), GgufQuantType.BF16, embed_bf16_u16.tobytes()),
        ],
        alignment=64,
    )

    insp = inspect_checkpoint(gguf_path)
    assert insp.format is CheckpointFormat.GGUF
    assert insp.tensor_count == 7
    assert insp.quantization["supported"] is True
    assert insp.quantization["alignment"] == 64

    with open_gguf(gguf_path) as loader:
        assert loader.version == 3
        assert loader.alignment == 64
        assert loader.metadata["general.architecture"] == "toy"
        assert loader.metadata["tokenizer.ggml.tokens"] == ["<s>", "a", "b"]

        expected_map = {
            "blk.0.q4_0.weight": (ref_q4_0, "qa8", PackedQa8),
            "blk.0.q4_1.weight": (ref_q4_1, "qa8", PackedQa8),
            "blk.0.q8_0.weight": (ref_q8_0, "block_int8", PackedBlockInt8),
            "blk.0.q4_k.weight": (ref_q4k, "qa8", PackedQa8),
            "blk.0.q5_k.weight": (ref_q5k, "block_int8", PackedBlockInt8),
        }
        for name, (ref, target_fmt, packed_cls) in expected_map.items():
            info = loader.tensor_info(name)
            assert info.gguf_dimensions == (k_cols, n_rows)
            assert info.shape == (n_rows, k_cols)
            repacked = loader.repack_tensor(name)
            assert repacked.target_format == target_fmt
            assert isinstance(repacked.packed, packed_cls)
            got = repacked.dequantize_fp64()
            assert got.shape == (n_rows, k_cols)
            max_err = float(np.max(np.abs(got - ref)))
            assert max_err < 1e-6, f"{name}: max_err={max_err}"

        norm_repacked = loader.repack_tensor("blk.0.norm.weight")
        assert norm_repacked.target_format == "raw"
        np.testing.assert_array_equal(norm_repacked.packed, norm_f32)

        bf16_repacked = loader.repack_tensor("token_embd.weight")
        assert bf16_repacked.target_format == "raw"
        np.testing.assert_array_equal(bf16_repacked.dequantize_fp64(), bf16_u16_to_f32(embed_bf16_u16).astype(np.float64))


@pytest.mark.parametrize(
    "refused_type,block_bytes",
    [
        (GgufQuantType.Q6_K, 210),
        (GgufQuantType.Q3_K, 110),
        (GgufQuantType.Q2_K, 84),
        (GgufQuantType.IQ4_XS, 136),
    ],
)
def test_gguf_hard_refusal_on_16wide_kquants_and_iq(
    tmp_path: Path, refused_type: GgufQuantType, block_bytes: int
) -> None:
    gguf_path = _write_gguf_v3(
        tmp_path / f"refused_{refused_type.name.lower()}.gguf",
        tensors=[
            ("output.weight", (256, 2), refused_type, bytes(2 * block_bytes)),
        ],
    )

    # Default open_gguf MUST fail closed with UnsupportedGgufQuantError
    with pytest.raises(UnsupportedGgufQuantError, match=refused_type.name):
        open_gguf(gguf_path)

    # Inspection reports unsupported quant type cleanly, and repack_tensor still fails closed
    insp = inspect_checkpoint(gguf_path)
    assert insp.format is CheckpointFormat.GGUF
    assert insp.quantization["supported"] is False
    assert refused_type.name in insp.quantization["unsupported_quant_types"]

    with open_gguf(gguf_path, strict_quant_check=False) as loader:
        with pytest.raises(UnsupportedGgufQuantError, match=refused_type.name):
            loader.repack_tensor("output.weight")


def test_gguf_rejects_bad_magic_version_and_truncation(tmp_path: Path) -> None:
    bad_magic = tmp_path / "bad_magic.gguf"
    bad_magic.write_bytes(b"NOPE" + bytes(24))
    with pytest.raises(CheckpointContractError, match="magic"):
        open_gguf(bad_magic)

    bad_ver = tmp_path / "bad_ver.gguf"
    bad_ver.write_bytes(b"GGUF" + struct.pack("<IQQ", 1, 0, 0))
    with pytest.raises(CheckpointContractError, match="version"):
        open_gguf(bad_ver)

    valid = _write_gguf_v3(
        tmp_path / "valid_trunc.gguf",
        tensors=[("w", (32, 2), GgufQuantType.Q4_0, bytes(2 * 18))],
    )
    truncated = tmp_path / "truncated.gguf"
    truncated.write_bytes(valid.read_bytes()[:-4])
    with pytest.raises(CheckpointContractError, match="exceed file size"):
        open_gguf(truncated)


# ---------------------------------------------------------------------------
# 5. Updated smelt/preparation/tuning.py Tests
# ---------------------------------------------------------------------------


def test_tuning_profile_m1_fix_and_new_linear_tactics() -> None:
    # Verified M1 end-to-end 36-layer C1 decode roofline fix
    assert M5_PRO_ROOFLINE_PROFILE.qmv4_mxfp4_gbps == 274.5
    assert M5_PRO_ROOFLINE_PROFILE.m_cross_int8 == 8
    assert M5_PRO_ROOFLINE_PROFILE.m_cross_pqa8 == 8
    assert M5_PRO_ROOFLINE_PROFILE.w8a8_int8_tops == 48.70
    assert M5_PRO_ROOFLINE_PROFILE.pqa8_longk_tops == 44.67
    assert M5_PRO_ROOFLINE_PROFILE.qa8_tgi8_tops == 25.88
    assert M5_PRO_ROOFLINE_PROFILE.qmv8_int8_gbps > 0.0
    assert M5_PRO_ROOFLINE_PROFILE.qmv4_pqa8_gbps > 0.0
    assert M5_PRO_ROOFLINE_PROFILE.qa8_tgi8_tops > 0.0
    assert M5_PRO_ROOFLINE_PROFILE.pqa8_longk_tops > 0.0

    profile_dict = DeviceProfile().to_dict()
    for key in (
        "qmv4_mxfp4_gbps",
        "qmv8_int8_gbps",
        "qmv4_pqa8_gbps",
        "w8a8_int8_tops",
        "qa8_tgi8_tops",
        "pqa8_longk_tops",
        "m_cross_int8",
        "m_cross_pqa8",
    ):
        assert key in profile_dict
    assert profile_dict["qmv4_mxfp4_gbps"] == 274.5

    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)

    # w8a8_int8 / int8 decode (M <= 8) and prefill (M > 8)
    for prec in ("w8a8_int8", "int8"):
        for m_val, bm in ((1, 1), (2, 2), (4, 4), (8, 8)):
            sel = selector.select_linear(precision=prec, m=m_val, n=4096, k=2560)
            assert sel.kernel_name == "qmv8_int8"
            assert sel.entry_point == f"qmv8_int8_bm{bm}"
            assert sel.prepass_kernel is None

        pref = selector.select_linear(precision=prec, m=512, n=9728, k=2560)
        assert pref.kernel_name == "gemm_w8a8_int8"
        assert pref.entry_point == "gemm_w8a8_int8_128x64"
        assert pref.prepass_kernel == "act_quant_int8_per_row"
        assert pref.prepass_entry_point == "act_quant_int8_per_row"
        assert pref.prepass_grid == (512, 1, 1)
        assert pref.prepass_tg == (256, 1, 1)

    # pqa8 decode (M <= 8) and prefill (M > 8)
    for m_val, bm in ((1, 1), (2, 2), (4, 4), (8, 8)):
        sel = selector.select_linear(precision="pqa8", m=m_val, n=4096, k=2560)
        assert sel.kernel_name == "qmv4_pqa8"
        assert sel.entry_point == f"qmv4_pqa8_bm{bm}"
        assert sel.prepass_kernel is None

    pref_pqa8 = selector.select_linear(precision="pqa8", m=512, n=9728, k=2560)
    assert pref_pqa8.kernel_name == "gemm_w4a8_longk"
    assert pref_pqa8.entry_point == "gemm_w4a8_longk_128x64"
    assert pref_pqa8.prepass_kernel == "act_quant_int8_per_row"
    assert pref_pqa8.prepass_entry_point == "act_quant_int8_per_row"
    assert pref_pqa8.prepass_grid == (512, 1, 1)
    assert pref_pqa8.prepass_tg == (256, 1, 1)

    # qa8 / int4_qa8: default stays bf16_int4_tgdequant, opt-in prefer_qa8_tgi8, preserved force_qa8_int8
    qa_default = selector.select_linear(precision="qa8", m=512, n=9728, k=2560)
    assert qa_default.kernel_name == "gemm_bf16_int4"
    assert qa_default.entry_point == "gemm_bf16_int4_tgdequant_128x64"
    assert qa_default.prepass_kernel is None

    qa_tgi8 = selector.select_linear(precision="int4_qa8", m=512, n=9728, k=2560, prefer_qa8_tgi8=True)
    assert qa_tgi8.kernel_name == "gemm_qa8_tgi8"
    assert qa_tgi8.entry_point == "gemm_qa8_tgi8_128x64"
    assert qa_tgi8.prepass_kernel == "act_quant_int8_g64"
    assert qa_tgi8.prepass_entry_point == "act_quant_int8_g64"
    assert qa_tgi8.prepass_grid == (2560 // 64, 512, 1)

    qa_forced = selector.select_linear(precision="qa8", m=512, n=9728, k=2560, force_qa8_int8=True)
    assert qa_forced.kernel_name == "gemm_qa8"
    assert qa_forced.entry_point == "gemm_qa8_128x64"
    assert qa_forced.prepass_kernel == "act_quant_int8_g64"
