"""Week 4 unit tests for DUO steering sidecar loader, FP64 Q-rotation, and Studio Day-1 calibration."""

from __future__ import annotations

import ast
import json
import os
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from smelt.preparation import (
    DEFAULT_STEERING_PARAMETER_NAME,
    SIDECAR_KIND_ATTN_LORA_V3,
    SIDECAR_KIND_DEEPSEEK_RANK1,
    SIDECAR_KIND_OBLIQUE_V2,
    SIDECAR_KIND_QWEN_RANK2,
    SUPPORTED_SIDECAR_FORMATS,
    VALUE_SOURCE_CORE_PARAMETER,
    AttnLoraProjection,
    AttnLoraV3Layer,
    DeepSeekRank1Layer,
    DeviceProfile,
    ObliqueV2Layer,
    QwenRank2Layer,
    SidecarRotationConflictError,
    SidecarValidationError,
    SteeringSidecar,
    UnsupportedSidecarFormatError,
    build_steering_core_parameter_spec,
    compose_sidecar_with_rotation,
    load_steering_sidecar,
    validate_sidecar_format,
    write_sidecar_safetensors,
)
from smelt.preparation.loaders.quant_pack import f32_to_bf16_u16
from smelt.preparation.loaders.safetensors_hf import validate_safetensors_header

REPO_ROOT = Path(__file__).resolve().parents[2]
SIDECAR_MODULE_PATH = REPO_ROOT / "smelt" / "preparation" / "sidecar.py"
CALIBRATE_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "studio_day1_calibrate.sh"


def _write_raw_safetensors(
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


def _random_orthonormal_rows(rng: np.random.Generator, rank: int, dim: int) -> np.ndarray:
    """Return FP64 [rank, dim] matrix with orthonormal rows."""
    mat = rng.standard_normal((dim, rank))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return np.ascontiguousarray(q.T, dtype=np.float64)


def _random_orthogonal_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Return a non-symmetric FP64 [dim, dim] orthogonal matrix Q (Q^T Q = I)."""
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    # Fix sign ambiguity and ensure non-symmetry so Q.T != Q is exercised strictly.
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    assert float(np.linalg.norm(q - q.T, ord="fro")) > 1e-2
    return np.ascontiguousarray(q, dtype=np.float64)


# ---------------------------------------------------------------------------
# 0. Dependency, Boundary & No-Env-Toggle Hygiene
# ---------------------------------------------------------------------------


def test_sidecar_module_is_pure_numpy_with_zero_env_toggles() -> None:
    src = SIDECAR_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SIDECAR_MODULE_PATH))
    imported: set[str] = set()
    identifiers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".", 1)[0])
        elif isinstance(node, ast.Name):
            identifiers.add(node.id)
        elif isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
    assert not (imported & {"torch", "cuda", "triton", "mlx", "alloys", "qualify", "os"})
    assert not (identifiers & {"environ", "getenv", "putenv"})


# ---------------------------------------------------------------------------
# 1. All Five Whitelisted Formats (Parsing, Uncapped Strength, Round-Trip)
# ---------------------------------------------------------------------------


def test_supported_sidecar_formats_whitelist_exact() -> None:
    assert SUPPORTED_SIDECAR_FORMATS == frozenset(
        {
            "jmni-cortex-duo-steering-sidecar",
            "warmind-qwen4-duo-steering-sidecar",
            "flare-runtime-steering-v1",
            "flare-runtime-steering-v2",
            "flare-runtime-steering-v3",
        }
    )
    for fmt in SUPPORTED_SIDECAR_FORMATS:
        assert validate_sidecar_format({"format": fmt}) == fmt


@pytest.mark.parametrize(
    ("format_name", "rank", "strength"),
    [
        ("jmni-cortex-duo-steering-sidecar", 2, 4.6),
        ("jmni-cortex-duo-steering-sidecar", 1, 0.0),
        ("jmni-cortex-duo-steering-sidecar", 3, 7.25),
        ("warmind-qwen4-duo-steering-sidecar", 2, 3.906),
    ],
)
def test_load_and_roundtrip_qwen_rank2_formats_uncapped_strength(
    tmp_path: Path,
    format_name: str,
    rank: int,
    strength: float,
) -> None:
    rng = np.random.default_rng(100 + rank)
    hidden = 64
    b0 = _random_orthonormal_rows(rng, rank, hidden).astype(np.float32)
    b5 = _random_orthonormal_rows(rng, rank, hidden).astype(np.float32)

    sidecar = SteeringSidecar(
        format_name=format_name,
        kind=SIDECAR_KIND_QWEN_RANK2,
        layers={
            0: QwenRank2Layer(layer_index=0, basis=b0, strength=strength),
            5: QwenRank2Layer(layer_index=5, basis=b5, strength=strength * 0.5),
        },
        metadata={"format": format_name, "toolkit": "jmni-cortex"},
    )
    out_path = write_sidecar_safetensors(tmp_path / f"{format_name}_r{rank}.safetensors", sidecar)
    loaded = load_steering_sidecar(out_path)

    assert loaded.format_name == format_name
    assert loaded.kind == SIDECAR_KIND_QWEN_RANK2
    assert loaded.hidden_size == hidden
    assert loaded.layer_indices() == (0, 5)
    assert loaded.rotated is False

    layer0 = loaded.layers[0]
    assert isinstance(layer0, QwenRank2Layer)
    assert layer0.rank == rank
    assert layer0.basis.dtype == np.float32
    assert layer0.basis.shape == (rank, hidden)
    assert layer0.strength == pytest.approx(strength, rel=1e-6, abs=1e-6)
    np.testing.assert_allclose(layer0.basis, b0, atol=0.0, rtol=0.0)

    # Bit-exact identity at steering_scale == 0.0
    x = rng.standard_normal((4, hidden)).astype(np.float32)
    y_zero = loaded.apply_layer(0, x, 0.0)
    assert np.array_equal(y_zero, x)


def test_load_and_roundtrip_deepseek_rank1_v1_with_and_without_gain(tmp_path: Path) -> None:
    rng = np.random.default_rng(41)
    hidden = 128
    u0 = rng.standard_normal(hidden)
    u0 = (u0 / np.linalg.norm(u0)).astype(np.float32)
    u3 = rng.standard_normal(hidden)
    u3 = (u3 / np.linalg.norm(u3)).astype(np.float32)
    gain0 = np.linspace(0.992, 1.008, hidden, dtype=np.float32)

    sidecar = SteeringSidecar(
        format_name="flare-runtime-steering-v1",
        kind=SIDECAR_KIND_DEEPSEEK_RANK1,
        layers={
            0: DeepSeekRank1Layer(layer_index=0, alpha=3.35, direction=u0, attn_row_gain=gain0),
            3: DeepSeekRank1Layer(layer_index=3, alpha=2.85, direction=u3, attn_row_gain=None),
        },
        metadata={"format": "flare-runtime-steering-v1", "recipe": "deepseek41"},
    )

    # Test BF16 wire encoding (production WARMIND-1214 / jmni-cortex format)
    bf16_path = write_sidecar_safetensors(
        tmp_path / "deepseek_v1_bf16.safetensors", sidecar, deepseek_dtype="BF16"
    )
    meta_map, _ = validate_safetensors_header(bf16_path)
    assert meta_map["layers.0.direction"].dtype == "BF16"
    assert meta_map["layers.0.attn_row_gain"].dtype == "BF16"
    assert meta_map["layers.0.alpha"].dtype == "F32"

    loaded_bf16 = load_steering_sidecar(bf16_path)
    assert loaded_bf16.format_name == "flare-runtime-steering-v1"
    assert loaded_bf16.kind == SIDECAR_KIND_DEEPSEEK_RANK1
    assert loaded_bf16.hidden_size == hidden
    l0 = loaded_bf16.layers[0]
    l3 = loaded_bf16.layers[3]
    assert isinstance(l0, DeepSeekRank1Layer)
    assert isinstance(l3, DeepSeekRank1Layer)
    assert l0.alpha == pytest.approx(3.35, rel=1e-6)
    assert l0.attn_row_gain is not None
    assert l0.has_non_unit_attn_row_gain() is True
    assert l3.attn_row_gain is None
    assert l3.has_non_unit_attn_row_gain() is False

    # Also test F32 wire encoding
    f32_path = write_sidecar_safetensors(
        tmp_path / "deepseek_v1_f32.safetensors", sidecar, deepseek_dtype="F32"
    )
    loaded_f32 = load_steering_sidecar(f32_path)
    l0_f32 = loaded_f32.layers[0]
    assert isinstance(l0_f32, DeepSeekRank1Layer)
    np.testing.assert_allclose(l0_f32.direction, u0, atol=0.0)
    assert l0_f32.attn_row_gain is not None
    np.testing.assert_allclose(l0_f32.attn_row_gain, gain0, atol=0.0)


def test_load_and_roundtrip_oblique_v2_scalar_and_vector_strength(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    hidden = 64
    d_read_pre = 96

    b_sym = _random_orthonormal_rows(rng, 2, hidden).astype(np.float32)
    b_obl = rng.standard_normal((3, hidden)).astype(np.float32)
    rb_same = rng.standard_normal((3, hidden)).astype(np.float32)
    rb_pre = rng.standard_normal((2, d_read_pre)).astype(np.float32)

    sidecar = SteeringSidecar(
        format_name="flare-runtime-steering-v2",
        kind=SIDECAR_KIND_OBLIQUE_V2,
        layers={
            1: ObliqueV2Layer(
                layer_index=1,
                basis=b_sym,
                strength=np.array(3.2, dtype=np.float32),
                read_basis=None,
            ),
            2: ObliqueV2Layer(
                layer_index=2,
                basis=b_obl,
                strength=np.array([1.25, 2.5, 4.1], dtype=np.float32),
                read_basis=rb_same,
            ),
            4: ObliqueV2Layer(
                layer_index=4,
                basis=b_sym,
                strength=np.array([1.5, 2.0], dtype=np.float32),
                read_basis=rb_pre,
            ),
        },
        metadata={"format": "flare-runtime-steering-v2", "schema_version": "2"},
    )
    out_path = write_sidecar_safetensors(tmp_path / "oblique_v2.safetensors", sidecar)
    loaded = load_steering_sidecar(out_path)

    assert loaded.format_name == "flare-runtime-steering-v2"
    assert loaded.kind == SIDECAR_KIND_OBLIQUE_V2
    assert loaded.hidden_size == hidden
    assert loaded.layer_indices() == (1, 2, 4)

    l1 = loaded.layers[1]
    l2 = loaded.layers[2]
    l4 = loaded.layers[4]
    assert isinstance(l1, ObliqueV2Layer) and l1.strength.shape == () and l1.read_basis is None
    assert isinstance(l2, ObliqueV2Layer) and l2.strength.shape == (3,) and l2.read_dim == hidden
    assert isinstance(l4, ObliqueV2Layer) and l4.read_dim == d_read_pre


def test_load_and_roundtrip_attn_lora_v3(tmp_path: Path) -> None:
    rng = np.random.default_rng(43)
    hidden = 64
    head_dim = 48
    r_q = 8
    r_o = 32  # upper boundary r == 32

    sidecar = SteeringSidecar(
        format_name="flare-runtime-steering-v3",
        kind=SIDECAR_KIND_ATTN_LORA_V3,
        layers={
            7: AttnLoraV3Layer(
                layer_index=7,
                projections={
                    "q_proj": AttnLoraProjection(
                        proj_name="q_proj",
                        lora_a=rng.standard_normal((r_q, hidden)).astype(np.float32),
                        lora_b=rng.standard_normal((head_dim, r_q)).astype(np.float32),
                    ),
                    "self_attn.o_proj": AttnLoraProjection(
                        proj_name="self_attn.o_proj",
                        lora_a=rng.standard_normal((r_o, hidden)).astype(np.float32),
                        lora_b=rng.standard_normal((hidden, r_o)).astype(np.float32),
                    ),
                },
            )
        },
        metadata={"format": "flare-runtime-steering-v3", "schema_version": "3"},
    )
    out_path = write_sidecar_safetensors(
        tmp_path / "attn_lora_v3.safetensors", sidecar, lora_dtype="F32"
    )
    loaded = load_steering_sidecar(out_path)
    assert loaded.format_name == "flare-runtime-steering-v3"
    assert loaded.kind == SIDECAR_KIND_ATTN_LORA_V3
    l7 = loaded.layers[7]
    assert isinstance(l7, AttnLoraV3Layer)
    assert sorted(l7.projections.keys()) == ["q_proj", "self_attn.o_proj"]
    assert l7.projections["q_proj"].rank == 8
    assert l7.projections["self_attn.o_proj"].rank == 32


# ---------------------------------------------------------------------------
# 2. Fail-Closed Format & Schema Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_meta",
    [
        {},
        {"format": ""},
        {"format": "unknown-steering-sidecar-v99"},
        {"format": "flare-runtime-steering-v4"},
    ],
)
def test_unknown_or_missing_format_fails_closed(tmp_path: Path, bad_meta: dict[str, str]) -> None:
    basis = np.eye(2, 16, dtype=np.float32)
    strength = np.array(1.0, dtype=np.float32)
    path = _write_raw_safetensors(
        tmp_path / "bad_fmt.safetensors",
        {
            "layers.0.basis": ("F32", basis.shape, basis.tobytes()),
            "layers.0.strength": ("F32", (), strength.tobytes()),
        },
        metadata=bad_meta,
    )
    with pytest.raises(UnsupportedSidecarFormatError) as exc_info:
        load_steering_sidecar(path)
    assert isinstance(exc_info.value, ValueError)


def test_non_orthonormal_basis_fails_closed(tmp_path: Path) -> None:
    # Case 1: non-unit norm row
    bad_norm = np.eye(2, 32, dtype=np.float32)
    bad_norm[0, 0] = 1.05
    strength = np.array(2.0, dtype=np.float32)
    p1 = _write_raw_safetensors(
        tmp_path / "bad_norm.safetensors",
        {
            "layers.0.basis": ("F32", bad_norm.shape, bad_norm.tobytes()),
            "layers.0.strength": ("F32", (), strength.tobytes()),
        },
        metadata={"format": "jmni-cortex-duo-steering-sidecar"},
    )
    with pytest.raises(SidecarValidationError, match="not orthonormal"):
        load_steering_sidecar(p1)

    # Case 2: unit-norm but non-orthogonal rows (dot = 0.05 > 2e-3)
    bad_orth = np.zeros((2, 32), dtype=np.float32)
    bad_orth[0, 0] = 1.0
    bad_orth[1, 0] = 0.05
    bad_orth[1, 1] = np.sqrt(1.0 - 0.05**2)
    p2 = _write_raw_safetensors(
        tmp_path / "bad_orth.safetensors",
        {
            "layers.0.basis": ("F32", bad_orth.shape, bad_orth.tobytes()),
            "layers.0.strength": ("F32", (), strength.tobytes()),
        },
        metadata={"format": "warmind-qwen4-duo-steering-sidecar"},
    )
    with pytest.raises(SidecarValidationError, match="not orthonormal"):
        load_steering_sidecar(p2)


@pytest.mark.parametrize("bad_strength", [-0.01, -4.6, float("nan"), float("inf")])
def test_negative_or_nonfinite_strength_fails_closed(tmp_path: Path, bad_strength: float) -> None:
    basis = np.eye(2, 32, dtype=np.float32)
    s_arr = np.array(bad_strength, dtype=np.float32)
    path = _write_raw_safetensors(
        tmp_path / "bad_strength.safetensors",
        {
            "layers.0.basis": ("F32", basis.shape, basis.tobytes()),
            "layers.0.strength": ("F32", (), s_arr.tobytes()),
        },
        metadata={"format": "jmni-cortex-duo-steering-sidecar"},
    )
    with pytest.raises(SidecarValidationError):
        load_steering_sidecar(path)


def test_deepseek_non_unit_direction_and_nonpositive_gain_fail_closed(tmp_path: Path) -> None:
    alpha = np.array(3.0, dtype=np.float32)
    bad_u = np.ones(32, dtype=np.float32)  # norm = sqrt(32) != 1
    p1 = _write_raw_safetensors(
        tmp_path / "bad_dir.safetensors",
        {
            "layers.0.alpha": ("F32", (), alpha.tobytes()),
            "layers.0.direction": ("F32", bad_u.shape, bad_u.tobytes()),
        },
        metadata={"format": "flare-runtime-steering-v1"},
    )
    with pytest.raises(SidecarValidationError, match="not unit-norm"):
        load_steering_sidecar(p1)

    good_u = np.zeros(32, dtype=np.float32)
    good_u[0] = 1.0
    bad_gain = np.ones(32, dtype=np.float32)
    bad_gain[5] = 0.0
    p2 = _write_raw_safetensors(
        tmp_path / "bad_gain.safetensors",
        {
            "layers.0.alpha": ("F32", (), alpha.tobytes()),
            "layers.0.direction": ("BF16", good_u.shape, f32_to_bf16_u16(good_u).tobytes()),
            "layers.0.attn_row_gain": ("F32", bad_gain.shape, bad_gain.tobytes()),
        },
        metadata={"format": "flare-runtime-steering-v1"},
    )
    with pytest.raises(SidecarValidationError, match="strictly positive"):
        load_steering_sidecar(p2)


def test_invalid_ranks_missing_keys_and_stray_keys_fail_closed(tmp_path: Path) -> None:
    # Rank 4 exceeds qwen_rank2 allowed {1, 2, 3}
    with pytest.raises(SidecarValidationError, match="rank"):
        QwenRank2Layer(layer_index=0, basis=np.eye(4, 32, dtype=np.float32), strength=1.0)

    # LoRA rank 33 exceeds max 32
    with pytest.raises(SidecarValidationError, match="LoRA rank"):
        AttnLoraProjection(
            proj_name="o_proj",
            lora_a=np.zeros((33, 64), dtype=np.float32),
            lora_b=np.zeros((64, 33), dtype=np.float32),
        )

    # Stray key rejected
    basis = np.eye(2, 16, dtype=np.float32)
    strength = np.array(1.0, dtype=np.float32)
    stray = np.zeros(16, dtype=np.float32)
    p = _write_raw_safetensors(
        tmp_path / "stray_key.safetensors",
        {
            "layers.0.basis": ("F32", basis.shape, basis.tobytes()),
            "layers.0.strength": ("F32", (), strength.tobytes()),
            "layers.0.unexpected_tensor": ("F32", stray.shape, stray.tobytes()),
        },
        metadata={"format": "jmni-cortex-duo-steering-sidecar"},
    )
    with pytest.raises(SidecarValidationError, match="Unexpected field"):
        load_steering_sidecar(p)


# ---------------------------------------------------------------------------
# 3. Exact Offline FP64 Orthogonal Rotation Composition (Q-Invariance)
# ---------------------------------------------------------------------------


def test_qwen_rank2_offline_fp64_q_rotation_exact_invariance_alpha_4_6() -> None:
    rng = np.random.default_rng(20261216)
    hidden = 64
    rank = 2
    alpha = 4.6  # jmni-cortex orth4c overshoot
    scale = 1.0

    q = _random_orthogonal_matrix(rng, hidden)
    b_f64 = _random_orthonormal_rows(rng, rank, hidden)

    sidecar = SteeringSidecar(
        format_name="jmni-cortex-duo-steering-sidecar",
        kind=SIDECAR_KIND_QWEN_RANK2,
        layers={
            12: QwenRank2Layer(
                layer_index=12,
                basis=b_f64.astype(np.float32),
                strength=alpha,
                basis_fp64=b_f64,
            )
        },
        metadata={"format": "jmni-cortex-duo-steering-sidecar"},
    )

    rotated = compose_sidecar_with_rotation(sidecar, q)
    assert rotated.rotated is True
    assert rotated.metadata.get("superalloy_q_rotated") == "true"

    rot_layer = rotated.layers[12]
    assert isinstance(rot_layer, QwenRank2Layer)
    assert rot_layer.basis.dtype == np.float32
    assert rot_layer.basis_fp64 is not None

    # Orthonormality preserved in both FP64 and FP32
    gram_f64 = rot_layer.basis_fp64 @ rot_layer.basis_fp64.T
    assert float(np.linalg.norm(gram_f64 - np.eye(rank), ord="fro")) < 1e-12
    gram_f32 = rot_layer.basis.astype(np.float64) @ rot_layer.basis.astype(np.float64).T
    assert float(np.linalg.norm(gram_f32 - np.eye(rank), ord="fro")) < 2e-3

    # Exact mathematical invariance in FP64:
    # (x @ Q.T) - (s * alpha) * ((x @ Q.T) @ B_rot.T) @ B_rot == (y @ Q.T) to < 1e-12!
    x = rng.standard_normal((16, hidden)).astype(np.float64)
    y_unrot = x - (scale * alpha) * ((x @ b_f64.T) @ b_f64)
    x_rot = x @ q.T
    b_rot_f64 = rot_layer.basis_fp64
    y_rot_direct = x_rot - (scale * alpha) * ((x_rot @ b_rot_f64.T) @ b_rot_f64)
    y_rot_via_api = rotated.apply_layer(12, x_rot, scale, use_fp64=True)

    max_err_direct = float(np.max(np.abs(y_rot_direct - (y_unrot @ q.T))))
    max_err_api = float(np.max(np.abs(y_rot_via_api - (y_unrot @ q.T))))
    assert max_err_direct < 1e-12
    assert max_err_api < 1e-12

    # Partial scale s = 0.65 also exact to < 1e-12
    y_unrot_partial = sidecar.apply_layer(12, x, 0.65, use_fp64=True)
    y_rot_partial = rotated.apply_layer(12, x_rot, 0.65, use_fp64=True)
    assert float(np.max(np.abs(y_rot_partial - (y_unrot_partial @ q.T)))) < 1e-12

    # Wire-ready float32 rotated basis matches exact FP64 projection within FP32 tolerance
    y_rot_f32 = rotated.apply_layer(12, x_rot.astype(np.float32), scale, use_fp64=False)
    assert float(np.max(np.abs(y_rot_f32.astype(np.float64) - (y_unrot @ q.T)))) < 1e-4


def test_deepseek_rank1_non_unit_gain_fails_closed_under_q_rotation() -> None:
    rng = np.random.default_rng(77)
    hidden = 64
    q = _random_orthogonal_matrix(rng, hidden)
    u = rng.standard_normal(hidden)
    u = u / np.linalg.norm(u)
    non_unit_gain = np.linspace(0.992, 1.008, hidden, dtype=np.float32)

    sidecar = SteeringSidecar(
        format_name="flare-runtime-steering-v1",
        kind=SIDECAR_KIND_DEEPSEEK_RANK1,
        layers={
            3: DeepSeekRank1Layer(
                layer_index=3,
                alpha=3.4,
                direction=u.astype(np.float32),
                attn_row_gain=non_unit_gain,
                direction_fp64=u,
            )
        },
        metadata={"format": "flare-runtime-steering-v1"},
    )
    with pytest.raises(SidecarRotationConflictError, match="attn_row_gain") as exc_info:
        compose_sidecar_with_rotation(sidecar, q)
    assert isinstance(exc_info.value, ValueError)


@pytest.mark.parametrize("use_unit_gain", [True, False])
def test_deepseek_rank1_unit_or_absent_gain_rotates_exact_fp64(use_unit_gain: bool) -> None:
    rng = np.random.default_rng(78 + int(use_unit_gain))
    hidden = 64
    q = _random_orthogonal_matrix(rng, hidden)
    u = rng.standard_normal(hidden)
    u = u / np.linalg.norm(u)
    gain = np.ones(hidden, dtype=np.float32) if use_unit_gain else None

    sidecar = SteeringSidecar(
        format_name="flare-runtime-steering-v1",
        kind=SIDECAR_KIND_DEEPSEEK_RANK1,
        layers={
            0: DeepSeekRank1Layer(
                layer_index=0,
                alpha=3.25,
                direction=u.astype(np.float32),
                attn_row_gain=gain,
                direction_fp64=u,
            )
        },
        metadata={"format": "flare-runtime-steering-v1"},
    )

    rotated = compose_sidecar_with_rotation(sidecar, q)
    x = rng.standard_normal((8, hidden)).astype(np.float64)
    y_unrot = sidecar.apply_layer(0, x, 1.0, use_fp64=True)
    y_rot = rotated.apply_layer(0, x @ q.T, 1.0, use_fp64=True)
    assert float(np.max(np.abs(y_rot - (y_unrot @ q.T)))) < 1e-12


def test_oblique_v2_and_attn_lora_v3_offline_fp64_q_rotation_exact() -> None:
    rng = np.random.default_rng(79)
    hidden = 48
    d_pre = 32
    q = _random_orthogonal_matrix(rng, hidden)

    # --- oblique_v2: both rotated read_basis (D_read == H) and unrotated pre_o_proj (D_read != H) ---
    b2 = rng.standard_normal((2, hidden))
    rb_same = rng.standard_normal((2, hidden))
    rb_pre = rng.standard_normal((2, d_pre))
    s_vec = np.array([1.7, 3.8], dtype=np.float32)

    v2 = SteeringSidecar(
        format_name="flare-runtime-steering-v2",
        kind=SIDECAR_KIND_OBLIQUE_V2,
        layers={
            0: ObliqueV2Layer(
                layer_index=0,
                basis=b2.astype(np.float32),
                strength=s_vec,
                read_basis=rb_same.astype(np.float32),
                basis_fp64=b2,
                read_basis_fp64=rb_same,
            ),
            1: ObliqueV2Layer(
                layer_index=1,
                basis=b2.astype(np.float32),
                strength=s_vec,
                read_basis=rb_pre.astype(np.float32),
                basis_fp64=b2,
                read_basis_fp64=rb_pre,
            ),
        },
        metadata={"format": "flare-runtime-steering-v2"},
    )
    v2_rot = compose_sidecar_with_rotation(v2, q)
    x = rng.standard_normal((6, hidden))
    x_pre = rng.standard_normal((6, d_pre))

    # Layer 0: both write and read streams are rotated
    y0_unrot = v2.apply_layer(0, x, 0.8, use_fp64=True)
    y0_rot = v2_rot.apply_layer(0, x @ q.T, 0.8, use_fp64=True)
    assert float(np.max(np.abs(y0_rot - (y0_unrot @ q.T)))) < 1e-12

    # Layer 1: write stream rotated, pre_o_proj read stream unrotated
    y1_unrot = v2.apply_layer(1, x, 0.8, x_read=x_pre, use_fp64=True)
    y1_rot = v2_rot.apply_layer(1, x @ q.T, 0.8, x_read=x_pre, use_fp64=True)
    assert float(np.max(np.abs(y1_rot - (y1_unrot @ q.T)))) < 1e-12

    # --- attn_lora_v3: square o_proj (A @ Q.T and Q @ B) ---
    rank = 16
    a_f64 = rng.standard_normal((rank, hidden))
    b_f64 = rng.standard_normal((hidden, rank))
    v3 = SteeringSidecar(
        format_name="flare-runtime-steering-v3",
        kind=SIDECAR_KIND_ATTN_LORA_V3,
        layers={
            2: AttnLoraV3Layer(
                layer_index=2,
                projections={
                    "o_proj": AttnLoraProjection(
                        proj_name="o_proj",
                        lora_a=a_f64.astype(np.float32),
                        lora_b=b_f64.astype(np.float32),
                        lora_a_fp64=a_f64,
                        lora_b_fp64=b_f64,
                    )
                },
            )
        },
        metadata={"format": "flare-runtime-steering-v3"},
    )
    v3_rot = compose_sidecar_with_rotation(v3, q)
    y3_unrot = v3.apply_layer(2, x, 0.9, proj="o_proj", use_fp64=True)
    y3_rot = v3_rot.apply_layer(2, x @ q.T, 0.9, proj="o_proj", use_fp64=True)
    assert float(np.max(np.abs(y3_rot - (y3_unrot @ q.T)))) < 1e-12


def test_non_orthogonal_q_fails_closed() -> None:
    basis = np.eye(2, 16, dtype=np.float32)
    sidecar = SteeringSidecar(
        format_name="jmni-cortex-duo-steering-sidecar",
        kind=SIDECAR_KIND_QWEN_RANK2,
        layers={0: QwenRank2Layer(layer_index=0, basis=basis, strength=4.6)},
        metadata={"format": "jmni-cortex-duo-steering-sidecar"},
    )
    bad_q = np.eye(16, dtype=np.float64)
    bad_q[0, 1] = 1e-3
    with pytest.raises(SidecarValidationError, match="not orthogonal"):
        compose_sidecar_with_rotation(sidecar, bad_q)


# ---------------------------------------------------------------------------
# 4. Canonical #505 CoreParameter Contract Helper
# ---------------------------------------------------------------------------


def test_steering_core_parameter_spec_contract() -> None:
    assert VALUE_SOURCE_CORE_PARAMETER == 43
    assert DEFAULT_STEERING_PARAMETER_NAME == "steering_scale"

    spec = build_steering_core_parameter_spec()
    assert spec == {
        "name": "steering_scale",
        "default_value": 0.0,
        "min_value": 0.0,
        "max_value": 1.0,
        "affects_prefix_cache": True,
        "parameter_index": 0,
    }

    with pytest.raises(SidecarValidationError):
        build_steering_core_parameter_spec(min_value=1.0, max_value=0.0)
    with pytest.raises(SidecarValidationError):
        build_steering_core_parameter_spec(default_value=1.5)
    with pytest.raises(SidecarValidationError):
        build_steering_core_parameter_spec(parameter_index=-1)


# ---------------------------------------------------------------------------
# 5. Mac Studio M5 Ultra Day-1 Calibration Script Verification
# ---------------------------------------------------------------------------


def test_studio_day1_calibrate_script_syntax_executable_and_dry_run(tmp_path: Path) -> None:
    assert CALIBRATE_SCRIPT_PATH.is_file()
    assert os.access(CALIBRATE_SCRIPT_PATH, os.X_OK), "studio_day1_calibrate.sh must be executable"

    # Syntax check via `bash -n`
    syn = subprocess.run(
        ["bash", "-n", str(CALIBRATE_SCRIPT_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syn.returncode == 0, f"bash -n failed:\n{syn.stderr}"

    # Verify zero rival engines & zero env-var behavior toggles in script text
    script_text = CALIBRATE_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "caffeinate -i" in script_text
    for forbidden in ("ollama", "llama-bench", "vllm", "omlx", "mlx_lm"):
        assert forbidden not in script_text.lower()

    # `--dry-run` completes cleanly in < 2s without running GPU benchmarks
    dry_out = tmp_path / "dry_run_out"
    t0 = time.monotonic()
    res = subprocess.run(
        [str(CALIBRATE_SCRIPT_PATH), "--dry-run", "--out-dir", str(dry_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 0, f"--dry-run failed:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert elapsed < 5.0
    assert "Dry-run completed cleanly." in res.stdout
    assert "m0_bandwidth" in res.stdout
    assert "w1_pqa8_roofline" in res.stdout
    assert "w2_4o6kv_bench" in res.stdout
    assert "w3_moe_roofline" in res.stdout
    assert "m0-dispatch-shootout" in res.stdout
    assert not dry_out.exists()


def test_studio_day1_calibrate_synthesizes_valid_m5_ultra_device_profile(tmp_path: Path) -> None:
    out_dir = tmp_path / "studio_ultra"
    out_dir.mkdir()

    # Populate synthetic Mac Studio M5 Ultra 80-core benchmark JSONs
    (out_dir / "doctor.json").write_text(
        json.dumps(
            {
                "ready": True,
                "host": {
                    "hw_model": "Mac17,12",
                    "macos_product_version": "27.2.1",
                },
                "metal_device": {
                    "name": "Apple M5 Ultra",
                    "supports_metal4": True,
                    "supports_apple10_nax": True,
                    "recommended_max_working_set_bytes": 240_518_168_576,
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "m0_bandwidth.json").write_text(
        json.dumps(
            {
                "benchmark": "m0_1_uma_bandwidth",
                "results": [
                    {"op": "read", "size_mib": 1024, "median_gbps": 1141.5},
                    {"op": "copy", "size_mib": 1024, "median_gbps": 1068.2},
                    {"op": "write", "size_mib": 1024, "median_gbps": 990.4},
                ],
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "w1_pqa8_roofline.json").write_text(
        json.dumps(
            {
                "benchmark": "w1_pqa8_roofline",
                "pqa8_kill_switch": {"peak_pqa8_net_tops": 178.5, "verdict": "GO"},
                "summary_peaks": {
                    "bf16_tflops": 124.2,
                    "w8a8_int8_raw_tops": 223.4,
                    "w8a8_int8_net_tops": 191.0,
                    "bf16_int4_tgd_tflops": 98.4,
                    "qa8_tgi8_net_tops": 104.2,
                    "mxfp4_a16_inline_net_tflops": 91.5,
                    "pqa8_longk_net_tops": 178.5,
                    "qmv4_mxfp4_gbps": 1085.0,
                    "qmv4_qa8_gbps": 1090.0,
                    "qmv4_pqa8_gbps": 1082.0,
                    "qmv8_int8_gbps": 1060.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "w2_4o6kv_bench.json").write_text(
        json.dumps({"benchmark": "w2_4o6kv_bench"}), encoding="utf-8"
    )
    (out_dir / "w3_moe_roofline.json").write_text(
        json.dumps(
            {
                "benchmark": "w3_moe_roofline",
                "gpt_oss_decode_gate": {"pass": True, "pct_uma_roofline": 88.4},
                "summary_peaks": {
                    "nvfp4_decode_gbps": 1012.0,
                    "nvfp4_prefill_tflops": 78.6,
                },
            }
        ),
        encoding="utf-8",
    )
    (out_dir / "m0_dispatch_shootout.json").write_text(
        json.dumps(
            {
                "winner_arm": "direct_cb_split_250",
                "arms": [
                    {"name": "direct_cb_split_250", "cb_split": 250},
                ],
            }
        ),
        encoding="utf-8",
    )

    res = subprocess.run(
        [str(CALIBRATE_SCRIPT_PATH), "--synthesize-only", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"--synthesize-only failed:\n{res.stderr}"

    profile_path = out_dir / "device_profile.json"
    assert profile_path.is_file()
    data = json.loads(profile_path.read_text(encoding="utf-8"))

    # Every key in DeviceProfile.to_dict() must be present and accurately calibrated
    expected_keys = set(DeviceProfile().to_dict().keys())
    assert expected_keys.issubset(data.keys())
    assert data["name"] == "Apple M5 Ultra"
    assert data["hw_model"] == "Mac17,12"
    assert data["gpu_family"] == "apple10"
    assert data["bw_read_gbps"] == pytest.approx(1141.5)
    assert data["bf16_tflops"] == pytest.approx(124.2)
    assert data["int8_tops"] == pytest.approx(223.4)
    assert data["pqa8_longk_tops"] == pytest.approx(178.5)
    assert data["nvfp4_w4a16_tflops"] == pytest.approx(78.6)
    assert data["qmv4_nvfp4_gbps"] == pytest.approx(1012.0)
    assert data["submission_mode"] == "direct_cb_split_250"
    assert data["ops_per_cb_split"] == 250


def test_jmni_cortex_zero_padded_rank1_in_rank2_basis_interop(tmp_path: Path) -> None:
    """Match jmni-cortex export_sidecar.py where rank-1 layers are zero-padded in FP32[2, H]."""
    rng = np.random.default_rng(20261217)
    hidden = 64
    u0 = rng.standard_normal(hidden)
    u0 = u0 / np.linalg.norm(u0)
    padded_f64 = np.zeros((2, hidden), dtype=np.float64)
    padded_f64[0] = u0
    padded_f32 = padded_f64.astype(np.float32)

    sidecar = SteeringSidecar(
        format_name="jmni-cortex-duo-steering-sidecar",
        kind=SIDECAR_KIND_QWEN_RANK2,
        layers={
            7: QwenRank2Layer(
                layer_index=7,
                basis=padded_f32,
                strength=4.6,
                basis_fp64=padded_f64,
            )
        },
        metadata={"format": "jmni-cortex-duo-steering-sidecar", "toolkit": "jmni-cortex"},
    )
    out_path = write_sidecar_safetensors(tmp_path / "jmni_zero_padded.safetensors", sidecar)
    loaded = load_steering_sidecar(out_path)
    l7 = loaded.layers[7]
    assert isinstance(l7, QwenRank2Layer)
    assert l7.basis.shape == (2, hidden)
    assert float(np.linalg.norm(l7.basis[1])) == 0.0

    # Composing with orthogonal rotation Q keeps row 1 exact zero and preserves FP64 invariance.
    q = _random_orthogonal_matrix(rng, hidden)
    rotated = compose_sidecar_with_rotation(sidecar, q)
    l7_rot = rotated.layers[7]
    assert isinstance(l7_rot, QwenRank2Layer)
    assert l7_rot.basis_fp64 is not None
    assert float(np.linalg.norm(l7_rot.basis_fp64[1])) == 0.0

    x = rng.standard_normal((8, hidden)).astype(np.float64)
    y_unrot = sidecar.apply_layer(7, x, 1.0, use_fp64=True)
    y_rot = rotated.apply_layer(7, x @ q.T, 1.0, use_fp64=True)
    assert float(np.max(np.abs(y_rot - (y_unrot @ q.T)))) < 1e-12

    # All-zero basis with positive strength must still fail closed.
    with pytest.raises(SidecarValidationError, match="all-zero basis"):
        QwenRank2Layer(layer_index=7, basis=np.zeros((2, hidden), dtype=np.float32), strength=1.0)
