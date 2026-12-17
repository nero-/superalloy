"""Lossless NVIDIA ModelOpt & ``compressed-tensors`` ``NVFP4`` intake loader (pure NumPy).

Implements strict, zero-PyTorch/zero-CUDA intake for ``NVFP4`` (``E2M1`` block-16 weights
+ ``FP8 E4M3FN`` block scales + FP32 tensor ``global_scale`` / ``weight_scale_2``) with
optional lossless ``CSF`` scale reconstruction via ``smelt.quant.csf`` (both ``csf_32x2_v1``
4-bit and legacy 16-row slab ``csf``).

Numerical & architectural contract (``VERDICT.md`` & ``PLAN.md`` §5):
- Metal 4 row stride padding: ``S_elems = align_up(K, 256)`` (packed ``uint8[..., S_elems // 2]``,
  even-low nibble order), coupled FP8 ``E4M3`` scale stride ``S_elems // 16`` bytes, with
  zero-filled padding tails ``[K..S_elems)`` and ``[K // 16 .. S_elems // 16)``.
- **NEVER** silently converts ``NVFP4`` to integer affine (``QA8``/``PQA8``/MLX affine);
  any request to do so fails closed with ``Nvfp4ConversionRefusedError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders.quant_pack import (
    dequantize_fp4_e2m1,
    pack_nibbles_even_low,
    quantize_fp4_e2m1,
    unpack_nibbles_even_low,
)
from smelt.preparation.loaders.safetensors_hf import (
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    HFSafetensorsLoader,
    LoadedTensorMeta,
    validate_safetensors_header,
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.quant.csf import (
    CSF_ENCODING_32X2_V1,
    CSF_ENCODING_SLAB,
    detect_csf_encoding,
    reconstruct_csf_scale_from_tensors,
)

NVFP4_GROUP_SIZE: int = 16
MXFP8_GROUP_SIZE: int = 32
FP8_E4M3_MAX: float = 448.0
FP4_E2M1_MAX: float = 6.0
DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR: float = FP4_E2M1_MAX * FP8_E4M3_MAX  # 2688.0

MTP_SIDECAR_CANDIDATES: tuple[str, ...] = (
    "mtp.safetensors",
    "model-mtp.safetensors",
    "model_mtp.safetensors",
    "optiq/mtp.safetensors",
    "mtp/weights.safetensors",
)

_FORBIDDEN_AFFINE_TARGETS: frozenset[str] = frozenset(
    {
        "affine",
        "int4",
        "int4_affine",
        "int4_qa8",
        "mlx_affine",
        "pqa8",
        "q4_0",
        "q4_1",
        "q4_k",
        "qa8",
        "w4a8",
    }
)


def _build_fp8_e4m3_lut() -> np.ndarray:
    """Exact 256-entry OCP/NVIDIA FP8 ``E4M3FN`` -> FP64 lookup table."""
    lut = np.empty(256, dtype=np.float64)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = math.copysign(math.ldexp(mant / 8.0, -6), sign)
        else:
            lut[b] = sign * math.ldexp(1.0 + mant / 8.0, exp - 7)
    return lut


FP8_E4M3_LUT: np.ndarray = _build_fp8_e4m3_lut()
_FP8_E4M3_POS_MAGS: np.ndarray = FP8_E4M3_LUT[:127].copy()  # 0..126 strictly increasing [0.0..448.0]


class Nvfp4ConversionRefusedError(CheckpointContractError):
    """Raised when a caller attempts to convert ``NVFP4`` into integer affine storage."""


def refuse_nvfp4_to_affine_conversion(target_format: str) -> None:
    """Enforce the ``VERDICT.md`` rule: never silently convert ``NVFP4`` to integer affine."""
    norm = target_format.strip().lower()
    if norm == "nvfp4":
        return
    if norm in _FORBIDDEN_AFFINE_TARGETS:
        raise Nvfp4ConversionRefusedError(
            f"Refusing to convert NVFP4 weights to integer affine format {target_format!r}: "
            f"NVFP4 (E2M1 + FP8 E4M3 g16 + global_scale) must be ingested losslessly on "
            f"custom MSL W4A16 kernels and never converted to integer affine (VERDICT.md)."
        )
    raise Nvfp4ConversionRefusedError(
        f"Unsupported NVFP4 target format {target_format!r}; only lossless 'nvfp4' intake is permitted."
    )


def e4m3_to_fp64(raw_u8: np.ndarray) -> np.ndarray:
    """Decode raw OCP/NVIDIA FP8 ``E4M3FN`` bytes (``uint8``) to exact FP64 values."""
    idx = np.asarray(raw_u8, dtype=np.uint8)
    return FP8_E4M3_LUT[idx]


def quantize_fp8_e4m3(x: np.ndarray) -> np.ndarray:
    """Quantize finite floats to OCP/NVIDIA FP8 ``E4M3FN`` bytes (``uint8``, exact RNE)."""
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("quantize_fp8_e4m3 encountered non-finite (NaN/Inf) inputs")
    sign_bit = np.signbit(arr).astype(np.uint8) << np.uint8(7)
    mag = np.clip(np.abs(arr), 0.0, FP8_E4M3_MAX)

    hi = np.clip(np.searchsorted(_FP8_E4M3_POS_MAGS, mag, side="left"), 1, 126)
    lo = hi - 1
    d_lo = mag - _FP8_E4M3_POS_MAGS[lo]
    d_hi = _FP8_E4M3_POS_MAGS[hi] - mag
    choose_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(mag == 0.0, 0, np.where(choose_hi, hi, lo)).astype(np.uint8)
    return (sign_bit | code).astype(np.uint8)


@dataclass(frozen=True, slots=True)
class PackedNvfp4:
    """Canonical Metal 4 NT ``NVFP4`` weight tensor with coupled ``E4M3`` g16 scale stride.

    Supports both 2D dense ``[N, K]`` (``num_experts=None``) and 3D MoE ``[E, N, K]``
    (``num_experts=E``) weights:
    - ``packed``: ``uint8[..., S_elems // 2]`` (even-low ``E2M1`` nibbles, zero-padded ``[K..S_elems)``)
    - ``scales``: ``uint8[..., S_elems // 16]`` (FP8 ``E4M3FN`` block-16 scales, zero-padded tail)
    - ``global_scale``: scalar FP32-representable ``float`` (ModelOpt ``weight_scale_2``)
    - ``n_rows``: logical output rows ``N``
    - ``k_logical``: logical inner dimension ``K`` (multiple of 16)
    - ``s_elems``: Metal 4 128-byte-aligned row stride ``align_up(K, 256)``
    - ``expert_global_scales``: optional ``float64[E]`` per-expert global scales for fused 3D
      expert stacks (e.g. ``w13_weight_amax / w13_weight_outer_scale_denominator``)
    """

    packed: np.ndarray  # uint8 [N, S_elems // 2] or [E, N, S_elems // 2]
    scales: np.ndarray  # uint8 [N, S_elems // 16] or [E, N, S_elems // 16] (FP8 E4M3FN)
    global_scale: float
    n_rows: int
    k_logical: int
    s_elems: int
    num_experts: int | None = None
    expert_global_scales: np.ndarray | None = None

    @property
    def scale_stride(self) -> int:
        """Coupled Metal 4 ``E4M3`` scale row stride in bytes (``S_elems // 16``)."""
        return self.s_elems // NVFP4_GROUP_SIZE

    def dequantize_fp64(self) -> np.ndarray:
        """Exact FP64 dequantization (``E2M1 * E4M3 * global_scale``)."""
        return dequantize_nvfp4(self)


def pack_nvfp4(w_f32: np.ndarray) -> PackedNvfp4:
    """Reference FP64 ``NVFP4`` packer for 2D ``[N, K]`` or 3D ``[E, N, K]`` finite weights."""
    arr = np.asarray(w_f32, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"pack_nvfp4 expects 2D [N, K] or 3D [E, N, K] array, got shape {arr.shape}")
    if any(d <= 0 for d in arr.shape):
        raise ValueError(f"pack_nvfp4 expects positive dimensions, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("pack_nvfp4 encountered non-finite (NaN/Inf) weights")

    num_experts: int | None = int(arr.shape[0]) if arr.ndim == 3 else None
    n_rows = int(arr.shape[-2])
    k_logical = int(arr.shape[-1])
    if k_logical % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 requires K ({k_logical}) divisible by {NVFP4_GROUP_SIZE}")

    s_elems = align_up(k_logical, 256)
    scale_stride = s_elems // NVFP4_GROUP_SIZE
    lead_shape = arr.shape[:-1]

    amax_all = float(np.max(np.abs(arr)))
    if amax_all == 0.0:
        return PackedNvfp4(
            packed=np.zeros((*lead_shape, s_elems // 2), dtype=np.uint8),
            scales=np.zeros((*lead_shape, scale_stride), dtype=np.uint8),
            global_scale=0.0,
            n_rows=n_rows,
            k_logical=k_logical,
            s_elems=s_elems,
            num_experts=num_experts,
        )

    global_scale = float(np.float32(amax_all / (FP4_E2M1_MAX * FP8_E4M3_MAX)))
    if global_scale == 0.0:
        # Subnormal float32 underflow safeguard for extremely tiny synthetic tensors.
        global_scale = amax_all / (FP4_E2M1_MAX * FP8_E4M3_MAX)

    padded = np.zeros((*lead_shape, s_elems), dtype=np.float64)
    padded[..., :k_logical] = arr

    blocks = padded.reshape(*lead_shape, scale_stride, NVFP4_GROUP_SIZE)
    blk_amax = np.max(np.abs(blocks), axis=-1)
    desired_scales = blk_amax / (FP4_E2M1_MAX * global_scale)
    scales_u8 = quantize_fp8_e4m3(desired_scales)
    if s_elems > k_logical:
        scales_u8[..., k_logical // NVFP4_GROUP_SIZE :] = np.uint8(0)

    scales_f64 = e4m3_to_fp64(scales_u8) * global_scale
    safe_scales = np.where(scales_f64 > 0.0, scales_f64, 1.0)[..., None]
    normalized = np.where(scales_f64[..., None] > 0.0, blocks / safe_scales, 0.0)
    codes = quantize_fp4_e2m1(normalized).reshape(*lead_shape, s_elems)
    if s_elems > k_logical:
        codes[..., k_logical:] = np.uint8(0)

    return PackedNvfp4(
        packed=pack_nibbles_even_low(codes),
        scales=scales_u8,
        global_scale=global_scale,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        num_experts=num_experts,
    )


def dequantize_nvfp4(packed_nvfp4: PackedNvfp4) -> np.ndarray:
    """Exact FP64 dequantization (``E2M1 * E4M3 * global_scale``) with stride & tail checks."""
    p = np.asarray(packed_nvfp4.packed, dtype=np.uint8)
    s = np.asarray(packed_nvfp4.scales, dtype=np.uint8)
    expected_lead = (
        (packed_nvfp4.num_experts, packed_nvfp4.n_rows)
        if packed_nvfp4.num_experts is not None
        else (packed_nvfp4.n_rows,)
    )
    if packed_nvfp4.k_logical <= 0 or packed_nvfp4.k_logical % NVFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"NVFP4 k_logical ({packed_nvfp4.k_logical}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
        )
    expected_s_elems = align_up(packed_nvfp4.k_logical, 256)
    if packed_nvfp4.s_elems != expected_s_elems:
        raise ValueError(
            f"NVFP4 s_elems ({packed_nvfp4.s_elems}) != align_up(K={packed_nvfp4.k_logical}, 256)={expected_s_elems}"
        )
    expected_scale_stride = expected_s_elems // NVFP4_GROUP_SIZE
    if p.shape != (*expected_lead, expected_s_elems // 2):
        raise ValueError(
            f"NVFP4 packed shape {p.shape} != expected {(*expected_lead, expected_s_elems // 2)}"
        )
    if s.shape != (*expected_lead, expected_scale_stride):
        raise ValueError(
            f"NVFP4 scales shape {s.shape} != expected {(*expected_lead, expected_scale_stride)}"
        )
    if not math.isfinite(packed_nvfp4.global_scale):
        raise ValueError(f"NVFP4 global_scale must be finite, got {packed_nvfp4.global_scale}")

    codes = unpack_nibbles_even_low(p)
    if packed_nvfp4.s_elems > packed_nvfp4.k_logical:
        if np.any(codes[..., packed_nvfp4.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in PackedNvfp4 tail [K..S_elems)")
        if np.any(s[..., packed_nvfp4.k_logical // NVFP4_GROUP_SIZE :] != 0):
            raise ValueError("Non-zero padding scale bytes found in PackedNvfp4 scale tail")

    vals = dequantize_fp4_e2m1(codes).reshape(*expected_lead, expected_scale_stride, NVFP4_GROUP_SIZE)
    scale_f64 = e4m3_to_fp64(s)
    if np.any(np.isnan(scale_f64[..., : packed_nvfp4.k_logical // NVFP4_GROUP_SIZE])):
        raise ValueError("NVFP4 scale plane contains FP8 E4M3 NaN byte (0x7F/0xFF)")
    if packed_nvfp4.expert_global_scales is not None:
        eg = np.asarray(packed_nvfp4.expert_global_scales, dtype=np.float64)
        if packed_nvfp4.num_experts is None or eg.shape != (packed_nvfp4.num_experts,):
            raise ValueError(
                f"expert_global_scales shape {eg.shape} != expected ({packed_nvfp4.num_experts},)"
            )
        if not np.all(np.isfinite(eg)):
            raise ValueError("NVFP4 expert_global_scales contains non-finite values")
        gs_broadcast: Any = eg[:, None, None, None]
    else:
        gs_broadcast = float(packed_nvfp4.global_scale)
    out = (vals * scale_f64[..., None] * gs_broadcast).reshape(
        *expected_lead, expected_s_elems
    )
    return np.ascontiguousarray(out[..., : packed_nvfp4.k_logical], dtype=np.float64)


def repack_nvfp4_to_metal4(
    packed_u8: np.ndarray,
    scales_u8: np.ndarray,
    global_scale: float | np.ndarray,
    *,
    k_logical: int | None = None,
    target_format: str = "nvfp4",
) -> PackedNvfp4:
    """Losslessly repack ModelOpt/``compressed-tensors`` ``NVFP4`` into Metal 4 256-aligned stride.

    Enforces ``S_elems = align_up(K, 256)`` and coupled ``scales`` stride ``S_elems // 16``
    with zero-filled padding tails. Refuses any attempt to convert to integer affine.
    """
    refuse_nvfp4_to_affine_conversion(target_format)

    p = np.asarray(packed_u8)
    s = np.asarray(scales_u8)
    if p.dtype != np.uint8:
        raise CheckpointContractError(f"NVFP4 packed weights must have dtype uint8, got {p.dtype}")
    if s.dtype != np.uint8:
        raise CheckpointContractError(f"NVFP4 E4M3 scales must have dtype uint8, got {s.dtype}")
    if p.ndim not in (2, 3):
        raise CheckpointContractError(
            f"NVFP4 packed weights must be 2D [N, K/2] or 3D [E, N, K/2], got shape {p.shape}"
        )
    if s.ndim != p.ndim or s.shape[:-1] != p.shape[:-1]:
        raise CheckpointContractError(
            f"NVFP4 scale leading shape {s.shape[:-1]} != weight leading shape {p.shape[:-1]}"
        )
    gs_arr = np.asarray(global_scale, dtype=np.float64)
    if not np.all(np.isfinite(gs_arr)):
        raise CheckpointContractError(f"NVFP4 global_scale must be finite, got {global_scale}")
    expert_global_scales: np.ndarray | None = None
    if gs_arr.ndim == 0 or gs_arr.size == 1:
        scalar_global_scale = float(gs_arr.reshape(()))
    elif p.ndim == 3 and gs_arr.ndim == 1 and gs_arr.shape[0] == p.shape[0]:
        expert_global_scales = np.ascontiguousarray(gs_arr, dtype=np.float64)
        scalar_global_scale = float(np.max(np.abs(expert_global_scales)))
    else:
        raise CheckpointContractError(
            f"NVFP4 global_scale shape {gs_arr.shape} incompatible with weight shape {p.shape}"
        )

    src_k = int(p.shape[-1]) * 2
    src_scale_cols = int(s.shape[-1])
    resolved_k = src_k if k_logical is None else int(k_logical)
    if resolved_k <= 0 or resolved_k % NVFP4_GROUP_SIZE != 0:
        raise CheckpointContractError(
            f"NVFP4 K ({resolved_k}) must be a positive multiple of {NVFP4_GROUP_SIZE}"
        )

    s_elems = align_up(resolved_k, 256)
    scale_stride = s_elems // NVFP4_GROUP_SIZE
    logical_packed_cols = resolved_k // 2
    logical_scale_cols = resolved_k // NVFP4_GROUP_SIZE

    if p.shape[-1] == logical_packed_cols:
        if src_scale_cols != logical_scale_cols:
            raise CheckpointContractError(
                f"NVFP4 scales cols ({src_scale_cols}) != K // 16 ({logical_scale_cols})"
            )
    elif p.shape[-1] == s_elems // 2 and src_scale_cols == scale_stride:
        # Already padded to Metal 4 stride: verify zero tail.
        if s_elems > resolved_k:
            if np.any(p[..., logical_packed_cols:] != 0):
                raise CheckpointContractError(
                    "Pre-padded NVFP4 weight tensor has non-zero bytes in padding tail"
                )
            if np.any(s[..., logical_scale_cols:] != 0):
                raise CheckpointContractError(
                    "Pre-padded NVFP4 scale tensor has non-zero bytes in padding tail"
                )
    else:
        raise CheckpointContractError(
            f"NVFP4 shape mismatch for K={resolved_k}: packed={p.shape}, scales={s.shape} "
            f"(expected packed cols {logical_packed_cols} or {s_elems // 2}, "
            f"scales cols {logical_scale_cols} or {scale_stride})"
        )

    lead_shape = p.shape[:-1]
    out_p = np.zeros((*lead_shape, s_elems // 2), dtype=np.uint8)
    out_s = np.zeros((*lead_shape, scale_stride), dtype=np.uint8)
    out_p[..., :logical_packed_cols] = p[..., :logical_packed_cols]
    out_s[..., :logical_scale_cols] = s[..., :logical_scale_cols]

    num_experts: int | None = int(lead_shape[0]) if len(lead_shape) == 2 else None
    n_rows = int(lead_shape[-1])
    return PackedNvfp4(
        packed=out_p,
        scales=out_s,
        global_scale=scalar_global_scale,
        n_rows=n_rows,
        k_logical=resolved_k,
        s_elems=s_elems,
        num_experts=num_experts,
        expert_global_scales=expert_global_scales,
    )


# ---------------------------------------------------------------------------
# Auto-detection & ModelOpt / compressed-tensors checkpoint loader
# ---------------------------------------------------------------------------


def _extract_quant_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    for key in ("quantization_config", "quantization"):
        val = config.get(key)
        if isinstance(val, Mapping):
            return dict(val)
    return {}


def is_nvfp4_modelopt_checkpoint(
    config: Mapping[str, Any] | None = None,
    tensor_names: Iterable[str] = (),
) -> bool:
    """Detect NVIDIA ModelOpt or ``compressed-tensors`` ``NVFP4`` checkpoints."""
    qcfg = _extract_quant_config(config)
    quant_algo = str(qcfg.get("quant_algo", "")).strip().upper()
    if quant_algo == "NVFP4":
        return True

    quant_method = str(qcfg.get("quant_method", "")).strip().lower()
    fmt = str(qcfg.get("format", "")).strip().lower()
    if quant_method == "compressed-tensors" and "nvfp4" in fmt:
        return True
    if quant_method == "compressed-tensors":
        groups = qcfg.get("config_groups")
        if isinstance(groups, Mapping):
            for grp in groups.values():
                if not isinstance(grp, Mapping):
                    continue
                wcfg = grp.get("weights")
                if (
                    isinstance(wcfg, Mapping)
                    and str(wcfg.get("type", "")).lower() == "float"
                    and int(wcfg.get("num_bits", 0)) == 4
                    and int(wcfg.get("group_size", 0)) == 16
                ):
                    return True

    # Mixed-precision ModelOpt or fused 3D expert stack tensor heuristic
    names = tuple(tensor_names)
    has_nvfp4_scale = any(
        n.endswith(
            (
                ".weight_scale_2",
                ".weight_global_scale",
                ".weight_amax",
                ".w13_weight_amax",
                ".w2_weight_amax",
                ".w13_weight_scale_2",
                ".w2_weight_scale_2",
                ".w13_weight_global_scale",
                ".w2_weight_global_scale",
            )
        )
        for n in names
    )
    if has_nvfp4_scale:
        return True

    if quant_algo == "MIXED_PRECISION":
        qlayers = qcfg.get("quantized_layers")
        if isinstance(qlayers, Mapping):
            for spec in qlayers.values():
                if isinstance(spec, Mapping) and str(spec.get("quant_algo", "")).upper() == "NVFP4":
                    return True
    return False


@dataclass(frozen=True, slots=True)
class Nvfp4LayerSpec:
    """Validated per-layer ModelOpt / ``compressed-tensors`` / fused 3D ``NVFP4`` tensor mapping."""

    prefix: str
    weight_name: str
    scale_name: str | None  # None when CSF-encoded
    global_scale_name: str
    global_scale_is_reciprocal: bool
    n_rows: int
    k_logical: int
    num_experts: int | None = None
    csf_encoding: str | None = None
    csf_prefix: str | None = None
    outer_scale_denominator_name: str | None = None
    global_scale_is_amax: bool = False
    is_fused_expert_stack: bool = False


@dataclass(frozen=True, slots=True)
class Mxfp8LayerSpec:
    """Validated ``MXFP8`` (``F8_E4M3`` + ``UE8M0`` block-32) layer in main or sidecar shard."""

    prefix: str
    weight_name: str
    scale_name: str
    shape: tuple[int, ...]
    block_size: int = MXFP8_GROUP_SIZE
    source_file: Path | None = None
    is_sidecar: bool = False


@dataclass(frozen=True, slots=True)
class Nvfp4RepackedLayer:
    """Result of losslessly repacking one ``NVFP4`` layer to Metal 4 layout."""

    prefix: str
    target_format: str  # always "nvfp4"
    packed: PackedNvfp4
    csf_reconstructed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def dequantize_fp64(self) -> np.ndarray:
        return self.packed.dequantize_fp64()


def _find_csf_scale_prefix(
    prefix: str,
    tensor_set: set[str],
    csf_encoding: str | None,
) -> tuple[str | None, str | None]:
    """Locate CSF scale tensors for ``prefix`` under ``.weight_scale``, ``.scale``, or bare prefix."""
    candidates = (f"{prefix}.weight_scale", f"{prefix}.scale", prefix)
    if csf_encoding in (None, CSF_ENCODING_32X2_V1):
        for cand in candidates:
            if f"{cand}.csf32_bases" in tensor_set:
                return CSF_ENCODING_32X2_V1, cand
    if csf_encoding in (None, CSF_ENCODING_SLAB):
        for cand in candidates:
            if f"{cand}.csf_bases" in tensor_set:
                return CSF_ENCODING_SLAB, cand
    return None, None


def _csf_component_names(csf_prefix: str, encoding: str, tensor_set: set[str]) -> list[str]:
    if encoding == CSF_ENCODING_32X2_V1:
        return [
            f"{csf_prefix}.csf32_bases",
            f"{csf_prefix}.csf32_codes",
            f"{csf_prefix}.csf32_page_bases",
            f"{csf_prefix}.csf32_offsets",
            f"{csf_prefix}.csf32_exceptions",
        ]
    keys = [
        k
        for k in (
            f"{csf_prefix}.csf_bases",
            f"{csf_prefix}.bases",
            f"{csf_prefix}.csf_selectors",
            f"{csf_prefix}.csf_codes",
            f"{csf_prefix}.selectors",
            f"{csf_prefix}.csf_exceptions",
            f"{csf_prefix}.exceptions",
            f"{csf_prefix}.csf_slab_offsets",
            f"{csf_prefix}.slab_offsets",
        )
        if k in tensor_set
    ]
    return keys


class Nvfp4ModelOptLoader:
    """Strict, lossless pure-NumPy loader for ModelOpt & ``compressed-tensors`` ``NVFP4`` checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        self._hf = HFSafetensorsLoader(checkpoint_path, max_header_bytes=max_header_bytes)
        try:
            self.root = self._hf.root
            self.config = self._hf.config
            self.metadata = self._hf.metadata
            self.auxiliary_files = self._hf.auxiliary_files
            self.quant_config = _extract_quant_config(self.config)
            self.csf_encoding: str | None = detect_csf_encoding(
                self.config, self._hf.tensor_names()
            )
            self._layers: dict[str, Nvfp4LayerSpec] = {}
            self._unquantized_tensors: list[str] = []
            self._sidecar_files: dict[str, Path] = {}
            self._sidecar_loaders: dict[str, HFSafetensorsLoader] = {}
            self._sidecar_tensors: dict[str, tuple[str, LoadedTensorMeta]] = {}
            self._mxfp8_layers: dict[str, Mxfp8LayerSpec] = {}
            self._discover_and_validate_layers()
            self._discover_sidecar_precision_groups()
        except Exception:
            self._close_sidecars()
            self._hf.close()
            raise

    def _discover_and_validate_layers(self) -> None:
        all_names = self._hf.tensor_names()
        tensor_set = set(all_names)
        if not is_nvfp4_modelopt_checkpoint(self.config, all_names):
            raise CheckpointContractError(
                f"{self.root}: checkpoint is not recognized as NVIDIA ModelOpt / "
                f"compressed-tensors NVFP4"
            )

        consumed: set[str] = set()
        # Support BOTH standard 2D/3D (`*.weight`) AND fused 3D expert stacks
        # (`*.w13_weight`, `*.w2_weight`) with `*_scale_2`, `*_global_scale`, or
        # `*_amax` + `*_outer_scale_denominator`!
        weight_stems: tuple[tuple[str, bool], ...] = (
            (".weight", False),
            (".w13_weight", True),
            (".w2_weight", True),
        )

        for name in all_names:
            matched_stem: str | None = None
            is_fused = False
            is_reciprocal = False
            is_amax = False
            outer_denom_name: str | None = None
            prefix = ""

            for stem, fused_flag in weight_stems:
                s2 = f"{stem}_scale_2"
                gs = f"{stem}_global_scale"
                am = f"{stem}_amax"
                if name.endswith(s2):
                    base = name[: -len(s2)]
                    prefix = base if stem == ".weight" else f"{base}{stem}"
                    matched_stem = stem
                    is_fused = fused_flag
                    break
                if name.endswith(gs):
                    base = name[: -len(gs)]
                    if f"{base}{s2}" in tensor_set:
                        continue
                    prefix = base if stem == ".weight" else f"{base}{stem}"
                    matched_stem = stem
                    is_fused = fused_flag
                    is_reciprocal = True
                    break
                if name.endswith(am):
                    base = name[: -len(am)]
                    if f"{base}{s2}" in tensor_set or f"{base}{gs}" in tensor_set:
                        continue
                    prefix = base if stem == ".weight" else f"{base}{stem}"
                    matched_stem = stem
                    is_fused = fused_flag
                    is_amax = True
                    denom_cand = f"{base}{stem}_outer_scale_denominator"
                    if denom_cand in tensor_set:
                        outer_denom_name = denom_cand
                    break

            if matched_stem is None:
                continue

            base_prefix = prefix[: -len(matched_stem)] if matched_stem != ".weight" else prefix
            w_name = f"{base_prefix}{matched_stem}"
            if w_name not in tensor_set:
                raise CheckpointContractError(
                    f"NVFP4 global scale tensor {name!r} has no matching weight tensor {w_name!r}"
                )
            w_meta = self._hf.tensor_meta(w_name)
            if w_meta.dtype != "U8":
                raise CheckpointContractError(
                    f"NVFP4 weight {w_name!r} must have dtype 'U8', got {w_meta.dtype!r}"
                )
            if len(w_meta.shape) not in (2, 3):
                raise CheckpointContractError(
                    f"NVFP4 weight {w_name!r} must be 2D or 3D, got shape {w_meta.shape}"
                )
            num_experts = int(w_meta.shape[0]) if len(w_meta.shape) == 3 else None
            if is_fused and num_experts is None:
                raise CheckpointContractError(
                    f"Fused NVFP4 expert stack {w_name!r} must be 3D [E, N, K/2], got shape {w_meta.shape}"
                )
            n_rows = int(w_meta.shape[-2])
            k_logical = int(w_meta.shape[-1]) * 2
            if k_logical <= 0 or k_logical % NVFP4_GROUP_SIZE != 0:
                raise CheckpointContractError(
                    f"NVFP4 weight {w_name!r} implies K={k_logical}, not divisible by 16"
                )
            gs_meta = self._hf.tensor_meta(name)
            valid_gs_shape = math.prod(gs_meta.shape) == 1 or (
                num_experts is not None and gs_meta.shape == (num_experts,)
            )
            if gs_meta.dtype not in ("F32", "F16", "BF16", "F64") or not valid_gs_shape:
                raise CheckpointContractError(
                    f"NVFP4 global scale {name!r} must be a floating scalar or [E={num_experts}], "
                    f"got {gs_meta.dtype}{list(gs_meta.shape)}"
                )
            if outer_denom_name is not None:
                dn_meta = self._hf.tensor_meta(outer_denom_name)
                valid_dn = math.prod(dn_meta.shape) == 1 or (
                    num_experts is not None and dn_meta.shape == (num_experts,)
                )
                if dn_meta.dtype not in ("F32", "F16", "BF16", "F64") or not valid_dn:
                    raise CheckpointContractError(
                        f"NVFP4 outer_scale_denominator {outer_denom_name!r} has invalid shape "
                        f"{dn_meta.dtype}{list(dn_meta.shape)}"
                    )

            scale_name: str | None = f"{base_prefix}{matched_stem}_scale"
            csf_enc: str | None = None
            csf_prefix: str | None = None
            if scale_name in tensor_set:
                s_meta = self._hf.tensor_meta(scale_name)
                if s_meta.dtype not in ("F8_E4M3", "U8"):
                    raise CheckpointContractError(
                        f"NVFP4 scale {scale_name!r} must have dtype 'F8_E4M3' or 'U8', "
                        f"got {s_meta.dtype!r}"
                    )
                expected_scale_shape = (*w_meta.shape[:-1], k_logical // NVFP4_GROUP_SIZE)
                if s_meta.shape != expected_scale_shape:
                    raise CheckpointContractError(
                        f"NVFP4 scale {scale_name!r} shape {s_meta.shape} != expected {expected_scale_shape}"
                    )
                consumed.add(scale_name)
            else:
                scale_name = None
                csf_enc, csf_prefix = _find_csf_scale_prefix(prefix, tensor_set, self.csf_encoding)
                if csf_enc is None or csf_prefix is None:
                    raise CheckpointContractError(
                        f"NVFP4 layer {prefix!r} is missing both {base_prefix}{matched_stem}_scale "
                        f"and CSF scale tensors"
                    )
                comp_keys = _csf_component_names(csf_prefix, csf_enc, tensor_set)
                consumed.update(comp_keys)

            self._layers[prefix] = Nvfp4LayerSpec(
                prefix=prefix,
                weight_name=w_name,
                scale_name=scale_name,
                global_scale_name=name,
                global_scale_is_reciprocal=is_reciprocal,
                n_rows=n_rows,
                k_logical=k_logical,
                num_experts=num_experts,
                csf_encoding=csf_enc,
                csf_prefix=csf_prefix,
                outer_scale_denominator_name=outer_denom_name,
                global_scale_is_amax=is_amax,
                is_fused_expert_stack=is_fused,
            )
            consumed.update((w_name, name))
            if outer_denom_name is not None:
                consumed.add(outer_denom_name)
            # Mark optional companion scales if present.
            for companion in (
                f"{base_prefix}.input_scale",
                f"{base_prefix}{matched_stem}_global_scale",
                f"{base_prefix}{matched_stem}_amax",
                f"{base_prefix}{matched_stem}_outer_scale_denominator",
            ):
                if companion in tensor_set and companion not in consumed:
                    consumed.add(companion)

        if not self._layers:
            raise CheckpointContractError(
                f"{self.root}: NVFP4 checkpoint declared in config.json but contains zero NVFP4 layers"
            )

        # Discover any MXFP8 layers inside the main shards as well.
        self._scan_mxfp8_in_table(
            {n: self._hf.tensor_meta(n) for n in all_names if n not in consumed},
            is_sidecar=False,
        )

        for name in all_names:
            if name not in consumed:
                self._unquantized_tensors.append(name)

    def _scan_mxfp8_in_table(
        self,
        table: Mapping[str, LoadedTensorMeta],
        *,
        is_sidecar: bool,
    ) -> None:
        names = set(table.keys())
        for name, meta in table.items():
            if meta.dtype != "F8_E4M3" or len(meta.shape) < 2:
                continue
            k_dim = int(meta.shape[-1])
            if k_dim <= 0 or (k_dim % MXFP8_GROUP_SIZE) != 0:
                continue
            prefix = name[: -len(".weight")] if name.endswith(".weight") else name
            scale_cands = (
                f"{name}_scale",
                f"{name}_scale_inv",
                f"{prefix}.weight_scale",
                f"{prefix}.weight_scale_inv",
                f"{prefix}.scales",
            )
            scale_name = next((c for c in scale_cands if c in names), None)
            if scale_name is None:
                continue
            s_meta = table[scale_name]
            expected_s_shape = (*meta.shape[:-1], k_dim // MXFP8_GROUP_SIZE)
            if s_meta.dtype in ("U8", "F8_E4M3") and s_meta.shape == expected_s_shape:
                self._mxfp8_layers[prefix] = Mxfp8LayerSpec(
                    prefix=prefix,
                    weight_name=name,
                    scale_name=scale_name,
                    shape=meta.shape,
                    block_size=MXFP8_GROUP_SIZE,
                    source_file=meta.file_path,
                    is_sidecar=is_sidecar,
                )

    def _discover_sidecar_precision_groups(self) -> None:
        """Discover and validate MTP / speculative MXFP8 sidecar shards (e.g. ``mtp.safetensors``)."""
        search_dir = self.root.parent if self.root.is_file() else self.root
        if not search_dir.is_dir():
            return
        loaded_resolved = {p.resolve() for p in self._hf.shard_files}
        for rel in MTP_SIDECAR_CANDIDATES:
            cand = search_dir / rel
            if not cand.is_file():
                continue
            resolved = cand.resolve()
            if resolved in loaded_resolved:
                continue
            tensors_meta, _meta = validate_safetensors_header(
                cand, max_header_bytes=self._hf.max_header_bytes
            )
            sidecar_loader = HFSafetensorsLoader(cand, max_header_bytes=self._hf.max_header_bytes)
            self._sidecar_files[rel] = cand
            self._sidecar_loaders[rel] = sidecar_loader
            for tname, tmeta in tensors_meta.items():
                self._sidecar_tensors[tname] = (rel, tmeta)
            self._scan_mxfp8_in_table(tensors_meta, is_sidecar=True)

    def _close_sidecars(self) -> None:
        for ldr in self._sidecar_loaders.values():
            ldr.close()
        self._sidecar_loaders.clear()

    def close(self) -> None:
        self._close_sidecars()
        self._hf.close()

    def __enter__(self) -> Nvfp4ModelOptLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def shard_files(self) -> tuple[Path, ...]:
        return self._hf.shard_files

    def tensor_names(self) -> tuple[str, ...]:
        return self._hf.tensor_names()

    def tensor_meta(self, name: str) -> LoadedTensorMeta:
        return self._hf.tensor_meta(name)

    def total_payload_bytes(self) -> int:
        return self._hf.total_payload_bytes()

    def quantized_layer_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._layers.keys()))

    def unquantized_tensor_names(self) -> tuple[str, ...]:
        return tuple(self._unquantized_tensors)

    def layer_spec(self, prefix: str) -> Nvfp4LayerSpec:
        if prefix not in self._layers:
            raise KeyError(f"NVFP4 layer {prefix!r} not found in {self.root}")
        return self._layers[prefix]

    def get_unquantized_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        return self._hf.get_tensor(name, as_float32=as_float32)

    @property
    def sidecar_files(self) -> dict[str, Path]:
        return dict(self._sidecar_files)

    def sidecar_tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._sidecar_tensors.keys()))

    def get_sidecar_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        if name not in self._sidecar_tensors:
            raise KeyError(f"Sidecar tensor {name!r} not found in {self.root}")
        rel, _meta = self._sidecar_tensors[name]
        return self._sidecar_loaders[rel].get_tensor(name, as_float32=as_float32)

    def mxfp8_precision_groups(self) -> dict[str, Mxfp8LayerSpec]:
        return dict(self._mxfp8_layers)

    def mxfp8_sidecar_layers(self) -> tuple[str, ...]:
        return tuple(
            sorted(k for k, v in self._mxfp8_layers.items() if v.is_sidecar)
        )

    def dequantize_mxfp8_layer_fp64(self, prefix: str) -> np.ndarray:
        """Exact FP64 dequantization of an ``MXFP8`` (``F8_E4M3`` + ``UE8M0`` g32) layer."""
        if prefix not in self._mxfp8_layers:
            raise KeyError(f"MXFP8 layer {prefix!r} not found in {self.root}")
        spec = self._mxfp8_layers[prefix]
        if spec.is_sidecar:
            w_u8 = self.get_sidecar_tensor(spec.weight_name, as_float32=False)
            s_u8 = self.get_sidecar_tensor(spec.scale_name, as_float32=False)
        else:
            w_u8 = self._hf.get_tensor(spec.weight_name, as_float32=False)
            s_u8 = self._hf.get_tensor(spec.scale_name, as_float32=False)
        w_f64 = e4m3_to_fp64(w_u8).reshape(*spec.shape[:-1], spec.shape[-1] // MXFP8_GROUP_SIZE, MXFP8_GROUP_SIZE)
        # UE8M0 unbiased exponent: 2^(e - 127)
        s_f64 = np.exp2(s_u8.astype(np.float64) - 127.0)
        return np.ascontiguousarray((w_f64 * s_f64[..., None]).reshape(spec.shape), dtype=np.float64)

    def _load_layer_scales(self, spec: Nvfp4LayerSpec) -> tuple[np.ndarray, bool]:
        if spec.scale_name is not None:
            return self._hf.get_tensor(spec.scale_name, as_float32=False), False

        assert spec.csf_encoding is not None and spec.csf_prefix is not None
        tensor_set = set(self._hf.tensor_names())
        comp_keys = _csf_component_names(spec.csf_prefix, spec.csf_encoding, tensor_set)
        csf_tensors = {k: self._hf.get_tensor(k, as_float32=False) for k in comp_keys}

        total_rows = (
            spec.num_experts * spec.n_rows if spec.num_experts is not None else spec.n_rows
        )
        scale_cols = spec.k_logical // NVFP4_GROUP_SIZE
        scales_2d = reconstruct_csf_scale_from_tensors(
            spec.csf_prefix,
            csf_tensors,
            rows=total_rows,
            cols=scale_cols,
            encoding=spec.csf_encoding,
            offset_bits=4,
        )
        if spec.num_experts is not None:
            return scales_2d.reshape(spec.num_experts, spec.n_rows, scale_cols), True
        return scales_2d, True

    def repack_layer(
        self,
        prefix: str,
        *,
        target_format: str = "nvfp4",
    ) -> Nvfp4RepackedLayer:
        """Lazily load and losslessly repack one ``NVFP4`` layer into Metal 4 layout."""
        refuse_nvfp4_to_affine_conversion(target_format)
        spec = self.layer_spec(prefix)
        w_u8 = self._hf.get_tensor(spec.weight_name, as_float32=False)
        scales_u8, csf_used = self._load_layer_scales(spec)
        gs_arr = self._hf.get_tensor_f32(spec.global_scale_name).astype(np.float64)
        if spec.global_scale_is_amax:
            if spec.outer_scale_denominator_name is not None:
                denom = self._hf.get_tensor_f32(spec.outer_scale_denominator_name).astype(np.float64)
                if np.any(denom == 0.0) or not np.all(np.isfinite(denom)):
                    raise CheckpointContractError(
                        f"Invalid zero/non-finite outer_scale_denominator in {spec.outer_scale_denominator_name!r}"
                    )
                gs_val: float | np.ndarray = gs_arr / denom
            else:
                gs_val = gs_arr / DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR
            if isinstance(gs_val, np.ndarray) and gs_val.size == 1:
                gs_val = float(gs_val.reshape(()))
        elif spec.global_scale_is_reciprocal:
            if gs_arr.size == 1:
                v = float(gs_arr.reshape(()))
                gs_val = (1.0 / v) if v != 0.0 else 0.0
            else:
                gs_val = np.where(gs_arr != 0.0, 1.0 / gs_arr, 0.0)
        else:
            gs_val = float(gs_arr.reshape(())) if gs_arr.size == 1 else gs_arr

        packed = repack_nvfp4_to_metal4(
            w_u8,
            scales_u8,
            gs_val,
            k_logical=spec.k_logical,
            target_format="nvfp4",
        )
        return Nvfp4RepackedLayer(
            prefix=prefix,
            target_format="nvfp4",
            packed=packed,
            csf_reconstructed=csf_used,
            metadata={
                "lossless": True,
                "group_size": NVFP4_GROUP_SIZE,
                "s_elems": packed.s_elems,
                "scale_stride": packed.scale_stride,
                "csf_encoding": spec.csf_encoding,
                "global_scale_source": spec.global_scale_name,
                "outer_scale_denominator_source": spec.outer_scale_denominator_name,
                "is_fused_expert_stack": spec.is_fused_expert_stack,
                "per_expert_global_scale": packed.expert_global_scales is not None,
            },
        )

    def iter_repacked_layers(
        self,
        *,
        target_format: str = "nvfp4",
    ) -> Iterator[Nvfp4RepackedLayer]:
        """Lazily repack and yield every ``NVFP4`` layer one at a time."""
        refuse_nvfp4_to_affine_conversion(target_format)
        for prefix in self.quantized_layer_names():
            yield self.repack_layer(prefix, target_format=target_format)


def open_nvfp4_modelopt(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> Nvfp4ModelOptLoader:
    """Open an NVIDIA ModelOpt or ``compressed-tensors`` ``NVFP4`` checkpoint lazily."""
    return Nvfp4ModelOptLoader(path, max_header_bytes=max_header_bytes)


__all__ = [
    "DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR",
    "FP4_E2M1_MAX",
    "FP8_E4M3_LUT",
    "FP8_E4M3_MAX",
    "MTP_SIDECAR_CANDIDATES",
    "MXFP8_GROUP_SIZE",
    "Mxfp8LayerSpec",
    "NVFP4_GROUP_SIZE",
    "Nvfp4ConversionRefusedError",
    "Nvfp4LayerSpec",
    "Nvfp4ModelOptLoader",
    "Nvfp4RepackedLayer",
    "PackedNvfp4",
    "dequantize_nvfp4",
    "e4m3_to_fp64",
    "is_nvfp4_modelopt_checkpoint",
    "open_nvfp4_modelopt",
    "pack_nvfp4",
    "quantize_fp8_e4m3",
    "refuse_nvfp4_to_affine_conversion",
    "repack_nvfp4_to_metal4",
]
