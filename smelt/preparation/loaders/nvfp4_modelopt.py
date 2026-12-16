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
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.quant.csf import (
    CSF_ENCODING_32X2_V1,
    CSF_ENCODING_SLAB,
    detect_csf_encoding,
    reconstruct_csf_scale_from_tensors,
)

NVFP4_GROUP_SIZE: int = 16
FP8_E4M3_MAX: float = 448.0
FP4_E2M1_MAX: float = 6.0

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
    """

    packed: np.ndarray  # uint8 [N, S_elems // 2] or [E, N, S_elems // 2]
    scales: np.ndarray  # uint8 [N, S_elems // 16] or [E, N, S_elems // 16] (FP8 E4M3FN)
    global_scale: float
    n_rows: int
    k_logical: int
    s_elems: int
    num_experts: int | None = None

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
    out = (vals * scale_f64[..., None] * float(packed_nvfp4.global_scale)).reshape(
        *expected_lead, expected_s_elems
    )
    return np.ascontiguousarray(out[..., : packed_nvfp4.k_logical], dtype=np.float64)


def repack_nvfp4_to_metal4(
    packed_u8: np.ndarray,
    scales_u8: np.ndarray,
    global_scale: float,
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
    if not math.isfinite(float(global_scale)):
        raise CheckpointContractError(f"NVFP4 global_scale must be finite, got {global_scale}")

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
        global_scale=float(global_scale),
        n_rows=n_rows,
        k_logical=resolved_k,
        s_elems=s_elems,
        num_experts=num_experts,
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

    # Mixed-precision ModelOpt (e.g. local-inference-lab/Qwen4-35B-A3B-NVFP4) or tensor heuristic
    names = tuple(tensor_names)
    has_scale_2 = any(
        n.endswith(".weight_scale_2") or n.endswith(".weight_global_scale") for n in names
    )
    if has_scale_2:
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
    """Validated per-layer ModelOpt / ``compressed-tensors`` ``NVFP4`` tensor mapping."""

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
            self._discover_and_validate_layers()
        except Exception:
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
        for name in all_names:
            if name.endswith(".weight_scale_2"):
                prefix = name[: -len(".weight_scale_2")]
                is_reciprocal = False
            elif name.endswith(".weight_global_scale"):
                prefix = name[: -len(".weight_global_scale")]
                if f"{prefix}.weight_scale_2" in tensor_set:
                    # Prefer explicit weight_scale_2 if both keys exist.
                    continue
                is_reciprocal = True
            else:
                continue

            w_name = f"{prefix}.weight"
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
            n_rows = int(w_meta.shape[-2])
            k_logical = int(w_meta.shape[-1]) * 2
            if k_logical <= 0 or k_logical % NVFP4_GROUP_SIZE != 0:
                raise CheckpointContractError(
                    f"NVFP4 weight {w_name!r} implies K={k_logical}, not divisible by 16"
                )
            gs_meta = self._hf.tensor_meta(name)
            if gs_meta.dtype not in ("F32", "F16", "BF16", "F64") or math.prod(gs_meta.shape) != 1:
                raise CheckpointContractError(
                    f"NVFP4 global scale {name!r} must be a floating scalar, got "
                    f"{gs_meta.dtype}{list(gs_meta.shape)}"
                )

            scale_name: str | None = f"{prefix}.weight_scale"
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
                        f"NVFP4 layer {prefix!r} is missing both {prefix}.weight_scale and CSF scale tensors"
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
            )
            consumed.update((w_name, name))
            # Also mark optional input_scale / weight_global_scale companions if present.
            for companion in (f"{prefix}.input_scale", f"{prefix}.weight_global_scale"):
                if companion in tensor_set and companion not in consumed:
                    consumed.add(companion)

        if not self._layers:
            raise CheckpointContractError(
                f"{self.root}: NVFP4 checkpoint declared in config.json but contains zero NVFP4 layers"
            )

        for name in all_names:
            if name not in consumed:
                self._unquantized_tensors.append(name)

    def close(self) -> None:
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
        gs_raw = float(self._hf.get_tensor_f32(spec.global_scale_name).reshape(()))
        if spec.global_scale_is_reciprocal:
            global_scale = (1.0 / gs_raw) if gs_raw != 0.0 else 0.0
        else:
            global_scale = gs_raw

        packed = repack_nvfp4_to_metal4(
            w_u8,
            scales_u8,
            global_scale,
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
    "FP4_E2M1_MAX",
    "FP8_E4M3_LUT",
    "FP8_E4M3_MAX",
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
