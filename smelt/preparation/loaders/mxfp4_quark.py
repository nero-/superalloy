"""Lossless native OCP ``MXFP4`` (``UE8M0`` g32) & ``CSF`` intake loader (pure NumPy).

Supports all three real-world OCP ``MXFP4`` checkpoint layouts with 0% precision loss:
1. **OpenAI ``gpt-oss`` native format:** ``*_blocks`` (``uint8[E, N, K/32, 16]``,
   ``[N, K/32, 16]``, ``[E, N, K/2]``, or ``[N, K/2]``) + ``*_scales``
   (``uint8[E, N, K/32]`` or ``[N, K/32]`` ``UE8M0``).
2. **AMD Quark / OCP ``MXFP4`` format:** ``*.weight`` (``uint8[N, K/2]`` or 3D MoE)
   + ``*.weight_scale`` (``uint8[N, K/32]`` or 3D ``UE8M0``).
3. **``local-inference-lab`` ``MXFP4+CSF`` format:** auto-detects
   ``weight_scale_encoding in ("csf_32x2_v1", "csf")`` or ``.csf32_bases`` / ``.csf_bases``
   keys, reconstructs bit-exact ``uint8[R, K/32]`` ``UE8M0`` scales via ``smelt.quant.csf``,
   and repacks into Metal 4's coupled 128-byte-aligned layout.

Hardware stride law (verified on Apple M5 Pro ``K = 2880`` ``GPT-OSS-20B``):
- ``S_elems = align_up(K, 256)`` (packed ``uint8[..., S_elems // 2]``),
- coupled ``UE8M0`` scale stride ``S_elems // 32`` bytes (e.g., ``K = 2880 -> S_elems = 3072``,
  ``packed_cols = 1536``, ``scale_stride = 96 B`` with zero-filled ``[1440..1536)`` and ``[90..96)``).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders.nvfp4_modelopt import is_nvfp4_modelopt_checkpoint
from smelt.preparation.loaders.quant_pack import (
    PackedMxfp4,
    dequantize_fp4_e2m1,
    dequantize_mxfp4,
    ue8m0_to_fp64,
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

MXFP4_GROUP_SIZE: int = 32
MXFP4_BLOCK_BYTES: int = 16  # 32 E2M1 nibbles packed at 2 elements/byte

MXFP4_VARIANT_GPT_OSS: str = "mxfp4_gpt_oss"
MXFP4_VARIANT_QUARK: str = "mxfp4_quark"
MXFP4_VARIANT_CSF: str = "mxfp4_csf"


@dataclass(frozen=True, slots=True)
class PackedMxfp4MoE:
    """Canonical Metal 4 3D MoE ``[E, N, K]`` OCP MXFP4 tensor with coupled ``UE8M0`` scale stride."""

    packed: np.ndarray  # uint8 [E, N, S_elems // 2]
    scales: np.ndarray  # uint8 [E, N, S_elems // 32] (UE8M0)
    num_experts: int
    n_rows: int
    k_logical: int
    s_elems: int
    scale_stride: int

    def dequantize_fp64(self) -> np.ndarray:
        """Exact FP64 dequantization of 3D MoE ``PackedMxfp4MoE`` with stride & zero-tail checks."""
        return dequantize_mxfp4_tensor(self)


def dequantize_mxfp4_tensor(packed: PackedMxfp4 | PackedMxfp4MoE) -> np.ndarray:
    """Exact FP64 dequantization for 2D ``PackedMxfp4`` or 3D ``PackedMxfp4MoE``."""
    if isinstance(packed, PackedMxfp4):
        return dequantize_mxfp4(packed)

    p = np.asarray(packed.packed, dtype=np.uint8)
    s = np.asarray(packed.scales, dtype=np.uint8)
    expected_s_elems = align_up(packed.k_logical, 256)
    expected_scale_stride = expected_s_elems // MXFP4_GROUP_SIZE

    if packed.k_logical <= 0 or packed.k_logical % MXFP4_GROUP_SIZE != 0:
        raise ValueError(
            f"MXFP4 k_logical ({packed.k_logical}) must be a positive multiple of {MXFP4_GROUP_SIZE}"
        )
    if packed.s_elems != expected_s_elems:
        raise ValueError(
            f"MXFP4 s_elems ({packed.s_elems}) != align_up(K={packed.k_logical}, 256)={expected_s_elems}"
        )
    if packed.scale_stride != expected_scale_stride:
        raise ValueError(
            f"MXFP4 scale_stride ({packed.scale_stride}) != S_elems // 32 ({expected_scale_stride})"
        )
    expected_p_shape = (packed.num_experts, packed.n_rows, expected_s_elems // 2)
    expected_s_shape = (packed.num_experts, packed.n_rows, expected_scale_stride)
    if p.shape != expected_p_shape:
        raise ValueError(f"MXFP4 MoE packed shape {p.shape} != expected {expected_p_shape}")
    if s.shape != expected_s_shape:
        raise ValueError(f"MXFP4 MoE scales shape {s.shape} != expected {expected_s_shape}")

    codes = unpack_nibbles_even_low(p)
    if packed.s_elems > packed.k_logical:
        if np.any(codes[:, :, packed.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in PackedMxfp4MoE tail [K..S_elems)")
        if np.any(s[:, :, packed.k_logical // MXFP4_GROUP_SIZE :] != 0):
            raise ValueError("Non-zero padding scale bytes found in PackedMxfp4MoE scale tail")

    vals = dequantize_fp4_e2m1(codes).reshape(
        packed.num_experts, packed.n_rows, expected_scale_stride, MXFP4_GROUP_SIZE
    )
    scale_f64 = ue8m0_to_fp64(s)[..., None]
    out = (vals * scale_f64).reshape(packed.num_experts, packed.n_rows, expected_s_elems)
    return np.ascontiguousarray(out[:, :, : packed.k_logical], dtype=np.float64)


def repack_mxfp4_to_metal4(
    blocks_u8: np.ndarray,
    scales_u8: np.ndarray,
    *,
    k_logical: int | None = None,
) -> PackedMxfp4 | PackedMxfp4MoE:
    """Losslessly repack 2D dense or 3D MoE OCP ``MXFP4`` weights & ``UE8M0`` scales to Metal 4.

    Accepted input layouts:
    - 2D dense flat: ``blocks_u8[N, K/2]``, ``scales_u8[N, K/32]``
    - 2D dense OpenAI block-32: ``blocks_u8[N, K/32, 16]``, ``scales_u8[N, K/32]``
    - 3D MoE flat: ``blocks_u8[E, N, K/2]``, ``scales_u8[E, N, K/32]``
    - 3D MoE OpenAI ``gpt-oss`` block-32: ``blocks_u8[E, N, K/32, 16]``, ``scales_u8[E, N, K/32]``

    Enforces ``S_elems = align_up(K, 256)`` and coupled ``UE8M0`` scale stride ``S_elems // 32`` B
    with zero-filled padding tails (exact ``K = 2880 -> S_elems = 3072, scale_stride = 96 B``).
    """
    b = np.asarray(blocks_u8)
    s = np.asarray(scales_u8)
    if b.dtype != np.uint8:
        raise CheckpointContractError(f"MXFP4 blocks must have dtype uint8, got {b.dtype}")
    if s.dtype != np.uint8:
        raise CheckpointContractError(f"MXFP4 UE8M0 scales must have dtype uint8, got {s.dtype}")
    if s.ndim not in (2, 3):
        raise CheckpointContractError(
            f"MXFP4 scales must be 2D [N, K/32] or 3D [E, N, K/32], got shape {s.shape}"
        )

    # Normalize block-32 [..., G, 16] layouts to contiguous flat [..., G * 16] = [..., K/2].
    if b.ndim == s.ndim + 1:
        if b.shape[-1] != MXFP4_BLOCK_BYTES:
            raise CheckpointContractError(
                f"MXFP4 block-32 layout expects last dim {MXFP4_BLOCK_BYTES}, got shape {b.shape}"
            )
        if b.shape[:-1] != s.shape:
            raise CheckpointContractError(
                f"MXFP4 block-32 shape {b.shape} incompatible with scales shape {s.shape}"
            )
        b_flat = np.ascontiguousarray(b).reshape(*s.shape[:-1], int(b.shape[-2]) * MXFP4_BLOCK_BYTES)
    elif b.ndim == s.ndim:
        if b.shape[:-1] != s.shape[:-1]:
            raise CheckpointContractError(
                f"MXFP4 weight leading shape {b.shape[:-1]} != scales leading shape {s.shape[:-1]}"
            )
        b_flat = b
    else:
        raise CheckpointContractError(
            f"Incompatible MXFP4 dimensions: blocks={b.shape} ({b.ndim}D), scales={s.shape} ({s.ndim}D)"
        )

    lead_shape = s.shape[:-1]
    if any(d <= 0 for d in lead_shape):
        raise CheckpointContractError(f"MXFP4 leading dimensions must be positive, got {lead_shape}")

    src_packed_cols = int(b_flat.shape[-1])
    src_scale_cols = int(s.shape[-1])
    src_k = src_packed_cols * 2
    if src_k <= 0 or src_k % MXFP4_GROUP_SIZE != 0:
        raise CheckpointContractError(
            f"MXFP4 packed width {src_packed_cols} implies K={src_k}, not a positive multiple of 32"
        )
    if src_scale_cols != src_k // MXFP4_GROUP_SIZE:
        raise CheckpointContractError(
            f"MXFP4 scale cols ({src_scale_cols}) != packed K // 32 ({src_k // MXFP4_GROUP_SIZE})"
        )

    resolved_k = src_k if k_logical is None else int(k_logical)
    if resolved_k <= 0 or resolved_k % MXFP4_GROUP_SIZE != 0:
        raise CheckpointContractError(
            f"MXFP4 k_logical ({resolved_k}) must be a positive multiple of {MXFP4_GROUP_SIZE}"
        )

    s_elems = align_up(resolved_k, 256)
    scale_stride = s_elems // MXFP4_GROUP_SIZE
    logical_packed_cols = resolved_k // 2
    logical_scale_cols = resolved_k // MXFP4_GROUP_SIZE

    if src_k == resolved_k:
        pass
    elif src_k == s_elems:
        # Source is already padded to S_elems: fail closed if padding tail is non-zero.
        if s_elems > resolved_k:
            if np.any(b_flat[..., logical_packed_cols:] != 0):
                raise CheckpointContractError(
                    "Pre-padded MXFP4 blocks contain non-zero bytes in padding tail"
                )
            if np.any(s[..., logical_scale_cols:] != 0):
                raise CheckpointContractError(
                    "Pre-padded MXFP4 scales contain non-zero bytes in padding tail"
                )
    else:
        raise CheckpointContractError(
            f"MXFP4 source K={src_k} disagrees with k_logical={resolved_k} (aligned S_elems={s_elems})"
        )

    out_packed = np.zeros((*lead_shape, s_elems // 2), dtype=np.uint8)
    out_scales = np.zeros((*lead_shape, scale_stride), dtype=np.uint8)
    out_packed[..., :logical_packed_cols] = b_flat[..., :logical_packed_cols]
    out_scales[..., :logical_scale_cols] = s[..., :logical_scale_cols]

    if len(lead_shape) == 1:
        return PackedMxfp4(
            packed=out_packed,
            scales=out_scales,
            n_rows=int(lead_shape[0]),
            k_logical=resolved_k,
            s_elems=s_elems,
            scale_stride=scale_stride,
        )
    return PackedMxfp4MoE(
        packed=out_packed,
        scales=out_scales,
        num_experts=int(lead_shape[0]),
        n_rows=int(lead_shape[1]),
        k_logical=resolved_k,
        s_elems=s_elems,
        scale_stride=scale_stride,
    )


# ---------------------------------------------------------------------------
# Auto-detection & MXFP4 (+ CSF) checkpoint loader
# ---------------------------------------------------------------------------


def _extract_quant_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if not config:
        return {}
    for key in ("quantization_config", "quantization"):
        val = config.get(key)
        if isinstance(val, Mapping):
            return dict(val)
    return {}


def _is_quark_mxfp4_config(qcfg: Mapping[str, Any]) -> bool:
    method = str(qcfg.get("quant_method", "")).strip().lower()
    if method == "quark":
        # Inspect nested global_quant_config / weight spec if present.
        gqc = qcfg.get("global_quant_config")
        if isinstance(gqc, Mapping):
            wcfg = gqc.get("weight")
            if isinstance(wcfg, Mapping):
                dtype = str(wcfg.get("dtype", "")).lower()
                scale_fmt = str(wcfg.get("scale_format", "")).lower()
                if "fp4" in dtype or scale_fmt in ("e8m0", "ue8m0"):
                    return True
        return True
    if method == "mxfp4":
        return True
    scale_fmt = str(qcfg.get("scale_format", "")).strip().lower()
    if scale_fmt in ("e8m0", "ue8m0"):
        return True
    mode = str(qcfg.get("mode", "")).strip().lower()
    if mode == "mxfp4":
        return True
    return False


def detect_mxfp4_checkpoint_variant(
    config: Mapping[str, Any] | None = None,
    tensor_names: Iterable[str] = (),
    tensor_metas: Mapping[str, LoadedTensorMeta] | None = None,
) -> str | None:
    """Detect OCP ``MXFP4`` variant: ``'mxfp4_csf'``, ``'mxfp4_gpt_oss'``, ``'mxfp4_quark'``, or ``None``."""
    names = tuple(tensor_names)
    if is_nvfp4_modelopt_checkpoint(config, names):
        return None

    csf_enc = detect_csf_encoding(config, names)
    if csf_enc is not None:
        return MXFP4_VARIANT_CSF

    name_set = set(names)
    # 1. OpenAI gpt-oss native (*_blocks + *_scales)
    for name in names:
        if name.endswith("_blocks"):
            scale_key = f"{name[:-len('_blocks')]}_scales"
            if scale_key in name_set:
                if tensor_metas is None or (
                    tensor_metas[name].dtype == "U8" and tensor_metas[scale_key].dtype == "U8"
                ):
                    return MXFP4_VARIANT_GPT_OSS

    # 2. AMD Quark / OCP MXFP4 (*.weight + *.weight_scale, or explicit mxfp4/quark config)
    qcfg = _extract_quant_config(config)
    for name in names:
        if name.endswith(".weight_scale"):
            w_key = f"{name[:-len('.weight_scale')]}.weight"
            if w_key in name_set:
                if tensor_metas is None or (
                    tensor_metas[w_key].dtype == "U8" and tensor_metas[name].dtype == "U8"
                ):
                    return MXFP4_VARIANT_QUARK

    if _is_quark_mxfp4_config(qcfg):
        # If config says mxfp4 and there are _blocks tensors without pair check fallback
        if any(n.endswith("_blocks") for n in names):
            return MXFP4_VARIANT_GPT_OSS
        return MXFP4_VARIANT_QUARK

    return None


@dataclass(frozen=True, slots=True)
class Mxfp4LayerSpec:
    """Validated per-layer OCP ``MXFP4`` tensor mapping (Quark, ``gpt-oss``, or ``CSF``)."""

    prefix: str
    weight_name: str
    scale_name: str | None  # None when CSF-encoded
    layout_kind: str  # "gpt_oss", "quark", or "csf"
    n_rows: int
    k_logical: int
    num_experts: int | None = None
    csf_encoding: str | None = None
    csf_prefix: str | None = None


@dataclass(frozen=True, slots=True)
class Mxfp4RepackedLayer:
    """Result of losslessly repacking one OCP ``MXFP4`` layer into Metal 4 layout."""

    prefix: str
    target_format: str  # "mxfp4"
    packed: PackedMxfp4 | PackedMxfp4MoE
    source_variant: str
    csf_reconstructed: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def dequantize_fp64(self) -> np.ndarray:
        return dequantize_mxfp4_tensor(self.packed)


def _csf_component_names(csf_prefix: str, encoding: str, tensor_set: set[str]) -> list[str]:
    if encoding == CSF_ENCODING_32X2_V1:
        return [
            f"{csf_prefix}.csf32_bases",
            f"{csf_prefix}.csf32_codes",
            f"{csf_prefix}.csf32_page_bases",
            f"{csf_prefix}.csf32_offsets",
            f"{csf_prefix}.csf32_exceptions",
        ]
    return [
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


def _infer_weight_dims_mxfp4(meta: LoadedTensorMeta, *, scale_ndim: int | None = None) -> tuple[int | None, int, int]:
    """Return ``(num_experts, n_rows, k_logical)`` for a U8 MXFP4 weight/blocks tensor."""
    shape = meta.shape
    if len(shape) == 4:
        if shape[-1] != MXFP4_BLOCK_BYTES:
            raise CheckpointContractError(
                f"4D MXFP4 weight {meta.name!r} must have last dim 16, got shape {shape}"
            )
        return int(shape[0]), int(shape[1]), int(shape[2]) * MXFP4_GROUP_SIZE
    if len(shape) == 3:
        # Disambiguate [N, K/32, 16] (2D dense block-32) vs [E, N, K/2] (3D MoE flat)
        if scale_ndim == 2 or (scale_ndim is None and meta.name.endswith("_blocks") and shape[-1] == MXFP4_BLOCK_BYTES):
            if shape[-1] != MXFP4_BLOCK_BYTES:
                raise CheckpointContractError(
                    f"3D block-32 MXFP4 weight {meta.name!r} must have last dim 16, got shape {shape}"
                )
            return None, int(shape[0]), int(shape[1]) * MXFP4_GROUP_SIZE
        return int(shape[0]), int(shape[1]), int(shape[2]) * 2
    if len(shape) == 2:
        return None, int(shape[0]), int(shape[1]) * 2
    raise CheckpointContractError(
        f"Unsupported MXFP4 weight rank for {meta.name!r}: shape={shape}"
    )


class Mxfp4CheckpointLoader:
    """Strict, lossless pure-NumPy loader for OpenAI ``gpt-oss``, AMD Quark, and ``MXFP4+CSF`` checkpoints."""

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
            metas = {m.name: m for m in self._hf.iter_tensor_meta()}
            variant = detect_mxfp4_checkpoint_variant(self.config, metas.keys(), metas)
            if variant is None:
                raise CheckpointContractError(
                    f"{self.root}: checkpoint is not recognized as OCP MXFP4 (gpt-oss / Quark / CSF)"
                )
            self.variant: str = variant
            self.csf_encoding: str | None = detect_csf_encoding(self.config, metas.keys())
            self._layers: dict[str, Mxfp4LayerSpec] = {}
            self._unquantized_tensors: list[str] = []
            self._discover_and_validate_layers(metas)
        except Exception:
            self._hf.close()
            raise

    def _discover_and_validate_layers(self, metas: dict[str, LoadedTensorMeta]) -> None:
        all_names = self._hf.tensor_names()
        tensor_set = set(all_names)
        consumed: set[str] = set()

        # Pass 1: OpenAI gpt-oss native (*_blocks + *_scales)
        for name in all_names:
            if not name.endswith("_blocks"):
                continue
            prefix = name[: -len("_blocks")]
            scale_key = f"{prefix}_scales"
            w_meta = metas[name]
            if w_meta.dtype != "U8":
                raise CheckpointContractError(
                    f"MXFP4 blocks tensor {name!r} must have dtype 'U8', got {w_meta.dtype!r}"
                )
            if scale_key in tensor_set:
                s_meta = metas[scale_key]
                if s_meta.dtype != "U8":
                    raise CheckpointContractError(
                        f"MXFP4 scale tensor {scale_key!r} must have dtype 'U8', got {s_meta.dtype!r}"
                    )
                num_experts, n_rows, k_logical = _infer_weight_dims_mxfp4(
                    w_meta, scale_ndim=len(s_meta.shape)
                )
                expected_s_shape = (
                    (num_experts, n_rows, k_logical // MXFP4_GROUP_SIZE)
                    if num_experts is not None
                    else (n_rows, k_logical // MXFP4_GROUP_SIZE)
                )
                if s_meta.shape != expected_s_shape:
                    raise CheckpointContractError(
                        f"MXFP4 scale {scale_key!r} shape {s_meta.shape} != expected {expected_s_shape}"
                    )
                self._layers[prefix] = Mxfp4LayerSpec(
                    prefix=prefix,
                    weight_name=name,
                    scale_name=scale_key,
                    layout_kind="gpt_oss",
                    n_rows=n_rows,
                    k_logical=k_logical,
                    num_experts=num_experts,
                )
                consumed.update((name, scale_key))
            else:
                # Check CSF scales attached to *_blocks
                csf_enc, csf_prefix = self._locate_csf_for_prefix(prefix, tensor_set, is_blocks=True)
                if csf_enc is None or csf_prefix is None:
                    raise CheckpointContractError(
                        f"MXFP4 blocks tensor {name!r} has neither {scale_key!r} nor CSF scale tensors"
                    )
                num_experts, n_rows, k_logical = _infer_weight_dims_mxfp4(w_meta)
                self._layers[prefix] = Mxfp4LayerSpec(
                    prefix=prefix,
                    weight_name=name,
                    scale_name=None,
                    layout_kind="csf",
                    n_rows=n_rows,
                    k_logical=k_logical,
                    num_experts=num_experts,
                    csf_encoding=csf_enc,
                    csf_prefix=csf_prefix,
                )
                consumed.add(name)
                consumed.update(_csf_component_names(csf_prefix, csf_enc, tensor_set))

        # Pass 2: AMD Quark / OCP MXFP4 (*.weight + *.weight_scale / *.scales)
        for name in all_names:
            if name in consumed:
                continue
            if name.endswith(".weight_scale"):
                prefix = name[: -len(".weight_scale")]
                w_key = f"{prefix}.weight"
            elif name.endswith(".scales") and self.variant == MXFP4_VARIANT_QUARK:
                prefix = name[: -len(".scales")]
                w_key = f"{prefix}.weight"
            else:
                continue

            if w_key not in tensor_set or w_key in consumed:
                raise CheckpointContractError(
                    f"MXFP4 scale tensor {name!r} has no matching weight tensor {w_key!r}"
                )
            w_meta = metas[w_key]
            s_meta = metas[name]
            if w_meta.dtype != "U8":
                raise CheckpointContractError(
                    f"MXFP4 weight {w_key!r} must have dtype 'U8', got {w_meta.dtype!r}"
                )
            if s_meta.dtype != "U8":
                raise CheckpointContractError(
                    f"MXFP4 UE8M0 scale {name!r} must have dtype 'U8', got {s_meta.dtype!r}"
                )
            num_experts, n_rows, k_logical = _infer_weight_dims_mxfp4(
                w_meta, scale_ndim=len(s_meta.shape)
            )
            expected_s_shape = (
                (num_experts, n_rows, k_logical // MXFP4_GROUP_SIZE)
                if num_experts is not None
                else (n_rows, k_logical // MXFP4_GROUP_SIZE)
            )
            if s_meta.shape != expected_s_shape:
                raise CheckpointContractError(
                    f"MXFP4 scale {name!r} shape {s_meta.shape} != expected {expected_s_shape}"
                )
            self._layers[prefix] = Mxfp4LayerSpec(
                prefix=prefix,
                weight_name=w_key,
                scale_name=name,
                layout_kind="quark",
                n_rows=n_rows,
                k_logical=k_logical,
                num_experts=num_experts,
            )
            consumed.update((w_key, name))

        # Pass 3: local-inference-lab MXFP4+CSF (*.weight + CSF scales)
        for name in all_names:
            if name in consumed:
                continue
            if name.endswith(".csf32_bases"):
                csf_enc = CSF_ENCODING_32X2_V1
                csf_prefix = name[: -len(".csf32_bases")]
            elif name.endswith(".csf_bases"):
                csf_enc = CSF_ENCODING_SLAB
                csf_prefix = name[: -len(".csf_bases")]
            else:
                continue

            prefix = self._strip_scale_suffix(csf_prefix)
            w_key = f"{prefix}.weight"
            if w_key not in tensor_set:
                raise CheckpointContractError(
                    f"MXFP4+CSF scale tensor {name!r} has no matching weight tensor {w_key!r}"
                )
            w_meta = metas[w_key]
            if w_meta.dtype != "U8":
                raise CheckpointContractError(
                    f"MXFP4+CSF weight {w_key!r} must have dtype 'U8', got {w_meta.dtype!r}"
                )
            num_experts, n_rows, k_logical = _infer_weight_dims_mxfp4(w_meta)
            bases_meta = metas[name]
            expected_rows = (num_experts * n_rows) if num_experts is not None else n_rows
            if bases_meta.shape != (expected_rows,):
                raise CheckpointContractError(
                    f"MXFP4+CSF bases {name!r} shape {bases_meta.shape} != expected ({expected_rows},)"
                )
            self._layers[prefix] = Mxfp4LayerSpec(
                prefix=prefix,
                weight_name=w_key,
                scale_name=None,
                layout_kind="csf",
                n_rows=n_rows,
                k_logical=k_logical,
                num_experts=num_experts,
                csf_encoding=csf_enc,
                csf_prefix=csf_prefix,
            )
            consumed.add(w_key)
            consumed.update(_csf_component_names(csf_prefix, csf_enc, tensor_set))

        if not self._layers:
            raise CheckpointContractError(
                f"{self.root}: MXFP4 checkpoint contains zero MXFP4 weight+scale layers"
            )

        for name in all_names:
            if name not in consumed:
                self._unquantized_tensors.append(name)

    @staticmethod
    def _strip_scale_suffix(csf_prefix: str) -> str:
        for suffix in (".weight_scale", ".scales", ".scale", "_scales"):
            if csf_prefix.endswith(suffix):
                return csf_prefix[: -len(suffix)]
        return csf_prefix

    def _locate_csf_for_prefix(
        self,
        prefix: str,
        tensor_set: set[str],
        *,
        is_blocks: bool = False,
    ) -> tuple[str | None, str | None]:
        candidates = (
            (f"{prefix}_scales", f"{prefix}.scales", f"{prefix}.scale", prefix)
            if is_blocks
            else (f"{prefix}.weight_scale", f"{prefix}.scales", f"{prefix}.scale", prefix)
        )
        if self.csf_encoding in (None, CSF_ENCODING_32X2_V1):
            for cand in candidates:
                if f"{cand}.csf32_bases" in tensor_set:
                    return CSF_ENCODING_32X2_V1, cand
        if self.csf_encoding in (None, CSF_ENCODING_SLAB):
            for cand in candidates:
                if f"{cand}.csf_bases" in tensor_set:
                    return CSF_ENCODING_SLAB, cand
        return None, None

    def close(self) -> None:
        self._hf.close()

    def __enter__(self) -> Mxfp4CheckpointLoader:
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

    def layer_spec(self, prefix: str) -> Mxfp4LayerSpec:
        if prefix not in self._layers:
            raise KeyError(f"MXFP4 layer {prefix!r} not found in {self.root}")
        return self._layers[prefix]

    def get_unquantized_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        return self._hf.get_tensor(name, as_float32=as_float32)

    def _load_layer_scales(self, spec: Mxfp4LayerSpec) -> tuple[np.ndarray, bool]:
        if spec.scale_name is not None:
            return self._hf.get_tensor(spec.scale_name, as_float32=False), False

        assert spec.csf_encoding is not None and spec.csf_prefix is not None
        tensor_set = set(self._hf.tensor_names())
        comp_keys = _csf_component_names(spec.csf_prefix, spec.csf_encoding, tensor_set)
        csf_tensors = {k: self._hf.get_tensor(k, as_float32=False) for k in comp_keys}

        total_rows = (
            spec.num_experts * spec.n_rows if spec.num_experts is not None else spec.n_rows
        )
        scale_cols = spec.k_logical // MXFP4_GROUP_SIZE
        scales_2d = reconstruct_csf_scale_from_tensors(
            spec.csf_prefix,
            csf_tensors,
            rows=total_rows,
            cols=scale_cols,
            encoding=spec.csf_encoding,
            offset_bits=1,
        )
        if spec.num_experts is not None:
            return scales_2d.reshape(spec.num_experts, spec.n_rows, scale_cols), True
        return scales_2d, True

    def repack_layer(self, prefix: str) -> Mxfp4RepackedLayer:
        """Lazily load and losslessly repack one OCP ``MXFP4`` layer to Metal 4 layout."""
        spec = self.layer_spec(prefix)
        blocks_u8 = self._hf.get_tensor(spec.weight_name, as_float32=False)
        scales_u8, csf_used = self._load_layer_scales(spec)
        packed = repack_mxfp4_to_metal4(blocks_u8, scales_u8, k_logical=spec.k_logical)
        return Mxfp4RepackedLayer(
            prefix=prefix,
            target_format="mxfp4",
            packed=packed,
            source_variant=self.variant,
            csf_reconstructed=csf_used,
            metadata={
                "lossless": True,
                "layout_kind": spec.layout_kind,
                "group_size": MXFP4_GROUP_SIZE,
                "s_elems": packed.s_elems,
                "scale_stride": packed.scale_stride,
                "csf_encoding": spec.csf_encoding,
            },
        )

    def iter_repacked_layers(self) -> Iterator[Mxfp4RepackedLayer]:
        """Lazily repack and yield every OCP ``MXFP4`` layer one at a time."""
        for prefix in self.quantized_layer_names():
            yield self.repack_layer(prefix)


def open_mxfp4_checkpoint(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> Mxfp4CheckpointLoader:
    """Open an OpenAI ``gpt-oss``, AMD Quark, or ``local-inference-lab`` ``MXFP4+CSF`` checkpoint."""
    return Mxfp4CheckpointLoader(path, max_header_bytes=max_header_bytes)


__all__ = [
    "MXFP4_BLOCK_BYTES",
    "MXFP4_GROUP_SIZE",
    "MXFP4_VARIANT_CSF",
    "MXFP4_VARIANT_GPT_OSS",
    "MXFP4_VARIANT_QUARK",
    "Mxfp4CheckpointLoader",
    "Mxfp4LayerSpec",
    "Mxfp4RepackedLayer",
    "PackedMxfp4MoE",
    "dequantize_mxfp4_tensor",
    "detect_mxfp4_checkpoint_variant",
    "open_mxfp4_checkpoint",
    "repack_mxfp4_to_metal4",
]
