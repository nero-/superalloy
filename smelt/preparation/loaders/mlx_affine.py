"""Strict, lossless ``mlx-community`` affine checkpoint loader (zero ``mlx`` dependency).

Parses ``mlx-community`` affine ``.safetensors`` checkpoints directly via pure Python/NumPy:
- Detects MLX affine metadata from ``config.json`` (``quantization`` / ``quantization_config``).
- Refutes declared ``(bits, group_size)`` against actual tensor shapes in exact integer math:
  ``bits * group_size == 32 * w_cols / scales_cols`` (fail closed on mismatch or ``.g_idx``).
- Lossless algebraic repacks:
  - ``bits == 4``, ``group_size in (32, 64, 128)``: unpacks little-endian ``uint32`` words
    (8 nibbles/word), flips ``q_s = q ^ 0x8``, applies exact ``B' = B + 8 * S``, splits
    ``g128 -> 2x g64`` losslessly (preserving ``g64`` / ``g32``), pads ``S_elems = align_up(K, 256)``
    into canonical ``PackedQa8`` (FP64 dequant error ``< 1e-14`` vs ``S * q + B``).
  - ``bits == 8``, ``group_size in (32, 64, 128)``: lossless unpack to signed ``PackedBlockInt8``
    (``q_s8 = q_u8 - 128``, ``B' = B + 128 * S``, ``B_stride = align_up(K, 128)``) with optional
    clean ``W8A8`` promotion metadata.
  - ``bits in (5, 6)``: fails closed by default; with explicit
    ``promote_unsupported_bits_to_int8=True``, dequantizes to FP32 and packs cleanly to
    ``PackedW8A8`` with explicit promotion metadata.
  - ``bits in (2, 3)`` or unknown ``mode``: fails closed with actionable ``ValueError``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.loaders.quant_pack import (
    PackedBlockInt8,
    PackedQa8,
    PackedW8A8,
    dequantize_block_int8,
    dequantize_qa8_signed,
    dequantize_w8a8_int8,
    pack_block_int8,
    pack_qa8_from_signed_nibbles,
    pack_w8a8_int8,
    split_qa8_g128_to_g64,
    unsigned_to_signed_qa8,
)
from smelt.preparation.loaders.safetensors_hf import (
    HFSafetensorsLoader,
    LoadedTensorMeta,
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
)
from smelt.preparation.persistent import CheckpointContractError, validate_quant_contract_shapes

MLX_SUPPORTED_GROUP_SIZES: frozenset[int] = frozenset({32, 64, 128})
MLX_LOSSLESS_BITS: frozenset[int] = frozenset({4, 8})
MLX_PROMOTABLE_BITS: frozenset[int] = frozenset({5, 6})


class UnsupportedMlxQuantError(ValueError):
    """Raised when an MLX checkpoint uses an unsupported mode, bit-width, or group size."""


@dataclass(frozen=True, slots=True)
class MlxQuantLayerSpec:
    """Validated per-layer MLX affine quantization contract."""

    prefix: str
    weight_name: str
    scales_name: str
    biases_name: str
    bits: int
    group_size: int
    out_features: int
    in_features: int


@dataclass(frozen=True, slots=True)
class MlxRepackedLayer:
    """Result of repacking one quantized MLX affine layer into canonical ``superalloy`` storage."""

    prefix: str
    target_format: str  # "qa8", "block_int8", or "w8a8_int8"
    packed: PackedQa8 | PackedBlockInt8 | PackedW8A8
    source_bits: int
    source_group_size: int
    promoted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def dequantize_fp64(self) -> np.ndarray:
        """Dequantize the repacked layer back to FP64 ``[N, K]``."""
        if isinstance(self.packed, PackedQa8):
            return dequantize_qa8_signed(self.packed)
        if isinstance(self.packed, PackedBlockInt8):
            return dequantize_block_int8(self.packed)
        return dequantize_w8a8_int8(self.packed)


def unpack_mlx_u32_bits(packed_u32: np.ndarray, *, bits: int) -> np.ndarray:
    """Unpack little-endian MLX ``uint32`` packed weights ``[N, w_cols]`` to ``uint8[N, K]``."""
    w = np.asarray(packed_u32, dtype=np.uint32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D MLX packed uint32 tensor, got shape {w.shape}")
    if bits not in (4, 5, 6, 8):
        raise UnsupportedMlxQuantError(f"Unsupported MLX bit-width for unpacking: {bits}")

    n_rows, w_cols = w.shape
    total_bits = 32 * w_cols
    if total_bits % bits != 0:
        raise CheckpointContractError(
            f"MLX packed uint32 width {w_cols} ({total_bits} bits) not divisible by bits={bits}"
        )
    k_cols = total_bits // bits

    if bits == 4:
        out = np.empty((n_rows, w_cols, 8), dtype=np.uint8)
        for i in range(8):
            out[:, :, i] = ((w >> np.uint32(4 * i)) & np.uint32(0x0F)).astype(np.uint8)
        return out.reshape(n_rows, k_cols)

    if bits == 8:
        out = np.empty((n_rows, w_cols, 4), dtype=np.uint8)
        for i in range(4):
            out[:, :, i] = ((w >> np.uint32(8 * i)) & np.uint32(0xFF)).astype(np.uint8)
        return out.reshape(n_rows, k_cols)

    # Exact little-endian LSB-first bitstream unpack for 5-bit and 6-bit MLX weights.
    g = math.gcd(32, bits)
    period_words = bits // g
    period_elems = (32 * period_words) // bits
    if w_cols % period_words != 0:
        raise CheckpointContractError(
            f"MLX {bits}-bit packed width {w_cols} must be a multiple of {period_words} uint32 words"
        )
    n_periods = w_cols // period_words
    w_blocks = w.reshape(n_rows, n_periods, period_words)
    out = np.empty((n_rows, n_periods, period_elems), dtype=np.uint8)
    mask = np.uint32((1 << bits) - 1)
    for idx in range(period_elems):
        bit_pos = idx * bits
        word_idx = bit_pos // 32
        bit_off = bit_pos % 32
        if bit_off + bits <= 32:
            vals = (w_blocks[:, :, word_idx] >> np.uint32(bit_off)) & mask
        else:
            lo = w_blocks[:, :, word_idx] >> np.uint32(bit_off)
            hi = w_blocks[:, :, word_idx + 1] << np.uint32(32 - bit_off)
            vals = (lo | hi) & mask
        out[:, :, idx] = vals.astype(np.uint8)
    return out.reshape(n_rows, k_cols)


def dequantize_mlx_affine_reference_fp64(
    packed_u32: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    bits: int,
    group_size: int,
) -> np.ndarray:
    """Reference FP64 dequantization of MLX affine tensors (``w = S * q + B``)."""
    q_u = unpack_mlx_u32_bits(packed_u32, bits=bits)
    n_rows, k_cols = q_u.shape
    s = np.asarray(scales, dtype=np.float64)
    b = np.asarray(biases, dtype=np.float64)
    if k_cols % group_size != 0:
        raise CheckpointContractError(f"K ({k_cols}) not divisible by group_size ({group_size})")
    expected_groups = k_cols // group_size
    if s.shape != (n_rows, expected_groups) or b.shape != (n_rows, expected_groups):
        raise CheckpointContractError(
            f"MLX scales {s.shape} / biases {b.shape} != expected {(n_rows, expected_groups)}"
        )
    q_blocks = q_u.reshape(n_rows, expected_groups, group_size).astype(np.float64)
    return (q_blocks * s[..., None] + b[..., None]).reshape(n_rows, k_cols)


def extract_mlx_quant_config(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """Extract MLX quantization mapping from ``config.json`` if present."""
    for key in ("quantization", "quantization_config"):
        val = config.get(key)
        if isinstance(val, Mapping):
            return dict(val)
    return None


def is_mlx_affine_config(config: Mapping[str, Any]) -> bool:
    """Return True if ``config.json`` declares an ``mlx-community`` affine checkpoint."""
    qcfg = extract_mlx_quant_config(config)
    if qcfg is None:
        return False
    mode = qcfg.get("mode")
    if mode is not None:
        return str(mode).lower() == "affine"
    # Classic mlx-lm checkpoints omit `mode` and provide `bits` + `group_size` without `quant_method`.
    if "quant_method" in qcfg:
        return False
    return "bits" in qcfg and "group_size" in qcfg


def _resolve_layer_quant_params(
    qcfg: Mapping[str, Any],
    prefix: str,
) -> tuple[int, int]:
    """Resolve ``(bits, group_size)`` for ``prefix`` honoring per-layer MLX overrides."""
    default_bits = qcfg.get("bits")
    default_group = qcfg.get("group_size")

    layer_override = qcfg.get(prefix)
    if isinstance(layer_override, Mapping):
        bits_raw = layer_override.get("bits", default_bits)
        group_raw = layer_override.get("group_size", default_group)
    else:
        bits_raw = default_bits
        group_raw = default_group

    if bits_raw is None or group_raw is None:
        raise CheckpointContractError(
            f"MLX affine config missing bits/group_size for quantized layer {prefix!r}"
        )
    return int(bits_raw), int(group_raw)


def _validate_mlx_bits_and_group(
    *,
    bits: int,
    group_size: int,
    prefix: str,
    promote_unsupported_bits_to_int8: bool,
) -> None:
    if group_size not in MLX_SUPPORTED_GROUP_SIZES:
        raise UnsupportedMlxQuantError(
            f"Layer {prefix!r}: unsupported MLX affine group_size={group_size} "
            f"(supported: {sorted(MLX_SUPPORTED_GROUP_SIZES)})"
        )
    if bits in MLX_LOSSLESS_BITS:
        return
    if bits in MLX_PROMOTABLE_BITS:
        if promote_unsupported_bits_to_int8:
            return
        raise UnsupportedMlxQuantError(
            f"Layer {prefix!r}: MLX {bits}-bit affine quantization is not natively supported on "
            f"Metal 4 QA8/PQA8 kernels. Refusing by default; pass "
            f"promote_unsupported_bits_to_int8=True to explicitly dequantize and promote to W8A8 INT8."
        )
    raise UnsupportedMlxQuantError(
        f"Layer {prefix!r}: unsupported MLX affine bit-width bits={bits}. "
        f"Only 4-bit and 8-bit lossless intake (plus opt-in 5/6-bit W8A8 promotion) are supported."
    )


class MlxAffineLoader:
    """Strict, lossless intake loader for ``mlx-community`` affine ``.safetensors`` checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        promote_unsupported_bits_to_int8: bool = False,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        self.promote_unsupported_bits_to_int8 = promote_unsupported_bits_to_int8
        self._hf = HFSafetensorsLoader(checkpoint_path, max_header_bytes=max_header_bytes)
        try:
            self.root = self._hf.root
            self.config = self._hf.config
            self.metadata = self._hf.metadata
            self.auxiliary_files = self._hf.auxiliary_files

            qcfg = extract_mlx_quant_config(self.config)
            if qcfg is None:
                raise CheckpointContractError(
                    f"{self.root}: missing 'quantization' / 'quantization_config' in config.json"
                )
            mode = qcfg.get("mode", "affine")
            if str(mode).lower() != "affine":
                raise UnsupportedMlxQuantError(
                    f"{self.root}: expected MLX quantization mode='affine', got mode={mode!r}"
                )
            self.quant_config: dict[str, Any] = dict(qcfg)
            self.default_bits: int | None = (
                int(qcfg["bits"]) if qcfg.get("bits") is not None else None
            )
            self.default_group_size: int | None = (
                int(qcfg["group_size"]) if qcfg.get("group_size") is not None else None
            )

            self._quant_layers: dict[str, MlxQuantLayerSpec] = {}
            self._unquantized_tensors: list[str] = []
            self._discover_and_validate_layers()
        except Exception:
            self._hf.close()
            raise

    def _discover_and_validate_layers(self) -> None:
        all_names = self._hf.tensor_names()
        for name in all_names:
            if name == "g_idx" or name.endswith(".g_idx"):
                raise CheckpointContractError(
                    f"Checkpoint contains forbidden GPTQ activation-order tensor {name!r}"
                )

        # Validate top-level default bits/group_size if present.
        if self.default_bits is not None and self.default_group_size is not None:
            _validate_mlx_bits_and_group(
                bits=self.default_bits,
                group_size=self.default_group_size,
                prefix="<default>",
                promote_unsupported_bits_to_int8=self.promote_unsupported_bits_to_int8,
            )

        consumed: set[str] = set()
        for name in all_names:
            if not name.endswith(".scales"):
                continue
            prefix = name[: -len(".scales")]
            w_name = f"{prefix}.weight"
            b_name = f"{prefix}.biases"
            if not self._hf.has_tensor(w_name):
                raise CheckpointContractError(
                    f"MLX scales tensor {name!r} has no matching weight tensor {w_name!r}"
                )
            if not self._hf.has_tensor(b_name):
                raise CheckpointContractError(
                    f"MLX affine layer {prefix!r} is missing required biases tensor {b_name!r}"
                )

            w_meta = self._hf.tensor_meta(w_name)
            s_meta = self._hf.tensor_meta(name)
            b_meta = self._hf.tensor_meta(b_name)

            if w_meta.dtype != "U32":
                raise CheckpointContractError(
                    f"MLX affine weight {w_name!r} must have dtype 'U32', got {w_meta.dtype!r}"
                )

            bits, group_size = _resolve_layer_quant_params(self.quant_config, prefix)
            _validate_mlx_bits_and_group(
                bits=bits,
                group_size=group_size,
                prefix=prefix,
                promote_unsupported_bits_to_int8=self.promote_unsupported_bits_to_int8,
            )

            out_features, in_features = validate_quant_contract_shapes(
                bits=bits,
                group_size=group_size,
                weight_shape=w_meta.shape,
                scales_shape=s_meta.shape,
                biases_shape=b_meta.shape,
                tensor_names=all_names,
            )
            self._quant_layers[prefix] = MlxQuantLayerSpec(
                prefix=prefix,
                weight_name=w_name,
                scales_name=name,
                biases_name=b_name,
                bits=bits,
                group_size=group_size,
                out_features=out_features,
                in_features=in_features,
            )
            consumed.update((w_name, name, b_name))

        for name in all_names:
            if name not in consumed:
                if name.endswith(".biases"):
                    raise CheckpointContractError(
                        f"Orphan MLX biases tensor {name!r} without matching .scales/.weight"
                    )
                self._unquantized_tensors.append(name)

    def close(self) -> None:
        self._hf.close()

    def __enter__(self) -> MlxAffineLoader:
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
        return tuple(sorted(self._quant_layers.keys()))

    def unquantized_tensor_names(self) -> tuple[str, ...]:
        return tuple(self._unquantized_tensors)

    def layer_spec(self, prefix: str) -> MlxQuantLayerSpec:
        if prefix not in self._quant_layers:
            raise KeyError(f"Quantized MLX layer {prefix!r} not found in {self.root}")
        return self._quant_layers[prefix]

    def get_unquantized_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        """Lazily load an unquantized tensor (e.g., norms, embeddings, routers)."""
        return self._hf.get_tensor(name, as_float32=as_float32)

    def repack_layer(
        self,
        prefix: str,
        *,
        promote_8bit_to_w8a8: bool = False,
    ) -> MlxRepackedLayer:
        """Lazily load and algebraically repack one MLX affine layer."""
        spec = self.layer_spec(prefix)
        w_u32 = self._hf.get_tensor(spec.weight_name, as_float32=False)
        scales_f64 = self._hf.get_tensor_f32(spec.scales_name).astype(np.float64)
        biases_f64 = self._hf.get_tensor_f32(spec.biases_name).astype(np.float64)

        if spec.bits == 4:
            q_u = unpack_mlx_u32_bits(w_u32, bits=4)
            q_s_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales_f64, biases_f64)
            qa8 = pack_qa8_from_signed_nibbles(
                q_s_nibbles, s_out, b_shifted, group_size=spec.group_size
            )
            split_from_g128 = False
            if spec.group_size == 128:
                qa8 = split_qa8_g128_to_g64(qa8)
                split_from_g128 = True
            return MlxRepackedLayer(
                prefix=prefix,
                target_format="qa8",
                packed=qa8,
                source_bits=4,
                source_group_size=spec.group_size,
                promoted=False,
                metadata={
                    "lossless": True,
                    "split_g128_to_g64": split_from_g128,
                    "target_group_size": qa8.group_size,
                    "s_elems": qa8.s_elems,
                },
            )

        if spec.bits == 8:
            q_u8 = unpack_mlx_u32_bits(w_u32, bits=8)
            if promote_8bit_to_w8a8:
                w_f64 = dequantize_mlx_affine_reference_fp64(
                    w_u32, scales_f64, biases_f64, bits=8, group_size=spec.group_size
                )
                packed_w8a8 = pack_w8a8_int8(w_f64.astype(np.float32))
                return MlxRepackedLayer(
                    prefix=prefix,
                    target_format="w8a8_int8",
                    packed=packed_w8a8,
                    source_bits=8,
                    source_group_size=spec.group_size,
                    promoted=True,
                    metadata={
                        "lossless": False,
                        "promotion_reason": "explicit_8bit_affine_to_w8a8_int8",
                        "source_bits": 8,
                        "source_group_size": spec.group_size,
                        "b_stride": packed_w8a8.b_stride,
                    },
                )
            # Lossless algebraic shift: q_s8 = q_u8 - 128 in [-128, 127], B' = B + 128 * S
            q_s8 = (q_u8 ^ np.uint8(0x80)).view(np.int8)
            biases_shifted = biases_f64 + 128.0 * scales_f64
            packed_i8 = pack_block_int8(
                q_s8, scales_f64, biases_shifted, group_size=spec.group_size
            )
            return MlxRepackedLayer(
                prefix=prefix,
                target_format="block_int8",
                packed=packed_i8,
                source_bits=8,
                source_group_size=spec.group_size,
                promoted=False,
                metadata={
                    "lossless": True,
                    "target_group_size": spec.group_size,
                    "b_stride": packed_i8.b_stride,
                },
            )

        if spec.bits in MLX_PROMOTABLE_BITS and self.promote_unsupported_bits_to_int8:
            w_f64 = dequantize_mlx_affine_reference_fp64(
                w_u32, scales_f64, biases_f64, bits=spec.bits, group_size=spec.group_size
            )
            packed_w8a8 = pack_w8a8_int8(w_f64.astype(np.float32))
            return MlxRepackedLayer(
                prefix=prefix,
                target_format="w8a8_int8",
                packed=packed_w8a8,
                source_bits=spec.bits,
                source_group_size=spec.group_size,
                promoted=True,
                metadata={
                    "lossless": False,
                    "promotion_reason": f"promoted_unsupported_mlx_{spec.bits}bit_to_w8a8_int8",
                    "source_bits": spec.bits,
                    "source_group_size": spec.group_size,
                    "b_stride": packed_w8a8.b_stride,
                },
            )

        raise UnsupportedMlxQuantError(
            f"Layer {prefix!r}: cannot repack unsupported MLX bits={spec.bits}"
        )

    def iter_repacked_layers(
        self,
        *,
        promote_8bit_to_w8a8: bool = False,
    ) -> Iterator[MlxRepackedLayer]:
        """Lazily repack and yield every quantized MLX affine layer one at a time."""
        for prefix in self.quantized_layer_names():
            yield self.repack_layer(prefix, promote_8bit_to_w8a8=promote_8bit_to_w8a8)


def open_mlx_affine(
    path: str | Path,
    *,
    promote_unsupported_bits_to_int8: bool = False,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> MlxAffineLoader:
    """Open an ``mlx-community`` affine ``.safetensors`` checkpoint with strict shape refutation."""
    return MlxAffineLoader(
        path,
        promote_unsupported_bits_to_int8=promote_unsupported_bits_to_int8,
        max_header_bytes=max_header_bytes,
    )


__all__ = [
    "MLX_LOSSLESS_BITS",
    "MLX_PROMOTABLE_BITS",
    "MLX_SUPPORTED_GROUP_SIZES",
    "MlxAffineLoader",
    "MlxQuantLayerSpec",
    "MlxRepackedLayer",
    "UnsupportedMlxQuantError",
    "dequantize_mlx_affine_reference_fp64",
    "extract_mlx_quant_config",
    "is_mlx_affine_config",
    "open_mlx_affine",
    "unpack_mlx_u32_bits",
]
