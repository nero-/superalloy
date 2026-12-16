"""Strict pure-Python/NumPy GGUF v2/v3 parser and lossless algebraic repacker.

Zero C / ``llama.cpp`` dependency. Validates:
- ``"GGUF"`` magic, version ``2`` or ``3``, alignment, KV metadata, tensor info table,
  exact non-overlapping bounds within file size, and lazy ``mmap`` reads.
- Exact lossless algebraic repacks (FP64 parity ``< 1e-14``):
  - ``Q4_0`` (block 32, 18 B) -> ``PackedQa8(group_size=32)``
  - ``Q4_1`` (block 32, 20 B) -> ``PackedQa8(group_size=32)``
  - ``Q8_0`` (block 32, 34 B) -> ``PackedBlockInt8(group_size=32)``
  - ``Q4_K`` (superblock 256, 144 B) -> ``PackedQa8(group_size=32)``
  - ``Q5_K`` (superblock 256, 176 B) -> ``PackedBlockInt8(group_size=32)``
- Hard refusal (fail closed with ``UnsupportedGgufQuantError``) on 16-wide K-quants
  (``Q6_K``, ``Q3_K``, ``Q2_K``) and unsupported IQ / legacy quant types.
"""

from __future__ import annotations

import math
import mmap
import struct
from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders.quant_pack import (
    PackedBlockInt8,
    PackedQa8,
    bf16_u16_to_f32,
    dequantize_block_int8,
    dequantize_qa8_signed,
    pack_block_int8,
    pack_qa8_from_signed_nibbles,
    unsigned_to_signed_qa8,
)
from smelt.preparation.loaders.safetensors_hf import LoadedTensorMeta
from smelt.preparation.persistent import CheckpointContractError

GGUF_MAGIC: bytes = b"GGUF"
GGUF_SUPPORTED_VERSIONS: frozenset[int] = frozenset({2, 3})
GGUF_DEFAULT_ALIGNMENT: int = 32


class UnsupportedGgufQuantError(ValueError):
    """Raised when a GGUF file/tensor uses an unsupported quant type (e.g., Q6_K/Q3_K/Q2_K/IQ)."""


class GgufValueType(IntEnum):
    """GGUF metadata KV value type identifiers."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GgufQuantType(IntEnum):
    """GGML tensor type identifiers used in GGUF v2/v3 headers."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30


# (block_size_elements, block_size_bytes) per ggml_type.
_GGUF_TYPE_LAYOUT: dict[GgufQuantType, tuple[int, int]] = {
    GgufQuantType.F32: (1, 4),
    GgufQuantType.F16: (1, 2),
    GgufQuantType.Q4_0: (32, 18),
    GgufQuantType.Q4_1: (32, 20),
    GgufQuantType.Q5_0: (32, 22),
    GgufQuantType.Q5_1: (32, 24),
    GgufQuantType.Q8_0: (32, 34),
    GgufQuantType.Q8_1: (32, 36),
    GgufQuantType.Q2_K: (256, 84),
    GgufQuantType.Q3_K: (256, 110),
    GgufQuantType.Q4_K: (256, 144),
    GgufQuantType.Q5_K: (256, 176),
    GgufQuantType.Q6_K: (256, 210),
    GgufQuantType.Q8_K: (256, 292),
    GgufQuantType.IQ2_XXS: (256, 66),
    GgufQuantType.IQ2_XS: (256, 74),
    GgufQuantType.IQ3_XXS: (256, 98),
    GgufQuantType.IQ1_S: (256, 50),
    GgufQuantType.IQ4_NL: (32, 18),
    GgufQuantType.IQ3_S: (256, 110),
    GgufQuantType.IQ2_S: (256, 82),
    GgufQuantType.IQ4_XS: (256, 136),
    GgufQuantType.I8: (1, 1),
    GgufQuantType.I16: (1, 2),
    GgufQuantType.I32: (1, 4),
    GgufQuantType.I64: (1, 8),
    GgufQuantType.F64: (1, 8),
    GgufQuantType.IQ1_M: (256, 56),
    GgufQuantType.BF16: (1, 2),
}

GGUF_UNQUANTIZED_TYPES: frozenset[GgufQuantType] = frozenset(
    {
        GgufQuantType.F32,
        GgufQuantType.F16,
        GgufQuantType.BF16,
        GgufQuantType.F64,
        GgufQuantType.I8,
        GgufQuantType.I16,
        GgufQuantType.I32,
        GgufQuantType.I64,
    }
)

GGUF_SUPPORTED_QUANT_TYPES: frozenset[GgufQuantType] = frozenset(
    {
        GgufQuantType.Q4_0,
        GgufQuantType.Q4_1,
        GgufQuantType.Q8_0,
        GgufQuantType.Q4_K,
        GgufQuantType.Q5_K,
    }
)

GGUF_REFUSED_16WIDE_TYPES: frozenset[GgufQuantType] = frozenset(
    {
        GgufQuantType.Q6_K,
        GgufQuantType.Q3_K,
        GgufQuantType.Q2_K,
    }
)

_UNQUANTIZED_TO_NP: dict[GgufQuantType, np.dtype[Any]] = {
    GgufQuantType.F32: np.dtype("<f4"),
    GgufQuantType.F16: np.dtype("<f2"),
    GgufQuantType.BF16: np.dtype("<u2"),
    GgufQuantType.F64: np.dtype("<f8"),
    GgufQuantType.I8: np.dtype("<i1"),
    GgufQuantType.I16: np.dtype("<i2"),
    GgufQuantType.I32: np.dtype("<i4"),
    GgufQuantType.I64: np.dtype("<i8"),
}

_SCALAR_VALUE_FMT: dict[GgufValueType, str] = {
    GgufValueType.UINT8: "<B",
    GgufValueType.INT8: "<b",
    GgufValueType.UINT16: "<H",
    GgufValueType.INT16: "<h",
    GgufValueType.UINT32: "<I",
    GgufValueType.INT32: "<i",
    GgufValueType.FLOAT32: "<f",
    GgufValueType.BOOL: "<B",
    GgufValueType.UINT64: "<Q",
    GgufValueType.INT64: "<q",
    GgufValueType.FLOAT64: "<d",
}


def _check_supported_gguf_type(tensor_name: str, qtype: GgufQuantType) -> None:
    """Fail closed with an actionable ``UnsupportedGgufQuantError`` on refused quant types."""
    if qtype in GGUF_UNQUANTIZED_TYPES or qtype in GGUF_SUPPORTED_QUANT_TYPES:
        return
    if qtype in GGUF_REFUSED_16WIDE_TYPES:
        raise UnsupportedGgufQuantError(
            f"Tensor {tensor_name!r} uses GGUF {qtype.name}, which is refused because its "
            f"16-wide sub-blocks are incompatible with g32/g64 Metal 4 QA8/PQA8 kernels. "
            f"Use BF16, MXFP4, QA8, or GGUF Q4_K / Q5_K / Q8_0 / Q4_0 / Q4_1 intake instead."
        )
    raise UnsupportedGgufQuantError(
        f"Tensor {tensor_name!r} uses unsupported GGUF quantization type {qtype.name} (id={int(qtype)}). "
        f"Supported quantized GGUF types are Q4_0, Q4_1, Q8_0, Q4_K, and Q5_K; "
        f"use BF16, MXFP4, QA8, or Q4_K intake instead."
    )


@dataclass(frozen=True, slots=True)
class GgufTensorInfo:
    """Header metadata for one tensor inside a GGUF v2/v3 file."""

    name: str
    gguf_dimensions: tuple[int, ...]  # ggml order: (ne0=K, ne1=N, ...)
    shape: tuple[int, ...]  # row-major NumPy order: tuple(reversed(gguf_dimensions))
    qtype: GgufQuantType
    relative_offset: int
    absolute_offset: int
    nbytes: int
    file_path: Path

    def to_loaded_meta(self) -> LoadedTensorMeta:
        return LoadedTensorMeta(
            name=self.name,
            dtype=self.qtype.name,
            shape=self.shape,
            nbytes=self.nbytes,
            file_path=self.file_path,
            byte_offset=self.absolute_offset,
            quant_type=self.qtype.name if self.qtype not in GGUF_UNQUANTIZED_TYPES else None,
        )


@dataclass(frozen=True, slots=True)
class GgufRepackedTensor:
    """Result of repacking/loading one GGUF tensor."""

    name: str
    source_qtype: GgufQuantType
    target_format: str  # "qa8", "block_int8", or "raw"
    packed: PackedQa8 | PackedBlockInt8 | np.ndarray
    original_shape: tuple[int, ...]

    def dequantize_fp64(self) -> np.ndarray:
        """Dequantize back to FP64 preserving ``original_shape``."""
        if isinstance(self.packed, PackedQa8):
            return dequantize_qa8_signed(self.packed).reshape(self.original_shape)
        if isinstance(self.packed, PackedBlockInt8):
            return dequantize_block_int8(self.packed).reshape(self.original_shape)
        if self.source_qtype is GgufQuantType.BF16:
            return bf16_u16_to_f32(self.packed).astype(np.float64)
        return np.asarray(self.packed, dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact GGUF block dequantizers & lossless algebraic repackers
# ---------------------------------------------------------------------------


def _decode_k4_scales_mins(scales_12: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decode llama.cpp ``get_scale_min_k4`` 12-byte 6-bit packed header -> ``(sc[8], m[8])``."""
    s = scales_12.astype(np.uint16)
    sc = np.empty((*s.shape[:-1], 8), dtype=np.float64)
    m = np.empty((*s.shape[:-1], 8), dtype=np.float64)
    for j in range(4):
        sc[..., j] = (s[..., j] & 63).astype(np.float64)
        m[..., j] = (s[..., j + 4] & 63).astype(np.float64)
    for j in range(4, 8):
        sc[..., j] = ((s[..., j + 4] & 0x0F) | ((s[..., j - 4] >> 6) << 4)).astype(np.float64)
        m[..., j] = ((s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)).astype(np.float64)
    return sc, m


def unpack_gguf_q4_0(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack GGUF ``Q4_0`` (18 B / 32 elems) into ``(q_u[N, K], scales[N, K//32], biases[N, K//32])``."""
    if k_cols <= 0 or k_cols % 32 != 0:
        raise ValueError(f"GGUF Q4_0 requires k_cols % 32 == 0, got {k_cols}")
    n_blocks = k_cols // 32
    expected = n_rows * n_blocks * 18
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected:
        raise CheckpointContractError(
            f"Q4_0 byte length mismatch for [{n_rows}, {k_cols}]: expected {expected}, got {raw.size}"
        )
    blocks = raw.reshape(n_rows, n_blocks, 18)
    d = np.ascontiguousarray(blocks[:, :, 0:2]).view("<f2").reshape(n_rows, n_blocks).astype(np.float64)
    qs = blocks[:, :, 2:18]
    q_u = np.concatenate(
        [qs & np.uint8(0x0F), (qs >> np.uint8(4)) & np.uint8(0x0F)], axis=-1
    ).reshape(n_rows, k_cols)
    biases = -8.0 * d
    return q_u, d, biases


def repack_gguf_q4_0(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> PackedQa8:
    """Lossless algebraic repack of GGUF ``Q4_0`` into ``PackedQa8(group_size=32)``."""
    q_u, d, biases = unpack_gguf_q4_0(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    q_s, s_out, b_shifted = unsigned_to_signed_qa8(q_u, d, biases)
    return pack_qa8_from_signed_nibbles(q_s, s_out, b_shifted, group_size=32)


def unpack_gguf_q4_1(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack GGUF ``Q4_1`` (20 B / 32 elems) into ``(q_u[N, K], scales[N, K//32], biases[N, K//32])``."""
    if k_cols <= 0 or k_cols % 32 != 0:
        raise ValueError(f"GGUF Q4_1 requires k_cols % 32 == 0, got {k_cols}")
    n_blocks = k_cols // 32
    expected = n_rows * n_blocks * 20
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected:
        raise CheckpointContractError(
            f"Q4_1 byte length mismatch for [{n_rows}, {k_cols}]: expected {expected}, got {raw.size}"
        )
    blocks = raw.reshape(n_rows, n_blocks, 20)
    d = np.ascontiguousarray(blocks[:, :, 0:2]).view("<f2").reshape(n_rows, n_blocks).astype(np.float64)
    m = np.ascontiguousarray(blocks[:, :, 2:4]).view("<f2").reshape(n_rows, n_blocks).astype(np.float64)
    qs = blocks[:, :, 4:20]
    q_u = np.concatenate(
        [qs & np.uint8(0x0F), (qs >> np.uint8(4)) & np.uint8(0x0F)], axis=-1
    ).reshape(n_rows, k_cols)
    return q_u, d, m


def repack_gguf_q4_1(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> PackedQa8:
    """Lossless algebraic repack of GGUF ``Q4_1`` into ``PackedQa8(group_size=32)``."""
    q_u, d, m = unpack_gguf_q4_1(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    q_s, s_out, b_shifted = unsigned_to_signed_qa8(q_u, d, m)
    return pack_qa8_from_signed_nibbles(q_s, s_out, b_shifted, group_size=32)


def repack_gguf_q8_0(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> PackedBlockInt8:
    """Lossless repack of GGUF ``Q8_0`` (34 B / 32 elems) into ``PackedBlockInt8(group_size=32)``."""
    if k_cols <= 0 or k_cols % 32 != 0:
        raise ValueError(f"GGUF Q8_0 requires k_cols % 32 == 0, got {k_cols}")
    n_blocks = k_cols // 32
    expected = n_rows * n_blocks * 34
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected:
        raise CheckpointContractError(
            f"Q8_0 byte length mismatch for [{n_rows}, {k_cols}]: expected {expected}, got {raw.size}"
        )
    blocks = raw.reshape(n_rows, n_blocks, 34)
    d = np.ascontiguousarray(blocks[:, :, 0:2]).view("<f2").reshape(n_rows, n_blocks).astype(np.float64)
    qs = blocks[:, :, 2:34].view(np.int8).reshape(n_rows, k_cols)
    return pack_block_int8(qs, d, biases=None, group_size=32)


def unpack_gguf_q4_k(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 144-byte GGUF ``Q4_K`` superblocks (QK_K=256) into canonical 32-element affine sub-blocks."""
    if k_cols <= 0 or k_cols % 256 != 0:
        raise ValueError(f"GGUF Q4_K requires k_cols % 256 == 0, got {k_cols}")
    n_super = k_cols // 256
    expected = n_rows * n_super * 144
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected:
        raise CheckpointContractError(
            f"Q4_K byte length mismatch for [{n_rows}, {k_cols}]: expected {expected}, got {raw.size}"
        )
    sb = raw.reshape(n_rows, n_super, 144)
    d = np.ascontiguousarray(sb[:, :, 0:2]).view("<f2").reshape(n_rows, n_super).astype(np.float64)
    dmin = np.ascontiguousarray(sb[:, :, 2:4]).view("<f2").reshape(n_rows, n_super).astype(np.float64)
    sc, m = _decode_k4_scales_mins(sb[:, :, 4:16])

    scales = (d[..., None] * sc).reshape(n_rows, n_super * 8)
    biases = (-dmin[..., None] * m).reshape(n_rows, n_super * 8)

    # Four 32-byte chunks: chunk c -> group 2c (low nibbles) & group 2c+1 (high nibbles).
    qs = sb[:, :, 16:144].reshape(n_rows, n_super, 4, 32)
    q_groups = np.empty((n_rows, n_super, 8, 32), dtype=np.uint8)
    for c in range(4):
        q_groups[:, :, 2 * c, :] = qs[:, :, c, :] & np.uint8(0x0F)
        q_groups[:, :, 2 * c + 1, :] = (qs[:, :, c, :] >> np.uint8(4)) & np.uint8(0x0F)
    return q_groups.reshape(n_rows, k_cols), scales, biases


def repack_gguf_q4_k(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> PackedQa8:
    """Lossless algebraic repack of GGUF ``Q4_K`` into ``PackedQa8(group_size=32)``."""
    q_u, scales, biases = unpack_gguf_q4_k(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    q_s, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales, biases)
    return pack_qa8_from_signed_nibbles(q_s, s_out, b_shifted, group_size=32)


def unpack_gguf_q5_k(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unpack 176-byte GGUF ``Q5_K`` superblocks (QK_K=256) into exact 5-bit ``q_u5`` + 32-elem affine."""
    if k_cols <= 0 or k_cols % 256 != 0:
        raise ValueError(f"GGUF Q5_K requires k_cols % 256 == 0, got {k_cols}")
    n_super = k_cols // 256
    expected = n_rows * n_super * 176
    raw = np.frombuffer(blocks_bytes, dtype=np.uint8)
    if raw.size != expected:
        raise CheckpointContractError(
            f"Q5_K byte length mismatch for [{n_rows}, {k_cols}]: expected {expected}, got {raw.size}"
        )
    sb = raw.reshape(n_rows, n_super, 176)
    d = np.ascontiguousarray(sb[:, :, 0:2]).view("<f2").reshape(n_rows, n_super).astype(np.float64)
    dmin = np.ascontiguousarray(sb[:, :, 2:4]).view("<f2").reshape(n_rows, n_super).astype(np.float64)
    sc, m = _decode_k4_scales_mins(sb[:, :, 4:16])

    scales = (d[..., None] * sc).reshape(n_rows, n_super * 8)
    biases = (-dmin[..., None] * m).reshape(n_rows, n_super * 8)

    qh = sb[:, :, 16:48]  # [N, n_super, 32]
    qs = sb[:, :, 48:176].reshape(n_rows, n_super, 4, 32)
    q_groups = np.empty((n_rows, n_super, 8, 32), dtype=np.uint8)
    for c in range(4):
        u1 = np.uint8(1 << (2 * c))
        u2 = np.uint8(1 << (2 * c + 1))
        hi1 = np.where((qh & u1) != 0, np.uint8(16), np.uint8(0))
        hi2 = np.where((qh & u2) != 0, np.uint8(16), np.uint8(0))
        q_groups[:, :, 2 * c, :] = (qs[:, :, c, :] & np.uint8(0x0F)) + hi1
        q_groups[:, :, 2 * c + 1, :] = ((qs[:, :, c, :] >> np.uint8(4)) & np.uint8(0x0F)) + hi2
    return q_groups.reshape(n_rows, k_cols), scales, biases


def repack_gguf_q5_k(
    blocks_bytes: bytes | bytearray | memoryview | np.ndarray,
    *,
    n_rows: int,
    k_cols: int,
) -> PackedBlockInt8:
    """Lossless algebraic repack of GGUF ``Q5_K`` into ``PackedBlockInt8(group_size=32)``."""
    q_u5, scales, biases = unpack_gguf_q5_k(blocks_bytes, n_rows=n_rows, k_cols=k_cols)
    # Exact shift: q_s8 = q_u5 - 16 in [-16, 15], B' = B + 16 * S
    q_s8 = (q_u5.astype(np.int16) - 16).astype(np.int8)
    biases_shifted = biases + 16.0 * scales
    return pack_block_int8(q_s8, scales, biases_shifted, group_size=32)


# ---------------------------------------------------------------------------
# Binary GGUF v2/v3 parser
# ---------------------------------------------------------------------------


class _BinaryReader:
    """Bounds-checked little-endian binary reader over an ``mmap`` or bytes buffer."""

    __slots__ = ("_buf", "_size", "pos")

    def __init__(self, buf: mmap.mmap | bytes | bytearray | memoryview) -> None:
        self._buf = buf
        self._size = len(buf)
        self.pos = 0

    def read_exact(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self._size:
            raise CheckpointContractError(
                f"Unexpected EOF in GGUF header at offset {self.pos} (requested {n} B, size {self._size} B)"
            )
        out = bytes(self._buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.read_exact(size))

    def read_string(self) -> str:
        (length,) = self.unpack("<Q")
        if length > self._size - self.pos:
            raise CheckpointContractError(
                f"GGUF string length {length} exceeds remaining file size {self._size - self.pos}"
            )
        raw = self.read_exact(length)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointContractError(f"Invalid UTF-8 string in GGUF header: {exc}") from exc

    def read_value(self, vtype: GgufValueType) -> Any:
        if vtype is GgufValueType.STRING:
            return self.read_string()
        if vtype is GgufValueType.BOOL:
            (raw_b,) = self.unpack("<B")
            if raw_b not in (0, 1):
                raise CheckpointContractError(f"Invalid GGUF BOOL byte {raw_b}")
            return bool(raw_b)
        if vtype is GgufValueType.ARRAY:
            (elem_type_raw, count) = self.unpack("<IQ")
            try:
                elem_type = GgufValueType(elem_type_raw)
            except ValueError as exc:
                raise CheckpointContractError(
                    f"Unknown GGUF array element type {elem_type_raw}"
                ) from exc
            if count > self._size - self.pos:
                raise CheckpointContractError(
                    f"GGUF array length {count} exceeds remaining file size"
                )
            if elem_type in _SCALAR_VALUE_FMT and elem_type is not GgufValueType.BOOL:
                elem_size = struct.calcsize(_SCALAR_VALUE_FMT[elem_type])
                total = count * elem_size
                if total > self._size - self.pos:
                    raise CheckpointContractError(
                        f"GGUF scalar array ({count} x {elem_size} B) exceeds file size"
                    )
                raw = self.read_exact(total)
                return list(struct.unpack(f"<{count}{_SCALAR_VALUE_FMT[elem_type][1:]}", raw))
            return [self.read_value(elem_type) for _ in range(count)]
        fmt = _SCALAR_VALUE_FMT.get(vtype)
        if fmt is None:
            raise CheckpointContractError(f"Unsupported GGUF metadata value type {vtype!r}")
        return self.unpack(fmt)[0]


def _compute_gguf_tensor_nbytes(
    tensor_name: str,
    qtype: GgufQuantType,
    gguf_dims: tuple[int, ...],
) -> int:
    block_elems, block_bytes = _GGUF_TYPE_LAYOUT[qtype]
    ne0 = gguf_dims[0]
    if ne0 % block_elems != 0:
        raise CheckpointContractError(
            f"GGUF tensor {tensor_name!r} ({qtype.name}) innermost dim ne0={ne0} "
            f"is not divisible by block size {block_elems}"
        )
    total_elems = math.prod(gguf_dims)
    return (total_elems // block_elems) * block_bytes


class GgufLoader:
    """Strict, lazy ``mmap`` loader for GGUF v2/v3 checkpoints with lossless algebraic repacks."""

    def __init__(
        self,
        gguf_path: str | Path,
        *,
        strict_quant_check: bool = True,
    ) -> None:
        self.path = Path(gguf_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"GGUF file does not exist: {self.path}")

        self.version: int = 0
        self.alignment: int = GGUF_DEFAULT_ALIGNMENT
        self.metadata: dict[str, Any] = {}
        self.tensor_data_offset: int = 0
        self._tensors: dict[str, GgufTensorInfo] = {}
        self._file: BinaryIO | None = None
        self._mmap: mmap.mmap | None = None
        self._closed: bool = False

        file_size = self.path.stat().st_size
        if file_size < 24:
            raise CheckpointContractError(
                f"{self.path}: file size {file_size} B is shorter than 24-byte GGUF header"
            )

        self._file = self.path.open("rb")
        try:
            self._mmap = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._parse_header(file_size, strict_quant_check=strict_quant_check)
        except Exception:
            self.close()
            raise

    def _parse_header(self, file_size: int, *, strict_quant_check: bool) -> None:
        assert self._mmap is not None
        reader = _BinaryReader(self._mmap)

        magic = reader.read_exact(4)
        if magic != GGUF_MAGIC:
            raise CheckpointContractError(
                f"{self.path}: invalid GGUF magic {magic!r} (expected {GGUF_MAGIC!r})"
            )
        (version,) = reader.unpack("<I")
        if version not in GGUF_SUPPORTED_VERSIONS:
            raise CheckpointContractError(
                f"{self.path}: unsupported GGUF version {version} (expected 2 or 3)"
            )
        self.version = version

        (tensor_count, kv_count) = reader.unpack("<QQ")
        if kv_count > file_size or tensor_count > file_size:
            raise CheckpointContractError(
                f"{self.path}: implausible GGUF header counts (tensors={tensor_count}, kv={kv_count})"
            )

        for _ in range(kv_count):
            key = reader.read_string()
            (vtype_raw,) = reader.unpack("<I")
            try:
                vtype = GgufValueType(vtype_raw)
            except ValueError as exc:
                raise CheckpointContractError(
                    f"{self.path}: unknown GGUF metadata type {vtype_raw} for key {key!r}"
                ) from exc
            self.metadata[key] = reader.read_value(vtype)

        raw_align = self.metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT)
        if (
            not isinstance(raw_align, int)
            or isinstance(raw_align, bool)
            or raw_align <= 0
            or (raw_align & (raw_align - 1)) != 0
        ):
            raise CheckpointContractError(
                f"{self.path}: invalid general.alignment={raw_align!r} (must be positive power of 2)"
            )
        self.alignment = raw_align

        raw_entries: list[tuple[str, tuple[int, ...], GgufQuantType, int]] = []
        seen_names: set[str] = set()
        for _ in range(tensor_count):
            name = reader.read_string()
            if name in seen_names:
                raise CheckpointContractError(f"{self.path}: duplicate GGUF tensor {name!r}")
            seen_names.add(name)

            (n_dims,) = reader.unpack("<I")
            if n_dims == 0 or n_dims > 4:
                raise CheckpointContractError(
                    f"{self.path}: tensor {name!r} invalid n_dimensions={n_dims} (expected 1..4)"
                )
            dims = tuple(int(d) for d in reader.unpack(f"<{n_dims}Q"))
            if any(d <= 0 for d in dims):
                raise CheckpointContractError(
                    f"{self.path}: tensor {name!r} has non-positive dimensions {dims}"
                )
            (qtype_raw, rel_offset) = reader.unpack("<IQ")
            try:
                qtype = GgufQuantType(qtype_raw)
            except ValueError as exc:
                raise UnsupportedGgufQuantError(
                    f"{self.path}: tensor {name!r} uses unknown ggml_type id={qtype_raw}"
                ) from exc
            if rel_offset % self.alignment != 0:
                raise CheckpointContractError(
                    f"{self.path}: tensor {name!r} offset {rel_offset} not aligned to {self.alignment} B"
                )
            raw_entries.append((name, dims, qtype, rel_offset))

        self.tensor_data_offset = align_up(reader.pos, self.alignment)
        if self.tensor_data_offset > file_size:
            raise CheckpointContractError(
                f"{self.path}: truncated GGUF file (data section starts at {self.tensor_data_offset} > {file_size})"
            )

        spans: list[tuple[int, int, str]] = []
        for name, dims, qtype, rel_offset in raw_entries:
            nbytes = _compute_gguf_tensor_nbytes(name, qtype, dims)
            abs_start = self.tensor_data_offset + rel_offset
            abs_end = abs_start + nbytes
            if abs_end > file_size:
                raise CheckpointContractError(
                    f"{self.path}: tensor {name!r} bytes [{abs_start}, {abs_end}) exceed file size {file_size}"
                )
            spans.append((rel_offset, rel_offset + nbytes, name))
            self._tensors[name] = GgufTensorInfo(
                name=name,
                gguf_dimensions=dims,
                shape=tuple(reversed(dims)),
                qtype=qtype,
                relative_offset=rel_offset,
                absolute_offset=abs_start,
                nbytes=nbytes,
                file_path=self.path,
            )

        spans.sort(key=lambda item: (item[0], item[1]))
        prev_end = 0
        for start, end, name in spans:
            if start < prev_end:
                raise CheckpointContractError(
                    f"{self.path}: overlapping GGUF tensor {name!r} (start={start} < prev_end={prev_end})"
                )
            prev_end = end

        if strict_quant_check:
            self.validate_supported_quants()

    def validate_supported_quants(self) -> None:
        """Fail closed with ``UnsupportedGgufQuantError`` if any tensor uses a refused quant type."""
        for name in sorted(self._tensors.keys()):
            _check_supported_gguf_type(name, self._tensors[name].qtype)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mmap is not None:
            try:
                self._mmap.close()
            finally:
                self._mmap = None
        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None

    def __enter__(self) -> GgufLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors.keys()))

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_info(self, name: str) -> GgufTensorInfo:
        if name not in self._tensors:
            raise KeyError(f"GGUF tensor {name!r} not found in {self.path}")
        return self._tensors[name]

    def tensor_meta(self, name: str) -> LoadedTensorMeta:
        return self.tensor_info(name).to_loaded_meta()

    def iter_tensor_meta(self) -> Iterator[LoadedTensorMeta]:
        for name in self.tensor_names():
            yield self._tensors[name].to_loaded_meta()

    def total_payload_bytes(self) -> int:
        return sum(info.nbytes for info in self._tensors.values())

    def quant_type_histogram(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for info in self._tensors.values():
            key = info.qtype.name
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))

    def get_tensor_bytes(self, name: str) -> bytes:
        """Lazily read exact raw bytes for one tensor from the mmapped GGUF file."""
        if self._closed or self._mmap is None:
            raise RuntimeError("GgufLoader is closed")
        info = self.tensor_info(name)
        return bytes(self._mmap[info.absolute_offset : info.absolute_offset + info.nbytes])

    def repack_tensor(self, name: str) -> GgufRepackedTensor:
        """Lazily read and algebraically repack one GGUF tensor into canonical ``superalloy`` storage."""
        info = self.tensor_info(name)
        _check_supported_gguf_type(name, info.qtype)
        raw = self.get_tensor_bytes(name)

        if info.qtype in GGUF_UNQUANTIZED_TYPES:
            arr = np.frombuffer(raw, dtype=_UNQUANTIZED_TO_NP[info.qtype]).reshape(info.shape).copy()
            return GgufRepackedTensor(
                name=name,
                source_qtype=info.qtype,
                target_format="raw",
                packed=arr,
                original_shape=info.shape,
            )

        k_cols = info.gguf_dimensions[0]
        n_rows = math.prod(info.gguf_dimensions[1:]) if len(info.gguf_dimensions) > 1 else 1

        if info.qtype is GgufQuantType.Q4_0:
            packed: PackedQa8 | PackedBlockInt8 = repack_gguf_q4_0(raw, n_rows=n_rows, k_cols=k_cols)
            target_fmt = "qa8"
        elif info.qtype is GgufQuantType.Q4_1:
            packed = repack_gguf_q4_1(raw, n_rows=n_rows, k_cols=k_cols)
            target_fmt = "qa8"
        elif info.qtype is GgufQuantType.Q8_0:
            packed = repack_gguf_q8_0(raw, n_rows=n_rows, k_cols=k_cols)
            target_fmt = "block_int8"
        elif info.qtype is GgufQuantType.Q4_K:
            packed = repack_gguf_q4_k(raw, n_rows=n_rows, k_cols=k_cols)
            target_fmt = "qa8"
        elif info.qtype is GgufQuantType.Q5_K:
            packed = repack_gguf_q5_k(raw, n_rows=n_rows, k_cols=k_cols)
            target_fmt = "block_int8"
        else:
            raise UnsupportedGgufQuantError(f"Unsupported GGUF quant type {info.qtype.name}")

        return GgufRepackedTensor(
            name=name,
            source_qtype=info.qtype,
            target_format=target_fmt,
            packed=packed,
            original_shape=info.shape,
        )

    def iter_repacked_tensors(self) -> Iterator[GgufRepackedTensor]:
        """Lazily repack and yield every tensor in the GGUF file one at a time."""
        for name in self.tensor_names():
            yield self.repack_tensor(name)


def open_gguf(
    path: str | Path,
    *,
    strict_quant_check: bool = True,
) -> GgufLoader:
    """Open a GGUF v2/v3 file with strict bounds validation and hard refusal on Q6_K/Q3_K/Q2_K/IQ."""
    return GgufLoader(path, strict_quant_check=strict_quant_check)


__all__ = [
    "GGUF_DEFAULT_ALIGNMENT",
    "GGUF_MAGIC",
    "GGUF_REFUSED_16WIDE_TYPES",
    "GGUF_SUPPORTED_QUANT_TYPES",
    "GGUF_SUPPORTED_VERSIONS",
    "GGUF_UNQUANTIZED_TYPES",
    "GgufLoader",
    "GgufQuantType",
    "GgufRepackedTensor",
    "GgufTensorInfo",
    "GgufValueType",
    "UnsupportedGgufQuantError",
    "open_gguf",
    "repack_gguf_q4_0",
    "repack_gguf_q4_1",
    "repack_gguf_q4_k",
    "repack_gguf_q5_k",
    "repack_gguf_q8_0",
    "unpack_gguf_q4_0",
    "unpack_gguf_q4_1",
    "unpack_gguf_q4_k",
    "unpack_gguf_q5_k",
]
