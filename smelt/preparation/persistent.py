"""Persistent weight container tracking and lazy safetensors checkpoint loader.

Provides:
- ``@weight_container`` dataclass tracker + ``iter_weight_handles`` / ``total_weight_bytes``.
- ``persistent_empty``, ``persistent_zeros``, ``persistent_copy`` helpers binding
  16 KiB-aligned ``PersistentWeights`` allocations inside ``CoreStorage``.
- ``DirectWeightLoader``: lazy safetensors reader supporting single files and
  sharded HuggingFace checkpoints, strict header cap / gap-free validation,
  ``config.json`` quant contract validation (``bits * group == 32 * w_cols / scales_cols``),
  and hard rejection of ``.g_idx``.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from smelt.preparation.core_storage import (
    INGOT_PAGE_ALIGN_BYTES,
    AllocationRecord,
    CoreStorage,
    align_up,
)

T = TypeVar("T")

SAFETENSORS_MAX_HEADER_BYTES: int = 100 * 1000 * 1000  # 100 MB standard safetensors cap
INGOT_MAX_HEADER_BYTES: int = 128 * 1024 * 1024  # 128 MiB ingot manifest cap
VALID_QUANT_BITS: frozenset[int] = frozenset({1, 2, 3, 4, 5, 6, 8})
VALID_QUANT_GROUPS: frozenset[int] = frozenset({32, 64, 128})

DTYPE_ITEMSIZE: dict[str, int] = {
    "bool": 1,
    "u8": 1,
    "uint8": 1,
    "i8": 1,
    "int8": 1,
    "fp8_e4m3": 1,
    "ue8m0": 1,
    "fp4_e2m1": 1,  # packed byte storage (2 elements per byte)
    "int4": 1,      # packed byte storage (2 elements per byte)
    "bf16": 2,
    "fp16": 2,
    "f16": 2,
    "i16": 2,
    "u16": 2,
    "fp32": 4,
    "f32": 4,
    "i32": 4,
    "int32": 4,
    "u32": 4,
    "uint32": 4,
    "fp64": 8,
    "f64": 8,
    "i64": 8,
    "int64": 8,
    "u64": 8,
    "uint64": 8,
    # Safetensors canonical uppercase dtype tags
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "BF16": 2,
    "F16": 2,
    "I16": 2,
    "U16": 2,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}

_NP_DTYPE_TO_STR: dict[np.dtype[Any], str] = {
    np.dtype(np.uint8): "u8",
    np.dtype(np.int8): "i8",
    np.dtype(np.uint16): "u16",
    np.dtype(np.int16): "i16",
    np.dtype(np.float16): "fp16",
    np.dtype(np.float32): "fp32",
    np.dtype(np.int32): "i32",
    np.dtype(np.uint32): "u32",
    np.dtype(np.float64): "fp64",
    np.dtype(np.int64): "i64",
    np.dtype(np.uint64): "u64",
}

_ST_DTYPE_TO_NP: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "F8_E4M3": np.dtype(np.uint8),
    "F8_E5M2": np.dtype(np.uint8),
    "BF16": np.dtype(np.uint16),  # raw IEEE BF16 bits in uint16
    "F16": np.dtype(np.float16),
    "I16": np.dtype(np.int16),
    "U16": np.dtype(np.uint16),
    "F32": np.dtype(np.float32),
    "I32": np.dtype(np.int32),
    "U32": np.dtype(np.uint32),
    "F64": np.dtype(np.float64),
    "I64": np.dtype(np.int64),
    "U64": np.dtype(np.uint64),
}


def dtype_nbytes(dtype: str, shape: Sequence[int]) -> int:
    """Compute exact byte count for ``shape`` and ``dtype``."""
    if dtype not in DTYPE_ITEMSIZE:
        raise ValueError(f"Unknown persistent tensor dtype: {dtype!r}")
    elems = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"Negative dimension in shape {tuple(shape)}")
        elems *= int(dim)
    if dtype in ("fp4_e2m1", "int4"):
        if elems % 2 != 0:
            raise ValueError(f"4-bit tensor shape {tuple(shape)} must have even element count")
        return elems // 2
    return elems * DTYPE_ITEMSIZE[dtype]


@dataclass(frozen=True, slots=True)
class WeightTensorHandle:
    """Symbolic handle for a ``PersistentWeights`` allocation plus optional host payload."""

    name: str
    allocation_id: int
    byte_offset: int
    nbytes: int
    alignment: int
    dtype: str
    shape: tuple[int, ...]
    data: np.ndarray | None = None

    @property
    def aligned_nbytes(self) -> int:
        return align_up(self.nbytes, self.alignment)


def weight_container(cls: type[T]) -> type[T]:
    """Class decorator marking a dataclass as a tracked persistent weight container."""
    if not is_dataclass(cls):
        cls = dataclass(cls)
    setattr(cls, "_superalloy_weight_container", True)
    return cls


def is_weight_container(obj: Any) -> bool:
    return bool(getattr(obj, "_superalloy_weight_container", False))


def iter_weight_handles(container: Any) -> Iterator[WeightTensorHandle]:
    """Deterministically yield every ``WeightTensorHandle`` inside a ``@weight_container`` tree."""
    if isinstance(container, WeightTensorHandle):
        yield container
        return
    if is_weight_container(container) or is_dataclass(container):
        for f in fields(container):
            yield from iter_weight_handles(getattr(container, f.name))
        return
    if isinstance(container, (tuple, list)):
        for item in container:
            yield from iter_weight_handles(item)
        return
    if isinstance(container, Mapping):
        for key in sorted(container.keys(), key=str):
            yield from iter_weight_handles(container[key])


def total_weight_bytes(container: Any, *, aligned: bool = True) -> int:
    """Sum unique persistent weight bytes across a ``@weight_container`` tree."""
    seen: set[int] = set()
    total = 0
    for handle in iter_weight_handles(container):
        if handle.allocation_id in seen:
            continue
        seen.add(handle.allocation_id)
        total += handle.aligned_nbytes if aligned else handle.nbytes
    return total


def persistent_empty(
    storage: CoreStorage,
    name: str,
    shape: Sequence[int],
    dtype: str,
    *,
    alignment: int = INGOT_PAGE_ALIGN_BYTES,
    payload_name: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> WeightTensorHandle:
    """Reserve a symbolic 16 KiB-aligned ``PersistentWeights`` allocation without host data."""
    shape_tuple = tuple(int(d) for d in shape)
    nbytes = dtype_nbytes(dtype, shape_tuple)
    rec: AllocationRecord = storage.allocate_persistent(
        name=name,
        nbytes=nbytes,
        alignment=alignment,
        dtype=dtype,
        shape=shape_tuple,
        payload_name=payload_name or name,
        metadata=metadata,
    )
    return WeightTensorHandle(
        name=rec.name,
        allocation_id=rec.id,
        byte_offset=0,
        nbytes=rec.nbytes,
        alignment=rec.alignment,
        dtype=dtype,
        shape=shape_tuple,
        data=None,
    )


def persistent_zeros(
    storage: CoreStorage,
    name: str,
    shape: Sequence[int],
    dtype: str,
    *,
    alignment: int = INGOT_PAGE_ALIGN_BYTES,
    allocate_host_data: bool = True,
    payload_name: str | None = None,
) -> WeightTensorHandle:
    """Reserve a zero-initialized ``PersistentWeights`` allocation."""
    shape_tuple = tuple(int(d) for d in shape)
    nbytes = dtype_nbytes(dtype, shape_tuple)
    rec = storage.allocate_persistent(
        name=name,
        nbytes=nbytes,
        alignment=alignment,
        dtype=dtype,
        shape=shape_tuple,
        payload_name=payload_name or name,
    )
    host_data: np.ndarray | None = None
    if allocate_host_data:
        host_data = np.zeros(nbytes, dtype=np.uint8)
    return WeightTensorHandle(
        name=rec.name,
        allocation_id=rec.id,
        byte_offset=0,
        nbytes=rec.nbytes,
        alignment=rec.alignment,
        dtype=dtype,
        shape=shape_tuple,
        data=host_data,
    )


def persistent_copy(
    storage: CoreStorage,
    name: str,
    array: np.ndarray,
    *,
    dtype: str | None = None,
    alignment: int = INGOT_PAGE_ALIGN_BYTES,
    payload_name: str | None = None,
) -> WeightTensorHandle:
    """Copy a NumPy array into a 16 KiB-aligned ``PersistentWeights`` allocation."""
    arr = np.ascontiguousarray(array)
    resolved_dtype = dtype or _NP_DTYPE_TO_STR.get(arr.dtype, str(arr.dtype))
    raw_bytes = arr.nbytes
    rec = storage.allocate_persistent(
        name=name,
        nbytes=raw_bytes,
        alignment=alignment,
        dtype=resolved_dtype,
        shape=tuple(int(d) for d in arr.shape),
        payload_name=payload_name or name,
    )
    return WeightTensorHandle(
        name=rec.name,
        allocation_id=rec.id,
        byte_offset=0,
        nbytes=raw_bytes,
        alignment=rec.alignment,
        dtype=resolved_dtype,
        shape=tuple(int(d) for d in arr.shape),
        data=arr.copy(),
    )


class CheckpointContractError(ValueError):
    """Raised when a safetensors checkpoint violates framing, alignment, or quant contracts."""


@dataclass(frozen=True, slots=True)
class SafetensorsTensorMeta:
    """Header metadata for one tensor inside a safetensors file (zero data materialized)."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    data_start: int
    data_end: int
    file_path: Path
    header_data_offset: int

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_start

    @property
    def absolute_file_offset(self) -> int:
        return self.header_data_offset + self.data_start


def validate_quant_contract_shapes(
    *,
    bits: int,
    group_size: int,
    weight_shape: Sequence[int],
    scales_shape: Sequence[int],
    in_features: int | None = None,
    biases_shape: Sequence[int] | None = None,
    tensor_names: Sequence[str] = (),
) -> tuple[int, int]:
    """Refute declared quantization metadata against safetensors shapes.

    Enforces ``bits * group_size == 32 * w_cols / scales_cols`` in exact integer math,
    rejects ``.g_idx``, and disambiguates against ``in_features`` when provided.
    Returns ``(out_features, in_features)``.
    """
    for name in tensor_names:
        if name == "g_idx" or name.endswith(".g_idx"):
            raise CheckpointContractError(
                f"Unsupported GPTQ activation-order tensor {name!r} (.g_idx is rejected)"
            )
    if bits not in VALID_QUANT_BITS:
        raise CheckpointContractError(f"Unsupported quant bits {bits}")
    if group_size not in VALID_QUANT_GROUPS:
        raise CheckpointContractError(f"Unsupported quant group_size {group_size}")
    if len(weight_shape) != 2 or len(scales_shape) != 2:
        raise CheckpointContractError(
            f"Expected 2D weight & scale tensors, got {tuple(weight_shape)} and {tuple(scales_shape)}"
        )

    n_w, w_cols = int(weight_shape[0]), int(weight_shape[1])
    n_s, scales_cols = int(scales_shape[0]), int(scales_shape[1])
    if n_w <= 0 or w_cols <= 0 or n_s <= 0 or scales_cols <= 0:
        raise CheckpointContractError("Weight and scale dimensions must be positive")
    if n_w != n_s:
        raise CheckpointContractError(f"Row count mismatch: weight={n_w} vs scales={n_s}")
    if biases_shape is not None and tuple(biases_shape) != (n_s, scales_cols):
        raise CheckpointContractError(
            f"biases_shape {tuple(biases_shape)} != scales_shape {(n_s, scales_cols)}"
        )

    if (32 * w_cols) % scales_cols != 0 or bits * group_size * scales_cols != 32 * w_cols:
        raise CheckpointContractError(
            f"Quant contract mismatch: bits*group={bits}*{group_size}={bits * group_size} "
            f"!= 32*w_cols/scales_cols=32*{w_cols}/{scales_cols}"
        )
    if (32 * w_cols) % bits != 0:
        raise CheckpointContractError(
            f"32 * w_cols ({32 * w_cols}) is not divisible by bits ({bits})"
        )
    inferred_k = (32 * w_cols) // bits
    if inferred_k != scales_cols * group_size:
        raise CheckpointContractError(
            f"Inconsistent K: from weights={inferred_k}, from scales={scales_cols * group_size}"
        )
    if in_features is not None and inferred_k != in_features:
        raise CheckpointContractError(
            f"Declared bits={bits}, group_size={group_size} implies K={inferred_k}, "
            f"disagreeing with config.json in_features={in_features}"
        )
    return n_w, inferred_k


def _parse_safetensors_file_header(
    path: Path,
    *,
    is_ingot_core: bool = False,
    require_16k_alignment: bool = False,
) -> tuple[dict[str, SafetensorsTensorMeta], dict[str, str]]:
    """Read and strictly validate a safetensors header without reading tensor payloads."""
    file_size = path.stat().st_size
    if file_size < 8:
        raise CheckpointContractError(f"{path}: shorter than 8-byte safetensors header prefix")
    with path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        max_header = INGOT_MAX_HEADER_BYTES if is_ingot_core else SAFETENSORS_MAX_HEADER_BYTES
        if header_len == 0 or header_len > max_header:
            raise CheckpointContractError(
                f"{path}: header_len {header_len} outside (0, {max_header}]"
            )
        data_offset = 8 + header_len
        if data_offset > file_size:
            raise CheckpointContractError(
                f"{path}: header end {data_offset} exceeds file size {file_size}"
            )
        if require_16k_alignment and (data_offset % INGOT_PAGE_ALIGN_BYTES) != 0:
            raise CheckpointContractError(
                f"{path}: ingot header end {data_offset} is not 16 KiB aligned"
            )
        raw_header = f.read(header_len)

    try:
        parsed = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointContractError(f"{path}: malformed safetensors JSON header: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CheckpointContractError(f"{path}: safetensors JSON header must be an object")

    payload_size = file_size - data_offset
    metadata: dict[str, str] = {}
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, SafetensorsTensorMeta] = {}

    for name, entry in parsed.items():
        if name == "__metadata__":
            if isinstance(entry, dict):
                metadata = {str(k): str(v) for k, v in entry.items()}
            continue
        if not isinstance(entry, dict) or "data_offsets" not in entry:
            raise CheckpointContractError(f"{path}: tensor {name!r} missing data_offsets")
        offsets = entry["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise CheckpointContractError(f"{path}: tensor {name!r} invalid data_offsets")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_size:
            raise CheckpointContractError(
                f"{path}: tensor {name!r} bounds [{start}, {end}] outside payload {payload_size}"
            )
        if require_16k_alignment and not name.startswith("align."):
            if (data_offset + start) % INGOT_PAGE_ALIGN_BYTES != 0:
                raise CheckpointContractError(
                    f"{path}: ingot tensor {name!r} absolute offset {data_offset + start} not 16 KiB aligned"
                )
        shape = tuple(int(d) for d in entry.get("shape", ()))
        dtype = str(entry.get("dtype", "U8"))
        spans.append((start, end, name))
        tensors[name] = SafetensorsTensorMeta(
            name=name,
            dtype=dtype,
            shape=shape,
            data_start=start,
            data_end=end,
            file_path=path,
            header_data_offset=data_offset,
        )

    spans.sort(key=lambda s: (s[0], s[1]))
    cursor = 0
    for start, end, name in spans:
        if start < cursor:
            raise CheckpointContractError(
                f"{path}: overlapping tensor {name!r} (start={start} < prev_end={cursor})"
            )
        if start > cursor:
            raise CheckpointContractError(
                f"{path}: gap in safetensors payload before {name!r} (expected {cursor}, got {start})"
            )
        cursor = end
    if cursor != payload_size:
        raise CheckpointContractError(
            f"{path}: trailing unreferenced payload bytes ({cursor} != {payload_size})"
        )

    return tensors, metadata


class DirectWeightLoader:
    """Lazy safetensors checkpoint reader with strict header & quant contract checks.

    Reads only JSON headers at open time (zero GPU access, zero full-checkpoint
    RAM spike) and reads individual tensors on demand via exact file seeks.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        is_ingot_core: bool = False,
        require_16k_alignment: bool = False,
    ) -> None:
        self.root = Path(checkpoint_path)
        self.is_ingot_core = is_ingot_core
        self.require_16k_alignment = require_16k_alignment
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, str] = {}
        self._tensors: dict[str, SafetensorsTensorMeta] = {}
        self._shard_files: list[Path] = []
        self._load_index()

    def _load_index(self) -> None:
        if not self.root.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.root}")

        if self.root.is_file():
            self._shard_files = [self.root]
            cfg_path = self.root.parent / "config.json"
            if cfg_path.is_file():
                self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        else:
            cfg_path = self.root / "config.json"
            if cfg_path.is_file():
                self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
            index_path = self.root / "model.safetensors.index.json"
            if index_path.is_file():
                index_data = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index_data.get("weight_map", {})
                shard_names = sorted(set(weight_map.values()))
                self._shard_files = [self.root / s for s in shard_names]
            else:
                self._shard_files = sorted(self.root.glob("*.safetensors"))

        if not self._shard_files:
            raise CheckpointContractError(f"No .safetensors files found under {self.root}")

        for shard in self._shard_files:
            if not shard.is_file():
                raise FileNotFoundError(f"Missing safetensors shard: {shard}")
            tensors, meta = _parse_safetensors_file_header(
                shard,
                is_ingot_core=self.is_ingot_core,
                require_16k_alignment=self.require_16k_alignment,
            )
            self.metadata.update(meta)
            for name, info in tensors.items():
                if name in self._tensors:
                    raise CheckpointContractError(f"Duplicate tensor {name!r} across shards")
                self._tensors[name] = info

        # Hard reject any .g_idx activation-order tensor immediately.
        for name in self._tensors:
            if name == "g_idx" or name.endswith(".g_idx"):
                raise CheckpointContractError(
                    f"Checkpoint contains forbidden GPTQ activation-order tensor {name!r}"
                )

    def __enter__(self) -> DirectWeightLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors.keys()))

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_info(self, name: str) -> SafetensorsTensorMeta:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.root}")
        return self._tensors[name]

    def total_payload_bytes(self) -> int:
        return sum(t.nbytes for t in self._tensors.values())

    def validate_config_quant_contract(self) -> dict[str, Any]:
        """Validate ``config.json`` quantization metadata against actual tensor shapes."""
        qcfg = self.config.get("quantization") or self.config.get("quantization_config")
        if not isinstance(qcfg, Mapping):
            return {"quantized": False, "validated_pairs": 0}

        bits = qcfg.get("bits")
        group_size = qcfg.get("group_size")
        if bits is None or group_size is None:
            return {"quantized": True, "validated_pairs": 0, "quantization_config": dict(qcfg)}

        validated = 0
        for name, info in self._tensors.items():
            if not name.endswith(".scales"):
                continue
            prefix = name[: -len(".scales")]
            weight_name = f"{prefix}.weight"
            if weight_name not in self._tensors:
                continue
            w_info = self._tensors[weight_name]
            bias_name = f"{prefix}.biases"
            b_shape = self._tensors[bias_name].shape if bias_name in self._tensors else None
            validate_quant_contract_shapes(
                bits=int(bits),
                group_size=int(group_size),
                weight_shape=w_info.shape,
                scales_shape=info.shape,
                biases_shape=b_shape,
                tensor_names=tuple(self._tensors.keys()),
            )
            validated += 1
        return {
            "quantized": True,
            "bits": int(bits),
            "group_size": int(group_size),
            "validated_pairs": validated,
        }

    def get_tensor_bytes(self, name: str) -> bytes:
        """Lazily read exact raw bytes for one tensor without loading the rest of the shard."""
        info = self.tensor_info(name)
        with info.file_path.open("rb") as f:
            f.seek(info.absolute_file_offset)
            data = f.read(info.nbytes)
        if len(data) != info.nbytes:
            raise CheckpointContractError(
                f"Short read for tensor {name!r}: expected {info.nbytes} B, got {len(data)} B"
            )
        return data

    def get_tensor(self, name: str) -> np.ndarray:
        """Lazily read one tensor into a contiguous NumPy array."""
        info = self.tensor_info(name)
        raw = self.get_tensor_bytes(name)
        np_dtype = _ST_DTYPE_TO_NP.get(info.dtype)
        if np_dtype is None:
            raise CheckpointContractError(
                f"Unsupported safetensors dtype {info.dtype!r} for tensor {name!r}"
            )
        arr = np.frombuffer(raw, dtype=np_dtype)
        if info.shape:
            return arr.reshape(info.shape).copy()
        return arr.copy()


__all__ = [
    "CheckpointContractError",
    "DTYPE_ITEMSIZE",
    "DirectWeightLoader",
    "INGOT_MAX_HEADER_BYTES",
    "SAFETENSORS_MAX_HEADER_BYTES",
    "SafetensorsTensorMeta",
    "WeightTensorHandle",
    "dtype_nbytes",
    "is_weight_container",
    "iter_weight_handles",
    "persistent_copy",
    "persistent_empty",
    "persistent_zeros",
    "total_weight_bytes",
    "validate_quant_contract_shapes",
    "weight_container",
]
