"""Strict, lazy mmap HuggingFace ``.safetensors`` checkpoint loader.

Validates every shard with zero payload materialization at open time:
- 100 MiB standard safetensors header cap (``100 * 1024 * 1024`` bytes).
- Gap-free, non-overlapping ``[start, end)`` spans covering the payload exactly.
- Exact ``prod(shape) * itemsize[dtype] == end - start`` byte-length match.
- Exact file-size match (rejects truncated files and trailing garbage).
- Single-file ``model.safetensors`` and sharded ``model.safetensors.index.json``.
- Lazy per-shard ``mmap`` reads yielding individual tensors on demand (with
  ``BF16 -> float32`` and raw ``uint16`` accessors) plus auxiliary config/tokenizer discovery.
"""

from __future__ import annotations

import json
import math
import mmap
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from smelt.preparation.loaders.quant_pack import bf16_u16_to_f32
from smelt.preparation.persistent import CheckpointContractError

SAFETENSORS_STANDARD_HEADER_CAP_BYTES: int = 100 * 1024 * 1024  # 100 MiB

SAFETENSORS_DTYPE_ITEMSIZE: dict[str, int] = {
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

_SAFETENSORS_DTYPE_TO_NP: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype(np.bool_),
    "U8": np.dtype(np.uint8),
    "I8": np.dtype(np.int8),
    "F8_E4M3": np.dtype(np.uint8),
    "F8_E5M2": np.dtype(np.uint8),
    "BF16": np.dtype("<u2"),  # Raw IEEE-754 BF16 bits stored as little-endian uint16
    "F16": np.dtype("<f2"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "F32": np.dtype("<f4"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "F64": np.dtype("<f8"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
}

AUXILIARY_FILE_NAMES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
)


@dataclass(frozen=True, slots=True)
class LoadedTensorMeta:
    """Unified header metadata for one tensor inside a checkpoint (no payload loaded)."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    file_path: Path
    byte_offset: int
    quant_type: str | None = None


def validate_safetensors_header(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> tuple[dict[str, LoadedTensorMeta], dict[str, str]]:
    """Strictly validate one ``.safetensors`` file header and framing bounds.

    Checks:
    1. File size >= 8 and ``0 < header_len <= max_header_bytes`` (100 MiB standard cap).
    2. ``8 + header_len <= file_size`` and header is valid UTF-8 JSON object.
    3. Every tensor entry has a known dtype, non-negative integer shape, valid
       ``[start, end)`` data_offsets within ``[0, payload_size]``, and exact
       ``(end - start) == prod(shape) * itemsize[dtype]``.
    4. All spans form a gap-free, non-overlapping partition of ``[0, payload_size]``,
       guaranteeing exact file-size match (no truncation, no trailing bytes).
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Safetensors file does not exist: {file_path}")

    file_size = file_path.stat().st_size
    if file_size < 8:
        raise CheckpointContractError(
            f"{file_path}: file size {file_size} B is shorter than 8-byte safetensors header length"
        )

    with file_path.open("rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        if header_len == 0 or header_len > max_header_bytes:
            raise CheckpointContractError(
                f"{file_path}: safetensors header length {header_len} B outside "
                f"(0, {max_header_bytes}] (100 MiB cap)"
            )
        data_offset = 8 + header_len
        if data_offset > file_size:
            raise CheckpointContractError(
                f"{file_path}: truncated file — header ends at {data_offset} B > file size {file_size} B"
            )
        raw_header = f.read(header_len)

    if len(raw_header) != header_len:
        raise CheckpointContractError(
            f"{file_path}: short header read ({len(raw_header)} != {header_len})"
        )

    try:
        parsed = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointContractError(f"{file_path}: malformed safetensors JSON header: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CheckpointContractError(f"{file_path}: safetensors JSON header must be an object")

    payload_size = file_size - data_offset
    metadata: dict[str, str] = {}
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, LoadedTensorMeta] = {}

    for name, entry in parsed.items():
        if name == "__metadata__":
            if not isinstance(entry, dict):
                raise CheckpointContractError(
                    f"{file_path}: __metadata__ must be a JSON object"
                )
            metadata = {str(k): str(v) for k, v in entry.items()}
            continue

        if not isinstance(entry, dict):
            raise CheckpointContractError(f"{file_path}: tensor {name!r} header entry must be an object")
        for req_key in ("dtype", "shape", "data_offsets"):
            if req_key not in entry:
                raise CheckpointContractError(
                    f"{file_path}: tensor {name!r} missing required header field {req_key!r}"
                )

        dtype = entry["dtype"]
        if not isinstance(dtype, str) or dtype not in SAFETENSORS_DTYPE_ITEMSIZE:
            raise CheckpointContractError(
                f"{file_path}: tensor {name!r} has unsupported safetensors dtype {dtype!r}"
            )

        raw_shape = entry["shape"]
        if not isinstance(raw_shape, list):
            raise CheckpointContractError(f"{file_path}: tensor {name!r} shape must be a list")
        shape_list: list[int] = []
        for dim in raw_shape:
            if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
                raise CheckpointContractError(
                    f"{file_path}: tensor {name!r} has invalid shape dimension {dim!r}"
                )
            shape_list.append(dim)
        shape = tuple(shape_list)

        offsets = entry["data_offsets"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not isinstance(offsets[0], int)
            or isinstance(offsets[0], bool)
            or not isinstance(offsets[1], int)
            or isinstance(offsets[1], bool)
        ):
            raise CheckpointContractError(
                f"{file_path}: tensor {name!r} has invalid data_offsets {offsets!r}"
            )
        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > payload_size:
            raise CheckpointContractError(
                f"{file_path}: tensor {name!r} bounds [{start}, {end}) outside payload [0, {payload_size})"
            )

        expected_nbytes = math.prod(shape) * SAFETENSORS_DTYPE_ITEMSIZE[dtype]
        actual_nbytes = end - start
        if actual_nbytes != expected_nbytes:
            raise CheckpointContractError(
                f"{file_path}: tensor {name!r} byte length mismatch for {dtype}{list(shape)} "
                f"(expected {expected_nbytes} B, got {actual_nbytes} B)"
            )

        spans.append((start, end, name))
        tensors[name] = LoadedTensorMeta(
            name=name,
            dtype=dtype,
            shape=shape,
            nbytes=actual_nbytes,
            file_path=file_path,
            byte_offset=data_offset + start,
        )

    spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in spans:
        if start < cursor:
            raise CheckpointContractError(
                f"{file_path}: overlapping tensor {name!r} (start={start} < previous end={cursor})"
            )
        if start > cursor:
            raise CheckpointContractError(
                f"{file_path}: gap in safetensors payload before {name!r} "
                f"(expected offset {cursor}, got {start})"
            )
        cursor = end

    if cursor != payload_size:
        raise CheckpointContractError(
            f"{file_path}: file size mismatch — tensor spans end at {cursor} B "
            f"but payload is {payload_size} B"
        )

    return tensors, metadata


def discover_auxiliary_files(directory: Path) -> dict[str, Path]:
    """Discover standard HuggingFace config/tokenizer/template files in ``directory``."""
    found: dict[str, Path] = {}
    if not directory.is_dir():
        return found
    for filename in AUXILIARY_FILE_NAMES:
        candidate = directory / filename
        if candidate.is_file():
            found[filename] = candidate
    return found


class HFSafetensorsLoader:
    """Lazy ``mmap`` reader for single-file or sharded HuggingFace ``.safetensors`` checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    ) -> None:
        self.root = Path(checkpoint_path)
        self.max_header_bytes = max_header_bytes
        if not self.root.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.root}")

        self._shard_files: list[Path] = []
        self._tensors: dict[str, LoadedTensorMeta] = {}
        self.metadata: dict[str, str] = {}
        self._mmaps: dict[Path, tuple[BinaryIO, mmap.mmap]] = {}
        self._closed: bool = False

        aux_dir = self.root.parent if self.root.is_file() else self.root
        self.auxiliary_files: dict[str, Path] = discover_auxiliary_files(aux_dir)
        self.config_path: Path | None = self.auxiliary_files.get("config.json")
        self.tokenizer_path: Path | None = self.auxiliary_files.get("tokenizer.json")
        self.tokenizer_config_path: Path | None = self.auxiliary_files.get("tokenizer_config.json")
        self.chat_template_path: Path | None = self.auxiliary_files.get("chat_template.jinja")
        self.config: dict[str, Any] = {}
        if self.config_path is not None:
            try:
                cfg_obj = json.loads(self.config_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CheckpointContractError(
                    f"Malformed config.json at {self.config_path}: {exc}"
                ) from exc
            if not isinstance(cfg_obj, dict):
                raise CheckpointContractError(f"{self.config_path} must contain a JSON object")
            self.config = cfg_obj

        self._index_shards()

    def _index_shards(self) -> None:
        expected_weight_map: dict[str, Path] | None = None

        if self.root.is_file():
            self._shard_files = [self.root]
        else:
            index_path = self.root / "model.safetensors.index.json"
            if index_path.is_file():
                try:
                    index_data = json.loads(index_path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise CheckpointContractError(
                        f"Malformed index file {index_path}: {exc}"
                    ) from exc
                if not isinstance(index_data, dict) or not isinstance(
                    index_data.get("weight_map"), dict
                ):
                    raise CheckpointContractError(
                        f"{index_path}: expected JSON object with 'weight_map' mapping"
                    )
                weight_map = index_data["weight_map"]
                if not weight_map:
                    raise CheckpointContractError(f"{index_path}: empty weight_map")

                resolved_root = self.root.resolve()
                expected_weight_map = {}
                shard_set: dict[Path, None] = {}
                for tensor_name, shard_rel in weight_map.items():
                    if not isinstance(tensor_name, str) or not isinstance(shard_rel, str):
                        raise CheckpointContractError(
                            f"{index_path}: invalid weight_map entry ({tensor_name!r}: {shard_rel!r})"
                        )
                    shard_path = (self.root / shard_rel).resolve()
                    try:
                        shard_path.relative_to(resolved_root)
                    except ValueError as exc:
                        raise CheckpointContractError(
                            f"{index_path}: shard path {shard_rel!r} escapes checkpoint directory"
                        ) from exc
                    if not shard_path.is_file():
                        raise FileNotFoundError(
                            f"Missing shard referenced by {index_path}: {shard_path}"
                        )
                    expected_weight_map[tensor_name] = shard_path
                    shard_set[shard_path] = None
                self._shard_files = sorted(shard_set.keys())
            else:
                single = self.root / "model.safetensors"
                if single.is_file():
                    self._shard_files = [single]
                else:
                    self._shard_files = sorted(self.root.glob("*.safetensors"))

        if not self._shard_files:
            raise CheckpointContractError(f"No .safetensors files found under {self.root}")

        for shard in self._shard_files:
            shard_tensors, shard_meta = validate_safetensors_header(
                shard, max_header_bytes=self.max_header_bytes
            )
            self.metadata.update(shard_meta)
            for name, meta in shard_tensors.items():
                if name in self._tensors:
                    raise CheckpointContractError(
                        f"Duplicate tensor {name!r} found across shards ({self._tensors[name].file_path} and {shard})"
                    )
                self._tensors[name] = meta

        if expected_weight_map is not None:
            for tensor_name, expected_shard in expected_weight_map.items():
                if tensor_name not in self._tensors:
                    raise CheckpointContractError(
                        f"Index references tensor {tensor_name!r} in {expected_shard.name}, "
                        f"but it is missing from the shard header"
                    )
                if self._tensors[tensor_name].file_path.resolve() != expected_shard:
                    raise CheckpointContractError(
                        f"Index maps tensor {tensor_name!r} to {expected_shard.name}, "
                        f"but it was found in {self._tensors[tensor_name].file_path.name}"
                    )

    def _get_mmap(self, shard_path: Path) -> mmap.mmap:
        if self._closed:
            raise RuntimeError("HFSafetensorsLoader is closed")
        entry = self._mmaps.get(shard_path)
        if entry is None:
            f = shard_path.open("rb")
            try:
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except Exception:
                f.close()
                raise
            self._mmaps[shard_path] = (f, mm)
            return mm
        return entry[1]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for f, mm in self._mmaps.values():
            try:
                mm.close()
            finally:
                f.close()
        self._mmaps.clear()

    def __enter__(self) -> HFSafetensorsLoader:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def shard_files(self) -> tuple[Path, ...]:
        return tuple(self._shard_files)

    def tensor_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tensors.keys()))

    def has_tensor(self, name: str) -> bool:
        return name in self._tensors

    def tensor_meta(self, name: str) -> LoadedTensorMeta:
        if name not in self._tensors:
            raise KeyError(f"Tensor {name!r} not found in checkpoint {self.root}")
        return self._tensors[name]

    def iter_tensor_meta(self) -> Iterator[LoadedTensorMeta]:
        for name in self.tensor_names():
            yield self._tensors[name]

    def total_payload_bytes(self) -> int:
        return sum(meta.nbytes for meta in self._tensors.values())

    def get_tensor_bytes(self, name: str) -> bytes:
        """Lazily read exact raw bytes for one tensor from its mmapped shard."""
        meta = self.tensor_meta(name)
        if meta.nbytes == 0:
            return b""
        mm = self._get_mmap(meta.file_path)
        start = meta.byte_offset
        end = start + meta.nbytes
        return bytes(mm[start:end])

    def get_bf16_raw(self, name: str) -> np.ndarray:
        """Return raw ``uint16`` IEEE-754 BF16 payload for a ``BF16`` tensor."""
        meta = self.tensor_meta(name)
        if meta.dtype != "BF16":
            raise TypeError(f"Expected BF16 tensor for {name!r}, got dtype {meta.dtype!r}")
        return self.get_tensor(name, as_float32=False)

    def get_tensor(self, name: str, *, as_float32: bool = False) -> np.ndarray:
        """Lazily read one tensor into a contiguous NumPy array.

        For ``BF16`` tensors: returns raw ``uint16`` when ``as_float32=False``,
        or exact ``float32`` when ``as_float32=True``.
        """
        meta = self.tensor_meta(name)
        np_dtype = _SAFETENSORS_DTYPE_TO_NP[meta.dtype]
        count = math.prod(meta.shape)
        if count == 0:
            base = np.empty(meta.shape, dtype=np_dtype)
        else:
            mm = self._get_mmap(meta.file_path)
            view = np.frombuffer(mm, dtype=np_dtype, count=count, offset=meta.byte_offset)
            base = view.reshape(meta.shape).copy()

        if as_float32:
            if meta.dtype == "BF16":
                return bf16_u16_to_f32(base)
            return base.astype(np.float32, copy=False)
        return base

    def get_tensor_f32(self, name: str) -> np.ndarray:
        """Lazily read one tensor converted to ``float32`` (handles ``BF16`` bit-exactly)."""
        return self.get_tensor(name, as_float32=True)

    def iter_tensors(
        self,
        names: Iterable[str] | None = None,
        *,
        as_float32: bool = False,
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Lazily yield ``(name, array)`` one tensor at a time without full-checkpoint materialization."""
        target_names = self.tensor_names() if names is None else names
        for name in target_names:
            yield name, self.get_tensor(name, as_float32=as_float32)


def open_hf_safetensors(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> HFSafetensorsLoader:
    """Open a single-file or sharded HuggingFace ``.safetensors`` checkpoint lazily."""
    return HFSafetensorsLoader(path, max_header_bytes=max_header_bytes)


__all__ = [
    "AUXILIARY_FILE_NAMES",
    "HFSafetensorsLoader",
    "LoadedTensorMeta",
    "SAFETENSORS_DTYPE_ITEMSIZE",
    "SAFETENSORS_STANDARD_HEADER_CAP_BYTES",
    "discover_auxiliary_files",
    "open_hf_safetensors",
    "validate_safetensors_header",
]
