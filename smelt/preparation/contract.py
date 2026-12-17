"""Complete ``ServingContract`` / ``PreparedContract`` builder, validator, and wire encoder.

Produces both canonical JSON-serializable dicts and exact Protobuf wire bytes
compatible 1:1 with ``superalloy-ingot`` (``ingot/proto/runtime_core.proto``):
- 3 independent version domains: ``execution_abi`` (6, descriptive),
  ``model_contract_version`` (1..3), ``payload_format_version`` (2).
- Mandatory non-null ``VisionCapacity`` (all-zeros with empty ``patch_capacities``
  for text-only cores).
- Model-card ``DefaultSamplingParameters`` (``temperature > 0.0`` enforced).
- 4 independent typed frontend enum selectors (enum ``0`` rejected when set).
- ``ContinuationPoolLayout``, ``CacheGeometry``, ``CompletionTokenCapacity``
  (default ``8``), and ``RebuildManifest`` (``reproduction_args``).
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from smelt.components.capacity import (
    DEFAULT_COMPLETION_TOKEN_CAPACITY,
    MIN_CACHED_TOKENS_PER_REQUEST,
    ProgramKind,
    VisionCapacity,
)
from smelt.components.sampling import DefaultSamplingParameters
from smelt.components.state import ContinuationPoolLayout
from smelt.preparation.core_storage import STATE_ALIGN_BYTES, CoreStorage
from smelt.preparation.programs import (
    ArgBindingKind,
    ProgramCatalog,
    RecordedProgram,
    TensorDescRecord,
)
from smelt.preparation.speculative import SpeculativeContractSpec

EXECUTION_ABI_VERSION: int = 6
MODEL_CONTRACT_VERSION: int = 3
SUPPORTED_MODEL_CONTRACT_VERSIONS: frozenset[int] = frozenset({1, 2, 3})
PAYLOAD_FORMAT_VERSION: int = 2
VALID_PAGE_TOKENS: frozenset[int] = frozenset({16, 32, 64, 128, 256})


class ToolParserKind(IntEnum):
    UNSPECIFIED = 0
    XML_FUNCTION_CALL = 1
    ARGUMENT_TAGS = 2
    DSML = 3
    XTML = 4
    MINIMAX_XML = 5
    CALL_BLOCK = 6
    ATEM = 7
    TML_JSON = 8


class ReasoningParserKind(IntEnum):
    UNSPECIFIED = 0
    THINK_TAGS = 1
    XTML_THINK = 2
    MM_THINK = 3
    CHANNEL_THOUGHT = 4
    RECIPIENT_HEADERS = 5
    CONTENT_HEADERS = 6


class ImagePreprocessorKind(IntEnum):
    UNSPECIFIED = 0
    STANDARD_RGB_RESIZE = 1
    DYNAMIC_PATCH_GRID = 2
    ROW_MAJOR_GRID = 3
    PATCH_MERGE = 4
    PADDED_GRID = 5


class ImageLayoutKind(IntEnum):
    UNSPECIFIED = 0
    PATCH_FLAT_NHWC = 1
    MERGED_SPATIAL_2X2 = 2
    BRACKETED_TOKENS = 3
    CLASS_TOKEN = 4


_PROGRAM_KIND_TO_PROTO: dict[ProgramKind, int] = {
    ProgramKind.INIT: 1,
    ProgramKind.RESTORE: 2,
    ProgramKind.SNAPSHOT: 3,
    ProgramKind.PREFILL: 4,
    ProgramKind.TERMINAL_PREFILL: 5,
    ProgramKind.SCORED_PREFILL: 6,
    ProgramKind.DECODE: 7,
    ProgramKind.SPECULATIVE: 8,
    ProgramKind.MIXED: 9,
    ProgramKind.RESUME: 10,
    ProgramKind.VISION: 11,
    ProgramKind.STARTUP_TUNING: 12,
}

_TENSOR_DTYPE_TO_PROTO: dict[str, int] = {
    "bf16": 1,
    "fp16": 2,
    "fp32": 3,
    "fp8_e4m3": 4,
    "fp4_e2m1": 5,
    "int8": 6,
    "i8": 6,
    "int4": 7,
    "int2": 8,
    "ue8m0": 9,
    "int32": 10,
    "i32": 10,
    "int64": 11,
    "i64": 11,
    "uint32": 12,
    "u32": 12,
}


@dataclass(frozen=True, slots=True)
class VocabContract:
    vocabulary: int
    input_vocabulary: int
    eos_token_ids: tuple[int, ...] = ()
    rejected_tokens: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.vocabulary <= 0 or self.input_vocabulary <= 0:
            raise ValueError("VocabContract vocabulary and input_vocabulary must be > 0")
        for tid in self.eos_token_ids:
            if tid < 0 or tid >= self.vocabulary:
                raise ValueError(f"eos_token_id {tid} out of range [0, {self.vocabulary})")
        for tid in self.rejected_tokens:
            if tid < 0 or tid >= self.vocabulary:
                raise ValueError(f"rejected_token {tid} out of range [0, {self.vocabulary})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocabulary": self.vocabulary,
            "input_vocabulary": self.input_vocabulary,
            "eos_token_ids": list(self.eos_token_ids),
            "rejected_tokens": list(self.rejected_tokens),
        }


@dataclass(frozen=True, slots=True)
class ToolParserContract:
    kind: ToolParserKind
    wrapping_newlines: int = 0
    tag_separator: str = ""

    def validate(self) -> None:
        if self.kind == ToolParserKind.UNSPECIFIED:
            raise ValueError("ToolParserKind.UNSPECIFIED (0) is forbidden")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": int(self.kind),
            "kind_name": self.kind.name,
            "wrapping_newlines": self.wrapping_newlines,
            "tag_separator": self.tag_separator,
        }


@dataclass(frozen=True, slots=True)
class ReasoningParserContract:
    kind: ReasoningParserKind
    open_tag: str = "<think>"
    close_tag: str = "</think>"
    wrapping_newlines: int = 0
    terminal_markers: tuple[str, ...] = ()

    def validate(self) -> None:
        if self.kind == ReasoningParserKind.UNSPECIFIED:
            raise ValueError("ReasoningParserKind.UNSPECIFIED (0) is forbidden")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": int(self.kind),
            "kind_name": self.kind.name,
            "open": self.open_tag,
            "close": self.close_tag,
            "wrapping_newlines": self.wrapping_newlines,
            "terminal_markers": list(self.terminal_markers),
        }


@dataclass(frozen=True, slots=True)
class FrontendContract:
    """Four independent typed frontend selectors (enum 0 rejected whenever configured)."""

    tools: ToolParserContract | None = None
    reasoning: ReasoningParserContract | None = None
    image_preprocessor: ImagePreprocessorKind | None = None
    image_layout: ImageLayoutKind | None = None
    position_dimensions: int = 1
    assistant_marker: str = ""
    message_end_markers: tuple[str, ...] = ()

    def validate(self, *, vision_enabled: bool = False) -> None:
        if self.tools is not None:
            self.tools.validate()
        if self.reasoning is not None:
            self.reasoning.validate()
        if self.image_preprocessor is not None:
            if self.image_preprocessor == ImagePreprocessorKind.UNSPECIFIED:
                raise ValueError("ImagePreprocessorKind.UNSPECIFIED (0) is forbidden")
        if self.image_layout is not None:
            if self.image_layout == ImageLayoutKind.UNSPECIFIED:
                raise ValueError("ImageLayoutKind.UNSPECIFIED (0) is forbidden")
        if vision_enabled:
            if self.image_preprocessor is None or self.image_layout is None:
                raise ValueError(
                    "Vision-enabled cores must declare both image_preprocessor and image_layout"
                )
        if self.position_dimensions <= 0:
            raise ValueError("position_dimensions must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": self.tools.to_dict() if self.tools is not None else None,
            "reasoning": self.reasoning.to_dict() if self.reasoning is not None else None,
            "image_preprocessor": (
                int(self.image_preprocessor) if self.image_preprocessor is not None else None
            ),
            "image_layout": int(self.image_layout) if self.image_layout is not None else None,
            "position_dimensions": self.position_dimensions,
            "assistant_marker": self.assistant_marker,
            "message_end_markers": list(self.message_end_markers),
        }


@dataclass(frozen=True, slots=True)
class PagePlaneContract:
    name: str
    unit_bytes: int

    def validate(self) -> None:
        if not self.name:
            raise ValueError("PagePlaneContract.name must be non-empty")
        if self.unit_bytes <= 0 or (self.unit_bytes % STATE_ALIGN_BYTES) != 0:
            raise ValueError(
                f"PagePlaneContract {self.name!r} unit_bytes ({self.unit_bytes}) must be "
                f"a positive multiple of {STATE_ALIGN_BYTES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "unit_bytes": self.unit_bytes}


@dataclass(frozen=True, slots=True)
class CacheGeometryContract:
    page_tokens: int
    planes: tuple[PagePlaneContract, ...]
    row_plane_name: str = "continuation_pool"
    row_bytes: int = 256

    def validate(self) -> None:
        if self.page_tokens not in VALID_PAGE_TOKENS:
            raise ValueError(f"page_tokens ({self.page_tokens}) not in {sorted(VALID_PAGE_TOKENS)}")
        if not self.planes:
            raise ValueError("CacheGeometryContract requires at least one KV page plane")
        seen: set[str] = set()
        for plane in self.planes:
            plane.validate()
            if plane.name in seen:
                raise ValueError(f"Duplicate KV page plane name: {plane.name!r}")
            seen.add(plane.name)
        if not self.row_plane_name:
            raise ValueError("row_plane_name must be non-empty")
        if self.row_bytes <= 0 or (self.row_bytes % STATE_ALIGN_BYTES) != 0:
            raise ValueError(f"row_bytes ({self.row_bytes}) must be a positive multiple of 256")

    @property
    def bytes_per_page_total(self) -> int:
        return sum(p.unit_bytes for p in self.planes)

    def plane_fingerprint_hex(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        h.update(f"pt={self.page_tokens}|row={self.row_plane_name}:{self.row_bytes}|".encode("ascii"))
        for p in self.planes:
            h.update(f"{p.name}:{p.unit_bytes};".encode("ascii"))
        return h.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_tokens": self.page_tokens,
            "planes": [p.to_dict() for p in self.planes],
            "row_plane_name": self.row_plane_name,
            "row_bytes": self.row_bytes,
            "plane_fingerprint_hex": self.plane_fingerprint_hex(),
        }


@dataclass(frozen=True, slots=True)
class EmbeddingTableDesc:
    id: int
    name: str
    rows: int
    embedding_width: int
    scale_block: int = 0

    def validate(self) -> None:
        if self.id < 0 or not self.name or self.rows <= 0 or self.embedding_width <= 0:
            raise ValueError(f"Invalid EmbeddingTableDesc: {self}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "rows": self.rows,
            "embedding_width": self.embedding_width,
            "scale_block": self.scale_block,
        }


@dataclass(frozen=True, slots=True)
class RebuildManifest:
    """Exact deterministic provenance for reproducing an exported ingot core (zero env toggles)."""

    reproduction_args: tuple[str, ...]
    recipe_name: str
    arm_name: str
    model_id: str
    hardware_identity: str
    smelt_version: str = "0.1.0"
    grain_version: str = "0.1.0"
    msl_version: str = "4.1"

    def validate(self) -> None:
        if not self.recipe_name or not self.arm_name or not self.model_id:
            raise ValueError("RebuildManifest requires recipe_name, arm_name, and model_id")
        if not self.hardware_identity:
            raise ValueError("RebuildManifest requires hardware_identity")

    def to_dict(self) -> dict[str, Any]:
        return {
            "reproduction_args": list(self.reproduction_args),
            "recipe_name": self.recipe_name,
            "arm_name": self.arm_name,
            "model_id": self.model_id,
            "hardware_identity": self.hardware_identity,
            "smelt_version": self.smelt_version,
            "grain_version": self.grain_version,
            "msl_version": self.msl_version,
        }


@dataclass(slots=True)
class ServingContractSpec:
    """Complete validated ``ServingContract`` / ``PreparedContract``."""

    model_id: str
    identity: str
    vocab: VocabContract
    sampling_defaults: DefaultSamplingParameters
    vision: VisionCapacity
    frontend: FrontendContract
    cache_geometry: CacheGeometryContract
    continuation: ContinuationPoolLayout
    max_active: int
    max_sequence_tokens: int
    prefill_chunk_size: int
    page_tokens: int
    catalog: ProgramCatalog
    rebuild_manifest: RebuildManifest
    execution_abi: int = EXECUTION_ABI_VERSION
    model_contract_version: int = MODEL_CONTRACT_VERSION
    payload_format_version: int = PAYLOAD_FORMAT_VERSION
    completion_token_capacity: int = DEFAULT_COMPLETION_TOKEN_CAPACITY
    reserve_bytes: int | None = None
    embedding_tables: tuple[EmbeddingTableDesc, ...] = ()
    state_rows_per_request: int = 1
    vision_feature_slots: int = 0
    vision_features_per_request: int = 0
    speculative: SpeculativeContractSpec | None = None

    def resolved_completion_token_capacity(self) -> int:
        return (
            DEFAULT_COMPLETION_TOKEN_CAPACITY
            if self.completion_token_capacity == 0
            else self.completion_token_capacity
        )

    def validate(self, storage: CoreStorage | None = None) -> None:
        if not self.model_id or not self.identity:
            raise ValueError("ServingContractSpec requires non-empty model_id and identity")
        if self.model_contract_version not in SUPPORTED_MODEL_CONTRACT_VERSIONS:
            raise ValueError(
                f"model_contract_version {self.model_contract_version} not in "
                f"{sorted(SUPPORTED_MODEL_CONTRACT_VERSIONS)}"
            )
        if self.payload_format_version != PAYLOAD_FORMAT_VERSION:
            raise ValueError(
                f"payload_format_version must be {PAYLOAD_FORMAT_VERSION}, "
                f"got {self.payload_format_version}"
            )
        if self.vision is None:  # type: ignore[comparison-overlap]
            raise ValueError("VisionCapacity must be non-null even for text-only cores")
        self.vision.validate()
        self.vocab.validate()
        self.sampling_defaults.validate()
        self.frontend.validate(vision_enabled=self.vision.max_images_per_request > 0)
        self.cache_geometry.validate()
        self.continuation.validate()
        self.rebuild_manifest.validate()

        if self.max_active <= 0:
            raise ValueError("max_active must be > 0")
        if self.max_sequence_tokens < MIN_CACHED_TOKENS_PER_REQUEST:
            raise ValueError(
                f"max_sequence_tokens ({self.max_sequence_tokens}) must be >= {MIN_CACHED_TOKENS_PER_REQUEST}"
            )
        if self.prefill_chunk_size <= 0:
            raise ValueError("prefill_chunk_size must be > 0")
        if self.page_tokens != self.cache_geometry.page_tokens:
            raise ValueError(
                f"page_tokens ({self.page_tokens}) != cache_geometry.page_tokens ({self.cache_geometry.page_tokens})"
            )
        if self.completion_token_capacity < 0:
            raise ValueError("completion_token_capacity must be >= 0")
        if self.reserve_bytes is not None and self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be >= 0")
        if self.continuation.row_bytes != self.cache_geometry.row_bytes:
            raise ValueError(
                f"continuation.row_bytes ({self.continuation.row_bytes}) != "
                f"cache_geometry.row_bytes ({self.cache_geometry.row_bytes})"
            )
        for tbl in self.embedding_tables:
            tbl.validate()
        if self.speculative is not None:
            self.speculative.validate(
                completion_token_capacity=self.resolved_completion_token_capacity(),
                vocabulary=self.vocab.vocabulary,
            )
        if storage is not None:
            self.catalog.validate(storage, embedding_table_count=len(self.embedding_tables))
        else:
            for prog in self.catalog.programs:
                for tbl_idx in prog.embedding_tables:
                    if not self.embedding_tables or not (0 <= tbl_idx < len(self.embedding_tables)):
                        raise ValueError(
                            f"Program {prog.name!r} embedding_table index {tbl_idx} out of bounds"
                        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "identity": self.identity,
            "execution_abi": self.execution_abi,
            "model_contract_version": self.model_contract_version,
            "payload_format_version": self.payload_format_version,
            "vocab": self.vocab.to_dict(),
            "sampling_defaults": {
                "temperature": self.sampling_defaults.temperature,
                "top_p": self.sampling_defaults.top_p,
                "top_k": self.sampling_defaults.top_k,
                "min_p": self.sampling_defaults.min_p,
                "repetition_penalty": self.sampling_defaults.repetition_penalty,
                "presence_penalty": self.sampling_defaults.presence_penalty,
                "frequency_penalty": self.sampling_defaults.frequency_penalty,
                "temperature_bounds": (
                    {
                        "min": self.sampling_defaults.temperature_bounds.minimum,
                        "max": self.sampling_defaults.temperature_bounds.maximum,
                    }
                    if self.sampling_defaults.temperature_bounds is not None
                    else None
                ),
            },
            "vision": {
                "feature_slots": self.vision_feature_slots,
                "features_per_request": self.vision_features_per_request,
                "max_images": self.vision.max_images_per_request,
                "patches_per_feature": self.vision.patches_per_feature,
                "patch_capacities": list(self.vision.patch_capacities),
            },
            "frontend": self.frontend.to_dict(),
            "cache_geometry": self.cache_geometry.to_dict(),
            "continuation": {
                "total_rows": self.continuation.total_rows,
                "execution_rows": self.continuation.execution_rows,
                "snapshot_rows": self.continuation.snapshot_rows,
                "row_bytes": self.continuation.row_bytes,
                "state_rows_per_request": self.state_rows_per_request,
                "regions": [
                    {
                        "name": r.name,
                        "offset_bytes": r.offset_bytes,
                        "size_bytes": r.size_bytes,
                    }
                    for r in self.continuation.regions
                ],
            },
            "max_active": self.max_active,
            "max_sequence_tokens": self.max_sequence_tokens,
            "prefill_chunk_size": self.prefill_chunk_size,
            "page_tokens": self.page_tokens,
            "completion_token_capacity": self.resolved_completion_token_capacity(),
            "reserve_bytes": self.reserve_bytes,
            "embedding_tables": [t.to_dict() for t in self.embedding_tables],
            "graphs": [p.to_dict() for p in self.catalog.programs],
            "startup_tuning": [
                {
                    "name": st.name,
                    "output_allocations": list(st.output_allocations),
                    "status_allocation_id": st.status_allocation_id,
                    "status_offset": st.status_offset,
                }
                for st in self.catalog.startup_tuning
            ],
            "tensors": [td.to_dict() for td in self.catalog.tensor_descriptors],
            "speculative": (
                self.speculative.to_dict() if self.speculative is not None else None
            ),
            "rebuild_manifest": self.rebuild_manifest.to_dict(),
        }

    def to_protobuf_bytes(self) -> bytes:
        """Encode deterministic Protobuf wire bytes matching ``ingot/proto/runtime_core.proto``."""
        self.validate()
        return encode_serving_contract_pb(self)


# ---------------------------------------------------------------------------
# Pure-Python deterministic Protobuf3 wire encoder (1:1 with runtime_core.proto)
# ---------------------------------------------------------------------------


def _pb_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = val & 0x7F
        val >>= 7
        if val:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _pb_zigzag(val: int) -> int:
    return (val << 1) ^ (val >> 63)


def _pb_tag(field_no: int, wire_type: int) -> bytes:
    return _pb_varint((field_no << 3) | wire_type)


def _pb_uint(field_no: int, val: int, *, emit_zero: bool = False) -> bytes:
    if val == 0 and not emit_zero:
        return b""
    return _pb_tag(field_no, 0) + _pb_varint(val)


def _pb_sint(field_no: int, val: int) -> bytes:
    if val == 0:
        return b""
    return _pb_tag(field_no, 0) + _pb_varint(_pb_zigzag(val))


def _pb_float(field_no: int, val: float, *, emit_zero: bool = False) -> bytes:
    if val == 0.0 and not emit_zero:
        return b""
    return _pb_tag(field_no, 5) + struct.pack("<f", float(val))


def _pb_bytes(field_no: int, payload: bytes, *, emit_empty: bool = False) -> bytes:
    if not payload and not emit_empty:
        return b""
    return _pb_tag(field_no, 2) + _pb_varint(len(payload)) + payload


def _pb_string(field_no: int, text: str) -> bytes:
    if not text:
        return b""
    return _pb_bytes(field_no, text.encode("utf-8"))


def _encode_vocab_pb(v: VocabContract) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, v.vocabulary)
    buf += _pb_uint(2, v.input_vocabulary)
    if v.eos_token_ids:
        packed = b"".join(_pb_varint(x) for x in v.eos_token_ids)
        buf += _pb_bytes(3, packed)
    if v.rejected_tokens:
        packed = b"".join(_pb_varint(x) for x in v.rejected_tokens)
        buf += _pb_bytes(4, packed)
    return bytes(buf)


def _encode_sampling_pb(s: DefaultSamplingParameters) -> bytes:
    buf = bytearray()
    buf += _pb_float(2, s.temperature)
    buf += _pb_uint(3, s.top_k)
    buf += _pb_float(4, s.top_p)
    buf += _pb_float(5, s.min_p)
    buf += _pb_float(6, s.repetition_penalty)
    buf += _pb_float(7, s.presence_penalty)
    buf += _pb_float(8, s.frequency_penalty)
    if s.temperature_bounds is not None:
        t_range = _pb_float(1, s.temperature_bounds.minimum, emit_zero=True) + _pb_float(
            2, s.temperature_bounds.maximum, emit_zero=True
        )
        ranges = _pb_bytes(1, t_range)
        buf += _pb_bytes(9, ranges)
    return bytes(buf)


def _encode_vision_pb(contract: ServingContractSpec) -> bytes:
    v = contract.vision
    buf = bytearray()
    buf += _pb_uint(1, contract.vision_feature_slots)
    buf += _pb_uint(2, contract.vision_features_per_request)
    buf += _pb_uint(3, v.max_images_per_request)
    buf += _pb_uint(4, v.patches_per_feature)
    if v.patch_capacities:
        packed = b"".join(_pb_varint(x) for x in v.patch_capacities)
        buf += _pb_bytes(5, packed)
    return bytes(buf)


def _encode_frontend_pb(fe: FrontendContract) -> bytes:
    buf = bytearray()
    if fe.tools is not None:
        tbuf = (
            _pb_uint(1, int(fe.tools.kind))
            + _pb_uint(2, fe.tools.wrapping_newlines)
            + _pb_string(3, fe.tools.tag_separator)
        )
        buf += _pb_bytes(1, tbuf)
    if fe.reasoning is not None:
        rbuf = bytearray()
        rbuf += _pb_uint(1, int(fe.reasoning.kind))
        rbuf += _pb_string(2, fe.reasoning.open_tag)
        rbuf += _pb_string(3, fe.reasoning.close_tag)
        rbuf += _pb_uint(4, fe.reasoning.wrapping_newlines)
        for marker in fe.reasoning.terminal_markers:
            rbuf += _pb_string(5, marker)
        buf += _pb_bytes(2, bytes(rbuf))
    if fe.image_preprocessor is not None:
        buf += _pb_uint(3, int(fe.image_preprocessor), emit_zero=True)
    if fe.image_layout is not None:
        buf += _pb_uint(4, int(fe.image_layout), emit_zero=True)
    buf += _pb_uint(5, fe.position_dimensions)
    buf += _pb_string(6, fe.assistant_marker)
    for marker in fe.message_end_markers:
        buf += _pb_string(7, marker)
    return bytes(buf)


def _encode_cache_geometry_pb(cg: CacheGeometryContract) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, cg.page_tokens)
    for plane in cg.planes:
        pbuf = _pb_string(1, plane.name) + _pb_uint(2, plane.unit_bytes)
        buf += _pb_bytes(2, pbuf)
    buf += _pb_string(3, cg.row_plane_name)
    buf += _pb_uint(4, cg.row_bytes)
    return bytes(buf)


def _encode_continuation_pb(
    layout: ContinuationPoolLayout, state_rows_per_request: int
) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, layout.row_bytes)
    for reg in layout.regions:
        rbuf = (
            _pb_string(1, reg.name)
            + _pb_uint(2, reg.offset_bytes)
            + _pb_uint(3, reg.size_bytes)
        )
        buf += _pb_bytes(2, rbuf)
    buf += _pb_uint(3, state_rows_per_request)
    return bytes(buf)


def _encode_graph_pb(prog: RecordedProgram) -> bytes:
    sig = prog.signature
    buf = bytearray()
    buf += _pb_string(1, sig.name)
    buf += _pb_uint(2, _PROGRAM_KIND_TO_PROTO[sig.kind])
    buf += _pb_uint(3, sig.batch_capacity)
    buf += _pb_uint(4, sig.token_capacity)
    buf += _pb_uint(5, sig.prefill_capacity)
    if sig.draft_tokens is not None:
        buf += _pb_uint(6, sig.draft_tokens, emit_zero=True)
    if sig.verify_tokens is not None:
        buf += _pb_uint(7, sig.verify_tokens, emit_zero=True)
    buf += _pb_uint(8, sig.packed_token_capacity)
    buf += _pb_uint(9, sig.state_rows_per_request)
    for inp in prog.inputs:
        ibuf = (
            _pb_uint(1, inp.allocation_id)
            + _pb_uint(2, inp.byte_offset)
            + _pb_uint(3, int(inp.source))
            + _pb_uint(4, int(inp.indexing))
            + _pb_sint(5, inp.value_offset)
            + _pb_sint(6, inp.padding)
        )
        buf += _pb_bytes(10, ibuf)
    for acc in prog.state_accesses:
        abuf = (
            _pb_uint(1, acc.allocation_id)
            + _pb_uint(2, acc.offset_bytes)
            + _pb_uint(3, acc.stride_bytes)
            + _pb_uint(4, acc.nbytes)
            + _pb_uint(5, int(acc.access))
        )
        buf += _pb_bytes(11, abuf)
    if prog.embedding_tables:
        packed = b"".join(_pb_varint(t) for t in prog.embedding_tables)
        buf += _pb_bytes(13, packed)
    # Emit flattened unique arg_bindings summary for wire-level relocation auditing.
    if prog.ops:
        for b in prog.ops[0].bindings:
            bbuf = bytearray()
            bbuf += _pb_uint(1, b.slot)
            if b.kind is ArgBindingKind.BUFFER_OFFSET and b.allocation_id is not None:
                ao = _pb_uint(1, b.allocation_id) + _pb_uint(2, b.byte_offset)
                bbuf += _pb_bytes(2, ao, emit_empty=True)
            elif b.kind is ArgBindingKind.TENSOR_DESC and b.tensor_desc_id is not None:
                bbuf += _pb_uint(3, b.tensor_desc_id)
            buf += _pb_bytes(15, bytes(bbuf))
    return bytes(buf)


def _encode_tensor_desc_pb(td: TensorDescRecord) -> bytes:
    buf = bytearray()
    buf += _pb_uint(1, td.id)
    buf += _pb_string(2, td.name)
    buf += _pb_uint(3, _TENSOR_DTYPE_TO_PROTO.get(td.dtype.lower(), 0))
    buf += _pb_uint(4, td.rank)
    if td.dimensions:
        buf += _pb_bytes(5, b"".join(_pb_varint(d) for d in td.dimensions))
    if td.strides:
        buf += _pb_bytes(6, b"".join(_pb_varint(s) for s in td.strides))
    buf += _pb_uint(7, td.data_allocation_id)
    buf += _pb_uint(8, td.data_byte_offset)
    if td.scale_plane is not None:
        sp = (
            _pb_uint(1, td.scale_plane.scale_allocation_id)
            + _pb_uint(2, td.scale_plane.scale_byte_offset)
            + _pb_uint(3, td.scale_plane.scale_row_stride_bytes)
            + _pb_uint(4, td.scale_plane.block_size)
        )
        buf += _pb_bytes(9, sp)
    return bytes(buf)


def encode_serving_contract_pb(contract: ServingContractSpec) -> bytes:
    """Serialize ``ServingContractSpec`` into Protobuf3 bytes for ``superalloy.runtime.ServingContract``."""
    buf = bytearray()
    buf += _pb_string(1, contract.model_id)
    buf += _pb_string(2, contract.identity)
    buf += _pb_uint(3, contract.execution_abi)
    buf += _pb_uint(4, contract.model_contract_version)
    buf += _pb_uint(5, contract.payload_format_version)
    buf += _pb_bytes(6, _encode_vocab_pb(contract.vocab), emit_empty=True)
    buf += _pb_bytes(7, _encode_sampling_pb(contract.sampling_defaults), emit_empty=True)
    # Field 8 (vision) MUST always be emitted non-null even when all zeros!
    buf += _pb_bytes(8, _encode_vision_pb(contract), emit_empty=True)
    buf += _pb_bytes(9, _encode_frontend_pb(contract.frontend), emit_empty=True)
    buf += _pb_bytes(10, _encode_cache_geometry_pb(contract.cache_geometry), emit_empty=True)
    buf += _pb_bytes(
        11,
        _encode_continuation_pb(contract.continuation, contract.state_rows_per_request),
        emit_empty=True,
    )
    buf += _pb_uint(12, contract.max_active)
    buf += _pb_uint(13, contract.max_sequence_tokens)
    buf += _pb_uint(14, contract.prefill_chunk_size)
    buf += _pb_uint(15, contract.page_tokens)
    buf += _pb_uint(16, contract.resolved_completion_token_capacity())
    if contract.reserve_bytes is not None:
        buf += _pb_uint(17, contract.reserve_bytes, emit_zero=True)
    for tbl in contract.embedding_tables:
        tbuf = (
            _pb_uint(1, tbl.id)
            + _pb_string(2, tbl.name)
            + _pb_uint(3, tbl.rows)
            + _pb_uint(4, tbl.embedding_width)
            + _pb_uint(5, tbl.scale_block)
        )
        buf += _pb_bytes(18, tbuf)
    for prog in contract.catalog.programs:
        buf += _pb_bytes(19, _encode_graph_pb(prog))
    for st in contract.catalog.startup_tuning:
        sbuf = bytearray()
        sbuf += _pb_string(1, st.name)
        if st.output_allocations:
            sbuf += _pb_bytes(2, b"".join(_pb_varint(a) for a in st.output_allocations))
        sbuf += _pb_uint(3, st.status_allocation_id)
        sbuf += _pb_uint(4, st.status_offset)
        buf += _pb_bytes(20, bytes(sbuf))
    for td in contract.catalog.tensor_descriptors:
        buf += _pb_bytes(21, _encode_tensor_desc_pb(td))
    if contract.speculative is not None:
        buf += _pb_bytes(23, _encode_speculative_pb(contract.speculative), emit_empty=True)
    return bytes(buf)


def _encode_speculative_pb(spec: SpeculativeContractSpec) -> bytes:
    buf = bytearray()
    buf += _pb_string(1, spec.normalized_method)
    buf += _pb_uint(2, spec.draft_tokens)
    buf += _pb_uint(3, spec.ring_entries)
    if spec.target_layer_ids:
        packed = b"".join(_pb_varint(int(x)) for x in spec.target_layer_ids)
        buf += _pb_bytes(4, packed)
    buf += _pb_string(5, spec.normalized_ple_storage)
    buf += _pb_uint(6, spec.valid_vocabulary)
    return bytes(buf)


__all__ = [
    "CacheGeometryContract",
    "EXECUTION_ABI_VERSION",
    "EmbeddingTableDesc",
    "FrontendContract",
    "ImageLayoutKind",
    "ImagePreprocessorKind",
    "MODEL_CONTRACT_VERSION",
    "PAYLOAD_FORMAT_VERSION",
    "PagePlaneContract",
    "ReasoningParserContract",
    "ReasoningParserKind",
    "RebuildManifest",
    "SUPPORTED_MODEL_CONTRACT_VERSIONS",
    "ServingContractSpec",
    "ToolParserContract",
    "ToolParserKind",
    "VALID_PAGE_TOKENS",
    "VocabContract",
    "encode_serving_contract_pb",
]
