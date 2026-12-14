"""Static Metal 4 ``Program`` recorder and ``ProgramCatalog`` validator.

Captures ordered Metal 4 operations (``ComputeDispatch``, ``BufferCopy``,
``BufferFill``), explicit barrier bitmasks (``NONE``, ``EXEC_ONLY``,
``DEVICE_FLUSH``), and 100% symbolic ``(AllocationId, byte_offset)`` or
``TensorDescId`` argument bindings matching ``quench.h`` and ``runtime_core.proto``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

from smelt.components.capacity import ProgramKind
from smelt.preparation.core_storage import (
    METAL4_STRIDE_ALIGN_BYTES,
    CoreStorage,
    StorageClass,
)
from smelt.preparation.scratch import ScratchPlan, ScratchTensorRequest

MTL4_MAX_BUFFER_BIND_COUNT: int = 31

# Banned standalone speculative program kinds (PLAN.md §4.A & runtime_core.proto).
BANNED_PROGRAM_KINDS: frozenset[str] = frozenset(
    {"proposal", "verification", "packed_speculative"}
)

VALID_PROGRAM_KINDS: frozenset[ProgramKind] = frozenset(ProgramKind)


class OpType(IntEnum):
    """Exact op_type values matching ``QuenchOpDesc.op_type`` in ``quench/include/quench.h``."""

    COMPUTE_DISPATCH = 0
    BUFFER_COPY = 1
    BUFFER_FILL = 2


class BarrierKind(IntEnum):
    """Exact intra-encoder barrier bitmask matching ``QuenchOpDesc.barrier_before``."""

    NONE = 0
    EXEC_ONLY = 1      # MTL4VisibilityOptionNone
    DEVICE_FLUSH = 2   # MTL4VisibilityOptionDevice


class ArgBindingKind(IntEnum):
    """Exact binding kind matching ``QuenchArgBinding.kind``."""

    BUFFER_OFFSET = 0  # MTLGPUAddress (AllocationId + byte_offset)
    TENSOR_DESC = 1    # MTLResourceID (TensorDescId)


class ValueSourceKind(IntEnum):
    """Host-to-GPU input value sources matching ``runtime_core.proto::ValueSource``."""

    CONSTANT = 1
    REQUEST_SLOT = 2
    REQUEST_GENERATION = 3
    LIVE_ROWS = 4
    QUERY_LENGTH = 5
    SAMPLE_ENABLED = 6
    PROMPT_TOKEN = 7
    PENDING_TOKEN = 8
    PROMPT_POSITION = 9
    PAGE_TABLE = 10
    LIVE_STATE_ROWS = 11
    PREFIX_STATE_ROW = 12
    SNAPSHOT_STATE_ROW = 13
    CONSUMED_TOKENS = 14
    PREFILL_ROW = 15
    SAMPLING_SEED = 16
    SAMPLING_PARAMETERS = 17
    GRAMMAR_MASK = 18
    SPECULATIVE_PREFIX_LIMIT = 19
    IMAGE_TENSOR = 20
    FRAME_INDEX = 21
    SUBMISSION_SEQUENCE = 22


class InputIndexingKind(IntEnum):
    """Input indexing modes matching ``runtime_core.proto::InputIndexing``."""

    SCALAR = 1
    SUBMISSION_ROW = 2
    REQUEST_ROW = 3
    PACKED_TOKEN = 4
    ACTIVE_ROW = 5


class StateAccessKind(IntEnum):
    """State access modes matching ``runtime_core.proto::StateAccessKind``."""

    READ = 1
    WRITE = 2
    READ_WRITE = 3


def validate_program_kind(kind: ProgramKind | str) -> ProgramKind:
    """Validate against all 11 serving ProgramKinds + StartupTuning, rejecting banned kinds."""
    if isinstance(kind, ProgramKind):
        return kind
    normalized = str(kind).strip().lower()
    if normalized in BANNED_PROGRAM_KINDS:
        raise ValueError(
            f"Banned program kind {kind!r}: standalone proposal/verification/packed_speculative "
            f"programs are forbidden (use ProgramKind.SPECULATIVE)"
        )
    try:
        return ProgramKind(normalized)
    except ValueError as exc:
        allowed = ", ".join(k.value for k in ProgramKind)
        raise ValueError(f"Unknown ProgramKind {kind!r} (allowed: {allowed})") from exc


@dataclass(frozen=True, slots=True)
class SymbolicArgBinding:
    """100% symbolic Metal 4 argument table binding (zero raw GPU addresses)."""

    slot: int
    kind: ArgBindingKind
    allocation_id: int | None = None
    byte_offset: int = 0
    tensor_desc_id: int | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if not (0 <= self.slot < MTL4_MAX_BUFFER_BIND_COUNT):
            raise ValueError(
                f"MTL4ArgumentTable slot {self.slot} out of range [0, {MTL4_MAX_BUFFER_BIND_COUNT})"
            )
        if self.kind is ArgBindingKind.BUFFER_OFFSET:
            if self.allocation_id is None or self.allocation_id <= 0:
                raise ValueError(
                    f"BUFFER_OFFSET binding at slot {self.slot} requires positive allocation_id"
                )
            if self.byte_offset < 0:
                raise ValueError(
                    f"BUFFER_OFFSET binding at slot {self.slot} requires byte_offset >= 0"
                )
            if self.tensor_desc_id is not None:
                raise ValueError("BUFFER_OFFSET binding must not set tensor_desc_id")
        elif self.kind is ArgBindingKind.TENSOR_DESC:
            if self.tensor_desc_id is None or self.tensor_desc_id <= 0:
                raise ValueError(
                    f"TENSOR_DESC binding at slot {self.slot} requires positive tensor_desc_id"
                )
            if self.allocation_id is not None:
                raise ValueError("TENSOR_DESC binding must not set allocation_id")

    @classmethod
    def buffer(
        cls,
        slot: int,
        allocation_id: int,
        byte_offset: int = 0,
        *,
        label: str = "",
    ) -> SymbolicArgBinding:
        return cls(
            slot=slot,
            kind=ArgBindingKind.BUFFER_OFFSET,
            allocation_id=allocation_id,
            byte_offset=byte_offset,
            label=label,
        )

    @classmethod
    def tensor(
        cls,
        slot: int,
        tensor_desc_id: int,
        *,
        label: str = "",
    ) -> SymbolicArgBinding:
        return cls(
            slot=slot,
            kind=ArgBindingKind.TENSOR_DESC,
            tensor_desc_id=tensor_desc_id,
            label=label,
        )

    def to_dict(self) -> dict[str, Any]:
        if self.kind is ArgBindingKind.BUFFER_OFFSET:
            return {
                "slot": self.slot,
                "kind": "buffer_offset",
                "allocation_id": self.allocation_id,
                "byte_offset": self.byte_offset,
                "label": self.label,
            }
        return {
            "slot": self.slot,
            "kind": "tensor_desc",
            "tensor_desc_id": self.tensor_desc_id,
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class ScalePlaneDescRecord:
    """Multi-plane ``UE8M0`` block-32 scale attachment matching ``runtime_core.proto``."""

    scale_allocation_id: int
    scale_byte_offset: int
    scale_row_stride_bytes: int
    block_size: int = 32

    def __post_init__(self) -> None:
        if self.scale_allocation_id <= 0:
            raise ValueError("scale_allocation_id must be > 0")
        if self.scale_byte_offset < 0 or (self.scale_byte_offset % METAL4_STRIDE_ALIGN_BYTES) != 0:
            raise ValueError(
                f"scale_byte_offset ({self.scale_byte_offset}) must be {METAL4_STRIDE_ALIGN_BYTES}-byte aligned"
            )
        if self.scale_row_stride_bytes <= 0:
            raise ValueError("scale_row_stride_bytes must be > 0")
        if self.block_size != 32:
            raise ValueError(f"OCP MX scale plane requires block_size=32, got {self.block_size}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "scale_allocation_id": self.scale_allocation_id,
            "scale_byte_offset": self.scale_byte_offset,
            "scale_row_stride_bytes": self.scale_row_stride_bytes,
            "block_size": self.block_size,
        }


@dataclass(frozen=True, slots=True)
class TensorDescRecord:
    """Symbolic ``MTLTensor`` descriptor matching ``runtime_core.proto::TensorDescriptor``."""

    id: int
    name: str
    dtype: str
    dimensions: tuple[int, ...]
    strides: tuple[int, ...]
    data_allocation_id: int
    data_byte_offset: int = 0
    scale_plane: ScalePlaneDescRecord | None = None

    def __post_init__(self) -> None:
        if self.id <= 0:
            raise ValueError("TensorDescRecord.id must be > 0")
        if not self.name:
            raise ValueError("TensorDescRecord.name must be non-empty")
        if not self.dimensions or len(self.dimensions) != len(self.strides):
            raise ValueError("dimensions and strides must be non-empty and have equal rank")
        if self.data_allocation_id <= 0:
            raise ValueError("data_allocation_id must be > 0")
        if self.data_byte_offset < 0 or (self.data_byte_offset % METAL4_STRIDE_ALIGN_BYTES) != 0:
            raise ValueError(
                f"data_byte_offset ({self.data_byte_offset}) must be {METAL4_STRIDE_ALIGN_BYTES}-byte aligned"
            )
        if self.scale_plane is not None:
            k_dim = self.dimensions[0]
            if k_dim % 32 != 0:
                raise ValueError(f"Multi-plane tensor {self.name!r} requires K % 32 == 0, got {k_dim}")
            if len(self.strides) >= 2:
                s_elems = self.strides[1]
                expected_scale_stride = s_elems // 32
                if self.scale_plane.scale_row_stride_bytes != expected_scale_stride:
                    raise ValueError(
                        f"Coupled UE8M0 scale-stride mismatch on {self.name!r}: "
                        f"expected S_elems/32={expected_scale_stride}, got {self.scale_plane.scale_row_stride_bytes}"
                    )

    @property
    def rank(self) -> int:
        return len(self.dimensions)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "dtype": self.dtype,
            "rank": self.rank,
            "dimensions": list(self.dimensions),
            "strides": list(self.strides),
            "data_allocation_id": self.data_allocation_id,
            "data_byte_offset": self.data_byte_offset,
        }
        if self.scale_plane is not None:
            out["scale_plane"] = self.scale_plane.to_dict()
        return out


@dataclass(frozen=True, slots=True)
class ValueBindingRecord:
    """Host-to-GPU input value binding for a prepared program."""

    allocation_id: int
    byte_offset: int
    source: ValueSourceKind
    indexing: InputIndexingKind = InputIndexingKind.SCALAR
    value_offset: int = 0
    padding: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "byte_offset": self.byte_offset,
            "source": int(self.source),
            "indexing": int(self.indexing),
            "value_offset": self.value_offset,
            "padding": self.padding,
        }


@dataclass(frozen=True, slots=True)
class StateAccessRecord:
    """Declared continuation/state access descriptor for a prepared program."""

    allocation_id: int
    offset_bytes: int
    stride_bytes: int
    nbytes: int
    access: StateAccessKind

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "offset_bytes": self.offset_bytes,
            "stride_bytes": self.stride_bytes,
            "nbytes": self.nbytes,
            "access": int(self.access),
        }


@dataclass(frozen=True, slots=True)
class OpRecord:
    """Single recorded Metal 4 command inside a static ``Program``."""

    op_index: int
    op_type: OpType
    kernel_name: str
    entry_point: str
    grid: tuple[int, int, int]
    tg: tuple[int, int, int]
    tg_mem_bytes: int = 0
    barrier_before: BarrierKind = BarrierKind.NONE
    bindings: tuple[SymbolicArgBinding, ...] = ()
    params_bytes: bytes = b""
    copy_nbytes: int = 0
    fill_value: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        if self.op_index < 0:
            raise ValueError("op_index must be >= 0")
        if self.tg_mem_bytes < 0 or (self.tg_mem_bytes % 16) != 0:
            raise ValueError(f"tg_mem_bytes ({self.tg_mem_bytes}) must be a multiple of 16")
        seen_slots: set[int] = set()
        for b in self.bindings:
            if b.slot in seen_slots:
                raise ValueError(
                    f"Duplicate MTL4ArgumentTable slot {b.slot} in op {self.op_index} ({self.entry_point})"
                )
            seen_slots.add(b.slot)
        if self.op_type is OpType.COMPUTE_DISPATCH:
            if not self.kernel_name or not self.entry_point:
                raise ValueError("ComputeDispatch requires non-empty kernel_name and entry_point")
            if any(d <= 0 for d in self.grid) or any(d <= 0 for d in self.tg):
                raise ValueError(
                    f"ComputeDispatch {self.entry_point!r} requires positive grid={self.grid} and tg={self.tg}"
                )
        elif self.op_type is OpType.BUFFER_COPY:
            if self.copy_nbytes <= 0:
                raise ValueError("BufferCopy requires copy_nbytes > 0")
            if len(self.bindings) != 2:
                raise ValueError("BufferCopy requires exactly 2 bindings (dst slot 0, src slot 1)")
        elif self.op_type is OpType.BUFFER_FILL:
            if self.copy_nbytes <= 0:
                raise ValueError("BufferFill requires copy_nbytes > 0")
            if len(self.bindings) != 1:
                raise ValueError("BufferFill requires exactly 1 binding (dst slot 0)")
            if not (0 <= self.fill_value <= 255):
                raise ValueError(f"BufferFill fill_value must be uint8, got {self.fill_value}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_index": self.op_index,
            "op_type": int(self.op_type),
            "kernel_name": self.kernel_name,
            "entry_point": self.entry_point,
            "grid": list(self.grid),
            "tg": list(self.tg),
            "tg_mem_bytes": self.tg_mem_bytes,
            "barrier_before": int(self.barrier_before),
            "bindings": [b.to_dict() for b in self.bindings],
            "params_hex": self.params_bytes.hex(),
            "copy_nbytes": self.copy_nbytes,
            "fill_value": self.fill_value,
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class ProgramSignature:
    """Validated signature for one prepared serving or startup-tuning program."""

    name: str
    kind: ProgramKind
    batch_capacity: int
    token_capacity: int = 0
    prefill_capacity: int = 0
    draft_tokens: int | None = None
    verify_tokens: int | None = None
    packed_token_capacity: int = 0
    state_rows_per_request: int = 1
    skips_lm_head: bool = False
    allows_dual_frame_pipeline: bool = False
    binds_prefill_row: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ProgramSignature.name must be non-empty")
        resolved_kind = validate_program_kind(self.kind)
        object.__setattr__(self, "kind", resolved_kind)
        if self.batch_capacity <= 0:
            raise ValueError(f"batch_capacity must be > 0, got {self.batch_capacity}")
        if self.token_capacity < 0 or self.prefill_capacity < 0 or self.packed_token_capacity < 0:
            raise ValueError("token/prefill capacities must be >= 0")
        if self.state_rows_per_request <= 0:
            raise ValueError("state_rows_per_request must be > 0")

        if self.allows_dual_frame_pipeline and self.kind not in (
            ProgramKind.DECODE,
            ProgramKind.SPECULATIVE,
        ):
            raise ValueError(
                f"Only DECODE and SPECULATIVE programs may enable dual-frame pipelining, not {self.kind.value}"
            )
        if self.kind is ProgramKind.PREFILL:
            if not self.skips_lm_head:
                raise ValueError("Encoder-only PREFILL must set skips_lm_head=True")
            if self.prefill_capacity <= 0:
                raise ValueError("PREFILL requires prefill_capacity > 0")
        elif self.kind is ProgramKind.TERMINAL_PREFILL:
            if self.skips_lm_head:
                raise ValueError("TERMINAL_PREFILL must compute lm_head (skips_lm_head=False)")
            if self.prefill_capacity <= 0:
                raise ValueError("TERMINAL_PREFILL requires prefill_capacity > 0")
        elif self.kind is ProgramKind.MIXED:
            if self.batch_capacity < 2 or (self.batch_capacity & (self.batch_capacity - 1)) != 0:
                raise ValueError(
                    f"MIXED requires power-of-two batch_capacity >= 2, got {self.batch_capacity}"
                )
            if self.prefill_capacity <= 0 or (self.prefill_capacity % 64) != 0:
                raise ValueError(
                    f"MIXED requires prefill_capacity to be a positive multiple of 64, got {self.prefill_capacity}"
                )
            if not self.binds_prefill_row:
                raise ValueError("MIXED must set binds_prefill_row=True")
        elif self.binds_prefill_row:
            raise ValueError(f"Only MIXED binds prefill_row, not {self.kind.value}")
        if self.kind is ProgramKind.VISION and self.batch_capacity != 1:
            raise ValueError(f"VISION requires batch_capacity == 1, got {self.batch_capacity}")
        if self.kind is ProgramKind.SPECULATIVE:
            if self.draft_tokens is None or self.draft_tokens < 0:
                raise ValueError("SPECULATIVE requires draft_tokens >= 0")
            if self.verify_tokens is None or self.verify_tokens <= 0:
                raise ValueError("SPECULATIVE requires verify_tokens > 0")
            if self.packed_token_capacity < self.batch_capacity:
                raise ValueError("SPECULATIVE requires packed_token_capacity >= batch_capacity")


@dataclass(frozen=True, slots=True)
class RecordedProgram:
    """Immutable recorded Metal 4 program ready for scratch strip-packing & export."""

    signature: ProgramSignature
    ops: tuple[OpRecord, ...]
    inputs: tuple[ValueBindingRecord, ...] = ()
    state_accesses: tuple[StateAccessRecord, ...] = ()
    embedding_tables: tuple[int, ...] = ()
    scratch_requests: tuple[ScratchTensorRequest, ...] = ()
    scratch_plan: ScratchPlan | None = None

    @property
    def name(self) -> str:
        return self.signature.name

    @property
    def kind(self) -> ProgramKind:
        return self.signature.kind

    @property
    def op_count(self) -> int:
        return len(self.ops)

    def unique_entry_points(self) -> tuple[str, ...]:
        seen: list[str] = []
        seen_set: set[str] = set()
        for op in self.ops:
            if op.op_type is OpType.COMPUTE_DISPATCH and op.entry_point not in seen_set:
                seen.append(op.entry_point)
                seen_set.add(op.entry_point)
        return tuple(seen)

    def dispatch_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.ops:
            key = op.entry_point if op.op_type is OpType.COMPUTE_DISPATCH else op.op_type.name.lower()
            counts[key] = counts.get(key, 0) + 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.signature.name,
            "kind": self.signature.kind.value,
            "batch_capacity": self.signature.batch_capacity,
            "token_capacity": self.signature.token_capacity,
            "prefill_capacity": self.signature.prefill_capacity,
            "draft_tokens": self.signature.draft_tokens,
            "verify_tokens": self.signature.verify_tokens,
            "packed_token_capacity": self.signature.packed_token_capacity,
            "state_rows_per_request": self.signature.state_rows_per_request,
            "skips_lm_head": self.signature.skips_lm_head,
            "allows_dual_frame_pipeline": self.signature.allows_dual_frame_pipeline,
            "binds_prefill_row": self.signature.binds_prefill_row,
            "op_count": len(self.ops),
            "ops": [op.to_dict() for op in self.ops],
            "inputs": [inp.to_dict() for inp in self.inputs],
            "state_accesses": [st.to_dict() for st in self.state_accesses],
            "embedding_tables": list(self.embedding_tables),
            "scratch_peak_bytes": self.scratch_plan.peak_bytes if self.scratch_plan else 0,
        }


class ProgramRecorder:
    """Stateful recorder building one ``RecordedProgram`` with symbolic bindings."""

    def __init__(self, signature: ProgramSignature) -> None:
        self.signature = signature
        self._ops: list[OpRecord] = []
        self._inputs: list[ValueBindingRecord] = []
        self._state_accesses: list[StateAccessRecord] = []
        self._embedding_tables: list[int] = []
        self._scratch_requests: list[ScratchTensorRequest] = []

    @property
    def next_op_index(self) -> int:
        return len(self._ops)

    def dispatch(
        self,
        kernel_name: str,
        entry_point: str,
        grid: tuple[int, int, int],
        tg: tuple[int, int, int],
        bindings: Sequence[SymbolicArgBinding],
        *,
        barrier_before: BarrierKind = BarrierKind.NONE,
        tg_mem_bytes: int = 0,
        params_bytes: bytes = b"",
        label: str = "",
    ) -> int:
        idx = len(self._ops)
        self._ops.append(
            OpRecord(
                op_index=idx,
                op_type=OpType.COMPUTE_DISPATCH,
                kernel_name=kernel_name,
                entry_point=entry_point,
                grid=grid,
                tg=tg,
                tg_mem_bytes=tg_mem_bytes,
                barrier_before=barrier_before,
                bindings=tuple(bindings),
                params_bytes=params_bytes,
                label=label,
            )
        )
        return idx

    def buffer_copy(
        self,
        dst: SymbolicArgBinding,
        src: SymbolicArgBinding,
        nbytes: int,
        *,
        barrier_before: BarrierKind = BarrierKind.NONE,
        label: str = "",
    ) -> int:
        idx = len(self._ops)
        dst_b = SymbolicArgBinding.buffer(0, dst.allocation_id or 0, dst.byte_offset, label=dst.label or "dst")
        src_b = SymbolicArgBinding.buffer(1, src.allocation_id or 0, src.byte_offset, label=src.label or "src")
        self._ops.append(
            OpRecord(
                op_index=idx,
                op_type=OpType.BUFFER_COPY,
                kernel_name="buffer_copy",
                entry_point="buffer_copy",
                grid=(nbytes, 1, 1),
                tg=(1, 1, 1),
                barrier_before=barrier_before,
                bindings=(dst_b, src_b),
                copy_nbytes=nbytes,
                label=label,
            )
        )
        return idx

    def buffer_fill(
        self,
        dst: SymbolicArgBinding,
        nbytes: int,
        value: int = 0,
        *,
        barrier_before: BarrierKind = BarrierKind.NONE,
        label: str = "",
    ) -> int:
        idx = len(self._ops)
        dst_b = SymbolicArgBinding.buffer(0, dst.allocation_id or 0, dst.byte_offset, label=dst.label or "dst")
        self._ops.append(
            OpRecord(
                op_index=idx,
                op_type=OpType.BUFFER_FILL,
                kernel_name="buffer_fill",
                entry_point="buffer_fill",
                grid=(nbytes, 1, 1),
                tg=(1, 1, 1),
                barrier_before=barrier_before,
                bindings=(dst_b,),
                copy_nbytes=nbytes,
                fill_value=value,
                label=label,
            )
        )
        return idx

    def bind_input(
        self,
        allocation_id: int,
        source: ValueSourceKind,
        *,
        byte_offset: int = 0,
        indexing: InputIndexingKind = InputIndexingKind.SCALAR,
        value_offset: int = 0,
        padding: int = 0,
    ) -> None:
        self._inputs.append(
            ValueBindingRecord(
                allocation_id=allocation_id,
                byte_offset=byte_offset,
                source=source,
                indexing=indexing,
                value_offset=value_offset,
                padding=padding,
            )
        )

    def record_state_access(
        self,
        allocation_id: int,
        offset_bytes: int,
        stride_bytes: int,
        nbytes: int,
        access: StateAccessKind,
    ) -> None:
        self._state_accesses.append(
            StateAccessRecord(
                allocation_id=allocation_id,
                offset_bytes=offset_bytes,
                stride_bytes=stride_bytes,
                nbytes=nbytes,
                access=access,
            )
        )

    def register_scratch_interval(
        self,
        name: str,
        nbytes: int,
        first_op: int,
        last_op: int,
        *,
        alignment: int = 256,
    ) -> ScratchTensorRequest:
        req = ScratchTensorRequest(
            name=name,
            nbytes=nbytes,
            first_op=first_op,
            last_op=last_op,
            alignment=alignment,
            program_name=self.signature.name,
        )
        self._scratch_requests.append(req)
        return req

    def add_embedding_table(self, table_id: int) -> None:
        if table_id < 0:
            raise ValueError(f"table_id must be >= 0, got {table_id}")
        self._embedding_tables.append(table_id)

    def finalize(self, *, scratch_plan: ScratchPlan | None = None) -> RecordedProgram:
        if not self._ops:
            raise ValueError(f"Program {self.signature.name!r} recorded zero ops")
        if scratch_plan is not None:
            scratch_plan.verify_non_overlapping()
        return RecordedProgram(
            signature=self.signature,
            ops=tuple(self._ops),
            inputs=tuple(self._inputs),
            state_accesses=tuple(self._state_accesses),
            embedding_tables=tuple(self._embedding_tables),
            scratch_requests=tuple(self._scratch_requests),
            scratch_plan=scratch_plan,
        )


@dataclass(frozen=True, slots=True)
class StartupTuningSpec:
    """Optional startup tuning producer program executed once at forge load."""

    name: str
    output_allocations: tuple[int, ...]
    status_allocation_id: int
    status_offset: int = 0

    def validate(self, storage: CoreStorage) -> None:
        if not self.name:
            raise ValueError("StartupTuningSpec.name must be non-empty")
        for aid in self.output_allocations:
            rec = storage.get(aid)
            if rec.storage_class is StorageClass.TRANSIENT:
                raise ValueError(f"StartupTuning output {rec.name!r} cannot be TRANSIENT")
        status_rec = storage.get(self.status_allocation_id)
        if status_rec.storage_class is StorageClass.TRANSIENT:
            raise ValueError("StartupTuning status allocation cannot be TRANSIENT")
        if self.status_offset < 0 or (self.status_offset % 4) != 0:
            raise ValueError("StartupTuning status_offset must be 4-byte aligned")


@dataclass
class ProgramCatalog:
    """Complete validated set of prepared static programs + symbolic tensor descriptors."""

    programs: list[RecordedProgram] = field(default_factory=list)
    tensor_descriptors: list[TensorDescRecord] = field(default_factory=list)
    startup_tuning: list[StartupTuningSpec] = field(default_factory=list)
    _program_names: set[str] = field(default_factory=set, init=False, repr=False)
    _tensor_ids: dict[int, TensorDescRecord] = field(default_factory=dict, init=False, repr=False)
    _next_tensor_id: int = field(default=1, init=False, repr=False)

    def add_program(self, program: RecordedProgram) -> None:
        validate_program_kind(program.kind)
        if program.name in self._program_names:
            raise ValueError(f"Duplicate program name in catalog: {program.name!r}")
        self._program_names.add(program.name)
        self.programs.append(program)

    def replace_program(self, program: RecordedProgram) -> None:
        """Replace an existing recorded program (e.g. after scratch strip-packing)."""
        for idx, existing in enumerate(self.programs):
            if existing.name == program.name:
                self.programs[idx] = program
                return
        raise KeyError(f"Program {program.name!r} not in catalog")

    def register_tensor_desc(
        self,
        *,
        name: str,
        dtype: str,
        dimensions: tuple[int, ...],
        strides: tuple[int, ...],
        data_allocation_id: int,
        data_byte_offset: int = 0,
        scale_plane: ScalePlaneDescRecord | None = None,
    ) -> TensorDescRecord:
        desc = TensorDescRecord(
            id=self._next_tensor_id,
            name=name,
            dtype=dtype,
            dimensions=dimensions,
            strides=strides,
            data_allocation_id=data_allocation_id,
            data_byte_offset=data_byte_offset,
            scale_plane=scale_plane,
        )
        self._next_tensor_id += 1
        self.tensor_descriptors.append(desc)
        self._tensor_ids[desc.id] = desc
        return desc

    def add_startup_tuning(self, spec: StartupTuningSpec) -> None:
        self.startup_tuning.append(spec)

    def get(self, name: str) -> RecordedProgram:
        for p in self.programs:
            if p.name == name:
                return p
        raise KeyError(f"Unknown program {name!r}")

    def by_kind(self, kind: ProgramKind) -> tuple[RecordedProgram, ...]:
        return tuple(p for p in self.programs if p.kind is kind)

    def unique_kernels(self) -> tuple[tuple[str, str], ...]:
        """Return deterministic ordered ``(kernel_name, entry_point)`` pairs across all programs."""
        seen: set[tuple[str, str]] = set()
        out: list[tuple[str, str]] = []
        for prog in self.programs:
            for op in prog.ops:
                if op.op_type is OpType.COMPUTE_DISPATCH:
                    pair = (op.kernel_name, op.entry_point)
                    if pair not in seen:
                        seen.add(pair)
                        out.append(pair)
        return tuple(out)

    def kernel_dispatch_breakdown(self) -> dict[str, int]:
        """Aggregate compute dispatch counts by entry point across the entire catalog."""
        totals: dict[str, int] = {}
        for prog in self.programs:
            for k, count in prog.dispatch_counts().items():
                totals[k] = totals.get(k, 0) + count
        return dict(sorted(totals.items(), key=lambda kv: (-kv[1], kv[0])))

    def validate(self, storage: CoreStorage, *, embedding_table_count: int = 0) -> None:
        """Strictly validate all programs, symbolic bindings, tensor descriptors, and scratch bounds."""
        storage.assert_no_active_transients()
        if not self.programs:
            raise ValueError("ProgramCatalog must contain at least one program")

        for desc in self.tensor_descriptors:
            rec = storage.get(desc.data_allocation_id)
            if rec.storage_class is StorageClass.TRANSIENT or rec.retired:
                raise ValueError(f"TensorDescriptor {desc.name!r} references transient/retired allocation")
            if desc.scale_plane is not None:
                srec = storage.get(desc.scale_plane.scale_allocation_id)
                if srec.storage_class is StorageClass.TRANSIENT or srec.retired:
                    raise ValueError(
                        f"TensorDescriptor {desc.name!r} scale plane references transient/retired allocation"
                    )

        for st in self.startup_tuning:
            st.validate(storage)

        for prog in self.programs:
            validate_program_kind(prog.kind)
            if prog.scratch_plan is not None:
                prog.scratch_plan.verify_non_overlapping()
                arena = storage.scratch_arena_allocation
                if arena is not None and prog.scratch_plan.peak_bytes > arena.nbytes:
                    raise ValueError(
                        f"Program {prog.name!r} scratch peak {prog.scratch_plan.peak_bytes} "
                        f"exceeds ScratchArena nbytes {arena.nbytes}"
                    )

            for tbl_idx in prog.embedding_tables:
                if embedding_table_count == 0 or not (0 <= tbl_idx < embedding_table_count):
                    raise ValueError(
                        f"Program {prog.name!r} embedding_table index {tbl_idx} out of range "
                        f"(catalog has {embedding_table_count} tables)"
                    )

            for inp in prog.inputs:
                rec = storage.get(inp.allocation_id)
                if rec.storage_class is StorageClass.TRANSIENT or rec.retired:
                    raise ValueError(
                        f"Program {prog.name!r} input references transient/retired allocation {rec.name!r}"
                    )

            for acc in prog.state_accesses:
                rec = storage.get(acc.allocation_id)
                if rec.storage_class is StorageClass.TRANSIENT or rec.retired:
                    raise ValueError(
                        f"Program {prog.name!r} state access references transient/retired allocation {rec.name!r}"
                    )

            # Serving programs must bind executor-owned frame_index and submission_sequence.
            if prog.kind is not ProgramKind.STARTUP_TUNING:
                input_sources = {inp.source for inp in prog.inputs}
                if ValueSourceKind.FRAME_INDEX not in input_sources:
                    raise ValueError(f"Serving program {prog.name!r} must bind FRAME_INDEX")
                if ValueSourceKind.SUBMISSION_SEQUENCE not in input_sources:
                    raise ValueError(
                        f"Serving program {prog.name!r} must bind SUBMISSION_SEQUENCE"
                    )
                if prog.signature.binds_prefill_row and ValueSourceKind.PREFILL_ROW not in input_sources:
                    raise ValueError(f"MIXED program {prog.name!r} must bind PREFILL_ROW")

            for op in prog.ops:
                for b in op.bindings:
                    if b.kind is ArgBindingKind.BUFFER_OFFSET:
                        assert b.allocation_id is not None
                        rec = storage.get(b.allocation_id)
                        if rec.storage_class is StorageClass.TRANSIENT or rec.retired:
                            raise ValueError(
                                f"Program {prog.name!r} op {op.op_index} binds transient/retired "
                                f"allocation {rec.name!r}"
                            )
                        if rec.sizing is None and rec.nbytes > 0 and b.byte_offset >= rec.nbytes:
                            raise ValueError(
                                f"Program {prog.name!r} op {op.op_index} binding offset {b.byte_offset} "
                                f">= allocation {rec.name!r} size {rec.nbytes}"
                            )
                    elif b.kind is ArgBindingKind.TENSOR_DESC:
                        assert b.tensor_desc_id is not None
                        if b.tensor_desc_id not in self._tensor_ids:
                            raise ValueError(
                                f"Program {prog.name!r} op {op.op_index} references unregistered "
                                f"TensorDescId {b.tensor_desc_id}"
                            )

    def __len__(self) -> int:
        return len(self.programs)


__all__ = [
    "ArgBindingKind",
    "BANNED_PROGRAM_KINDS",
    "BarrierKind",
    "InputIndexingKind",
    "MTL4_MAX_BUFFER_BIND_COUNT",
    "OpRecord",
    "OpType",
    "ProgramCatalog",
    "ProgramKind",
    "ProgramRecorder",
    "ProgramSignature",
    "RecordedProgram",
    "ScalePlaneDescRecord",
    "StartupTuningSpec",
    "StateAccessKind",
    "StateAccessRecord",
    "SymbolicArgBinding",
    "TensorDescRecord",
    "VALID_PROGRAM_KINDS",
    "ValueBindingRecord",
    "ValueSourceKind",
    "validate_program_kind",
]
