"""Strict 4-class `CoreStorage` lifetime manager and dynamic `Sizing` groups.

Mirrors Hyperflare's `ignition/preparation/core_storage.py` for Metal 4:
- Four explicit allocation lifetime classes:
  1. `PERSISTENT_WEIGHTS`: 16 KiB-aligned immutable weights, rotary & metadata tables.
  2. `RETAINED_STORAGE`: cross-program state, completion records, histograms, barriers,
     and runtime-sized `STATE_ROWS` (`ContinuationPool`) / `KV_PAGES` planes.
  3. `SCRATCH_ARENA`: program-local 256-byte-aligned 1D strip-packed temporaries.
  4. `TRANSIENT`: disposable loading/autotuning buffers strictly scoped to a context
     manager and retired before final memory planning.
- Symbolic `AllocationId` bindings and `TypedRelocation` records (zero raw GPU pointers).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

INGOT_PAGE_ALIGN_BYTES: int = 16_384
STATE_ALIGN_BYTES: int = 256
METAL4_STRIDE_ALIGN_BYTES: int = 128
VALID_CORE_ALIGNMENTS: frozenset[int] = frozenset(
    {METAL4_STRIDE_ALIGN_BYTES, STATE_ALIGN_BYTES, INGOT_PAGE_ALIGN_BYTES}
)


def align_up(value: int, alignment: int) -> int:
    """Round non-negative ``value`` up to a positive power-of-two ``alignment``."""
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return (value + alignment - 1) & ~(alignment - 1)


def is_aligned(value: int, alignment: int) -> bool:
    """Return True iff ``value`` is a non-negative multiple of power-of-two ``alignment``."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return value >= 0 and (value % alignment) == 0


class StorageClass(StrEnum):
    """The four strict allocation lifetime classes in superalloy (PLAN.md §2)."""

    PERSISTENT_WEIGHTS = "persistent_weights"
    RETAINED_STORAGE = "retained_storage"
    SCRATCH_ARENA = "scratch_arena"
    TRANSIENT = "transient"

    def to_proto_enum(self) -> int:
        return {
            StorageClass.PERSISTENT_WEIGHTS: 1,
            StorageClass.RETAINED_STORAGE: 2,
            StorageClass.SCRATCH_ARENA: 3,
            StorageClass.TRANSIENT: 4,
        }[self]


class DynamicCapacityGroup(StrEnum):
    """Runtime-sized dynamic cache groups resolved once at forge load time."""

    STATE_ROWS = "state_rows"
    KV_PAGES = "kv_pages"

    def to_proto_enum(self) -> int:
        return {
            DynamicCapacityGroup.STATE_ROWS: 1,
            DynamicCapacityGroup.KV_PAGES: 2,
        }[self]


class RelocationKind(IntEnum):
    """Typed 64-bit symbolic relocation kind patched at NativeModel::load."""

    GPU_ADDRESS_64 = 1
    TENSOR_RESOURCE_ID_64 = 2


@dataclass(frozen=True, slots=True)
class AllocationId:
    """Immutable symbolic identifier for a CoreStorage allocation."""

    id: int
    storage_class: StorageClass
    name: str

    def __post_init__(self) -> None:
        if self.id <= 0:
            raise ValueError(f"AllocationId.id must be positive (> 0), got {self.id}")
        if not self.name:
            raise ValueError("AllocationId.name must be non-empty")


@dataclass(frozen=True, slots=True)
class Sizing:
    """Dynamic runtime sizing descriptor for ``STATE_ROWS`` or ``KV_PAGES``."""

    group: DynamicCapacityGroup
    unit_bytes: int
    maximum: int = 0

    def validate(self) -> None:
        if self.unit_bytes <= 0:
            raise ValueError(f"Sizing.unit_bytes must be > 0, got {self.unit_bytes}")
        if self.unit_bytes % STATE_ALIGN_BYTES != 0:
            raise ValueError(
                f"Sizing.unit_bytes ({self.unit_bytes}) for {self.group.value} must be "
                f"{STATE_ALIGN_BYTES}-byte aligned"
            )
        if self.maximum < 0:
            raise ValueError(f"Sizing.maximum must be >= 0, got {self.maximum}")

    def bytes_for_units(self, units: int) -> int:
        if units < 0:
            raise ValueError(f"units must be >= 0, got {units}")
        if self.maximum > 0 and units > self.maximum:
            raise ValueError(
                f"Requested {units} units for {self.group.value} exceeds maximum {self.maximum}"
            )
        return units * self.unit_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "group": self.group.value,
            "unit_bytes": self.unit_bytes,
            "maximum": self.maximum,
        }


@dataclass(frozen=True, slots=True)
class TypedRelocation:
    """Explicit 64-bit pointer relocation applied before replay."""

    offset: int
    target_allocation_id: int
    target_offset: int
    kind: RelocationKind = RelocationKind.GPU_ADDRESS_64

    def validate(self) -> None:
        if self.offset < 0 or (self.offset % 8) != 0:
            raise ValueError(f"Relocation offset ({self.offset}) must be 8-byte aligned")
        if self.target_allocation_id <= 0:
            raise ValueError("Relocation target_allocation_id must be > 0")
        if self.target_offset < 0:
            raise ValueError("Relocation target_offset must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "offset": self.offset,
            "target_allocation_id": self.target_allocation_id,
            "target_offset": self.target_offset,
            "kind": int(self.kind),
        }


@dataclass(slots=True)
class AllocationRecord:
    """Concrete tracked allocation inside ``CoreStorage``."""

    allocation_id: AllocationId
    nbytes: int
    alignment: int
    dtype: str = "u8"
    shape: tuple[int, ...] = ()
    sizing: Sizing | None = None
    relocations: list[TypedRelocation] = field(default_factory=list)
    retired: bool = False
    payload_name: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> int:
        return self.allocation_id.id

    @property
    def name(self) -> str:
        return self.allocation_id.name

    @property
    def storage_class(self) -> StorageClass:
        return self.allocation_id.storage_class

    @property
    def aligned_nbytes(self) -> int:
        return align_up(self.nbytes, self.alignment) if self.nbytes > 0 else 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "storage_class": self.storage_class.value,
            "nbytes": self.nbytes,
            "alignment": self.alignment,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "relocations": [r.to_dict() for r in self.relocations],
        }
        if self.sizing is not None:
            out["sizing"] = self.sizing.to_dict()
        if self.payload_name is not None:
            out["payload_name"] = self.payload_name
        return out


@dataclass(frozen=True, slots=True)
class StorageSummary:
    """Aggregate byte accounting across all 4 classes + dynamic groups."""

    persistent_weights_bytes: int
    persistent_weights_aligned_bytes: int
    retained_storage_bytes: int
    scratch_arena_bytes: int
    dynamic_state_rows_bytes: int
    dynamic_kv_pages_bytes: int
    active_transient_bytes: int
    peak_transient_bytes: int
    allocation_count: int
    retired_transient_count: int

    @property
    def total_fixed_bytes(self) -> int:
        return (
            self.persistent_weights_aligned_bytes
            + self.retained_storage_bytes
            + self.scratch_arena_bytes
        )

    @property
    def total_serving_bytes(self) -> int:
        return (
            self.total_fixed_bytes
            + self.dynamic_state_rows_bytes
            + self.dynamic_kv_pages_bytes
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "persistent_weights_bytes": self.persistent_weights_bytes,
            "persistent_weights_aligned_bytes": self.persistent_weights_aligned_bytes,
            "retained_storage_bytes": self.retained_storage_bytes,
            "scratch_arena_bytes": self.scratch_arena_bytes,
            "dynamic_state_rows_bytes": self.dynamic_state_rows_bytes,
            "dynamic_kv_pages_bytes": self.dynamic_kv_pages_bytes,
            "active_transient_bytes": self.active_transient_bytes,
            "peak_transient_bytes": self.peak_transient_bytes,
            "total_fixed_bytes": self.total_fixed_bytes,
            "total_serving_bytes": self.total_serving_bytes,
            "allocation_count": self.allocation_count,
            "retired_transient_count": self.retired_transient_count,
        }


class TransientScope:
    """Scoped handle for ephemeral preparation allocations retired on exit."""

    def __init__(self, storage: CoreStorage, scope_name: str) -> None:
        self._storage = storage
        self.scope_name = scope_name
        self._alloc_ids: list[int] = []
        self._closed = False

    def allocate(
        self,
        name: str,
        nbytes: int,
        *,
        alignment: int = METAL4_STRIDE_ALIGN_BYTES,
        dtype: str = "u8",
        shape: tuple[int, ...] = (),
    ) -> AllocationRecord:
        if self._closed:
            raise RuntimeError(f"TransientScope {self.scope_name!r} is already closed")
        rec = self._storage._allocate_transient_internal(
            name=name,
            nbytes=nbytes,
            alignment=alignment,
            dtype=dtype,
            shape=shape,
        )
        self._alloc_ids.append(rec.id)
        return rec

    @property
    def allocation_ids(self) -> tuple[int, ...]:
        return tuple(self._alloc_ids)

    def _retire_all(self) -> int:
        if self._closed:
            return 0
        self._closed = True
        freed = 0
        for alloc_id in self._alloc_ids:
            freed += self._storage._retire_transient(alloc_id)
        return freed


class CoreStorage:
    """Strict 4-class allocation tracker for preparation and ingot export.

    Enforces:
    - Unique symbolic ``AllocationId`` per allocation.
    - Alignment laws: 16 KiB for ``PERSISTENT_WEIGHTS`` (or 128 B sub-page when
      explicitly marked), 256 B for ``RETAINED_STORAGE`` & ``SCRATCH_ARENA``,
      and >= 128 B power-of-two for ``TRANSIENT``.
    - At most one ``STATE_ROWS`` dynamic allocation per rank and one or more
      ``KV_PAGES`` plane allocations per rank.
    - All ``TRANSIENT`` allocations must be created inside ``transient_scope()``
      and retired before final memory planning / export.
    """

    def __init__(self, *, rank: int = 0) -> None:
        if rank < 0:
            raise ValueError(f"rank must be >= 0, got {rank}")
        self.rank = rank
        self._next_id: int = 1
        self._records: dict[int, AllocationRecord] = {}
        self._by_name: dict[str, int] = {}
        self._active_transient_scopes: int = 0
        self._active_transient_bytes: int = 0
        self._peak_transient_bytes: int = 0
        self._state_rows_alloc_id: int | None = None
        self._kv_plane_alloc_ids: list[int] = []
        self._scratch_arena_alloc_id: int | None = None

    def _validate_class_alignment(
        self,
        storage_class: StorageClass,
        alignment: int,
        *,
        allow_subpage_persistent: bool = False,
    ) -> None:
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be a positive power of two, got {alignment}")
        if storage_class is StorageClass.PERSISTENT_WEIGHTS:
            min_align = METAL4_STRIDE_ALIGN_BYTES if allow_subpage_persistent else INGOT_PAGE_ALIGN_BYTES
            if alignment < min_align or (alignment % min_align) != 0:
                raise ValueError(
                    f"PERSISTENT_WEIGHTS alignment ({alignment}) must be a multiple of {min_align} B"
                )
        elif storage_class in (StorageClass.RETAINED_STORAGE, StorageClass.SCRATCH_ARENA):
            if alignment < STATE_ALIGN_BYTES or (alignment % STATE_ALIGN_BYTES) != 0:
                raise ValueError(
                    f"{storage_class.value} alignment ({alignment}) must be a multiple of {STATE_ALIGN_BYTES} B"
                )
        elif storage_class is StorageClass.TRANSIENT:
            if alignment < METAL4_STRIDE_ALIGN_BYTES or (alignment % METAL4_STRIDE_ALIGN_BYTES) != 0:
                raise ValueError(
                    f"TRANSIENT alignment ({alignment}) must be a multiple of {METAL4_STRIDE_ALIGN_BYTES} B"
                )

    def _register(
        self,
        *,
        name: str,
        storage_class: StorageClass,
        nbytes: int,
        alignment: int,
        dtype: str = "u8",
        shape: tuple[int, ...] = (),
        sizing: Sizing | None = None,
        payload_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        allow_subpage_persistent: bool = False,
    ) -> AllocationRecord:
        if not name:
            raise ValueError("Allocation name must be non-empty")
        if name in self._by_name:
            raise ValueError(f"Duplicate CoreStorage allocation name: {name!r}")
        if nbytes < 0:
            raise ValueError(f"Allocation {name!r} nbytes must be >= 0, got {nbytes}")
        if storage_class is not StorageClass.SCRATCH_ARENA and sizing is None and nbytes == 0:
            raise ValueError(f"Static allocation {name!r} ({storage_class.value}) requires nbytes > 0")
        self._validate_class_alignment(
            storage_class, alignment, allow_subpage_persistent=allow_subpage_persistent
        )
        if sizing is not None:
            sizing.validate()

        alloc_id = AllocationId(id=self._next_id, storage_class=storage_class, name=name)
        self._next_id += 1
        rec = AllocationRecord(
            allocation_id=alloc_id,
            nbytes=nbytes,
            alignment=alignment,
            dtype=dtype,
            shape=tuple(shape),
            sizing=sizing,
            payload_name=payload_name,
            metadata=dict(metadata) if metadata else {},
        )
        self._records[rec.id] = rec
        self._by_name[name] = rec.id
        return rec

    def allocate_persistent(
        self,
        name: str,
        nbytes: int,
        *,
        alignment: int = INGOT_PAGE_ALIGN_BYTES,
        dtype: str = "u8",
        shape: tuple[int, ...] = (),
        payload_name: str | None = None,
        allow_subpage: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> AllocationRecord:
        """Allocate a 16 KiB-aligned immutable weight or constant table."""
        return self._register(
            name=name,
            storage_class=StorageClass.PERSISTENT_WEIGHTS,
            nbytes=nbytes,
            alignment=alignment,
            dtype=dtype,
            shape=shape,
            payload_name=payload_name or name,
            metadata=metadata,
            allow_subpage_persistent=allow_subpage,
        )

    def allocate_retained(
        self,
        name: str,
        nbytes: int,
        *,
        alignment: int = STATE_ALIGN_BYTES,
        dtype: str = "u8",
        shape: tuple[int, ...] = (),
        metadata: dict[str, Any] | None = None,
    ) -> AllocationRecord:
        """Allocate cross-program retained GPU storage (256 B aligned)."""
        return self._register(
            name=name,
            storage_class=StorageClass.RETAINED_STORAGE,
            nbytes=nbytes,
            alignment=alignment,
            dtype=dtype,
            shape=shape,
            metadata=metadata,
        )

    def allocate_dynamic(
        self,
        name: str,
        sizing: Sizing,
        *,
        planned_units: int = 0,
        alignment: int = INGOT_PAGE_ALIGN_BYTES,
        dtype: str = "u8",
        metadata: dict[str, Any] | None = None,
    ) -> AllocationRecord:
        """Register a runtime-sized ``STATE_ROWS`` or ``KV_PAGES`` allocation."""
        sizing.validate()
        if sizing.group is DynamicCapacityGroup.STATE_ROWS:
            if self._state_rows_alloc_id is not None:
                raise ValueError(
                    "Only one STATE_ROWS (ContinuationPool) allocation is allowed per rank"
                )
        planned_bytes = sizing.bytes_for_units(planned_units) if planned_units > 0 else 0
        rec = self._register(
            name=name,
            storage_class=StorageClass.RETAINED_STORAGE,
            nbytes=planned_bytes,
            alignment=alignment,
            dtype=dtype,
            sizing=sizing,
            metadata=metadata,
        )
        if sizing.group is DynamicCapacityGroup.STATE_ROWS:
            self._state_rows_alloc_id = rec.id
        elif sizing.group is DynamicCapacityGroup.KV_PAGES:
            self._kv_plane_alloc_ids.append(rec.id)
        return rec

    def allocate_scratch_arena(
        self,
        name: str = "scratch_arena",
        nbytes: int = 0,
        *,
        alignment: int = STATE_ALIGN_BYTES,
    ) -> AllocationRecord:
        """Allocate or retrieve the single strip-packed ``SCRATCH_ARENA`` for this rank."""
        if self._scratch_arena_alloc_id is not None:
            existing = self._records[self._scratch_arena_alloc_id]
            if existing.name != name:
                raise ValueError(
                    f"ScratchArena already registered as {existing.name!r} (requested {name!r})"
                )
            if nbytes > existing.nbytes:
                existing.nbytes = align_up(nbytes, existing.alignment)
            return existing
        aligned_size = align_up(nbytes, alignment) if nbytes > 0 else 0
        rec = self._register(
            name=name,
            storage_class=StorageClass.SCRATCH_ARENA,
            nbytes=aligned_size,
            alignment=alignment,
        )
        self._scratch_arena_alloc_id = rec.id
        return rec

    def update_scratch_arena_bytes(self, nbytes: int) -> AllocationRecord:
        """Update the peak strip-packed byte size of the rank's ``ScratchArena``."""
        if self._scratch_arena_alloc_id is None:
            return self.allocate_scratch_arena(nbytes=nbytes)
        rec = self._records[self._scratch_arena_alloc_id]
        if nbytes < 0:
            raise ValueError(f"ScratchArena nbytes must be >= 0, got {nbytes}")
        rec.nbytes = align_up(nbytes, rec.alignment) if nbytes > 0 else 0
        return rec

    @contextmanager
    def transient_scope(self, name: str = "transient") -> Iterator[TransientScope]:
        """Context manager ensuring all ephemeral setup allocations retire before planning."""
        scope = TransientScope(self, name)
        self._active_transient_scopes += 1
        try:
            yield scope
        finally:
            scope._retire_all()
            self._active_transient_scopes -= 1

    def _allocate_transient_internal(
        self,
        *,
        name: str,
        nbytes: int,
        alignment: int,
        dtype: str,
        shape: tuple[int, ...],
    ) -> AllocationRecord:
        if self._active_transient_scopes <= 0:
            raise RuntimeError(
                "TRANSIENT allocations are only permitted inside `with storage.transient_scope():`"
            )
        rec = self._register(
            name=name,
            storage_class=StorageClass.TRANSIENT,
            nbytes=nbytes,
            alignment=alignment,
            dtype=dtype,
            shape=shape,
        )
        self._active_transient_bytes += rec.aligned_nbytes
        if self._active_transient_bytes > self._peak_transient_bytes:
            self._peak_transient_bytes = self._active_transient_bytes
        return rec

    def _retire_transient(self, alloc_id: int) -> int:
        rec = self._records[alloc_id]
        if rec.storage_class is not StorageClass.TRANSIENT:
            raise ValueError(f"Cannot retire non-transient allocation {rec.name!r}")
        if rec.retired:
            return 0
        rec.retired = True
        freed = rec.aligned_nbytes
        self._active_transient_bytes = max(0, self._active_transient_bytes - freed)
        return freed

    def add_relocation(self, allocation_id: int, relocation: TypedRelocation) -> None:
        """Attach an explicit symbolic 64-bit relocation to an exportable allocation."""
        relocation.validate()
        src = self.get(allocation_id)
        dst = self.get(relocation.target_allocation_id)
        if src.storage_class is StorageClass.TRANSIENT or src.retired:
            raise ValueError(f"Cannot attach relocation to transient/retired allocation {src.name!r}")
        if dst.storage_class is StorageClass.TRANSIENT or dst.retired:
            raise ValueError(
                f"Cannot relocate to transient/retired target allocation {dst.name!r}"
            )
        if src.nbytes > 0 and relocation.offset + 8 > src.nbytes:
            raise ValueError(
                f"Relocation offset {relocation.offset} + 8 exceeds allocation {src.name!r} size {src.nbytes}"
            )
        src.relocations.append(relocation)

    def get(self, allocation_id: int) -> AllocationRecord:
        if allocation_id not in self._records:
            raise KeyError(f"Unknown AllocationId: {allocation_id}")
        return self._records[allocation_id]

    def by_name(self, name: str) -> AllocationRecord:
        if name not in self._by_name:
            raise KeyError(f"Unknown CoreStorage allocation name: {name!r}")
        return self._records[self._by_name[name]]

    def has_name(self, name: str) -> bool:
        return name in self._by_name

    @property
    def state_rows_allocation(self) -> AllocationRecord | None:
        return (
            self._records[self._state_rows_alloc_id]
            if self._state_rows_alloc_id is not None
            else None
        )

    @property
    def kv_plane_allocations(self) -> tuple[AllocationRecord, ...]:
        return tuple(self._records[aid] for aid in self._kv_plane_alloc_ids)

    @property
    def scratch_arena_allocation(self) -> AllocationRecord | None:
        return (
            self._records[self._scratch_arena_alloc_id]
            if self._scratch_arena_alloc_id is not None
            else None
        )

    def allocations_by_class(
        self, storage_class: StorageClass, *, include_retired: bool = False
    ) -> tuple[AllocationRecord, ...]:
        return tuple(
            rec
            for rec in self._records.values()
            if rec.storage_class is storage_class and (include_retired or not rec.retired)
        )

    def assert_no_active_transients(self) -> None:
        active = self.allocations_by_class(StorageClass.TRANSIENT, include_retired=False)
        if active:
            names = ", ".join(r.name for r in active)
            raise RuntimeError(
                f"Unretired TRANSIENT allocations remain before final memory planning: {names}"
            )

    def exportable_allocations(self) -> tuple[AllocationRecord, ...]:
        """Return all non-transient allocations for ingot export, asserting zero active transients."""
        self.assert_no_active_transients()
        return tuple(
            rec
            for rec in self._records.values()
            if rec.storage_class is not StorageClass.TRANSIENT
        )

    def summary(self) -> StorageSummary:
        persistent_raw = 0
        persistent_aligned = 0
        retained_fixed = 0
        scratch = 0
        dyn_state = 0
        dyn_kv = 0
        retired_transients = 0

        for rec in self._records.values():
            if rec.storage_class is StorageClass.PERSISTENT_WEIGHTS:
                persistent_raw += rec.nbytes
                persistent_aligned += rec.aligned_nbytes
            elif rec.storage_class is StorageClass.RETAINED_STORAGE:
                if rec.sizing is None:
                    retained_fixed += rec.aligned_nbytes
                elif rec.sizing.group is DynamicCapacityGroup.STATE_ROWS:
                    dyn_state += align_up(rec.nbytes, rec.alignment) if rec.nbytes > 0 else 0
                elif rec.sizing.group is DynamicCapacityGroup.KV_PAGES:
                    dyn_kv += align_up(rec.nbytes, rec.alignment) if rec.nbytes > 0 else 0
            elif rec.storage_class is StorageClass.SCRATCH_ARENA:
                scratch += rec.aligned_nbytes
            elif rec.storage_class is StorageClass.TRANSIENT and rec.retired:
                retired_transients += 1

        return StorageSummary(
            persistent_weights_bytes=persistent_raw,
            persistent_weights_aligned_bytes=persistent_aligned,
            retained_storage_bytes=retained_fixed,
            scratch_arena_bytes=scratch,
            dynamic_state_rows_bytes=dyn_state,
            dynamic_kv_pages_bytes=dyn_kv,
            active_transient_bytes=self._active_transient_bytes,
            peak_transient_bytes=self._peak_transient_bytes,
            allocation_count=sum(
                1 for r in self._records.values() if r.storage_class is not StorageClass.TRANSIENT
            ),
            retired_transient_count=retired_transients,
        )


__all__ = [
    "AllocationId",
    "AllocationRecord",
    "CoreStorage",
    "DynamicCapacityGroup",
    "INGOT_PAGE_ALIGN_BYTES",
    "METAL4_STRIDE_ALIGN_BYTES",
    "RelocationKind",
    "STATE_ALIGN_BYTES",
    "Sizing",
    "StorageClass",
    "StorageSummary",
    "TransientScope",
    "TypedRelocation",
    "VALID_CORE_ALIGNMENTS",
    "align_up",
    "is_aligned",
]
