"""1D strip-packing ``ScratchArena`` planner (#849) with qualification poison offsets.

Computes minimal reusable peak scratch bytes from exact op liveness intervals
``[first_op, last_op]``, emits 256-byte-aligned symbolic ``(allocation_id, byte_offset)``
bindings, and supports explicit poison guard bands (``0x7FC0_DEAD``) for M1 G4
poisoned-scratch qualification.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from smelt.preparation.core_storage import STATE_ALIGN_BYTES, align_up

SCRATCH_ALIGNMENT_BYTES: int = STATE_ALIGN_BYTES
POISON_PATTERN_U32: int = 0x7FC0_DEAD
POISON_PATTERN_BYTES: bytes = POISON_PATTERN_U32.to_bytes(4, byteorder="little", signed=False)


@dataclass(frozen=True, slots=True)
class ScratchTensorRequest:
    """Single program-local temporary buffer with exact inclusive op lifetime ``[first_op, last_op]``."""

    name: str
    nbytes: int
    first_op: int
    last_op: int
    alignment: int = SCRATCH_ALIGNMENT_BYTES
    program_name: str = ""

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("ScratchTensorRequest.name must be non-empty")
        if self.nbytes <= 0:
            raise ValueError(f"ScratchTensorRequest {self.name!r} nbytes must be > 0, got {self.nbytes}")
        if self.first_op < 0 or self.last_op < self.first_op:
            raise ValueError(
                f"ScratchTensorRequest {self.name!r} invalid interval [{self.first_op}, {self.last_op}]"
            )
        if (
            self.alignment < SCRATCH_ALIGNMENT_BYTES
            or (self.alignment & (self.alignment - 1)) != 0
        ):
            raise ValueError(
                f"ScratchTensorRequest {self.name!r} alignment ({self.alignment}) must be a "
                f"power of two >= {SCRATCH_ALIGNMENT_BYTES}"
            )

    @property
    def aligned_nbytes(self) -> int:
        return align_up(self.nbytes, self.alignment)


@dataclass(frozen=True, slots=True)
class ScratchBinding:
    """Resolved 256-byte-aligned symbolic binding inside ``ScratchArena``."""

    name: str
    allocation_id: int
    byte_offset: int
    nbytes: int
    aligned_nbytes: int
    first_op: int
    last_op: int
    poison_before_offset: int | None = None
    poison_after_offset: int | None = None

    @property
    def end_offset(self) -> int:
        return self.byte_offset + self.aligned_nbytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "allocation_id": self.allocation_id,
            "byte_offset": self.byte_offset,
            "nbytes": self.nbytes,
            "aligned_nbytes": self.aligned_nbytes,
            "first_op": self.first_op,
            "last_op": self.last_op,
            "poison_before_offset": self.poison_before_offset,
            "poison_after_offset": self.poison_after_offset,
        }


@dataclass(frozen=True, slots=True)
class ScratchPlan:
    """Result of 1D strip-packing for one program (or isolated op sequence)."""

    program_name: str
    allocation_id: int
    peak_bytes: int
    naive_sum_bytes: int
    bindings: tuple[ScratchBinding, ...]
    poison_guard_bytes: int = 0
    poison_regions: tuple[tuple[int, int], ...] = ()

    @property
    def compression_ratio(self) -> float:
        if self.peak_bytes == 0:
            return 1.0
        return self.naive_sum_bytes / self.peak_bytes

    def binding_for(self, name: str) -> ScratchBinding:
        for b in self.bindings:
            if b.name == name:
                return b
        raise KeyError(f"No ScratchBinding named {name!r} in program {self.program_name!r}")

    def verify_non_overlapping(self) -> None:
        """Exhaustively verify alignment, bounds, and zero lifetime-overlapping byte ranges."""
        if self.peak_bytes < 0 or (self.peak_bytes % SCRATCH_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"ScratchPlan peak_bytes ({self.peak_bytes}) must be {SCRATCH_ALIGNMENT_BYTES}-byte aligned"
            )
        seen_names: set[str] = set()
        for b in self.bindings:
            if b.name in seen_names:
                raise ValueError(f"Duplicate ScratchBinding name {b.name!r}")
            seen_names.add(b.name)
            if b.allocation_id != self.allocation_id:
                raise ValueError(
                    f"ScratchBinding {b.name!r} allocation_id {b.allocation_id} != plan {self.allocation_id}"
                )
            if b.byte_offset < 0 or (b.byte_offset % SCRATCH_ALIGNMENT_BYTES) != 0:
                raise ValueError(
                    f"ScratchBinding {b.name!r} offset {b.byte_offset} is not {SCRATCH_ALIGNMENT_BYTES}-byte aligned"
                )
            if b.end_offset > self.peak_bytes:
                raise ValueError(
                    f"ScratchBinding {b.name!r} end {b.end_offset} exceeds peak_bytes {self.peak_bytes}"
                )

        n = len(self.bindings)
        for i in range(n):
            a = self.bindings[i]
            for j in range(i + 1, n):
                b = self.bindings[j]
                # Check inclusive op-interval overlap.
                if a.first_op <= b.last_op and b.first_op <= a.last_op:
                    # Byte ranges must be strictly disjoint.
                    if a.byte_offset < b.end_offset and b.byte_offset < a.end_offset:
                        raise ValueError(
                            f"Overlapping ScratchBindings in {self.program_name!r}: "
                            f"{a.name!r} [{a.byte_offset}, {a.end_offset}) @ ops [{a.first_op}, {a.last_op}] "
                            f"vs {b.name!r} [{b.byte_offset}, {b.end_offset}) @ ops [{b.first_op}, {b.last_op}]"
                        )


@dataclass(frozen=True, slots=True)
class CatalogScratchPlan:
    """Shared ``ScratchArena`` plan across an entire ``ProgramCatalog``."""

    allocation_id: int
    peak_bytes: int
    program_plans: dict[str, ScratchPlan]
    poison_guard_bytes: int = 0

    @property
    def total_naive_bytes_max_program(self) -> int:
        if not self.program_plans:
            return 0
        return max(p.naive_sum_bytes for p in self.program_plans.values())

    @property
    def peak_program_name(self) -> str:
        if not self.program_plans:
            return ""
        return max(self.program_plans.values(), key=lambda p: p.peak_bytes).program_name

    def verify_all(self) -> None:
        for plan in self.program_plans.values():
            plan.verify_non_overlapping()
            if plan.peak_bytes > self.peak_bytes:
                raise ValueError(
                    f"Program {plan.program_name!r} scratch peak {plan.peak_bytes} > catalog peak {self.peak_bytes}"
                )


class ScratchArenaPlanner:
    """Deterministic 1D strip-packer (largest-size-first, lowest-fit-offset)."""

    def __init__(self, program_name: str = "") -> None:
        self.program_name = program_name
        self._requests: list[ScratchTensorRequest] = []
        self._names: set[str] = set()

    def add(
        self,
        name: str,
        nbytes: int,
        first_op: int,
        last_op: int,
        *,
        alignment: int = SCRATCH_ALIGNMENT_BYTES,
    ) -> ScratchTensorRequest:
        if name in self._names:
            raise ValueError(f"Duplicate scratch request name {name!r} in program {self.program_name!r}")
        req = ScratchTensorRequest(
            name=name,
            nbytes=nbytes,
            first_op=first_op,
            last_op=last_op,
            alignment=alignment,
            program_name=self.program_name,
        )
        self._requests.append(req)
        self._names.add(name)
        return req

    @property
    def requests(self) -> tuple[ScratchTensorRequest, ...]:
        return tuple(self._requests)

    def plan(
        self,
        allocation_id: int,
        *,
        poison_guard_bytes: int = 0,
        align_peak_to: int = SCRATCH_ALIGNMENT_BYTES,
    ) -> ScratchPlan:
        """Compute minimal 256-byte-aligned 1D strip-packed offsets and verify disjointness."""
        if allocation_id <= 0:
            raise ValueError(f"allocation_id must be positive, got {allocation_id}")
        if poison_guard_bytes < 0:
            raise ValueError(f"poison_guard_bytes must be >= 0, got {poison_guard_bytes}")
        if poison_guard_bytes > 0 and (poison_guard_bytes % SCRATCH_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"poison_guard_bytes ({poison_guard_bytes}) must be a multiple of {SCRATCH_ALIGNMENT_BYTES}"
            )
        if align_peak_to < SCRATCH_ALIGNMENT_BYTES or (align_peak_to & (align_peak_to - 1)) != 0:
            raise ValueError(
                f"align_peak_to ({align_peak_to}) must be a power of two >= {SCRATCH_ALIGNMENT_BYTES}"
            )

        if not self._requests:
            return ScratchPlan(
                program_name=self.program_name,
                allocation_id=allocation_id,
                peak_bytes=0,
                naive_sum_bytes=0,
                bindings=(),
                poison_guard_bytes=poison_guard_bytes,
                poison_regions=(),
            )

        # Deterministic largest-first ordering (tie-break by earliest first_op, longest span, name).
        order = sorted(
            range(len(self._requests)),
            key=lambda idx: (
                -self._requests[idx].aligned_nbytes,
                self._requests[idx].first_op,
                -(self._requests[idx].last_op - self._requests[idx].first_op),
                self._requests[idx].name,
            ),
        )

        # Track placed spans as (block_start, block_end, first_op, last_op).
        placed_spans: list[tuple[int, int, int, int]] = []
        bindings_by_index: dict[int, ScratchBinding] = {}
        poison_regions: list[tuple[int, int]] = []
        max_end = 0

        for idx in order:
            req = self._requests[idx]
            payload_size = req.aligned_nbytes
            total_span = payload_size + 2 * poison_guard_bytes

            # Collect conflicting spans whose op intervals intersect [req.first_op, req.last_op].
            conflicts = sorted(
                (
                    (s_start, s_end)
                    for (s_start, s_end, f_op, l_op) in placed_spans
                    if f_op <= req.last_op and req.first_op <= l_op
                ),
                key=lambda pair: (pair[0], pair[1]),
            )

            # Find lowest offset where the payload (after leading poison guard) satisfies req.alignment
            # and [block_start, block_start + total_span) overlaps no conflicting span.
            candidate = 0
            while True:
                data_offset = align_up(candidate + poison_guard_bytes, req.alignment)
                block_start = data_offset - poison_guard_bytes
                block_end = data_offset + payload_size + poison_guard_bytes

                bumped = False
                for c_start, c_end in conflicts:
                    if c_end <= block_start:
                        continue
                    if c_start >= block_end:
                        break
                    # Overlap: advance candidate past conflicting span.
                    candidate = c_end
                    bumped = True
                    break
                if not bumped:
                    break

            placed_spans.append((block_start, block_end, req.first_op, req.last_op))
            if block_end > max_end:
                max_end = block_end

            poison_before = block_start if poison_guard_bytes > 0 else None
            poison_after = (data_offset + payload_size) if poison_guard_bytes > 0 else None
            if poison_guard_bytes > 0:
                poison_regions.append((block_start, poison_guard_bytes))
                poison_regions.append((data_offset + payload_size, poison_guard_bytes))

            bindings_by_index[idx] = ScratchBinding(
                name=req.name,
                allocation_id=allocation_id,
                byte_offset=data_offset,
                nbytes=req.nbytes,
                aligned_nbytes=payload_size,
                first_op=req.first_op,
                last_op=req.last_op,
                poison_before_offset=poison_before,
                poison_after_offset=poison_after,
            )

        peak_bytes = align_up(max_end, align_peak_to)
        naive_sum = sum(r.aligned_nbytes for r in self._requests)
        ordered_bindings = tuple(bindings_by_index[i] for i in range(len(self._requests)))

        # Full-arena poison region always covers [0, peak_bytes) during M1 G4 qualification.
        if poison_guard_bytes == 0 and peak_bytes > 0:
            poison_regions.append((0, peak_bytes))

        result = ScratchPlan(
            program_name=self.program_name,
            allocation_id=allocation_id,
            peak_bytes=peak_bytes,
            naive_sum_bytes=naive_sum,
            bindings=ordered_bindings,
            poison_guard_bytes=poison_guard_bytes,
            poison_regions=tuple(sorted(set(poison_regions))),
        )
        result.verify_non_overlapping()
        return result


def plan_catalog_scratch(
    program_requests: Mapping[str, Sequence[ScratchTensorRequest]],
    allocation_id: int,
    *,
    poison_guard_bytes: int = 0,
    align_peak_to: int = SCRATCH_ALIGNMENT_BYTES,
) -> CatalogScratchPlan:
    """Strip-pack every program independently onto the shared rank ``ScratchArena``."""
    plans: dict[str, ScratchPlan] = {}
    peak = 0
    for prog_name, reqs in program_requests.items():
        planner = ScratchArenaPlanner(program_name=prog_name)
        for r in reqs:
            planner.add(r.name, r.nbytes, r.first_op, r.last_op, alignment=r.alignment)
        plan = planner.plan(
            allocation_id=allocation_id,
            poison_guard_bytes=poison_guard_bytes,
            align_peak_to=align_peak_to,
        )
        plans[prog_name] = plan
        if plan.peak_bytes > peak:
            peak = plan.peak_bytes

    catalog_plan = CatalogScratchPlan(
        allocation_id=allocation_id,
        peak_bytes=align_up(peak, align_peak_to) if peak > 0 else 0,
        program_plans=plans,
        poison_guard_bytes=poison_guard_bytes,
    )
    catalog_plan.verify_all()
    return catalog_plan


def make_poison_buffer(nbytes: int) -> bytearray:
    """Create a qualification buffer filled with repeating ``0x7FC0_DEAD`` (NaN/poison)."""
    if nbytes < 0:
        raise ValueError(f"nbytes must be >= 0, got {nbytes}")
    reps = (nbytes + 3) // 4
    return bytearray((POISON_PATTERN_BYTES * reps)[:nbytes])


__all__ = [
    "CatalogScratchPlan",
    "POISON_PATTERN_BYTES",
    "POISON_PATTERN_U32",
    "SCRATCH_ALIGNMENT_BYTES",
    "ScratchArenaPlanner",
    "ScratchBinding",
    "ScratchPlan",
    "ScratchTensorRequest",
    "make_poison_buffer",
    "plan_catalog_scratch",
]
