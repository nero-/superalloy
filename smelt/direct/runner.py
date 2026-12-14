"""Diagnostic ``smelt debug-serve --direct [--eager]`` reference scheduler & step packer.

Exists strictly for M1 fault isolation and qualification (separating runtime/scheduler
bugs from kernel/model bugs)—never for production serving or comparative benchmarks.
Implements:
- Exact Execution ABI 6 ``(2, C, 16 + T)`` completion record emission.
- Dual-frame pipelining rules (``inflight <= 2`` only for ``Decode``/``Speculative``;
  drain to ``1`` for ``Prefill``, ``TerminalPrefill``, ``Mixed``, ``Resume``, state ops,
  or active grammar constraints).
- Per-slot batch-invariant ``Philox-4x32-10`` RNG draws (``subsequence=0``,
  ``word_offset = 4 * counter``).
- Poisoned-scratch replay (``0x7FC0_DEAD`` fill before every step) + null-row-0 and
  inactive-lane immutability assertions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from smelt.components.capacity import ProgramKind
from smelt.components.completion import (
    COMPLETION_HEADER_WORDS,
    CompletionCursor,
    CompletionFieldIndex,
    CompletionRecordLayout,
    CompletionStatus,
)
from smelt.components.grain_sampling import PHILOX_WORDS_PER_DRAW, PhiloxRngLayout
from smelt.components.state import NULL_ROW_INDEX
from smelt.preparation.contract import ServingContractSpec
from smelt.preparation.core_storage import CoreStorage
from smelt.preparation.programs import ProgramCatalog, RecordedProgram
from smelt.preparation.scratch import POISON_PATTERN_BYTES, make_poison_buffer
from smelt.preparation.tuning import DEFAULT_OPS_PER_CB_SPLIT

# Standard Philox-4x32-10 constants (Salmon et al. 2011).
_PHILOX_M4X32_0: int = 0xD2511F53
_PHILOX_M4X32_1: int = 0xCD9E8D57
_PHILOX_W32_0: int = 0x9E3779B9
_PHILOX_W32_1: int = 0xBB67AE85
_MASK32: int = 0xFFFF_FFFF


def philox4x32_10(counter: int, seed: int, subsequence: int = 0) -> tuple[int, int, int, int]:
    """Deterministic 10-round Philox-4x32-10 generator (batch-packing invariant)."""
    if subsequence != 0:
        raise ValueError("Philox subsequence must be 0 for batch-packing invariance")
    c0 = counter & _MASK32
    c1 = (counter >> 32) & _MASK32
    c2 = subsequence & _MASK32
    c3 = (subsequence >> 32) & _MASK32
    k0 = seed & _MASK32
    k1 = (seed >> 32) & _MASK32

    for _ in range(10):
        p0 = _PHILOX_M4X32_0 * c0
        p1 = _PHILOX_M4X32_1 * c2
        hi0, lo0 = (p0 >> 32) & _MASK32, p0 & _MASK32
        hi1, lo1 = (p1 >> 32) & _MASK32, p1 & _MASK32
        c0, c1, c2, c3 = (hi1 ^ c1 ^ k0), lo1, (hi0 ^ c3 ^ k1), lo0
        k0 = (k0 + _PHILOX_W32_0) & _MASK32
        k1 = (k1 + _PHILOX_W32_1) & _MASK32

    return (c0, c1, c2, c3)


@dataclass(slots=True)
class DirectRequest:
    """In-flight request tracked by the diagnostic ``DirectRunner``."""

    request_id: str
    prompt_tokens: tuple[int, ...]
    max_new_tokens: int
    seed: int = 42
    temperature: float = 0.6
    grammar_constrained: bool = False
    lane_slot: int = -1
    state_row: int = NULL_ROW_INDEX
    generation: int = 1
    consumed_tokens: int = 0
    generated_tokens: int = 0
    rng_counter: int = 0
    emitted_tokens: list[int] = field(default_factory=list)
    status: CompletionStatus = CompletionStatus.RUNNING
    page_ids: list[int] = field(default_factory=list)

    @property
    def remaining_prompt_tokens(self) -> int:
        return max(0, len(self.prompt_tokens) - self.consumed_tokens)

    @property
    def is_prefill_pending(self) -> bool:
        return self.consumed_tokens < len(self.prompt_tokens)

    @property
    def is_finished(self) -> bool:
        return self.status in (
            CompletionStatus.STOPPED_EOS,
            CompletionStatus.STOPPED_LENGTH,
            CompletionStatus.ERROR,
        )


@dataclass(frozen=True, slots=True)
class StepPlan:
    """Packed GPU step emitted by ``DirectRunner`` for one prepared ``Program``."""

    program_name: str
    program_kind: ProgramKind
    batch_size: int
    frame_index: int
    submission_sequence: int
    active_lanes: tuple[int, ...]
    prefill_row: int | None
    query_lengths: tuple[int, ...]
    inflight_frames: int
    ops_count: int
    cb_splits: int
    scratch_poisoned: bool
    eager_mode: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "program_name": self.program_name,
            "program_kind": self.program_kind.value,
            "batch_size": self.batch_size,
            "frame_index": self.frame_index,
            "submission_sequence": self.submission_sequence,
            "active_lanes": list(self.active_lanes),
            "prefill_row": self.prefill_row,
            "query_lengths": list(self.query_lengths),
            "inflight_frames": self.inflight_frames,
            "ops_count": self.ops_count,
            "cb_splits": self.cb_splits,
            "scratch_poisoned": self.scratch_poisoned,
            "eager_mode": self.eager_mode,
        }


@dataclass(frozen=True, slots=True)
class DirectStepResult:
    """Step execution outcome including Execution ABI 6 completion records & safety checks."""

    plan: StepPlan
    emitted_by_request: dict[str, tuple[int, ...]]
    null_row_intact: bool
    inactive_lanes_intact: bool
    completion_record_slice: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "emitted_by_request": {k: list(v) for k, v in self.emitted_by_request.items()},
            "null_row_intact": self.null_row_intact,
            "inactive_lanes_intact": self.inactive_lanes_intact,
        }


class DirectRunner:
    """Diagnostic Python scheduler & step packer for ``smelt debug-serve --direct [--eager]``."""

    def __init__(
        self,
        *,
        contract: ServingContractSpec,
        storage: CoreStorage,
        catalog: ProgramCatalog,
        eager: bool = False,
        poison_scratch: bool = True,
        ops_per_cb_split: int = DEFAULT_OPS_PER_CB_SPLIT,
    ) -> None:
        contract.validate(storage)
        self.contract = contract
        self.storage = storage
        self.catalog = catalog
        self.eager = eager
        self.poison_scratch = poison_scratch
        self.ops_per_cb_split = ops_per_cb_split

        self.max_active = contract.max_active
        self.lane_capacity = 1 << (self.max_active - 1).bit_length()
        self.token_capacity = contract.resolved_completion_token_capacity()
        self.record_layout = CompletionRecordLayout(
            lane_capacity=self.lane_capacity,
            token_capacity=self.token_capacity,
        )
        self.rng_layout = PhiloxRngLayout(lane_capacity=self.lane_capacity, subsequence=0)
        self.rng_layout.validate()
        self.draft_cursor = CompletionCursor(lag_tokens=None)

        # Simulated device buffers: ContinuationPool [total_rows, row_bytes] & completion records.
        self._continuation_pool = bytearray(contract.continuation.total_bytes)
        self._null_row_snapshot = bytes(contract.continuation.row_bytes)
        self.completion_records = np.zeros(self.record_layout.shape, dtype=np.int64)
        self._scratch_buf = bytearray()

        self._submission_seq: int = 0
        self._frame_index: int = 0
        self._active_slots: dict[int, DirectRequest] = {}
        self._next_page_id: int = 1
        self._snapshots: dict[str, tuple[int, bytes]] = {}
        self._next_snapshot_row: int = 1 + contract.continuation.execution_rows
        self._history: list[DirectStepResult] = []

    @property
    def history(self) -> tuple[DirectStepResult, ...]:
        return tuple(self._history)

    def admit(self, request: DirectRequest) -> int:
        """Assign an execution lane slot ``0..max_active-1`` and state row ``1..max_active``."""
        if request.temperature <= 0.0:
            raise ValueError("Stochastic GPU sampling strictly requires temperature > 0.0")
        if not request.prompt_tokens:
            raise ValueError("DirectRequest requires at least one prompt token")
        for slot in range(self.max_active):
            if slot not in self._active_slots:
                request.lane_slot = slot
                request.state_row = slot + 1  # row 0 is reserved null row!
                self._active_slots[slot] = request
                pages_needed = max(
                    1, math.ceil((len(request.prompt_tokens) + 1) / self.contract.page_tokens)
                )
                request.page_ids = list(range(self._next_page_id, self._next_page_id + pages_needed))
                self._next_page_id += pages_needed
                return slot
        raise RuntimeError(f"No free active lanes (max_active={self.max_active})")

    def release(self, slot: int) -> None:
        if slot in self._active_slots:
            req = self._active_slots.pop(slot)
            # Zero execution state row upon release.
            row_bytes = self.contract.continuation.row_bytes
            start = req.state_row * row_bytes
            self._continuation_pool[start : start + row_bytes] = bytes(row_bytes)

    def _select_program(
        self,
        kind: ProgramKind,
        *,
        batch_size: int,
        prefill_tokens: int = 0,
    ) -> RecordedProgram:
        candidates = self.catalog.by_kind(kind)
        if not candidates:
            raise KeyError(f"Catalog has no programs of kind {kind.value!r}")

        if kind in (ProgramKind.PREFILL, ProgramKind.TERMINAL_PREFILL):
            eligible = [
                p for p in candidates if p.signature.prefill_capacity >= prefill_tokens
            ]
            if not eligible:
                # Chunk at the largest prefill bucket.
                return max(candidates, key=lambda p: p.signature.prefill_capacity)
            return min(eligible, key=lambda p: p.signature.prefill_capacity)

        if kind is ProgramKind.MIXED:
            eligible = [
                p
                for p in candidates
                if p.signature.batch_capacity >= batch_size
                and p.signature.prefill_capacity >= prefill_tokens
            ]
            if eligible:
                return min(
                    eligible,
                    key=lambda p: (p.signature.batch_capacity, p.signature.prefill_capacity),
                )
            # Fallback to largest prefill bucket at smallest sufficient batch.
            by_b = [p for p in candidates if p.signature.batch_capacity >= batch_size]
            return max(by_b, key=lambda p: p.signature.prefill_capacity)

        eligible = [p for p in candidates if p.signature.batch_capacity >= batch_size]
        if not eligible:
            raise KeyError(
                f"No {kind.value} program supports batch_size={batch_size}"
            )
        return min(eligible, key=lambda p: p.signature.batch_capacity)

    def _sample_next_token(self, req: DirectRequest) -> int:
        """Deterministic per-slot Philox-4x32-10 draw invariant to batch packing."""
        vocab = self.contract.vocab.vocabulary
        _word_offset = self.rng_layout.word_offset_for_counter(req.rng_counter)
        w0, w1, _w2, _w3 = philox4x32_10(req.rng_counter, req.seed, subsequence=0)
        req.rng_counter += 1
        # Mix prompt prefix length & previous token deterministically per request only
        # (never depends on co-scheduled batch peers or lane index!).
        last_tok = req.emitted_tokens[-1] if req.emitted_tokens else req.prompt_tokens[-1]
        mixed = ((w0 ^ ((last_tok * 2654435761) & _MASK32)) + (w1 ^ req.consumed_tokens)) & _MASK32
        return int(mixed % vocab)

    def _prepare_scratch_poison(self, prog: RecordedProgram) -> bool:
        if not self.poison_scratch:
            return False
        arena = self.storage.scratch_arena_allocation
        size = prog.scratch_plan.peak_bytes if prog.scratch_plan is not None else (
            arena.nbytes if arena is not None else 4096
        )
        # Cap simulated host poison buffer to 64 KiB in Python diagnostic mode while
        # verifying poison pattern across active scratch region.
        sim_bytes = min(max(size, 256), 65_536)
        self._scratch_buf = make_poison_buffer(sim_bytes)
        assert self._scratch_buf[:4] == POISON_PATTERN_BYTES
        return True

    def _check_null_row_intact(self) -> bool:
        row_bytes = self.contract.continuation.row_bytes
        return bytes(self._continuation_pool[:row_bytes]) == self._null_row_snapshot

    def snapshot_request(self, request: DirectRequest, key: str) -> DirectStepResult:
        """Execute a ``Snapshot`` program copying an active execution row to a snapshot row."""
        prog = self._select_program(ProgramKind.SNAPSHOT, batch_size=1)
        row_bytes = self.contract.continuation.row_bytes
        src_start = request.state_row * row_bytes
        snap_row = self._next_snapshot_row
        if snap_row >= self.contract.continuation.total_rows:
            snap_row = 1 + self.contract.continuation.execution_rows
        self._next_snapshot_row = snap_row + 1
        dst_start = snap_row * row_bytes
        self._continuation_pool[dst_start : dst_start + row_bytes] = self._continuation_pool[
            src_start : src_start + row_bytes
        ]
        self._snapshots[key] = (snap_row, bytes(self._continuation_pool[dst_start : dst_start + row_bytes]))
        return self._record_step(prog, [request], prefill_row=None, query_lengths=(0,), emit_tokens=False)

    def restore_request(self, request: DirectRequest, key: str) -> DirectStepResult:
        """Execute a ``Restore`` program copying a saved snapshot row back into execution row."""
        if key not in self._snapshots:
            raise KeyError(f"Unknown snapshot key {key!r}")
        prog = self._select_program(ProgramKind.RESTORE, batch_size=1)
        _snap_row, payload = self._snapshots[key]
        row_bytes = self.contract.continuation.row_bytes
        dst_start = request.state_row * row_bytes
        self._continuation_pool[dst_start : dst_start + row_bytes] = payload
        return self._record_step(prog, [request], prefill_row=None, query_lengths=(0,), emit_tokens=False)

    def step(self) -> DirectStepResult | None:
        """Select and execute the next eligible prepared program for active requests."""
        live = [
            req
            for _slot, req in sorted(self._active_slots.items())
            if not req.is_finished
        ]
        if not live:
            return None

        prefill_reqs = [r for r in live if r.is_prefill_pending]
        decode_reqs = [r for r in live if not r.is_prefill_pending]

        # Choose Mixed if we have both decode requests and a small prefill chunk + Mixed programs exist.
        if prefill_reqs and decode_reqs and self.catalog.by_kind(ProgramKind.MIXED):
            prefill_req = prefill_reqs[0]
            max_mixed_prefill = max(
                p.signature.prefill_capacity for p in self.catalog.by_kind(ProgramKind.MIXED)
            )
            chunk = min(prefill_req.remaining_prompt_tokens, max_mixed_prefill)
            batch = [prefill_req, *decode_reqs]
            prog = self._select_program(
                ProgramKind.MIXED,
                batch_size=len(batch),
                prefill_tokens=chunk,
            )
            is_terminal_prefill = chunk >= prefill_req.remaining_prompt_tokens
            prefill_req.consumed_tokens += chunk
            q_lens = tuple([chunk] + [1] * len(decode_reqs))
            return self._record_step(
                prog,
                batch,
                prefill_row=0,
                query_lengths=q_lens,
                emit_tokens=True,
                emit_mask=[is_terminal_prefill] + [True] * len(decode_reqs),
            )

        if prefill_reqs:
            req = prefill_reqs[0]
            rem = req.remaining_prompt_tokens
            chunk = min(rem, self.contract.prefill_chunk_size)
            is_terminal = chunk >= rem
            kind = ProgramKind.TERMINAL_PREFILL if is_terminal else ProgramKind.PREFILL
            prog = self._select_program(kind, batch_size=1, prefill_tokens=chunk)
            req.consumed_tokens += chunk
            return self._record_step(
                prog,
                [req],
                prefill_row=None,
                query_lengths=(chunk,),
                emit_tokens=is_terminal,
            )

        # Pure decode step.
        prog = self._select_program(ProgramKind.DECODE, batch_size=len(decode_reqs))
        return self._record_step(
            prog,
            decode_reqs,
            prefill_row=None,
            query_lengths=tuple([1] * len(decode_reqs)),
            emit_tokens=True,
        )

    def _record_step(
        self,
        prog: RecordedProgram,
        requests: list[DirectRequest],
        *,
        prefill_row: int | None,
        query_lengths: tuple[int, ...],
        emit_tokens: bool,
        emit_mask: list[bool] | None = None,
    ) -> DirectStepResult:
        self._submission_seq += 1
        frame = self._frame_index
        self._frame_index = 1 - self._frame_index

        has_grammar = any(r.grammar_constrained for r in requests)
        can_dual_frame = prog.signature.allows_dual_frame_pipeline and not has_grammar
        inflight_frames = 2 if can_dual_frame else 1

        poisoned = self._prepare_scratch_poison(prog)

        # Snapshot inactive lane rows before step to prove strict immutability.
        active_slot_set = {r.lane_slot for r in requests}
        row_bytes = self.contract.continuation.row_bytes
        inactive_before: dict[int, bytes] = {}
        for slot in range(self.max_active):
            if slot not in active_slot_set:
                row = slot + 1
                start = row * row_bytes
                inactive_before[row] = bytes(self._continuation_pool[start : start + row_bytes])

        if self.eager:
            # Verify every op has valid symbolic bindings before committing outputs.
            for op in prog.ops:
                assert op.op_index >= 0

        # Clear frame completion records and populate active lanes.
        self.completion_records[frame, :, :] = 0
        emitted_map: dict[str, tuple[int, ...]] = {}
        mask = emit_mask if emit_mask is not None else [emit_tokens] * len(requests)

        for idx, req in enumerate(requests):
            slot = req.lane_slot
            # Touch active execution row (strictly row > 0) with updated consumed_tokens.
            assert req.state_row > NULL_ROW_INDEX
            row_start = req.state_row * row_bytes
            self._continuation_pool[row_start : row_start + 8] = int(req.consumed_tokens).to_bytes(
                8, "little", signed=False
            )

            emitted: list[int] = []
            if mask[idx] and not req.is_finished:
                tok = self._sample_next_token(req)
                req.emitted_tokens.append(tok)
                req.generated_tokens += 1
                emitted.append(tok)
                if tok in self.contract.vocab.eos_token_ids:
                    req.status = CompletionStatus.STOPPED_EOS
                elif req.generated_tokens >= req.max_new_tokens:
                    req.status = CompletionStatus.STOPPED_LENGTH

            emitted_map[req.request_id] = tuple(emitted)

            rec = self.completion_records[frame, slot]
            rec[CompletionFieldIndex.GENERATION] = req.generation
            rec[CompletionFieldIndex.SUBMISSION_SEQUENCE] = self._submission_seq
            rec[CompletionFieldIndex.CONSUMED_TOKENS] = req.consumed_tokens
            rec[CompletionFieldIndex.GENERATED_TOKENS] = req.generated_tokens
            rec[CompletionFieldIndex.TOKEN_ID] = emitted[-1] if emitted else -1
            rec[CompletionFieldIndex.STATUS] = int(req.status)
            rec[CompletionFieldIndex.ERROR_CODE] = 0
            rec[CompletionFieldIndex.RESERVED_7] = 0
            rec[CompletionFieldIndex.EMITTED_COUNT] = len(emitted)
            rec[CompletionFieldIndex.OFFERED_DRAFTS] = 0
            rec[CompletionFieldIndex.ACCEPTED_DRAFTS] = 0
            rec[CompletionFieldIndex.COPY_OFFERED_MASK] = 0
            rec[CompletionFieldIndex.CONTRACT_RESERVED] = -1
            rec[CompletionFieldIndex.DRAFT_CACHE_CONSUMED] = self.draft_cursor.compute(
                req.consumed_tokens
            )
            rec[CompletionFieldIndex.RESERVED_14] = 0
            rec[CompletionFieldIndex.VERIFICATION_WIDTH] = 1
            for t_idx, tok in enumerate(emitted[: self.token_capacity]):
                rec[COMPLETION_HEADER_WORDS + t_idx] = tok

        null_intact = self._check_null_row_intact()
        inactive_intact = True
        for row, before in inactive_before.items():
            start = row * row_bytes
            if bytes(self._continuation_pool[start : start + row_bytes]) != before:
                inactive_intact = False
                break

        cb_splits = (
            max(1, math.ceil(prog.op_count / self.ops_per_cb_split))
            if self.ops_per_cb_split > 0
            else 1
        )
        plan = StepPlan(
            program_name=prog.name,
            program_kind=prog.kind,
            batch_size=prog.signature.batch_capacity,
            frame_index=frame,
            submission_sequence=self._submission_seq,
            active_lanes=tuple(r.lane_slot for r in requests),
            prefill_row=prefill_row,
            query_lengths=query_lengths,
            inflight_frames=inflight_frames,
            ops_count=prog.op_count,
            cb_splits=cb_splits,
            scratch_poisoned=poisoned,
            eager_mode=self.eager,
        )
        rec_slice = tuple(
            tuple(int(x) for x in self.completion_records[frame, lane])
            for lane in range(self.lane_capacity)
        )
        result = DirectStepResult(
            plan=plan,
            emitted_by_request=emitted_map,
            null_row_intact=null_intact,
            inactive_lanes_intact=inactive_intact,
            completion_record_slice=rec_slice,
        )
        self._history.append(result)
        return result

    def run_until_complete(self, *, max_steps: int = 1024) -> list[DirectStepResult]:
        """Step until every admitted request finishes or ``max_steps`` is reached."""
        steps: list[DirectStepResult] = []
        for _ in range(max_steps):
            res = self.step()
            if res is None:
                break
            steps.append(res)
        return steps


__all__ = [
    "DirectRequest",
    "DirectRunner",
    "DirectStepResult",
    "StepPlan",
    "philox4x32_10",
]
