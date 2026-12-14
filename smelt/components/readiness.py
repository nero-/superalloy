"""Forge-ABI readiness timestamp buffer layout (`int64[2, 3 * N]`)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

READINESS_FRAMES: int = 2
TIMESTAMPS_PER_ENTRY: int = 3


class ReadinessPhase(IntEnum):
    """Per-token timestamp slots recorded for scheduling and latency telemetry."""

    ENQUEUED = 0
    GPU_START = 1
    GPU_COMPLETE = 2


@dataclass(frozen=True, slots=True)
class ReadinessTimestampsLayout:
    """Double-buffered readiness timestamp tensor `int64[2, 3 * N]`."""

    entry_capacity: int

    def validate(self) -> None:
        if self.entry_capacity <= 0:
            raise ValueError("entry_capacity must be > 0")

    @property
    def shape(self) -> tuple[int, int]:
        return (READINESS_FRAMES, TIMESTAMPS_PER_ENTRY * self.entry_capacity)

    @property
    def total_bytes(self) -> int:
        return READINESS_FRAMES * TIMESTAMPS_PER_ENTRY * self.entry_capacity * 8
