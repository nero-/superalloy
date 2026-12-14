"""Forge-ABI GPU sampling kernel interface (`Philox-4x32-10` RNG & penalty histogram)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

PHILOX_WORDS_PER_DRAW: int = 4


class SamplingKernelMode(StrEnum):
    GENERAL = "general"


@dataclass(frozen=True, slots=True)
class PhiloxRngLayout:
    """Per-slot Philox-4x32-10 state contract (invariant to batch packing)."""

    lane_capacity: int
    subsequence: int = 0

    def validate(self) -> None:
        if self.lane_capacity <= 0 or (self.lane_capacity & (self.lane_capacity - 1)) != 0:
            raise ValueError("lane_capacity must be a positive power of two")
        if self.subsequence != 0:
            raise ValueError("Philox RNG subsequence is fixed to 0 for batch-packing invariance")

    @staticmethod
    def word_offset_for_counter(counter: int) -> int:
        if counter < 0:
            raise ValueError("counter must be >= 0")
        return PHILOX_WORDS_PER_DRAW * counter


@dataclass(frozen=True, slots=True)
class PenaltyHistogramSpec:
    """Per-slot vocabulary token-count histogram layout (~1 MiB/slot)."""

    lane_capacity: int
    vocab_size: int
    counter_bytes: int = 4

    def validate(self) -> None:
        if self.lane_capacity <= 0 or self.vocab_size <= 0:
            raise ValueError("lane_capacity and vocab_size must be > 0")
        if self.counter_bytes not in (2, 4):
            raise ValueError("counter_bytes must be 2 or 4")

    @property
    def bytes_per_slot(self) -> int:
        raw = self.vocab_size * self.counter_bytes
        return (raw + 255) & ~255


@dataclass(frozen=True, slots=True)
class GrainSamplingKernelSpec:
    """Top-level GPU sampling contract bound to grain sampling kernels."""

    mode: SamplingKernelMode
    vocab_size: int
    rng: PhiloxRngLayout
    penalties: PenaltyHistogramSpec

    def validate(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        self.rng.validate()
        self.penalties.validate()
        if self.penalties.vocab_size != self.vocab_size:
            raise ValueError("penalty histogram vocab_size mismatch")
