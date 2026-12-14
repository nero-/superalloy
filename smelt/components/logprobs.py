"""Forge-ABI prompt & completion top-k logprobs output buffer layouts."""

from __future__ import annotations

from dataclasses import dataclass

LOGPROBS_FRAMES: int = 2
COMPLETION_LOGPROBS_WIDTH_COMPACT: int = 42   # 20 top-k (id + float bits) + sampled + count
COMPLETION_LOGPROBS_WIDTH_FULL: int = 258     # 128 top-k (id + float bits) + sampled + count
PROMPT_LOGPROBS_WIDTH: int = 43               # token + 20 top-k + metadata


@dataclass(frozen=True, slots=True)
class LogprobsSpec:
    """Double-buffered raw pre-filter FP32 logprobs staging contract."""

    lane_capacity: int
    completion_token_capacity: int
    prompt_token_capacity: int
    completion_top_k: int = 20

    def validate(self) -> None:
        if self.lane_capacity <= 0 or (self.lane_capacity & (self.lane_capacity - 1)) != 0:
            raise ValueError("lane_capacity must be a positive power of two")
        if self.completion_token_capacity <= 0 or self.prompt_token_capacity <= 0:
            raise ValueError("token capacities must be > 0")
        if self.completion_top_k not in (20, 128):
            raise ValueError("completion_top_k must be 20 or 128")

    @property
    def completion_record_width(self) -> int:
        return (
            COMPLETION_LOGPROBS_WIDTH_FULL
            if self.completion_top_k == 128
            else COMPLETION_LOGPROBS_WIDTH_COMPACT
        )

    @property
    def completion_shape(self) -> tuple[int, int, int, int]:
        return (
            LOGPROBS_FRAMES,
            self.lane_capacity,
            self.completion_token_capacity,
            self.completion_record_width,
        )

    @property
    def prompt_shape(self) -> tuple[int, int, int]:
        return (LOGPROBS_FRAMES, self.prompt_token_capacity, PROMPT_LOGPROBS_WIDTH)
