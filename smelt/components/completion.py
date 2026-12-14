"""Forge-ABI Execution ABI 6 completion record layout (`int64[2, C, 16 + T]`)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

COMPLETION_FRAMES: int = 2
COMPLETION_HEADER_WORDS: int = 16
DEFAULT_COMPLETION_TOKEN_CAPACITY: int = 8


class CompletionFieldIndex(IntEnum):
    """Exact 16 metadata word indices preceding `tokens[0..T]`."""

    GENERATION = 0
    SUBMISSION_SEQUENCE = 1
    CONSUMED_TOKENS = 2
    GENERATED_TOKENS = 3
    TOKEN_ID = 4
    STATUS = 5
    ERROR_CODE = 6
    RESERVED_7 = 7
    EMITTED_COUNT = 8
    OFFERED_DRAFTS = 9
    ACCEPTED_DRAFTS = 10
    COPY_OFFERED_MASK = 11
    CONTRACT_RESERVED = 12
    DRAFT_CACHE_CONSUMED = 13
    RESERVED_14 = 14
    VERIFICATION_WIDTH = 15


class CompletionStatus(IntEnum):
    INACTIVE = 0
    RUNNING = 1
    STOPPED_EOS = 2
    STOPPED_LENGTH = 3
    ERROR = 4


@dataclass(frozen=True, slots=True)
class CompletionCursor:
    """Cursor computing `draft_cache_consumed`: `max(consumed - lag, 0)` or `-1` if disabled."""

    lag_tokens: int | None = None

    def compute(self, consumed_tokens: int) -> int:
        if self.lag_tokens is None:
            return -1
        if consumed_tokens < 0 or self.lag_tokens < 0:
            raise ValueError("consumed_tokens and lag_tokens must be non-negative")
        return max(consumed_tokens - self.lag_tokens, 0)


@dataclass(frozen=True, slots=True)
class CompletionRecordLayout:
    """Double-buffered completion record tensor shape `int64[2, C, 16 + T]`."""

    lane_capacity: int
    token_capacity: int = DEFAULT_COMPLETION_TOKEN_CAPACITY

    def __post_init__(self) -> None:
        if self.lane_capacity <= 0 or (self.lane_capacity & (self.lane_capacity - 1)) != 0:
            raise ValueError("lane_capacity (C) must be a positive power of two")
        if self.token_capacity < 0:
            raise ValueError("token_capacity must be >= 0")

    @property
    def resolved_token_capacity(self) -> int:
        return (
            DEFAULT_COMPLETION_TOKEN_CAPACITY
            if self.token_capacity == 0
            else self.token_capacity
        )

    @property
    def words_per_lane(self) -> int:
        return COMPLETION_HEADER_WORDS + self.resolved_token_capacity

    @property
    def shape(self) -> tuple[int, int, int]:
        return (COMPLETION_FRAMES, self.lane_capacity, self.words_per_lane)

    @property
    def total_bytes(self) -> int:
        return COMPLETION_FRAMES * self.lane_capacity * self.words_per_lane * 8
