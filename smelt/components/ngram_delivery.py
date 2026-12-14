"""Forge-ABI n-gram / 65K history-copy speculative delivery contract."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_HISTORY_WINDOW_TOKENS: int = 65_536


@dataclass(frozen=True, slots=True)
class NgramHistorySpec:
    """Per-request n-gram match ring sizing inside ContinuationPool."""

    history_window_tokens: int = DEFAULT_HISTORY_WINDOW_TOKENS
    min_match_len: int = 2
    max_draft_tokens: int = 8

    def validate(self) -> None:
        if self.history_window_tokens <= 0:
            raise ValueError("history_window_tokens must be > 0")
        if self.min_match_len < 1:
            raise ValueError("min_match_len must be >= 1")
        if self.max_draft_tokens <= 0:
            raise ValueError("max_draft_tokens must be > 0")


@dataclass(frozen=True, slots=True)
class NgramDeliveryContract:
    """Host-to-GPU delivery layout for offered history-copy draft tokens."""

    lane_capacity: int
    spec: NgramHistorySpec

    def validate(self) -> None:
        if self.lane_capacity <= 0:
            raise ValueError("lane_capacity must be > 0")
        self.spec.validate()
