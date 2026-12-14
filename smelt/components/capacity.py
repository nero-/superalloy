"""Forge-ABI capacity contracts for prepared program catalogs and dynamic cache sizing."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

MIN_CACHED_TOKENS_PER_REQUEST: int = 8_192
DEFAULT_COMPLETION_TOKEN_CAPACITY: int = 8
METAL_DRIVER_MARGIN_BYTES: int = 64 * 1024 * 1024


class ProgramKind(StrEnum):
    """The 11 serving program kinds plus startup tuning producer programs."""

    INIT = "init"
    RESTORE = "restore"
    SNAPSHOT = "snapshot"
    PREFILL = "prefill"
    TERMINAL_PREFILL = "terminal_prefill"
    SCORED_PREFILL = "scored_prefill"
    DECODE = "decode"
    SPECULATIVE = "speculative"
    MIXED = "mixed"
    RESUME = "resume"
    VISION = "vision"
    STARTUP_TUNING = "startup_tuning"


@dataclass(frozen=True, slots=True)
class VisionCapacity:
    """Explicit vision capacity contract (must be present even for text-only cores)."""

    max_images_per_request: int = 0
    patches_per_feature: int = 0
    patch_capacities: tuple[int, ...] = ()

    def validate(self) -> None:
        if self.max_images_per_request < 0 or self.patches_per_feature < 0:
            raise ValueError("vision capacities must be non-negative")
        if self.max_images_per_request == 0:
            if self.patches_per_feature != 0 or self.patch_capacities:
                raise ValueError(
                    "text-only VisionCapacity must encode all zeros with empty patch_capacities"
                )
            return
        if self.patches_per_feature <= 0:
            raise ValueError("patches_per_feature must be > 0 when vision is enabled")
        if not self.patch_capacities:
            raise ValueError("patch_capacities must be non-empty when vision is enabled")
        if list(self.patch_capacities) != sorted(self.patch_capacities):
            raise ValueError("patch_capacities must be sorted ascending")
        for cap in self.patch_capacities:
            if cap <= 0 or (cap % self.patches_per_feature) != 0:
                raise ValueError(
                    f"patch capacity {cap} must be a positive multiple of patches_per_feature ({self.patches_per_feature})"
                )


@dataclass(frozen=True, slots=True)
class SpeculativeCapacity:
    """Explicit (B, D, W, P) speculative program envelope."""

    batch_size: int
    draft_steps: int
    verification_width: int
    packed_query_capacity: int

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("speculative batch_size must be > 0")
        if self.draft_steps < 0:
            raise ValueError("speculative draft_steps must be >= 0")
        if self.verification_width <= 0:
            raise ValueError("speculative verification_width must be > 0")
        if self.packed_query_capacity < self.batch_size:
            raise ValueError("packed_query_capacity must be >= batch_size")


@dataclass(frozen=True, slots=True)
class ModelCapacity:
    """Top-level serving capacity contract validated identically by smelt and forge."""

    max_active: int
    context_limit: int
    page_tokens: int
    state_rows_per_request: int
    completion_token_capacity: int = DEFAULT_COMPLETION_TOKEN_CAPACITY
    vision: VisionCapacity = VisionCapacity()
    reserve_bytes: int = 0

    def resolved_completion_token_capacity(self) -> int:
        return (
            DEFAULT_COMPLETION_TOKEN_CAPACITY
            if self.completion_token_capacity == 0
            else self.completion_token_capacity
        )

    def lane_capacity(self) -> int:
        if self.max_active <= 0:
            raise ValueError("max_active must be > 0")
        return 1 << (self.max_active - 1).bit_length()

    def validate(self) -> None:
        if self.max_active <= 0:
            raise ValueError("max_active must be > 0")
        if self.context_limit < MIN_CACHED_TOKENS_PER_REQUEST:
            raise ValueError(
                f"context_limit ({self.context_limit}) must be >= {MIN_CACHED_TOKENS_PER_REQUEST}"
            )
        if self.page_tokens not in (16, 32, 64, 128, 256):
            raise ValueError("page_tokens must be one of {16, 32, 64, 128, 256}")
        if self.state_rows_per_request <= 0:
            raise ValueError("state_rows_per_request must be > 0")
        if self.completion_token_capacity < 0:
            raise ValueError("completion_token_capacity must be >= 0")
        if self.reserve_bytes < 0:
            raise ValueError("reserve_bytes must be >= 0")
        self.vision.validate()
