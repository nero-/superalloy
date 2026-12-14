"""Forge-ABI vision encoder state layout (`B = 1`, sorted patch capacities)."""

from __future__ import annotations

from dataclasses import dataclass

VISION_PROGRAM_BATCH_SIZE: int = 1


@dataclass(frozen=True, slots=True)
class VisionPatchCapacity:
    """Single compiled vision patch-capacity bucket (multiple of `patches_per_feature`)."""

    patch_count: int
    patches_per_feature: int

    def validate(self) -> None:
        if self.patches_per_feature <= 0:
            raise ValueError("patches_per_feature must be > 0")
        if self.patch_count <= 0 or (self.patch_count % self.patches_per_feature) != 0:
            raise ValueError(
                f"patch_count ({self.patch_count}) must be a positive multiple of patches_per_feature ({self.patches_per_feature})"
            )

    @property
    def feature_count(self) -> int:
        return self.patch_count // self.patches_per_feature


@dataclass(frozen=True, slots=True)
class VisionStateLayout:
    """Vision feature staging buffer contract inside RetainedStorage."""

    feature_dim: int
    feature_elem_bytes: int
    capacities: tuple[VisionPatchCapacity, ...]

    def validate(self) -> None:
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be > 0")
        if self.feature_elem_bytes not in (2, 4):
            raise ValueError("feature_elem_bytes must be 2 (BF16/FP16) or 4 (FP32)")
        if not self.capacities:
            raise ValueError("VisionStateLayout requires at least one VisionPatchCapacity")
        prev = 0
        for cap in self.capacities:
            cap.validate()
            if cap.patch_count <= prev:
                raise ValueError("VisionStateLayout capacities must be strictly ascending")
            prev = cap.patch_count

    @property
    def max_feature_bytes(self) -> int:
        max_features = max(c.feature_count for c in self.capacities)
        raw = max_features * self.feature_dim * self.feature_elem_bytes
        return (raw + 255) & ~255
