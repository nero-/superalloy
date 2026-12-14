"""Forge-ABI `ContinuationPool` layout contract (`[total_rows, row_bytes]`, 256 B aligned)."""

from __future__ import annotations

from dataclasses import dataclass

STATE_ALIGNMENT_BYTES: int = 256
NULL_ROW_INDEX: int = 0


@dataclass(frozen=True, slots=True)
class StateRegion:
    """Named 256-byte-aligned slice within one `ContinuationPool` row."""

    name: str
    offset_bytes: int
    size_bytes: int

    def validate(self) -> None:
        if not self.name:
            raise ValueError("StateRegion.name must be non-empty")
        if self.offset_bytes < 0 or (self.offset_bytes % STATE_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"StateRegion `{self.name}` offset {self.offset_bytes} must be {STATE_ALIGNMENT_BYTES}-byte aligned"
            )
        if self.size_bytes <= 0:
            raise ValueError(f"StateRegion `{self.name}` size_bytes must be > 0")


@dataclass(frozen=True, slots=True)
class ContinuationPoolLayout:
    """Complete per-rank non-KV continuation state table layout.

    Row `0` is always the immutable zeroed null row for inactive/padded batch lanes.
    """

    total_rows: int
    execution_rows: int
    row_bytes: int
    regions: tuple[StateRegion, ...] = ()

    def validate(self) -> None:
        if self.total_rows < 2:
            raise ValueError("ContinuationPool requires total_rows >= 2 (row 0 = immutable null row)")
        if self.execution_rows < 1 or (1 + self.execution_rows) > self.total_rows:
            raise ValueError("execution_rows must be >= 1 and fit within total_rows - 1")
        if self.row_bytes <= 0 or (self.row_bytes % STATE_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"row_bytes ({self.row_bytes}) must be a positive multiple of {STATE_ALIGNMENT_BYTES}"
            )
        seen_names: set[str] = set()
        spans: list[tuple[int, int, str]] = []
        for region in self.regions:
            region.validate()
            if region.name in seen_names:
                raise ValueError(f"duplicate StateRegion name `{region.name}`")
            seen_names.add(region.name)
            end = region.offset_bytes + region.size_bytes
            if end > self.row_bytes:
                raise ValueError(
                    f"StateRegion `{region.name}` end {end} exceeds row_bytes {self.row_bytes}"
                )
            spans.append((region.offset_bytes, end, region.name))
        spans.sort()
        for idx in range(1, len(spans)):
            prev_start, prev_end, prev_name = spans[idx - 1]
            cur_start, _cur_end, cur_name = spans[idx]
            if cur_start < prev_end:
                raise ValueError(
                    f"StateRegions `{prev_name}` [{prev_start}, {prev_end}) and `{cur_name}` overlap"
                )

    @property
    def snapshot_rows(self) -> int:
        return self.total_rows - 1 - self.execution_rows

    @property
    def total_bytes(self) -> int:
        return self.total_rows * self.row_bytes
