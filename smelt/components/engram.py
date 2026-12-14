"""Forge-ABI contracts for 16 KiB-aligned Engram / PLE external embedding tables."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

PAGE_ALIGNMENT_BYTES: int = 16_384


class EngramStorageMode(StrEnum):
    """UMA zero-copy mmap vs direct-I/O NVMe streaming mode."""

    UMA_NOCOPY = "uma_nocopy"
    SSD_DIRECT = "ssd_direct"


@dataclass(frozen=True, slots=True)
class EngramTableSpec:
    """Descriptor for an external 16 KiB-aligned Engram or PLE table."""

    table_id: int
    num_rows: int
    row_bytes: int
    scale_row_bytes: int
    storage_mode: EngramStorageMode
    payload_offset_bytes: int = 0

    def validate(self) -> None:
        if self.table_id < 0:
            raise ValueError("table_id must be >= 0")
        if self.num_rows <= 0 or self.row_bytes <= 0:
            raise ValueError("num_rows and row_bytes must be > 0")
        if self.scale_row_bytes < 0:
            raise ValueError("scale_row_bytes must be >= 0")
        if (self.payload_offset_bytes % PAGE_ALIGNMENT_BYTES) != 0:
            raise ValueError(
                f"payload_offset_bytes ({self.payload_offset_bytes}) must be 16 KiB aligned"
            )


@dataclass(frozen=True, slots=True)
class EngramPrefetchSpec:
    """Bounded worker and 4-way two-choice RowCache sizing for SSD Engram streaming."""

    reader_threads: int = 4
    cache_rows: int = 4096
    resident_scales: bool = True

    def validate(self) -> None:
        if self.reader_threads <= 0:
            raise ValueError("reader_threads must be > 0")
        if self.cache_rows <= 0 or (self.cache_rows % 4) != 0:
            raise ValueError("cache_rows must be a positive multiple of 4 (4-way cache)")
