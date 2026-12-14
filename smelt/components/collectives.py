"""Forge-ABI multi-rank collective communication contracts (lattice transport)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CollectiveOp(StrEnum):
    ALL_REDUCE_SUM = "all_reduce_sum"
    REDUCE_SCATTER_SUM = "reduce_scatter_sum"
    ALL_GATHER = "all_gather"
    BROADCAST = "broadcast"


@dataclass(frozen=True, slots=True)
class CollectiveSpec:
    """Single collective buffer and reduction contract inside a prepared program."""

    op: CollectiveOp
    world_size: int
    element_bytes: int
    max_elements: int
    buffer_alignment: int = 256

    def validate(self) -> None:
        if self.world_size < 1 or (self.world_size & (self.world_size - 1)) != 0:
            raise ValueError("world_size must be a power of two >= 1")
        if self.element_bytes not in (1, 2, 4, 8):
            raise ValueError("element_bytes must be one of {1, 2, 4, 8}")
        if self.max_elements <= 0:
            raise ValueError("max_elements must be > 0")
        if self.buffer_alignment <= 0 or (self.buffer_alignment & (self.buffer_alignment - 1)) != 0:
            raise ValueError("buffer_alignment must be a power of two")

    @property
    def buffer_bytes(self) -> int:
        raw = self.element_bytes * self.max_elements
        mask = self.buffer_alignment - 1
        return (raw + mask) & ~mask


@dataclass(frozen=True, slots=True)
class CollectivePlan:
    """Rank-topology collective descriptor set bound into RetainedStorage."""

    world_size: int
    specs: tuple[CollectiveSpec, ...] = ()

    def validate(self) -> None:
        if self.world_size < 1 or (self.world_size & (self.world_size - 1)) != 0:
            raise ValueError("world_size must be a power of two >= 1")
        for spec in self.specs:
            spec.validate()
            if spec.world_size != self.world_size:
                raise ValueError(
                    f"CollectiveSpec world_size {spec.world_size} != plan world_size {self.world_size}"
                )
