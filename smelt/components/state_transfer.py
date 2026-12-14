"""Forge-ABI continuation state init/snapshot/restore and prefix offload identity contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

OFFLOAD_DOMAIN_TAG: str = "superalloy-prefix-state-v1"
HASH_BLOCK_TOKENS: int = 64


class StateTransferOp(StrEnum):
    INIT = "init"
    SNAPSHOT = "snapshot"
    RESTORE = "restore"


@dataclass(frozen=True, slots=True)
class OffloadIdentitySpec:
    """Domain-separated prefix checkpoint identity (never mixes decode and speculative states)."""

    model_id: str
    state_mode: str
    plane_geometry_fingerprint_hex: str

    def validate(self) -> None:
        if not self.model_id:
            raise ValueError("model_id must be non-empty")
        if not self.state_mode:
            raise ValueError("state_mode must be non-empty")
        if len(self.plane_geometry_fingerprint_hex) != 32:
            raise ValueError("plane_geometry_fingerprint_hex must be a 16-byte (32-hex) fingerprint")
        bytes.fromhex(self.plane_geometry_fingerprint_hex)


@dataclass(frozen=True, slots=True)
class StateTransferPlan:
    """Zero-physical-ID state transfer descriptor between execution rows, snapshots, and NVMe."""

    op: StateTransferOp
    batch_size: int
    row_bytes: int
    page_plane_unit_bytes: tuple[int, ...]

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.row_bytes <= 0 or (self.row_bytes % 256) != 0:
            raise ValueError("row_bytes must be a positive multiple of 256")
        if not self.page_plane_unit_bytes:
            raise ValueError("at least one KV page plane is required")
        for unit in self.page_plane_unit_bytes:
            if unit <= 0:
                raise ValueError("page plane unit_bytes must be > 0")
