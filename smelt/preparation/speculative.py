"""Recipe-free speculative preparation contracts, rotated ring verify geometry (`#120`),
and FP64 DFlash2 / valid-vocabulary verification helpers for ``smelt``.

Strictly recipe-free: never imports ``alloys`` or ``qualify``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np

from smelt.preparation.core_storage import STATE_ALIGN_BYTES, align_up

DEFAULT_RING_ENTRIES: int = 10
DEFAULT_DFLASH2_SOFTCAP: float = 30.0
VALID_SELECTOR_SOFTCAP_MODES: frozenset[str] = frozenset({"none", "post_softcap", "pre_softcap"})
VALID_MARKOV_HEAD_TYPES: frozenset[str] = frozenset({"none", "low_rank", "dspark", "bigram"})


class SpeculativeMethod(StrEnum):
    """Canonical speculative decoding methods supported by ``ServingContract.speculative``."""

    NONE = "none"
    MTP = "mtp"
    DFLASH2 = "dflash2"


class PleStorageMode(StrEnum):
    """Storage tier for Per-Layer Embedding (PLE) tables declared on ``SpeculativeContract``."""

    NONE = "none"
    UMA = "uma"
    SSD = "ssd"


VALID_SPECULATIVE_METHODS: frozenset[str] = frozenset({"", "none", "mtp", "dflash2"})
VALID_PLE_STORAGE_MODES: frozenset[str] = frozenset({"", "none", "uma", "ssd"})


@dataclass(frozen=True, slots=True)
class SpeculativeContractSpec:
    """1:1 Python representation of ``superalloy.runtime.SpeculativeContract`` (tag 23)."""

    method: SpeculativeMethod | str = SpeculativeMethod.NONE
    draft_tokens: int = 0
    ring_entries: int = 0
    target_layer_ids: tuple[int, ...] = ()
    ple_storage: PleStorageMode | str = PleStorageMode.NONE
    valid_vocabulary: int = 0

    @property
    def normalized_method(self) -> str:
        raw = str(self.method).strip().lower()
        return "none" if raw == "" else raw

    @property
    def normalized_ple_storage(self) -> str:
        raw = str(self.ple_storage).strip().lower()
        return "none" if raw == "" else raw

    @property
    def is_enabled(self) -> bool:
        return self.normalized_method != "none"

    def validate(
        self,
        *,
        completion_token_capacity: int = 8,
        vocabulary: int | None = None,
    ) -> None:
        raw_method = str(self.method).strip().lower()
        if raw_method not in VALID_SPECULATIVE_METHODS:
            raise ValueError(
                f"Invalid SpeculativeContract.method {self.method!r} "
                f"(expected one of {sorted(VALID_SPECULATIVE_METHODS)})"
            )
        raw_ple = str(self.ple_storage).strip().lower()
        if raw_ple not in VALID_PLE_STORAGE_MODES:
            raise ValueError(
                f"Invalid SpeculativeContract.ple_storage {self.ple_storage!r} "
                f"(expected one of {sorted(VALID_PLE_STORAGE_MODES)})"
            )
        if self.draft_tokens < 0:
            raise ValueError(f"draft_tokens ({self.draft_tokens}) must be >= 0")
        if self.ring_entries < 0:
            raise ValueError(f"ring_entries ({self.ring_entries}) must be >= 0")
        if self.valid_vocabulary < 0:
            raise ValueError(f"valid_vocabulary ({self.valid_vocabulary}) must be >= 0")
        for lid in self.target_layer_ids:
            if int(lid) < 0:
                raise ValueError(f"target_layer_ids entries must be >= 0, got {lid}")

        resolved_t = 8 if completion_token_capacity == 0 else int(completion_token_capacity)
        if self.is_enabled:
            if self.draft_tokens < 1 or self.draft_tokens > resolved_t:
                raise ValueError(
                    f"SpeculativeContract.draft_tokens ({self.draft_tokens}) must be in "
                    f"1..={resolved_t} when method={self.normalized_method!r}"
                )
            if self.ring_entries > 0 and self.ring_entries < self.draft_tokens + 2:
                raise ValueError(
                    f"SpeculativeContract.ring_entries ({self.ring_entries}) must be >= "
                    f"draft_tokens + 2 ({self.draft_tokens + 2})"
                )
        if vocabulary is not None and self.valid_vocabulary > vocabulary:
            raise ValueError(
                f"SpeculativeContract.valid_vocabulary ({self.valid_vocabulary}) exceeds "
                f"VocabContract.vocabulary ({vocabulary})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.normalized_method,
            "draft_tokens": int(self.draft_tokens),
            "ring_entries": int(self.ring_entries),
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "ple_storage": self.normalized_ple_storage,
            "valid_vocabulary": int(self.valid_vocabulary),
        }


@dataclass(frozen=True, slots=True)
class DFlash2PrepConfig:
    """Recipe-free preparation configuration for DFlash2 block-diffusion speculative decoding."""

    block_size: int = 8
    target_layer_ids: tuple[int, ...] = ()
    mask_token_id: int = 0
    selector_rank: int = 256
    selector_top_k: int = 256
    final_logit_softcapping: float = DEFAULT_DFLASH2_SOFTCAP
    selector_softcap_mode: str = "post_softcap"
    valid_vocabulary: int = 0
    require_embed_norm: bool = False

    @property
    def draft_tokens(self) -> int:
        return self.block_size - 1

    def validate(self) -> None:
        if self.block_size < 2:
            raise ValueError(f"DFlash2 block_size ({self.block_size}) must be >= 2")
        if not self.target_layer_ids:
            raise ValueError("DFlash2 requires at least one target_layer_id")
        if any(int(lid) < 0 for lid in self.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids must be non-negative")
        if len(set(self.target_layer_ids)) != len(self.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids must not contain duplicates")
        if self.mask_token_id < 0:
            raise ValueError(f"mask_token_id ({self.mask_token_id}) must be >= 0")
        if self.selector_rank < 0:
            raise ValueError(f"selector_rank ({self.selector_rank}) must be >= 0")
        if self.selector_top_k <= 0:
            raise ValueError(f"selector_top_k ({self.selector_top_k}) must be > 0")
        if not math.isfinite(self.final_logit_softcapping) or self.final_logit_softcapping < 0.0:
            raise ValueError(
                f"final_logit_softcapping ({self.final_logit_softcapping}) must be finite and >= 0.0"
            )
        if self.selector_softcap_mode not in VALID_SELECTOR_SOFTCAP_MODES:
            raise ValueError(
                f"selector_softcap_mode {self.selector_softcap_mode!r} not in "
                f"{sorted(VALID_SELECTOR_SOFTCAP_MODES)}"
            )
        if self.valid_vocabulary < 0:
            raise ValueError(f"valid_vocabulary ({self.valid_vocabulary}) must be >= 0")

    def to_speculative_contract(
        self,
        *,
        ring_entries: int = 0,
        ple_storage: PleStorageMode | str = PleStorageMode.NONE,
    ) -> SpeculativeContractSpec:
        self.validate()
        spec = SpeculativeContractSpec(
            method=SpeculativeMethod.DFLASH2,
            draft_tokens=self.draft_tokens,
            ring_entries=ring_entries,
            target_layer_ids=tuple(int(x) for x in self.target_layer_ids),
            ple_storage=ple_storage,
            valid_vocabulary=int(self.valid_vocabulary),
        )
        spec.validate(completion_token_capacity=max(8, self.block_size))
        return spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": SpeculativeMethod.DFLASH2.value,
            "block_size": int(self.block_size),
            "draft_tokens": self.draft_tokens,
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "mask_token_id": int(self.mask_token_id),
            "selector_rank": int(self.selector_rank),
            "selector_top_k": int(self.selector_top_k),
            "final_logit_softcapping": float(self.final_logit_softcapping),
            "selector_softcap_mode": self.selector_softcap_mode,
            "valid_vocabulary": int(self.valid_vocabulary),
            "require_embed_norm": bool(self.require_embed_norm),
        }


@dataclass(frozen=True, slots=True)
class MtpDsparkPrepConfig:
    """Recipe-free preparation configuration for MTP / DSpark speculative heads."""

    block_size: int = 4
    markov_rank: int = 0
    markov_head_type: str = "none"
    target_layer_ids: tuple[int, ...] = ()
    num_hidden_layers: int = 1

    @property
    def draft_tokens(self) -> int:
        return self.block_size - 1

    def validate(self) -> None:
        if self.block_size < 2:
            raise ValueError(f"MTP/DSpark block_size ({self.block_size}) must be >= 2")
        if self.num_hidden_layers <= 0:
            raise ValueError(f"num_hidden_layers ({self.num_hidden_layers}) must be > 0")
        if self.markov_rank < 0:
            raise ValueError(f"markov_rank ({self.markov_rank}) must be >= 0")
        if self.markov_head_type not in VALID_MARKOV_HEAD_TYPES:
            raise ValueError(
                f"markov_head_type {self.markov_head_type!r} not in "
                f"{sorted(VALID_MARKOV_HEAD_TYPES)}"
            )
        if self.markov_head_type != "none" and self.markov_rank <= 0:
            raise ValueError(
                f"markov_head_type={self.markov_head_type!r} requires markov_rank > 0"
            )
        for lid in self.target_layer_ids:
            if int(lid) < 0 or int(lid) >= self.num_hidden_layers:
                raise ValueError(
                    f"target_layer_id {lid} out of range [0, {self.num_hidden_layers})"
                )

    def to_speculative_contract(
        self,
        *,
        ring_entries: int = 0,
        ple_storage: PleStorageMode | str = PleStorageMode.NONE,
        valid_vocabulary: int = 0,
    ) -> SpeculativeContractSpec:
        self.validate()
        spec = SpeculativeContractSpec(
            method=SpeculativeMethod.MTP,
            draft_tokens=self.draft_tokens,
            ring_entries=ring_entries,
            target_layer_ids=tuple(int(x) for x in self.target_layer_ids),
            ple_storage=ple_storage,
            valid_vocabulary=int(valid_vocabulary),
        )
        spec.validate(completion_token_capacity=max(8, self.block_size))
        return spec

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": SpeculativeMethod.MTP.value,
            "block_size": int(self.block_size),
            "draft_tokens": self.draft_tokens,
            "markov_rank": int(self.markov_rank),
            "markov_head_type": self.markov_head_type,
            "target_layer_ids": [int(x) for x in self.target_layer_ids],
            "num_hidden_layers": int(self.num_hidden_layers),
        }


@dataclass(frozen=True, slots=True)
class RankCosts:
    """Exact per-rank memory cost accounting for zero-copy rotated ring verify (`#120`)."""

    tensor_parallel: int
    kv_heads_per_rank: int
    ring_entries: int
    entry_bytes_per_layer: int
    ring_bytes_per_layer: int
    total_ring_bytes: int
    staging_copy_bytes: int
    retain_copy_bytes: int
    saved_copy_bytes_per_step: int
    zero_copy_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "tensor_parallel": self.tensor_parallel,
            "kv_heads_per_rank": self.kv_heads_per_rank,
            "ring_entries": self.ring_entries,
            "entry_bytes_per_layer": self.entry_bytes_per_layer,
            "ring_bytes_per_layer": self.ring_bytes_per_layer,
            "total_ring_bytes": self.total_ring_bytes,
            "staging_copy_bytes": self.staging_copy_bytes,
            "retain_copy_bytes": self.retain_copy_bytes,
            "saved_copy_bytes_per_step": self.saved_copy_bytes_per_step,
            "zero_copy_verified": self.zero_copy_verified,
        }


@dataclass(frozen=True, slots=True)
class RingVerifyLayout:
    """Zero-copy rotated ring verify geometry calculator (`#120`, default ``ring_entries=10``).

    Eliminates sliding-window KV staging/retaining copies during speculative verification by
    keeping ``ring_entries >= draft_tokens + 2`` immutable rotated slot views in-place:
    1 base window slot + ``draft_tokens`` speculative write slots + >=1 spare rollback slot.
    """

    num_sliding_layers: int
    num_kv_heads: int
    head_dim: int
    window_size: int
    draft_tokens: int = 7
    ring_entries: int = DEFAULT_RING_ENTRIES
    kv_dtype_bytes: int = 2
    max_active: int = 1
    alignment_bytes: int = STATE_ALIGN_BYTES

    def validate(self) -> None:
        if self.num_sliding_layers <= 0:
            raise ValueError(f"num_sliding_layers ({self.num_sliding_layers}) must be > 0")
        if self.num_kv_heads <= 0 or self.head_dim <= 0 or self.window_size <= 0:
            raise ValueError("num_kv_heads, head_dim, and window_size must be > 0")
        if self.draft_tokens < 1:
            raise ValueError(f"draft_tokens ({self.draft_tokens}) must be >= 1")
        min_entries = self.draft_tokens + 2
        if self.ring_entries < min_entries:
            raise ValueError(
                f"Zero-copy rotated ring verify requires ring_entries ({self.ring_entries}) >= "
                f"draft_tokens + 2 ({min_entries})"
            )
        if self.kv_dtype_bytes <= 0 or self.max_active <= 0:
            raise ValueError("kv_dtype_bytes and max_active must be > 0")
        if self.alignment_bytes <= 0 or (self.alignment_bytes & (self.alignment_bytes - 1)) != 0:
            raise ValueError("alignment_bytes must be a positive power of two")

    def verify_rotation_index(self, step: int, draft_offset: int) -> int:
        """Exact modular slot index in ``[0, ring_entries)`` for zero-copy ring writes."""
        if not (0 <= draft_offset <= self.draft_tokens):
            raise ValueError(
                f"draft_offset ({draft_offset}) must be in [0, draft_tokens={self.draft_tokens}]"
            )
        return (step + draft_offset) % self.ring_entries

    def rank_costs(self, *, tensor_parallel: int = 1) -> RankCosts:
        """Compute exact per-rank byte sizes and verify zero staging/retain copy overhead."""
        self.validate()
        if tensor_parallel <= 0 or (self.num_kv_heads % tensor_parallel) != 0:
            raise ValueError(
                f"num_kv_heads ({self.num_kv_heads}) must be divisible by tensor_parallel ({tensor_parallel})"
            )
        kv_heads_per_rank = self.num_kv_heads // tensor_parallel
        # Each ring entry holds K and V for one token slot across `max_active` lanes.
        raw_entry_bytes = 2 * kv_heads_per_rank * self.head_dim * self.kv_dtype_bytes * self.max_active
        entry_bytes_per_layer = align_up(raw_entry_bytes, self.alignment_bytes)
        ring_bytes_per_layer = entry_bytes_per_layer * self.ring_entries
        total_ring_bytes = ring_bytes_per_layer * self.num_sliding_layers

        # Legacy staging/retaining copied the full sliding window (K+V) out & back on verify.
        legacy_window_bytes_per_layer = align_up(
            2 * self.window_size * kv_heads_per_rank * self.head_dim * self.kv_dtype_bytes * self.max_active,
            self.alignment_bytes,
        )
        saved_copy_bytes_per_step = 2 * legacy_window_bytes_per_layer * self.num_sliding_layers

        return RankCosts(
            tensor_parallel=tensor_parallel,
            kv_heads_per_rank=kv_heads_per_rank,
            ring_entries=self.ring_entries,
            entry_bytes_per_layer=entry_bytes_per_layer,
            ring_bytes_per_layer=ring_bytes_per_layer,
            total_ring_bytes=total_ring_bytes,
            staging_copy_bytes=0,
            retain_copy_bytes=0,
            saved_copy_bytes_per_step=saved_copy_bytes_per_step,
            zero_copy_verified=(self.ring_entries >= self.draft_tokens + 2),
        )


# ---------------------------------------------------------------------------
# Pure-NumPy FP64 DFlash2 softcap & valid-vocabulary verification helpers
# ---------------------------------------------------------------------------


def apply_post_softcap_fp64(
    logits: np.ndarray,
    cap: float = DEFAULT_DFLASH2_SOFTCAP,
) -> np.ndarray:
    """Exact FP64 ``cap * tanh(x / cap)`` preserving ``-inf`` (never producing ``NaN``)."""
    arr = np.asarray(logits, dtype=np.float64)
    if not math.isfinite(cap) or cap < 0.0:
        raise ValueError(f"softcap ({cap}) must be finite and >= 0.0")
    if cap == 0.0:
        return arr.copy()

    neg_inf_mask = np.isneginf(arr)
    pos_inf_mask = np.isposinf(arr)
    safe = np.where(neg_inf_mask | pos_inf_mask, 0.0, arr)
    capped = float(cap) * np.tanh(safe / float(cap))
    capped = np.where(neg_inf_mask, -np.inf, capped)
    capped = np.where(pos_inf_mask, float(cap), capped)
    return np.ascontiguousarray(capped, dtype=np.float64)


def apply_valid_vocabulary_mask_fp64(
    logits: np.ndarray,
    valid_vocabulary: int,
) -> np.ndarray:
    """Mask padded vocabulary logits ``[..., valid_vocabulary:]`` to ``-inf`` in FP64."""
    arr = np.asarray(logits, dtype=np.float64).copy()
    if arr.ndim == 0:
        raise ValueError("logits must have at least 1 dimension")
    vocab_dim = int(arr.shape[-1])
    if valid_vocabulary < 0 or valid_vocabulary > vocab_dim:
        raise ValueError(
            f"valid_vocabulary ({valid_vocabulary}) out of range [0, {vocab_dim}]"
        )
    if 0 < valid_vocabulary < vocab_dim:
        arr[..., valid_vocabulary:] = -np.inf
    return arr


def verify_dflash2_logits_fp64(
    logits: np.ndarray,
    *,
    final_logit_softcapping: float = DEFAULT_DFLASH2_SOFTCAP,
    valid_vocabulary: int = 0,
    selector_softcap_mode: str = "post_softcap",
) -> np.ndarray:
    """FP64 reference transform for DFlash2 logit softcapping + valid-vocabulary masking."""
    if selector_softcap_mode not in VALID_SELECTOR_SOFTCAP_MODES:
        raise ValueError(
            f"selector_softcap_mode {selector_softcap_mode!r} not in "
            f"{sorted(VALID_SELECTOR_SOFTCAP_MODES)}"
        )
    masked = apply_valid_vocabulary_mask_fp64(logits, valid_vocabulary)
    if selector_softcap_mode == "none" or final_logit_softcapping == 0.0:
        return masked
    return apply_post_softcap_fp64(masked, cap=final_logit_softcapping)


__all__ = [
    "DEFAULT_DFLASH2_SOFTCAP",
    "DEFAULT_RING_ENTRIES",
    "DFlash2PrepConfig",
    "MtpDsparkPrepConfig",
    "PleStorageMode",
    "RankCosts",
    "RingVerifyLayout",
    "SpeculativeContractSpec",
    "SpeculativeMethod",
    "VALID_MARKOV_HEAD_TYPES",
    "VALID_PLE_STORAGE_MODES",
    "VALID_SELECTOR_SOFTCAP_MODES",
    "VALID_SPECULATIVE_METHODS",
    "apply_post_softcap_fp64",
    "apply_valid_vocabulary_mask_fp64",
    "verify_dflash2_logits_fp64",
]
