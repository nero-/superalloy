"""DUO runtime steering sidecar loader & offline FP64 Q-rotation composer.

Supports all five ``jmni-cortex``, ``WARMIND``, and Hyperflare ``#108`` / ``#437`` /
``#471`` / ``#505`` runtime steering sidecar formats in pure NumPy (zero PyTorch,
zero MLX, zero CUDA, zero environment-variable toggles):

- ``"jmni-cortex-duo-steering-sidecar"`` (``qwen_rank2``):
  ``layers.{L}.basis`` (``F32[R, H]``, ``R in {1, 2, 3}``, orthonormal ``< 2e-3`` in FP64)
  and ``layers.{L}.strength`` (scalar ``F32[]``, finite ``>= 0.0``, **uncapped** to
  support ``jmni-cortex`` ``orth4c`` overshoot ``~4.6``).
- ``"warmind-qwen4-duo-steering-sidecar"`` (``qwen_rank2``):
  Identical schema to ``jmni-cortex`` (published ``WARMIND`` Qwen4 overshoot ``~3.906``).
- ``"flare-runtime-steering-v1"`` (``deepseek_rank1``):
  ``layers.{L}.alpha`` (scalar ``F32[]``, finite ``>= 0.0``),
  ``layers.{L}.direction`` (``BF16``/``F32[H]``, unit norm ``| ||u|| - 1 | < 1e-3`` in FP64),
  optional ``layers.{L}.attn_row_gain`` (``BF16``/``F32[H]``, finite strictly positive).
- ``"flare-runtime-steering-v2"`` (``oblique_v2``):
  ``layers.{L}.basis`` (``BF16``/``F32[R, H]``, ``R in {1, 2, 3}``),
  ``layers.{L}.strength`` (scalar or ``[R]``, finite ``>= 0.0``),
  optional ``layers.{L}.read_basis`` (``BF16``/``F32[R, D_read]``).
- ``"flare-runtime-steering-v3"`` (``attn_lora_v3``):
  ``layers.{L}.{proj}.lora_a`` (``[r, D_in]``) and ``layers.{L}.{proj}.lora_b``
  (``[D_out, r]``) with ``1 <= r <= 32``.

Under offline orthogonal residual-stream rotation ``x_rot = x @ Q.T`` (``SpinQuant`` /
``QuaRot`` / ``PQA8`` / ``W8A8``):
- ``qwen_rank2`` and ``oblique_v2`` compose algebraically in FP64 via ``B_rot = B @ Q.T``
  (and ``B_read_rot = B_read @ Q.T`` when reading the rotated stream) with zero runtime
  FWHT overhead for any overshoot ``alpha >= 0``.
- ``deepseek_rank1`` fails closed with :class:`SidecarRotationConflictError` if non-unit
  ``attn_row_gain`` (``max(|g - 1.0|) > 1e-6``) meets a ``Q``-rotated stream because
  ``Q.T @ diag(g) @ Q`` is dense; if ``attn_row_gain`` is absent or unit (``<= 1e-6``),
  ``u_rot = u @ Q.T`` composes cleanly in FP64.
- ``attn_lora_v3`` composes via ``A_rot = A @ Q.T`` and ``B_rot = Q @ B`` in FP64.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from smelt.preparation.loaders.quant_pack import f32_to_bf16_u16
from smelt.preparation.loaders.safetensors_hf import (
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    HFSafetensorsLoader,
    validate_safetensors_header,
)

# ---------------------------------------------------------------------------
# Interop Metadata Whitelist & Canonical Constants
# ---------------------------------------------------------------------------

SUPPORTED_SIDECAR_FORMATS: frozenset[str] = frozenset(
    {
        "jmni-cortex-duo-steering-sidecar",
        "warmind-qwen4-duo-steering-sidecar",
        "flare-runtime-steering-v1",
        "flare-runtime-steering-v2",
        "flare-runtime-steering-v3",
    }
)

SIDECAR_KIND_QWEN_RANK2: str = "qwen_rank2"
SIDECAR_KIND_DEEPSEEK_RANK1: str = "deepseek_rank1"
SIDECAR_KIND_OBLIQUE_V2: str = "oblique_v2"
SIDECAR_KIND_ATTN_LORA_V3: str = "attn_lora_v3"

FORMAT_TO_SIDECAR_KIND: dict[str, str] = {
    "jmni-cortex-duo-steering-sidecar": SIDECAR_KIND_QWEN_RANK2,
    "warmind-qwen4-duo-steering-sidecar": SIDECAR_KIND_QWEN_RANK2,
    "flare-runtime-steering-v1": SIDECAR_KIND_DEEPSEEK_RANK1,
    "flare-runtime-steering-v2": SIDECAR_KIND_OBLIQUE_V2,
    "flare-runtime-steering-v3": SIDECAR_KIND_ATTN_LORA_V3,
}

# Hyperflare #505 CoreParameter runtime wire constants
VALUE_SOURCE_CORE_PARAMETER: int = 43
DEFAULT_STEERING_PARAMETER_NAME: str = "steering_scale"

# Strict numerical validation tolerances (evaluated in FP64)
ORTHONORMAL_FROBENIUS_TOL: float = 2e-3
DIRECTION_UNIT_NORM_TOL: float = 1e-3
ROTATION_ORTHOGONAL_TOL: float = 1e-6
UNIT_ATTN_ROW_GAIN_TOL: float = 1e-6
VALID_SUBSPACE_RANKS: frozenset[int] = frozenset({1, 2, 3})
ATTN_LORA_MIN_RANK: int = 1
ATTN_LORA_MAX_RANK: int = 32

_SIMPLE_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.([a-zA-Z0-9_]+)$")
_LORA_LAYER_KEY_RE = re.compile(r"^layers\.(\d+)\.([a-zA-Z0-9_.-]+)\.(lora_a|lora_b)$")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnsupportedSidecarFormatError(ValueError):
    """Raised when ``__metadata__['format']`` is missing or outside the DUO whitelist."""


class SidecarValidationError(ValueError):
    """Raised when a steering sidecar violates schema, dtype, shape, or numerical invariants."""


class SidecarRotationConflictError(ValueError):
    """Raised when a steering sidecar cannot algebraically commute with orthogonal rotation Q."""


# ---------------------------------------------------------------------------
# Internal Numerical Validation Helpers
# ---------------------------------------------------------------------------


def _validate_finite_scalar_nonnegative(value: float, *, label: str) -> float:
    val = float(value)
    if not np.isfinite(val):
        raise SidecarValidationError(f"{label} must be finite, got {val!r}")
    if val < 0.0:
        raise SidecarValidationError(f"{label} must be nonnegative (>= 0.0), got {val!r}")
    return val


def _validate_orthonormal_rows_fp64(
    basis: np.ndarray,
    *,
    label: str,
    tol: float = ORTHONORMAL_FROBENIUS_TOL,
    allow_zero_rows: bool = False,
    require_nonzero: bool = True,
) -> np.ndarray:
    arr = np.asarray(basis, dtype=np.float64)
    if arr.ndim != 2:
        raise SidecarValidationError(f"{label} must be 2D [R, H], got shape {arr.shape}")
    rank, hidden = arr.shape
    if rank not in VALID_SUBSPACE_RANKS:
        raise SidecarValidationError(
            f"{label} rank R={rank} not in allowed set {sorted(VALID_SUBSPACE_RANKS)}"
        )
    if hidden <= 0:
        raise SidecarValidationError(f"{label} hidden dimension must be > 0, got {hidden}")
    if not np.all(np.isfinite(arr)):
        raise SidecarValidationError(f"{label} contains NaN or Inf values")
    if allow_zero_rows:
        row_norms = np.linalg.norm(arr, axis=1)
        nz_mask = row_norms > 0.0
        nz_count = int(np.count_nonzero(nz_mask))
        if require_nonzero and nz_count == 0:
            raise SidecarValidationError(f"{label} has positive strength with all-zero basis")
        if nz_count > 0:
            nz_arr = arr[nz_mask]
            gram = nz_arr @ nz_arr.T
            err = float(np.linalg.norm(gram - np.eye(nz_count, dtype=np.float64), ord="fro"))
            if err >= tol:
                raise SidecarValidationError(
                    f"{label} non-zero rows are not orthonormal in FP64: "
                    f"||B_nz B_nz^T - I||_F = {err:.6e} >= {tol:.6e}"
                )
        return arr
    gram = arr @ arr.T
    err = float(np.linalg.norm(gram - np.eye(rank, dtype=np.float64), ord="fro"))
    if err >= tol:
        raise SidecarValidationError(
            f"{label} is not orthonormal in FP64: ||B B^T - I||_F = {err:.6e} >= {tol:.6e}"
        )
    return arr


def _validate_unit_vector_fp64(
    vec: np.ndarray,
    *,
    label: str,
    tol: float = DIRECTION_UNIT_NORM_TOL,
) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] <= 0:
        raise SidecarValidationError(f"{label} must be 1D [H] with H > 0, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise SidecarValidationError(f"{label} contains NaN or Inf values")
    norm = float(np.linalg.norm(arr))
    err = abs(norm - 1.0)
    if err >= tol:
        raise SidecarValidationError(
            f"{label} is not unit-norm in FP64: | ||u||_2 - 1 | = {err:.6e} >= {tol:.6e}"
        )
    return arr


def _validate_orthogonal_matrix_fp64(
    q_matrix: np.ndarray,
    *,
    tol: float = ROTATION_ORTHOGONAL_TOL,
) -> np.ndarray:
    q = np.asarray(q_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] <= 0 or q.shape[0] != q.shape[1]:
        raise SidecarValidationError(
            f"Orthogonal rotation Q must be square 2D [H, H] with H > 0, got shape {q.shape}"
        )
    if not np.all(np.isfinite(q)):
        raise SidecarValidationError("Orthogonal rotation Q contains NaN or Inf values")
    eye = np.eye(q.shape[0], dtype=np.float64)
    err_qtq = float(np.linalg.norm(q.T @ q - eye, ord="fro"))
    err_qqt = float(np.linalg.norm(q @ q.T - eye, ord="fro"))
    if err_qtq >= tol or err_qqt >= tol:
        raise SidecarValidationError(
            f"Matrix Q is not orthogonal in FP64: "
            f"||Q^T Q - I||_F = {err_qtq:.6e}, ||Q Q^T - I||_F = {err_qqt:.6e} (tol {tol:.6e})"
        )
    return q


# ---------------------------------------------------------------------------
# Validated Per-Layer Sidecar Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QwenRank2Layer:
    """One layer of a ``jmni-cortex`` / ``WARMIND`` ``qwen_rank2`` sidecar."""

    layer_index: int
    basis: np.ndarray  # float32 [R, H], R in {1, 2, 3}
    strength: float  # finite >= 0.0, UNCAPPED (supports orth4c overshoot ~4.6)
    basis_fp64: np.ndarray | None = None  # exact FP64 basis (for lossless offline Q-composition)

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise SidecarValidationError(f"layer_index must be >= 0, got {self.layer_index}")
        b32 = np.ascontiguousarray(self.basis, dtype=np.float32)
        b64 = (
            np.ascontiguousarray(self.basis_fp64, dtype=np.float64)
            if self.basis_fp64 is not None
            else b32.astype(np.float64)
        )
        if b64.shape != b32.shape:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis_fp64 shape {b64.shape} != basis shape {b32.shape}"
            )
        strength = _validate_finite_scalar_nonnegative(
            self.strength, label=f"layers.{self.layer_index}.strength"
        )
        _validate_orthonormal_rows_fp64(
            b32,
            label=f"layers.{self.layer_index}.basis",
            allow_zero_rows=True,
            require_nonzero=strength > 0.0,
        )
        _validate_orthonormal_rows_fp64(
            b64,
            label=f"layers.{self.layer_index}.basis_fp64",
            allow_zero_rows=True,
            require_nonzero=strength > 0.0,
        )
        object.__setattr__(self, "basis", b32)
        object.__setattr__(self, "basis_fp64", b64)
        object.__setattr__(self, "strength", strength)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.basis.shape[1])

    def nbytes(self) -> int:
        return int(self.basis.nbytes + 4)


@dataclass(frozen=True, slots=True)
class DeepSeekRank1Layer:
    """One layer of a ``flare-runtime-steering-v1`` (``deepseek_rank1``) sidecar."""

    layer_index: int
    alpha: float  # finite >= 0.0
    direction: np.ndarray  # float32 [H], unit norm in FP64
    attn_row_gain: np.ndarray | None = None  # optional float32 [H], finite > 0.0
    direction_fp64: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise SidecarValidationError(f"layer_index must be >= 0, got {self.layer_index}")
        alpha = _validate_finite_scalar_nonnegative(
            self.alpha, label=f"layers.{self.layer_index}.alpha"
        )
        u32 = np.ascontiguousarray(self.direction, dtype=np.float32)
        u64 = (
            np.ascontiguousarray(self.direction_fp64, dtype=np.float64)
            if self.direction_fp64 is not None
            else u32.astype(np.float64)
        )
        if u64.shape != u32.shape:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.direction_fp64 shape {u64.shape} != {u32.shape}"
            )
        _validate_unit_vector_fp64(u32, label=f"layers.{self.layer_index}.direction")
        _validate_unit_vector_fp64(u64, label=f"layers.{self.layer_index}.direction_fp64")

        gain32: np.ndarray | None = None
        if self.attn_row_gain is not None:
            gain32 = np.ascontiguousarray(self.attn_row_gain, dtype=np.float32)
            if gain32.shape != u32.shape:
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.attn_row_gain shape {gain32.shape} "
                    f"does not match direction shape {u32.shape}"
                )
            if not np.all(np.isfinite(gain32)):
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.attn_row_gain contains NaN or Inf values"
                )
            if bool(np.any(gain32 <= 0.0)):
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.attn_row_gain must be strictly positive (> 0.0)"
                )

        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "direction", u32)
        object.__setattr__(self, "direction_fp64", u64)
        object.__setattr__(self, "attn_row_gain", gain32)

    @property
    def hidden_size(self) -> int:
        return int(self.direction.shape[0])

    def max_gain_deviation_from_unit(self) -> float:
        if self.attn_row_gain is None:
            return 0.0
        return float(np.max(np.abs(self.attn_row_gain.astype(np.float64) - 1.0)))

    def has_non_unit_attn_row_gain(self, tol: float = UNIT_ATTN_ROW_GAIN_TOL) -> bool:
        return self.max_gain_deviation_from_unit() > tol

    def nbytes(self) -> int:
        total = 4 + int(self.direction.nbytes)
        if self.attn_row_gain is not None:
            total += int(self.attn_row_gain.nbytes)
        return total


@dataclass(frozen=True, slots=True)
class ObliqueV2Layer:
    """One layer of a ``flare-runtime-steering-v2`` (``oblique_v2``) sidecar."""

    layer_index: int
    basis: np.ndarray  # float32 [R, H], R in {1, 2, 3}
    strength: np.ndarray  # float32 [] or [R], finite >= 0.0
    read_basis: np.ndarray | None = None  # optional float32 [R, D_read]
    basis_fp64: np.ndarray | None = None
    read_basis_fp64: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise SidecarValidationError(f"layer_index must be >= 0, got {self.layer_index}")
        b32 = np.ascontiguousarray(self.basis, dtype=np.float32)
        if b32.ndim != 2:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis must be 2D [R, H], got shape {b32.shape}"
            )
        rank, hidden = b32.shape
        if rank not in VALID_SUBSPACE_RANKS:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis rank R={rank} not in {sorted(VALID_SUBSPACE_RANKS)}"
            )
        if hidden <= 0:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis hidden dim must be > 0, got {hidden}"
            )
        if not np.all(np.isfinite(b32)):
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis contains NaN or Inf values"
            )

        b64 = (
            np.ascontiguousarray(self.basis_fp64, dtype=np.float64)
            if self.basis_fp64 is not None
            else b32.astype(np.float64)
        )
        if b64.shape != b32.shape:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis_fp64 shape {b64.shape} != {b32.shape}"
            )
        if not np.all(np.isfinite(b64)):
            raise SidecarValidationError(
                f"layers.{self.layer_index}.basis_fp64 contains NaN or Inf values"
            )

        s_arr = np.asarray(self.strength, dtype=np.float32)
        if s_arr.ndim == 0:
            s_arr = np.array(float(s_arr), dtype=np.float32)
        elif s_arr.ndim == 1 and s_arr.shape == (rank,):
            s_arr = np.ascontiguousarray(s_arr, dtype=np.float32)
        else:
            raise SidecarValidationError(
                f"layers.{self.layer_index}.strength must be scalar () or shape ({rank},), "
                f"got {s_arr.shape}"
            )
        if not np.all(np.isfinite(s_arr)):
            raise SidecarValidationError(
                f"layers.{self.layer_index}.strength contains NaN or Inf values"
            )
        if bool(np.any(s_arr < 0.0)):
            raise SidecarValidationError(
                f"layers.{self.layer_index}.strength must be nonnegative (>= 0.0)"
            )

        rb32: np.ndarray | None = None
        rb64: np.ndarray | None = None
        if self.read_basis is not None:
            rb32 = np.ascontiguousarray(self.read_basis, dtype=np.float32)
            if rb32.ndim != 2 or rb32.shape[0] != rank or rb32.shape[1] <= 0:
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.read_basis must be 2D [{rank}, D_read] "
                    f"with D_read > 0, got shape {rb32.shape}"
                )
            if not np.all(np.isfinite(rb32)):
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.read_basis contains NaN or Inf values"
                )
            rb64 = (
                np.ascontiguousarray(self.read_basis_fp64, dtype=np.float64)
                if self.read_basis_fp64 is not None
                else rb32.astype(np.float64)
            )
            if rb64.shape != rb32.shape:
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.read_basis_fp64 shape {rb64.shape} != {rb32.shape}"
                )
            if not np.all(np.isfinite(rb64)):
                raise SidecarValidationError(
                    f"layers.{self.layer_index}.read_basis_fp64 contains NaN or Inf values"
                )
        else:
            # Symmetric subspace projection without oblique read_basis requires orthonormal rows.
            _validate_orthonormal_rows_fp64(b32, label=f"layers.{self.layer_index}.basis")
            _validate_orthonormal_rows_fp64(b64, label=f"layers.{self.layer_index}.basis_fp64")

        object.__setattr__(self, "basis", b32)
        object.__setattr__(self, "basis_fp64", b64)
        object.__setattr__(self, "strength", s_arr)
        object.__setattr__(self, "read_basis", rb32)
        object.__setattr__(self, "read_basis_fp64", rb64)

    @property
    def rank(self) -> int:
        return int(self.basis.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.basis.shape[1])

    @property
    def read_dim(self) -> int:
        return int(self.read_basis.shape[1]) if self.read_basis is not None else self.hidden_size

    def strength_vector_fp64(self) -> np.ndarray:
        if self.strength.ndim == 0:
            return np.full((self.rank,), float(self.strength), dtype=np.float64)
        return self.strength.astype(np.float64)

    def nbytes(self) -> int:
        total = int(self.basis.nbytes + self.strength.nbytes)
        if self.read_basis is not None:
            total += int(self.read_basis.nbytes)
        return total


@dataclass(frozen=True, slots=True)
class AttnLoraProjection:
    """One ``(lora_a, lora_b)`` adapter pair on projection ``proj`` (``1 <= r <= 32``)."""

    proj_name: str
    lora_a: np.ndarray  # float32 [r, D_in]
    lora_b: np.ndarray  # float32 [D_out, r]
    lora_a_fp64: np.ndarray | None = None
    lora_b_fp64: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.proj_name:
            raise SidecarValidationError("AttnLoraProjection.proj_name must be non-empty")
        a32 = np.ascontiguousarray(self.lora_a, dtype=np.float32)
        b32 = np.ascontiguousarray(self.lora_b, dtype=np.float32)
        if a32.ndim != 2 or b32.ndim != 2:
            raise SidecarValidationError(
                f"{self.proj_name}: lora_a and lora_b must be 2D, got {a32.shape} and {b32.shape}"
            )
        r_a, d_in = a32.shape
        d_out, r_b = b32.shape
        if r_a != r_b:
            raise SidecarValidationError(
                f"{self.proj_name}: mismatched LoRA rank between lora_a ({a32.shape}) "
                f"and lora_b ({b32.shape})"
            )
        if not (ATTN_LORA_MIN_RANK <= r_a <= ATTN_LORA_MAX_RANK):
            raise SidecarValidationError(
                f"{self.proj_name}: LoRA rank r={r_a} outside [{ATTN_LORA_MIN_RANK}, "
                f"{ATTN_LORA_MAX_RANK}]"
            )
        if d_in <= 0 or d_out <= 0:
            raise SidecarValidationError(
                f"{self.proj_name}: LoRA dimensions must be > 0, got d_in={d_in}, d_out={d_out}"
            )
        if not (np.all(np.isfinite(a32)) and np.all(np.isfinite(b32))):
            raise SidecarValidationError(f"{self.proj_name}: lora_a/lora_b contain NaN or Inf")

        a64 = (
            np.ascontiguousarray(self.lora_a_fp64, dtype=np.float64)
            if self.lora_a_fp64 is not None
            else a32.astype(np.float64)
        )
        b64 = (
            np.ascontiguousarray(self.lora_b_fp64, dtype=np.float64)
            if self.lora_b_fp64 is not None
            else b32.astype(np.float64)
        )
        if a64.shape != a32.shape or b64.shape != b32.shape:
            raise SidecarValidationError(f"{self.proj_name}: FP64 LoRA mirror shape mismatch")

        object.__setattr__(self, "lora_a", a32)
        object.__setattr__(self, "lora_b", b32)
        object.__setattr__(self, "lora_a_fp64", a64)
        object.__setattr__(self, "lora_b_fp64", b64)

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[0])

    @property
    def in_features(self) -> int:
        return int(self.lora_a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.lora_b.shape[0])

    def nbytes(self) -> int:
        return int(self.lora_a.nbytes + self.lora_b.nbytes)


@dataclass(frozen=True, slots=True)
class AttnLoraV3Layer:
    """One layer of a ``flare-runtime-steering-v3`` (``attn_lora_v3``) sidecar."""

    layer_index: int
    projections: dict[str, AttnLoraProjection]

    def __post_init__(self) -> None:
        if self.layer_index < 0:
            raise SidecarValidationError(f"layer_index must be >= 0, got {self.layer_index}")
        if not self.projections:
            raise SidecarValidationError(
                f"layers.{self.layer_index}: attn_lora_v3 layer must define at least one projection"
            )
        ordered = {k: self.projections[k] for k in sorted(self.projections)}
        object.__setattr__(self, "projections", ordered)

    def nbytes(self) -> int:
        return sum(p.nbytes() for p in self.projections.values())


SidecarLayer = QwenRank2Layer | DeepSeekRank1Layer | ObliqueV2Layer | AttnLoraV3Layer


@dataclass(frozen=True, slots=True)
class SteeringSidecar:
    """Validated runtime DUO steering sidecar ready for ``smelt`` export & Q-composition."""

    format_name: str
    kind: str
    layers: dict[int, SidecarLayer]
    metadata: dict[str, str] = field(default_factory=dict)
    hidden_size: int | None = None
    source_path: Path | None = None
    rotated: bool = False

    def __post_init__(self) -> None:
        if self.format_name not in SUPPORTED_SIDECAR_FORMATS:
            raise UnsupportedSidecarFormatError(
                f"Unsupported steering sidecar format {self.format_name!r}; "
                f"whitelisted formats: {sorted(SUPPORTED_SIDECAR_FORMATS)}"
            )
        expected_kind = FORMAT_TO_SIDECAR_KIND[self.format_name]
        if self.kind != expected_kind:
            raise SidecarValidationError(
                f"Sidecar format {self.format_name!r} requires kind {expected_kind!r}, "
                f"got {self.kind!r}"
            )
        if not self.layers:
            raise SidecarValidationError("SteeringSidecar must contain at least one layer")

        ordered_layers = {idx: self.layers[idx] for idx in sorted(self.layers)}
        inferred_hidden: int | None = self.hidden_size
        for idx, layer in ordered_layers.items():
            if layer.layer_index != idx:
                raise SidecarValidationError(
                    f"Layer dict key {idx} does not match layer.layer_index {layer.layer_index}"
                )
            if isinstance(layer, (QwenRank2Layer, DeepSeekRank1Layer, ObliqueV2Layer)):
                if inferred_hidden is None:
                    inferred_hidden = layer.hidden_size
                elif layer.hidden_size != inferred_hidden:
                    raise SidecarValidationError(
                        f"Inconsistent hidden_size across sidecar layers: "
                        f"expected {inferred_hidden}, got {layer.hidden_size} at layer {idx}"
                    )

        meta = dict(self.metadata)
        meta["format"] = self.format_name
        object.__setattr__(self, "layers", ordered_layers)
        object.__setattr__(self, "hidden_size", inferred_hidden)
        object.__setattr__(self, "metadata", meta)

    def layer_indices(self) -> tuple[int, ...]:
        return tuple(self.layers.keys())

    def nbytes(self) -> int:
        return sum(layer.nbytes() for layer in self.layers.values())

    def core_parameter_spec(
        self,
        *,
        name: str = DEFAULT_STEERING_PARAMETER_NAME,
        default_value: float = 0.0,
        min_value: float = 0.0,
        max_value: float = 1.0,
        affects_prefix_cache: bool = True,
        parameter_index: int = 0,
    ) -> dict[str, Any]:
        return build_steering_core_parameter_spec(
            name=name,
            default_value=default_value,
            min_value=min_value,
            max_value=max_value,
            affects_prefix_cache=affects_prefix_cache,
            parameter_index=parameter_index,
        )

    def apply_layer(
        self,
        layer_idx: int,
        x: np.ndarray,
        steering_scale: float,
        *,
        x_read: np.ndarray | None = None,
        proj: str | None = None,
        apply_attn_row_gain: bool = True,
        use_fp64: bool = False,
    ) -> np.ndarray:
        """Pure-NumPy reference steering operator (bit-exact ``s == 0.0`` identity)."""
        if layer_idx not in self.layers:
            raise KeyError(f"Layer {layer_idx} not present in sidecar")
        s = float(steering_scale)
        if not np.isfinite(s):
            raise SidecarValidationError(f"steering_scale must be finite, got {s!r}")

        x_arr = np.asarray(x)
        # Bit-exact identity when s == 0.0 (Hyperflare #108 / jmni-cortex math_ops contract).
        if s == 0.0:
            return x_arr.copy()

        layer = self.layers[layer_idx]
        work_dtype = np.float64 if use_fp64 else np.float32
        x_work = x_arr.astype(np.float64)

        if isinstance(layer, QwenRank2Layer):
            basis = layer.basis_fp64 if (use_fp64 and layer.basis_fp64 is not None) else layer.basis.astype(np.float64)
            proj_coeff = x_work @ basis.T
            y = x_work - (s * layer.strength) * (proj_coeff @ basis)
            return y.astype(work_dtype)

        if isinstance(layer, DeepSeekRank1Layer):
            u = layer.direction_fp64 if (use_fp64 and layer.direction_fp64 is not None) else layer.direction.astype(np.float64)
            dots = x_work @ u
            y = x_work - (s * layer.alpha) * (dots[..., None] * u)
            if apply_attn_row_gain and layer.attn_row_gain is not None:
                gain_delta = layer.attn_row_gain.astype(np.float64) - 1.0
                y = y * (1.0 + s * gain_delta)
            return y.astype(work_dtype)

        if isinstance(layer, ObliqueV2Layer):
            basis = layer.basis_fp64 if (use_fp64 and layer.basis_fp64 is not None) else layer.basis.astype(np.float64)
            if layer.read_basis is not None:
                r_basis = (
                    layer.read_basis_fp64
                    if (use_fp64 and layer.read_basis_fp64 is not None)
                    else layer.read_basis.astype(np.float64)
                )
                xr_work = x_work if x_read is None else np.asarray(x_read, dtype=np.float64)
            else:
                r_basis = basis
                xr_work = x_work
            weights = s * layer.strength_vector_fp64()
            coeffs = (xr_work @ r_basis.T) * weights
            y = x_work - (coeffs @ basis)
            return y.astype(work_dtype)

        if isinstance(layer, AttnLoraV3Layer):
            if proj is None:
                if len(layer.projections) == 1:
                    proj = next(iter(layer.projections))
                else:
                    raise ValueError(
                        f"layers.{layer_idx}: multiple attn_lora_v3 projections present "
                        f"({sorted(layer.projections)}); specify proj=..."
                    )
            if proj not in layer.projections:
                raise KeyError(f"layers.{layer_idx}: projection {proj!r} not in sidecar")
            adapter = layer.projections[proj]
            a_mat = adapter.lora_a_fp64 if (use_fp64 and adapter.lora_a_fp64 is not None) else adapter.lora_a.astype(np.float64)
            b_mat = adapter.lora_b_fp64 if (use_fp64 and adapter.lora_b_fp64 is not None) else adapter.lora_b.astype(np.float64)
            delta = (x_work @ a_mat.T) @ b_mat.T
            if x_work.shape[-1] == b_mat.shape[0]:
                return (x_work + s * delta).astype(work_dtype)
            return (s * delta).astype(work_dtype)

        raise SidecarValidationError(f"Unsupported layer type: {type(layer).__name__}")


# ---------------------------------------------------------------------------
# Strict Safetensors Loader & Writer
# ---------------------------------------------------------------------------


def validate_sidecar_format(metadata: Mapping[str, str]) -> str:
    """Validate ``__metadata__['format']`` against the 5-format DUO whitelist."""
    fmt = metadata.get("format")
    if not isinstance(fmt, str) or fmt not in SUPPORTED_SIDECAR_FORMATS:
        raise UnsupportedSidecarFormatError(
            f"Unsupported steering sidecar __metadata__['format']={fmt!r}; "
            f"allowed formats: {sorted(SUPPORTED_SIDECAR_FORMATS)}"
        )
    return fmt


def _parse_qwen_rank2(loader: HFSafetensorsLoader) -> dict[int, QwenRank2Layer]:
    grouped: dict[int, dict[str, str]] = {}
    for name in loader.tensor_names():
        m = _SIMPLE_LAYER_KEY_RE.match(name)
        if m is None:
            raise SidecarValidationError(
                f"Unexpected tensor key {name!r} for qwen_rank2 sidecar "
                f"(expected layers.{{L}}.basis / layers.{{L}}.strength)"
            )
        layer_idx = int(m.group(1))
        field_name = m.group(2)
        if field_name not in ("basis", "strength"):
            raise SidecarValidationError(
                f"Unexpected field {field_name!r} in key {name!r} for qwen_rank2 sidecar"
            )
        grouped.setdefault(layer_idx, {})[field_name] = name

    if not grouped:
        raise SidecarValidationError("qwen_rank2 sidecar contains no layer tensors")

    layers: dict[int, QwenRank2Layer] = {}
    for layer_idx in sorted(grouped):
        fields = grouped[layer_idx]
        if "basis" not in fields or "strength" not in fields:
            raise SidecarValidationError(
                f"layers.{layer_idx}: qwen_rank2 requires both 'basis' and 'strength', "
                f"got {sorted(fields)}"
            )
        basis_meta = loader.tensor_meta(fields["basis"])
        if basis_meta.dtype != "F32":
            raise SidecarValidationError(
                f"{fields['basis']} must have dtype F32, got {basis_meta.dtype!r}"
            )
        strength_meta = loader.tensor_meta(fields["strength"])
        if strength_meta.dtype != "F32":
            raise SidecarValidationError(
                f"{fields['strength']} must have dtype F32, got {strength_meta.dtype!r}"
            )
        if strength_meta.shape != ():
            raise SidecarValidationError(
                f"{fields['strength']} must be scalar shape (), got {strength_meta.shape}"
            )
        basis_arr = loader.get_tensor_f32(fields["basis"])
        strength_arr = loader.get_tensor_f32(fields["strength"])
        layers[layer_idx] = QwenRank2Layer(
            layer_index=layer_idx,
            basis=basis_arr,
            strength=float(strength_arr.item()),
        )
    return layers


def _parse_deepseek_rank1(loader: HFSafetensorsLoader) -> dict[int, DeepSeekRank1Layer]:
    grouped: dict[int, dict[str, str]] = {}
    for name in loader.tensor_names():
        m = _SIMPLE_LAYER_KEY_RE.match(name)
        if m is None:
            raise SidecarValidationError(
                f"Unexpected tensor key {name!r} for deepseek_rank1 sidecar "
                f"(expected layers.{{L}}.alpha / direction / attn_row_gain)"
            )
        layer_idx = int(m.group(1))
        field_name = m.group(2)
        if field_name not in ("alpha", "direction", "attn_row_gain"):
            raise SidecarValidationError(
                f"Unexpected field {field_name!r} in key {name!r} for deepseek_rank1 sidecar"
            )
        grouped.setdefault(layer_idx, {})[field_name] = name

    if not grouped:
        raise SidecarValidationError("deepseek_rank1 sidecar contains no layer tensors")

    layers: dict[int, DeepSeekRank1Layer] = {}
    for layer_idx in sorted(grouped):
        fields = grouped[layer_idx]
        if "alpha" not in fields or "direction" not in fields:
            raise SidecarValidationError(
                f"layers.{layer_idx}: deepseek_rank1 requires 'alpha' and 'direction', "
                f"got {sorted(fields)}"
            )
        alpha_meta = loader.tensor_meta(fields["alpha"])
        if alpha_meta.dtype != "F32":
            raise SidecarValidationError(
                f"{fields['alpha']} must have dtype F32, got {alpha_meta.dtype!r}"
            )
        if alpha_meta.shape != ():
            raise SidecarValidationError(
                f"{fields['alpha']} must be scalar shape (), got {alpha_meta.shape}"
            )

        dir_meta = loader.tensor_meta(fields["direction"])
        if dir_meta.dtype not in ("BF16", "F32"):
            raise SidecarValidationError(
                f"{fields['direction']} must have dtype BF16 or F32, got {dir_meta.dtype!r}"
            )

        alpha_val = float(loader.get_tensor_f32(fields["alpha"]).item())
        dir_arr = loader.get_tensor_f32(fields["direction"])

        gain_arr: np.ndarray | None = None
        if "attn_row_gain" in fields:
            gain_meta = loader.tensor_meta(fields["attn_row_gain"])
            if gain_meta.dtype not in ("BF16", "F32"):
                raise SidecarValidationError(
                    f"{fields['attn_row_gain']} must have dtype BF16 or F32, got {gain_meta.dtype!r}"
                )
            gain_arr = loader.get_tensor_f32(fields["attn_row_gain"])

        layers[layer_idx] = DeepSeekRank1Layer(
            layer_index=layer_idx,
            alpha=alpha_val,
            direction=dir_arr,
            attn_row_gain=gain_arr,
        )
    return layers


def _parse_oblique_v2(loader: HFSafetensorsLoader) -> dict[int, ObliqueV2Layer]:
    grouped: dict[int, dict[str, str]] = {}
    for name in loader.tensor_names():
        m = _SIMPLE_LAYER_KEY_RE.match(name)
        if m is None:
            raise SidecarValidationError(
                f"Unexpected tensor key {name!r} for oblique_v2 sidecar "
                f"(expected layers.{{L}}.basis / strength / read_basis)"
            )
        layer_idx = int(m.group(1))
        field_name = m.group(2)
        if field_name not in ("basis", "strength", "read_basis"):
            raise SidecarValidationError(
                f"Unexpected field {field_name!r} in key {name!r} for oblique_v2 sidecar"
            )
        grouped.setdefault(layer_idx, {})[field_name] = name

    if not grouped:
        raise SidecarValidationError("oblique_v2 sidecar contains no layer tensors")

    layers: dict[int, ObliqueV2Layer] = {}
    for layer_idx in sorted(grouped):
        fields = grouped[layer_idx]
        if "basis" not in fields or "strength" not in fields:
            raise SidecarValidationError(
                f"layers.{layer_idx}: oblique_v2 requires 'basis' and 'strength', "
                f"got {sorted(fields)}"
            )
        for req_key in ("basis", "strength"):
            meta = loader.tensor_meta(fields[req_key])
            if meta.dtype not in ("BF16", "F32"):
                raise SidecarValidationError(
                    f"{fields[req_key]} must have dtype BF16 or F32, got {meta.dtype!r}"
                )
        basis_arr = loader.get_tensor_f32(fields["basis"])
        strength_arr = loader.get_tensor_f32(fields["strength"])

        read_basis_arr: np.ndarray | None = None
        if "read_basis" in fields:
            rb_meta = loader.tensor_meta(fields["read_basis"])
            if rb_meta.dtype not in ("BF16", "F32"):
                raise SidecarValidationError(
                    f"{fields['read_basis']} must have dtype BF16 or F32, got {rb_meta.dtype!r}"
                )
            read_basis_arr = loader.get_tensor_f32(fields["read_basis"])

        layers[layer_idx] = ObliqueV2Layer(
            layer_index=layer_idx,
            basis=basis_arr,
            strength=strength_arr,
            read_basis=read_basis_arr,
        )
    return layers


def _parse_attn_lora_v3(loader: HFSafetensorsLoader) -> dict[int, AttnLoraV3Layer]:
    grouped: dict[int, dict[str, dict[str, str]]] = {}
    for name in loader.tensor_names():
        m = _LORA_LAYER_KEY_RE.match(name)
        if m is None:
            raise SidecarValidationError(
                f"Unexpected tensor key {name!r} for attn_lora_v3 sidecar "
                f"(expected layers.{{L}}.{{proj}}.lora_a / lora_b)"
            )
        layer_idx = int(m.group(1))
        proj_name = m.group(2)
        which = m.group(3)
        grouped.setdefault(layer_idx, {}).setdefault(proj_name, {})[which] = name

    if not grouped:
        raise SidecarValidationError("attn_lora_v3 sidecar contains no layer tensors")

    layers: dict[int, AttnLoraV3Layer] = {}
    for layer_idx in sorted(grouped):
        projs: dict[str, AttnLoraProjection] = {}
        for proj_name, pair in sorted(grouped[layer_idx].items()):
            if "lora_a" not in pair or "lora_b" not in pair:
                raise SidecarValidationError(
                    f"layers.{layer_idx}.{proj_name}: attn_lora_v3 requires both "
                    f"'lora_a' and 'lora_b', got {sorted(pair)}"
                )
            for key in (pair["lora_a"], pair["lora_b"]):
                meta = loader.tensor_meta(key)
                if meta.dtype not in ("BF16", "F16", "F32"):
                    raise SidecarValidationError(
                        f"{key} must have dtype BF16, F16, or F32, got {meta.dtype!r}"
                    )
            a_arr = loader.get_tensor_f32(pair["lora_a"])
            b_arr = loader.get_tensor_f32(pair["lora_b"])
            projs[proj_name] = AttnLoraProjection(
                proj_name=proj_name,
                lora_a=a_arr,
                lora_b=b_arr,
            )
        layers[layer_idx] = AttnLoraV3Layer(layer_index=layer_idx, projections=projs)
    return layers


def load_steering_sidecar(
    path: str | Path,
    *,
    max_header_bytes: int = SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
) -> SteeringSidecar:
    """Strictly load and validate a DUO steering sidecar ``.safetensors`` file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Steering sidecar file does not exist: {file_path}")

    with HFSafetensorsLoader(file_path, max_header_bytes=max_header_bytes) as loader:
        format_name = validate_sidecar_format(loader.metadata)
        kind = FORMAT_TO_SIDECAR_KIND[format_name]

        parsed_layers: dict[int, SidecarLayer]
        if kind == SIDECAR_KIND_QWEN_RANK2:
            parsed_layers = dict(_parse_qwen_rank2(loader))
        elif kind == SIDECAR_KIND_DEEPSEEK_RANK1:
            parsed_layers = dict(_parse_deepseek_rank1(loader))
        elif kind == SIDECAR_KIND_OBLIQUE_V2:
            parsed_layers = dict(_parse_oblique_v2(loader))
        elif kind == SIDECAR_KIND_ATTN_LORA_V3:
            parsed_layers = dict(_parse_attn_lora_v3(loader))
        else:  # pragma: no cover - guarded by FORMAT_TO_SIDECAR_KIND
            raise UnsupportedSidecarFormatError(f"Unhandled sidecar kind {kind!r}")

        return SteeringSidecar(
            format_name=format_name,
            kind=kind,
            layers=parsed_layers,
            metadata=dict(loader.metadata),
            source_path=file_path,
            rotated=loader.metadata.get("superalloy_q_rotated", "").lower() == "true",
        )


def _encode_tensor_for_safetensors(arr: np.ndarray, st_dtype: str) -> tuple[str, tuple[int, ...], bytes]:
    if st_dtype == "F32":
        f32 = np.asarray(arr, dtype="<f4")
        if f32.ndim > 0:
            f32 = np.ascontiguousarray(f32, dtype="<f4")
        return ("F32", tuple(f32.shape), f32.tobytes())
    if st_dtype == "BF16":
        bf16_u16 = np.asarray(f32_to_bf16_u16(np.asarray(arr, dtype=np.float32)), dtype="<u2")
        if bf16_u16.ndim > 0:
            bf16_u16 = np.ascontiguousarray(bf16_u16, dtype="<u2")
        return ("BF16", tuple(bf16_u16.shape), bf16_u16.tobytes())
    if st_dtype == "F16":
        f16 = np.asarray(arr, dtype="<f2")
        if f16.ndim > 0:
            f16 = np.ascontiguousarray(f16, dtype="<f2")
        return ("F16", tuple(f16.shape), f16.tobytes())
    raise SidecarValidationError(f"Unsupported sidecar export dtype {st_dtype!r}")


def write_sidecar_safetensors(
    path: str | Path,
    sidecar: SteeringSidecar,
    *,
    deepseek_dtype: str = "BF16",
    lora_dtype: str = "BF16",
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Write a validated :class:`SteeringSidecar` with strict safetensors framing.

    Immediately validates the emitted file with :func:`validate_safetensors_header`
    from ``smelt.preparation.loaders.safetensors_hf``.
    """
    if deepseek_dtype not in ("BF16", "F32"):
        raise SidecarValidationError(f"deepseek_dtype must be 'BF16' or 'F32', got {deepseek_dtype!r}")
    if lora_dtype not in ("BF16", "F16", "F32"):
        raise SidecarValidationError(f"lora_dtype must be 'BF16', 'F16', or 'F32', got {lora_dtype!r}")

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for layer_idx, layer in sorted(sidecar.layers.items()):
        prefix = f"layers.{layer_idx}"
        if isinstance(layer, QwenRank2Layer):
            tensors[f"{prefix}.basis"] = _encode_tensor_for_safetensors(layer.basis, "F32")
            tensors[f"{prefix}.strength"] = _encode_tensor_for_safetensors(
                np.array(layer.strength, dtype=np.float32), "F32"
            )
        elif isinstance(layer, DeepSeekRank1Layer):
            tensors[f"{prefix}.alpha"] = _encode_tensor_for_safetensors(
                np.array(layer.alpha, dtype=np.float32), "F32"
            )
            tensors[f"{prefix}.direction"] = _encode_tensor_for_safetensors(
                layer.direction, deepseek_dtype
            )
            if layer.attn_row_gain is not None:
                tensors[f"{prefix}.attn_row_gain"] = _encode_tensor_for_safetensors(
                    layer.attn_row_gain, deepseek_dtype
                )
        elif isinstance(layer, ObliqueV2Layer):
            tensors[f"{prefix}.basis"] = _encode_tensor_for_safetensors(layer.basis, "F32")
            tensors[f"{prefix}.strength"] = _encode_tensor_for_safetensors(layer.strength, "F32")
            if layer.read_basis is not None:
                tensors[f"{prefix}.read_basis"] = _encode_tensor_for_safetensors(
                    layer.read_basis, "F32"
                )
        elif isinstance(layer, AttnLoraV3Layer):
            for proj_name, adapter in sorted(layer.projections.items()):
                tensors[f"{prefix}.{proj_name}.lora_a"] = _encode_tensor_for_safetensors(
                    adapter.lora_a, lora_dtype
                )
                tensors[f"{prefix}.{proj_name}.lora_b"] = _encode_tensor_for_safetensors(
                    adapter.lora_b, lora_dtype
                )
        else:  # pragma: no cover
            raise SidecarValidationError(f"Unsupported layer type: {type(layer).__name__}")

    metadata: dict[str, str] = {str(k): str(v) for k, v in sidecar.metadata.items()}
    metadata["format"] = sidecar.format_name
    if sidecar.rotated:
        metadata["superalloy_q_rotated"] = "true"
    if extra_metadata is not None:
        for k, v in extra_metadata.items():
            metadata[str(k)] = str(v)

    header: dict[str, Any] = {"__metadata__": metadata}
    offset = 0
    payload_chunks: list[bytes] = []
    for name in sorted(tensors):
        st_dtype, shape, raw = tensors[name]
        header[name] = {
            "dtype": st_dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        payload_chunks.append(raw)

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payload_chunks:
            f.write(chunk)

    validate_safetensors_header(out_path)
    return out_path


# ---------------------------------------------------------------------------
# Exact Offline FP64 Orthogonal Rotation Composer
# ---------------------------------------------------------------------------


def compose_sidecar_with_rotation(
    sidecar: SteeringSidecar,
    q_matrix: np.ndarray,
    *,
    read_stream_rotated: bool = True,
    unit_gain_tol: float = UNIT_ATTN_ROW_GAIN_TOL,
    orthogonal_tol: float = ROTATION_ORTHOGONAL_TOL,
) -> SteeringSidecar:
    """Compose a DUO steering sidecar offline in FP64 with an orthogonal rotation ``Q``.

    Under residual-stream rotation ``x_rot = x @ Q.T`` (equivalently ``Q @ x`` for
    column vectors):

    - ``qwen_rank2``: ``B_rot = (B_f64 @ Q.T).astype(np.float32)`` (exact for any
      overshoot ``alpha >= 0`` with zero runtime FWHT overhead).
    - ``oblique_v2``: ``B_rot = (B_f64 @ Q.T).astype(np.float32)`` and, when
      ``read_basis`` reads the rotated stream (``read_stream_rotated=True`` and
      ``D_read == H``), ``read_basis_rot = (B_read_f64 @ Q.T).astype(np.float32)``.
    - ``deepseek_rank1``: **fails closed** with :class:`SidecarRotationConflictError`
      if any layer carries a non-unit ``attn_row_gain`` (``max(|g - 1.0|) > 1e-6``)
      because diagonal scaling ``D_g`` does not commute with global rotation ``Q``
      (``Q^T D_g Q`` is dense); when ``attn_row_gain`` is absent or unit (``<= 1e-6``),
      pre-rotates ``u_rot = (u_f64 @ Q.T).astype(np.float32)``.
    - ``attn_lora_v3``: pre-rotates ``A_rot = (A_f64 @ Q.T).astype(np.float32)`` (when
      ``D_in == H``) and ``B_rot = (Q @ B_f64).astype(np.float32)`` (when ``D_out == H``).

    Exact unrounded FP64 rotated arrays are preserved in each layer's ``*_fp64`` mirror
    field alongside the wire-ready ``float32`` arrays.
    """
    q = _validate_orthogonal_matrix_fp64(q_matrix, tol=orthogonal_tol)
    q_dim = int(q.shape[0])

    if sidecar.hidden_size is not None and sidecar.hidden_size != q_dim:
        raise SidecarRotationConflictError(
            f"Rotation matrix Q has dim {q_dim}, but sidecar hidden_size is {sidecar.hidden_size}"
        )

    rotated_layers: dict[int, SidecarLayer] = {}
    for layer_idx, layer in sorted(sidecar.layers.items()):
        if isinstance(layer, QwenRank2Layer):
            b_f64 = layer.basis_fp64 if layer.basis_fp64 is not None else layer.basis.astype(np.float64)
            b_rot_f64 = b_f64 @ q.T
            rotated_layers[layer_idx] = QwenRank2Layer(
                layer_index=layer_idx,
                basis=b_rot_f64.astype(np.float32),
                strength=layer.strength,
                basis_fp64=b_rot_f64,
            )
            continue

        if isinstance(layer, DeepSeekRank1Layer):
            if layer.has_non_unit_attn_row_gain(tol=unit_gain_tol):
                max_dev = layer.max_gain_deviation_from_unit()
                raise SidecarRotationConflictError(
                    f"layers.{layer_idx}: cannot compose non-unit deepseek_rank1 attn_row_gain "
                    f"(max |g - 1.0| = {max_dev:.6e} > {unit_gain_tol:.6e}) with global orthogonal "
                    f"rotation Q because diagonal scaling does not commute with Q "
                    f"(Q^T D_g Q is dense). Use unrotated native MXFP4, unit attn_row_gain == 1.0, "
                    f"or a qwen_rank2 sidecar instead."
                )
            u_f64 = layer.direction_fp64 if layer.direction_fp64 is not None else layer.direction.astype(np.float64)
            u_rot_f64 = u_f64 @ q.T
            gain_copy = layer.attn_row_gain.copy() if layer.attn_row_gain is not None else None
            rotated_layers[layer_idx] = DeepSeekRank1Layer(
                layer_index=layer_idx,
                alpha=layer.alpha,
                direction=u_rot_f64.astype(np.float32),
                attn_row_gain=gain_copy,
                direction_fp64=u_rot_f64,
            )
            continue

        if isinstance(layer, ObliqueV2Layer):
            b_f64 = layer.basis_fp64 if layer.basis_fp64 is not None else layer.basis.astype(np.float64)
            b_rot_f64 = b_f64 @ q.T
            rb_rot_f32: np.ndarray | None = None
            rb_rot_f64: np.ndarray | None = None
            if layer.read_basis is not None:
                rb_f64 = (
                    layer.read_basis_fp64
                    if layer.read_basis_fp64 is not None
                    else layer.read_basis.astype(np.float64)
                )
                if read_stream_rotated and rb_f64.shape[1] == q_dim:
                    rb_rot_f64 = rb_f64 @ q.T
                    rb_rot_f32 = rb_rot_f64.astype(np.float32)
                else:
                    rb_rot_f64 = rb_f64.copy()
                    rb_rot_f32 = layer.read_basis.copy()

            rotated_layers[layer_idx] = ObliqueV2Layer(
                layer_index=layer_idx,
                basis=b_rot_f64.astype(np.float32),
                strength=layer.strength.copy(),
                read_basis=rb_rot_f32,
                basis_fp64=b_rot_f64,
                read_basis_fp64=rb_rot_f64,
            )
            continue

        if isinstance(layer, AttnLoraV3Layer):
            rot_projs: dict[str, AttnLoraProjection] = {}
            for proj_name, adapter in sorted(layer.projections.items()):
                a_f64 = adapter.lora_a_fp64 if adapter.lora_a_fp64 is not None else adapter.lora_a.astype(np.float64)
                b_f64 = adapter.lora_b_fp64 if adapter.lora_b_fp64 is not None else adapter.lora_b.astype(np.float64)
                rot_in = adapter.in_features == q_dim
                rot_out = adapter.out_features == q_dim
                if not rot_in and not rot_out:
                    raise SidecarRotationConflictError(
                        f"layers.{layer_idx}.{proj_name}: neither in_features ({adapter.in_features}) "
                        f"nor out_features ({adapter.out_features}) matches Q dim {q_dim}"
                    )
                a_rot_f64 = (a_f64 @ q.T) if rot_in else a_f64.copy()
                b_rot_f64 = (q @ b_f64) if rot_out else b_f64.copy()
                rot_projs[proj_name] = AttnLoraProjection(
                    proj_name=proj_name,
                    lora_a=a_rot_f64.astype(np.float32),
                    lora_b=b_rot_f64.astype(np.float32),
                    lora_a_fp64=a_rot_f64,
                    lora_b_fp64=b_rot_f64,
                )
            rotated_layers[layer_idx] = AttnLoraV3Layer(
                layer_index=layer_idx,
                projections=rot_projs,
            )
            continue

        raise SidecarValidationError(f"Unsupported layer type: {type(layer).__name__}")  # pragma: no cover

    new_meta = dict(sidecar.metadata)
    new_meta["superalloy_q_rotated"] = "true"
    return SteeringSidecar(
        format_name=sidecar.format_name,
        kind=sidecar.kind,
        layers=rotated_layers,
        metadata=new_meta,
        hidden_size=sidecar.hidden_size,
        source_path=sidecar.source_path,
        rotated=True,
    )


# ---------------------------------------------------------------------------
# Canonical #505 CoreParameter Contract Helper
# ---------------------------------------------------------------------------


def build_steering_core_parameter_spec(
    *,
    name: str = DEFAULT_STEERING_PARAMETER_NAME,
    default_value: float = 0.0,
    min_value: float = 0.0,
    max_value: float = 1.0,
    affects_prefix_cache: bool = True,
    parameter_index: int = 0,
) -> dict[str, Any]:
    """Return canonical Hyperflare ``#505`` ``ServingContract.core_parameters`` entry."""
    if not isinstance(name, str) or not name.strip():
        raise SidecarValidationError("CoreParameter name must be a non-empty string")
    if not isinstance(parameter_index, int) or isinstance(parameter_index, bool) or parameter_index < 0:
        raise SidecarValidationError(
            f"CoreParameter parameter_index must be a nonnegative integer, got {parameter_index!r}"
        )
    d_val = float(default_value)
    lo_val = float(min_value)
    hi_val = float(max_value)
    if not (np.isfinite(d_val) and np.isfinite(lo_val) and np.isfinite(hi_val)):
        raise SidecarValidationError("CoreParameter default/min/max values must be finite")
    if lo_val > hi_val:
        raise SidecarValidationError(f"CoreParameter min_value ({lo_val}) > max_value ({hi_val})")
    if not (lo_val <= d_val <= hi_val):
        raise SidecarValidationError(
            f"CoreParameter default_value ({d_val}) outside [{lo_val}, {hi_val}]"
        )
    return {
        "name": name,
        "default_value": d_val,
        "min_value": lo_val,
        "max_value": hi_val,
        "affects_prefix_cache": bool(affects_prefix_cache),
        "parameter_index": parameter_index,
    }


__all__ = [
    "ATTN_LORA_MAX_RANK",
    "ATTN_LORA_MIN_RANK",
    "DEFAULT_STEERING_PARAMETER_NAME",
    "DIRECTION_UNIT_NORM_TOL",
    "FORMAT_TO_SIDECAR_KIND",
    "ORTHONORMAL_FROBENIUS_TOL",
    "ROTATION_ORTHOGONAL_TOL",
    "SIDECAR_KIND_ATTN_LORA_V3",
    "SIDECAR_KIND_DEEPSEEK_RANK1",
    "SIDECAR_KIND_OBLIQUE_V2",
    "SIDECAR_KIND_QWEN_RANK2",
    "SUPPORTED_SIDECAR_FORMATS",
    "UNIT_ATTN_ROW_GAIN_TOL",
    "VALID_SUBSPACE_RANKS",
    "VALUE_SOURCE_CORE_PARAMETER",
    "AttnLoraProjection",
    "AttnLoraV3Layer",
    "DeepSeekRank1Layer",
    "ObliqueV2Layer",
    "QwenRank2Layer",
    "SidecarRotationConflictError",
    "SidecarValidationError",
    "SteeringSidecar",
    "UnsupportedSidecarFormatError",
    "build_steering_core_parameter_spec",
    "compose_sidecar_with_rotation",
    "load_steering_sidecar",
    "validate_sidecar_format",
    "write_sidecar_safetensors",
]
