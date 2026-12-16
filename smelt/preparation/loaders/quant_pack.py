"""Pure-NumPy, FP64-accurate canonical weight packers matching ``grain/include/grain/abi/linear.h``.

Implements canonical Apple10 Metal 4 layouts (NT ``[N, K]``, 128 B row strides):
- ``W8A8`` per-channel symmetric ``int8`` (``B_stride = align_up(K, 128)``, FP32 ``scales[N]``).
- ``PQA8`` QServe two-level progressive ``W4A8`` (Level-1 FP32 ``s1[N]`` into protective
  ``[-119, 119]``; Level-2 integer ``s2: uint8[N, G]``, ``z2: uint8[N, G]`` in ``0..15``,
  packed ``UINT4`` ``q_u4: uint8[N, align_up(K, 256) // 2]`` guaranteeing exact
  ``(int(q_u4) - int(z2)) * int(s2) in [-119, 119]`` and never overflowing ``int8_t``).
- ``MXFP4`` OCP ``E2M1`` + ``UE8M0`` g32 (``S_elems = align_up(K, 256)``, coupled
  scale stride ``S_elems // 32`` bytes, zero-padded tails).
- ``QA8`` signed ``int4b`` affine (``q_s = q ^ 0x8``, shifted ``B' = B + 8 * S``,
  ``S_elems = align_up(K, 256)``) + lossless ``g128 -> 2x g64`` split.
- ``PackedBlockInt8`` for lossless block-wise INT8/5-bit intake (MLX 8-bit, GGUF ``Q8_0``/``Q5_K``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from smelt.preparation.core_storage import align_up

# OCP FP4 E2M1 codebook: index 0..7 positive, 8..15 negative (sign bit 0x8).
FP4_E2M1_LUT: np.ndarray = np.array(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=np.float64,
)

PQA8_PROTECTIVE_MAX: int = 119


def bf16_u16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    """Convert raw IEEE-754 BF16 ``uint16`` values to exact ``float32``."""
    u16 = np.asarray(raw_u16, dtype=np.uint16)
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def f32_to_bf16_u16(values: np.ndarray) -> np.ndarray:
    """Round ``float32`` values to IEEE-754 BF16 (round-to-nearest-even) as ``uint16``."""
    f32 = np.asarray(values, dtype=np.float32)
    u32 = f32.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFF_FFFF)) > np.uint32(0x7F80_0000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    qnan = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, qnan, rounded).astype(np.uint16)


def pack_nibbles_even_low(nibbles: np.ndarray) -> np.ndarray:
    """Pack uint8 4-bit codes ``[..., 2*M]`` into ``byte[i] = elem[2i] | (elem[2i+1] << 4)``."""
    nib = np.asarray(nibbles, dtype=np.uint8)
    if nib.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for 4-bit packing, got {nib.shape[-1]}")
    lo = nib[..., 0::2] & np.uint8(0x0F)
    hi = (nib[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def unpack_nibbles_even_low(packed: np.ndarray) -> np.ndarray:
    """Unpack ``byte[i] = elem[2i] | (elem[2i+1] << 4)`` into uint8 nibbles ``[..., 2*M]``."""
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out


def quantize_fp4_e2m1(x: np.ndarray) -> np.ndarray:
    """Quantize finite floats to 4-bit OCP ``E2M1`` codes (uint8 in ``0..15``, RNE)."""
    arr = np.asarray(x, dtype=np.float64)
    sign = np.signbit(arr).astype(np.uint8) << np.uint8(3)
    a = np.abs(arr)

    # IEEE-754 ties-to-even midpoints between {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
    # even indices {0, 2, 4, 6} win exact midpoint ties.
    mag = np.zeros_like(a, dtype=np.uint8)
    mag = np.where((a > 0.25) & (a < 0.75), np.uint8(1), mag)
    mag = np.where((a >= 0.75) & (a <= 1.25), np.uint8(2), mag)
    mag = np.where((a > 1.25) & (a < 1.75), np.uint8(3), mag)
    mag = np.where((a >= 1.75) & (a <= 2.5), np.uint8(4), mag)
    mag = np.where((a > 2.5) & (a < 3.5), np.uint8(5), mag)
    mag = np.where((a >= 3.5) & (a <= 5.0), np.uint8(6), mag)
    mag = np.where(a > 5.0, np.uint8(7), mag)
    return (sign | mag).astype(np.uint8)


def dequantize_fp4_e2m1(codes: np.ndarray) -> np.ndarray:
    """Decode uint8 ``E2M1`` nibble codes (``0..15``) to exact FP64 values."""
    idx = np.asarray(codes, dtype=np.uint8) & np.uint8(0x0F)
    return FP4_E2M1_LUT[idx]


def ue8m0_to_fp64(scales: np.ndarray) -> np.ndarray:
    """Decode ``UE8M0`` biased-127 exponent bytes to exact FP64 powers of two (255 -> NaN)."""
    u = np.asarray(scales, dtype=np.uint8)
    exps = u.astype(np.int32) - 127
    vals = np.ldexp(1.0, np.where(u == 255, 0, exps))
    return np.where(u == 255, np.nan, vals).astype(np.float64)


def _compute_ue8m0_scales(amax: np.ndarray, emax_elem: int) -> np.ndarray:
    """OCP MX v1.0 shared UE8M0 exponent: ``floor(log2(amax)) - emax_elem + 127``."""
    safe = np.where(amax > 0.0, amax, 1.0)
    shared_exp = np.floor(np.log2(safe)).astype(np.int32) - emax_elem
    biased = np.clip(shared_exp + 127, 0, 254).astype(np.uint8)
    return np.where(amax > 0.0, biased, np.uint8(0)).astype(np.uint8)


def _validate_2d_finite(weight: np.ndarray, fn_name: str) -> np.ndarray:
    arr = np.asarray(weight, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{fn_name} expects a 2D [N, K] array, got shape {arr.shape}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{fn_name} expects positive dimensions, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{fn_name} encountered non-finite (NaN/Inf) weights")
    return arr


# ---------------------------------------------------------------------------
# 1. W8A8 Per-Channel Symmetric INT8 (align_up(K, 128), FP32 scales[N])
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedW8A8:
    """Canonical long-K W8A8 per-channel symmetric INT8 weight matrix."""

    weights: np.ndarray  # int8 [N, B_stride]
    scales: np.ndarray  # float32 [N]
    n_rows: int
    k_logical: int
    b_stride: int


def pack_w8a8_int8(weight_f32: np.ndarray) -> PackedW8A8:
    """Pack 2D NT ``[N, K]`` weights to per-channel symmetric ``int8`` (``[-127, 127]``)."""
    arr = _validate_2d_finite(weight_f32, "pack_w8a8_int8")
    n_rows, k_logical = arr.shape
    b_stride = align_up(k_logical, 128)

    amax = np.max(np.abs(arr), axis=1)
    scales_f32 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float32)
    scales_f64 = scales_f32.astype(np.float64)
    safe_scales = np.where(scales_f64 > 0.0, scales_f64, 1.0)[:, None]
    q_valid = np.where(
        scales_f64[:, None] > 0.0,
        np.clip(np.rint(arr / safe_scales), -127, 127),
        0,
    ).astype(np.int8)

    weights = np.zeros((n_rows, b_stride), dtype=np.int8)
    weights[:, :k_logical] = q_valid
    return PackedW8A8(
        weights=weights,
        scales=scales_f32,
        n_rows=n_rows,
        k_logical=k_logical,
        b_stride=b_stride,
    )


def dequantize_w8a8_int8(packed: PackedW8A8) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedW8A8`` with zero-tail validation."""
    if packed.weights.dtype != np.int8 or packed.weights.shape != (packed.n_rows, packed.b_stride):
        raise ValueError(
            f"Invalid PackedW8A8 weights: dtype={packed.weights.dtype}, shape={packed.weights.shape}"
        )
    if packed.scales.dtype != np.float32 or packed.scales.shape != (packed.n_rows,):
        raise ValueError(
            f"Invalid PackedW8A8 scales: dtype={packed.scales.dtype}, shape={packed.scales.shape}"
        )
    if packed.b_stride != align_up(packed.k_logical, 128):
        raise ValueError(
            f"PackedW8A8 b_stride ({packed.b_stride}) != align_up(K={packed.k_logical}, 128)"
        )
    if packed.b_stride > packed.k_logical and np.any(packed.weights[:, packed.k_logical :] != 0):
        raise ValueError("Non-zero padding bytes found in PackedW8A8 tail [K..B_stride)")
    return packed.weights[:, : packed.k_logical].astype(np.float64) * packed.scales.astype(
        np.float64
    )[:, None]


# ---------------------------------------------------------------------------
# 2. PQA8 Progressive Long-K W4A8 (QServe two-level: s1 FP32, s2/z2 uint8, q_u4)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedPqa8:
    """Canonical QServe two-level progressive ``W4A8`` (``PQA8``) weight tensor.

    Level-1 maps each row ``n`` into protective ``[-119, 119]`` via FP32 ``s1[n]``.
    Level-2 stores per-group ``s2: uint8[N, padded_groups]`` and ``z2: uint8[N, padded_groups]``
    (in ``0..15``) with packed ``UINT4`` nibbles ``q_u4: uint8[N, S_elems // 2]``
    (low nibble = even ``k``, high nibble = odd ``k``, zero-padded ``[K..S_elems)``).
    Unpack ``(int(q_u4) - int(z2)) * int(s2)`` is guaranteed to stay within ``[-119, 119]``
    (and therefore never overflows ``int8_t`` ``[-127, 127]``).
    """

    q_u4: np.ndarray  # uint8 [N, S_elems // 2]
    s2: np.ndarray  # uint8 [N, S_elems // group_size]
    z2: np.ndarray  # uint8 [N, S_elems // group_size]
    s1: np.ndarray  # float32 [N]
    n_rows: int
    k_logical: int
    s_elems: int
    group_size: int
    num_groups: int
    padded_groups: int


def _level2_pqa8_search(w_s8_groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized integer min-max search yielding exact ``(q_u4, s2, z2)`` with unpack in ``[-119, 119]``."""
    # w_s8_groups: int32 [N, G, group_size], values strictly in [-119, 119]
    n_rows, num_groups, group_size = w_s8_groups.shape
    w_min = np.min(w_s8_groups, axis=-1)  # int32 [N, G]
    w_max = np.max(w_s8_groups, axis=-1)  # int32 [N, G]
    span = w_max - w_min

    # Minimum integer scale to cover [w_min, w_max] with q in [0, 15] and z2 in [0, 15]:
    # span <= 15*s2, max(0, w_max) <= 15*s2, max(0, -w_min) <= 15*s2.
    req_span = np.maximum(span, np.maximum(np.maximum(w_max, 0), np.maximum(-w_min, 0)))
    is_zero = req_span == 0
    s2_base = np.where(is_zero, 1, (req_span + 14) // 15)  # ceil(req_span / 15) in [1, 16]

    best_err = np.full((n_rows, num_groups), np.iinfo(np.int64).max, dtype=np.int64)
    best_s2 = np.ones((n_rows, num_groups), dtype=np.int32)
    best_z2 = np.zeros((n_rows, num_groups), dtype=np.int32)
    best_q = np.zeros((n_rows, num_groups, group_size), dtype=np.int32)

    # Search integer neighborhood around (s2_base, round(-w_min / s2)) plus s2=17 (7*17=119).
    s2_offsets = (-1, 0, 1, 2)
    z2_offsets = (-1, 0, 1)

    candidate_scales: list[np.ndarray] = [
        np.clip(s2_base + ds, 1, 17).astype(np.int32) for ds in s2_offsets
    ]
    candidate_scales.append(np.full((n_rows, num_groups), 17, dtype=np.int32))

    for s2_c in candidate_scales:
        # Exact legal q range ensuring (q - z2) * s2_c in [-119, 119]:
        # |q - z2| <= 119 // s2_c.
        max_step = PQA8_PROTECTIVE_MAX // s2_c  # int32 [N, G]
        z2_center = np.clip(np.rint((-w_min) / s2_c.astype(np.float64)).astype(np.int32), 0, 15)

        for dz in z2_offsets:
            z2_c = np.clip(z2_center + dz, 0, 15).astype(np.int32)
            q_lo = np.maximum(0, z2_c - max_step)[..., None]
            q_hi = np.minimum(15, z2_c + max_step)[..., None]

            s2_f = s2_c.astype(np.float64)[..., None]
            q_raw = np.rint(w_s8_groups.astype(np.float64) / s2_f).astype(np.int32) + z2_c[..., None]
            q_c = np.clip(q_raw, q_lo, q_hi)
            recon = (q_c - z2_c[..., None]) * s2_c[..., None]
            diff = w_s8_groups - recon
            err = np.sum(diff.astype(np.int64) * diff.astype(np.int64), axis=-1)

            improved = (~is_zero) & (err < best_err)
            if np.any(improved):
                best_err = np.where(improved, err, best_err)
                best_s2 = np.where(improved, s2_c, best_s2)
                best_z2 = np.where(improved, z2_c, best_z2)
                best_q = np.where(improved[..., None], q_c, best_q)

    # Zero groups map cleanly to s2=0, z2=0, q=0.
    best_s2 = np.where(is_zero, 0, best_s2)
    best_z2 = np.where(is_zero, 0, best_z2)
    best_q = np.where(is_zero[..., None], 0, best_q)
    return best_q.astype(np.uint8), best_s2.astype(np.uint8), best_z2.astype(np.uint8)


def pack_pqa8(weight_f32: np.ndarray, *, group_size: int = 128) -> PackedPqa8:
    """Pack 2D NT ``[N, K]`` weights to QServe two-level progressive ``PQA8`` (``W4A8``)."""
    arr = _validate_2d_finite(weight_f32, "pack_pqa8")
    n_rows, k_logical = arr.shape
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 requires group_size in (64, 128), got {group_size}")
    if k_logical % group_size != 0:
        raise ValueError(f"PQA8 requires K ({k_logical}) divisible by group_size ({group_size})")

    s_elems = align_up(k_logical, 256)
    num_groups = k_logical // group_size
    padded_groups = s_elems // group_size

    # Level-1: per-channel FP32 scale s1[N] mapping weights into [-119, 119].
    amax = np.max(np.abs(arr), axis=1)
    s1_f32 = np.where(amax > 0.0, amax / float(PQA8_PROTECTIVE_MAX), 0.0).astype(np.float32)
    s1_f64 = s1_f32.astype(np.float64)
    safe_s1 = np.where(s1_f64 > 0.0, s1_f64, 1.0)[:, None]
    w_s8 = np.where(
        s1_f64[:, None] > 0.0,
        np.clip(np.rint(arr / safe_s1), -PQA8_PROTECTIVE_MAX, PQA8_PROTECTIVE_MAX),
        0,
    ).astype(np.int32)

    # Level-2: per-group integer min-max search into UINT4 q_u4 + uint8 s2, z2.
    q_groups, s2_valid, z2_valid = _level2_pqa8_search(w_s8.reshape(n_rows, num_groups, group_size))

    padded_q = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_q[:, :k_logical] = q_groups.reshape(n_rows, k_logical)
    q_u4 = pack_nibbles_even_low(padded_q)

    s2_padded = np.zeros((n_rows, padded_groups), dtype=np.uint8)
    z2_padded = np.zeros((n_rows, padded_groups), dtype=np.uint8)
    s2_padded[:, :num_groups] = s2_valid
    z2_padded[:, :num_groups] = z2_valid

    return PackedPqa8(
        q_u4=q_u4,
        s2=s2_padded,
        z2=z2_padded,
        s1=s1_f32,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_groups=num_groups,
        padded_groups=padded_groups,
    )


def unpack_pqa8_int8(packed: PackedPqa8, *, include_padding: bool = False) -> np.ndarray:
    """Exact integer Level-2 unpack ``(int(q_u4) - int(z2)) * int(s2)`` verified in ``[-119, 119]``."""
    if packed.group_size not in (64, 128):
        raise ValueError(f"Invalid PQA8 group_size: {packed.group_size}")
    if packed.s_elems != align_up(packed.k_logical, 256):
        raise ValueError(
            f"PackedPqa8 s_elems ({packed.s_elems}) != align_up(K={packed.k_logical}, 256)"
        )
    if packed.q_u4.shape != (packed.n_rows, packed.s_elems // 2):
        raise ValueError(f"Invalid PackedPqa8 q_u4 shape {packed.q_u4.shape}")
    if packed.s2.shape != (packed.n_rows, packed.padded_groups) or packed.z2.shape != (
        packed.n_rows,
        packed.padded_groups,
    ):
        raise ValueError(f"Invalid PackedPqa8 s2/z2 shapes: {packed.s2.shape}, {packed.z2.shape}")
    if np.any(packed.z2 > 15):
        raise ValueError("PackedPqa8 z2 values must lie in [0, 15]")

    nibbles = unpack_nibbles_even_low(packed.q_u4)
    if packed.s_elems > packed.k_logical:
        if np.any(nibbles[:, packed.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in PackedPqa8 tail [K..S_elems)")
        if np.any(packed.s2[:, packed.num_groups :] != 0) or np.any(
            packed.z2[:, packed.num_groups :] != 0
        ):
            raise ValueError("Non-zero padding s2/z2 entries found in PackedPqa8 scale tail")

    q_blocks = nibbles.reshape(packed.n_rows, packed.padded_groups, packed.group_size).astype(
        np.int32
    )
    w_int = (q_blocks - packed.z2.astype(np.int32)[..., None]) * packed.s2.astype(np.int32)[
        ..., None
    ]
    if np.any(w_int < -127) or np.any(w_int > 127):
        raise ValueError(
            f"PQA8 integer unpack overflowed int8_t [-127, 127]: "
            f"min={int(w_int.min())}, max={int(w_int.max())}"
        )
    if np.any(w_int < -PQA8_PROTECTIVE_MAX) or np.any(w_int > PQA8_PROTECTIVE_MAX):
        raise ValueError(
            f"PQA8 integer unpack exceeded protective range [-119, 119]: "
            f"min={int(w_int.min())}, max={int(w_int.max())}"
        )
    flat = w_int.reshape(packed.n_rows, packed.s_elems).astype(np.int8)
    if include_padding:
        return flat
    return flat[:, : packed.k_logical].copy()


def dequantize_pqa8(packed: PackedPqa8) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedPqa8``."""
    w_int8 = unpack_pqa8_int8(packed, include_padding=False)
    return w_int8.astype(np.float64) * packed.s1.astype(np.float64)[:, None]


# ---------------------------------------------------------------------------
# 3. OCP MXFP4 (E2M1, g32, UE8M0, S_elems = align_up(K, 256), scale_stride = S_elems // 32)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedMxfp4:
    """Canonical Metal 4 NT ``[N, K]`` OCP MXFP4 tensor with coupled ``UE8M0`` scale stride."""

    packed: np.ndarray  # uint8 [N, S_elems // 2]
    scales: np.ndarray  # uint8 [N, S_elems // 32] (UE8M0)
    n_rows: int
    k_logical: int
    s_elems: int
    scale_stride: int


def pack_mxfp4(weight_f32: np.ndarray) -> PackedMxfp4:
    """Pack 2D NT ``[N, K]`` weights (``K % 32 == 0``) to canonical Metal 4 OCP MXFP4."""
    arr = _validate_2d_finite(weight_f32, "pack_mxfp4")
    n_rows, k_logical = arr.shape
    if k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K > 0 and K % 32 == 0, got K={k_logical}")

    s_elems = align_up(k_logical, 256)
    scale_stride = s_elems // 32

    padded = np.zeros((n_rows, s_elems), dtype=np.float64)
    padded[:, :k_logical] = arr

    blocks = padded.reshape(n_rows, scale_stride, 32)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = _compute_ue8m0_scales(amax, emax_elem=2)
    if s_elems > k_logical:
        scales[:, k_logical // 32 :] = np.uint8(0)

    scale_f64 = ue8m0_to_fp64(scales)[..., None]
    normalized = np.where(amax[..., None] > 0.0, blocks / scale_f64, 0.0)
    codes = quantize_fp4_e2m1(normalized).reshape(n_rows, s_elems)
    if s_elems > k_logical:
        codes[:, k_logical:] = np.uint8(0)

    return PackedMxfp4(
        packed=pack_nibbles_even_low(codes),
        scales=scales,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        scale_stride=scale_stride,
    )


def dequantize_mxfp4(packed: PackedMxfp4) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedMxfp4`` with coupled-stride and zero-tail validation."""
    p = np.asarray(packed.packed, dtype=np.uint8)
    s = np.asarray(packed.scales, dtype=np.uint8)
    if p.ndim != 2 or s.ndim != 2 or p.shape[0] != packed.n_rows or s.shape[0] != packed.n_rows:
        raise ValueError(f"Incompatible MXFP4 shapes: packed={p.shape}, scales={s.shape}")
    if packed.s_elems != align_up(packed.k_logical, 256):
        raise ValueError(
            f"MXFP4 s_elems ({packed.s_elems}) != align_up(K={packed.k_logical}, 256)"
        )
    if p.shape[1] != packed.s_elems // 2:
        raise ValueError(f"MXFP4 packed cols ({p.shape[1]}) != s_elems // 2 ({packed.s_elems // 2})")
    if s.shape[1] != packed.s_elems // 32 or packed.scale_stride != packed.s_elems // 32:
        raise ValueError(
            f"MXFP4 scale stride ({s.shape[1]}) must equal S_elems // 32 ({packed.s_elems // 32})"
        )

    codes = unpack_nibbles_even_low(p)
    if packed.s_elems > packed.k_logical:
        if np.any(codes[:, packed.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in MXFP4 tail [K..S_elems)")
        if np.any(s[:, packed.k_logical // 32 :] != 0):
            raise ValueError("Non-zero padding scale bytes found in MXFP4 scale tail")

    vals = dequantize_fp4_e2m1(codes).reshape(packed.n_rows, packed.scale_stride, 32)
    scale_f64 = ue8m0_to_fp64(s)[..., None]
    out = (vals * scale_f64).reshape(packed.n_rows, packed.s_elems)
    return out[:, : packed.k_logical].astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 4. Signed INT4 QA8 (q_s = q ^ 0x8, B' = B + 8*S, S_elems = align_up(K, 256))
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedQa8:
    """Canonical signed ``INT4`` affine ``QA8`` weight tensor (``w = S * q_s + B'``)."""

    packed: np.ndarray  # uint8 [N, S_elems // 2] (4-bit two's-complement nibbles)
    scales: np.ndarray  # float64 [N, S_elems // group_size]
    biases: np.ndarray  # float64 [N, S_elems // group_size] (B' = B + 8 * S)
    n_rows: int
    k_logical: int
    s_elems: int
    group_size: int
    num_groups: int
    padded_groups: int


def unsigned_to_signed_qa8(
    q_unsigned: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact algebraic conversion from unsigned affine ``w = S*q + B`` to signed ``QA8``."""
    q_u = np.asarray(q_unsigned, dtype=np.uint8)
    if np.any(q_u > 15):
        raise ValueError("q_unsigned values must lie in [0, 15]")
    s = np.asarray(scales, dtype=np.float64)
    b = np.asarray(biases, dtype=np.float64)
    q_signed_nibbles = (q_u ^ np.uint8(0x08)).astype(np.uint8)
    biases_shifted = b + 8.0 * s
    return q_signed_nibbles, s.copy(), biases_shifted


def pack_qa8_from_signed_nibbles(
    q_signed_nibbles: np.ndarray,
    scales: np.ndarray,
    biases_shifted: np.ndarray,
    *,
    group_size: int = 64,
) -> PackedQa8:
    """Pack signed 4-bit two's-complement nibbles ``[N, K]`` into canonical ``PackedQa8``."""
    q_nib = np.asarray(q_signed_nibbles, dtype=np.uint8)
    s = np.asarray(scales, dtype=np.float64)
    b = np.asarray(biases_shifted, dtype=np.float64)
    if q_nib.ndim != 2:
        raise ValueError(f"Expected 2D nibbles [N, K], got {q_nib.shape}")
    n_rows, k_logical = q_nib.shape
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported QA8 group_size: {group_size}")
    if k_logical <= 0 or k_logical % group_size != 0:
        raise ValueError(f"K ({k_logical}) must be a positive multiple of group_size ({group_size})")
    num_groups = k_logical // group_size
    if s.shape != (n_rows, num_groups) or b.shape != (n_rows, num_groups):
        raise ValueError(
            f"scales {s.shape} / biases {b.shape} must have shape {(n_rows, num_groups)}"
        )

    s_elems = align_up(k_logical, 256)
    padded_groups = s_elems // group_size

    padded_nib = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_nib[:, :k_logical] = q_nib & np.uint8(0x0F)

    padded_s = np.zeros((n_rows, padded_groups), dtype=np.float64)
    padded_b = np.zeros((n_rows, padded_groups), dtype=np.float64)
    padded_s[:, :num_groups] = s
    padded_b[:, :num_groups] = b

    return PackedQa8(
        packed=pack_nibbles_even_low(padded_nib),
        scales=padded_s,
        biases=padded_b,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_groups=num_groups,
        padded_groups=padded_groups,
    )


def split_qa8_g128_to_g64(packed: PackedQa8) -> PackedQa8:
    """Losslessly split a group-128 ``PackedQa8`` tensor into group-64 (exact 2x repeat)."""
    if packed.group_size != 128:
        raise ValueError(f"Expected group_size == 128 for split, got {packed.group_size}")
    return PackedQa8(
        packed=packed.packed.copy(),
        scales=np.repeat(packed.scales, 2, axis=1),
        biases=np.repeat(packed.biases, 2, axis=1),
        n_rows=packed.n_rows,
        k_logical=packed.k_logical,
        s_elems=packed.s_elems,
        group_size=64,
        num_groups=packed.num_groups * 2,
        padded_groups=packed.padded_groups * 2,
    )


def pack_qa8_signed(weight_f32: np.ndarray, *, group_size: int = 64) -> PackedQa8:
    """Quantize 2D NT ``[N, K]`` weights to signed ``INT4`` ``QA8`` (``q_s = q ^ 0x8, B' = B + 8*S``)."""
    arr = _validate_2d_finite(weight_f32, "pack_qa8_signed")
    n_rows, k_logical = arr.shape
    if group_size not in (32, 64, 128):
        raise ValueError(f"QA8 requires group_size in (32, 64, 128), got {group_size}")
    if k_logical % group_size != 0:
        raise ValueError(f"K ({k_logical}) must be a positive multiple of group_size ({group_size})")

    blocks = arr.reshape(n_rows, k_logical // group_size, group_size)
    w_min = np.min(blocks, axis=-1)
    w_max = np.max(blocks, axis=-1)
    span = w_max - w_min
    scales = np.where(span > 0.0, span / 15.0, 0.0)
    biases = w_min

    safe_s = np.where(scales[..., None] > 0.0, scales[..., None], 1.0)
    q_u = (
        np.where(
            scales[..., None] > 0.0,
            np.clip(np.rint((blocks - biases[..., None]) / safe_s), 0, 15),
            0,
        )
        .astype(np.uint8)
        .reshape(n_rows, k_logical)
    )

    q_signed_nibbles, s_out, b_shifted = unsigned_to_signed_qa8(q_u, scales, biases)
    return pack_qa8_from_signed_nibbles(q_signed_nibbles, s_out, b_shifted, group_size=group_size)


def dequantize_qa8_signed(packed: PackedQa8) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedQa8`` (``w = S * q_s + B'``)."""
    nibbles = unpack_nibbles_even_low(packed.packed)
    if packed.s_elems > packed.k_logical:
        if np.any(nibbles[:, packed.k_logical :] != 0):
            raise ValueError("Non-zero padding nibbles found in PackedQa8 tail [K..S_elems)")
        if np.any(packed.scales[:, packed.num_groups :] != 0.0) or np.any(
            packed.biases[:, packed.num_groups :] != 0.0
        ):
            raise ValueError("Non-zero padding scales/biases found in PackedQa8 tail")

    q_signed = nibbles.astype(np.int16)
    q_signed = np.where(q_signed >= 8, q_signed - 16, q_signed).astype(np.float64)
    blocks = q_signed.reshape(packed.n_rows, packed.padded_groups, packed.group_size)
    out = (blocks * packed.scales[..., None] + packed.biases[..., None]).reshape(
        packed.n_rows, packed.s_elems
    )
    return out[:, : packed.k_logical].astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 5. Block-wise INT8 (lossless container for MLX 8-bit, GGUF Q8_0, GGUF Q5_K)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PackedBlockInt8:
    """Canonical block-wise signed ``INT8`` container (``w = S * q_s8 + B'``, ``B_stride = align_up(K, 128)``)."""

    weights: np.ndarray  # int8 [N, B_stride]
    scales: np.ndarray  # float64 [N, padded_groups]
    biases: np.ndarray | None  # float64 [N, padded_groups] or None (symmetric)
    n_rows: int
    k_logical: int
    b_stride: int
    group_size: int
    num_groups: int
    padded_groups: int


def pack_block_int8(
    q_s8: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray | None = None,
    *,
    group_size: int = 32,
) -> PackedBlockInt8:
    """Pack block-wise signed ``int8`` weights ``[N, K]`` with 128 B padded row stride."""
    q = np.asarray(q_s8, dtype=np.int8)
    s = np.asarray(scales, dtype=np.float64)
    if q.ndim != 2:
        raise ValueError(f"Expected 2D int8 weights [N, K], got {q.shape}")
    n_rows, k_logical = q.shape
    if group_size not in (32, 64, 128):
        raise ValueError(f"Unsupported block INT8 group_size: {group_size}")
    if k_logical <= 0 or k_logical % group_size != 0:
        raise ValueError(f"K ({k_logical}) must be a positive multiple of group_size ({group_size})")
    num_groups = k_logical // group_size
    if s.shape != (n_rows, num_groups):
        raise ValueError(f"scales shape {s.shape} != {(n_rows, num_groups)}")

    b_stride = align_up(k_logical, 128)
    padded_groups = b_stride // group_size

    w_pad = np.zeros((n_rows, b_stride), dtype=np.int8)
    w_pad[:, :k_logical] = q
    s_pad = np.zeros((n_rows, padded_groups), dtype=np.float64)
    s_pad[:, :num_groups] = s

    b_pad: np.ndarray | None = None
    if biases is not None:
        b = np.asarray(biases, dtype=np.float64)
        if b.shape != (n_rows, num_groups):
            raise ValueError(f"biases shape {b.shape} != {(n_rows, num_groups)}")
        b_pad = np.zeros((n_rows, padded_groups), dtype=np.float64)
        b_pad[:, :num_groups] = b

    return PackedBlockInt8(
        weights=w_pad,
        scales=s_pad,
        biases=b_pad,
        n_rows=n_rows,
        k_logical=k_logical,
        b_stride=b_stride,
        group_size=group_size,
        num_groups=num_groups,
        padded_groups=padded_groups,
    )


def dequantize_block_int8(packed: PackedBlockInt8) -> np.ndarray:
    """Exact FP64 dequantization of ``PackedBlockInt8``."""
    if packed.b_stride > packed.k_logical and np.any(packed.weights[:, packed.k_logical :] != 0):
        raise ValueError("Non-zero padding bytes found in PackedBlockInt8 tail [K..B_stride)")
    blocks = packed.weights.reshape(packed.n_rows, packed.padded_groups, packed.group_size).astype(
        np.float64
    )
    out = blocks * packed.scales[..., None]
    if packed.biases is not None:
        out = out + packed.biases[..., None]
    return out.reshape(packed.n_rows, packed.b_stride)[:, : packed.k_logical].astype(
        np.float64, copy=False
    )


__all__ = [
    "FP4_E2M1_LUT",
    "PQA8_PROTECTIVE_MAX",
    "PackedBlockInt8",
    "PackedMxfp4",
    "PackedPqa8",
    "PackedQa8",
    "PackedW8A8",
    "bf16_u16_to_f32",
    "dequantize_block_int8",
    "dequantize_fp4_e2m1",
    "dequantize_mxfp4",
    "dequantize_pqa8",
    "dequantize_qa8_signed",
    "dequantize_w8a8_int8",
    "f32_to_bf16_u16",
    "pack_block_int8",
    "pack_mxfp4",
    "pack_nibbles_even_low",
    "pack_pqa8",
    "pack_qa8_from_signed_nibbles",
    "pack_qa8_signed",
    "pack_w8a8_int8",
    "quantize_fp4_e2m1",
    "split_qa8_g128_to_g64",
    "ue8m0_to_fp64",
    "unpack_nibbles_even_low",
    "unpack_pqa8_int8",
    "unsigned_to_signed_qa8",
]
