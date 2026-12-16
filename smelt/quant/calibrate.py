"""Model-independent post-training quantization & calibration engine for ``smelt quantize``.

Implements Apple10 Metal 4 calibration primitives (pure NumPy, zero MLX/CUDA/alloys deps):
1. Exact offline orthogonal Walsh-Hadamard & block-Hadamard rotations
   (``hadamard_matrix``, ``fwht_rows``, ``apply_residual_rotation``) with RMSNorm
   absorption and zero runtime FWHT overhead.
2. Offline per-channel ``SmoothQuant`` (``compute_smoothquant_scales``,
   ``apply_smooth_pair``) migrating post-SiLU / attention activation outliers into weights.
3. Zero-overhead ``MagR`` proximal ``l_inf`` weight outlier shrinkage (``magr_preprocess``).
4. Calibrated OCP ``MXFP4`` (``quantize_mxfp4_midmax``, ``quantize_mxfp4_oas``,
   ``quantize_mxfp4_gptaq``) with Cholesky block-GPTQ/GPTAQ error compensation and
   ``OAS``/``Midmax`` ``UE8M0`` scale selection.
   **CRITICAL ANTI-PATTERN GUARD:** Never apply ``4/6`` scaling to ``UE8M0`` ``MXFP4``
   weights (``4/6`` is reserved strictly for block-16 ``E4M3`` ``4o6kv`` KV cache).
5. Calibrated ``PQA8`` long-K ``W4A8`` (``quantize_pqa8_calibrated``) with Hessian-weighted
   ``s1`` clipping search, optimal ``(s2, z2)`` search, and optional GPTQ column compensation
   strictly preserving ``int8_t((int(q_u4) - int(z2)) * int(s2)) in [-119, 119]``.
6. Named presets (``superalloy-w4a8``, ``superalloy-mxfp4``, ``superalloy-int8``) and
   forward-KL sensitive-layer promotion selector (``select_sensitive_layers_by_kl``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from smelt.preparation.core_storage import align_up
from smelt.preparation.loaders.quant_pack import (
    FP4_E2M1_LUT,
    PQA8_PROTECTIVE_MAX,
    PackedMxfp4,
    PackedPqa8,
    pack_nibbles_even_low,
    quantize_fp4_e2m1,
)

# ---------------------------------------------------------------------------
# 1. Exact Offline Orthogonal Walsh-Hadamard / Block-Hadamard Rotation
# ---------------------------------------------------------------------------


def largest_pow2_divisor(dim: int) -> int:
    """Return the largest power of two dividing positive integer ``dim``."""
    if dim <= 0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    return dim & -dim


def _resolve_hadamard_block_size(dim: int, block_size: int | None) -> int:
    if dim <= 0:
        raise ValueError(f"Dimension must be positive, got {dim}")
    if block_size is None:
        return largest_pow2_divisor(dim)
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    if dim % block_size != 0:
        raise ValueError(f"dim ({dim}) must be divisible by block_size ({block_size})")
    return block_size


def _sylvester_hadamard(order: int, *, normalize: bool = True) -> np.ndarray:
    """Construct exact FP64 Sylvester Walsh-Hadamard matrix of power-of-2 ``order``."""
    h = np.array([[1.0]], dtype=np.float64)
    size = 1
    while size < order:
        top = np.concatenate((h, h), axis=1)
        bot = np.concatenate((h, -h), axis=1)
        h = np.concatenate((top, bot), axis=0)
        size *= 2
    if normalize and order > 1:
        h /= math.sqrt(float(order))
    return h


def hadamard_matrix(
    dim: int,
    *,
    block_size: int | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Build exact FP64 normalized Sylvester Walsh-Hadamard (or block-orthogonal ``I_k x H_b``).

    For power-of-2 ``dim`` (e.g. ``2048``, ``4096``), builds the full normalized
    Walsh-Hadamard matrix ``Q = H_dim / sqrt(dim)``. For non-power-of-2 ``dim``
    (e.g. ``2560 = 5 x 512``, ``6144 = 3 x 2048``, ``9728 = 19 x 512``), builds
    the exact block-orthogonal matrix ``I_k (x) H_b`` where ``b = dim & -dim``
    (or explicit ``block_size``). Guarantees ``Q.T @ Q == I`` in FP64.
    """
    b = _resolve_hadamard_block_size(dim, block_size)
    hb = _sylvester_hadamard(b, normalize=normalize)
    if b == dim:
        return hb
    num_blocks = dim // b
    return np.kron(np.eye(num_blocks, dtype=np.float64), hb)


def fwht_rows(
    x: np.ndarray,
    *,
    block_size: int | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Fast O(D log b) FP64 Walsh-Hadamard / block-Hadamard transform along the last axis.

    Matches ``x @ hadamard_matrix(D, block_size=block_size, normalize=normalize).T``
    exactly without materializing the ``[D, D]`` matrix.
    """
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] <= 0:
        raise ValueError(f"fwht_rows requires at least 1D non-empty array, got shape {arr.shape}")
    dim = arr.shape[-1]
    b = _resolve_hadamard_block_size(dim, block_size)
    if b == 1:
        return arr.copy()

    orig_shape = arr.shape
    num_blocks = dim // b
    y = arr.reshape(-1, num_blocks, b).copy()
    h = 1
    while h < b:
        y_view = y.reshape(-1, num_blocks, b // (2 * h), 2, h)
        a = y_view[..., 0, :].copy()
        c = y_view[..., 1, :]
        y_view[..., 0, :] = a + c
        y_view[..., 1, :] = a - c
        h *= 2
    y = y.reshape(orig_shape)
    if normalize:
        y /= math.sqrt(float(b))
    return y


def _validate_orthogonal_matrix(rotation: np.ndarray, dim: int) -> np.ndarray:
    q = np.asarray(rotation, dtype=np.float64)
    if q.shape != (dim, dim):
        raise ValueError(f"Expected rotation matrix of shape {(dim, dim)}, got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("Rotation matrix contains non-finite values")
    err = float(np.max(np.abs(q.T @ q - np.eye(dim, dtype=np.float64))))
    if err > 1e-6:
        raise ValueError(f"Rotation matrix is not orthogonal (max |Q^T Q - I| = {err:.3e})")
    return q


def _rotate_right(mat: np.ndarray, q: np.ndarray | None, block_size: int | None) -> np.ndarray:
    """Compute ``W @ Q.T`` (for matrices consuming residual stream ``h' = h Q^T``)."""
    w = np.asarray(mat, dtype=np.float64)
    if q is None:
        return fwht_rows(w, block_size=block_size, normalize=True)
    return w @ q.T


def _rotate_left(mat: np.ndarray, q: np.ndarray | None, block_size: int | None) -> np.ndarray:
    """Compute ``Q @ W`` (for matrices writing into residual stream ``h' = h Q^T``)."""
    w = np.asarray(mat, dtype=np.float64)
    if q is None:
        return fwht_rows(w.T, block_size=block_size, normalize=True).T
    return q @ w


def _rotate_vec(vec: np.ndarray, q: np.ndarray | None, block_size: int | None) -> np.ndarray:
    """Compute ``b @ Q.T`` (for 1D residual-stream biases)."""
    b = np.asarray(vec, dtype=np.float64)
    if q is None:
        return fwht_rows(b, block_size=block_size, normalize=True)
    return b @ q.T


def _absorb_norm(weight: np.ndarray, gamma: np.ndarray | None) -> np.ndarray:
    w = np.asarray(weight, dtype=np.float64)
    if gamma is None:
        return w
    g = np.asarray(gamma, dtype=np.float64)
    if g.ndim != 1 or w.shape[1] != g.shape[0]:
        raise ValueError(f"RMSNorm gamma shape {g.shape} incompatible with weight shape {w.shape}")
    return w * g[None, :]


def _infer_hidden_dim_structured(weights: Mapping[str, Any]) -> int:
    if "embed_tokens" in weights and weights["embed_tokens"] is not None:
        return int(np.asarray(weights["embed_tokens"]).shape[-1])
    if "final_norm" in weights and weights["final_norm"] is not None:
        return int(np.asarray(weights["final_norm"]).shape[-1])
    layers = weights.get("layers", ())
    if layers:
        layer0 = layers[0]
        for key in ("input_layernorm", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"):
            if key in layer0 and layer0[key] is not None:
                return int(np.asarray(layer0[key]).shape[-1])
        for key in ("o_proj", "down_proj"):
            if key in layer0 and layer0[key] is not None:
                return int(np.asarray(layer0[key]).shape[0])
    raise ValueError("Unable to infer hidden dimension from structured weights dict")


_FLAT_LAYER_RE = re.compile(r"^(.*layers\.(\d+)\.)(.+)$")


def apply_residual_rotation(
    weights: Mapping[str, Any],
    *,
    rotation: np.ndarray | None = None,
    block_size: int | None = None,
    tie_word_embeddings: bool | None = None,
) -> dict[str, Any]:
    """Apply offline residual-stream orthogonal rotation ``h' = h Q^T`` with zero runtime FWHT.

    Absorbs ``RMSNorm`` gains (``input_layernorm``, ``post_attention_layernorm``,
    ``final_norm``) into their immediately downstream linear projections
    (``W_eff = W * gamma``), replaces those norm gains with ones, right-rotates
    residual-consuming matrices (``embed_tokens``, ``q/k/v_proj``, ``gate/up_proj``,
    ``lm_head``) via ``W @ Q.T``, and left-rotates residual-writing matrices
    (``o_proj``, ``down_proj``) via ``Q @ W`` (and biases via ``b @ Q.T``).

    Preserves tied embeddings mathematically: if ``lm_head`` is tied to
    ``embed_tokens`` and ``final_norm`` is non-unit, ``lm_head`` is materialized as
    ``(embed_tokens * final_norm) @ Q.T`` while ``embed_tokens`` becomes
    ``embed_tokens @ Q.T`` and ``final_norm`` becomes ones (so logits match FP64
    exactly with zero runtime un-rotation). When ``final_norm`` is unit or omitted,
    ``lm_head`` remains identical to ``embed_tokens``.

    Accepts either:
    - Structured dict: ``{"embed_tokens", "layers": [{...}], "final_norm", "lm_head"}``, or
    - Flat HF-style state dict: ``{"model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", ...}``.
    """
    if "layers" in weights and isinstance(weights["layers"], (list, tuple)):
        return _apply_residual_rotation_structured(
            weights,
            rotation=rotation,
            block_size=block_size,
            tie_word_embeddings=tie_word_embeddings,
        )
    return _apply_residual_rotation_flat(
        weights,
        rotation=rotation,
        block_size=block_size,
        tie_word_embeddings=tie_word_embeddings,
    )


def _apply_residual_rotation_structured(
    weights: Mapping[str, Any],
    *,
    rotation: np.ndarray | None,
    block_size: int | None,
    tie_word_embeddings: bool | None,
) -> dict[str, Any]:
    hidden = _infer_hidden_dim_structured(weights)
    q = _validate_orthogonal_matrix(rotation, hidden) if rotation is not None else None
    if q is None:
        _resolve_hadamard_block_size(hidden, block_size)

    out: dict[str, Any] = {}
    embed_orig = (
        np.asarray(weights["embed_tokens"], dtype=np.float64)
        if weights.get("embed_tokens") is not None
        else None
    )
    if embed_orig is not None:
        out["embed_tokens"] = _rotate_right(embed_orig, q, block_size)

    rot_layers: list[dict[str, Any]] = []
    for layer in weights["layers"]:
        new_layer = dict(layer)
        gamma_in = (
            np.asarray(layer["input_layernorm"], dtype=np.float64)
            if layer.get("input_layernorm") is not None
            else None
        )
        for proj in ("q_proj", "k_proj", "v_proj", "qkv_proj"):
            if layer.get(proj) is not None:
                new_layer[proj] = _rotate_right(
                    _absorb_norm(layer[proj], gamma_in), q, block_size
                )
        if gamma_in is not None:
            new_layer["input_layernorm"] = np.ones_like(gamma_in, dtype=np.float64)

        if layer.get("o_proj") is not None:
            new_layer["o_proj"] = _rotate_left(layer["o_proj"], q, block_size)
        if layer.get("o_proj_bias") is not None:
            new_layer["o_proj_bias"] = _rotate_vec(layer["o_proj_bias"], q, block_size)

        gamma_mlp = (
            np.asarray(layer["post_attention_layernorm"], dtype=np.float64)
            if layer.get("post_attention_layernorm") is not None
            else None
        )
        for proj in ("gate_proj", "up_proj", "gate_up_proj"):
            if layer.get(proj) is not None:
                new_layer[proj] = _rotate_right(
                    _absorb_norm(layer[proj], gamma_mlp), q, block_size
                )
        if gamma_mlp is not None:
            new_layer["post_attention_layernorm"] = np.ones_like(gamma_mlp, dtype=np.float64)

        if layer.get("down_proj") is not None:
            new_layer["down_proj"] = _rotate_left(layer["down_proj"], q, block_size)
        if layer.get("down_proj_bias") is not None:
            new_layer["down_proj_bias"] = _rotate_vec(layer["down_proj_bias"], q, block_size)

        rot_layers.append(new_layer)
    out["layers"] = rot_layers

    final_norm = (
        np.asarray(weights["final_norm"], dtype=np.float64)
        if weights.get("final_norm") is not None
        else None
    )
    lm_head_in = weights.get("lm_head")
    tied = tie_word_embeddings
    if tied is None:
        tied = (lm_head_in is None and embed_orig is not None) or (
            lm_head_in is not None
            and embed_orig is not None
            and (
                lm_head_in is weights.get("embed_tokens")
                or np.array_equal(np.asarray(lm_head_in), embed_orig)
            )
        )

    if lm_head_in is not None:
        lm_base = np.asarray(lm_head_in, dtype=np.float64)
    elif tied and embed_orig is not None:
        lm_base = embed_orig
    else:
        lm_base = None

    if lm_base is not None:
        if final_norm is not None and not np.allclose(final_norm, 1.0, atol=0.0, rtol=0.0):
            out["lm_head"] = _rotate_right(_absorb_norm(lm_base, final_norm), q, block_size)
            out["final_norm"] = np.ones_like(final_norm, dtype=np.float64)
        else:
            out["lm_head"] = (
                out["embed_tokens"].copy()
                if (tied and "embed_tokens" in out)
                else _rotate_right(lm_base, q, block_size)
            )
            if final_norm is not None:
                out["final_norm"] = np.ones_like(final_norm, dtype=np.float64)
    elif final_norm is not None:
        out["final_norm"] = np.ones_like(final_norm, dtype=np.float64)

    for k, v in weights.items():
        if k not in out and k not in ("embed_tokens", "layers", "final_norm", "lm_head"):
            out[k] = v
    return out


def _apply_residual_rotation_flat(
    weights: Mapping[str, Any],
    *,
    rotation: np.ndarray | None,
    block_size: int | None,
    tie_word_embeddings: bool | None,
) -> dict[str, Any]:
    out: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64).copy() for k, v in weights.items()
    }

    embed_key = next((k for k in out if k.endswith("embed_tokens.weight")), None)
    final_norm_key = next(
        (
            k
            for k in out
            if k in ("model.norm.weight", "norm.weight", "final_norm.weight", "final_norm")
        ),
        None,
    )
    lm_head_key = next((k for k in out if k in ("lm_head.weight", "lm_head")), None)

    hidden: int | None = None
    if embed_key is not None:
        hidden = int(out[embed_key].shape[-1])
    elif final_norm_key is not None:
        hidden = int(out[final_norm_key].shape[-1])
    else:
        for k, v in out.items():
            if k.endswith("input_layernorm.weight"):
                hidden = int(v.shape[-1])
                break
    if hidden is None:
        raise ValueError("Unable to infer hidden dimension from flat state dict")

    q = _validate_orthogonal_matrix(rotation, hidden) if rotation is not None else None
    if q is None:
        _resolve_hadamard_block_size(hidden, block_size)

    embed_orig = out[embed_key].copy() if embed_key is not None else None
    if embed_key is not None:
        out[embed_key] = _rotate_right(out[embed_key], q, block_size)

    # Group per-layer keys
    layer_prefixes: dict[str, set[str]] = {}
    for k in out:
        m = _FLAT_LAYER_RE.match(k)
        if m:
            layer_prefixes.setdefault(m.group(1), set()).add(m.group(3))

    for prefix, suffixes in layer_prefixes.items():
        gamma_in = out.get(f"{prefix}input_layernorm.weight")
        for sfx in (
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.qkv_proj.weight",
        ):
            if sfx in suffixes:
                key = f"{prefix}{sfx}"
                out[key] = _rotate_right(_absorb_norm(out[key], gamma_in), q, block_size)
        if gamma_in is not None:
            out[f"{prefix}input_layernorm.weight"] = np.ones_like(gamma_in, dtype=np.float64)

        if "self_attn.o_proj.weight" in suffixes:
            key = f"{prefix}self_attn.o_proj.weight"
            out[key] = _rotate_left(out[key], q, block_size)
        if "self_attn.o_proj.bias" in suffixes:
            key = f"{prefix}self_attn.o_proj.bias"
            out[key] = _rotate_vec(out[key], q, block_size)

        gamma_mlp = out.get(f"{prefix}post_attention_layernorm.weight")
        for sfx in (
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.gate_up_proj.weight",
        ):
            if sfx in suffixes:
                key = f"{prefix}{sfx}"
                out[key] = _rotate_right(_absorb_norm(out[key], gamma_mlp), q, block_size)
        if gamma_mlp is not None:
            out[f"{prefix}post_attention_layernorm.weight"] = np.ones_like(
                gamma_mlp, dtype=np.float64
            )

        if "mlp.down_proj.weight" in suffixes:
            key = f"{prefix}mlp.down_proj.weight"
            out[key] = _rotate_left(out[key], q, block_size)
        if "mlp.down_proj.bias" in suffixes:
            key = f"{prefix}mlp.down_proj.bias"
            out[key] = _rotate_vec(out[key], q, block_size)

    final_norm = out[final_norm_key] if final_norm_key is not None else None
    tied = tie_word_embeddings
    if tied is None:
        tied = (lm_head_key is None and embed_orig is not None) or (
            lm_head_key is not None
            and embed_orig is not None
            and np.array_equal(out[lm_head_key], embed_orig)
        )

    if lm_head_key is not None:
        out[lm_head_key] = _rotate_right(_absorb_norm(out[lm_head_key], final_norm), q, block_size)
        if final_norm_key is not None:
            out[final_norm_key] = np.ones_like(final_norm, dtype=np.float64)
    elif tied and embed_orig is not None:
        if final_norm is not None and not np.allclose(final_norm, 1.0, atol=0.0, rtol=0.0):
            out["lm_head.weight"] = _rotate_right(
                _absorb_norm(embed_orig, final_norm), q, block_size
            )
            out[final_norm_key] = np.ones_like(final_norm, dtype=np.float64)
        elif final_norm_key is not None:
            out[final_norm_key] = np.ones_like(final_norm, dtype=np.float64)

    return out


# ---------------------------------------------------------------------------
# 2. Offline Per-Channel SmoothQuant
# ---------------------------------------------------------------------------


def compute_smoothquant_scales(
    act_absmax: np.ndarray,
    w_absmax: np.ndarray,
    *,
    alpha: float = 0.5,
    min_scale: float = 1e-4,
    max_scale: float = 1e4,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute per-channel SmoothQuant migration scales ``s_j = act_j^alpha / w_j^(1 - alpha)``.

    Clamps non-degenerate channels to ``[min_scale, max_scale]`` and sets zero-activity
    or zero-weight channels safely to ``1.0``.
    """
    act = np.asarray(act_absmax, dtype=np.float64)
    w = np.asarray(w_absmax, dtype=np.float64)
    if act.ndim != 1 or w.ndim != 1 or act.shape != w.shape or act.size == 0:
        raise ValueError(
            f"compute_smoothquant_scales expects matching non-empty 1D arrays, "
            f"got act={act.shape}, w={w.shape}"
        )
    if not (np.all(np.isfinite(act)) and np.all(np.isfinite(w))):
        raise ValueError("compute_smoothquant_scales encountered non-finite values")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must lie in [0.0, 1.0], got {alpha}")
    if min_scale <= 0.0 or max_scale < min_scale:
        raise ValueError(f"Invalid scale clamp bounds: [{min_scale}, {max_scale}]")

    act_mag = np.abs(act)
    w_mag = np.abs(w)
    zero_channel = (act_mag <= 0.0) | (w_mag <= 0.0)

    act_safe = np.maximum(act_mag, eps)
    w_safe = np.maximum(w_mag, eps)
    raw = (act_safe**alpha) / (w_safe ** (1.0 - alpha))
    return np.where(zero_channel, 1.0, np.clip(raw, min_scale, max_scale)).astype(np.float64)


def apply_smooth_pair(
    upstream_weight: np.ndarray,
    downstream_weight: np.ndarray | Sequence[np.ndarray],
    scales: np.ndarray,
    *,
    upstream_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, Any] | tuple[np.ndarray, Any, np.ndarray]:
    """Migrate activation channel scales ``s`` from upstream output into downstream input.

    Computes ``W_up' = W_up / s`` (for 1D RMSNorm gain or 2D ``[K, K_in]`` projection)
    and ``W_down' = W_down * s`` (for 2D ``[N_out, K]`` projection or sequence of
    projections sharing the same smoothed input channels).

    Exact mathematical identity for:
    - SwiGLU ``down_proj(silu(gate) * up_proj(x))`` (since ``up_proj`` is linear),
    - ``v_proj -> o_proj`` (when head layout matches),
    - ``norm -> {q, k, v}_proj`` or ``norm -> {gate, up}_proj``.
    """
    s = np.asarray(scales, dtype=np.float64)
    if s.ndim != 1 or s.size == 0 or not np.all(np.isfinite(s)) or np.any(s <= 0.0):
        raise ValueError("SmoothQuant scales must be a non-empty 1D strictly positive finite array")
    k_dim = s.shape[0]

    up = np.asarray(upstream_weight, dtype=np.float64)
    if up.ndim == 1:
        if up.shape[0] != k_dim:
            raise ValueError(f"1D upstream_weight len {up.shape[0]} != scales len {k_dim}")
        up_smooth = up / s
    elif up.ndim == 2:
        if up.shape[0] != k_dim:
            raise ValueError(f"2D upstream_weight rows {up.shape[0]} != scales len {k_dim}")
        up_smooth = up / s[:, None]
    else:
        raise ValueError(f"upstream_weight must be 1D or 2D, got shape {up.shape}")

    if isinstance(downstream_weight, np.ndarray):
        down = np.asarray(downstream_weight, dtype=np.float64)
        if down.ndim != 2 or down.shape[1] != k_dim:
            raise ValueError(f"downstream_weight shape {down.shape} incompatible with K={k_dim}")
        down_smooth: Any = down * s[None, :]
    else:
        scaled_list: list[np.ndarray] = []
        for mat in downstream_weight:
            down = np.asarray(mat, dtype=np.float64)
            if down.ndim != 2 or down.shape[1] != k_dim:
                raise ValueError(f"downstream_weight shape {down.shape} incompatible with K={k_dim}")
            scaled_list.append(down * s[None, :])
        down_smooth = tuple(scaled_list)

    if upstream_bias is not None:
        b = np.asarray(upstream_bias, dtype=np.float64)
        if b.ndim != 1 or b.shape[0] != k_dim:
            raise ValueError(f"upstream_bias shape {b.shape} != ({k_dim},)")
        return up_smooth, down_smooth, b / s
    return up_smooth, down_smooth


# ---------------------------------------------------------------------------
# 3. Zero-Overhead MagR Weight Outlier Shrinkage
# ---------------------------------------------------------------------------


def _prox_linf_rows(z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Exact vectorized proximal operator ``prox_{tau ||.||_inf}(z)`` via Moreau decomposition.

    Clips extreme coordinates per row so ``sum_j max(|z_j| - theta, 0) = tau``,
    strictly shrinking row ``l_inf`` magnitude while leaving sub-threshold weights untouched.
    """
    n_rows, k_cols = z.shape
    abs_z = np.abs(z)
    l1 = np.sum(abs_z, axis=1)
    u = np.sort(abs_z, axis=1)[:, ::-1]
    cssv = np.cumsum(u, axis=1) - tau[:, None]
    ind = np.arange(1, k_cols + 1, dtype=np.float64)[None, :]
    cond = (u - cssv / ind) > 0.0
    rho = np.sum(cond, axis=1)
    rho_safe = np.maximum(rho, 1)
    theta = cssv[np.arange(n_rows), rho_safe - 1] / rho_safe.astype(np.float64)
    theta = np.where((tau <= 0.0), np.inf, np.where(l1 <= tau, 0.0, np.maximum(theta, 0.0)))
    return np.clip(z, -theta[:, None], theta[:, None])


def _estimate_spectral_norm(hessian: np.ndarray, *, power_iters: int = 20) -> float:
    """Deterministic power-iteration estimate of ``lambda_max(H)`` for symmetric PSD ``H``."""
    k = hessian.shape[0]
    v = np.full(k, 1.0 / math.sqrt(float(k)), dtype=np.float64)
    lam_max = 0.0
    for _ in range(power_iters):
        hv = hessian @ v
        norm = float(np.linalg.norm(hv))
        if norm <= 1e-15:
            return 0.0
        v = hv / norm
        lam_max = float(v @ (hessian @ v))
    return max(lam_max, 0.0)


def magr_preprocess(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    lam: float = 0.01,
    iters: int = 20,
    step_scale: float = 0.9,
) -> np.ndarray:
    """Zero-overhead ``MagR`` weight outlier shrinkage minimizing ``0.5||(W - W_hat)X||_F^2 + lam||W_hat||_inf``.

    Accepts either full activation Hessian ``H = X^T X / n`` (``[K, K]``) or diagonal
    Hessian ``diag(H)`` (``[K]``). Uses vectorized proximal gradient descent with exact
    row-wise ``l_inf`` proximal clipping.
    """
    w = np.asarray(weight, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] <= 0 or w.shape[1] <= 0 or not np.all(np.isfinite(w)):
        raise ValueError(f"magr_preprocess requires finite 2D [N, K] weight, got shape {w.shape}")
    if lam < 0.0 or not math.isfinite(lam):
        raise ValueError(f"lam must be finite and >= 0, got {lam}")
    if iters < 0:
        raise ValueError(f"iters must be >= 0, got {iters}")
    if lam == 0.0 or iters == 0:
        return w.copy()

    n_rows, k_cols = w.shape
    h_arr = np.asarray(hessian, dtype=np.float64)
    if not np.all(np.isfinite(h_arr)):
        raise ValueError("magr_preprocess encountered non-finite Hessian")

    if h_arr.ndim == 1:
        if h_arr.shape != (k_cols,):
            raise ValueError(f"1D Hessian shape {h_arr.shape} != ({k_cols},)")
        h_diag = np.maximum(h_arr, 0.0)
        mean_diag = float(np.mean(h_diag))
        h_unit = h_diag / mean_diag if mean_diag > 0.0 else h_diag
        lip = max(float(np.max(h_unit)), 1e-12)
        eta = step_scale / lip
        tau = np.full(n_rows, eta * lam, dtype=np.float64)
        w_hat = w.copy()
        y_acc = w.copy()
        t_acc = 1.0
        for _ in range(iters):
            grad = (y_acc - w) * h_unit[None, :]
            w_next = _prox_linf_rows(y_acc - eta * grad, tau)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_acc * t_acc))
            y_acc = w_next + ((t_acc - 1.0) / t_next) * (w_next - w_hat)
            w_hat, t_acc = w_next, t_next
        return w_hat

    if h_arr.ndim == 2:
        if h_arr.shape != (k_cols, k_cols):
            raise ValueError(f"2D Hessian shape {h_arr.shape} != {(k_cols, k_cols)}")
        h_sym = 0.5 * (h_arr + h_arr.T)
        mean_diag = float(np.mean(np.maximum(np.diag(h_sym), 0.0)))
        h_unit = h_sym / mean_diag if mean_diag > 0.0 else h_sym
        lip = max(_estimate_spectral_norm(h_unit), 1e-12)
        eta = step_scale / lip
        tau = np.full(n_rows, eta * lam, dtype=np.float64)
        w_hat = w.copy()
        y_acc = w.copy()
        t_acc = 1.0
        for _ in range(iters):
            grad = (y_acc - w) @ h_unit
            w_next = _prox_linf_rows(y_acc - eta * grad, tau)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_acc * t_acc))
            y_acc = w_next + ((t_acc - 1.0) / t_next) * (w_next - w_hat)
            w_hat, t_acc = w_next, t_next
        return w_hat

    raise ValueError(f"Hessian must be 1D [K] or 2D [K, K], got shape {h_arr.shape}")


# ---------------------------------------------------------------------------
# 4. Shared Cholesky Hessian Inverse Helper (GPTQ / GPTAQ / PQA8)
# ---------------------------------------------------------------------------


def _compute_gptq_cholesky_upper(
    hessian: np.ndarray,
    *,
    damp_percent: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute dead-column mask, damped ``H_inv``, and upper Cholesky ``U`` (``U.T @ U = H_inv``)."""
    h_raw = np.asarray(hessian, dtype=np.float64)
    if h_raw.ndim != 2 or h_raw.shape[0] != h_raw.shape[1] or h_raw.shape[0] <= 0:
        raise ValueError(f"Expected square non-empty 2D Hessian [K, K], got {h_raw.shape}")
    if not np.all(np.isfinite(h_raw)):
        raise ValueError("Hessian contains non-finite values")

    k = h_raw.shape[0]
    h = 0.5 * (h_raw + h_raw.T)
    diag = np.diag(h).copy()
    dead = diag <= 0.0
    if np.any(dead):
        h[dead, :] = 0.0
        h[:, dead] = 0.0
        h[dead, dead] = 1.0
        diag = np.diag(h).copy()

    mean_diag = float(np.mean(diag))
    base_scale = mean_diag if mean_diag > 0.0 else 1.0
    idx = np.arange(k)

    last_exc: Exception | None = None
    for mult in (1.0, 5.0, 20.0, 100.0):
        damp = max(damp_percent * mult * base_scale, 1e-8)
        h_d = h.copy()
        h_d[idx, idx] += damp
        try:
            # Verify SPD via Cholesky, then compute inverse & upper Cholesky U (U.T @ U = H_inv).
            h_inv = np.linalg.inv(h_d)
            h_inv = 0.5 * (h_inv + h_inv.T)
            u_upper = np.linalg.cholesky(h_inv).T
            return dead, h_inv, u_upper
        except np.linalg.LinAlgError as exc:
            last_exc = exc
    raise np.linalg.LinAlgError(f"Failed to factorize damped Hessian: {last_exc}")


# ---------------------------------------------------------------------------
# 5. Calibrated OCP MXFP4: Midmax, OAS, and GPTAQ / GPTQ
#    CRITICAL ANTI-PATTERN GUARD: NEVER apply 4/6 scaling to UE8M0 MXFP4!
# ---------------------------------------------------------------------------


def _quantize_fp4_e2m1_fast(x: np.ndarray) -> np.ndarray:
    """Bit-exact ties-to-even FP4 E2M1 quantizer (exact on float32 and float64)."""
    sign = np.signbit(x).astype(np.uint8) << np.uint8(3)
    a = np.abs(x)
    # Exact dyadic midpoints; even indices {0, 2, 4, 6} win exact ties.
    mag = (
        (a > 0.25).astype(np.uint8)
        + (a >= 0.75).astype(np.uint8)
        + (a > 1.25).astype(np.uint8)
        + (a >= 1.75).astype(np.uint8)
        + (a > 2.5).astype(np.uint8)
        + (a >= 3.5).astype(np.uint8)
        + (a > 5.0).astype(np.uint8)
    )
    return (sign | mag).astype(np.uint8)


def _select_mxfp4_block_scales_and_codes(
    blocks: np.ndarray,
    *,
    candidate_offsets: tuple[int, ...],
    h_blocks: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select optimal ``UE8M0`` block-32 scale & ``E2M1`` codes minimizing (weighted) squared error."""
    # blocks: float32/float64 [..., 32]
    dtype = np.float32 if blocks.dtype == np.float32 else np.float64
    lut = FP4_E2M1_LUT.astype(dtype, copy=False)
    amax = np.max(np.abs(blocks), axis=-1)
    nonzero = amax > 0.0
    safe_amax = np.where(nonzero, amax, dtype(1.0))
    e_ceil = np.ceil(np.log2(safe_amax / dtype(6.0))).astype(np.int32)

    best_err = np.full(amax.shape, np.inf, dtype=dtype)
    best_scales = np.zeros(amax.shape, dtype=np.uint8)
    best_codes = np.zeros(blocks.shape, dtype=np.uint8)
    h_typed = h_blocks.astype(dtype, copy=False) if h_blocks is not None else None

    for de in candidate_offsets:
        u_cand = np.where(nonzero, np.clip(e_ceil + de + 127, 0, 254), 0).astype(np.uint8)
        s_val = np.ldexp(np.ones_like(amax, dtype=dtype), u_cand.astype(np.int32) - 127)[..., None]
        inv_s = np.where(nonzero[..., None], dtype(1.0) / s_val, dtype(0.0))
        codes = _quantize_fp4_e2m1_fast(blocks * inv_s)
        recon = lut[codes] * s_val
        diff = blocks - recon
        diff2 = diff * diff
        if h_typed is not None:
            err = np.sum(diff2 * h_typed, axis=-1)
        else:
            err = np.sum(diff2, axis=-1)
        improved = nonzero & (err < best_err)
        if np.any(improved):
            best_err = np.where(improved, err, best_err)
            best_scales = np.where(improved, u_cand, best_scales)
            best_codes = np.where(improved[..., None], codes, best_codes)

    return best_scales, best_codes


def _finalize_packed_mxfp4(
    codes_valid: np.ndarray,
    scales_valid: np.ndarray,
    n_rows: int,
    k_logical: int,
) -> PackedMxfp4:
    s_elems = align_up(k_logical, 256)
    scale_stride = s_elems // 32
    num_blocks = k_logical // 32

    codes_pad = np.zeros((n_rows, s_elems), dtype=np.uint8)
    codes_pad[:, :k_logical] = codes_valid
    scales_pad = np.zeros((n_rows, scale_stride), dtype=np.uint8)
    scales_pad[:, :num_blocks] = scales_valid

    return PackedMxfp4(
        packed=pack_nibbles_even_low(codes_pad),
        scales=scales_pad,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        scale_stride=scale_stride,
    )


def quantize_mxfp4_midmax(
    weight_f32: np.ndarray,
    *,
    search_mse: bool = True,
) -> PackedMxfp4:
    """Calibration-free ``Midmax`` OCP ``MXFP4`` quantizer (AMD Research S14).

    Replaces naive ``ceil(log2(amax / 6.0))`` with midpoint exponent rounding
    (``search_mse=False``: ``floor(log2(amax / 6.0) + 0.5)``) or exact per-block-32
    minimum-MSE ``UE8M0`` exponent selection over ``{e_ceil - 2, e_ceil - 1, e_ceil}``.
    Never applies ``4/6`` scaling to ``UE8M0`` weights.
    """
    arr = np.asarray(weight_f32, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"quantize_mxfp4_midmax requires finite 2D [N, K], got {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K % 32 == 0, got K={k_logical}")

    num_blocks = k_logical // 32
    blocks = arr.reshape(n_rows, num_blocks, 32)
    if not search_mse:
        amax = np.max(np.abs(blocks), axis=-1)
        nonzero = amax > 0.0
        safe_amax = np.where(nonzero, amax, 1.0)
        e_mid = np.floor(np.log2(safe_amax / 6.0) + 0.5).astype(np.int32)
        scales_valid = np.where(nonzero, np.clip(e_mid + 127, 0, 254), 0).astype(np.uint8)
        s_f64 = np.ldexp(1.0, scales_valid.astype(np.int32) - 127)[..., None]
        normed = np.where(nonzero[..., None], blocks / s_f64, 0.0)
        codes_valid = quantize_fp4_e2m1(normed).reshape(n_rows, k_logical)
    else:
        scales_valid, codes_blocks = _select_mxfp4_block_scales_and_codes(
            blocks, candidate_offsets=(-2, -1, 0), h_blocks=None
        )
        codes_valid = codes_blocks.reshape(n_rows, k_logical)

    return _finalize_packed_mxfp4(codes_valid, scales_valid, n_rows, k_logical)


def quantize_mxfp4_oas(
    weight_f32: np.ndarray,
    hessian_diag: np.ndarray | None = None,
) -> PackedMxfp4:
    """Overflow-Aware Scaling (``OAS``, S13) OCP ``MXFP4`` quantizer.

    Per block-32, evaluates ``UE8M0`` exponents ``{e_ceil - 2, e_ceil - 1, e_ceil, e_ceil + 1}``
    weighted by diagonal activation Hessian ``diag(H)`` when supplied, selecting the exact
    exponent minimizing ``sum_k h_k * (w_k - w_q_k)^2``. Never applies ``4/6`` scaling.
    """
    arr = np.asarray(weight_f32, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"quantize_mxfp4_oas requires finite 2D [N, K], got {arr.shape}")
    n_rows, k_logical = arr.shape
    if k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K % 32 == 0, got K={k_logical}")

    num_blocks = k_logical // 32
    blocks = arr.reshape(n_rows, num_blocks, 32)
    h_blocks: np.ndarray | None = None
    if hessian_diag is not None:
        hd = np.asarray(hessian_diag, dtype=np.float64)
        if hd.ndim == 2 and hd.shape == (k_logical, k_logical):
            hd = np.diag(hd)
        if hd.ndim != 1 or hd.shape != (k_logical,) or not np.all(np.isfinite(hd)):
            raise ValueError(f"hessian_diag must be finite 1D [{k_logical}], got {hd.shape}")
        h_blocks = np.maximum(hd, 0.0).reshape(1, num_blocks, 32)

    scales_valid, codes_blocks = _select_mxfp4_block_scales_and_codes(
        blocks, candidate_offsets=(-2, -1, 0, 1), h_blocks=h_blocks
    )
    return _finalize_packed_mxfp4(
        codes_blocks.reshape(n_rows, k_logical), scales_valid, n_rows, k_logical
    )


def quantize_mxfp4_gptaq(
    weight_f32: np.ndarray,
    hessian: np.ndarray,
    *,
    block_size: int = 128,
    damp_percent: float = 0.01,
    delta_y: np.ndarray | None = None,
    inputs: np.ndarray | None = None,
    alpha_asym: float = 0.25,
    scale_mode: str = "oas",
) -> PackedMxfp4:
    """Cholesky block-wise ``GPTAQ`` / ``GPTQ`` calibrated OCP ``MXFP4`` quantizer.

    Vectorized across all ``N`` output rows simultaneously with ``block_size`` column
    blocking (default 128, multiple of 32) and ``OAS``/``Midmax`` ``UE8M0`` scale
    selection. When ``delta_y`` (``Y_fp32 - Y_quant``) is supplied, applies exact
    asymmetric GPTAQ residual compensation; when ``delta_y is None``, executes standard
    GPTQ. Never applies ``4/6`` scaling to ``UE8M0`` weights.
    """
    w_in = np.asarray(weight_f32)
    if w_in.ndim != 2 or w_in.shape[0] <= 0 or w_in.shape[1] <= 0 or not np.all(np.isfinite(w_in)):
        raise ValueError(f"quantize_mxfp4_gptaq requires finite 2D [N, K], got {w_in.shape}")
    n_rows, k_logical = w_in.shape
    if k_logical % 32 != 0:
        raise ValueError(f"MXFP4 requires K % 32 == 0, got K={k_logical}")
    if block_size <= 0 or block_size % 32 != 0:
        raise ValueError(f"block_size must be a positive multiple of 32, got {block_size}")
    mode = scale_mode.strip().lower()
    if mode not in ("oas", "midmax"):
        raise ValueError(f"scale_mode must be 'oas' or 'midmax', got {scale_mode!r}")

    dead, h_inv, u_upper = _compute_gptq_cholesky_upper(hessian, damp_percent=damp_percent)
    if h_inv.shape[0] != k_logical:
        raise ValueError(f"Hessian dim {h_inv.shape[0]} != weight K={k_logical}")

    h_diag = np.maximum(np.diag(np.asarray(hessian, dtype=np.float64)), 0.0)

    # Asymmetric GPTAQ residual compensation: min ||(W_q - W) X^T - dY||_F^2
    # is algebraically equivalent to GPTQ on target W* = W + alpha * (dY X / n) H^{-1}.
    if delta_y is not None:
        w_work = np.array(w_in, dtype=np.float64, copy=True)
        if np.any(dead):
            w_work[:, dead] = 0.0
        dy = np.asarray(delta_y, dtype=np.float64)
        if not np.all(np.isfinite(dy)):
            raise ValueError("delta_y contains non-finite values")
        if inputs is not None:
            x_in = np.asarray(inputs, dtype=np.float64)
            if x_in.ndim != 2 or x_in.shape[1] != k_logical or not np.all(np.isfinite(x_in)):
                raise ValueError(f"inputs must be finite 2D [M, {k_logical}], got {x_in.shape}")
            m_samples = x_in.shape[0]
            if dy.shape == (m_samples, n_rows):
                g_cross = (dy.T @ x_in) / float(m_samples)
            elif dy.shape == (n_rows, m_samples):
                g_cross = (dy @ x_in) / float(m_samples)
            else:
                raise ValueError(
                    f"delta_y shape {dy.shape} incompatible with M={m_samples}, N={n_rows}"
                )
        else:
            if dy.shape != (n_rows, k_logical):
                raise ValueError(
                    f"Without inputs, delta_y must be precomputed [N, K]={n_rows, k_logical}, "
                    f"got {dy.shape}"
                )
            g_cross = dy
        w_work = w_work + float(alpha_asym) * (g_cross @ h_inv)
        if np.any(dead):
            w_work[:, dead] = 0.0
        w_f32 = w_work.astype(np.float32)
    else:
        w_f32 = np.array(w_in, dtype=np.float32, copy=True)
        if np.any(dead):
            w_f32[:, dead] = np.float32(0.0)

    cand_offsets = (-2, -1, 0, 1) if mode == "oas" else (-2, -1, 0)
    num_blocks = k_logical // 32
    codes_t = np.zeros((k_logical, n_rows), dtype=np.uint8)
    scales_valid = np.zeros((n_rows, num_blocks), dtype=np.uint8)

    # 2-level contiguous [block_size, N] float32 inner loop (Cholesky stays FP64):
    # keeps every column slice C-contiguous so [6144, 2048] completes in <0.5s.
    u_f32 = u_upper.astype(np.float32, copy=False)
    lut_f32 = FP4_E2M1_LUT.astype(np.float32)

    for i1 in range(0, k_logical, block_size):
        i2 = min(i1 + block_size, k_logical)
        count = i2 - i1
        w1_t = np.ascontiguousarray(w_f32[:, i1:i2].T)  # [count, N]
        u1 = u_f32[i1:i2, i1:i2]
        err1_t = np.zeros((count, n_rows), dtype=np.float32)

        for g_start in range(0, count, 32):
            g_end = g_start + 32
            wg_t = w1_t[g_start:g_end]  # [32, N]
            ug = u1[g_start:g_end, g_start:g_end]

            blk_f32 = np.ascontiguousarray(wg_t.T)  # [N, 32]
            h_blk = h_diag[i1 + g_start : i1 + g_end].reshape(1, 32) if mode == "oas" else None
            u_vec, _ = _select_mxfp4_block_scales_and_codes(
                blk_f32, candidate_offsets=cand_offsets, h_blocks=h_blk
            )
            scales_valid[:, (i1 + g_start) // 32] = u_vec

            zero_blk = np.max(np.abs(blk_f32), axis=1) == 0.0
            s_vec = np.where(
                zero_blk,
                np.float32(0.0),
                np.ldexp(np.ones(n_rows, dtype=np.float32), u_vec.astype(np.int32) - 127),
            )
            inv_s = np.where(
                s_vec > 0.0,
                np.float32(1.0) / np.where(s_vec > 0.0, s_vec, np.float32(1.0)),
                np.float32(0.0),
            )

            for j in range(32):
                w_col = wg_t[j]
                d = ug[j, j]
                c_j = _quantize_fp4_e2m1_fast(w_col * inv_s)
                c_j = np.where(zero_blk, np.uint8(0), c_j)
                codes_t[i1 + g_start + j] = c_j
                q_col = lut_f32[c_j] * s_vec
                err = (w_col - q_col) / d
                err1_t[g_start + j] = err
                if j + 1 < 32:
                    wg_t[j + 1 :] -= ug[j, j + 1 :, None] * err[None, :]

            if g_end < count:
                w1_t[g_end:] -= u1[g_start:g_end, g_end:].T @ err1_t[g_start:g_end]

        if i2 < k_logical:
            w_f32[:, i2:] -= err1_t.T @ u_f32[i1:i2, i2:]

    return _finalize_packed_mxfp4(
        np.ascontiguousarray(codes_t.T), scales_valid, n_rows, k_logical
    )


# ---------------------------------------------------------------------------
# 6. Calibrated PQA8 Long-K W4A8 (Hessian + s1 clip search + optional GPTQ)
# ---------------------------------------------------------------------------


def _level2_pqa8_weighted_search(
    w_groups: np.ndarray,
    s1_f64: np.ndarray,
    h_groups: np.ndarray,
    *,
    s2_offsets: tuple[int, ...] = (-1, 0, 1, 2),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hessian-weighted Level-2 ``(s2, z2, q_u4)`` search strictly within ``[-119, 119]``.

    Args:
        w_groups: ``float32/float64[N, G, group_size]`` continuous target weights.
        s1_f64: ``float32/float64[N]`` per-channel Level-1 scale (already rounded to FP32).
        h_groups: ``float32/float64[G, group_size]`` nonnegative diagonal Hessian weights.

    Returns:
        ``(q_u4 [N, G, group_size], s2 [N, G], z2 [N, G], group_err [N, G])``.
    """
    dtype = np.float32 if w_groups.dtype == np.float32 else np.float64
    n_rows, num_groups, group_size = w_groups.shape
    s1_t = s1_f64.astype(dtype, copy=False)
    s1_pos = s1_t > 0.0
    safe_s1 = np.where(s1_pos, s1_t, dtype(1.0))[:, None, None]
    pmax = dtype(PQA8_PROTECTIVE_MAX)
    w_scaled = np.where(
        s1_pos[:, None, None],
        np.clip(w_groups / safe_s1, -pmax, pmax),
        dtype(0.0),
    )

    w_min = np.min(w_scaled, axis=-1)
    w_max = np.max(w_scaled, axis=-1)
    span = w_max - w_min
    req_span = np.maximum(span, np.maximum(np.maximum(w_max, dtype(0.0)), np.maximum(-w_min, dtype(0.0))))
    is_zero = (~s1_pos[:, None]) | (np.max(np.abs(w_groups), axis=-1) == 0.0)
    s2_base = np.where(is_zero, 1, np.clip(np.ceil(req_span / dtype(15.0)).astype(np.int32), 1, 17))

    best_err = np.full((n_rows, num_groups), np.inf, dtype=dtype)
    best_s2 = np.ones((n_rows, num_groups), dtype=np.int32)
    best_z2 = np.zeros((n_rows, num_groups), dtype=np.int32)
    best_q = np.zeros((n_rows, num_groups, group_size), dtype=np.int32)

    candidate_scales: list[np.ndarray] = [
        np.clip(s2_base + ds, 1, 17).astype(np.int32) for ds in s2_offsets
    ]
    candidate_scales.append(np.full((n_rows, num_groups), 17, dtype=np.int32))
    h_bcast = h_groups.astype(dtype, copy=False)[None, :, :]  # [1, G, group_size]

    for s2_c in candidate_scales:
        max_step = PQA8_PROTECTIVE_MAX // s2_c  # int32 [N, G]
        s2_f = s2_c.astype(dtype)
        z2_center = np.clip(np.rint((-w_min) / s2_f).astype(np.int32), 0, 15)
        step_f = safe_s1 * s2_f[..., None]
        inv_step_f = dtype(1.0) / step_f
        q_base = np.rint(w_groups * inv_step_f).astype(np.int32)

        for dz in (-1, 0, 1):
            z2_c = np.clip(z2_center + dz, 0, 15).astype(np.int32)
            q_lo = np.maximum(0, z2_c - max_step)[..., None]
            q_hi = np.minimum(15, z2_c + max_step)[..., None]

            q_c = np.clip(q_base + z2_c[..., None], q_lo, q_hi)
            recon = step_f * (q_c - z2_c[..., None]).astype(dtype)
            diff = w_groups - recon
            err = np.sum(h_bcast * (diff * diff), axis=-1)

            improved = (~is_zero) & (err < best_err)
            if np.any(improved):
                best_err = np.where(improved, err, best_err)
                best_s2 = np.where(improved, s2_c, best_s2)
                best_z2 = np.where(improved, z2_c, best_z2)
                best_q = np.where(improved[..., None], q_c, best_q)

    best_err = np.where(is_zero, dtype(0.0), best_err)
    best_s2 = np.where(is_zero, 0, best_s2)
    best_z2 = np.where(is_zero, 0, best_z2)
    best_q = np.where(is_zero[..., None], 0, best_q)
    return (
        best_q.astype(np.uint8),
        best_s2.astype(np.uint8),
        best_z2.astype(np.uint8),
        best_err.astype(np.float64),
    )


def quantize_pqa8_calibrated(
    weight_f32: np.ndarray,
    hessian: np.ndarray | None = None,
    *,
    group_size: int = 128,
    use_gptq: bool = True,
    damp_percent: float = 0.01,
    clip_grid: Sequence[float] = (0.80, 0.85, 0.90, 0.95, 1.00),
) -> PackedPqa8:
    """Hessian-calibrated QServe progressive ``PQA8`` (``W4A8``) quantizer.

    Supports ``group_size in (64, 128)``, diagonal ``[K]`` or full ``[K, K]`` activation
    Hessian, per-channel ``s1[n]`` clipping search over ``clip_grid`` (default
    ``[0.80..1.00] * amax``), Hessian-weighted Level-2 ``(s2, z2)`` search, and optional
    GPTQ column-block error compensation when a full 2D Hessian is supplied.

    Strictly guarantees ``int8_t((int(q_u4) - int(z2)) * int(s2)) in [-119, 119]`` and
    canonical ``S_elems = align_up(K, 256)`` zero-padded Metal 4 layout.
    """
    arr = np.asarray(weight_f32, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"quantize_pqa8_calibrated requires finite 2D [N, K], got {arr.shape}")
    n_rows, k_logical = arr.shape
    if group_size not in (64, 128):
        raise ValueError(f"PQA8 requires group_size in (64, 128), got {group_size}")
    if k_logical % group_size != 0:
        raise ValueError(f"PQA8 requires K ({k_logical}) divisible by group_size ({group_size})")
    if not clip_grid:
        raise ValueError("clip_grid must be non-empty")

    full_h: np.ndarray | None = None
    if hessian is None:
        h_diag = np.ones(k_logical, dtype=np.float64)
    else:
        h_arr = np.asarray(hessian, dtype=np.float64)
        if not np.all(np.isfinite(h_arr)):
            raise ValueError("quantize_pqa8_calibrated encountered non-finite Hessian")
        if h_arr.ndim == 1:
            if h_arr.shape != (k_logical,):
                raise ValueError(f"1D Hessian shape {h_arr.shape} != ({k_logical},)")
            h_diag = np.maximum(h_arr, 0.0)
        elif h_arr.ndim == 2:
            if h_arr.shape != (k_logical, k_logical):
                raise ValueError(f"2D Hessian shape {h_arr.shape} != {(k_logical, k_logical)}")
            full_h = h_arr
            h_diag = np.maximum(np.diag(h_arr), 0.0)
        else:
            raise ValueError(f"Hessian must be 1D or 2D, got shape {h_arr.shape}")

    if np.all(h_diag == 0.0):
        h_diag = np.ones(k_logical, dtype=np.float64)

    s_elems = align_up(k_logical, 256)
    num_groups = k_logical // group_size
    padded_groups = s_elems // group_size
    w_f32_orig = arr.astype(np.float32, copy=False)
    w_groups_f32 = w_f32_orig.reshape(n_rows, num_groups, group_size)
    h_groups_f32 = h_diag.astype(np.float32).reshape(num_groups, group_size)

    # Step 1: Per-channel optimal s1[n] search across clip_grid.
    amax = np.max(np.abs(w_f32_orig), axis=1).astype(np.float64)
    best_row_err = np.full(n_rows, np.inf, dtype=np.float64)
    best_s1_f32 = np.where(amax > 0.0, amax / float(PQA8_PROTECTIVE_MAX), 0.0).astype(np.float32)
    will_run_gptq = full_h is not None and use_gptq
    best_q_groups: np.ndarray | None = (
        None if will_run_gptq else np.zeros((n_rows, num_groups, group_size), dtype=np.uint8)
    )
    best_s2_valid: np.ndarray | None = (
        None if will_run_gptq else np.zeros((n_rows, num_groups), dtype=np.uint8)
    )
    best_z2_valid: np.ndarray | None = (
        None if will_run_gptq else np.zeros((n_rows, num_groups), dtype=np.uint8)
    )

    coarse_offsets = (-1, 0, 1) if will_run_gptq else (-1, 0, 1, 2)
    for ratio in clip_grid:
        if ratio <= 0.0 or ratio > 1.0:
            raise ValueError(f"clip_grid ratios must lie in (0, 1], got {ratio}")
        s1_cand_f32 = np.where(
            amax > 0.0, (amax * float(ratio)) / float(PQA8_PROTECTIVE_MAX), 0.0
        ).astype(np.float32)
        q_c, s2_c, z2_c, g_err = _level2_pqa8_weighted_search(
            w_groups_f32, s1_cand_f32, h_groups_f32, s2_offsets=coarse_offsets
        )
        row_err = np.sum(g_err, axis=1)
        improved = row_err < best_row_err
        if np.any(improved):
            best_row_err = np.where(improved, row_err, best_row_err)
            best_s1_f32 = np.where(improved, s1_cand_f32, best_s1_f32)
            if not will_run_gptq:
                assert best_q_groups is not None and best_s2_valid is not None and best_z2_valid is not None
                best_q_groups = np.where(improved[:, None, None], q_c, best_q_groups)
                best_s2_valid = np.where(improved[:, None], s2_c, best_s2_valid)
                best_z2_valid = np.where(improved[:, None], z2_c, best_z2_valid)

    # Step 2: Optional GPTQ column-block error compensation using full 2D Hessian.
    if will_run_gptq:
        assert full_h is not None
        dead, _h_inv, u_upper = _compute_gptq_cholesky_upper(full_h, damp_percent=damp_percent)
        w_f32 = w_f32_orig.copy()
        if np.any(dead):
            w_f32[:, dead] = np.float32(0.0)
        u_f32 = u_upper.astype(np.float32, copy=False)
        h_diag_f32 = h_diag.astype(np.float32, copy=False)
        s1_f32 = best_s1_f32

        q_t = np.zeros((k_logical, n_rows), dtype=np.uint8)
        s2_valid = np.zeros((n_rows, num_groups), dtype=np.uint8)
        z2_valid = np.zeros((n_rows, num_groups), dtype=np.uint8)
        block_size = 128
        sub_step = 32

        for i1 in range(0, k_logical, block_size):
            i2 = min(i1 + block_size, k_logical)
            count = i2 - i1
            w1_t = np.ascontiguousarray(w_f32[:, i1:i2].T)  # [count, N]
            u1 = u_f32[i1:i2, i1:i2]
            err1_t = np.zeros((count, n_rows), dtype=np.float32)

            for g_start in range(0, count, group_size):
                g_end = g_start + group_size
                g_idx = (i1 + g_start) // group_size
                grp_f32 = np.ascontiguousarray(w1_t[g_start:g_end].T)[:, None, :]
                h_grp = h_diag_f32[i1 + g_start : i1 + g_end].reshape(1, group_size)
                _, s2_g, z2_g, _ = _level2_pqa8_weighted_search(grp_f32, s1_f32, h_grp)

                s2_vec = s2_g[:, 0].astype(np.int32)
                z2_vec = z2_g[:, 0].astype(np.int32)
                s2_valid[:, g_idx] = s2_vec.astype(np.uint8)
                z2_valid[:, g_idx] = z2_vec.astype(np.uint8)

                active = (s2_vec > 0) & (s1_f32 > 0.0)
                safe_s2 = np.where(active, s2_vec, 1)
                max_step = PQA8_PROTECTIVE_MAX // safe_s2
                q_lo = np.maximum(0, z2_vec - max_step)
                q_hi = np.minimum(15, z2_vec + max_step)
                step_f32 = s1_f32 * s2_vec.astype(np.float32)
                inv_step = np.where(
                    active,
                    np.float32(1.0) / np.where(active, step_f32, np.float32(1.0)),
                    np.float32(0.0),
                )

                # Sub-block in chunks of 32 columns for contiguous cache locality + BLAS update.
                for s_start in range(g_start, g_end, sub_step):
                    s_end = min(s_start + sub_step, g_end)
                    ws_t = w1_t[s_start:s_end]
                    us = u1[s_start:s_end, s_start:s_end]
                    s_len = s_end - s_start
                    for j in range(s_len):
                        w_col = ws_t[j]
                        d = us[j, j]
                        q_raw = np.rint(w_col * inv_step).astype(np.int32) + z2_vec
                        q_c = np.where(active, np.clip(q_raw, q_lo, q_hi), 0)
                        q_t[i1 + s_start + j] = q_c.astype(np.uint8)
                        q_val = step_f32 * (q_c - z2_vec).astype(np.float32)
                        err = (w_col - q_val) / d
                        err1_t[s_start + j] = err
                        if j + 1 < s_len:
                            ws_t[j + 1 :] -= us[j, j + 1 :, None] * err[None, :]
                    if s_end < count:
                        w1_t[s_end:] -= u1[s_start:s_end, s_end:].T @ err1_t[s_start:s_end]

            if i2 < k_logical:
                w_f32[:, i2:] -= err1_t.T @ u_f32[i1:i2, i2:]

        q_valid_flat = np.ascontiguousarray(q_t.T)
        s2_out_valid = s2_valid
        z2_out_valid = z2_valid
    else:
        assert best_q_groups is not None and best_s2_valid is not None and best_z2_valid is not None
        q_valid_flat = best_q_groups.reshape(n_rows, k_logical)
        s2_out_valid = best_s2_valid
        z2_out_valid = best_z2_valid

    padded_q = np.zeros((n_rows, s_elems), dtype=np.uint8)
    padded_q[:, :k_logical] = q_valid_flat
    q_u4 = pack_nibbles_even_low(padded_q)

    s2_padded = np.zeros((n_rows, padded_groups), dtype=np.uint8)
    z2_padded = np.zeros((n_rows, padded_groups), dtype=np.uint8)
    s2_padded[:, :num_groups] = s2_out_valid
    z2_padded[:, :num_groups] = z2_out_valid

    return PackedPqa8(
        q_u4=q_u4,
        s2=s2_padded,
        z2=z2_padded,
        s1=best_s1_f32,
        n_rows=n_rows,
        k_logical=k_logical,
        s_elems=s_elems,
        group_size=group_size,
        num_groups=num_groups,
        padded_groups=padded_groups,
    )


# ---------------------------------------------------------------------------
# 7. Named Presets & Forward-KL Sensitive-Layer Selector
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuantPreset:
    """Declarative quantization & calibration preset for ``smelt quantize``."""

    name: str
    weight_format: str
    kv_precision: str
    group_size: int | None
    use_smoothquant: bool
    smoothquant_alpha: float
    use_hadamard_rotation: bool
    use_magr: bool
    use_gptq: bool
    mxfp4_scale_mode: str | None
    sensitive_fallback_format: str
    max_layer_kl: float
    max_promoted_fraction: float
    protected_modules: tuple[str, ...]
    description: str


DEFAULT_PROTECTED_MODULES: tuple[str, ...] = (
    "router",
    "shared_expert",
    "norm",
    "gdn_state",
    "lm_head",
)

QUANT_PRESETS: dict[str, QuantPreset] = {
    "superalloy-w4a8": QuantPreset(
        name="superalloy-w4a8",
        weight_format="pqa8",
        kv_precision="4o6",
        group_size=128,
        use_smoothquant=True,
        smoothquant_alpha=0.5,
        use_hadamard_rotation=True,
        use_magr=True,
        use_gptq=True,
        mxfp4_scale_mode=None,
        sensitive_fallback_format="w8a8_int8",
        max_layer_kl=0.002,
        max_promoted_fraction=0.15,
        protected_modules=DEFAULT_PROTECTED_MODULES,
        description=(
            "Offline SmoothQuant (down_proj/o_proj) + block-Hadamard SpinQuant_no_had "
            "+ MagR + Hessian/GPTQ-calibrated PQA8 long-K W4A8 + 4o6kv + KL promotion"
        ),
    ),
    "superalloy-mxfp4": QuantPreset(
        name="superalloy-mxfp4",
        weight_format="mxfp4",
        kv_precision="4o6",
        group_size=32,
        use_smoothquant=False,
        smoothquant_alpha=0.5,
        use_hadamard_rotation=False,
        use_magr=False,
        use_gptq=True,
        mxfp4_scale_mode="oas",
        sensitive_fallback_format="w8a8_int8",
        max_layer_kl=0.002,
        max_promoted_fraction=0.15,
        protected_modules=DEFAULT_PROTECTED_MODULES,
        description=(
            "OAS/Midmax + GPTAQ calibrated W4A16 OCP MXFP4 (UE8M0 g32, no 4/6 on weights) "
            "+ 4o6kv + KL-guided sensitive-layer promotion"
        ),
    ),
    "superalloy-int8": QuantPreset(
        name="superalloy-int8",
        weight_format="w8a8_int8",
        kv_precision="fp8",
        group_size=None,
        use_smoothquant=True,
        smoothquant_alpha=0.5,
        use_hadamard_rotation=True,
        use_magr=False,
        use_gptq=False,
        mxfp4_scale_mode=None,
        sensitive_fallback_format="bf16",
        max_layer_kl=0.002,
        max_promoted_fraction=0.15,
        protected_modules=DEFAULT_PROTECTED_MODULES,
        description=(
            "Offline SmoothQuant + block-Hadamard rotation + per-channel long-K W8A8 INT8 "
            "(63.84 TOPS M5 Pro / 223 TOPS M5 Ultra) + BF16 sensitive-layer promotion"
        ),
    ),
}


def get_quant_preset(name: str) -> QuantPreset:
    """Return a registered ``QuantPreset`` by canonical name."""
    key = name.strip().lower()
    if key not in QUANT_PRESETS:
        available = ", ".join(sorted(QUANT_PRESETS))
        raise KeyError(f"Unknown quantization preset {name!r} (available: {available})")
    return QUANT_PRESETS[key]


def select_sensitive_layers_by_kl(
    layer_kls: Sequence[float] | Mapping[int, float],
    *,
    max_layer_kl: float = 0.002,
    max_promoted_fraction: float = 0.15,
) -> list[int]:
    """Select layer indices to promote to ``w8a8_int8`` / ``bf16`` via forward-KL sensitivity.

    Filters layers whose forward KL divergence strictly exceeds ``max_layer_kl``, ranks
    them by descending KL (breaking ties by ascending layer index), caps the promoted
    count to ``floor(total_layers * max_promoted_fraction)``, and returns the chosen
    layer indices sorted ascending.
    """
    if max_layer_kl < 0.0 or not math.isfinite(max_layer_kl):
        raise ValueError(f"max_layer_kl must be finite and >= 0, got {max_layer_kl}")
    if not (0.0 <= max_promoted_fraction <= 1.0):
        raise ValueError(
            f"max_promoted_fraction must lie in [0.0, 1.0], got {max_promoted_fraction}"
        )

    if isinstance(layer_kls, Mapping):
        pairs = [(int(idx), float(kl)) for idx, kl in layer_kls.items()]
    else:
        pairs = [(idx, float(kl)) for idx, kl in enumerate(layer_kls)]

    if not pairs:
        return []

    for idx, kl in pairs:
        if not math.isfinite(kl) or kl < 0.0:
            raise ValueError(f"Layer {idx} has invalid KL divergence: {kl}")

    max_count = int(math.floor(len(pairs) * max_promoted_fraction + 1e-12))
    if max_count <= 0:
        return []

    exceeding = [(idx, kl) for idx, kl in pairs if kl > max_layer_kl]
    exceeding.sort(key=lambda item: (-item[1], item[0]))
    selected = [idx for idx, _ in exceeding[:max_count]]
    selected.sort()
    return selected


__all__ = [
    "DEFAULT_PROTECTED_MODULES",
    "QUANT_PRESETS",
    "QuantPreset",
    "apply_residual_rotation",
    "apply_smooth_pair",
    "compute_smoothquant_scales",
    "fwht_rows",
    "get_quant_preset",
    "hadamard_matrix",
    "largest_pow2_divisor",
    "magr_preprocess",
    "quantize_mxfp4_gptaq",
    "quantize_mxfp4_midmax",
    "quantize_mxfp4_oas",
    "quantize_pqa8_calibrated",
    "select_sensitive_layers_by_kl",
]
