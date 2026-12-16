"""Comprehensive unit tests for Week 2 ``smelt.quant`` (CSF + calibration) and ``4o6kv`` tactics."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from smelt.preparation.loaders.quant_pack import (
    PQA8_PROTECTIVE_MAX,
    dequantize_mxfp4,
    dequantize_pqa8,
    pack_mxfp4,
    pack_pqa8,
    unpack_pqa8_int8,
)
from smelt.preparation.tuning import KernelTacticSelector, M5_PRO_ROOFLINE_PROFILE
from smelt.quant import (
    CSF_ENCODING_32X2_V1,
    CSF_ENCODING_SLAB,
    QUANT_PRESETS,
    Csf32x2Encoded,
    CsfSlabEncoded,
    QuantPreset,
    apply_residual_rotation,
    apply_smooth_pair,
    compute_smoothquant_scales,
    decode_csf_32x2_v1,
    decode_csf_slab,
    detect_csf_encoding,
    encode_csf_32x2_v1,
    encode_csf_slab,
    fwht_rows,
    get_quant_preset,
    hadamard_matrix,
    largest_pow2_divisor,
    magr_preprocess,
    quantize_mxfp4_gptaq,
    quantize_mxfp4_midmax,
    quantize_mxfp4_oas,
    quantize_pqa8_calibrated,
    reconstruct_csf_scale_from_tensors,
    select_sensitive_layers_by_kl,
)


# ---------------------------------------------------------------------------
# 1. Phase A Pure-NumPy CSF Codec (csf_32x2_v1 & legacy 16-row slab csf)
# ---------------------------------------------------------------------------


def test_csf_module_has_zero_torch_or_cuda_dependency() -> None:
    csf_path = Path(__file__).resolve().parents[2] / "smelt" / "quant" / "csf.py"
    tree = ast.parse(csf_path.read_text(encoding="utf-8"), filename=str(csf_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".", 1)[0])
    assert not (imported & {"torch", "cuda", "triton", "mlx", "alloys", "qualify"})


@pytest.mark.parametrize("offset_bits", [1, 4])
@pytest.mark.parametrize(
    "shape",
    [
        (1, 1),
        (3, 5),
        (127, 3),
        (128, 4),
        (129, 5),
        (130, 7),
        (257, 13),
        (512, 64),  # multi-page (>32 tiles: 4*16 = 64 tiles -> 2 pages)
        (2880, 90),  # GPT-OSS-20B non-256-aligned logical scale shape
    ],
)
def test_csf_32x2_v1_bit_exact_roundtrip_shapes_and_edges(
    offset_bits: int, shape: tuple[int, int]
) -> None:
    rng = np.random.default_rng(100 + offset_bits * 17 + shape[0] * 3 + shape[1])
    rows, cols = shape
    width = 1 << offset_bits

    # Realistic narrow-band distribution with sparse out-of-window outliers
    row_centers = rng.integers(10, 230, size=(rows, 1), dtype=np.int32)
    offsets = rng.integers(0, width, size=(rows, cols), dtype=np.int32)
    scales = np.clip(row_centers + offsets, 0, 255).astype(np.uint8)
    # Inject ~5% arbitrary out-of-window exceptions (including 0 and 255 extremes)
    exc_mask = rng.random((rows, cols)) < 0.05
    scales = np.where(exc_mask, rng.integers(0, 256, size=(rows, cols), dtype=np.uint8), scales)

    enc = encode_csf_32x2_v1(scales, offset_bits=offset_bits)
    assert isinstance(enc, Csf32x2Encoded)
    assert enc.bases.dtype == np.uint8 and enc.bases.shape == (rows,)
    assert int(enc.bases.max()) <= 256 - width
    assert enc.codes.dtype == np.uint8
    assert enc.page_bases.dtype == np.uint32
    assert enc.offsets.dtype == np.uint16
    assert enc.exceptions.dtype == np.uint16

    dec = decode_csf_32x2_v1(enc)
    np.testing.assert_array_equal(dec, scales)

    # Round-trip through canonical .csf32_* safetensors dict with auto-inferred offset_bits
    tensor_dict = enc.to_tensors("model.layers.0.mlp.down_proj")
    assert detect_csf_encoding({}, tensor_dict.keys()) == CSF_ENCODING_32X2_V1
    dec_from_dict = reconstruct_csf_scale_from_tensors(
        "model.layers.0.mlp.down_proj",
        tensor_dict,
        rows=rows,
        cols=cols,
        encoding=CSF_ENCODING_32X2_V1,
    )
    np.testing.assert_array_equal(dec_from_dict, scales)


@pytest.mark.parametrize("offset_bits", [1, 4])
def test_csf_32x2_v1_high_exception_stress_and_extremes(offset_bits: int) -> None:
    rng = np.random.default_rng(777 + offset_bits)
    # Multi-page uniform random 0..255 (~99% exceptions for 1-bit!) + constant extremes
    for scales in (
        rng.integers(0, 256, size=(384, 64), dtype=np.uint8),
        np.zeros((131, 9), dtype=np.uint8),
        np.full((131, 9), 255, dtype=np.uint8),
        np.where((np.arange(260)[:, None] + np.arange(15)[None, :]) % 2 == 0, 0, 255).astype(
            np.uint8
        ),
    ):
        enc = encode_csf_32x2_v1(scales, offset_bits=offset_bits)
        dec = decode_csf_32x2_v1(enc)
        np.testing.assert_array_equal(dec, scales)


def test_csf_32x2_v1_compression_ratio_on_realistic_mxfp4_ue8m0_scales() -> None:
    """Realistic LLM weight UE8M0 scales achieve >= 4.5x lossless compression."""
    rng = np.random.default_rng(2026)
    # Realistic per-row-scaled Gaussian linear weight matrix [2048, 4096]
    row_std = np.exp(rng.normal(-3.5, 0.25, size=(2048, 1)))
    w = rng.standard_normal((2048, 4096)) * row_std
    packed = pack_mxfp4(w)
    scales = packed.scales  # uint8 [2048, 128]

    enc = encode_csf_32x2_v1(scales, offset_bits=1)
    dec = decode_csf_32x2_v1(enc)
    np.testing.assert_array_equal(dec, scales)
    assert enc.compression_ratio >= 4.5, (
        f"Expected >= 4.5x CSF compression on realistic UE8M0 scales, got {enc.compression_ratio:.2f}x"
    )


@pytest.mark.parametrize("offset_bits", [1, 4])
@pytest.mark.parametrize("shape", [(1, 1), (15, 7), (16, 16), (33, 19), (256, 64)])
def test_csf_legacy_slab_bit_exact_roundtrip(offset_bits: int, shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(500 + offset_bits * 11 + shape[0] + shape[1])
    rows, cols = shape
    scales = rng.integers(0, 256, size=(rows, cols), dtype=np.uint8)

    enc = encode_csf_slab(scales, offset_bits=offset_bits)
    assert isinstance(enc, CsfSlabEncoded)
    assert enc.exceptions.dtype == np.uint32
    assert enc.slab_offsets.dtype == np.uint32

    dec = decode_csf_slab(enc)
    np.testing.assert_array_equal(dec, scales)

    tensors = enc.to_tensors("experts.0.w1")
    assert detect_csf_encoding({}, tensors.keys()) == CSF_ENCODING_SLAB
    dec2 = reconstruct_csf_scale_from_tensors(
        "experts.0.w1", tensors, rows=rows, cols=cols, encoding=CSF_ENCODING_SLAB
    )
    np.testing.assert_array_equal(dec2, scales)


def test_csf_detect_encoding_config_and_suffixes() -> None:
    assert detect_csf_encoding({"weight_scale_encoding": "csf_32x2_v1"}) == CSF_ENCODING_32X2_V1
    assert detect_csf_encoding({"weight_scale_encoding": "csf"}) == CSF_ENCODING_SLAB
    assert (
        detect_csf_encoding({"quantization_config": {"weight_scale_encoding": "csf_32x2_v1"}})
        == CSF_ENCODING_32X2_V1
    )
    assert detect_csf_encoding({}, ["layers.0.w.csf32_bases"]) == CSF_ENCODING_32X2_V1
    assert detect_csf_encoding({}, ["layers.0.w.csf_bases"]) == CSF_ENCODING_SLAB
    assert detect_csf_encoding({"quantization": {"bits": 4}}, ["layers.0.weight"]) is None


# ---------------------------------------------------------------------------
# 2. Offline Hadamard / Block-Hadamard Rotation & Exact Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim,expected_block", [(64, 64), (256, 256), (192, 64), (320, 64)])
def test_hadamard_and_block_hadamard_orthogonality_and_fwht_parity(
    dim: int, expected_block: int
) -> None:
    assert largest_pow2_divisor(dim) == expected_block
    q = hadamard_matrix(dim)
    assert q.shape == (dim, dim)
    err_orth = float(np.max(np.abs(q.T @ q - np.eye(dim, dtype=np.float64))))
    assert err_orth < 1e-12
    assert float(np.max(np.abs(q - q.T))) < 1e-14

    rng = np.random.default_rng(12 + dim)
    x = rng.standard_normal((17, dim))
    y_fwht = fwht_rows(x)
    y_mat = x @ q.T
    assert float(np.max(np.abs(y_fwht - y_mat))) < 1e-12
    # Self-inverse property: fwht(fwht(x)) == x
    assert float(np.max(np.abs(fwht_rows(y_fwht) - x))) < 1e-12


def test_hadamard_real_model_non_pow2_dims() -> None:
    assert largest_pow2_divisor(2048) == 2048
    assert largest_pow2_divisor(2560) == 512  # 5 x 512 (Qwen3-4B H)
    assert largest_pow2_divisor(6144) == 2048  # 3 x 2048 (Qwen3-1.7B I)
    assert largest_pow2_divisor(9728) == 512  # 19 x 512 (Qwen3-4B I)

    rng = np.random.default_rng(99)
    x = rng.standard_normal((4, 2560))
    # Norm preservation & exact involution on H=2560 without materializing 2560x2560!
    rx = fwht_rows(x)
    np.testing.assert_allclose(np.linalg.norm(rx, axis=-1), np.linalg.norm(x, axis=-1), atol=1e-11)
    np.testing.assert_allclose(fwht_rows(rx), x, atol=1e-11)


def _rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * gamma[None, :]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _forward_toy_transformer(weights: dict, token_ids: np.ndarray) -> np.ndarray:
    h = weights["embed_tokens"][token_ids]
    for layer in weights["layers"]:
        xn = _rmsnorm(h, layer["input_layernorm"])
        q = xn @ layer["q_proj"].T
        k = xn @ layer["k_proj"].T
        v = xn @ layer["v_proj"].T
        # Single-head scaled dot-product attention
        scores = (q @ k.T) / np.sqrt(float(q.shape[-1]))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
        attn_out = (probs @ v) @ layer["o_proj"].T
        if "o_proj_bias" in layer:
            attn_out = attn_out + layer["o_proj_bias"][None, :]
        h = h + attn_out

        mn = _rmsnorm(h, layer["post_attention_layernorm"])
        mlp_mid = _silu(mn @ layer["gate_proj"].T) * (mn @ layer["up_proj"].T)
        mlp_out = mlp_mid @ layer["down_proj"].T
        if "down_proj_bias" in layer:
            mlp_out = mlp_out + layer["down_proj_bias"][None, :]
        h = h + mlp_out

    hn = _rmsnorm(h, weights["final_norm"])
    return hn @ weights["lm_head"].T


@pytest.mark.parametrize("hidden_dim,tie_embeddings", [(128, False), (192, True)])
def test_apply_residual_rotation_exact_transformer_invariance(
    hidden_dim: int, tie_embeddings: bool
) -> None:
    rng = np.random.default_rng(314 + hidden_dim + int(tie_embeddings))
    vocab, inter = 64, 256
    embed = rng.standard_normal((vocab, hidden_dim)) * 0.2
    weights = {
        "embed_tokens": embed,
        "layers": [
            {
                "input_layernorm": rng.uniform(0.5, 2.0, size=(hidden_dim,)),
                "q_proj": rng.standard_normal((hidden_dim, hidden_dim)) * 0.1,
                "k_proj": rng.standard_normal((hidden_dim, hidden_dim)) * 0.1,
                "v_proj": rng.standard_normal((hidden_dim, hidden_dim)) * 0.1,
                "o_proj": rng.standard_normal((hidden_dim, hidden_dim)) * 0.1,
                "o_proj_bias": rng.standard_normal((hidden_dim,)) * 0.05,
                "post_attention_layernorm": rng.uniform(0.5, 2.0, size=(hidden_dim,)),
                "gate_proj": rng.standard_normal((inter, hidden_dim)) * 0.1,
                "up_proj": rng.standard_normal((inter, hidden_dim)) * 0.1,
                "down_proj": rng.standard_normal((hidden_dim, inter)) * 0.1,
                "down_proj_bias": rng.standard_normal((hidden_dim,)) * 0.05,
            }
        ],
        "final_norm": rng.uniform(0.6, 1.8, size=(hidden_dim,)),
        "lm_head": embed if tie_embeddings else rng.standard_normal((vocab, hidden_dim)) * 0.2,
    }
    tokens = np.array([3, 17, 42, 7, 55], dtype=np.int64)
    y_orig = _forward_toy_transformer(weights, tokens)

    rot = apply_residual_rotation(weights, tie_word_embeddings=tie_embeddings)
    # Norms absorbed into ones (zero runtime overhead!)
    np.testing.assert_array_equal(rot["layers"][0]["input_layernorm"], np.ones(hidden_dim))
    np.testing.assert_array_equal(rot["layers"][0]["post_attention_layernorm"], np.ones(hidden_dim))
    np.testing.assert_array_equal(rot["final_norm"], np.ones(hidden_dim))

    y_rot = _forward_toy_transformer(rot, tokens)
    max_diff = float(np.max(np.abs(y_rot - y_orig)))
    assert max_diff < 1e-5, f"Residual rotation drift too large: {max_diff:.3e}"

    # Also test flat HF-style state dict invariance!
    flat = {
        "model.embed_tokens.weight": weights["embed_tokens"],
        "model.layers.0.input_layernorm.weight": weights["layers"][0]["input_layernorm"],
        "model.layers.0.self_attn.q_proj.weight": weights["layers"][0]["q_proj"],
        "model.layers.0.self_attn.k_proj.weight": weights["layers"][0]["k_proj"],
        "model.layers.0.self_attn.v_proj.weight": weights["layers"][0]["v_proj"],
        "model.layers.0.self_attn.o_proj.weight": weights["layers"][0]["o_proj"],
        "model.layers.0.self_attn.o_proj.bias": weights["layers"][0]["o_proj_bias"],
        "model.layers.0.post_attention_layernorm.weight": weights["layers"][0][
            "post_attention_layernorm"
        ],
        "model.layers.0.mlp.gate_proj.weight": weights["layers"][0]["gate_proj"],
        "model.layers.0.mlp.up_proj.weight": weights["layers"][0]["up_proj"],
        "model.layers.0.mlp.down_proj.weight": weights["layers"][0]["down_proj"],
        "model.layers.0.mlp.down_proj.bias": weights["layers"][0]["down_proj_bias"],
        "model.norm.weight": weights["final_norm"],
    }
    if not tie_embeddings:
        flat["lm_head.weight"] = weights["lm_head"]
    flat_rot = apply_residual_rotation(flat, tie_word_embeddings=tie_embeddings)
    repacked = {
        "embed_tokens": flat_rot["model.embed_tokens.weight"],
        "layers": [
            {
                "input_layernorm": flat_rot["model.layers.0.input_layernorm.weight"],
                "q_proj": flat_rot["model.layers.0.self_attn.q_proj.weight"],
                "k_proj": flat_rot["model.layers.0.self_attn.k_proj.weight"],
                "v_proj": flat_rot["model.layers.0.self_attn.v_proj.weight"],
                "o_proj": flat_rot["model.layers.0.self_attn.o_proj.weight"],
                "o_proj_bias": flat_rot["model.layers.0.self_attn.o_proj.bias"],
                "post_attention_layernorm": flat_rot[
                    "model.layers.0.post_attention_layernorm.weight"
                ],
                "gate_proj": flat_rot["model.layers.0.mlp.gate_proj.weight"],
                "up_proj": flat_rot["model.layers.0.mlp.up_proj.weight"],
                "down_proj": flat_rot["model.layers.0.mlp.down_proj.weight"],
                "down_proj_bias": flat_rot["model.layers.0.mlp.down_proj.bias"],
            }
        ],
        "final_norm": flat_rot["model.norm.weight"],
        "lm_head": flat_rot["lm_head.weight"],
    }
    y_flat_rot = _forward_toy_transformer(repacked, tokens)
    assert float(np.max(np.abs(y_flat_rot - y_orig))) < 1e-5


# ---------------------------------------------------------------------------
# 3. Offline SmoothQuant & MagR Outlier Shrinkage
# ---------------------------------------------------------------------------


def test_smoothquant_reduces_swiglu_down_proj_outliers_exactly() -> None:
    rng = np.random.default_rng(2027)
    batch, hidden, inter = 64, 128, 256
    x = rng.standard_normal((batch, hidden))
    w_gate = rng.standard_normal((inter, hidden)) * 0.1
    w_up = rng.standard_normal((inter, hidden)) * 0.1
    w_down = rng.standard_normal((hidden, inter)) * 0.05

    # Inject realistic post-SiLU massive outlier channels (e.g., 50x spike on 4 channels)
    outlier_ch = [5, 41, 127, 211]
    w_up[outlier_ch, :] *= 40.0
    w_down[:, outlier_ch] /= 20.0

    mid_orig = _silu(x @ w_gate.T) * (x @ w_up.T)
    y_orig = mid_orig @ w_down.T

    act_absmax = np.max(np.abs(mid_orig), axis=0)
    w_absmax = np.max(np.abs(w_down), axis=0)
    scales = compute_smoothquant_scales(act_absmax, w_absmax, alpha=0.5)
    w_up_s, w_down_s = apply_smooth_pair(w_up, w_down, scales)

    mid_smooth = _silu(x @ w_gate.T) * (x @ w_up_s.T)
    y_smooth = mid_smooth @ w_down_s.T

    # Mathematical exactness
    assert float(np.max(np.abs(y_smooth - y_orig))) < 1e-5
    # Peak activation outlier magnitude reduced by >= 3x
    peak_orig = float(np.max(np.abs(mid_orig)))
    peak_smooth = float(np.max(np.abs(mid_smooth)))
    assert peak_orig / peak_smooth >= 3.0, (
        f"Expected >= 3x outlier reduction, got {peak_orig / peak_smooth:.2f}x"
    )

    # Zero-channel guard & clamp check
    act_z = np.array([0.0, 1e12, 1e-12, 4.0])
    w_z = np.array([1.0, 1e-12, 1e12, 0.0])
    s_z = compute_smoothquant_scales(act_z, w_z, alpha=0.5, min_scale=1e-4, max_scale=1e4)
    assert s_z[0] == 1.0 and s_z[3] == 1.0
    assert s_z[1] == 1e4 and s_z[2] == 1e-4


def test_magr_preprocess_shrinks_weight_outliers_with_low_output_drift() -> None:
    rng = np.random.default_rng(88)
    n_rows, k_cols = 64, 128
    w = rng.standard_normal((n_rows, k_cols)) * 0.05
    # Inject sparse weight outliers
    w[:, 3] *= 15.0
    w[:, 71] *= 12.0
    # Correlated activations (rank-32 subspace + small noise)
    x = rng.standard_normal((256, 32)) @ rng.standard_normal((32, k_cols)) + 0.05 * rng.standard_normal(
        (256, k_cols)
    )
    h = (x.T @ x) / x.shape[0]

    w_magr = magr_preprocess(w, h, lam=0.2, iters=30)
    assert float(np.max(np.abs(w_magr))) < float(np.max(np.abs(w))) * 0.50
    rel_out_err = float(np.linalg.norm((w_magr - w) @ x.T) / np.linalg.norm(w @ x.T))
    assert rel_out_err < 0.05

    # Diagonal Hessian path also works cleanly
    w_magr_diag = magr_preprocess(w, np.diag(h), lam=0.2, iters=15)
    assert float(np.max(np.abs(w_magr_diag))) < float(np.max(np.abs(w)))


# ---------------------------------------------------------------------------
# 4. Calibrated OCP MXFP4 (Midmax / OAS / GPTAQ) vs RTN
# ---------------------------------------------------------------------------


def _correlated_heavy_tailed_fixture(
    seed: int, n_rows: int, k_cols: int, m_samples: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n_rows, k_cols)) * 0.05
    # Realistic correlated activations with heavy-tailed outlier channels
    rank = min(48, k_cols // 4)
    x = rng.standard_normal((m_samples, rank)) @ rng.standard_normal((rank, k_cols))
    x += 0.05 * rng.standard_normal((m_samples, k_cols))
    x[:, ::13] *= 10.0
    h = (x.T @ x) / float(m_samples)
    return w, x, h


def test_calibrated_mxfp4_midmax_oas_gptaq_beats_rtn() -> None:
    w, x, h = _correlated_heavy_tailed_fixture(seed=101, n_rows=256, k_cols=512)
    y_ref = x @ w.T

    def out_mse(wq: np.ndarray) -> float:
        return float(np.mean((x @ wq.T - y_ref) ** 2))

    mse_rtn = out_mse(dequantize_mxfp4(pack_mxfp4(w)))
    mse_midmax = out_mse(dequantize_mxfp4(quantize_mxfp4_midmax(w)))
    mse_oas = out_mse(dequantize_mxfp4(quantize_mxfp4_oas(w, np.diag(h))))
    mse_gptaq = out_mse(dequantize_mxfp4(quantize_mxfp4_gptaq(w, h, scale_mode="oas")))

    assert mse_midmax < mse_rtn
    assert mse_oas < mse_rtn
    assert mse_gptaq <= 0.70 * mse_rtn, (
        f"Expected >= 30% MSE reduction vs RTN MXFP4, got "
        f"{100.0 * (1.0 - mse_gptaq / mse_rtn):.1f}% (rtn={mse_rtn:.6f}, gptaq={mse_gptaq:.6f})"
    )

    # Verify asymmetric delta_y GPTAQ compensates systematic upstream quantization drift
    rng = np.random.default_rng(102)
    x_quant = 0.90 * x + 0.05 * (
        rng.standard_normal((x.shape[0], 32)) @ rng.standard_normal((32, x.shape[1]))
    )
    h_quant = (x_quant.T @ x_quant) / float(x_quant.shape[0])
    dy = y_ref - (x_quant @ w.T)
    w_sym = dequantize_mxfp4(quantize_mxfp4_gptaq(w, h_quant))
    w_asym = dequantize_mxfp4(quantize_mxfp4_gptaq(w, h_quant, delta_y=dy, inputs=x_quant))
    mse_sym = float(np.mean((x_quant @ w_sym.T - y_ref) ** 2))
    mse_asym = float(np.mean((x_quant @ w_asym.T - y_ref) ** 2))
    assert mse_asym < mse_sym

    # Non-256-aligned K=2880 -> S_elems=3072, scale_stride=96 B coupled padding contract
    w_2880 = rng.standard_normal((16, 2880)) * 0.04
    h_2880 = np.eye(2880, dtype=np.float64)
    p_2880 = quantize_mxfp4_gptaq(w_2880, h_2880)
    assert p_2880.s_elems == 3072 and p_2880.scale_stride == 96
    assert dequantize_mxfp4(p_2880).shape == (16, 2880)


# ---------------------------------------------------------------------------
# 5. Calibrated PQA8 Long-K W4A8 vs RTN & Protective [-119, 119] Invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [64, 128])
def test_calibrated_pqa8_beats_rtn_and_preserves_protective_range(group_size: int) -> None:
    w, x, h = _correlated_heavy_tailed_fixture(seed=202 + group_size, n_rows=256, k_cols=512)
    y_ref = x @ w.T

    def out_mse(wq: np.ndarray) -> float:
        return float(np.mean((x @ wq.T - y_ref) ** 2))

    p_rtn = pack_pqa8(w, group_size=group_size)
    p_diag = quantize_pqa8_calibrated(w, np.diag(h), group_size=group_size, use_gptq=False)
    p_gptq = quantize_pqa8_calibrated(w, h, group_size=group_size, use_gptq=True)

    # Strict protective range [-119, 119] verification via canonical unpacker
    for packed in (p_diag, p_gptq):
        w_s8 = unpack_pqa8_int8(packed)
        assert w_s8.dtype == np.int8
        assert int(w_s8.min()) >= -PQA8_PROTECTIVE_MAX
        assert int(w_s8.max()) <= PQA8_PROTECTIVE_MAX

    mse_rtn = out_mse(dequantize_pqa8(p_rtn))
    mse_diag = out_mse(dequantize_pqa8(p_diag))
    mse_gptq = out_mse(dequantize_pqa8(p_gptq))
    assert mse_diag < mse_rtn
    assert mse_gptq < mse_rtn
    assert mse_gptq <= 0.70 * mse_rtn, (
        f"Expected >= 30% MSE reduction vs RTN PQA8, got "
        f"{100.0 * (1.0 - mse_gptq / mse_rtn):.1f}%"
    )


def test_calibrated_pqa8_k2880_padding_contract() -> None:
    """GPT-OSS-20B K=2880 pads cleanly to S_elems=3072 with zero tails and w_s8 in [-119, 119]."""
    rng = np.random.default_rng(2880)
    w = rng.standard_normal((32, 2880)) * 0.05
    h_diag = rng.uniform(0.1, 10.0, size=(2880,))
    packed = quantize_pqa8_calibrated(w, h_diag, group_size=64, use_gptq=False)
    assert packed.k_logical == 2880
    assert packed.s_elems == 3072
    assert packed.num_groups == 45
    assert packed.padded_groups == 48
    w_s8 = unpack_pqa8_int8(packed)
    assert w_s8.shape == (32, 2880)
    assert int(w_s8.min()) >= -PQA8_PROTECTIVE_MAX and int(w_s8.max()) <= PQA8_PROTECTIVE_MAX


# ---------------------------------------------------------------------------
# 6. Quantization Presets & Forward-KL Layer Sensitivity Selector
# ---------------------------------------------------------------------------


def test_quant_presets_and_forward_kl_selector() -> None:
    assert set(QUANT_PRESETS.keys()) == {"superalloy-w4a8", "superalloy-mxfp4", "superalloy-int8"}
    for name in ("superalloy-w4a8", "superalloy-mxfp4", "superalloy-int8"):
        preset = get_quant_preset(name)
        assert isinstance(preset, QuantPreset)
        assert preset.name == name

    assert QUANT_PRESETS["superalloy-w4a8"].weight_format == "pqa8"
    assert QUANT_PRESETS["superalloy-w4a8"].use_smoothquant is True
    assert QUANT_PRESETS["superalloy-w4a8"].kv_precision == "4o6"
    assert QUANT_PRESETS["superalloy-mxfp4"].weight_format == "mxfp4"
    assert QUANT_PRESETS["superalloy-mxfp4"].mxfp4_scale_mode == "oas"
    assert QUANT_PRESETS["superalloy-int8"].weight_format == "w8a8_int8"
    assert QUANT_PRESETS["superalloy-int8"].use_hadamard_rotation is True

    # 20 layers -> max_promoted_fraction=0.15 allows at most 3 layers
    kls = [0.0005] * 20
    kls[0] = 0.0080
    kls[5] = 0.0040
    kls[12] = 0.0120
    kls[19] = 0.0030
    promoted = select_sensitive_layers_by_kl(kls, max_layer_kl=0.002, max_promoted_fraction=0.15)
    assert promoted == [0, 5, 12]

    # Mapping input with fewer exceeding layers than cap
    promoted_map = select_sensitive_layers_by_kl(
        {0: 0.001, 1: 0.005, 2: 0.0002, 3: 0.0001, 4: 0.009, 5: 0.0003, 6: 0.0004, 7: 0.0005},
        max_layer_kl=0.002,
        max_promoted_fraction=0.5,
    )
    assert promoted_map == [1, 4]


# ---------------------------------------------------------------------------
# 7. 4o6kv Attention Tactic Selection in KernelTacticSelector
# ---------------------------------------------------------------------------


def test_select_attention_4o6kv_tactics_and_validation() -> None:
    selector = KernelTacticSelector(M5_PRO_ROOFLINE_PROFILE)

    dec = selector.select_attention(
        total_query_tokens=1, num_q_heads=32, head_dim=128, kv_precision="4o6"
    )
    assert dec.kernel_name == "paged_decode"
    assert dec.entry_point == "paged_decode_4o6"

    ext = selector.select_attention(
        total_query_tokens=16, num_q_heads=32, head_dim=128, kv_precision="4o6"
    )
    assert ext.kernel_name == "paged_extend"
    assert ext.entry_point == "paged_extend_4o6"

    mixed = selector.select_attention(
        total_query_tokens=1, num_q_heads=32, head_dim=128, kv_precision="4o6kv", is_mixed=True
    )
    assert mixed.kernel_name == "paged_extend"
    assert mixed.entry_point == "paged_extend_4o6"

    prefill = selector.select_attention(
        total_query_tokens=512, num_q_heads=32, head_dim=256, kv_precision="4o6"
    )
    assert prefill.kernel_name == "flash_prefill_nax"
    assert prefill.entry_point == "flash_prefill_nax_4o6"

    # BF16 and FP8 still work cleanly
    assert (
        selector.select_attention(
            total_query_tokens=1, num_q_heads=32, head_dim=128, kv_precision="bf16"
        ).entry_point
        == "paged_decode_bf16"
    )
    assert (
        selector.select_attention(
            total_query_tokens=512, num_q_heads=32, head_dim=128, kv_precision="fp8"
        ).entry_point
        == "flash_prefill_nax_fp8"
    )

    # Validation guards
    with pytest.raises(ValueError, match="divisible by block size 16"):
        selector.select_attention(
            total_query_tokens=1, num_q_heads=32, head_dim=24, kv_precision="4o6"
        )
    with pytest.raises(ValueError, match="Unsupported KV cache precision"):
        selector.select_attention(
            total_query_tokens=1, num_q_heads=32, head_dim=128, kv_precision="int2"
        )
