"""Deterministic kernel tactic selector and content-hashed compile/tuning cache.

Consumes ``grain.catalog`` + authoritative M0 measured M5 Pro roofline rules
(``research/m0-m5pro-roofline.md``):
- Native OCP MXFP4: ``qmv4_mxfp4`` at ``M <= M_cross`` (274.5 GB/s M1 end-to-end
  36-layer C1 decode roofline; 352.8 GB/s isolated); ``act_prescale_half``
  (per-row 2^e ``bfloat -> half``) + ``gemm_mxfp4_a16_inline`` at prefill
  (23.64 net TF, beating W4A4 by +35.6% at higher precision).
- Signed INT4 g64 QA8: ``qmv4_qa8`` at ``M <= M_cross`` (275.1 GB/s = 92.3% UMA peak);
  ``gemm_bf16_int4_tgdequant`` at prefill (25.58 net TF) or optional staged
  TG-``int8`` NAX ``gemm_qa8_tgi8`` (``prefer_qa8_tgi8=True``).
- Long-K W8A8 INT8: ``qmv8_int8`` at ``M <= m_cross_int8``; ``act_quant_int8_per_row``
  + ``gemm_w8a8_int8`` at prefill (63.84 TOPS native 2x Apple10 NAX).
- Progressive Long-K W4A8 (PQA8): ``qmv4_pqa8`` at ``M <= m_cross_pqa8``;
  ``act_quant_int8_per_row`` + ``gemm_w4a8_longk`` at prefill.
- BF16: ``gemm_bf16`` (32.63 TF).
- Step submission default: ``direct_cb_split_250`` (129.8 us encode, 24.4 us GPU gap,
  lowest GPU step latency in M0.4 shootout).
- Content-hashed compile/tuning cache keys folding in kernel source hash,
  compiler options, ``MTLLanguageVersion4_1``, and device identity (zero env vars).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MSL_LANGUAGE_VERSION_4_1: str = "MTLLanguageVersion4_1"
DEFAULT_SUBMISSION_MODE: str = "direct_cb_split_250"
DEFAULT_OPS_PER_CB_SPLIT: int = 250


def _div_ceil(num: int, den: int) -> int:
    return (num + den - 1) // den


def _select_qmv_bm(m: int) -> int:
    if m <= 1:
        return 1
    if m == 2:
        return 2
    if m <= 4:
        return 4
    return 8


@dataclass(frozen=True, slots=True)
class SubmissionPolicy:
    """Command-buffer encoding & submission policy selected from M0.4 shootout."""

    mode: str = DEFAULT_SUBMISSION_MODE
    ops_per_cb_split: int = DEFAULT_OPS_PER_CB_SPLIT

    def validate(self) -> None:
        if self.mode not in ("direct_cb_split_250", "direct_cb_split_500", "direct_single_cb", "icb_optimized"):
            raise ValueError(f"Unsupported submission mode: {self.mode!r}")
        if self.ops_per_cb_split < 0:
            raise ValueError("ops_per_cb_split must be >= 0")


@dataclass(frozen=True, slots=True)
class DeviceProfile:
    """Measured hardware roofline profile (defaults to M0 verified Apple M5 Pro)."""

    name: str = "Apple M5 Pro"
    hw_model: str = "Mac17,9"
    gpu_family: str = "apple10"
    macos_version: str = "27.2.1"
    msl_version: str = MSL_LANGUAGE_VERSION_4_1
    supports_metal4: bool = True
    supports_apple10_nax: bool = True
    recommended_working_set_bytes: int = 55_662_788_608  # 51.84 GiB
    bw_read_gbps: float = 297.9
    bw_copy_gbps: float = 275.9
    bw_write_gbps: float = 252.4
    bf16_tflops: float = 32.63
    int8_tops: float = 63.84
    w8a8_int8_tops: float = 48.70
    mxfp4_a16_inline_tflops: float = 23.64
    nvfp4_w4a16_tflops: float = 20.0
    bf16_int4_tgd_tflops: float = 25.58
    qa8_tgi8_tops: float = 25.88
    pqa8_longk_tops: float = 44.67
    qmv4_qa8_gbps: float = 275.1
    qmv4_mxfp4_gbps: float = 274.5
    qmv4_nvfp4_gbps: float = 260.0
    qmv8_int8_gbps: float = 270.0
    qmv4_pqa8_gbps: float = 274.5
    m_cross_mxfp4: int = 4
    m_cross_nvfp4: int = 4
    m_cross_qa8: int = 4
    m_cross_int8: int = 8
    m_cross_pqa8: int = 8
    submission: SubmissionPolicy = SubmissionPolicy()

    @property
    def hardware_identity(self) -> str:
        return f"{self.name}|{self.hw_model}|{self.gpu_family}|{self.macos_version}|{self.msl_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "hw_model": self.hw_model,
            "gpu_family": self.gpu_family,
            "macos_version": self.macos_version,
            "msl_version": self.msl_version,
            "supports_metal4": self.supports_metal4,
            "supports_apple10_nax": self.supports_apple10_nax,
            "recommended_working_set_bytes": self.recommended_working_set_bytes,
            "bw_read_gbps": self.bw_read_gbps,
            "bf16_tflops": self.bf16_tflops,
            "int8_tops": self.int8_tops,
            "w8a8_int8_tops": self.w8a8_int8_tops,
            "mxfp4_a16_inline_tflops": self.mxfp4_a16_inline_tflops,
            "nvfp4_w4a16_tflops": self.nvfp4_w4a16_tflops,
            "bf16_int4_tgd_tflops": self.bf16_int4_tgd_tflops,
            "qa8_tgi8_tops": self.qa8_tgi8_tops,
            "pqa8_longk_tops": self.pqa8_longk_tops,
            "qmv4_qa8_gbps": self.qmv4_qa8_gbps,
            "qmv4_mxfp4_gbps": self.qmv4_mxfp4_gbps,
            "qmv4_nvfp4_gbps": self.qmv4_nvfp4_gbps,
            "qmv8_int8_gbps": self.qmv8_int8_gbps,
            "qmv4_pqa8_gbps": self.qmv4_pqa8_gbps,
            "m_cross_mxfp4": self.m_cross_mxfp4,
            "m_cross_nvfp4": self.m_cross_nvfp4,
            "m_cross_qa8": self.m_cross_qa8,
            "m_cross_int8": self.m_cross_int8,
            "m_cross_pqa8": self.m_cross_pqa8,
            "submission_mode": self.submission.mode,
            "ops_per_cb_split": self.submission.ops_per_cb_split,
        }


M5_PRO_ROOFLINE_PROFILE = DeviceProfile()


@dataclass(frozen=True, slots=True)
class TacticSelection:
    """Selected kernel specialization, prepass (if any), and dispatch geometry."""

    kernel_name: str
    entry_point: str
    grid: tuple[int, int, int]
    tg: tuple[int, int, int]
    required_threads_per_threadgroup: int
    prepass_kernel: str | None = None
    prepass_entry_point: str | None = None
    prepass_grid: tuple[int, int, int] | None = None
    prepass_tg: tuple[int, int, int] | None = None
    tile: tuple[int, int] | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kernel_name": self.kernel_name,
            "entry_point": self.entry_point,
            "grid": list(self.grid),
            "tg": list(self.tg),
            "required_threads_per_threadgroup": self.required_threads_per_threadgroup,
            "prepass_kernel": self.prepass_kernel,
            "prepass_entry_point": self.prepass_entry_point,
            "tile": list(self.tile) if self.tile is not None else None,
            "reason": self.reason,
        }


def _try_load_grain_catalog() -> dict[str, Any]:
    """Import ``grain.catalog`` when installed so tactic selection validates against registered kernels."""
    try:
        from grain import catalog as grain_catalog

        return dict(grain_catalog.KERNEL_CATALOG)
    except ImportError:
        return {}


def _select_matmul_tile(m: int, precision: str) -> tuple[int, int]:
    """Select M0-verified cooperative-tensor tile ``(TM, TN)`` for ``matmul2d``."""
    if m <= 32:
        return (32, 32)
    if m <= 64:
        return (64, 32)
    if precision == "mxfp4":
        # M0.2: half x MXFP4 inline peaks at 64x64 (23.64 net TF).
        return (64, 64)
    if m <= 256:
        return (64, 64)
    # M0.2: bf16 (32.63 TF) and bf16_int4_tgdequant (25.58 TF) peak at 128x64.
    return (128, 64)


class KernelTacticSelector:
    """Deterministic kernel tactic selector consuming ``grain.catalog`` + M0 roofline rules."""

    def __init__(self, profile: DeviceProfile = M5_PRO_ROOFLINE_PROFILE) -> None:
        self.profile = profile
        self.profile.submission.validate()
        self._grain_catalog = _try_load_grain_catalog()

    def _verify_in_catalog(self, kernel_name: str, entry_point: str) -> None:
        if kernel_name in self._grain_catalog:
            spec = self._grain_catalog[kernel_name]
            if entry_point not in spec.entry_points:
                raise ValueError(
                    f"Entry point {entry_point!r} not registered in grain.catalog[{kernel_name!r}]"
                )

    def select_linear(
        self,
        *,
        precision: str,
        m: int,
        n: int,
        k: int,
        force_qa8_int8: bool = False,
        prefer_qa8_tgi8: bool = False,
    ) -> TacticSelection:
        """Select optimal linear kernel + prepass for ``(precision, M, N, K)``."""
        if m <= 0 or n <= 0 or k <= 0:
            raise ValueError(f"Linear shape (M={m}, N={n}, K={k}) must be positive")
        prec = precision.lower()

        if prec == "bf16":
            tm, tn = _select_matmul_tile(m, "bf16")
            entry = f"gemm_bf16_{tm}x{tn}"
            self._verify_in_catalog("gemm_bf16", entry)
            return TacticSelection(
                kernel_name="gemm_bf16",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=f"M0 BF16 NAX matmul2d ({tm}x{tn})",
            )

        if prec == "fp16":
            tm, tn = _select_matmul_tile(m, "bf16")
            entry = f"gemm_fp16_{tm}x{tn}"
            self._verify_in_catalog("gemm_fp16", entry)
            return TacticSelection(
                kernel_name="gemm_fp16",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=f"M0 FP16 NAX matmul2d ({tm}x{tn})",
            )

        if prec == "mxfp4":
            if m <= self.profile.m_cross_mxfp4:
                bm = _select_qmv_bm(m)
                entry = f"qmv4_mxfp4_bm{bm}"
                self._verify_in_catalog("qmv4_mxfp4", entry)
                return TacticSelection(
                    kernel_name="qmv4_mxfp4",
                    entry_point=entry,
                    grid=(_div_ceil(n, 4), _div_ceil(m, bm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(bm, 4),
                    reason=f"M={m} <= M_cross({self.profile.m_cross_mxfp4}): BW-bound qmv4_mxfp4",
                )
            tm, tn = _select_matmul_tile(m, "mxfp4")
            entry = f"gemm_mxfp4_a16_inline_{tm}x{tn}"
            self._verify_in_catalog("gemm_mxfp4_a16", entry)
            self._verify_in_catalog("act_prescale_half", "act_prescale_half")
            return TacticSelection(
                kernel_name="gemm_mxfp4_a16",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                prepass_kernel="act_prescale_half",
                prepass_entry_point="act_prescale_half",
                prepass_grid=(m, 1, 1),
                prepass_tg=(256, 1, 1),
                tile=(tm, tn),
                reason=(
                    f"M={m} > M_cross({self.profile.m_cross_mxfp4}): W4A16 half x MXFP4 inline "
                    f"+ per-row 2^e prescale (23.64 net TF vs 17.43 W4A4)"
                ),
            )

        if prec in ("int4_qa8", "qa8"):
            if m <= self.profile.m_cross_qa8:
                bm = _select_qmv_bm(m)
                entry = f"qmv4_qa8_bm{bm}"
                self._verify_in_catalog("qmv4_qa8", entry)
                return TacticSelection(
                    kernel_name="qmv4_qa8",
                    entry_point=entry,
                    grid=(_div_ceil(n, 4), _div_ceil(m, bm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(bm, 4),
                    reason=f"M={m} <= M_cross({self.profile.m_cross_qa8}): qmv4_qa8 (275.1 GB/s M0 peak)",
                )
            tm, tn = _select_matmul_tile(m, "qa8")
            if force_qa8_int8:
                entry = f"gemm_qa8_{tm}x{tn}"
                self._verify_in_catalog("gemm_qa8", entry)
                self._verify_in_catalog("act_quant_int8_g64", "act_quant_int8_g64")
                return TacticSelection(
                    kernel_name="gemm_qa8",
                    entry_point=entry,
                    grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    prepass_kernel="act_quant_int8_g64",
                    prepass_entry_point="act_quant_int8_g64",
                    prepass_grid=(_div_ceil(k, 64), m, 1),
                    prepass_tg=(128, 1, 1),
                    tile=(tm, tn),
                    reason="Explicit force_qa8_int8: act_quant_int8_g64 + gemm_qa8",
                )
            if prefer_qa8_tgi8:
                entry = f"gemm_qa8_tgi8_{tm}x{tn}"
                self._verify_in_catalog("gemm_qa8_tgi8", entry)
                self._verify_in_catalog("act_quant_int8_g64", "act_quant_int8_g64")
                return TacticSelection(
                    kernel_name="gemm_qa8_tgi8",
                    entry_point=entry,
                    grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    prepass_kernel="act_quant_int8_g64",
                    prepass_entry_point="act_quant_int8_g64",
                    prepass_grid=(_div_ceil(k, 64), m, 1),
                    prepass_tg=(128, 1, 1),
                    tile=(tm, tn),
                    reason=(
                        f"M={m} > M_cross({self.profile.m_cross_qa8}): staged TG-int8 NAX "
                        f"act_quant_int8_g64 + gemm_qa8_tgi8 ({tm}x{tn})"
                    ),
                )
            entry = f"gemm_bf16_int4_tgdequant_{tm}x{tn}"
            self._verify_in_catalog("gemm_bf16_int4", entry)
            return TacticSelection(
                kernel_name="gemm_bf16_int4",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=(
                    f"M={m} > M_cross({self.profile.m_cross_qa8}): M0-optimal bf16_int4_tgd "
                    f"(25.58 net TF vs 8.93 g64-looped QA8)"
                ),
            )

        if prec in ("w8a8_int8", "int8"):
            if m <= self.profile.m_cross_int8:
                bm = _select_qmv_bm(m)
                entry = f"qmv8_int8_bm{bm}"
                self._verify_in_catalog("qmv8_int8", entry)
                return TacticSelection(
                    kernel_name="qmv8_int8",
                    entry_point=entry,
                    grid=(_div_ceil(n, 4), _div_ceil(m, bm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(bm, 4),
                    reason=f"M={m} <= M_cross({self.profile.m_cross_int8}): BW-bound qmv8_int8",
                )
            tm, tn = _select_matmul_tile(m, "w8a8_int8")
            entry = f"gemm_w8a8_int8_{tm}x{tn}"
            self._verify_in_catalog("gemm_w8a8_int8", entry)
            self._verify_in_catalog("act_quant_int8_per_row", "act_quant_int8_per_row")
            return TacticSelection(
                kernel_name="gemm_w8a8_int8",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                prepass_kernel="act_quant_int8_per_row",
                prepass_entry_point="act_quant_int8_per_row",
                prepass_grid=(m, 1, 1),
                prepass_tg=(256, 1, 1),
                tile=(tm, tn),
                reason=(
                    f"M={m} > M_cross({self.profile.m_cross_int8}): long-K W8A8 INT8 "
                    f"act_quant_int8_per_row + gemm_w8a8_int8 ({tm}x{tn}, 63.84 TOPS Apple10 NAX)"
                ),
            )

        if prec == "pqa8":
            if m <= self.profile.m_cross_pqa8:
                bm = _select_qmv_bm(m)
                entry = f"qmv4_pqa8_bm{bm}"
                self._verify_in_catalog("qmv4_pqa8", entry)
                return TacticSelection(
                    kernel_name="qmv4_pqa8",
                    entry_point=entry,
                    grid=(_div_ceil(n, 4), _div_ceil(m, bm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(bm, 4),
                    reason=f"M={m} <= M_cross({self.profile.m_cross_pqa8}): BW-bound qmv4_pqa8",
                )
            tm, tn = _select_matmul_tile(m, "pqa8")
            entry = f"gemm_w4a8_longk_{tm}x{tn}"
            self._verify_in_catalog("gemm_w4a8_longk", entry)
            self._verify_in_catalog("act_quant_int8_per_row", "act_quant_int8_per_row")
            return TacticSelection(
                kernel_name="gemm_w4a8_longk",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                prepass_kernel="act_quant_int8_per_row",
                prepass_entry_point="act_quant_int8_per_row",
                prepass_grid=(m, 1, 1),
                prepass_tg=(256, 1, 1),
                tile=(tm, tn),
                reason=(
                    f"M={m} > M_cross({self.profile.m_cross_pqa8}): progressive W4A8 PQA8 "
                    f"act_quant_int8_per_row + gemm_w4a8_longk ({tm}x{tn})"
                ),
            )

        if prec == "nvfp4":
            if m <= self.profile.m_cross_nvfp4:
                bm = min(_select_qmv_bm(m), 4)
                entry = f"qmv4_nvfp4_bm{bm}"
                self._verify_in_catalog("nvfp4_w4a16", entry)
                return TacticSelection(
                    kernel_name="nvfp4_w4a16",
                    entry_point=entry,
                    grid=(_div_ceil(n, 4), _div_ceil(m, bm), 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(bm, 4),
                    reason=(
                        f"M={m} <= M_cross({self.profile.m_cross_nvfp4}): lossless W4A16 "
                        f"NVFP4 decode {entry} (E2M1 x E4M3 g16 x global_scale)"
                    ),
                )
            tm, tn = (64, 64) if m <= 256 else (128, 64)
            entry = f"gemm_nvfp4_w4a16_{tm}x{tn}"
            self._verify_in_catalog("nvfp4_w4a16", entry)
            return TacticSelection(
                kernel_name="nvfp4_w4a16",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=(
                    f"M={m} > M_cross({self.profile.m_cross_nvfp4}): lossless custom-MSL "
                    f"W4A16 NVFP4 TG-BF16 matmul2d ({tm}x{tn})"
                ),
            )

        if prec == "mxfp8":
            tm, tn = _select_matmul_tile(m, "mxfp4")
            entry = f"gemm_mxfp8_a8_{tm}x{tn}"
            self._verify_in_catalog("gemm_mxfp8_a8", entry)
            self._verify_in_catalog("act_pack_mxfp8", "act_pack_mxfp8")
            return TacticSelection(
                kernel_name="gemm_mxfp8_a8",
                entry_point=entry,
                grid=(_div_ceil(n, tn), _div_ceil(m, tm), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                prepass_kernel="act_pack_mxfp8",
                prepass_entry_point="act_pack_mxfp8",
                prepass_grid=(_div_ceil(k, 32), m, 1),
                prepass_tg=(128, 1, 1),
                tile=(tm, tn),
                reason=f"OCP MXFP8 x MXFP8 ({tm}x{tn})",
            )

        raise ValueError(f"Unsupported linear precision: {precision!r}")

    def select_attention(
        self,
        *,
        total_query_tokens: int,
        num_q_heads: int,
        head_dim: int,
        kv_precision: str = "bf16",
        is_mixed: bool = False,
    ) -> TacticSelection:
        """Select adaptive paged/flash GQA attention kernel for ``total_query_tokens``."""
        if total_query_tokens <= 0 or num_q_heads <= 0 or head_dim <= 0:
            raise ValueError("Attention dimensions must be positive")
        kv_suffix = kv_precision.strip().lower()
        if kv_suffix == "4o6kv":
            kv_suffix = "4o6"
        if kv_suffix not in ("bf16", "fp8", "4o6", "int8"):
            raise ValueError(
                f"Unsupported KV cache precision: {kv_precision!r} "
                f"(expected one of 'bf16', 'fp8', '4o6', 'int8')"
            )
        if kv_suffix == "4o6" and head_dim % 16 != 0:
            raise ValueError(
                f"4o6kv requires head_dim divisible by block size 16, got head_dim={head_dim}"
            )
        if not is_mixed and total_query_tokens == 1:
            entry = f"paged_decode_{kv_suffix}"
            if kv_suffix in ("bf16", "fp8"):
                self._verify_in_catalog("paged_decode", entry)
            return TacticSelection(
                kernel_name="paged_decode",
                entry_point=entry,
                grid=(num_q_heads, 1, 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                reason=f"M=1 decode ({kv_suffix} KV): split-KV {entry}",
            )
        if is_mixed or total_query_tokens < 256:
            entry = f"paged_extend_{kv_suffix}"
            if kv_suffix in ("bf16", "fp8"):
                self._verify_in_catalog("paged_extend", entry)
            return TacticSelection(
                kernel_name="paged_extend",
                entry_point=entry,
                grid=(num_q_heads, _div_ceil(total_query_tokens, 8), 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                reason=f"M={total_query_tokens} (< 256 or mixed, {kv_suffix} KV): zero-gather {entry}",
            )
        entry = f"flash_prefill_nax_{kv_suffix}"
        if kv_suffix in ("bf16", "fp8"):
            self._verify_in_catalog("flash_prefill_nax", entry)
        return TacticSelection(
            kernel_name="flash_prefill_nax",
            entry_point=entry,
            grid=(num_q_heads, _div_ceil(total_query_tokens, 64), 1),
            tg=(128, 1, 1),
            required_threads_per_threadgroup=128,
            reason=f"M={total_query_tokens} >= 256 ({kv_suffix} KV): fused NAX {entry}",
        )

    def select_moe(
        self,
        *,
        precision: str,
        total_tokens: int,
        num_experts: int,
        top_k: int,
        out_features: int,
        in_features: int,
        is_fc2: bool = False,
    ) -> TacticSelection:
        """Select grouped MoE kernel + prepass based on effective tokens per active expert."""
        if (
            total_tokens <= 0
            or num_experts <= 0
            or top_k <= 0
            or top_k > num_experts
            or out_features <= 0
            or in_features <= 0
        ):
            raise ValueError(
                f"Invalid MoE shape: total_tokens={total_tokens}, num_experts={num_experts}, "
                f"top_k={top_k}, out_features={out_features}, in_features={in_features}"
            )
        prec = precision.strip().lower()
        active_assignments = total_tokens * top_k
        m_eff = max(1, _div_ceil(active_assignments, num_experts))
        stage_tag = "fc2_scatter" if is_fc2 else "fc1_gate_up"

        if prec == "mxfp4":
            if m_eff <= self.profile.m_cross_mxfp4:
                entry = "moe_mxfp4_decode_bm1"
                self._verify_in_catalog("moe_mxfp4", entry)
                return TacticSelection(
                    kernel_name="moe_mxfp4",
                    entry_point=entry,
                    grid=(_div_ceil(out_features, 4), active_assignments, 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(1, 4),
                    reason=(
                        f"MoE {stage_tag} m_eff={m_eff} <= M_cross({self.profile.m_cross_mxfp4}): "
                        f"BW-bound grouped tensor_inline {entry}"
                    ),
                )
            tm, tn = _select_matmul_tile(m_eff, "mxfp4")
            entry = "moe_mxfp4_prefill"
            self._verify_in_catalog("moe_mxfp4", entry)
            return TacticSelection(
                kernel_name="moe_mxfp4",
                entry_point=entry,
                grid=(_div_ceil(out_features, tn), _div_ceil(m_eff, tm), num_experts),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=(
                    f"MoE {stage_tag} m_eff={m_eff} > M_cross({self.profile.m_cross_mxfp4}): "
                    f"grouped MXFP4 prefill ({entry})"
                ),
            )

        if prec == "pqa8":
            if m_eff <= self.profile.m_cross_pqa8:
                entry = "moe_w4a8_longk_decode"
                self._verify_in_catalog("moe_w4a8_longk", entry)
                return TacticSelection(
                    kernel_name="moe_w4a8_longk",
                    entry_point=entry,
                    grid=(_div_ceil(out_features, 4), active_assignments, 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(1, 4),
                    reason=(
                        f"MoE {stage_tag} m_eff={m_eff} <= M_cross({self.profile.m_cross_pqa8}): "
                        f"BW-bound grouped {entry}"
                    ),
                )
            tm, tn = _select_matmul_tile(m_eff, "pqa8")
            entry = "moe_w4a8_longk_prefill"
            self._verify_in_catalog("moe_w4a8_longk", entry)
            self._verify_in_catalog("act_quant_int8_per_row", "act_quant_int8_per_row")
            return TacticSelection(
                kernel_name="moe_w4a8_longk",
                entry_point=entry,
                grid=(_div_ceil(out_features, tn), _div_ceil(m_eff, tm), num_experts),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                prepass_kernel="act_quant_int8_per_row",
                prepass_entry_point="act_quant_int8_per_row",
                prepass_grid=(active_assignments, 1, 1),
                prepass_tg=(256, 1, 1),
                tile=(tm, tn),
                reason=(
                    f"MoE {stage_tag} m_eff={m_eff} > M_cross({self.profile.m_cross_pqa8}): "
                    f"grouped long-K PQA8 W4A8 ({entry})"
                ),
            )

        if prec == "nvfp4":
            if m_eff <= self.profile.m_cross_nvfp4:
                entry = "moe_nvfp4_qmv"
                self._verify_in_catalog("moe_nvfp4", entry)
                return TacticSelection(
                    kernel_name="moe_nvfp4",
                    entry_point=entry,
                    grid=(_div_ceil(out_features, 4), active_assignments, 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(1, 4),
                    reason=(
                        f"MoE {stage_tag} m_eff={m_eff} <= M_cross({self.profile.m_cross_nvfp4}): "
                        f"BW-bound lossless grouped moe_nvfp4_qmv"
                    ),
                )
            tm, tn = _select_matmul_tile(m_eff, "nvfp4")
            entry = f"moe_nvfp4_w4a16_{tm}x{tn}"
            self._verify_in_catalog("moe_nvfp4", entry)
            return TacticSelection(
                kernel_name="moe_nvfp4",
                entry_point=entry,
                grid=(_div_ceil(out_features, tn), _div_ceil(m_eff, tm), num_experts),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=(
                    f"MoE {stage_tag} m_eff={m_eff} > M_cross({self.profile.m_cross_nvfp4}): "
                    f"lossless grouped NVFP4 W4A16 ({tm}x{tn})"
                ),
            )

        if prec in ("qa8", "int4_qa8"):
            if m_eff <= self.profile.m_cross_qa8:
                entry = "moe_qa8_qmv"
                self._verify_in_catalog("moe_qa8", entry)
                return TacticSelection(
                    kernel_name="moe_qa8",
                    entry_point=entry,
                    grid=(_div_ceil(out_features, 4), active_assignments, 1),
                    tg=(128, 1, 1),
                    required_threads_per_threadgroup=128,
                    tile=(1, 4),
                    reason=f"MoE {stage_tag} m_eff={m_eff} <= M_cross({self.profile.m_cross_qa8}): moe_qa8_qmv",
                )
            tm, tn = _select_matmul_tile(m_eff, "qa8")
            entry = f"moe_qa8_bf16_tgd_{tm}x{tn}"
            self._verify_in_catalog("moe_qa8", entry)
            return TacticSelection(
                kernel_name="moe_qa8",
                entry_point=entry,
                grid=(_div_ceil(out_features, tn), _div_ceil(m_eff, tm), num_experts),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=f"MoE {stage_tag} m_eff={m_eff} > M_cross({self.profile.m_cross_qa8}): {entry}",
            )

        if prec == "bf16":
            tm, tn = _select_matmul_tile(m_eff, "bf16")
            entry = f"moe_bf16_{tm}x{tn}"
            self._verify_in_catalog("moe_bf16", entry)
            return TacticSelection(
                kernel_name="moe_bf16",
                entry_point=entry,
                grid=(_div_ceil(out_features, tn), _div_ceil(m_eff, tm), num_experts),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                tile=(tm, tn),
                reason=f"MoE {stage_tag} BF16 grouped matmul2d ({tm}x{tn})",
            )

        raise ValueError(f"Unsupported MoE precision: {precision!r}")

    def select_sliding_sink_attention(
        self,
        *,
        total_query_tokens: int,
        num_q_heads: int,
        head_dim: int,
        sliding_window: int | None = None,
        has_sinks: bool = True,
        kv_precision: str = "bf16",
        is_mixed: bool = False,
    ) -> TacticSelection:
        """Select sliding-window and/or learned-sink paged/flash attention tactic.

        Preserves the long-context invariant (``PLAN.md`` §1 Invariant #1): sliding-window
        and sink layers always dispatch to bounded-window sink-aware kernels and never fall
        back to unwindowed dense full-context scans.
        """
        if total_query_tokens <= 0 or num_q_heads <= 0 or head_dim <= 0:
            raise ValueError("Attention dimensions must be positive")
        if sliding_window is not None and sliding_window <= 0:
            raise ValueError(f"sliding_window must be positive when set, got {sliding_window}")

        kv_suffix = kv_precision.strip().lower()
        if kv_suffix == "4o6kv":
            kv_suffix = "4o6"
        if kv_suffix not in ("bf16", "fp8", "4o6", "int8"):
            raise ValueError(
                f"Unsupported KV cache precision: {kv_precision!r} "
                f"(expected one of 'bf16', 'fp8', '4o6', 'int8')"
            )
        if kv_suffix == "4o6" and head_dim % 16 != 0:
            raise ValueError(
                f"4o6kv requires head_dim divisible by block size 16, got head_dim={head_dim}"
            )

        if sliding_window is None and not has_sinks:
            return self.select_attention(
                total_query_tokens=total_query_tokens,
                num_q_heads=num_q_heads,
                head_dim=head_dim,
                kv_precision=kv_suffix,
                is_mixed=is_mixed,
            )

        if sliding_window is not None and has_sinks:
            mode_desc = f"window={sliding_window} + sinks"
        elif sliding_window is not None:
            mode_desc = f"window={sliding_window}"
        else:
            mode_desc = "full causal + sinks"

        kernel_name = "sliding_sink_attn"
        if not is_mixed and total_query_tokens == 1:
            entry = f"sliding_sink_decode_{kv_suffix}"
            if kv_suffix in ("bf16", "fp8", "4o6"):
                self._verify_in_catalog(kernel_name, entry)
            return TacticSelection(
                kernel_name=kernel_name,
                entry_point=entry,
                grid=(num_q_heads, 1, 1),
                tg=(128, 1, 1),
                required_threads_per_threadgroup=128,
                reason=f"M=1 decode ({mode_desc}, {kv_suffix} KV): {entry}",
            )
        entry = f"sliding_sink_extend_{kv_suffix}"
        if kv_suffix in ("bf16", "fp8", "4o6"):
            self._verify_in_catalog(kernel_name, entry)
        return TacticSelection(
            kernel_name=kernel_name,
            entry_point=entry,
            grid=(num_q_heads, _div_ceil(total_query_tokens, 8), 1),
            tg=(128, 1, 1),
            required_threads_per_threadgroup=128,
            reason=f"M={total_query_tokens} ({mode_desc}, {kv_suffix} KV): {entry}",
        )


def compute_kernel_source_hash(kernel_name: str, *, explicit_source: str | bytes | None = None) -> str:
    """Compute SHA-256 over preprocessed MSL 4.1 kernel source (via ``grain`` if present)."""
    if explicit_source is not None:
        raw = explicit_source.encode("utf-8") if isinstance(explicit_source, str) else explicit_source
        return hashlib.sha256(raw).hexdigest()
    try:
        from grain import catalog as grain_catalog
        from grain import specialize as grain_specialize

        if kernel_name in grain_catalog.KERNEL_CATALOG:
            src = grain_specialize.preprocess_msl(grain_catalog.kernel_path(kernel_name))
            return hashlib.sha256(src.encode("utf-8")).hexdigest()
    except ImportError:
        pass
    # Deterministic fallback hash over canonical symbolic kernel identity when source is external.
    return hashlib.sha256(f"grain-symbolic-kernel:{kernel_name}".encode("utf-8")).hexdigest()


def compute_compile_cache_key(
    *,
    kernel_name: str,
    entry_point: str,
    required_threads_per_threadgroup: int,
    device: DeviceProfile = M5_PRO_ROOFLINE_PROFILE,
    compiler_options: tuple[str, ...] = (),
    source_hash: str | None = None,
) -> str:
    """Content-addressed SHA-256 compile/tuning key folding source, options, MSL 4.1, and device."""
    resolved_src_hash = source_hash or compute_kernel_source_hash(kernel_name)
    payload = {
        "schema": "superalloy-compile-key-v1",
        "kernel_name": kernel_name,
        "entry_point": entry_point,
        "source_sha256": resolved_src_hash,
        "compiler_options": list(compiler_options),
        "msl_version": device.msl_version,
        "required_threads_per_threadgroup": required_threads_per_threadgroup,
        "device_identity": device.hardware_identity,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TuningCache:
    """Explicit path-based deterministic compile/tuning cache (zero env-var lookups)."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._memory: dict[str, dict[str, Any]] = {}

    def get(self, key: str) -> dict[str, Any] | None:
        if key in self._memory:
            return dict(self._memory[key])
        if self.cache_dir is not None:
            p = self.cache_dir / f"{key}.json"
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                self._memory[key] = data
                return dict(data)
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        self._memory[key] = dict(value)
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            p = self.cache_dir / f"{key}.json"
            p.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "DEFAULT_OPS_PER_CB_SPLIT",
    "DEFAULT_SUBMISSION_MODE",
    "DeviceProfile",
    "KernelTacticSelector",
    "M5_PRO_ROOFLINE_PROFILE",
    "MSL_LANGUAGE_VERSION_4_1",
    "SubmissionPolicy",
    "TacticSelection",
    "TuningCache",
    "compute_compile_cache_key",
    "compute_kernel_source_hash",
]
