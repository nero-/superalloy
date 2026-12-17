"""Strict, recipe-free real-checkpoint loaders and canonical weight packers for ``smelt``.

Supports:
- HuggingFace ``.safetensors`` (single-file and sharded ``model.safetensors.index.json``),
- ``mlx-community`` affine 4-bit/8-bit lossless intake (pure Python/NumPy, zero ``mlx`` dep),
- GGUF v2/v3 lossless ``Q4_0`` / ``Q4_1`` / ``Q8_0`` / ``Q4_K`` / ``Q5_K`` intake (hard refusal
  on 16-wide ``Q6_K`` / ``Q3_K`` / ``Q2_K`` and unsupported IQ types),
- NVIDIA ModelOpt / ``compressed-tensors`` lossless ``NVFP4`` (+ ``CSF``) intake,
- OpenAI ``gpt-oss`` / AMD Quark / ``local-inference-lab`` lossless OCP ``MXFP4`` (+ ``CSF``) intake,
- Declarative export-time ``CheckpointOverlay`` (``#475`` / ``#802``) carrier+overlay views,
- Canonical Apple10 Metal 4 packers: ``W8A8``, ``PQA8``, ``MXFP4``, ``NVFP4``, ``QA8``, ``PackedBlockInt8``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from smelt.preparation.loaders.gguf import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_REFUSED_16WIDE_TYPES,
    GGUF_SUPPORTED_QUANT_TYPES,
    GGUF_SUPPORTED_VERSIONS,
    GGUF_UNQUANTIZED_TYPES,
    GgufLoader,
    GgufQuantType,
    GgufRepackedTensor,
    GgufTensorInfo,
    GgufValueType,
    UnsupportedGgufQuantError,
    open_gguf,
    repack_gguf_q4_0,
    repack_gguf_q4_1,
    repack_gguf_q4_k,
    repack_gguf_q5_k,
    repack_gguf_q8_0,
    unpack_gguf_q4_0,
    unpack_gguf_q4_1,
    unpack_gguf_q4_k,
    unpack_gguf_q5_k,
)
from smelt.preparation.loaders.mlx_affine import (
    MLX_LOSSLESS_BITS,
    MLX_PROMOTABLE_BITS,
    MLX_SUPPORTED_GROUP_SIZES,
    MlxAffineLoader,
    MlxQuantLayerSpec,
    MlxRepackedLayer,
    UnsupportedMlxQuantError,
    dequantize_mlx_affine_reference_fp64,
    extract_mlx_quant_config,
    is_mlx_affine_config,
    open_mlx_affine,
    unpack_mlx_u32_bits,
)
from smelt.preparation.loaders.mxfp4_quark import (
    MXFP4_BLOCK_BYTES,
    MXFP4_GROUP_SIZE,
    MXFP4_VARIANT_CSF,
    MXFP4_VARIANT_GPT_OSS,
    MXFP4_VARIANT_QUARK,
    Mxfp4CheckpointLoader,
    Mxfp4LayerSpec,
    Mxfp4RepackedLayer,
    PackedMxfp4MoE,
    dequantize_mxfp4_tensor,
    detect_mxfp4_checkpoint_variant,
    open_mxfp4_checkpoint,
    repack_mxfp4_to_metal4,
)
from smelt.preparation.loaders.nvfp4_modelopt import (
    DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR,
    FP4_E2M1_MAX,
    FP8_E4M3_LUT,
    FP8_E4M3_MAX,
    MTP_SIDECAR_CANDIDATES,
    MXFP8_GROUP_SIZE,
    NVFP4_GROUP_SIZE,
    Mxfp8LayerSpec,
    Nvfp4ConversionRefusedError,
    Nvfp4LayerSpec,
    Nvfp4ModelOptLoader,
    Nvfp4RepackedLayer,
    PackedNvfp4,
    dequantize_nvfp4,
    e4m3_to_fp64,
    is_nvfp4_modelopt_checkpoint,
    open_nvfp4_modelopt,
    pack_nvfp4,
    quantize_fp8_e4m3,
    refuse_nvfp4_to_affine_conversion,
    repack_nvfp4_to_metal4,
)
from smelt.preparation.loaders.quant_pack import (
    FP4_E2M1_LUT,
    PQA8_PROTECTIVE_MAX,
    PackedBlockInt8,
    PackedMxfp4,
    PackedPqa8,
    PackedQa8,
    PackedW8A8,
    bf16_u16_to_f32,
    dequantize_block_int8,
    dequantize_fp4_e2m1,
    dequantize_mxfp4,
    dequantize_pqa8,
    dequantize_qa8_signed,
    dequantize_w8a8_int8,
    f32_to_bf16_u16,
    pack_block_int8,
    pack_mxfp4,
    pack_nibbles_even_low,
    pack_pqa8,
    pack_qa8_from_signed_nibbles,
    pack_qa8_signed,
    pack_w8a8_int8,
    quantize_fp4_e2m1,
    split_qa8_g128_to_g64,
    ue8m0_to_fp64,
    unpack_nibbles_even_low,
    unpack_pqa8_int8,
    unsigned_to_signed_qa8,
)
from smelt.preparation.loaders.safetensors_hf import (
    AUXILIARY_FILE_NAMES,
    SAFETENSORS_DTYPE_ITEMSIZE,
    SAFETENSORS_STANDARD_HEADER_CAP_BYTES,
    HFSafetensorsLoader,
    LoadedTensorMeta,
    discover_auxiliary_files,
    open_hf_safetensors,
    validate_safetensors_header,
)
from smelt.preparation.persistent import CheckpointContractError
from smelt.quant.csf import detect_csf_encoding

_OVERLAY_EXPORTS: frozenset[str] = frozenset(
    {
        "OVERLAY_SCHEMA_V1",
        "SUPPORTED_OVERLAY_SCHEMAS",
        "CheckpointOverlayLoader",
        "CheckpointOverlaySpec",
        "OverlayContractError",
        "OverlayEntry",
        "compute_file_sha256",
        "open_checkpoint_overlay",
    }
)


def __getattr__(name: str) -> Any:
    if name == "overlay":
        from smelt.preparation import overlay as _overlay

        return _overlay
    if name in _OVERLAY_EXPORTS:
        from smelt.preparation import overlay as _overlay

        return getattr(_overlay, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class CheckpointFormat(str, Enum):
    """Detected real-checkpoint container / quantization format."""

    HF_SAFETENSORS = "hf_safetensors"
    MLX_AFFINE = "mlx_affine"
    GGUF = "gguf"
    NVFP4_MODELOPT = "nvfp4_modelopt"
    MXFP4_QUARK = "mxfp4_quark"
    MXFP4_GPT_OSS = "mxfp4_gpt_oss"
    MXFP4_CSF = "mxfp4_csf"


@dataclass(frozen=True, slots=True)
class CheckpointInspection:
    """Header-only inspection summary for any supported checkpoint path."""

    format: CheckpointFormat
    root: Path
    files: tuple[Path, ...]
    tensor_count: int
    total_payload_bytes: int
    tensors: tuple[LoadedTensorMeta, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    auxiliary_files: dict[str, Path] = field(default_factory=dict)
    quantization: dict[str, Any] = field(default_factory=dict)


def _file_has_gguf_magic(path: Path) -> bool:
    if path.stat().st_size < 4:
        return False
    with path.open("rb") as f:
        return f.read(4) == GGUF_MAGIC


def inspect_checkpoint(path: str | Path) -> CheckpointInspection:
    """Detect checkpoint format and inspect headers lazily without loading tensor payloads."""
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {root}")

    if root.is_file():
        if root.suffix.lower() == ".gguf" or _file_has_gguf_magic(root):
            return _inspect_gguf_file(root)
        return _inspect_safetensors_path(root)

    # Directory path
    has_st = (root / "model.safetensors.index.json").is_file() or any(root.glob("*.safetensors"))
    if has_st:
        return _inspect_safetensors_path(root)

    gguf_files = sorted(root.glob("*.gguf"))
    if len(gguf_files) == 1:
        return _inspect_gguf_file(gguf_files[0])
    if len(gguf_files) > 1:
        raise CheckpointContractError(
            f"{root}: found {len(gguf_files)} .gguf files; pass the specific .gguf file path"
        )
    raise CheckpointContractError(
        f"No .safetensors or .gguf checkpoint files found under {root}"
    )


def _inspect_gguf_file(path: Path) -> CheckpointInspection:
    with GgufLoader(path, strict_quant_check=False) as loader:
        metas = tuple(loader.iter_tensor_meta())
        hist = loader.quant_type_histogram()
        unsupported = sorted(
            qname
            for qname in hist
            if GgufQuantType[qname] not in GGUF_UNQUANTIZED_TYPES
            and GgufQuantType[qname] not in GGUF_SUPPORTED_QUANT_TYPES
        )
        return CheckpointInspection(
            format=CheckpointFormat.GGUF,
            root=path,
            files=(path,),
            tensor_count=len(metas),
            total_payload_bytes=loader.total_payload_bytes(),
            tensors=metas,
            metadata=dict(loader.metadata),
            config={},
            auxiliary_files=discover_auxiliary_files(path.parent),
            quantization={
                "gguf_version": loader.version,
                "alignment": loader.alignment,
                "quant_types": hist,
                "supported": len(unsupported) == 0,
                "unsupported_quant_types": unsupported,
            },
        )


def _inspect_safetensors_path(path: Path) -> CheckpointInspection:
    with open_hf_safetensors(path) as loader:
        metas = tuple(loader.iter_tensor_meta())
        meta_map = {m.name: m for m in metas}
        names = tuple(meta_map.keys())
        csf_enc = detect_csf_encoding(loader.config, names)

        if is_nvfp4_modelopt_checkpoint(loader.config, names):
            fmt = CheckpointFormat.NVFP4_MODELOPT
        else:
            mxfp4_variant = detect_mxfp4_checkpoint_variant(loader.config, names, meta_map)
            if mxfp4_variant == MXFP4_VARIANT_CSF:
                fmt = CheckpointFormat.MXFP4_CSF
            elif mxfp4_variant == MXFP4_VARIANT_GPT_OSS:
                fmt = CheckpointFormat.MXFP4_GPT_OSS
            elif mxfp4_variant == MXFP4_VARIANT_QUARK:
                fmt = CheckpointFormat.MXFP4_QUARK
            elif is_mlx_affine_config(loader.config):
                fmt = CheckpointFormat.MLX_AFFINE
            else:
                fmt = CheckpointFormat.HF_SAFETENSORS

        qcfg = extract_mlx_quant_config(loader.config) or {}
        dtype_hist: dict[str, int] = {}
        for meta in metas:
            dtype_hist[meta.dtype] = dtype_hist.get(meta.dtype, 0) + 1
        quant_summary: dict[str, Any] = {
            "dtypes": dict(sorted(dtype_hist.items())),
        }
        if qcfg:
            quant_summary["quantization_config"] = qcfg
        if csf_enc is not None:
            quant_summary["csf_encoding"] = csf_enc
        return CheckpointInspection(
            format=fmt,
            root=loader.root,
            files=loader.shard_files,
            tensor_count=len(metas),
            total_payload_bytes=loader.total_payload_bytes(),
            tensors=metas,
            metadata=dict(loader.metadata),
            config=dict(loader.config),
            auxiliary_files=dict(loader.auxiliary_files),
            quantization=quant_summary,
        )


__all__ = [
    "AUXILIARY_FILE_NAMES",
    "CheckpointFormat",
    "CheckpointInspection",
    "CheckpointOverlayLoader",
    "CheckpointOverlaySpec",
    "DEFAULT_NVFP4_OUTER_SCALE_DENOMINATOR",
    "FP4_E2M1_LUT",
    "FP4_E2M1_MAX",
    "FP8_E4M3_LUT",
    "FP8_E4M3_MAX",
    "GGUF_DEFAULT_ALIGNMENT",
    "GGUF_MAGIC",
    "GGUF_REFUSED_16WIDE_TYPES",
    "GGUF_SUPPORTED_QUANT_TYPES",
    "GGUF_SUPPORTED_VERSIONS",
    "GGUF_UNQUANTIZED_TYPES",
    "GgufLoader",
    "GgufQuantType",
    "GgufRepackedTensor",
    "GgufTensorInfo",
    "GgufValueType",
    "HFSafetensorsLoader",
    "LoadedTensorMeta",
    "MLX_LOSSLESS_BITS",
    "MLX_PROMOTABLE_BITS",
    "MLX_SUPPORTED_GROUP_SIZES",
    "MTP_SIDECAR_CANDIDATES",
    "MXFP4_BLOCK_BYTES",
    "MXFP4_GROUP_SIZE",
    "MXFP4_VARIANT_CSF",
    "MXFP4_VARIANT_GPT_OSS",
    "MXFP4_VARIANT_QUARK",
    "MXFP8_GROUP_SIZE",
    "MlxAffineLoader",
    "MlxQuantLayerSpec",
    "MlxRepackedLayer",
    "Mxfp4CheckpointLoader",
    "Mxfp4LayerSpec",
    "Mxfp4RepackedLayer",
    "Mxfp8LayerSpec",
    "NVFP4_GROUP_SIZE",
    "Nvfp4ConversionRefusedError",
    "Nvfp4LayerSpec",
    "Nvfp4ModelOptLoader",
    "Nvfp4RepackedLayer",
    "OVERLAY_SCHEMA_V1",
    "OverlayContractError",
    "OverlayEntry",
    "PQA8_PROTECTIVE_MAX",
    "PackedBlockInt8",
    "PackedMxfp4",
    "PackedMxfp4MoE",
    "PackedNvfp4",
    "PackedPqa8",
    "PackedQa8",
    "PackedW8A8",
    "SAFETENSORS_DTYPE_ITEMSIZE",
    "SAFETENSORS_STANDARD_HEADER_CAP_BYTES",
    "SUPPORTED_OVERLAY_SCHEMAS",
    "UnsupportedGgufQuantError",
    "UnsupportedMlxQuantError",
    "bf16_u16_to_f32",
    "compute_file_sha256",
    "dequantize_block_int8",
    "dequantize_fp4_e2m1",
    "dequantize_mlx_affine_reference_fp64",
    "dequantize_mxfp4",
    "dequantize_mxfp4_tensor",
    "dequantize_nvfp4",
    "dequantize_pqa8",
    "dequantize_qa8_signed",
    "dequantize_w8a8_int8",
    "detect_mxfp4_checkpoint_variant",
    "discover_auxiliary_files",
    "e4m3_to_fp64",
    "extract_mlx_quant_config",
    "f32_to_bf16_u16",
    "inspect_checkpoint",
    "is_mlx_affine_config",
    "is_nvfp4_modelopt_checkpoint",
    "mxfp4_quark",
    "nvfp4_modelopt",
    "open_checkpoint_overlay",
    "open_gguf",
    "open_hf_safetensors",
    "open_mlx_affine",
    "open_mxfp4_checkpoint",
    "open_nvfp4_modelopt",
    "overlay",
    "pack_block_int8",
    "pack_mxfp4",
    "pack_nibbles_even_low",
    "pack_nvfp4",
    "pack_pqa8",
    "pack_qa8_from_signed_nibbles",
    "pack_qa8_signed",
    "pack_w8a8_int8",
    "quantize_fp4_e2m1",
    "quantize_fp8_e4m3",
    "refuse_nvfp4_to_affine_conversion",
    "repack_gguf_q4_0",
    "repack_gguf_q4_1",
    "repack_gguf_q4_k",
    "repack_gguf_q5_k",
    "repack_gguf_q8_0",
    "repack_mxfp4_to_metal4",
    "repack_nvfp4_to_metal4",
    "split_qa8_g128_to_g64",
    "ue8m0_to_fp64",
    "unpack_gguf_q4_0",
    "unpack_gguf_q4_1",
    "unpack_gguf_q4_k",
    "unpack_gguf_q5_k",
    "unpack_mlx_u32_bits",
    "unpack_nibbles_even_low",
    "unpack_pqa8_int8",
    "unsigned_to_signed_qa8",
    "validate_safetensors_header",
]
