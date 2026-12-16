"""Phase A pure-NumPy lossless CSF (Compressed Scale Format) codec & auto-detector.

Bit-exact implementation of ``csf_32x2_v1`` and legacy 16-row slab ``csf`` for
8-bit FP4 block-scale planes (OCP MXFP4 ``UE8M0`` with ``offset_bits=1``,
``W=2``, ``base in 0..254``; NVIDIA NVFP4 ``E4M3`` with ``offset_bits=4``,
``W=16``, ``base in 0..240``).

Zero PyTorch or CUDA dependencies: pure integer NumPy arithmetic guarantees
100% bit-exact round-trip reconstruction (``np.testing.assert_array_equal``).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

CSF_ENCODING_32X2_V1: str = "csf_32x2_v1"
CSF_ENCODING_SLAB: str = "csf"
CSF_SUPPORTED_ENCODINGS: frozenset[str] = frozenset({CSF_ENCODING_32X2_V1, CSF_ENCODING_SLAB})

CSF_TILE_ROWS: int = 128
CSF_TILE_COLS: int = 4
CSF_BLOCK_ROWS: int = 32
CSF_BLOCK_COLS: int = 2
CSF_BLOCKS_PER_TILE: int = (CSF_TILE_ROWS // CSF_BLOCK_ROWS) * (CSF_TILE_COLS // CSF_BLOCK_COLS)  # 8
CSF_TILES_PER_PAGE: int = 32
CSF_BLOCKS_PER_PAGE: int = CSF_TILES_PER_PAGE * CSF_BLOCKS_PER_TILE  # 256 (max 16384 exc <= uint16)
CSF_SLAB_ROWS: int = 16


def _div_ceil(num: int, den: int) -> int:
    return (num + den - 1) // den


def _validate_scales_and_bits(scales: np.ndarray, offset_bits: int) -> np.ndarray:
    arr = np.asarray(scales)
    if arr.dtype != np.uint8:
        raise ValueError(f"CSF requires uint8 scale plane, got dtype {arr.dtype}")
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"CSF requires non-empty 2D [R, C] scale plane, got shape {arr.shape}")
    if offset_bits not in (1, 4):
        raise ValueError(f"CSF requires offset_bits in (1, 4), got {offset_bits}")
    return np.ascontiguousarray(arr)


def _select_row_bases(scales: np.ndarray, offset_bits: int) -> np.ndarray:
    """Pick smallest uint8 ``base[r] in [0, 256 - W]`` maximizing in-window coverage per row."""
    rows = scales.shape[0]
    width = 1 << offset_bits  # 2 (MXFP4) or 16 (NVFP4)
    flat_keys = (np.arange(rows, dtype=np.int64)[:, None] * 256 + scales.astype(np.int64)).ravel()
    hist = np.bincount(flat_keys, minlength=rows * 256).reshape(rows, 256)
    csum = np.zeros((rows, 257), dtype=np.int32)
    np.cumsum(hist, axis=1, out=csum[:, 1:])
    window_counts = csum[:, width:] - csum[:, :-width]  # shape [R, 257 - W]
    # np.argmax returns the first (smallest) index maximizing coverage.
    return np.argmax(window_counts, axis=1).astype(np.uint8)


def _pack_deltas_lsb(deltas: np.ndarray, offset_bits: int) -> np.ndarray:
    """Pack uint8 deltas (last dim multiple of 8/offset_bits) LSB-first into bytes."""
    if offset_bits == 1:
        return np.packbits(deltas.astype(np.uint8, copy=False), axis=-1, bitorder="little")
    lo = deltas[..., 0::2] & np.uint8(0x0F)
    hi = (deltas[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    return (lo | hi).astype(np.uint8)


def _unpack_deltas_lsb(packed: np.ndarray, offset_bits: int) -> np.ndarray:
    """Unpack LSB-first packed delta bytes into uint8 codes."""
    p = np.asarray(packed, dtype=np.uint8)
    if offset_bits == 1:
        return np.unpackbits(p, axis=-1, bitorder="little")
    out = np.empty((*p.shape[:-1], p.shape[-1] * 2), dtype=np.uint8)
    out[..., 0::2] = p & np.uint8(0x0F)
    out[..., 1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out


# ---------------------------------------------------------------------------
# 1. csf_32x2_v1 (32x2 blocks inside 128x4 tiles, 32 tiles/page)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Csf32x2Encoded:
    """Lossless ``csf_32x2_v1`` encoded scale plane (5 canonical safetensors payloads)."""

    bases: np.ndarray  # uint8 [R]
    codes: np.ndarray  # uint8 [num_blocks * (64 * offset_bits // 8)]
    page_bases: np.ndarray  # uint32 [num_pages]
    offsets: np.ndarray  # uint16 [num_blocks + num_pages]
    exceptions: np.ndarray  # uint16 [num_exceptions]: (2*lr + lc) | (exact_byte << 8)
    rows: int
    cols: int
    offset_bits: int

    @property
    def raw_bytes(self) -> int:
        return self.rows * self.cols

    @property
    def compressed_bytes(self) -> int:
        return int(
            self.bases.nbytes
            + self.codes.nbytes
            + self.page_bases.nbytes
            + self.offsets.nbytes
            + self.exceptions.nbytes
        )

    @property
    def compression_ratio(self) -> float:
        return float(self.raw_bytes) / float(max(self.compressed_bytes, 1))

    def to_tensors(self, prefix: str) -> dict[str, np.ndarray]:
        """Serialize to canonical ``.csf32_*`` safetensors dictionary entries."""
        p = prefix.rstrip(".")
        return {
            f"{p}.csf32_bases": self.bases,
            f"{p}.csf32_codes": self.codes,
            f"{p}.csf32_page_bases": self.page_bases,
            f"{p}.csf32_offsets": self.offsets,
            f"{p}.csf32_exceptions": self.exceptions,
        }


def encode_csf_32x2_v1(scales: np.ndarray, *, offset_bits: int = 1) -> Csf32x2Encoded:
    """Encode a 2D ``uint8[R, C]`` scale plane into exact ``csf_32x2_v1`` representation."""
    arr = _validate_scales_and_bits(scales, offset_bits)
    rows, cols = arr.shape
    width = 1 << offset_bits
    bases = _select_row_bases(arr, offset_bits)

    tile_rows = _div_ceil(rows, CSF_TILE_ROWS)
    tile_cols = _div_ceil(cols, CSF_TILE_COLS)
    r_pad = tile_rows * CSF_TILE_ROWS
    c_pad = tile_cols * CSF_TILE_COLS
    num_tiles = tile_rows * tile_cols
    num_blocks = num_tiles * CSF_BLOCKS_PER_TILE
    num_pages = _div_ceil(num_tiles, CSF_TILES_PER_PAGE)

    diff = arr.astype(np.int16) - bases[:, None].astype(np.int16)
    is_exc_valid = (diff < 0) | (diff >= width)
    delta_valid = np.where(is_exc_valid, 0, diff).astype(np.uint8)

    delta_pad = np.zeros((r_pad, c_pad), dtype=np.uint8)
    delta_pad[:rows, :cols] = delta_valid
    exc_pad = np.zeros((r_pad, c_pad), dtype=bool)
    exc_pad[:rows, :cols] = is_exc_valid
    val_pad = np.zeros((r_pad, c_pad), dtype=np.uint8)
    val_pad[:rows, :cols] = arr

    def _to_blocks(grid: np.ndarray) -> np.ndarray:
        return (
            grid.reshape(tile_rows, 4, CSF_BLOCK_ROWS, tile_cols, 2, CSF_BLOCK_COLS)
            .transpose(0, 3, 1, 4, 2, 5)
            .reshape(num_blocks, CSF_BLOCK_ROWS * CSF_BLOCK_COLS)
        )

    delta_blocks = _to_blocks(delta_pad)
    exc_blocks = _to_blocks(exc_pad)
    val_blocks = _to_blocks(val_pad)

    codes = np.ascontiguousarray(_pack_deltas_lsb(delta_blocks, offset_bits).ravel())

    blk_ids, local_ids = np.nonzero(exc_blocks)
    exc_vals = val_blocks[blk_ids, local_ids].astype(np.uint16)
    exceptions = (local_ids.astype(np.uint16) | (exc_vals << np.uint16(8))).astype(np.uint16)

    block_counts = np.sum(exc_blocks, axis=1, dtype=np.int32)
    page_bases = np.empty(num_pages, dtype=np.uint32)
    offsets = np.empty(num_blocks + num_pages, dtype=np.uint16)

    running_exc = 0
    for page in range(num_pages):
        b0 = page * CSF_BLOCKS_PER_PAGE
        b1 = min(b0 + CSF_BLOCKS_PER_PAGE, num_blocks)
        if running_exc > 0xFFFF_FFFF:
            raise OverflowError("csf_32x2_v1 exception arena exceeded 4 GiB uint32 limit")
        page_bases[page] = np.uint32(running_exc)
        off_start = b0 + page
        offsets[off_start] = np.uint16(0)
        local_prefix = np.cumsum(block_counts[b0:b1], dtype=np.int64)
        offsets[off_start + 1 : off_start + (b1 - b0) + 1] = local_prefix.astype(np.uint16)
        running_exc += int(local_prefix[-1])

    return Csf32x2Encoded(
        bases=bases,
        codes=codes,
        page_bases=page_bases,
        offsets=offsets,
        exceptions=exceptions,
        rows=rows,
        cols=cols,
        offset_bits=offset_bits,
    )


def decode_csf_32x2_v1(
    encoded: Csf32x2Encoded | np.ndarray,
    codes: np.ndarray | None = None,
    page_bases: np.ndarray | None = None,
    offsets: np.ndarray | None = None,
    exceptions: np.ndarray | None = None,
    *,
    rows: int | None = None,
    cols: int | None = None,
    offset_bits: int | None = None,
) -> np.ndarray:
    """Bit-exact decode of ``csf_32x2_v1`` back to ``uint8[R, C]`` via integer addition + overwrite."""
    if isinstance(encoded, Csf32x2Encoded):
        bases_arr = encoded.bases
        codes_arr = encoded.codes
        page_bases_arr = encoded.page_bases
        offsets_arr = encoded.offsets
        exc_arr = encoded.exceptions
        r_out = encoded.rows
        c_out = encoded.cols
        bits = encoded.offset_bits
    else:
        if codes is None or page_bases is None or offsets is None or exceptions is None:
            raise ValueError(
                "decode_csf_32x2_v1 requires Csf32x2Encoded or all 5 tensor components"
            )
        if rows is None or cols is None:
            raise ValueError("decode_csf_32x2_v1 requires rows and cols when passed raw arrays")
        bases_arr = np.asarray(encoded, dtype=np.uint8)
        codes_arr = np.asarray(codes, dtype=np.uint8)
        page_bases_arr = np.asarray(page_bases, dtype=np.uint32)
        offsets_arr = np.asarray(offsets, dtype=np.uint16)
        exc_arr = np.asarray(exceptions, dtype=np.uint16)
        r_out = int(rows)
        c_out = int(cols)
        bits = offset_bits

    if r_out <= 0 or c_out <= 0:
        raise ValueError(f"Invalid target shape ({r_out}, {c_out})")
    if bases_arr.shape != (r_out,):
        raise ValueError(f"csf32_bases shape {bases_arr.shape} != ({r_out},)")

    tile_rows = _div_ceil(r_out, CSF_TILE_ROWS)
    tile_cols = _div_ceil(c_out, CSF_TILE_COLS)
    r_pad = tile_rows * CSF_TILE_ROWS
    c_pad = tile_cols * CSF_TILE_COLS
    num_tiles = tile_rows * tile_cols
    num_blocks = num_tiles * CSF_BLOCKS_PER_TILE
    num_pages = _div_ceil(num_tiles, CSF_TILES_PER_PAGE)

    if bits is None:
        if codes_arr.size == num_blocks * 8:
            bits = 1
        elif codes_arr.size == num_blocks * 32:
            bits = 4
        else:
            raise ValueError(
                f"Cannot infer csf_32x2_v1 offset_bits from codes.size={codes_arr.size} "
                f"for {num_blocks} blocks (expected {num_blocks * 8} or {num_blocks * 32})"
            )
    if bits not in (1, 4):
        raise ValueError(f"Unsupported csf_32x2_v1 offset_bits: {bits}")

    bytes_per_block = (CSF_BLOCK_ROWS * CSF_BLOCK_COLS * bits) // 8
    if codes_arr.size != num_blocks * bytes_per_block:
        raise ValueError(
            f"csf32_codes size {codes_arr.size} != expected {num_blocks * bytes_per_block}"
        )
    if page_bases_arr.size != num_pages:
        raise ValueError(f"csf32_page_bases size {page_bases_arr.size} != {num_pages}")
    if offsets_arr.size != num_blocks + num_pages:
        raise ValueError(
            f"csf32_offsets size {offsets_arr.size} != num_blocks + num_pages ({num_blocks + num_pages})"
        )

    delta_blocks = _unpack_deltas_lsb(codes_arr.reshape(num_blocks, bytes_per_block), bits)

    bases_grid = np.zeros((r_pad, c_pad), dtype=np.uint8)
    bases_grid[:r_out, :c_out] = bases_arr[:, None]
    base_blocks = (
        bases_grid.reshape(tile_rows, 4, CSF_BLOCK_ROWS, tile_cols, 2, CSF_BLOCK_COLS)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(num_blocks, CSF_BLOCK_ROWS * CSF_BLOCK_COLS)
    )

    # Pure uint16->uint8 integer addition followed by exact exception byte overwrite.
    recon_blocks = (base_blocks.astype(np.uint16) + delta_blocks.astype(np.uint16)).astype(np.uint8)

    for page in range(num_pages):
        b0 = page * CSF_BLOCKS_PER_PAGE
        b1 = min(b0 + CSF_BLOCKS_PER_PAGE, num_blocks)
        off_slice = offsets_arr[b0 + page : b1 + page + 1]
        n_exc_page = int(off_slice[-1])
        if n_exc_page == 0:
            continue
        p_base = int(page_bases_arr[page])
        exc_slice = exc_arr[p_base : p_base + n_exc_page]
        counts = np.diff(off_slice.astype(np.int32))
        blk_ids = np.repeat(np.arange(b0, b1, dtype=np.int64), counts)
        loc_ids = (exc_slice & np.uint16(0xFF)).astype(np.int64)
        exact_bytes = (exc_slice >> np.uint16(8)).astype(np.uint8)
        recon_blocks[blk_ids, loc_ids] = exact_bytes

    recon_grid = (
        recon_blocks.reshape(tile_rows, tile_cols, 4, 2, CSF_BLOCK_ROWS, CSF_BLOCK_COLS)
        .transpose(0, 2, 4, 1, 3, 5)
        .reshape(r_pad, c_pad)
    )
    return np.ascontiguousarray(recon_grid[:r_out, :c_out])


# ---------------------------------------------------------------------------
# 2. Legacy 16-row slab "csf" codec
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CsfSlabEncoded:
    """Lossless legacy 16-row slab ``csf`` encoded scale plane."""

    bases: np.ndarray  # uint8 [R]
    selectors: np.ndarray  # uint8 [num_slabs * (16 * cols * offset_bits // 8)]
    exceptions: np.ndarray  # uint32 [num_exc]: (flat_pos & 0xFFFFFF) | (exact_byte << 24)
    slab_offsets: np.ndarray  # uint32 [num_slabs + 1]
    rows: int
    cols: int
    offset_bits: int
    slab_rows: int = CSF_SLAB_ROWS

    @property
    def raw_bytes(self) -> int:
        return self.rows * self.cols

    @property
    def compressed_bytes(self) -> int:
        return int(
            self.bases.nbytes
            + self.selectors.nbytes
            + self.exceptions.nbytes
            + self.slab_offsets.nbytes
        )

    @property
    def compression_ratio(self) -> float:
        return float(self.raw_bytes) / float(max(self.compressed_bytes, 1))

    def to_tensors(self, prefix: str) -> dict[str, np.ndarray]:
        p = prefix.rstrip(".")
        return {
            f"{p}.csf_bases": self.bases,
            f"{p}.csf_selectors": self.selectors,
            f"{p}.csf_exceptions": self.exceptions,
            f"{p}.csf_slab_offsets": self.slab_offsets,
        }


def encode_csf_slab(
    scales: np.ndarray,
    *,
    offset_bits: int = 1,
    slab_rows: int = CSF_SLAB_ROWS,
) -> CsfSlabEncoded:
    """Encode a 2D ``uint8[R, C]`` scale plane into legacy 16-row slab ``csf`` format."""
    arr = _validate_scales_and_bits(scales, offset_bits)
    if slab_rows <= 0 or slab_rows % 8 != 0:
        raise ValueError(f"CSF slab_rows must be a positive multiple of 8, got {slab_rows}")
    rows, cols = arr.shape
    if slab_rows * cols > 0xFF_FFFF:
        raise ValueError(
            f"Slab element count ({slab_rows * cols}) exceeds 24-bit flat_pos limit (0xFFFFFF)"
        )
    width = 1 << offset_bits
    bases = _select_row_bases(arr, offset_bits)

    num_slabs = _div_ceil(rows, slab_rows)
    r_pad = num_slabs * slab_rows

    diff = arr.astype(np.int16) - bases[:, None].astype(np.int16)
    is_exc_valid = (diff < 0) | (diff >= width)
    delta_valid = np.where(is_exc_valid, 0, diff).astype(np.uint8)

    delta_pad = np.zeros((r_pad, cols), dtype=np.uint8)
    delta_pad[:rows, :] = delta_valid
    exc_pad = np.zeros((r_pad, cols), dtype=bool)
    exc_pad[:rows, :] = is_exc_valid
    val_pad = np.zeros((r_pad, cols), dtype=np.uint8)
    val_pad[:rows, :] = arr

    delta_slabs = delta_pad.reshape(num_slabs, slab_rows * cols)
    exc_slabs = exc_pad.reshape(num_slabs, slab_rows * cols)
    val_slabs = val_pad.reshape(num_slabs, slab_rows * cols)

    selectors = np.ascontiguousarray(_pack_deltas_lsb(delta_slabs, offset_bits).ravel())

    slab_ids, flat_pos = np.nonzero(exc_slabs)
    exc_vals = val_slabs[slab_ids, flat_pos].astype(np.uint32)
    exceptions = (
        (flat_pos.astype(np.uint32) & np.uint32(0x00FF_FFFF)) | (exc_vals << np.uint32(24))
    ).astype(np.uint32)

    slab_counts = np.sum(exc_slabs, axis=1, dtype=np.int64)
    slab_offsets = np.zeros(num_slabs + 1, dtype=np.uint32)
    slab_offsets[1:] = np.cumsum(slab_counts, dtype=np.uint64).astype(np.uint32)

    return CsfSlabEncoded(
        bases=bases,
        selectors=selectors,
        exceptions=exceptions,
        slab_offsets=slab_offsets,
        rows=rows,
        cols=cols,
        offset_bits=offset_bits,
        slab_rows=slab_rows,
    )


def decode_csf_slab(
    encoded: CsfSlabEncoded | np.ndarray,
    selectors: np.ndarray | None = None,
    exceptions: np.ndarray | None = None,
    slab_offsets: np.ndarray | None = None,
    *,
    rows: int | None = None,
    cols: int | None = None,
    offset_bits: int | None = None,
    slab_rows: int = CSF_SLAB_ROWS,
) -> np.ndarray:
    """Bit-exact decode of legacy 16-row slab ``csf`` back to ``uint8[R, C]``."""
    if isinstance(encoded, CsfSlabEncoded):
        bases_arr = encoded.bases
        sel_arr = encoded.selectors
        exc_arr = encoded.exceptions
        off_arr = encoded.slab_offsets
        r_out = encoded.rows
        c_out = encoded.cols
        bits = encoded.offset_bits
        s_rows = encoded.slab_rows
    else:
        if selectors is None or exceptions is None:
            raise ValueError("decode_csf_slab requires CsfSlabEncoded or bases/selectors/exceptions")
        if rows is None or cols is None:
            raise ValueError("decode_csf_slab requires rows and cols when passed raw arrays")
        bases_arr = np.asarray(encoded, dtype=np.uint8)
        sel_arr = np.asarray(selectors, dtype=np.uint8)
        exc_arr = np.asarray(exceptions, dtype=np.uint32)
        off_arr = np.asarray(slab_offsets, dtype=np.uint32) if slab_offsets is not None else None
        r_out = int(rows)
        c_out = int(cols)
        bits = offset_bits
        s_rows = slab_rows

    if r_out <= 0 or c_out <= 0:
        raise ValueError(f"Invalid target shape ({r_out}, {c_out})")
    if bases_arr.shape != (r_out,):
        raise ValueError(f"csf_bases shape {bases_arr.shape} != ({r_out},)")

    num_slabs = _div_ceil(r_out, s_rows)
    r_pad = num_slabs * s_rows
    slab_elems = s_rows * c_out

    if bits is None:
        if sel_arr.size == num_slabs * (slab_elems // 8):
            bits = 1
        elif sel_arr.size == num_slabs * (slab_elems // 2):
            bits = 4
        else:
            raise ValueError(
                f"Cannot infer csf slab offset_bits from selectors.size={sel_arr.size}"
            )
    if bits not in (1, 4):
        raise ValueError(f"Unsupported csf slab offset_bits: {bits}")

    bytes_per_slab = (slab_elems * bits) // 8
    if sel_arr.size != num_slabs * bytes_per_slab:
        raise ValueError(
            f"csf_selectors size {sel_arr.size} != expected {num_slabs * bytes_per_slab}"
        )

    delta_slabs = _unpack_deltas_lsb(sel_arr.reshape(num_slabs, bytes_per_slab), bits)
    bases_pad = np.zeros((r_pad, c_out), dtype=np.uint8)
    bases_pad[:r_out, :] = bases_arr[:, None]
    recon_slabs = (
        bases_pad.reshape(num_slabs, slab_elems).astype(np.uint16)
        + delta_slabs.astype(np.uint16)
    ).astype(np.uint8)

    if exc_arr.size > 0:
        if off_arr is not None:
            if off_arr.size != num_slabs + 1:
                raise ValueError(f"csf_slab_offsets size {off_arr.size} != {num_slabs + 1}")
            counts = np.diff(off_arr.astype(np.int64))
            slab_ids = np.repeat(np.arange(num_slabs, dtype=np.int64), counts)
            flat_pos = (exc_arr & np.uint32(0x00FF_FFFF)).astype(np.int64)
            exact_bytes = (exc_arr >> np.uint32(24)).astype(np.uint8)
            recon_slabs[slab_ids, flat_pos] = exact_bytes
        else:
            # Matrix-wide flat_pos fallback when slab_offsets is omitted.
            flat_pos = (exc_arr & np.uint32(0x00FF_FFFF)).astype(np.int64)
            exact_bytes = (exc_arr >> np.uint32(24)).astype(np.uint8)
            recon_flat = recon_slabs.reshape(r_pad * c_out)
            recon_flat[flat_pos] = exact_bytes

    return np.ascontiguousarray(recon_slabs.reshape(r_pad, c_out)[:r_out, :])


# ---------------------------------------------------------------------------
# 3. Auto-detection & checkpoint reconstruction helpers
# ---------------------------------------------------------------------------


def detect_csf_encoding(
    config_dict: Mapping[str, Any] | None = None,
    tensor_names: Iterable[str] = (),
) -> str | None:
    """Detect ``'csf_32x2_v1'`` or ``'csf'`` from ``config.json`` or safetensors tensor suffixes."""
    if config_dict is not None:
        candidates: list[Any] = [config_dict.get("weight_scale_encoding")]
        for subkey in ("quantization_config", "quantization"):
            sub = config_dict.get(subkey)
            if isinstance(sub, Mapping):
                candidates.append(sub.get("weight_scale_encoding"))
        for enc in candidates:
            if isinstance(enc, str):
                norm = enc.strip().lower()
                if norm in CSF_SUPPORTED_ENCODINGS:
                    return norm

    has_slab_bases = False
    for name in tensor_names:
        if name.endswith(".csf32_bases") or name.endswith(".csf32_codes"):
            return CSF_ENCODING_32X2_V1
        if name.endswith(".csf_bases") or name.endswith(".csf_selectors"):
            has_slab_bases = True
    if has_slab_bases:
        return CSF_ENCODING_SLAB
    return None


def reconstruct_csf_scale_from_tensors(
    prefix: str,
    tensors: Mapping[str, np.ndarray],
    rows: int,
    cols: int,
    encoding: str = CSF_ENCODING_32X2_V1,
    *,
    offset_bits: int | None = None,
) -> np.ndarray:
    """Reconstruct an exact ``uint8[rows, cols]`` scale plane from CSF checkpoint tensors."""
    enc = encoding.strip().lower()
    p = prefix.rstrip(".")

    if enc == CSF_ENCODING_32X2_V1:
        required = (
            f"{p}.csf32_bases",
            f"{p}.csf32_codes",
            f"{p}.csf32_page_bases",
            f"{p}.csf32_offsets",
            f"{p}.csf32_exceptions",
        )
        missing = [k for k in required if k not in tensors]
        if missing:
            raise KeyError(f"Missing csf_32x2_v1 tensors for prefix {p!r}: {missing}")
        return decode_csf_32x2_v1(
            tensors[required[0]],
            tensors[required[1]],
            tensors[required[2]],
            tensors[required[3]],
            tensors[required[4]],
            rows=rows,
            cols=cols,
            offset_bits=offset_bits,
        )

    if enc == CSF_ENCODING_SLAB:
        bases_key = f"{p}.csf_bases" if f"{p}.csf_bases" in tensors else f"{p}.bases"
        sel_key = (
            f"{p}.csf_selectors"
            if f"{p}.csf_selectors" in tensors
            else (f"{p}.csf_codes" if f"{p}.csf_codes" in tensors else f"{p}.selectors")
        )
        exc_key = f"{p}.csf_exceptions" if f"{p}.csf_exceptions" in tensors else f"{p}.exceptions"
        off_key = (
            f"{p}.csf_slab_offsets"
            if f"{p}.csf_slab_offsets" in tensors
            else f"{p}.slab_offsets"
        )
        missing = [k for k in (bases_key, sel_key, exc_key) if k not in tensors]
        if missing:
            raise KeyError(f"Missing legacy slab csf tensors for prefix {p!r}: {missing}")
        return decode_csf_slab(
            tensors[bases_key],
            tensors[sel_key],
            tensors[exc_key],
            tensors.get(off_key),
            rows=rows,
            cols=cols,
            offset_bits=offset_bits,
        )

    raise ValueError(
        f"Unsupported CSF encoding {encoding!r}; expected one of {sorted(CSF_SUPPORTED_ENCODINGS)}"
    )


__all__ = [
    "CSF_BLOCK_COLS",
    "CSF_BLOCK_ROWS",
    "CSF_BLOCKS_PER_PAGE",
    "CSF_BLOCKS_PER_TILE",
    "CSF_ENCODING_32X2_V1",
    "CSF_ENCODING_SLAB",
    "CSF_SLAB_ROWS",
    "CSF_SUPPORTED_ENCODINGS",
    "CSF_TILE_COLS",
    "CSF_TILE_ROWS",
    "CSF_TILES_PER_PAGE",
    "Csf32x2Encoded",
    "CsfSlabEncoded",
    "decode_csf_32x2_v1",
    "decode_csf_slab",
    "detect_csf_encoding",
    "encode_csf_32x2_v1",
    "encode_csf_slab",
    "reconstruct_csf_scale_from_tensors",
]
