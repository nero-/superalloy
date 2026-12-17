//! Pure-Rust CPU-packed EXIF-aware Vision Frontend for `superalloy-forge`.
//!
//! Decodes `data:image/{jpeg,png,bmp};base64,...` multimodal inputs with zero external image
//! dependencies:
//! - Full JPEG APP1 EXIF orientation parsing (`II` little-endian & `MM` big-endian TIFF IFD0
//!   tag `0x0112`, orientations `1..=8`) with exact pixel-preserving geometric transforms.
//! - Pure-Rust PNG (RFC 1950 zlib + RFC 1951 DEFLATE stored/fixed/dynamic Huffman + scanline
//!   filters `0..=4`), baseline DCT JPEG (`SOF0`, 1/3 components, 4:4:4 / 4:2:2 / 4:2:0), and
//!   uncompressed 24/32-bit BMP decoders.
//! - Contract-driven resize & patch packing for `IMAGE_PREPROCESSOR_STANDARD_RGB_RESIZE`,
//!   `DYNAMIC_PATCH_GRID`, `PATCH_MERGE`, `ROW_MAJOR_GRID`, and `PADDED_GRID`, feeding
//!   `VALUE_SOURCE_IMAGE_TENSOR = 20`.
//! - Strict fail-closed DoS bounds (`MAX_RAW_IMAGE_BYTES`, `MAX_IMAGE_DIMENSION`,
//!   `MAX_IMAGE_PIXELS`, `VisionCapacity.max_images`, `VisionCapacity.patch_capacities`).

use superalloy_ingot::proto::{ImageLayoutKind, ImagePreprocessorKind, VisionCapacity};

use crate::error::ForgeError;

/// Maximum decoded raw byte size of a single input image payload (16 MiB).
pub const MAX_RAW_IMAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum permitted width or height of a decoded image (DoS cap).
pub const MAX_IMAGE_DIMENSION: u32 = 8192;
/// Maximum permitted pixel count (`width * height`) of a single decoded image (DoS cap).
pub const MAX_IMAGE_PIXELS: u64 = 16_777_216;
/// Default ViT spatial patch size in pixels (`14x14`).
pub const DEFAULT_PATCH_SIZE: u32 = 14;

/// Decoded 8-bit sRGB image buffer (`width * height * 3` interleaved RGB bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

impl RgbImage {
    pub fn new(width: u32, height: u32, rgb: Vec<u8>) -> Result<Self, ForgeError> {
        validate_dimensions(width, height)?;
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| ForgeError::InvalidRequest("image buffer size overflow".to_string()))?;
        if rgb.len() != expected {
            return Err(ForgeError::InvalidRequest(format!(
                "RGB buffer length {} != expected {} ({width}x{height}x3)",
                rgb.len(),
                expected
            )));
        }
        Ok(Self { width, height, rgb })
    }

    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.rgb[idx], self.rgb[idx + 1], self.rgb[idx + 2]]
    }
}

/// CPU-packed vision tensor payload ready to stage into `VALUE_SOURCE_IMAGE_TENSOR = 20`.
#[derive(Debug, Clone)]
pub struct PackedVisionInput {
    pub image_count: usize,
    pub patch_counts: Vec<usize>,
    /// Per-image `[temporal=1, grid_h, grid_w]` geometry.
    pub grid_thw: Vec<[u32; 3]>,
    /// Packed normalized `f32` (`[-1.0, 1.0]`) little-endian bytes for GPU staging.
    pub packed_bytes: Vec<u8>,
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), ForgeError> {
    if width == 0 || height == 0 {
        return Err(ForgeError::InvalidRequest(
            "image dimensions must be > 0".to_string(),
        ));
    }
    if width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(ForgeError::InvalidRequest(format!(
            "image dimensions {width}x{height} exceed DoS cap {MAX_IMAGE_DIMENSION}"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > MAX_IMAGE_PIXELS {
        return Err(ForgeError::InvalidRequest(format!(
            "image pixel count {pixels} exceeds DoS cap {MAX_IMAGE_PIXELS}"
        )));
    }
    Ok(())
}

// ============================================================================
// Base64 & Data URI Parser
// ============================================================================

/// Parse and decode a `data:image/<mime>;base64,<payload>` URL with strict size caps.
pub fn parse_image_data_uri(url: &str) -> Result<(String, Vec<u8>), ForgeError> {
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        ForgeError::InvalidRequest(
            "image_url must use `data:image/<format>;base64,...` URI (remote URLs are disabled)"
                .to_string(),
        )
    })?;
    let (meta, b64) = rest.split_once(',').ok_or_else(|| {
        ForgeError::InvalidRequest("malformed image data URI: missing comma separator".to_string())
    })?;
    let meta_lower = meta.trim().to_ascii_lowercase();
    let mime = meta_lower.strip_suffix(";base64").ok_or_else(|| {
        ForgeError::InvalidRequest("image data URI must specify `;base64` encoding".to_string())
    })?;
    if !matches!(
        mime,
        "image/jpeg" | "image/jpg" | "image/png" | "image/bmp" | "image/x-ms-bmp"
    ) {
        return Err(ForgeError::InvalidRequest(format!(
            "unsupported image MIME type `{mime}`"
        )));
    }
    let bytes = decode_base64_bounded(b64, MAX_RAW_IMAGE_BYTES)?;
    if bytes.is_empty() {
        return Err(ForgeError::InvalidRequest(
            "image data URI decoded to 0 bytes".to_string(),
        ));
    }
    Ok((mime.to_string(), bytes))
}

/// Strict pure-Rust RFC 4648 base64 decoder enforcing `max_decoded_bytes` upfront.
pub fn decode_base64_bounded(input: &str, max_decoded_bytes: usize) -> Result<Vec<u8>, ForgeError> {
    let mut vals = Vec::with_capacity(input.len().min(max_decoded_bytes * 2));
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            pad += 1;
            if pad > 2 {
                return Err(ForgeError::InvalidRequest(
                    "malformed base64 padding".to_string(),
                ));
            }
            vals.push(0u8);
            continue;
        }
        if pad > 0 {
            return Err(ForgeError::InvalidRequest(
                "unexpected base64 data after padding".to_string(),
            ));
        }
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(ForgeError::InvalidRequest(format!(
                    "invalid base64 character byte 0x{b:02X}"
                )));
            }
        };
        vals.push(v);
        // Check decoded size bound early to prevent DoS allocations.
        if (vals.len() / 4) * 3 > max_decoded_bytes + 3 {
            return Err(ForgeError::InvalidRequest(format!(
                "base64 image payload exceeds max raw byte cap ({max_decoded_bytes} B)"
            )));
        }
    }
    if vals.len() % 4 != 0 {
        return Err(ForgeError::InvalidRequest(
            "base64 payload length must be a multiple of 4".to_string(),
        ));
    }
    let mut out = Vec::with_capacity((vals.len() / 4) * 3);
    let chunks = vals.len() / 4;
    for (ci, chunk) in vals.chunks_exact(4).enumerate() {
        let is_last = ci + 1 == chunks;
        let b0 = (chunk[0] << 2) | (chunk[1] >> 4);
        let b1 = (chunk[1] << 4) | (chunk[2] >> 2);
        let b2 = (chunk[2] << 6) | chunk[3];
        out.push(b0);
        if !is_last || pad < 2 {
            out.push(b1);
        }
        if !is_last || pad < 1 {
            out.push(b2);
        }
    }
    if out.len() > max_decoded_bytes {
        return Err(ForgeError::InvalidRequest(format!(
            "decoded image size {} B exceeds cap {max_decoded_bytes} B",
            out.len()
        )));
    }
    Ok(out)
}

// ============================================================================
// EXIF Orientation Parser (JPEG APP1, Tags 1..=8) & Exact Transforms
// ============================================================================

/// Parse EXIF Orientation tag (`0x0112`, values `1..=8`) from JPEG `APP1` segment.
///
/// Returns `Ok(1)` when no EXIF segment or no orientation tag is present; fails closed on
/// malformed EXIF orientation values outside `1..=8`.
pub fn parse_jpeg_exif_orientation(bytes: &[u8]) -> Result<u16, ForgeError> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(ForgeError::InvalidRequest(
            "invalid JPEG SOI header while reading EXIF".to_string(),
        ));
    }
    let mut pos = 2usize;
    while pos + 4 <= bytes.len() {
        if bytes[pos] != 0xFF {
            break;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        // Stop at SOS (0xDA) or EOI (0xD9).
        if marker == 0xDA || marker == 0xD9 {
            break;
        }
        // Standalone markers (RST0..7, TEM).
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "truncated JPEG marker segment length".to_string(),
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "JPEG marker segment length out of bounds".to_string(),
            ));
        }
        let payload = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        if marker == 0xE1 && payload.len() >= 14 && &payload[0..6] == b"Exif\0\0" {
            let tiff = &payload[6..];
            if let Some(orient) = parse_tiff_orientation(tiff)? {
                return Ok(orient);
            }
        }
    }
    Ok(1)
}

fn parse_tiff_orientation(tiff: &[u8]) -> Result<Option<u16>, ForgeError> {
    if tiff.len() < 8 {
        return Ok(None);
    }
    let little_endian = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Ok(None),
    };
    let read_u16 = |off: usize| -> Option<u16> {
        let s = tiff.get(off..off + 2)?;
        Some(if little_endian {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let s = tiff.get(off..off + 4)?;
        Some(if little_endian {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };

    if read_u16(2) != Some(42) {
        return Ok(None);
    }
    let ifd0_off = match read_u32(4) {
        Some(o) => o as usize,
        None => return Ok(None),
    };
    let entry_count = match read_u16(ifd0_off) {
        Some(c) => c as usize,
        None => return Ok(None),
    };
    let entries_start = ifd0_off + 2;
    for i in 0..entry_count {
        let base = entries_start + i * 12;
        if base + 12 > tiff.len() {
            break;
        }
        let tag = read_u16(base).unwrap_or(0);
        if tag == 0x0112 {
            let field_type = read_u16(base + 2).unwrap_or(0);
            let count = read_u32(base + 4).unwrap_or(0);
            if field_type != 3 || count != 1 {
                return Err(ForgeError::InvalidRequest(format!(
                    "malformed EXIF Orientation tag (type={field_type}, count={count})"
                )));
            }
            let orient = read_u16(base + 8).unwrap_or(0);
            if !(1..=8).contains(&orient) {
                return Err(ForgeError::InvalidRequest(format!(
                    "invalid EXIF orientation value {orient} (expected 1..=8)"
                )));
            }
            return Ok(Some(orient));
        }
    }
    Ok(None)
}

/// Apply an exact pixel-preserving EXIF orientation transform (`1..=8`) to an [`RgbImage`].
pub fn apply_exif_orientation(img: RgbImage, orientation: u16) -> Result<RgbImage, ForgeError> {
    let w = img.width as usize;
    let h = img.height as usize;
    match orientation {
        1 => Ok(img),
        2 => {
            // Mirror horizontal: dst(x, y) = src(W - 1 - x, y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = (y * w + (w - 1 - x)) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        3 => {
            // Rotate 180 deg: dst(x, y) = src(W - 1 - x, H - 1 - y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = ((h - 1 - y) * w + (w - 1 - x)) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        4 => {
            // Mirror vertical: dst(x, y) = src(x, H - 1 - y)
            let mut out = vec![0u8; img.rgb.len()];
            for y in 0..h {
                for x in 0..w {
                    let src = ((h - 1 - y) * w + x) * 3;
                    let dst = (y * w + x) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.width, img.height, out)
        }
        5 => {
            // Transpose (mirror H + rotate 270 CW): new dims H x W, dst(dx, dy) = src(dy, dx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = sy;
                    let dy = sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        6 => {
            // Rotate 90 deg CW: new dims H x W, src(sx, sy) -> dst(H - 1 - sy, sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = h - 1 - sy;
                    let dy = sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        7 => {
            // Transverse (mirror H + rotate 90 CW): new dims H x W, src(sx, sy) -> dst(H - 1 - sy, W - 1 - sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = h - 1 - sy;
                    let dy = w - 1 - sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        8 => {
            // Rotate 270 deg CW (90 deg CCW): new dims H x W, src(sx, sy) -> dst(sy, W - 1 - sx)
            let mut out = vec![0u8; img.rgb.len()];
            let nw = h;
            for sy in 0..h {
                for sx in 0..w {
                    let dx = sy;
                    let dy = w - 1 - sx;
                    let src = (sy * w + sx) * 3;
                    let dst = (dy * nw + dx) * 3;
                    out[dst..dst + 3].copy_from_slice(&img.rgb[src..src + 3]);
                }
            }
            RgbImage::new(img.height, img.width, out)
        }
        other => Err(ForgeError::InvalidRequest(format!(
            "unsupported EXIF orientation {other} (expected 1..=8)"
        ))),
    }
}

// ============================================================================
// Unified Auto-Detecting Image Decoder (JPEG + PNG + BMP)
// ============================================================================

/// Decode JPEG (with automatic EXIF orientation), PNG, or BMP bytes into an [`RgbImage`].
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.is_empty() || bytes.len() > MAX_RAW_IMAGE_BYTES {
        return Err(ForgeError::InvalidRequest(format!(
            "image byte length {} outside (0, {MAX_RAW_IMAGE_BYTES}]",
            bytes.len()
        )));
    }
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
        decode_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        decode_jpeg(bytes)
    } else if bytes.len() >= 54 && &bytes[0..2] == b"BM" {
        decode_bmp(bytes)
    } else {
        Err(ForgeError::InvalidRequest(
            "unrecognized or truncated image format (expected JPEG, PNG, or BMP)".to_string(),
        ))
    }
}

// ============================================================================
// Pure-Rust BMP Decoder (24-bit BGR / 32-bit BGRA, BI_RGB)
// ============================================================================

pub fn decode_bmp(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return Err(ForgeError::InvalidRequest("invalid BMP header".to_string()));
    }
    let pixel_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap());
    if dib_size < 40 {
        return Err(ForgeError::InvalidRequest(format!(
            "unsupported BMP DIB header size {dib_size}"
        )));
    }
    let width_i32 = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
    let height_i32 = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
    let planes = u16::from_le_bytes(bytes[26..28].try_into().unwrap());
    let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
    let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());

    if width_i32 <= 0 || height_i32 == 0 || planes != 1 || compression != 0 {
        return Err(ForgeError::InvalidRequest(
            "unsupported BMP geometry or compression (only uncompressed BI_RGB supported)"
                .to_string(),
        ));
    }
    if bpp != 24 && bpp != 32 {
        return Err(ForgeError::InvalidRequest(format!(
            "unsupported BMP bits-per-pixel {bpp} (expected 24 or 32)"
        )));
    }
    let top_down = height_i32 < 0;
    let width = width_i32 as u32;
    let height = height_i32.unsigned_abs();
    validate_dimensions(width, height)?;

    let bytes_per_pixel = (bpp / 8) as usize;
    let raw_stride = (width as usize) * bytes_per_pixel;
    let row_stride = (raw_stride + 3) & !3;
    let needed = pixel_offset
        .checked_add(row_stride.checked_mul(height as usize).ok_or_else(|| {
            ForgeError::InvalidRequest("BMP row stride overflow".to_string())
        })?)
        .ok_or_else(|| ForgeError::InvalidRequest("BMP size overflow".to_string()))?;
    if needed > bytes.len() {
        return Err(ForgeError::InvalidRequest(
            "truncated BMP pixel data".to_string(),
        ));
    }

    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
    for y in 0..height as usize {
        let src_row = if top_down { y } else { (height as usize) - 1 - y };
        let row_base = pixel_offset + src_row * row_stride;
        for x in 0..width as usize {
            let s = row_base + x * bytes_per_pixel;
            let d = (y * (width as usize) + x) * 3;
            rgb[d] = bytes[s + 2]; // R
            rgb[d + 1] = bytes[s + 1]; // G
            rgb[d + 2] = bytes[s]; // B
        }
    }
    RgbImage::new(width, height, rgb)
}

// ============================================================================
// Pure-Rust PNG Decoder (RFC 1950 zlib + RFC 1951 DEFLATE + Filters 0..=4)
// ============================================================================

pub fn decode_png(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    if bytes.len() < 33 || &bytes[0..8] != b"\x89PNG\r\n\x1a\n" {
        return Err(ForgeError::InvalidRequest("invalid PNG signature".to_string()));
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut color_type = 0u8;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    let mut palette: Vec<[u8; 3]> = Vec::new();
    let mut idat = Vec::new();

    while pos + 12 <= bytes.len() {
        let chunk_len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(chunk_len)
            .ok_or_else(|| ForgeError::InvalidRequest("PNG chunk length overflow".to_string()))?;
        if data_end + 4 > bytes.len() {
            return Err(ForgeError::InvalidRequest("truncated PNG chunk".to_string()));
        }
        let data = &bytes[data_start..data_end];
        pos = data_end + 4; // skip 4-byte CRC

        match chunk_type {
            b"IHDR" => {
                if data.len() != 13 || saw_ihdr {
                    return Err(ForgeError::InvalidRequest("malformed PNG IHDR".to_string()));
                }
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                let bit_depth = data[8];
                color_type = data[9];
                let compression = data[10];
                let filter = data[11];
                let interlace = data[12];
                validate_dimensions(width, height)?;
                if bit_depth != 8 || compression != 0 || filter != 0 || interlace != 0 {
                    return Err(ForgeError::InvalidRequest(format!(
                        "unsupported PNG parameters (depth={bit_depth}, comp={compression}, filter={filter}, interlace={interlace})"
                    )));
                }
                if !matches!(color_type, 0 | 2 | 3 | 4 | 6) {
                    return Err(ForgeError::InvalidRequest(format!(
                        "unsupported PNG color_type {color_type}"
                    )));
                }
                saw_ihdr = true;
            }
            b"PLTE" => {
                if data.len() % 3 != 0 {
                    return Err(ForgeError::InvalidRequest("malformed PNG PLTE".to_string()));
                }
                palette = data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            b"IDAT" => {
                if !saw_ihdr {
                    return Err(ForgeError::InvalidRequest(
                        "PNG IDAT before IHDR".to_string(),
                    ));
                }
                if idat.len() + data.len() > MAX_RAW_IMAGE_BYTES {
                    return Err(ForgeError::InvalidRequest(
                        "PNG IDAT payload exceeds DoS cap".to_string(),
                    ));
                }
                idat.extend_from_slice(data);
            }
            b"IEND" => {
                saw_iend = true;
                break;
            }
            _ => {}
        }
    }

    if !saw_ihdr || !saw_iend || idat.is_empty() {
        return Err(ForgeError::InvalidRequest(
            "incomplete PNG stream (missing IHDR/IDAT/IEND)".to_string(),
        ));
    }

    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        _ => unreachable!(),
    };
    let row_bytes = (width as usize) * channels;
    let expected_raw = (row_bytes + 1)
        .checked_mul(height as usize)
        .ok_or_else(|| ForgeError::InvalidRequest("PNG decoded size overflow".to_string()))?;
    let raw = inflate_zlib(&idat, expected_raw)?;
    if raw.len() != expected_raw {
        return Err(ForgeError::InvalidRequest(format!(
            "PNG decompressed byte count {} != expected {expected_raw}",
            raw.len()
        )));
    }

    // Unfilter scanlines (filters 0..=4).
    let mut prev_row = vec![0u8; row_bytes];
    let mut cur_row = vec![0u8; row_bytes];
    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];

    for y in 0..height as usize {
        let base = y * (row_bytes + 1);
        let filter_type = raw[base];
        let src = &raw[base + 1..base + 1 + row_bytes];
        match filter_type {
            0 => cur_row.copy_from_slice(src),
            1 => {
                for i in 0..row_bytes {
                    let left = if i >= channels { cur_row[i - channels] } else { 0 };
                    cur_row[i] = src[i].wrapping_add(left);
                }
            }
            2 => {
                for i in 0..row_bytes {
                    cur_row[i] = src[i].wrapping_add(prev_row[i]);
                }
            }
            3 => {
                for i in 0..row_bytes {
                    let left = if i >= channels {
                        u16::from(cur_row[i - channels])
                    } else {
                        0
                    };
                    let up = u16::from(prev_row[i]);
                    cur_row[i] = src[i].wrapping_add(((left + up) / 2) as u8);
                }
            }
            4 => {
                for i in 0..row_bytes {
                    let a = if i >= channels { cur_row[i - channels] } else { 0 };
                    let b = prev_row[i];
                    let c = if i >= channels { prev_row[i - channels] } else { 0 };
                    cur_row[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => {
                return Err(ForgeError::InvalidRequest(format!(
                    "invalid PNG scanline filter type {other}"
                )));
            }
        }

        let dst_row = y * (width as usize) * 3;
        match color_type {
            0 => {
                for x in 0..width as usize {
                    let v = cur_row[x];
                    rgb[dst_row + x * 3] = v;
                    rgb[dst_row + x * 3 + 1] = v;
                    rgb[dst_row + x * 3 + 2] = v;
                }
            }
            2 => {
                rgb[dst_row..dst_row + row_bytes].copy_from_slice(&cur_row);
            }
            3 => {
                for x in 0..width as usize {
                    let idx = cur_row[x] as usize;
                    let col = palette.get(idx).copied().ok_or_else(|| {
                        ForgeError::InvalidRequest("PNG palette index out of bounds".to_string())
                    })?;
                    rgb[dst_row + x * 3..dst_row + x * 3 + 3].copy_from_slice(&col);
                }
            }
            4 => {
                for x in 0..width as usize {
                    let v = cur_row[x * 2];
                    rgb[dst_row + x * 3] = v;
                    rgb[dst_row + x * 3 + 1] = v;
                    rgb[dst_row + x * 3 + 2] = v;
                }
            }
            6 => {
                for x in 0..width as usize {
                    rgb[dst_row + x * 3] = cur_row[x * 4];
                    rgb[dst_row + x * 3 + 1] = cur_row[x * 4 + 1];
                    rgb[dst_row + x * 3 + 2] = cur_row[x * 4 + 2];
                }
            }
            _ => unreachable!(),
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    RgbImage::new(width, height, rgb)
}

#[inline]
fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = i32::from(a);
    let b = i32::from(b);
    let c = i32::from(c);
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Pure-Rust RFC 1950 zlib + RFC 1951 DEFLATE decompressor (stored, fixed, and dynamic Huffman).
fn inflate_zlib(data: &[u8], max_out: usize) -> Result<Vec<u8>, ForgeError> {
    if data.len() < 6 {
        return Err(ForgeError::InvalidRequest("truncated zlib stream".to_string()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || ((u16::from(cmf) * 256 + u16::from(flg)) % 31) != 0 {
        return Err(ForgeError::InvalidRequest("invalid zlib header".to_string()));
    }
    if (flg & 0x20) != 0 {
        return Err(ForgeError::InvalidRequest(
            "preset zlib dictionary unsupported in PNG".to_string(),
        ));
    }

    let mut br = BitReaderLsb::new(&data[2..data.len() - 4]);
    let mut out = Vec::with_capacity(max_out.min(1024 * 1024));

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                // Stored uncompressed block
                br.align_byte();
                let len = br.read_u16_le()? as usize;
                let nlen = br.read_u16_le()?;
                if (len as u16) != !nlen {
                    return Err(ForgeError::InvalidRequest(
                        "DEFLATE stored block NLEN mismatch".to_string(),
                    ));
                }
                if out.len() + len > max_out {
                    return Err(ForgeError::InvalidRequest(
                        "DEFLATE output exceeds expected image size".to_string(),
                    ));
                }
                let slice = br.read_aligned_bytes(len)?;
                out.extend_from_slice(slice);
            }
            1 => {
                // Fixed Huffman block
                let mut lit_lens = [0u8; 288];
                lit_lens[0..144].fill(8);
                lit_lens[144..256].fill(9);
                lit_lens[256..280].fill(7);
                lit_lens[280..288].fill(8);
                let dist_lens = [5u8; 32];
                let lit_tbl = InflateHuffman::from_lengths(&lit_lens)?;
                let dist_tbl = InflateHuffman::from_lengths(&dist_lens)?;
                decode_deflate_huffman(&mut br, &lit_tbl, &dist_tbl, &mut out, max_out)?;
            }
            2 => {
                // Dynamic Huffman block
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                const CL_ORDER: [usize; 19] = [
                    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                ];
                let mut cl_lens = [0u8; 19];
                for &idx in CL_ORDER.iter().take(hclen) {
                    cl_lens[idx] = br.read_bits(3)? as u8;
                }
                let cl_tbl = InflateHuffman::from_lengths(&cl_lens)?;
                let total = hlit + hdist;
                let mut lens = Vec::with_capacity(total);
                while lens.len() < total {
                    let sym = cl_tbl.decode(&mut br)?;
                    match sym {
                        0..=15 => lens.push(sym as u8),
                        16 => {
                            let prev = *lens.last().ok_or_else(|| {
                                ForgeError::InvalidRequest("invalid DEFLATE repeat code".to_string())
                            })?;
                            let rep = br.read_bits(2)? as usize + 3;
                            for _ in 0..rep {
                                lens.push(prev);
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            for _ in 0..rep {
                                lens.push(0);
                            }
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            for _ in 0..rep {
                                lens.push(0);
                            }
                        }
                        _ => {
                            return Err(ForgeError::InvalidRequest(
                                "invalid DEFLATE code-length symbol".to_string(),
                            ));
                        }
                    }
                    if lens.len() > total {
                        return Err(ForgeError::InvalidRequest(
                            "DEFLATE code lengths overflow".to_string(),
                        ));
                    }
                }
                let lit_tbl = InflateHuffman::from_lengths(&lens[..hlit])?;
                let dist_tbl = InflateHuffman::from_lengths(&lens[hlit..])?;
                decode_deflate_huffman(&mut br, &lit_tbl, &dist_tbl, &mut out, max_out)?;
            }
            _ => {
                return Err(ForgeError::InvalidRequest(
                    "invalid DEFLATE block type 3".to_string(),
                ));
            }
        }
        if bfinal == 1 {
            break;
        }
    }

    // Verify trailing Adler-32 checksum.
    let expected_adler = u32::from_be_bytes(data[data.len() - 4..].try_into().unwrap());
    let actual_adler = adler32(&out);
    if actual_adler != expected_adler {
        return Err(ForgeError::InvalidRequest(format!(
            "PNG zlib Adler-32 mismatch (got 0x{actual_adler:08x}, expected 0x{expected_adler:08x})"
        )));
    }
    Ok(out)
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

struct BitReaderLsb<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> BitReaderLsb<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn fill(&mut self, need: u32) {
        while self.bit_cnt < need && self.byte_pos < self.data.len() {
            self.bit_buf |= u64::from(self.data[self.byte_pos]) << self.bit_cnt;
            self.byte_pos += 1;
            self.bit_cnt += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32, ForgeError> {
        if n == 0 {
            return Ok(0);
        }
        self.fill(n);
        if self.bit_cnt < n {
            return Err(ForgeError::InvalidRequest(
                "unexpected EOF in DEFLATE bitstream".to_string(),
            ));
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop_bits = self.bit_cnt % 8;
        self.bit_buf >>= drop_bits;
        self.bit_cnt -= drop_bits;
    }

    fn read_u16_le(&mut self) -> Result<u16, ForgeError> {
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8], ForgeError> {
        let buffered_bytes = (self.bit_cnt / 8) as usize;
        self.byte_pos -= buffered_bytes;
        self.bit_buf = 0;
        self.bit_cnt = 0;
        let end = self.byte_pos.checked_add(len).ok_or_else(|| {
            ForgeError::InvalidRequest("DEFLATE stored length overflow".to_string())
        })?;
        if end > self.data.len() {
            return Err(ForgeError::InvalidRequest(
                "truncated DEFLATE stored block".to_string(),
            ));
        }
        let slice = &self.data[self.byte_pos..end];
        self.byte_pos = end;
        Ok(slice)
    }
}

struct InflateHuffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl InflateHuffman {
    fn from_lengths(lengths: &[u8]) -> Result<Self, ForgeError> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return Err(ForgeError::InvalidRequest(
                    "DEFLATE Huffman code length > 15".to_string(),
                ));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0usize; 16];
        let mut total = 0usize;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits] as usize;
        }
        let mut symbols = vec![0u16; total];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                symbols[offsets[len as usize]] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReaderLsb<'_>) -> Result<u16, ForgeError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0usize;
        for bits in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                return Ok(self.symbols[index + (code - first) as usize]);
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(ForgeError::InvalidRequest(
            "invalid DEFLATE Huffman code".to_string(),
        ))
    }
}

fn decode_deflate_huffman(
    br: &mut BitReaderLsb<'_>,
    lit_tbl: &InflateHuffman,
    dist_tbl: &InflateHuffman,
    out: &mut Vec<u8>,
    max_out: usize,
) -> Result<(), ForgeError> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    loop {
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            if out.len() >= max_out {
                return Err(ForgeError::InvalidRequest(
                    "DEFLATE output exceeded expected size".to_string(),
                ));
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= LEN_BASE.len() {
                return Err(ForgeError::InvalidRequest(
                    "invalid DEFLATE length symbol".to_string(),
                ));
            }
            let length = LEN_BASE[lidx] + br.read_bits(LEN_EXTRA[lidx])? as usize;
            let dsym = dist_tbl.decode(br)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err(ForgeError::InvalidRequest(
                    "invalid DEFLATE distance symbol".to_string(),
                ));
            }
            let dist = DIST_BASE[dsym] + br.read_bits(DIST_EXTRA[dsym])? as usize;
            if dist == 0 || dist > out.len() {
                return Err(ForgeError::InvalidRequest(
                    "invalid DEFLATE back-reference distance".to_string(),
                ));
            }
            if out.len() + length > max_out {
                return Err(ForgeError::InvalidRequest(
                    "DEFLATE back-reference exceeded expected size".to_string(),
                ));
            }
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
}

// ============================================================================
// Pure-Rust Baseline DCT JPEG Decoder (SOF0 + APP1 EXIF Orientation)
// ============================================================================

const JPEG_ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

#[derive(Clone, Default)]
struct JpegHuffman {
    counts: [u8; 16],
    symbols: Vec<u8>,
}

impl JpegHuffman {
    fn decode(&self, br: &mut JpegBitReader<'_>) -> Result<u8, ForgeError> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut idx = 0usize;
        for bits in 0..16 {
            code = (code << 1) | br.read_bit()? as i32;
            let cnt = i32::from(self.counts[bits]);
            if code - first < cnt {
                return self.symbols.get(idx + (code - first) as usize).copied().ok_or_else(|| {
                    ForgeError::InvalidRequest("JPEG Huffman symbol out of bounds".to_string())
                });
            }
            idx += cnt as usize;
            first = (first + cnt) << 1;
        }
        Err(ForgeError::InvalidRequest(
            "invalid JPEG Huffman code".to_string(),
        ))
    }
}

struct JpegBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bit_cnt: u8,
}

impl<'a> JpegBitReader<'a> {
    fn new(data: &'a [u8], start: usize) -> Self {
        Self {
            data,
            pos: start,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn next_byte(&mut self) -> Result<u8, ForgeError> {
        while self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                if self.pos >= self.data.len() {
                    return Ok(0);
                }
                let next = self.data[self.pos];
                if next == 0x00 {
                    self.pos += 1;
                    return Ok(0xFF);
                } else if next == 0xFF {
                    continue;
                } else {
                    // Encountered marker (e.g., EOI or RST): step back so caller sees marker.
                    self.pos -= 1;
                    return Ok(0);
                }
            }
            return Ok(b);
        }
        Ok(0)
    }

    fn read_bit(&mut self) -> Result<u32, ForgeError> {
        if self.bit_cnt == 0 {
            let b = self.next_byte()?;
            self.bit_buf = u32::from(b);
            self.bit_cnt = 8;
        }
        self.bit_cnt -= 1;
        Ok((self.bit_buf >> self.bit_cnt) & 1)
    }

    fn read_bits(&mut self, n: u8) -> Result<i32, ForgeError> {
        let mut v = 0i32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()? as i32;
        }
        Ok(v)
    }

    fn receive_extend(&mut self, n: u8) -> Result<i32, ForgeError> {
        if n == 0 {
            return Ok(0);
        }
        let v = self.read_bits(n)?;
        let half = 1i32 << (n - 1);
        if v < half {
            Ok(v - ((1i32 << n) - 1))
        } else {
            Ok(v)
        }
    }

    fn consume_restart_marker(&mut self) {
        self.bit_buf = 0;
        self.bit_cnt = 0;
        while self.pos + 1 < self.data.len() {
            if self.data[self.pos] == 0xFF {
                let m = self.data[self.pos + 1];
                if (0xD0..=0xD7).contains(&m) {
                    self.pos += 2;
                    return;
                }
            }
            self.pos += 1;
        }
    }
}

#[derive(Clone, Copy)]
struct JpegComp {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    qt_idx: usize,
    dc_tbl: usize,
    ac_tbl: usize,
}

/// Decode a baseline DCT JPEG (`SOF0`) and automatically apply its APP1 EXIF orientation.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage, ForgeError> {
    let orientation = parse_jpeg_exif_orientation(bytes)?;

    let mut quant_tables: [Option<[i32; 64]>; 4] = [None; 4];
    let mut dc_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<JpegHuffman>; 4] = [None, None, None, None];
    let mut width = 0u32;
    let mut height = 0u32;
    let mut comps: Vec<JpegComp> = Vec::new();
    let mut restart_interval = 0usize;
    let mut scan_start: Option<usize> = None;

    let mut pos = 2usize;
    while pos + 2 <= bytes.len() {
        if bytes[pos] != 0xFF {
            return Err(ForgeError::InvalidRequest(
                "malformed JPEG marker stream".to_string(),
            ));
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if pos + 2 > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "truncated JPEG segment".to_string(),
            ));
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(ForgeError::InvalidRequest(
                "JPEG segment exceeds buffer".to_string(),
            ));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            0xDB => {
                // DQT
                let mut p = 0usize;
                while p < seg.len() {
                    let info = seg[p];
                    p += 1;
                    let prec = info >> 4;
                    let id = (info & 0x0F) as usize;
                    if id >= 4 || prec > 1 {
                        return Err(ForgeError::InvalidRequest("invalid JPEG DQT".to_string()));
                    }
                    let mut qt = [0i32; 64];
                    if prec == 0 {
                        if p + 64 > seg.len() {
                            return Err(ForgeError::InvalidRequest("truncated DQT".to_string()));
                        }
                        for i in 0..64 {
                            qt[JPEG_ZIGZAG[i]] = i32::from(seg[p + i]);
                        }
                        p += 64;
                    } else {
                        if p + 128 > seg.len() {
                            return Err(ForgeError::InvalidRequest("truncated DQT16".to_string()));
                        }
                        for i in 0..64 {
                            qt[JPEG_ZIGZAG[i]] =
                                i32::from(u16::from_be_bytes([seg[p + 2 * i], seg[p + 2 * i + 1]]));
                        }
                        p += 128;
                    }
                    quant_tables[id] = Some(qt);
                }
            }
            0xC0 => {
                // SOF0 (Baseline DCT)
                if seg.len() < 6 {
                    return Err(ForgeError::InvalidRequest("truncated SOF0".to_string()));
                }
                let prec = seg[0];
                height = u32::from(u16::from_be_bytes([seg[1], seg[2]]));
                width = u32::from(u16::from_be_bytes([seg[3], seg[4]]));
                let ncomp = seg[5] as usize;
                validate_dimensions(width, height)?;
                if prec != 8 || (ncomp != 1 && ncomp != 3) || seg.len() < 6 + ncomp * 3 {
                    return Err(ForgeError::InvalidRequest(format!(
                        "unsupported JPEG SOF0 (precision={prec}, components={ncomp})"
                    )));
                }
                comps.clear();
                for c in 0..ncomp {
                    let id = seg[6 + c * 3];
                    let samp = seg[6 + c * 3 + 1];
                    let qt_idx = seg[6 + c * 3 + 2] as usize;
                    let h_samp = (samp >> 4) as usize;
                    let v_samp = (samp & 0x0F) as usize;
                    if !(1..=2).contains(&h_samp) || !(1..=2).contains(&v_samp) || qt_idx >= 4 {
                        return Err(ForgeError::InvalidRequest(
                            "unsupported JPEG component sampling factor".to_string(),
                        ));
                    }
                    comps.push(JpegComp {
                        id,
                        h_samp,
                        v_samp,
                        qt_idx,
                        dc_tbl: 0,
                        ac_tbl: 0,
                    });
                }
            }
            0xC2 => {
                return Err(ForgeError::InvalidRequest(
                    "progressive JPEG (SOF2) is unsupported; send baseline JPEG or PNG".to_string(),
                ));
            }
            0xC4 => {
                // DHT
                let mut p = 0usize;
                while p < seg.len() {
                    if p + 17 > seg.len() {
                        return Err(ForgeError::InvalidRequest("truncated DHT".to_string()));
                    }
                    let info = seg[p];
                    let tc = info >> 4;
                    let th = (info & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return Err(ForgeError::InvalidRequest("invalid JPEG DHT".to_string()));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[p + 1..p + 17]);
                    p += 17;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if p + total > seg.len() {
                        return Err(ForgeError::InvalidRequest("truncated DHT symbols".to_string()));
                    }
                    let tbl = JpegHuffman {
                        counts,
                        symbols: seg[p..p + total].to_vec(),
                    };
                    p += total;
                    if tc == 0 {
                        dc_tables[th] = Some(tbl);
                    } else {
                        ac_tables[th] = Some(tbl);
                    }
                }
            }
            0xDD => {
                if seg.len() != 2 {
                    return Err(ForgeError::InvalidRequest("invalid JPEG DRI".to_string()));
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            0xDA => {
                // SOS
                if seg.is_empty() || comps.is_empty() {
                    return Err(ForgeError::InvalidRequest("SOS before SOF0".to_string()));
                }
                let ns = seg[0] as usize;
                if ns != comps.len() || seg.len() < 1 + ns * 2 + 3 {
                    return Err(ForgeError::InvalidRequest("invalid JPEG SOS".to_string()));
                }
                for i in 0..ns {
                    let cid = seg[1 + i * 2];
                    let td_ta = seg[1 + i * 2 + 1];
                    let dc = (td_ta >> 4) as usize;
                    let ac = (td_ta & 0x0F) as usize;
                    if dc >= 4 || ac >= 4 {
                        return Err(ForgeError::InvalidRequest(
                            "invalid JPEG SOS Huffman selector".to_string(),
                        ));
                    }
                    if let Some(c) = comps.iter_mut().find(|c| c.id == cid) {
                        c.dc_tbl = dc;
                        c.ac_tbl = ac;
                    }
                }
                scan_start = Some(pos);
                break;
            }
            _ => {}
        }
    }

    let Some(start) = scan_start else {
        return Err(ForgeError::InvalidRequest(
            "JPEG missing SOS scan data".to_string(),
        ));
    };

    let max_h = comps.iter().map(|c| c.h_samp).max().unwrap_or(1);
    let max_v = comps.iter().map(|c| c.v_samp).max().unwrap_or(1);
    let mcu_w = max_h * 8;
    let mcu_h = max_v * 8;
    let mcu_cols = (width as usize).div_ceil(mcu_w);
    let mcu_rows = (height as usize).div_ceil(mcu_h);

    let mut br = JpegBitReader::new(bytes, start);
    let mut dc_pred = [0i32; 3];
    let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
    let mut mcu_idx = 0usize;

    for my in 0..mcu_rows {
        for mx in 0..mcu_cols {
            if restart_interval > 0 && mcu_idx > 0 && mcu_idx % restart_interval == 0 {
                br.consume_restart_marker();
                dc_pred = [0; 3];
            }
            mcu_idx += 1;

            // Decode each component's blocks inside this MCU.
            let mut comp_planes = [[[0.0f64; 64]; 4]; 3];
            for (ci, comp) in comps.iter().enumerate() {
                let qt = quant_tables[comp.qt_idx].as_ref().ok_or_else(|| {
                    ForgeError::InvalidRequest("JPEG missing DQT table".to_string())
                })?;
                let dc_t = dc_tables[comp.dc_tbl].as_ref().ok_or_else(|| {
                    ForgeError::InvalidRequest("JPEG missing DC Huffman table".to_string())
                })?;
                let ac_t = ac_tables[comp.ac_tbl].as_ref().ok_or_else(|| {
                    ForgeError::InvalidRequest("JPEG missing AC Huffman table".to_string())
                })?;

                let mut blk_idx = 0usize;
                for _bv in 0..comp.v_samp {
                    for _bh in 0..comp.h_samp {
                        let mut coeffs = [0i32; 64];
                        let dc_cat = dc_t.decode(&mut br)?;
                        if dc_cat > 11 {
                            return Err(ForgeError::InvalidRequest(
                                "JPEG invalid DC category".to_string(),
                            ));
                        }
                        dc_pred[ci] += br.receive_extend(dc_cat)?;
                        coeffs[0] = dc_pred[ci] * qt[0];

                        let mut k = 1usize;
                        while k < 64 {
                            let rs = ac_t.decode(&mut br)?;
                            if rs == 0 {
                                break; // EOB
                            }
                            let run = (rs >> 4) as usize;
                            let size = rs & 0x0F;
                            if rs == 0xF0 {
                                k += 16;
                                continue;
                            }
                            k += run;
                            if k >= 64 {
                                break;
                            }
                            let val = br.receive_extend(size)?;
                            let zz = JPEG_ZIGZAG[k];
                            coeffs[zz] = val * qt[zz];
                            k += 1;
                        }

                        comp_planes[ci][blk_idx] = idct_8x8(&coeffs);
                        blk_idx += 1;
                    }
                }
            }

            // Convert MCU pixels to RGB.
            let x0 = mx * mcu_w;
            let y0 = my * mcu_h;
            for py in 0..mcu_h {
                let iy = y0 + py;
                if iy >= height as usize {
                    continue;
                }
                for px in 0..mcu_w {
                    let ix = x0 + px;
                    if ix >= width as usize {
                        continue;
                    }
                    let sample_comp = |ci: usize| -> f64 {
                        let c = &comps[ci];
                        let sx = px * c.h_samp / max_h;
                        let sy = py * c.v_samp / max_v;
                        let bx = sx / 8;
                        let by = sy / 8;
                        let blk = by * c.h_samp + bx;
                        comp_planes[ci][blk][(sy % 8) * 8 + (sx % 8)]
                    };
                    let (r, g, b) = if comps.len() == 1 {
                        let yv = clamp_u8(sample_comp(0) + 128.0);
                        (yv, yv, yv)
                    } else {
                        let yv = sample_comp(0) + 128.0;
                        let cb = sample_comp(1);
                        let cr = sample_comp(2);
                        let r = clamp_u8(yv + 1.402 * cr);
                        let g = clamp_u8(yv - 0.344136 * cb - 0.714136 * cr);
                        let b = clamp_u8(yv + 1.772 * cb);
                        (r, g, b)
                    };
                    let dst = (iy * (width as usize) + ix) * 3;
                    rgb[dst] = r;
                    rgb[dst + 1] = g;
                    rgb[dst + 2] = b;
                }
            }
        }
    }

    let raw_img = RgbImage::new(width, height, rgb)?;
    apply_exif_orientation(raw_img, orientation)
}

#[inline]
fn clamp_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

/// Exact separable 8x8 IEEE-1180 inverse DCT (`f64`).
fn idct_8x8(coeffs: &[i32; 64]) -> [f64; 64] {
    use std::f64::consts::PI;
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

    let mut tmp = [0.0f64; 64];
    for y in 0..8 {
        for x in 0..8 {
            let mut sum = 0.0;
            for u in 0..8 {
                let cu = if u == 0 { INV_SQRT2 } else { 1.0 };
                let angle = ((2 * x + 1) as f64) * (u as f64) * PI / 16.0;
                sum += cu * (coeffs[y * 8 + u] as f64) * angle.cos();
            }
            tmp[y * 8 + x] = 0.5 * sum;
        }
    }
    let mut out = [0.0f64; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0;
            for v in 0..8 {
                let cv = if v == 0 { INV_SQRT2 } else { 1.0 };
                let angle = ((2 * y + 1) as f64) * (v as f64) * PI / 16.0;
                sum += cv * tmp[v * 8 + x] * angle.cos();
            }
            out[y * 8 + x] = 0.5 * sum;
        }
    }
    out
}

// ============================================================================
// Bilinear RGB Resize & Contract-Driven Patch Packing
// ============================================================================

/// Exact bilinear RGB resize.
pub fn resize_rgb_bilinear(img: &RgbImage, dst_w: u32, dst_h: u32) -> Result<RgbImage, ForgeError> {
    validate_dimensions(dst_w, dst_h)?;
    if img.width == dst_w && img.height == dst_h {
        return Ok(img.clone());
    }
    let sw = img.width as usize;
    let sh = img.height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * 3];

    let scale_x = (sw as f64) / (dw as f64);
    let scale_y = (sh as f64) / (dh as f64);

    for dy in 0..dh {
        let fy = ((dy as f64 + 0.5) * scale_y - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0 as f64);
        for dx in 0..dw {
            let fx = ((dx as f64 + 0.5) * scale_x - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0 as f64);

            let p00 = (y0 * sw + x0) * 3;
            let p01 = (y0 * sw + x1) * 3;
            let p10 = (y1 * sw + x0) * 3;
            let p11 = (y1 * sw + x1) * 3;
            let dst = (dy * dw + dx) * 3;
            for c in 0..3 {
                let top = f64::from(img.rgb[p00 + c]) * (1.0 - wx)
                    + f64::from(img.rgb[p01 + c]) * wx;
                let bot = f64::from(img.rgb[p10 + c]) * (1.0 - wx)
                    + f64::from(img.rgb[p11 + c]) * wx;
                let v = top * (1.0 - wy) + bot * wy;
                out[dst + c] = clamp_u8(v);
            }
        }
    }
    RgbImage::new(dst_w, dst_h, out)
}

/// Select the target `(grid_h, grid_w)` patch dimensions respecting `VisionCapacity.patch_capacities`
/// and `ImagePreprocessorKind` / `ImageLayoutKind`.
fn compute_patch_grid(
    img: &RgbImage,
    capacity: &VisionCapacity,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
    patch_size: u32,
) -> Result<(u32, u32), ForgeError> {
    let max_patches = *capacity.patch_capacities.last().ok_or_else(|| {
        ForgeError::InvalidRequest("vision contract has empty patch_capacities".to_string())
    })? as u32;
    let merge_mult: u32 = if matches!(preprocessor, ImagePreprocessorKind::PatchMerge)
        || matches!(layout, ImageLayoutKind::MergedSpatial2x2)
    {
        2
    } else {
        1
    };

    let (mut gh, mut gw) = match preprocessor {
        ImagePreprocessorKind::StandardRgbResize => {
            // Square grid whose patch count fits the largest bucket (or closest square <= max_patches).
            let side = ((max_patches as f64).sqrt().floor() as u32).max(merge_mult);
            let aligned = (side / merge_mult).max(1) * merge_mult;
            (aligned, aligned)
        }
        ImagePreprocessorKind::DynamicPatchGrid
        | ImagePreprocessorKind::PatchMerge
        | ImagePreprocessorKind::RowMajorGrid
        | ImagePreprocessorKind::PaddedGrid => {
            let nat_h = img.height.div_ceil(patch_size).max(merge_mult);
            let nat_w = img.width.div_ceil(patch_size).max(merge_mult);
            let mut h_p = nat_h.div_ceil(merge_mult) * merge_mult;
            let mut w_p = nat_w.div_ceil(merge_mult) * merge_mult;
            if u64::from(h_p) * u64::from(w_p) > u64::from(max_patches) {
                let scale = ((max_patches as f64) / ((h_p as f64) * (w_p as f64))).sqrt();
                h_p = (((h_p as f64 * scale).floor() as u32) / merge_mult).max(1) * merge_mult;
                w_p = (((w_p as f64 * scale).floor() as u32) / merge_mult).max(1) * merge_mult;
                while u64::from(h_p) * u64::from(w_p) > u64::from(max_patches) {
                    if h_p >= w_p && h_p > merge_mult {
                        h_p -= merge_mult;
                    } else if w_p > merge_mult {
                        w_p -= merge_mult;
                    } else {
                        break;
                    }
                }
            }
            (h_p, w_p)
        }
        ImagePreprocessorKind::Unspecified => {
            return Err(ForgeError::InvalidRequest(
                "ImagePreprocessorKind::Unspecified is rejected".to_string(),
            ));
        }
    };

    gh = gh.max(merge_mult);
    gw = gw.max(merge_mult);
    if u64::from(gh) * u64::from(gw) > u64::from(max_patches) {
        return Err(ForgeError::InvalidRequest(format!(
            "computed patch grid {gh}x{gw} exceeds max patch capacity {max_patches}"
        )));
    }
    Ok((gh, gw))
}

/// Decode, EXIF-orient, resize, and CPU-pack multimodal image URIs for `VALUE_SOURCE_IMAGE_TENSOR = 20`.
pub fn pack_image_data_uris(
    image_urls: &[String],
    capacity: &VisionCapacity,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
) -> Result<PackedVisionInput, ForgeError> {
    if image_urls.is_empty() {
        return Ok(PackedVisionInput {
            image_count: 0,
            patch_counts: Vec::new(),
            grid_thw: Vec::new(),
            packed_bytes: Vec::new(),
        });
    }
    if !capacity.is_vision_enabled() {
        return Err(ForgeError::InvalidRequest(
            "this model core does not accept image inputs (vision.max_images == 0)".to_string(),
        ));
    }
    if (image_urls.len() as u64) > capacity.max_images {
        return Err(ForgeError::InvalidRequest(format!(
            "request supplied {} images, exceeding max_images={}",
            image_urls.len(),
            capacity.max_images
        )));
    }
    if preprocessor == ImagePreprocessorKind::Unspecified
        || layout == ImageLayoutKind::Unspecified
    {
        return Err(ForgeError::InvalidRequest(
            "vision contract missing image_preprocessor or image_layout".to_string(),
        ));
    }

    let mut raw_images = Vec::with_capacity(image_urls.len());
    for url in image_urls {
        let (_mime, raw) = parse_image_data_uri(url)?;
        raw_images.push(raw);
    }
    pack_raw_images(&raw_images, capacity, preprocessor, layout, DEFAULT_PATCH_SIZE)
}

/// Decode raw JPEG/PNG/BMP image buffers, apply EXIF orientation, resize, and pack patches.
pub fn pack_raw_images(
    raw_images: &[Vec<u8>],
    capacity: &VisionCapacity,
    preprocessor: ImagePreprocessorKind,
    layout: ImageLayoutKind,
    patch_size: u32,
) -> Result<PackedVisionInput, ForgeError> {
    if raw_images.is_empty() {
        return Ok(PackedVisionInput {
            image_count: 0,
            patch_counts: Vec::new(),
            grid_thw: Vec::new(),
            packed_bytes: Vec::new(),
        });
    }
    if !capacity.is_vision_enabled() {
        return Err(ForgeError::InvalidRequest(
            "vision disabled in contract (max_images == 0)".to_string(),
        ));
    }
    if (raw_images.len() as u64) > capacity.max_images {
        return Err(ForgeError::InvalidRequest(format!(
            "image count {} exceeds max_images {}",
            raw_images.len(),
            capacity.max_images
        )));
    }
    if patch_size == 0 || patch_size > 64 {
        return Err(ForgeError::InvalidRequest(format!(
            "invalid patch_size {patch_size}"
        )));
    }

    let mut patch_counts = Vec::with_capacity(raw_images.len());
    let mut grid_thw = Vec::with_capacity(raw_images.len());
    let mut packed_bytes = Vec::new();
    let merge_2x2 = matches!(preprocessor, ImagePreprocessorKind::PatchMerge)
        || matches!(layout, ImageLayoutKind::MergedSpatial2x2);

    for raw in raw_images {
        let img = decode_image_bytes(raw)?;
        let (gh, gw) = compute_patch_grid(&img, capacity, preprocessor, layout, patch_size)?;
        let resized = resize_rgb_bilinear(&img, gw * patch_size, gh * patch_size)?;
        let ps = patch_size as usize;
        let rw = resized.width as usize;

        let push_patch = |py: usize, px: usize, out: &mut Vec<u8>| {
            for dy in 0..ps {
                let y = py * ps + dy;
                for dx in 0..ps {
                    let x = px * ps + dx;
                    let idx = (y * rw + x) * 3;
                    for c in 0..3 {
                        let norm = (f32::from(resized.rgb[idx + c]) / 255.0) * 2.0 - 1.0;
                        out.extend_from_slice(&norm.to_le_bytes());
                    }
                }
            }
        };

        if merge_2x2 {
            // 2x2 spatial-merge block ordering: (2*by, 2*bx), (2*by, 2*bx+1), (2*by+1, 2*bx), (2*by+1, 2*bx+1)
            for by in 0..(gh as usize / 2) {
                for bx in 0..(gw as usize / 2) {
                    push_patch(by * 2, bx * 2, &mut packed_bytes);
                    push_patch(by * 2, bx * 2 + 1, &mut packed_bytes);
                    push_patch(by * 2 + 1, bx * 2, &mut packed_bytes);
                    push_patch(by * 2 + 1, bx * 2 + 1, &mut packed_bytes);
                }
            }
        } else {
            for py in 0..gh as usize {
                for px in 0..gw as usize {
                    push_patch(py, px, &mut packed_bytes);
                }
            }
        }

        patch_counts.push((gh as usize) * (gw as usize));
        grid_thw.push([1, gh, gw]);
    }

    Ok(PackedVisionInput {
        image_count: raw_images.len(),
        patch_counts,
        grid_thw,
        packed_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid uncompressed 24-bit BMP image for unit tests.
    fn encode_test_bmp(img: &RgbImage) -> Vec<u8> {
        let w = img.width as usize;
        let h = img.height as usize;
        let row_stride = (w * 3 + 3) & !3;
        let pixel_bytes = row_stride * h;
        let file_size = 54 + pixel_bytes;
        let mut out = vec![0u8; file_size];
        out[0..2].copy_from_slice(b"BM");
        out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&(img.width as i32).to_le_bytes());
        out[22..26].copy_from_slice(&(img.height as i32).to_le_bytes()); // bottom-up
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&24u16.to_le_bytes());
        for y in 0..h {
            let dst_row = h - 1 - y;
            for x in 0..w {
                let s = (y * w + x) * 3;
                let d = 54 + dst_row * row_stride + x * 3;
                out[d] = img.rgb[s + 2];
                out[d + 1] = img.rgb[s + 1];
                out[d + 2] = img.rgb[s];
            }
        }
        out
    }

    /// Build a minimal valid PNG (8-bit RGB, filter 0/1, stored zlib block) for unit tests.
    fn encode_test_png(img: &RgbImage) -> Vec<u8> {
        let w = img.width as usize;
        let h = img.height as usize;
        let mut scanlines = Vec::with_capacity(h * (1 + w * 3));
        for y in 0..h {
            // Exercise PNG Sub filter (type 1) on odd rows and None (type 0) on even rows!
            if y % 2 == 0 {
                scanlines.push(0u8);
                scanlines.extend_from_slice(&img.rgb[y * w * 3..(y + 1) * w * 3]);
            } else {
                scanlines.push(1u8);
                let row = &img.rgb[y * w * 3..(y + 1) * w * 3];
                for i in 0..row.len() {
                    let left = if i >= 3 { row[i - 3] } else { 0 };
                    scanlines.push(row[i].wrapping_sub(left));
                }
            }
        }
        // Wrap in RFC 1950 zlib (stored DEFLATE block).
        let mut zlib = Vec::new();
        zlib.push(0x78);
        zlib.push(0x01);
        zlib.push(0x01); // BFINAL=1, BTYPE=00
        let len = scanlines.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(&scanlines);
        zlib.extend_from_slice(&adler32(&scanlines).to_be_bytes());

        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let push_chunk = |out: &mut Vec<u8>, tag: &[u8; 4], body: &[u8]| {
            out.extend_from_slice(&(body.len() as u32).to_be_bytes());
            out.extend_from_slice(tag);
            out.extend_from_slice(body);
            out.extend_from_slice(&[0u8; 4]);
        };
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&img.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&img.height.to_be_bytes());
        ihdr[8] = 8;
        ihdr[9] = 2; // RGB
        push_chunk(&mut out, b"IHDR", &ihdr);
        push_chunk(&mut out, b"IDAT", &zlib);
        push_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Build a minimal valid baseline 1-component (grayscale) 16x8 JPEG (2x1 MCUs) where MCU(0,0)
    /// has bright value ~240 and MCU(1,0) has dark value ~20, carrying an exact APP1 EXIF orientation.
    fn encode_test_jpeg_with_exif(orientation: u16, little_endian: bool) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // APP1 EXIF segment
        let mut tiff = Vec::new();
        if little_endian {
            tiff.extend_from_slice(b"II");
            tiff.extend_from_slice(&42u16.to_le_bytes());
            tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
            tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
            tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
            tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
            tiff.extend_from_slice(&1u32.to_le_bytes()); // count = 1
            tiff.extend_from_slice(&orientation.to_le_bytes());
            tiff.extend_from_slice(&0u16.to_le_bytes());
            tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        } else {
            tiff.extend_from_slice(b"MM");
            tiff.extend_from_slice(&42u16.to_be_bytes());
            tiff.extend_from_slice(&8u32.to_be_bytes());
            tiff.extend_from_slice(&1u16.to_be_bytes());
            tiff.extend_from_slice(&0x0112u16.to_be_bytes());
            tiff.extend_from_slice(&3u16.to_be_bytes());
            tiff.extend_from_slice(&1u32.to_be_bytes());
            tiff.extend_from_slice(&orientation.to_be_bytes());
            tiff.extend_from_slice(&0u16.to_be_bytes());
            tiff.extend_from_slice(&0u32.to_be_bytes());
        }
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);
        out.extend_from_slice(&[0xFF, 0xE1]);
        out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&app1);

        // DQT table 0: all 1s
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 67, 0x00]);
        out.extend_from_slice(&[1u8; 64]);

        // SOF0: 16x8 grayscale (1 component, 1x1 sampling)
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 11, 8, // precision=8
            0x00, 8, // height=8
            0x00, 16, // width=16
            1,  // 1 component
            1, 0x11, 0, // id=1, 1x1, qt=0
        ]);

        // DHT DC table 0: symbols 0 (code 0), 10 (code 10), 11 (code 11)
        // counts: 1 code of len 1 (sym=0), 2 codes of len 2 (sym=10, sym=11)
        let mut dc_dht = vec![0x00u8]; // tc=0, th=0
        dc_dht.extend_from_slice(&[1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        dc_dht.extend_from_slice(&[0, 10, 11]);
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((dc_dht.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&dc_dht);

        // DHT AC table 0: 1 code of len 1 -> EOB (0x00)
        let mut ac_dht = vec![0x10u8]; // tc=1, th=0
        ac_dht.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ac_dht.push(0x00);
        out.extend_from_slice(&[0xFF, 0xC4]);
        out.extend_from_slice(&((ac_dht.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&ac_dht);

        // SOS: 1 component
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0]);

        // Entropy bits:
        // Block 0 (left 8x8): DC delta = +896 (cat 10, code `10`, bits 10_1110000000 -> pixel 128 + 896/8 = 240), AC EOB (`0`)
        // Block 1 (right 8x8): DC delta = -1760 (cat 11, code `11`, val -1760 => bits = 2047 - 1760 = 287 = 00100011111 -> dc = -864 -> pixel 128 - 108 = 20), AC EOB (`0`)
        let mut bits: Vec<u8> = Vec::new();
        let push_bits = |bits: &mut Vec<u8>, val: u32, n: u8| {
            for i in (0..n).rev() {
                bits.push(((val >> i) & 1) as u8);
            }
        };
        // Block 0: DC cat=10 (`10`), val=+896 (`1110000000`), AC EOB (`0`)
        push_bits(&mut bits, 0b10, 2);
        push_bits(&mut bits, 896, 10);
        push_bits(&mut bits, 0, 1);
        // Block 1: DC cat=11 (`11`), val=-1760 (encoded as 2047-1760=287), AC EOB (`0`)
        push_bits(&mut bits, 0b11, 2);
        push_bits(&mut bits, 2047 - 1760, 11);
        push_bits(&mut bits, 0, 1);
        while bits.len() % 8 != 0 {
            bits.push(1);
        }
        for chunk in bits.chunks_exact(8) {
            let mut b = 0u8;
            for &bit in chunk {
                b = (b << 1) | bit;
            }
            out.push(b);
            if b == 0xFF {
                out.push(0x00); // JPEG byte-stuffing
            }
        }
        out.extend_from_slice(&[0xFF, 0xD9]); // EOI
        out
    }

    fn encode_base64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
        for chunk in bytes.chunks(3) {
            let b0 = chunk[0];
            let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
            let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            if chunk.len() > 1 {
                out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(TABLE[(b2 & 0x3F) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn exif_orientations_1_3_6_8_pixel_exact_transforms() {
        // 3x2 image with unique RGB values at every coordinate (x, y):
        //   (0,0)=A  (1,0)=B  (2,0)=C
        //   (0,1)=D  (1,1)=E  (2,1)=F
        let a = [10, 0, 0];
        let b = [20, 0, 0];
        let c = [30, 0, 0];
        let d = [40, 0, 0];
        let e = [50, 0, 0];
        let f = [60, 0, 0];
        let mut rgb = Vec::new();
        for p in [a, b, c, d, e, f] {
            rgb.extend_from_slice(&p);
        }
        let img = RgbImage::new(3, 2, rgb).unwrap();

        // Orientation 1: identity (3x2)
        let o1 = apply_exif_orientation(img.clone(), 1).unwrap();
        assert_eq!((o1.width, o1.height), (3, 2));
        assert_eq!(o1.pixel(0, 0), a);
        assert_eq!(o1.pixel(2, 1), f);

        // Orientation 3: 180 deg rotation (3x2):
        //   F E D
        //   C B A
        let o3 = apply_exif_orientation(img.clone(), 3).unwrap();
        assert_eq!((o3.width, o3.height), (3, 2));
        assert_eq!(o3.pixel(0, 0), f);
        assert_eq!(o3.pixel(1, 0), e);
        assert_eq!(o3.pixel(2, 0), d);
        assert_eq!(o3.pixel(0, 1), c);
        assert_eq!(o3.pixel(1, 1), b);
        assert_eq!(o3.pixel(2, 1), a);

        // Orientation 6: 90 deg CW (2x3):
        //   D A
        //   E B
        //   F C
        let o6 = apply_exif_orientation(img.clone(), 6).unwrap();
        assert_eq!((o6.width, o6.height), (2, 3));
        assert_eq!(o6.pixel(0, 0), d);
        assert_eq!(o6.pixel(1, 0), a);
        assert_eq!(o6.pixel(0, 1), e);
        assert_eq!(o6.pixel(1, 1), b);
        assert_eq!(o6.pixel(0, 2), f);
        assert_eq!(o6.pixel(1, 2), c);

        // Orientation 8: 270 deg CW / 90 deg CCW (2x3):
        //   C F
        //   B E
        //   A D
        let o8 = apply_exif_orientation(img, 8).unwrap();
        assert_eq!((o8.width, o8.height), (2, 3));
        assert_eq!(o8.pixel(0, 0), c);
        assert_eq!(o8.pixel(1, 0), f);
        assert_eq!(o8.pixel(0, 1), b);
        assert_eq!(o8.pixel(1, 1), e);
        assert_eq!(o8.pixel(0, 2), a);
        assert_eq!(o8.pixel(1, 2), d);
    }

    #[test]
    fn jpeg_app1_exif_decode_honors_orientations_1_3_6_8_both_endiannesses() {
        // Raw 16x8 JPEG has bright (~240) on left 8x8 and dark (~20) on right 8x8.
        for little_endian in [true, false] {
            // Orientation 1: 16x8, bright at (2,2), dark at (12,2)
            let j1 = encode_test_jpeg_with_exif(1, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j1).unwrap(), 1);
            let i1 = decode_image_bytes(&j1).unwrap();
            assert_eq!((i1.width, i1.height), (16, 8));
            assert!(i1.pixel(2, 2)[0] > 200);
            assert!(i1.pixel(12, 2)[0] < 50);

            // Orientation 3 (180 deg): 16x8, dark at (2,2), bright at (12,2)
            let j3 = encode_test_jpeg_with_exif(3, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j3).unwrap(), 3);
            let i3 = decode_image_bytes(&j3).unwrap();
            assert_eq!((i3.width, i3.height), (16, 8));
            assert!(i3.pixel(2, 2)[0] < 50);
            assert!(i3.pixel(12, 2)[0] > 200);

            // Orientation 6 (90 CW): 8x16, bright at top (2,2), dark at bottom (2,12)
            let j6 = encode_test_jpeg_with_exif(6, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j6).unwrap(), 6);
            let i6 = decode_image_bytes(&j6).unwrap();
            assert_eq!((i6.width, i6.height), (8, 16));
            assert!(i6.pixel(2, 2)[0] > 200);
            assert!(i6.pixel(2, 12)[0] < 50);

            // Orientation 8 (270 CW): 8x16, dark at top (2,2), bright at bottom (2,12)
            let j8 = encode_test_jpeg_with_exif(8, little_endian);
            assert_eq!(parse_jpeg_exif_orientation(&j8).unwrap(), 8);
            let i8 = decode_image_bytes(&j8).unwrap();
            assert_eq!((i8.width, i8.height), (8, 16));
            assert!(i8.pixel(2, 2)[0] < 50);
            assert!(i8.pixel(2, 12)[0] > 200);
        }
    }

    #[test]
    fn png_bmp_decode_patch_packing_and_fail_closed_dos_caps() {
        let mut rgb = Vec::with_capacity(28 * 28 * 3);
        for y in 0..28u32 {
            for x in 0..28u32 {
                rgb.push((x * 9) as u8);
                rgb.push((y * 9) as u8);
                rgb.push(((x + y) * 4) as u8);
            }
        }
        let img = RgbImage::new(28, 28, rgb).unwrap();
        let png = encode_test_png(&img);
        let bmp = encode_test_bmp(&img);

        assert_eq!(decode_image_bytes(&png).unwrap(), img);
        assert_eq!(decode_image_bytes(&bmp).unwrap(), img);

        let png_uri = format!("data:image/png;base64,{}", encode_base64(&png));
        let bmp_uri = format!("data:image/bmp;base64,{}", encode_base64(&bmp));

        let cap = VisionCapacity {
            feature_slots: 16,
            features_per_request: 8,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![4, 16],
        };

        // DynamicPatchGrid + PatchMerge packing of 28x28 (2x2 patches of 14x14 = 4 patches)
        for prep in [
            ImagePreprocessorKind::StandardRgbResize,
            ImagePreprocessorKind::DynamicPatchGrid,
            ImagePreprocessorKind::PatchMerge,
        ] {
            let packed = pack_image_data_uris(
                &[png_uri.clone(), bmp_uri.clone()],
                &cap,
                prep,
                ImageLayoutKind::MergedSpatial2x2,
            )
            .expect("pack valid images");
            assert_eq!(packed.image_count, 2);
            let total_patches: usize = packed.patch_counts.iter().sum();
            assert_eq!(
                packed.packed_bytes.len(),
                total_patches * 14 * 14 * 3 * 4,
                "f32 patch byte count must match exact geometry"
            );
        }

        // Fail-closed: exceeding max_images rejected.
        assert!(
            pack_image_data_uris(
                &[png_uri.clone(), bmp_uri.clone(), png_uri.clone()],
                &cap,
                ImagePreprocessorKind::DynamicPatchGrid,
                ImageLayoutKind::PatchFlatNhwc,
            )
            .is_err()
        );

        // Fail-closed: text-only contract rejects images.
        assert!(
            pack_image_data_uris(
                &[png_uri],
                &VisionCapacity::text_only(),
                ImagePreprocessorKind::StandardRgbResize,
                ImageLayoutKind::PatchFlatNhwc,
            )
            .is_err()
        );

        // Fail-closed: malformed data URI, corrupt PNG, invalid EXIF orientation (9), oversized dimensions.
        assert!(parse_image_data_uri("https://example.com/cat.jpg").is_err());
        assert!(parse_image_data_uri("data:image/png;base64,!!!not-base64!!!").is_err());
        assert!(decode_image_bytes(b"not an image").is_err());
        assert!(decode_image_bytes(b"\x89PNG\r\n\x1a\ntruncated").is_err());
        let bad_exif_jpeg = encode_test_jpeg_with_exif(9, true);
        assert!(decode_image_bytes(&bad_exif_jpeg).is_err());
        assert!(validate_dimensions(MAX_IMAGE_DIMENSION + 1, 16).is_err());
        assert!(validate_dimensions(4097, 4097).is_err());
    }
}
