//! Zstd-compressed executable (`MTL4Archive` / `Program`) codec with signed decoded lengths
//! and 4 MiB compressed-chunk SHA-256 commitments.
//!
//! Security & integrity invariants:
//! - Chunk count mismatch (`ceil(stored_nbytes / 4 MiB) != chunk_sha256.len()`) fails BEFORE
//!   any zstd decoder is instantiated or fed bytes.
//! - Every 4 MiB compressed chunk is SHA-256 authenticated against `chunk_sha256[i]` BEFORE
//!   passing it to the zstd decompressor.
//! - Single zstd frame only, 8 MiB window cap (`window_log <= 23`), 4 TiB stored/decoded cap,
//!   no truncated frames, no trailing bytes, exact `decoded_nbytes` match.

use std::io::{Cursor, Read, Write};

use sha2::{Digest, Sha256};

use crate::error::IngotError;
use crate::proto::{ExecutableKind, ExecutableResource, PayloadSlice};

/// Fixed compressed chunk commitment granularity: 4 MiB.
pub const EXECUTABLE_CHUNK_NBYTES: u32 = 4 * 1024 * 1024;
/// Maximum zstd window log accepted by the decoder (2^23 = 8 MiB).
pub const EXECUTABLE_MAX_WINDOW_LOG: u32 = 23;
/// Maximum stored or decoded executable size (4 TiB).
pub const MAX_EXECUTABLE_NBYTES: u64 = 4 * 1024 * 1024 * 1024 * 1024;
/// Zstd compression level used by the exporter.
pub const EXECUTABLE_ZSTD_LEVEL: i32 = 3;

/// Result of encoding an executable payload (`MTL4Archive` or `Program`).
#[derive(Debug, Clone)]
pub struct EncodedExecutable {
    pub compressed_bytes: Vec<u8>,
    pub payload_id: [u8; 32],
    pub resource: ExecutableResource,
}

/// Compress raw executable bytes into a single bounded zstd level-3 frame (window <= 8 MiB)
/// and compute 4 MiB compressed-chunk SHA-256 commitments.
pub fn encode_executable(
    resource_id: u64,
    kind: ExecutableKind,
    raw_bytes: &[u8],
) -> Result<EncodedExecutable, IngotError> {
    if kind == ExecutableKind::Unspecified {
        return Err(IngotError::Executable(
            "ExecutableKind::Unspecified is rejected".to_string(),
        ));
    }
    let decoded_nbytes = raw_bytes.len() as u64;
    if decoded_nbytes > MAX_EXECUTABLE_NBYTES {
        return Err(IngotError::Executable(format!(
            "executable decoded size {decoded_nbytes} exceeds 4 TiB cap"
        )));
    }

    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), EXECUTABLE_ZSTD_LEVEL)
        .map_err(|e| IngotError::Executable(format!("failed to create zstd encoder: {e}")))?;
    encoder
        .window_log(EXECUTABLE_MAX_WINDOW_LOG)
        .map_err(|e| IngotError::Executable(format!("failed to cap zstd window log: {e}")))?;
    encoder
        .include_contentsize(true)
        .map_err(|e| IngotError::Executable(format!("failed to enable zstd content size: {e}")))?;
    encoder
        .write_all(raw_bytes)
        .map_err(|e| IngotError::Executable(format!("zstd compress write failed: {e}")))?;
    let compressed_bytes = encoder
        .finish()
        .map_err(|e| IngotError::Executable(format!("zstd compress finish failed: {e}")))?;

    let stored_nbytes = compressed_bytes.len() as u64;
    if stored_nbytes > MAX_EXECUTABLE_NBYTES {
        return Err(IngotError::Executable(format!(
            "compressed executable size {stored_nbytes} exceeds 4 TiB cap"
        )));
    }

    let payload_digest = Sha256::digest(&compressed_bytes);
    let mut payload_id = [0u8; 32];
    payload_id.copy_from_slice(&payload_digest);

    let chunk_size = EXECUTABLE_CHUNK_NBYTES as usize;
    let mut chunk_sha256 = Vec::new();
    for chunk in compressed_bytes.chunks(chunk_size) {
        let d = Sha256::digest(chunk);
        chunk_sha256.push(d.to_vec());
    }

    let resource = ExecutableResource {
        resource_id,
        kind: kind as i32,
        stored: Some(PayloadSlice {
            payload_id: payload_id.to_vec(),
            offset: 0,
            nbytes: stored_nbytes,
        }),
        decoded_nbytes,
        chunk_nbytes: EXECUTABLE_CHUNK_NBYTES,
        chunk_sha256,
    };

    Ok(EncodedExecutable {
        compressed_bytes,
        payload_id,
        resource,
    })
}

/// Validate `ExecutableResource` metadata and chunk commitments BEFORE instantiating any
/// zstd decoder, then decode a single bounded frame and verify exact `decoded_nbytes`.
pub fn verify_and_decode_executable(
    resource: &ExecutableResource,
    stored_bytes: &[u8],
) -> Result<Vec<u8>, IngotError> {
    let kind = ExecutableKind::try_from(resource.kind).unwrap_or(ExecutableKind::Unspecified);
    if kind == ExecutableKind::Unspecified {
        return Err(IngotError::Executable(
            "ExecutableResource has ExecutableKind::Unspecified".to_string(),
        ));
    }
    let slice = resource.stored.as_ref().ok_or_else(|| {
        IngotError::Executable("ExecutableResource missing stored PayloadSlice".to_string())
    })?;
    if resource.chunk_nbytes != EXECUTABLE_CHUNK_NBYTES {
        return Err(IngotError::Executable(format!(
            "unsupported executable chunk_nbytes {} (expected {EXECUTABLE_CHUNK_NBYTES})",
            resource.chunk_nbytes
        )));
    }
    if slice.nbytes > MAX_EXECUTABLE_NBYTES || resource.decoded_nbytes > MAX_EXECUTABLE_NBYTES {
        return Err(IngotError::Executable(
            "executable size exceeds 4 TiB bound".to_string(),
        ));
    }
    if stored_bytes.len() as u64 != slice.nbytes {
        return Err(IngotError::Executable(format!(
            "stored executable byte length {} != signed slice length {}",
            stored_bytes.len(),
            slice.nbytes
        )));
    }

    // CRITICAL GATE: Verify chunk count BEFORE decoder creation or decompression.
    let expected_chunks = if slice.nbytes == 0 {
        0usize
    } else {
        usize::try_from(slice.nbytes.div_ceil(u64::from(resource.chunk_nbytes))).map_err(|_| {
            IngotError::Executable("expected chunk count exceeds usize".to_string())
        })?
    };
    if resource.chunk_sha256.len() != expected_chunks {
        return Err(IngotError::Executable(format!(
            "chunk commitment count mismatch before decode: got {}, expected {expected_chunks}",
            resource.chunk_sha256.len()
        )));
    }

    // Authenticate every compressed chunk against its signed SHA-256 commitment BEFORE decode.
    let chunk_size = resource.chunk_nbytes as usize;
    for (idx, (chunk, expected_digest)) in stored_bytes
        .chunks(chunk_size)
        .zip(resource.chunk_sha256.iter())
        .enumerate()
    {
        if expected_digest.len() != 32 {
            return Err(IngotError::Executable(format!(
                "chunk {idx} commitment digest length {} != 32",
                expected_digest.len()
            )));
        }
        let actual = Sha256::digest(chunk);
        if actual.as_slice() != expected_digest.as_slice() {
            return Err(IngotError::Executable(format!(
                "chunk {idx} SHA-256 verification failed before decode"
            )));
        }
    }

    // All chunks authenticated. Now decode exactly one zstd frame with an 8 MiB window cap.
    let expected_decoded = usize::try_from(resource.decoded_nbytes).map_err(|_| {
        IngotError::Executable("decoded_nbytes exceeds usize".to_string())
    })?;

    let mut decoder = zstd::stream::read::Decoder::with_buffer(Cursor::new(stored_bytes))
        .map_err(|e| IngotError::Executable(format!("failed to create zstd decoder: {e}")))?;
    decoder
        .window_log_max(EXECUTABLE_MAX_WINDOW_LOG)
        .map_err(|e| IngotError::Executable(format!("failed to cap zstd decoder window: {e}")))?;
    // Enforce single frame only: reject concatenated/extra frames or trailing garbage.
    let mut decoder = decoder.single_frame();

    let mut decoded = Vec::with_capacity(expected_decoded.min(16 * 1024 * 1024));
    let mut limited = (&mut decoder).take(resource.decoded_nbytes.saturating_add(1));
    limited
        .read_to_end(&mut decoded)
        .map_err(|e| IngotError::Executable(format!("zstd decode failed: {e}")))?;

    if decoded.len() as u64 != resource.decoded_nbytes {
        return Err(IngotError::Executable(format!(
            "decoded executable length {} != signed decoded_nbytes {}",
            decoded.len(),
            resource.decoded_nbytes
        )));
    }

    // Ensure no trailing bytes remain past the single zstd frame.
    let inner_cursor = decoder.finish();
    if inner_cursor.position() != stored_bytes.len() as u64 {
        return Err(IngotError::Executable(format!(
            "trailing bytes after single zstd frame ({} of {} bytes consumed)",
            inner_cursor.position(),
            stored_bytes.len()
        )));
    }

    Ok(decoded)
}
