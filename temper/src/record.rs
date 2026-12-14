//! Content-addressed `SLOYCKP\0` 16 KiB-aligned NVMe checkpoint record format & compact
//! startup metadata catalog (`SLOYCAT\0`).
//!
//! Zero physical `PageId`s or `SnapshotId`s are ever stored on disk, so any restored record
//! lands cleanly in any free physical IDs.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use serde::{Deserialize, Serialize};
use superalloy_flux::{align_up, DirectFile, PAGE_SIZE_BYTES};

use crate::error::TemperError;
use crate::hash::{CacheGeometry, OffloadIdentity, PrefixKey};

/// 8-byte little-endian record magic (`SLOYCKP\0`).
pub const RECORD_MAGIC: [u8; 8] = *b"SLOYCKP\0";
/// Record format version.
pub const RECORD_VERSION: u32 = 1;
/// Hard 16 KiB record alignment (matching arm64 `vm_page_size` and `F_NOCACHE` NVMe blocks).
pub const RECORD_ALIGNMENT: usize = PAGE_SIZE_BYTES;
/// Compact startup metadata catalog magic (`SLOYCAT\0`).
pub const CATALOG_MAGIC: [u8; 8] = *b"SLOYCAT\0";
pub const CATALOG_FILENAME: &str = "catalog.sloycat";

/// Coalesced aligned I/O copy descriptor for batched page wave transfers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CopyDescriptor {
    pub file_offset: u64,
    pub byte_len: usize,
    pub first_page_index: usize,
    pub page_count: usize,
}

/// Decoded header of a `SLOYCKP\0` checkpoint record file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecordHeader {
    pub version: u32,
    pub flags: u32,
    pub identity: OffloadIdentity,
    pub layout_fingerprint: [u8; 16],
    pub key: PrefixKey,
    pub parent_key: Option<PrefixKey>,
    pub bucket_digest: [u8; 16],
    pub page_tokens: u64,
    pub tail_page_count: u64,
    pub rank_count: u32,
    pub plane_unit_bytes: Vec<u64>,
    pub row_bytes: u64,
    pub checksum_segment_offset: u64,
    pub page_segment_offset: u64,
    pub row_segment_offset: u64,
    pub row_checksum: [u8; 16],
    pub created_unix_secs: u64,
}

/// Complete unpadded checkpoint payload (page bytes in page-major order + row bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointPayload {
    /// `tail_page_count` entries; each entry holds `geometry.total_page_bytes()` bytes.
    pub pages: Vec<Vec<u8>>,
    /// Complete continuation row across all ranks (`geometry.total_row_bytes()` bytes),
    /// or `None` for a page-only compacted record.
    pub row: Option<Vec<u8>>,
}

/// Compact metadata catalog entry stored in `catalog.sloycat` (`#750`) for fast restart.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogEntry {
    pub header: RecordHeader,
    pub file_len: u64,
    pub has_row: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CompactCatalog {
    version: u32,
    identity: OffloadIdentity,
    layout_fingerprint: [u8; 16],
    entries: Vec<CatalogEntry>,
}

/// Compute 16-byte BLAKE2b-128 checksum for a page record or continuation row.
pub fn blake2b_128(data: &[u8]) -> [u8; 16] {
    let mut hasher = Blake2bVar::new(16).expect("BLAKE2b-128 valid");
    hasher.update(data);
    let mut out = [0u8; 16];
    hasher
        .finalize_variable(&mut out)
        .expect("BLAKE2b-128 finalize");
    out
}

impl RecordHeader {
    /// Padded stride (multiple of 16 KiB) of one page record on disk.
    pub fn padded_page_stride(&self) -> usize {
        let per_rank: u64 = self.plane_unit_bytes.iter().sum();
        let unpadded = (per_rank * u64::from(self.rank_count)) as usize;
        align_up(unpadded.max(1), RECORD_ALIGNMENT)
    }

    /// Padded byte length (multiple of 16 KiB) of the continuation row segment.
    pub fn padded_row_len(&self) -> usize {
        let unpadded = (self.row_bytes * u64::from(self.rank_count)) as usize;
        align_up(unpadded.max(1), RECORD_ALIGNMENT)
    }

    /// Expected total file size when the continuation row is present.
    pub fn expected_full_file_len(&self) -> u64 {
        self.row_segment_offset + (self.padded_row_len() as u64)
    }

    /// Build coalesced aligned `CopyDescriptor`s for reading a contiguous slice of tail pages
    /// `[skip_pages .. tail_page_count)` in waves of at most `max_wave_pages`.
    pub fn coalesce_page_descriptors(
        &self,
        skip_pages: usize,
        max_wave_pages: usize,
    ) -> Vec<CopyDescriptor> {
        let total = self.tail_page_count as usize;
        if skip_pages >= total {
            return Vec::new();
        }
        let wave = max_wave_pages.max(1);
        let stride = self.padded_page_stride();
        let mut descs = Vec::new();
        let mut cur = skip_pages;
        while cur < total {
            let count = (total - cur).min(wave);
            descs.push(CopyDescriptor {
                file_offset: self.page_segment_offset + (cur * stride) as u64,
                byte_len: count * stride,
                first_page_index: cur,
                page_count: count,
            });
            cur += count;
        }
        descs
    }

    /// Encode header into a fixed 16 KiB little-endian block.
    pub fn encode_16k(&self) -> Result<[u8; RECORD_ALIGNMENT], TemperError> {
        let mut buf = [0u8; RECORD_ALIGNMENT];
        let mut cur = 0usize;

        let mut push = |bytes: &[u8]| -> Result<(), TemperError> {
            if cur + bytes.len() > RECORD_ALIGNMENT {
                return Err(TemperError::Record(
                    "RecordHeader exceeds 16 KiB header block".to_string(),
                ));
            }
            buf[cur..cur + bytes.len()].copy_from_slice(bytes);
            cur += bytes.len();
            Ok(())
        };

        push(&RECORD_MAGIC)?;
        push(&self.version.to_le_bytes())?;
        push(&self.flags.to_le_bytes())?;
        push(&self.identity.0)?;
        push(&self.layout_fingerprint)?;
        push(&self.key.consumed_tokens.to_le_bytes())?;
        push(&self.key.digest)?;
        match self.parent_key {
            Some(pk) => {
                push(&[1u8])?;
                push(&pk.consumed_tokens.to_le_bytes())?;
                push(&pk.digest)?;
            }
            None => {
                push(&[0u8])?;
                push(&0u64.to_le_bytes())?;
                push(&[0u8; 16])?;
            }
        }
        push(&self.bucket_digest)?;
        push(&self.page_tokens.to_le_bytes())?;
        push(&self.tail_page_count.to_le_bytes())?;
        push(&self.rank_count.to_le_bytes())?;
        push(&(self.plane_unit_bytes.len() as u32).to_le_bytes())?;
        for &u in &self.plane_unit_bytes {
            push(&u.to_le_bytes())?;
        }
        push(&self.row_bytes.to_le_bytes())?;
        push(&self.checksum_segment_offset.to_le_bytes())?;
        push(&self.page_segment_offset.to_le_bytes())?;
        push(&self.row_segment_offset.to_le_bytes())?;
        push(&self.row_checksum)?;
        push(&self.created_unix_secs.to_le_bytes())?;

        Ok(buf)
    }

    /// Decode a 16 KiB header block and validate magic, version, and offsets.
    pub fn decode_16k(buf: &[u8]) -> Result<Self, TemperError> {
        if buf.len() < RECORD_ALIGNMENT {
            return Err(TemperError::Record(format!(
                "header buffer too short: {} < {RECORD_ALIGNMENT}",
                buf.len()
            )));
        }
        let mut cur = 0usize;
        let read = |cur: &mut usize, n: usize| -> Result<&[u8], TemperError> {
            if *cur + n > RECORD_ALIGNMENT {
                return Err(TemperError::Record(
                    "unexpected EOF decoding RecordHeader".to_string(),
                ));
            }
            let slice = &buf[*cur..*cur + n];
            *cur += n;
            Ok(slice)
        };

        let magic = read(&mut cur, 8)?;
        if magic != RECORD_MAGIC {
            return Err(TemperError::Record("invalid SLOYCKP magic".to_string()));
        }
        let version = u32::from_le_bytes(read(&mut cur, 4)?.try_into().unwrap());
        if version != RECORD_VERSION {
            return Err(TemperError::Record(format!(
                "unsupported record version {version} (expected {RECORD_VERSION})"
            )));
        }
        let flags = u32::from_le_bytes(read(&mut cur, 4)?.try_into().unwrap());
        let mut id_bytes = [0u8; 32];
        id_bytes.copy_from_slice(read(&mut cur, 32)?);
        let mut fp = [0u8; 16];
        fp.copy_from_slice(read(&mut cur, 16)?);
        let consumed = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let mut digest = [0u8; 16];
        digest.copy_from_slice(read(&mut cur, 16)?);

        let has_parent = read(&mut cur, 1)?[0];
        let p_consumed = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let mut p_digest = [0u8; 16];
        p_digest.copy_from_slice(read(&mut cur, 16)?);
        let parent_key = if has_parent != 0 {
            Some(PrefixKey {
                consumed_tokens: p_consumed,
                digest: p_digest,
            })
        } else {
            None
        };

        let mut bucket_digest = [0u8; 16];
        bucket_digest.copy_from_slice(read(&mut cur, 16)?);
        let page_tokens = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let tail_page_count = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let rank_count = u32::from_le_bytes(read(&mut cur, 4)?.try_into().unwrap());
        let plane_count = u32::from_le_bytes(read(&mut cur, 4)?.try_into().unwrap()) as usize;
        if plane_count == 0 || plane_count > 1024 {
            return Err(TemperError::Record(format!(
                "invalid plane_count {plane_count}"
            )));
        }
        let mut plane_unit_bytes = Vec::with_capacity(plane_count);
        for _ in 0..plane_count {
            plane_unit_bytes.push(u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap()));
        }
        let row_bytes = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let checksum_segment_offset = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let page_segment_offset = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let row_segment_offset = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());
        let mut row_checksum = [0u8; 16];
        row_checksum.copy_from_slice(read(&mut cur, 16)?);
        let created_unix_secs = u64::from_le_bytes(read(&mut cur, 8)?.try_into().unwrap());

        if checksum_segment_offset % (RECORD_ALIGNMENT as u64) != 0
            || page_segment_offset % (RECORD_ALIGNMENT as u64) != 0
            || row_segment_offset % (RECORD_ALIGNMENT as u64) != 0
        {
            return Err(TemperError::Record(
                "record segment offsets must be 16 KiB aligned".to_string(),
            ));
        }

        Ok(Self {
            version,
            flags,
            identity: OffloadIdentity(id_bytes),
            layout_fingerprint: fp,
            key: PrefixKey {
                consumed_tokens: consumed,
                digest,
            },
            parent_key,
            bucket_digest,
            page_tokens,
            tail_page_count,
            rank_count,
            plane_unit_bytes,
            row_bytes,
            checksum_segment_offset,
            page_segment_offset,
            row_segment_offset,
            row_checksum,
            created_unix_secs,
        })
    }
}

/// Write a `SLOYCKP\0` checkpoint record atomically via `F_NOCACHE` (`DirectFile`):
/// temp file -> aligned writes -> `sync_data` -> atomic `rename`.
#[allow(clippy::too_many_arguments)]
pub fn write_record_atomic(
    namespace_dir: &Path,
    identity: OffloadIdentity,
    geometry: &CacheGeometry,
    key: PrefixKey,
    parent_key: Option<PrefixKey>,
    bucket_digest: [u8; 16],
    payload: &CheckpointPayload,
) -> Result<(RecordHeader, u64, PathBuf), TemperError> {
    let expected_page_bytes = geometry.total_page_bytes() as usize;
    let expected_row_bytes = geometry.total_row_bytes() as usize;
    for (idx, p) in payload.pages.iter().enumerate() {
        if p.len() != expected_page_bytes {
            return Err(TemperError::Record(format!(
                "page {idx} length {} != geometry total_page_bytes {expected_page_bytes}",
                p.len()
            )));
        }
    }
    if let Some(ref r) = payload.row {
        if r.len() != expected_row_bytes {
            return Err(TemperError::Record(format!(
                "row length {} != geometry total_row_bytes {expected_row_bytes}",
                r.len()
            )));
        }
    }

    let ordered_planes: Vec<u64> = geometry
        .ordered_planes()
        .into_iter()
        .map(|p| p.unit_bytes)
        .collect();
    let tail_page_count = payload.pages.len() as u64;
    let checksum_segment_offset = RECORD_ALIGNMENT as u64;
    let checksum_raw_bytes = (payload.pages.len() * 16).max(1);
    let checksum_segment_len = align_up(checksum_raw_bytes, RECORD_ALIGNMENT) as u64;
    let page_segment_offset = checksum_segment_offset + checksum_segment_len;

    let padded_page_stride = align_up(expected_page_bytes.max(1), RECORD_ALIGNMENT) as u64;
    let row_segment_offset = page_segment_offset + tail_page_count * padded_page_stride;

    let row_checksum = payload
        .row
        .as_ref()
        .map(|r| blake2b_128(r))
        .unwrap_or([0u8; 16]);
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let header = RecordHeader {
        version: RECORD_VERSION,
        flags: 0,
        identity,
        layout_fingerprint: geometry.layout_fingerprint(),
        key,
        parent_key,
        bucket_digest,
        page_tokens: geometry.page_tokens,
        tail_page_count,
        rank_count: geometry.ranks,
        plane_unit_bytes: ordered_planes,
        row_bytes: geometry.row_bytes,
        checksum_segment_offset,
        page_segment_offset,
        row_segment_offset,
        row_checksum,
        created_unix_secs: now_secs,
    };

    let header_block = header.encode_16k()?;

    // Build per-page BLAKE2b-128 checksum table padded to 16 KiB.
    let mut csum_buf = vec![0u8; checksum_segment_len as usize];
    for (idx, p) in payload.pages.iter().enumerate() {
        let d = blake2b_128(p);
        csum_buf[idx * 16..(idx + 1) * 16].copy_from_slice(&d);
    }

    let final_path = namespace_dir.join(key.record_filename());
    let tmp_path = namespace_dir.join(format!(
        ".{}.{}.tmp",
        key.record_stem(),
        std::process::id()
    ));

    let total_len = if payload.row.is_some() {
        row_segment_offset + (header.padded_row_len() as u64)
    } else {
        row_segment_offset
    };

    {
        let df = DirectFile::create_readwrite(&tmp_path)?;
        df.set_len(total_len)?;
        df.pwrite_exact(0, &header_block)?;
        df.pwrite_exact(checksum_segment_offset, &csum_buf)?;

        let mut page_stage = vec![0u8; padded_page_stride as usize];
        for (idx, p) in payload.pages.iter().enumerate() {
            page_stage[..p.len()].copy_from_slice(p);
            page_stage[p.len()..].fill(0);
            let off = page_segment_offset + (idx as u64) * padded_page_stride;
            df.pwrite_exact(off, &page_stage)?;
        }

        if let Some(ref row) = payload.row {
            let mut row_stage = vec![0u8; header.padded_row_len()];
            row_stage[..row.len()].copy_from_slice(row);
            df.pwrite_exact(row_segment_offset, &row_stage)?;
        }
        df.sync_data()?;
    }

    fs::rename(&tmp_path, &final_path).map_err(|e| TemperError::io("rename committed ckpt", e))?;
    Ok((header, total_len, final_path))
}

/// Read and verify the 16 KiB header of a `.ckpt` file via `F_NOCACHE`.
pub fn read_record_header(path: &Path) -> Result<(RecordHeader, u64, bool), TemperError> {
    let df = DirectFile::open_readonly(path)?;
    let file_len = df.len()?;
    if file_len < RECORD_ALIGNMENT as u64 {
        return Err(TemperError::Record(format!(
            "record `{}` too short ({file_len} bytes)",
            path.display()
        )));
    }
    let mut hdr_buf = [0u8; RECORD_ALIGNMENT];
    df.pread_exact(0, &mut hdr_buf)?;
    let header = RecordHeader::decode_16k(&hdr_buf)?;
    let has_row = file_len >= header.expected_full_file_len();
    if !has_row && file_len < header.row_segment_offset {
        return Err(TemperError::Record(format!(
            "record `{}` truncated before row_segment_offset ({file_len} < {})",
            path.display(),
            header.row_segment_offset
        )));
    }
    Ok((header, file_len, has_row))
}

/// Read a suffix of pages `[skip_pages .. tail_page_count)` and optionally the continuation row
/// from a committed `SLOYCKP\0` file via `F_NOCACHE`, verifying every page's and row's BLAKE2b-128 checksum.
pub fn read_record_verified(
    path: &Path,
    expected_identity: OffloadIdentity,
    expected_geometry: &CacheGeometry,
    skip_pages: usize,
    read_row: bool,
    max_wave_pages: usize,
) -> Result<(RecordHeader, CheckpointPayload), TemperError> {
    let df = DirectFile::open_readonly(path)?;
    let file_len = df.len()?;
    if file_len < RECORD_ALIGNMENT as u64 {
        return Err(TemperError::Record("truncated record file".to_string()));
    }
    let mut hdr_buf = [0u8; RECORD_ALIGNMENT];
    df.pread_exact(0, &mut hdr_buf)?;
    let header = RecordHeader::decode_16k(&hdr_buf)?;

    if header.identity != expected_identity {
        return Err(TemperError::Record(
            "record offload_identity mismatch".to_string(),
        ));
    }
    if header.layout_fingerprint != expected_geometry.layout_fingerprint() {
        return Err(TemperError::Record(
            "record layout_fingerprint mismatch".to_string(),
        ));
    }

    let total_pages = header.tail_page_count as usize;
    if skip_pages > total_pages {
        return Err(TemperError::Record(format!(
            "skip_pages ({skip_pages}) > tail_page_count ({total_pages})"
        )));
    }

    let csum_len = (header.page_segment_offset - header.checksum_segment_offset) as usize;
    let mut csum_buf = vec![0u8; csum_len];
    df.pread_exact(header.checksum_segment_offset, &mut csum_buf)?;

    let unpadded_page_len = expected_geometry.total_page_bytes() as usize;
    let stride = header.padded_page_stride();
    let descriptors = header.coalesce_page_descriptors(skip_pages, max_wave_pages);
    let mut pages = Vec::with_capacity(total_pages - skip_pages);

    for desc in descriptors {
        let mut wave_buf = vec![0u8; desc.byte_len];
        df.pread_exact(desc.file_offset, &mut wave_buf)?;
        for local_idx in 0..desc.page_count {
            let global_page = desc.first_page_index + local_idx;
            let start = local_idx * stride;
            let page_slice = &wave_buf[start..start + unpadded_page_len];
            let expected_csum = &csum_buf[global_page * 16..(global_page + 1) * 16];
            let actual_csum = blake2b_128(page_slice);
            if actual_csum.as_slice() != expected_csum {
                return Err(TemperError::Record(format!(
                    "page {global_page} BLAKE2b-128 checksum mismatch in `{}`",
                    path.display()
                )));
            }
            pages.push(page_slice.to_vec());
        }
    }

    let row = if read_row {
        if file_len < header.expected_full_file_len() {
            return Err(TemperError::Record(format!(
                "record `{}` has no continuation row (compacted/truncated)",
                path.display()
            )));
        }
        let mut row_stage = vec![0u8; header.padded_row_len()];
        df.pread_exact(header.row_segment_offset, &mut row_stage)?;
        let unpadded_row_len = expected_geometry.total_row_bytes() as usize;
        let row_bytes = row_stage[..unpadded_row_len].to_vec();
        if blake2b_128(&row_bytes) != header.row_checksum {
            return Err(TemperError::Record(format!(
                "continuation row BLAKE2b-128 checksum mismatch in `{}`",
                path.display()
            )));
        }
        Some(row_bytes)
    } else {
        None
    };

    Ok((header, CheckpointPayload { pages, row }))
}

/// Write the compact startup metadata catalog (`catalog.sloycat`) atomically.
pub fn write_compact_catalog(
    namespace_dir: &Path,
    identity: OffloadIdentity,
    layout_fingerprint: [u8; 16],
    entries: &[CatalogEntry],
) -> Result<(), TemperError> {
    let cat = CompactCatalog {
        version: RECORD_VERSION,
        identity,
        layout_fingerprint,
        entries: entries.to_vec(),
    };
    let json = serde_json::to_vec(&cat)?;
    let checksum = blake2b_128(&json);

    let mut framed = Vec::with_capacity(8 + 16 + 8 + json.len());
    framed.extend_from_slice(&CATALOG_MAGIC);
    framed.extend_from_slice(&checksum);
    framed.extend_from_slice(&(json.len() as u64).to_le_bytes());
    framed.extend_from_slice(&json);

    let final_path = namespace_dir.join(CATALOG_FILENAME);
    let tmp_path = namespace_dir.join(format!(".{CATALOG_FILENAME}.{}.tmp", std::process::id()));
    {
        let df = DirectFile::create_readwrite(&tmp_path)?;
        df.pwrite_exact(0, &framed)?;
        df.sync_data()?;
    }
    fs::rename(&tmp_path, &final_path).map_err(|e| TemperError::io("rename compact catalog", e))?;
    Ok(())
}

/// Attempt to load and verify the compact startup metadata catalog (`catalog.sloycat`).
/// Returns `Ok(None)` if absent, corrupt, or identity/fingerprint mismatched (caller falls back to scan).
pub fn read_compact_catalog(
    namespace_dir: &Path,
    expected_identity: OffloadIdentity,
    expected_fingerprint: [u8; 16],
) -> Result<Option<Vec<CatalogEntry>>, TemperError> {
    let path = namespace_dir.join(CATALOG_FILENAME);
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(&path).map_err(|e| TemperError::io("read compact catalog", e))?;
    if bytes.len() < 32 || &bytes[0..8] != CATALOG_MAGIC {
        return Ok(None);
    }
    let expected_csum: [u8; 16] = bytes[8..24].try_into().unwrap();
    let len = u64::from_le_bytes(bytes[24..32].try_into().unwrap()) as usize;
    if 32 + len != bytes.len() {
        return Ok(None);
    }
    let body = &bytes[32..];
    if blake2b_128(body) != expected_csum {
        return Ok(None);
    }
    let Ok(cat) = serde_json::from_slice::<CompactCatalog>(body) else {
        return Ok(None);
    };
    if cat.version != RECORD_VERSION
        || cat.identity != expected_identity
        || cat.layout_fingerprint != expected_fingerprint
    {
        return Ok(None);
    }
    // Verify each referenced `.ckpt` file still exists with matching length on disk.
    for e in &cat.entries {
        let p = namespace_dir.join(e.header.key.record_filename());
        match fs::metadata(&p) {
            Ok(meta) if meta.len() == e.file_len => {}
            _ => return Ok(None),
        }
    }
    Ok(Some(cat.entries))
}
