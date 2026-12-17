//! `F_NOCACHE` NVMe `EmbeddingTableStore` for zero-UMA-growth SSD Per-Layer Embedding (PLE)
//! streaming (`ple_storage == "ssd"`).
//!
//! Opens 16 KiB-aligned `.ple` or `.safetensors` embedding table shards declared in
//! `ServingContract.embedding_tables` via `superalloy_flux::DirectFile` (`F_NOCACHE` +
//! `F_RDAHEAD=0`), validates bounds/alignment/checksum, and performs parallel multi-row
//! direct `pread`/`preadv` gathers into a bounded pre-allocated staging buffer (`<= 8 MiB`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::thread;

use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, DirectFile, PAGE_SIZE_BYTES};
use superalloy_ingot::proto::EmbeddingTableDesc;
use superalloy_ingot::SafetensorsFile;

use crate::error::ForgeError;
use crate::limits::EmbeddingTableStorage;

/// Runtime configuration for auxiliary embedding tables (PLE / Engram).
///
/// Matches Hyperflare's Tier 2 `--embedding-table-*` options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingTableRuntimeConfig {
    pub storage: EmbeddingTableStorage,
    /// Per-host RAM budget for disk-backed row caching (`0` disables; default `1 GiB` on Apple Silicon UMA).
    pub cache_size_bytes: u64,
    /// Retain embedding scales in host RAM while weights remain on disk (default `false` on UMA).
    pub resident_scales: bool,
    /// Disk gather workers per embedding table (`1 | 2 | 4 | 8`; default `1` on macOS/Linux).
    pub worker_threads: usize,
}

impl Default for EmbeddingTableRuntimeConfig {
    fn default() -> Self {
        Self {
            storage: EmbeddingTableStorage::Disk,
            cache_size_bytes: 1024 * 1024 * 1024, // 1 GiB UMA default
            resident_scales: false,               // UMA default
            worker_threads: 1,
        }
    }
}

impl EmbeddingTableRuntimeConfig {
    pub fn validate(&self) -> Result<(), ForgeError> {
        if !matches!(self.worker_threads, 1 | 2 | 4 | 8) {
            return Err(ForgeError::InvalidRequest(format!(
                "embedding table workers must be 1, 2, 4, or 8 (got {})",
                self.worker_threads
            )));
        }
        Ok(())
    }
}

/// Magic header for native 16 KiB-aligned `.ple` binary embedding shards.
pub const PLE_MAGIC: &[u8; 8] = b"SUPLE001";
/// Supported `.ple` binary format version.
pub const PLE_FORMAT_VERSION: u32 = 1;
/// Required NVMe direct-I/O alignment (Apple Silicon 16 KiB page size).
pub const PLE_ALIGNMENT_BYTES: usize = PAGE_SIZE_BYTES;
/// Hard ceiling on the pre-allocated PLE staging buffer (`8 MiB`), enforcing zero UMA growth.
pub const MAX_PLE_STAGING_BYTES: usize = 8 * 1024 * 1024;
/// Default worker thread count for parallel `F_NOCACHE` scattered row gathers.
pub const DEFAULT_PLE_WORKERS: usize = 4;

/// Metadata header encoded in the first 64 bytes of a 16 KiB-aligned `.ple` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleHeader {
    pub version: u32,
    pub rows: u64,
    pub row_bytes: u64,
    pub data_offset: u64,
    pub sha256: [u8; 32],
}

impl PleHeader {
    /// Encode header into a zero-padded 16 KiB block.
    pub fn encode_page(&self) -> Vec<u8> {
        let mut page = vec![0u8; PLE_ALIGNMENT_BYTES];
        page[0..8].copy_from_slice(PLE_MAGIC);
        page[8..12].copy_from_slice(&self.version.to_le_bytes());
        page[12..20].copy_from_slice(&self.rows.to_le_bytes());
        page[20..28].copy_from_slice(&self.row_bytes.to_le_bytes());
        page[28..36].copy_from_slice(&self.data_offset.to_le_bytes());
        page[36..68].copy_from_slice(&self.sha256);
        page
    }

    /// Decode and validate a `.ple` header from a 68+ byte slice.
    pub fn decode(raw: &[u8]) -> Result<Self, ForgeError> {
        if raw.len() < 68 {
            return Err(ForgeError::Contract("PLE header truncated (< 68 bytes)".to_string()));
        }
        if &raw[0..8] != PLE_MAGIC {
            return Err(ForgeError::Contract("invalid PLE shard magic".to_string()));
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != PLE_FORMAT_VERSION {
            return Err(ForgeError::Contract(format!(
                "unsupported PLE shard version {version} (expected {PLE_FORMAT_VERSION})"
            )));
        }
        let rows = u64::from_le_bytes(raw[12..20].try_into().unwrap());
        let row_bytes = u64::from_le_bytes(raw[20..28].try_into().unwrap());
        let data_offset = u64::from_le_bytes(raw[28..36].try_into().unwrap());
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(&raw[36..68]);

        if rows == 0 || row_bytes == 0 {
            return Err(ForgeError::Contract(
                "PLE header rows and row_bytes must be > 0".to_string(),
            ));
        }
        if data_offset == 0 || (data_offset as usize) % PLE_ALIGNMENT_BYTES != 0 {
            return Err(ForgeError::Contract(format!(
                "PLE data_offset {data_offset} is not {PLE_ALIGNMENT_BYTES}-byte aligned"
            )));
        }
        Ok(Self {
            version,
            rows,
            row_bytes,
            data_offset,
            sha256,
        })
    }
}

/// Write a 16 KiB-aligned `.ple` sidecar shard using `DirectFile` (`F_NOCACHE`) with SHA-256.
pub fn write_ple_shard(
    path: impl AsRef<Path>,
    rows: u64,
    row_bytes: usize,
    payload: &[u8],
) -> Result<PleHeader, ForgeError> {
    let expected = (rows as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| ForgeError::Capacity("PLE shard size overflow".to_string()))?;
    if payload.len() != expected {
        return Err(ForgeError::Contract(format!(
            "PLE payload length {} != rows({rows}) * row_bytes({row_bytes}) = {expected}",
            payload.len()
        )));
    }
    let digest: [u8; 32] = Sha256::digest(payload).into();
    let header = PleHeader {
        version: PLE_FORMAT_VERSION,
        rows,
        row_bytes: row_bytes as u64,
        data_offset: PLE_ALIGNMENT_BYTES as u64,
        sha256: digest,
    };
    let header_page = header.encode_page();
    let aligned_payload_len = align_up(payload.len(), PLE_ALIGNMENT_BYTES);

    let df = DirectFile::create_readwrite(path.as_ref())?;
    df.pwrite_exact(0, &header_page)?;
    df.pwrite_exact(header.data_offset, payload)?;
    let pad_len = aligned_payload_len - payload.len();
    if pad_len > 0 {
        let zeros = vec![0u8; pad_len];
        df.pwrite_exact(header.data_offset + payload.len() as u64, &zeros)?;
    }
    df.sync_data()?;
    Ok(header)
}

/// Opened, validated `F_NOCACHE` NVMe shard backing one `EmbeddingTableDesc`.
#[derive(Debug)]
pub struct EmbeddingTableShard {
    pub desc: EmbeddingTableDesc,
    pub path: PathBuf,
    pub row_bytes: usize,
    pub data_offset: u64,
    pub file_len: u64,
    pub sha256: Option<[u8; 32]>,
    file: DirectFile,
}

impl EmbeddingTableShard {
    /// Open and validate a `.ple` or `.safetensors` embedding shard with `F_NOCACHE` + `F_RDAHEAD=0`.
    pub fn open(
        desc: EmbeddingTableDesc,
        path: impl AsRef<Path>,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let path_buf = path.as_ref().to_path_buf();
        let is_safetensors = path_buf
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false);

        if is_safetensors {
            Self::open_safetensors(desc, path_buf)
        } else {
            Self::open_ple(desc, path_buf, verify_checksum)
        }
    }

    fn open_ple(
        desc: EmbeddingTableDesc,
        path: PathBuf,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let file = DirectFile::open_readonly(&path)?;
        let _ = file.set_readahead(false);
        let file_len = file.len()?;
        if file_len < PLE_ALIGNMENT_BYTES as u64 {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` truncated ({file_len} < {PLE_ALIGNMENT_BYTES} B)",
                path.display()
            )));
        }

        let mut hdr_buf = vec![0u8; PLE_ALIGNMENT_BYTES];
        file.pread_exact(0, &mut hdr_buf)?;
        let hdr = PleHeader::decode(&hdr_buf)?;
        if hdr.rows != desc.rows {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` rows {} != contract rows {}",
                desc.name, hdr.rows, desc.rows
            )));
        }
        let min_row_bytes = u64::from(desc.embedding_width);
        if hdr.row_bytes < min_row_bytes {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` row_bytes {} < embedding_width {}",
                desc.name, hdr.row_bytes, desc.embedding_width
            )));
        }
        let payload_bytes = hdr
            .rows
            .checked_mul(hdr.row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE table byte size overflow".to_string()))?;
        let required_end = hdr
            .data_offset
            .checked_add(payload_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE end offset overflow".to_string()))?;
        if required_end > file_len {
            return Err(ForgeError::Contract(format!(
                "PLE shard `{}` data span [{}, {}) exceeds file length {file_len}",
                desc.name, hdr.data_offset, required_end
            )));
        }

        if verify_checksum {
            verify_file_sha256(&file, hdr.data_offset, payload_bytes, &hdr.sha256, &desc.name)?;
        }

        Ok(Self {
            desc,
            path,
            row_bytes: hdr.row_bytes as usize,
            data_offset: hdr.data_offset,
            file_len,
            sha256: Some(hdr.sha256),
            file,
        })
    }

    fn open_safetensors(desc: EmbeddingTableDesc, path: PathBuf) -> Result<Self, ForgeError> {
        let st = SafetensorsFile::open(&path)?;
        let entry = st
            .header()
            .tensors
            .get(&desc.name)
            .or_else(|| {
                if st.header().tensors.len() == 1 {
                    st.header().tensors.values().next()
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                ForgeError::Contract(format!(
                    "safetensors PLE shard `{}` missing tensor `{}`",
                    path.display(),
                    desc.name
                ))
            })?;

        let abs_offset = st
            .header()
            .data_start
            .checked_add(entry.offset)
            .ok_or_else(|| ForgeError::Capacity("PLE safetensors offset overflow".to_string()))?;
        if (abs_offset as usize) % PLE_ALIGNMENT_BYTES != 0 {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` offset {abs_offset} is not {PLE_ALIGNMENT_BYTES}-byte aligned",
                desc.name
            )));
        }

        let nbytes = entry.len;
        if desc.rows == 0 || nbytes % desc.rows != 0 {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` byte length {nbytes} not divisible by rows {}",
                desc.name, desc.rows
            )));
        }
        let row_bytes = (nbytes / desc.rows) as usize;
        if row_bytes < desc.embedding_width as usize {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` row_bytes {row_bytes} < embedding_width {}",
                desc.name, desc.embedding_width
            )));
        }

        let file = DirectFile::open_readonly(&path)?;
        let _ = file.set_readahead(false);
        let file_len = file.len()?;
        let required_end = abs_offset
            .checked_add(nbytes)
            .ok_or_else(|| ForgeError::Capacity("PLE safetensors end overflow".to_string()))?;
        if required_end > file_len {
            return Err(ForgeError::Contract(format!(
                "safetensors PLE tensor `{}` exceeds file size",
                desc.name
            )));
        }

        Ok(Self {
            desc,
            path,
            row_bytes,
            data_offset: abs_offset,
            file_len,
            sha256: None,
            file,
        })
    }

    #[inline]
    pub fn is_nocache(&self) -> bool {
        self.file.is_nocache()
    }

    #[inline]
    pub fn row_offset(&self, row_id: u64) -> Result<u64, ForgeError> {
        if row_id >= self.desc.rows {
            return Err(ForgeError::InvalidRequest(format!(
                "PLE row_id {row_id} out of bounds for table `{}` (rows={})",
                self.desc.name, self.desc.rows
            )));
        }
        let rel = row_id
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| ForgeError::Capacity("PLE row offset overflow".to_string()))?;
        self.data_offset
            .checked_add(rel)
            .ok_or_else(|| ForgeError::Capacity("PLE absolute offset overflow".to_string()))
    }
}

fn verify_file_sha256(
    file: &DirectFile,
    mut offset: u64,
    mut remaining: u64,
    expected: &[u8; 32],
    name: &str,
) -> Result<(), ForgeError> {
    let mut hasher = Sha256::new();
    let mut chunk = vec![0u8; 256 * 1024];
    while remaining > 0 {
        let take = (remaining as usize).min(chunk.len());
        file.pread_exact(offset, &mut chunk[..take])?;
        hasher.update(&chunk[..take]);
        offset += take as u64;
        remaining -= take as u64;
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if &actual != expected {
        return Err(ForgeError::Contract(format!(
            "PLE shard `{name}` SHA-256 checksum mismatch"
        )));
    }
    Ok(())
}

/// Zero-UMA-growth `F_NOCACHE` NVMe embedding table store with bounded pre-allocated staging
/// (`<= 8 MiB`) and parallel multi-row direct gathers.
pub struct EmbeddingTableStore {
    shards: HashMap<u32, EmbeddingTableShard>,
    staging: Vec<u8>,
    worker_threads: usize,
    runtime_config: EmbeddingTableRuntimeConfig,
}

impl EmbeddingTableStore {
    /// Open all declared `ServingContract.embedding_tables` sidecar shards under `shard_dir`.
    ///
    /// Resolves `{name}.ple`, `{name}.safetensors`, `table_{id}.ple`, or `table_{id}.safetensors`.
    pub fn open_from_dir(
        tables: &[EmbeddingTableDesc],
        shard_dir: impl AsRef<Path>,
        staging_bytes: usize,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        let dir = shard_dir.as_ref();
        let mut entries = Vec::with_capacity(tables.len());
        for desc in tables {
            let candidates = [
                dir.join(format!("{}.ple", desc.name)),
                dir.join(format!("{}.safetensors", desc.name)),
                dir.join(format!("table_{}.ple", desc.id)),
                dir.join(format!("table_{}.safetensors", desc.id)),
            ];
            let found = candidates
                .into_iter()
                .find(|p| p.is_file())
                .ok_or_else(|| {
                    ForgeError::Contract(format!(
                        "missing SSD PLE shard for table `{}` (id={}) in `{}`",
                        desc.name,
                        desc.id,
                        dir.display()
                    ))
                })?;
            entries.push((desc.clone(), found));
        }
        Self::open_explicit(entries, staging_bytes, verify_checksum)
    }

    /// Open explicit `(EmbeddingTableDesc, PathBuf)` pairs into a bounded staging store.
    pub fn open_explicit(
        entries: Vec<(EmbeddingTableDesc, PathBuf)>,
        staging_bytes: usize,
        verify_checksum: bool,
    ) -> Result<Self, ForgeError> {
        if staging_bytes == 0 || staging_bytes > MAX_PLE_STAGING_BYTES {
            return Err(ForgeError::Capacity(format!(
                "PLE staging buffer size {staging_bytes} must be in 1..={MAX_PLE_STAGING_BYTES}"
            )));
        }
        let mut shards = HashMap::with_capacity(entries.len());
        for (desc, path) in entries {
            let id = desc.id;
            if shards.contains_key(&id) {
                return Err(ForgeError::Contract(format!(
                    "duplicate PLE embedding table id {id}"
                )));
            }
            let shard = EmbeddingTableShard::open(desc, path, verify_checksum)?;
            shards.insert(id, shard);
        }
        Ok(Self {
            shards,
            staging: vec![0u8; staging_bytes],
            worker_threads: DEFAULT_PLE_WORKERS,
            runtime_config: EmbeddingTableRuntimeConfig {
                worker_threads: DEFAULT_PLE_WORKERS,
                ..EmbeddingTableRuntimeConfig::default()
            },
        })
    }

    pub fn with_worker_threads(mut self, threads: usize) -> Self {
        let clamped = threads.clamp(1, 16);
        self.worker_threads = clamped;
        self.runtime_config.worker_threads = clamped;
        self
    }

    /// Apply validated [`EmbeddingTableRuntimeConfig`] (storage mode, row cache budget,
    /// resident-scales toggle, and worker count).
    pub fn with_runtime_config(
        mut self,
        cfg: EmbeddingTableRuntimeConfig,
    ) -> Result<Self, ForgeError> {
        cfg.validate()?;
        self.worker_threads = cfg.worker_threads;
        self.runtime_config = cfg;
        Ok(self)
    }

    #[inline]
    pub fn runtime_config(&self) -> EmbeddingTableRuntimeConfig {
        self.runtime_config
    }

    #[inline]
    pub fn staging_capacity(&self) -> usize {
        self.staging.len()
    }

    #[inline]
    pub fn staging_ptr(&self) -> *const u8 {
        self.staging.as_ptr()
    }

    pub fn shard(&self, table_id: u32) -> Option<&EmbeddingTableShard> {
        self.shards.get(&table_id)
    }

    /// Perform a direct `F_NOCACHE` multi-row gather into the pre-allocated staging buffer.
    ///
    /// - Contiguous row runs coalesce into single `pread` / `preadv` calls.
    /// - Scattered multi-row gathers fan out across worker threads using position-independent
    ///   `pread(2)` directly into disjoint mutable slices of the pre-allocated staging buffer
    ///   (zero heap allocation, zero UMA page-cache growth).
    pub fn gather_rows(&mut self, table_id: u32, row_ids: &[u64]) -> Result<&[u8], ForgeError> {
        let shard = self.shards.get(&table_id).ok_or_else(|| {
            ForgeError::Contract(format!("unknown PLE embedding table id {table_id}"))
        })?;
        let row_bytes = shard.row_bytes;
        let total_bytes = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| ForgeError::Capacity("PLE gather byte count overflow".to_string()))?;
        if total_bytes > self.staging.len() {
            return Err(ForgeError::Capacity(format!(
                "PLE gather requires {total_bytes} B > staging capacity {} B",
                self.staging.len()
            )));
        }
        if row_ids.is_empty() {
            return Ok(&self.staging[..0]);
        }

        // Validate every row_id upfront before issuing I/O.
        let mut offsets = Vec::with_capacity(row_ids.len());
        for &rid in row_ids {
            offsets.push(shard.row_offset(rid)?);
        }

        // Fast path: check if all requested rows are strictly contiguous on NVMe -> single preadv/pread!
        let is_contiguous = offsets
            .windows(2)
            .all(|w| w[1] == w[0] + row_bytes as u64);

        let dst = &mut self.staging[..total_bytes];
        if is_contiguous {
            if row_ids.len() == 1 {
                shard.file.pread_exact(offsets[0], dst)?;
            } else {
                let mut slices: Vec<&mut [u8]> = dst.chunks_exact_mut(row_bytes).collect();
                shard.file.preadv_exact(offsets[0], &mut slices)?;
            }
            return Ok(&self.staging[..total_bytes]);
        }

        // Parallel multi-row direct `F_NOCACHE` gather via scoped worker threads.
        let n_workers = self.worker_threads.min(row_ids.len());
        if n_workers <= 1 {
            for (chunk, &off) in dst.chunks_exact_mut(row_bytes).zip(offsets.iter()) {
                shard.file.pread_exact(off, chunk)?;
            }
            return Ok(&self.staging[..total_bytes]);
        }

        let rows_per_worker = row_ids.len().div_ceil(n_workers);
        let bytes_per_worker = rows_per_worker * row_bytes;
        let file_ref = &shard.file;

        let mut first_err: Option<ForgeError> = None;
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_workers);
            let mut rem_dst = dst;
            let mut off_start = 0usize;
            while !rem_dst.is_empty() && off_start < offsets.len() {
                let take_rows = rows_per_worker.min(offsets.len() - off_start);
                let take_bytes = (take_rows * row_bytes).min(bytes_per_worker);
                let (part_dst, rest_dst) = rem_dst.split_at_mut(take_bytes);
                rem_dst = rest_dst;
                let part_offs = &offsets[off_start..off_start + take_rows];
                off_start += take_rows;

                handles.push(scope.spawn(move || -> Result<(), ForgeError> {
                    for (slot, &off) in part_dst.chunks_exact_mut(row_bytes).zip(part_offs.iter()) {
                        file_ref.pread_exact(off, slot)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if first_err.is_none() {
                            first_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if first_err.is_none() {
                            first_err =
                                Some(ForgeError::Io(std::io::Error::other("PLE gather worker panicked")));
                        }
                    }
                }
            }
        });
        if let Some(e) = first_err {
            return Err(e);
        }

        Ok(&self.staging[..total_bytes])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Instant;
    use superalloy_ingot::write_aligned_safetensors;

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_ple_test_{}_{}_{}",
            std::process::id(),
            tag,
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn make_reference_table(rows: usize, row_bytes: usize) -> Vec<u8> {
        let mut data = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            let base = r * row_bytes;
            for c in 0..row_bytes {
                data[base + c] = (((r * 131 + c * 17 + 7) ^ (r >> 3)) & 0xFF) as u8;
            }
        }
        data
    }

    #[test]
    fn ple_store_fnocache_nvme_gather_parity_and_sub_millisecond_latency() {
        let dir = temp_dir("parity_latency");
        let _c = Cleanup(dir.clone());

        let rows = 4096usize;
        let row_bytes = 512usize; // 256 BF16 elements
        let ref_data = make_reference_table(rows, row_bytes);

        // 1. Write 16 KiB-aligned `.ple` shard.
        let ple_path = dir.join("ple.layer0.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).expect("write_ple_shard");

        // 2. Also write a 16 KiB-aligned `.safetensors` PLE shard.
        let st_path = dir.join("ple.layer1.safetensors");
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "superalloy-ple-v1".to_string());
        write_aligned_safetensors(&st_path, &meta, &[("ple.layer1", ref_data.as_slice())])
            .expect("write_aligned_safetensors");

        let tables = vec![
            EmbeddingTableDesc {
                id: 0,
                name: "ple.layer0".to_string(),
                rows: rows as u64,
                embedding_width: 256,
                scale_block: 0,
            },
            EmbeddingTableDesc {
                id: 1,
                name: "ple.layer1".to_string(),
                rows: rows as u64,
                embedding_width: 256,
                scale_block: 0,
            },
        ];

        let mut store = EmbeddingTableStore::open_from_dir(&tables, &dir, 256 * 1024, true)
            .expect("open_from_dir");
        assert!(store.shard(0).unwrap().is_nocache());
        assert!(store.shard(1).unwrap().is_nocache());
        assert_eq!(store.staging_capacity(), 256 * 1024);
        let ptr_before = store.staging_ptr();

        // 3. Scattered parallel F_NOCACHE gather on `.ple` shard (bit-exact parity).
        let scattered_ids: Vec<u64> = vec![
            4095, 0, 1234, 7, 2048, 511, 3333, 99, 17, 4000, 256, 1024, 15, 2999, 777, 42,
        ];
        let gathered = store.gather_rows(0, &scattered_ids).expect("gather scattered");
        assert_eq!(gathered.len(), scattered_ids.len() * row_bytes);
        for (i, &rid) in scattered_ids.iter().enumerate() {
            let expected = &ref_data[(rid as usize) * row_bytes..(rid as usize + 1) * row_bytes];
            assert_eq!(
                &gathered[i * row_bytes..(i + 1) * row_bytes],
                expected,
                "row {rid} parity mismatch"
            );
        }

        // 4. Contiguous preadv gather on `.safetensors` shard (bit-exact parity).
        let contiguous_ids: Vec<u64> = (100..116).collect();
        let gathered_st = store
            .gather_rows(1, &contiguous_ids)
            .expect("gather safetensors contiguous");
        assert_eq!(
            gathered_st,
            &ref_data[100 * row_bytes..116 * row_bytes],
            "safetensors PLE gather mismatch"
        );

        // Zero staging buffer reallocation (exact pointer stability).
        assert_eq!(store.staging_ptr(), ptr_before);

        // 5. Measure steady-state F_NOCACHE gather latency on M5 Pro NVMe (8-token speculative burst).
        let probe_ids: Vec<u64> = vec![3, 199, 1021, 2047, 3001, 4090, 512, 88];
        let _ = store.gather_rows(0, &probe_ids).unwrap(); // warmup
        let mut samples_us = Vec::with_capacity(20);
        for _ in 0..20 {
            let t0 = Instant::now();
            let out = store.gather_rows(0, &probe_ids).unwrap();
            assert_eq!(out.len(), probe_ids.len() * row_bytes);
            samples_us.push(t0.elapsed().as_micros() as u64);
        }
        samples_us.sort_unstable();
        let median_us = samples_us[samples_us.len() / 2];
        assert!(
            median_us < 1_000,
            "expected < 1 ms F_NOCACHE NVMe gather latency on M5 Pro, got median {median_us} us (samples={samples_us:?})"
        );
    }

    #[test]
    fn ple_store_rejects_oversized_staging_oob_rows_and_tampered_checksum() {
        let dir = temp_dir("errors");
        let _c = Cleanup(dir.clone());

        let rows = 64usize;
        let row_bytes = 256usize;
        let ref_data = make_reference_table(rows, row_bytes);
        let ple_path = dir.join("ple.bad.ple");
        write_ple_shard(&ple_path, rows as u64, row_bytes, &ref_data).unwrap();

        let desc = EmbeddingTableDesc {
            id: 0,
            name: "ple.bad".to_string(),
            rows: rows as u64,
            embedding_width: 128,
            scale_block: 0,
        };

        // Staging > 8 MiB rejected.
        assert!(
            EmbeddingTableStore::open_explicit(
                vec![(desc.clone(), ple_path.clone())],
                MAX_PLE_STAGING_BYTES + 1,
                true,
            )
            .is_err()
        );

        // OOB row_id rejected.
        let mut store =
            EmbeddingTableStore::open_explicit(vec![(desc.clone(), ple_path.clone())], 4096, true)
                .unwrap();
        assert!(store.gather_rows(0, &[64]).is_err());

        // Gather exceeding staging capacity rejected.
        let too_many: Vec<u64> = (0..20).collect(); // 20 * 256 = 5120 > 4096
        assert!(store.gather_rows(0, &too_many).is_err());

        // Tampered payload fails SHA-256 verification.
        let mut raw = fs::read(&ple_path).unwrap();
        raw[PLE_ALIGNMENT_BYTES + 10] ^= 0xFF;
        fs::write(&ple_path, &raw).unwrap();
        assert!(
            EmbeddingTableStore::open_explicit(vec![(desc, ple_path)], 4096, true).is_err()
        );
    }
}
