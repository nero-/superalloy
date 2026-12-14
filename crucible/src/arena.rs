//! Deterministic preparation memory arena (16 KiB / 256 B / 128 B alignment laws),
//! constructive LCM alignment helpers, and `superalloy-flux` clean page-cache release.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;
use superalloy_flux::{
    align_up as flux_align_up, process_rss_bytes, DirectFile, HostInfo, MappedRegion,
    PAGE_SIZE_BYTES,
};

use crate::error::CrucibleError;

/// Apple Silicon arm64 virtual memory page alignment (16 KiB).
pub const PAGE_ALIGN_BYTES: u64 = PAGE_SIZE_BYTES as u64;
/// ContinuationPool & ScratchArena alignment (256 B).
pub const STATE_ALIGN_BYTES: u64 = 256;
/// Metal 4 sub-byte/1-byte `MTLTensor` row-stride & offset alignment (128 B).
pub const STRIDE_ALIGN_BYTES: u64 = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArenaStorageClass {
    PersistentWeights,
    RetainedStorage,
    ScratchArena,
    Transient,
}

impl ArenaStorageClass {
    pub fn parse(raw: &str) -> Result<Self, CrucibleError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "persistent_weights" | "persistent" => Ok(Self::PersistentWeights),
            "retained_storage" | "retained" => Ok(Self::RetainedStorage),
            "scratch_arena" | "scratch" => Ok(Self::ScratchArena),
            "transient" => Ok(Self::Transient),
            other => Err(CrucibleError::InvalidArg(format!(
                "unknown storage_class `{other}` (expected persistent_weights, retained_storage, scratch_arena, or transient)"
            ))),
        }
    }

    pub const fn default_alignment(self) -> u64 {
        match self {
            Self::PersistentWeights => PAGE_ALIGN_BYTES,
            Self::RetainedStorage | Self::ScratchArena => STATE_ALIGN_BYTES,
            Self::Transient => STRIDE_ALIGN_BYTES,
        }
    }

    pub const fn min_alignment(self) -> u64 {
        self.default_alignment()
    }
}

/// Round `value` up to a positive power-of-two `alignment`.
pub fn align_up_u64(value: u64, alignment: u64) -> Result<u64, CrucibleError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CrucibleError::InvalidArg(format!(
            "alignment {alignment} must be a positive power of two"
        )));
    }
    value
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .ok_or_else(|| CrucibleError::InvalidArg("align_up overflow".to_string()))
}

/// Compute greatest common divisor of two `u64` values.
const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Compute constructive LCM over a non-empty list of positive alignment/sharding moduli.
pub fn lcm_u64(values: &[u64]) -> Result<u64, CrucibleError> {
    if values.is_empty() {
        return Err(CrucibleError::InvalidArg(
            "lcm requires at least one positive value".to_string(),
        ));
    }
    let mut acc = 1u64;
    for &v in values {
        if v == 0 {
            return Err(CrucibleError::InvalidArg(
                "lcm values must all be > 0".to_string(),
            ));
        }
        let g = gcd_u64(acc, v);
        acc = (acc / g)
            .checked_mul(v)
            .ok_or_else(|| CrucibleError::InvalidArg("lcm overflow".to_string()))?;
    }
    Ok(acc)
}

/// Silicon-verified 128-byte outer stride & coupled `UE8M0` block-32 scale-stride geometry.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct StrideGeometry {
    pub k_dim: u64,
    pub bits: u32,
    pub stride_elems: u64,
    pub row_bytes: u64,
    pub scale_row_stride_bytes: u64,
}

/// Compute aligned `strides[1]` (`S_elems`) and coupled `UE8M0` scale row stride (`S_elems / 32`).
pub fn compute_blockwise_stride(k_dim: u64, bits: u32) -> Result<StrideGeometry, CrucibleError> {
    if k_dim == 0 || k_dim % 32 != 0 {
        return Err(CrucibleError::InvalidArg(format!(
            "K={k_dim} must be a positive multiple of 32 for blockwise Metal 4 tensors"
        )));
    }
    let elem_align = match bits {
        2 => 512u64,
        4 => 256u64,
        8 => 128u64,
        other => {
            return Err(CrucibleError::InvalidArg(format!(
                "unsupported sub-byte/byte bit-width {other} (expected 2, 4, or 8)"
            )))
        }
    };
    let stride_elems = align_up_u64(k_dim, elem_align)?;
    let row_bytes = (stride_elems * u64::from(bits)) / 8;
    debug_assert_eq!(row_bytes % STRIDE_ALIGN_BYTES, 0);
    let scale_row_stride_bytes = stride_elems / 32;
    Ok(StrideGeometry {
        k_dim,
        bits,
        stride_elems,
        row_bytes,
        scale_row_stride_bytes,
    })
}

#[derive(Debug, Clone, Serialize)]
pub struct ArenaAllocation {
    pub id: u32,
    pub name: String,
    pub storage_class: ArenaStorageClass,
    pub offset: u64,
    pub nbytes: u64,
    pub aligned_nbytes: u64,
    pub alignment: u64,
    pub retired: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArenaReport {
    pub allocation_count: usize,
    pub active_allocation_count: usize,
    pub persistent_weights_bytes: u64,
    pub persistent_weights_aligned_bytes: u64,
    pub retained_storage_bytes: u64,
    pub scratch_arena_bytes: u64,
    pub active_transient_bytes: u64,
    pub peak_transient_bytes: u64,
    pub total_fixed_bytes: u64,
    pub peak_total_bytes: u64,
    pub page_size_bytes: u64,
    pub host_physical_memory_bytes: u64,
    pub process_rss_bytes: u64,
    pub allocations: Vec<ArenaAllocation>,
}

/// Deterministic preparation arena tracking 16 KiB / 256 B / 128 B aligned allocations
/// across all four `CoreStorage` lifetime classes.
#[derive(Debug, Default, Clone)]
pub struct PreparationArenaState {
    next_id: u32,
    cursors: BTreeMap<&'static str, u64>,
    allocations: Vec<ArenaAllocation>,
    active_transient_bytes: u64,
    peak_transient_bytes: u64,
    peak_total_bytes: u64,
}

impl PreparationArenaState {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            cursors: BTreeMap::new(),
            allocations: Vec::new(),
            active_transient_bytes: 0,
            peak_transient_bytes: 0,
            peak_total_bytes: 0,
        }
    }

    fn class_key(class: ArenaStorageClass) -> &'static str {
        match class {
            ArenaStorageClass::PersistentWeights => "persistent_weights",
            ArenaStorageClass::RetainedStorage => "retained_storage",
            ArenaStorageClass::ScratchArena => "scratch_arena",
            ArenaStorageClass::Transient => "transient",
        }
    }

    pub fn allocate(
        &mut self,
        name: &str,
        nbytes: u64,
        class: ArenaStorageClass,
        alignment: Option<u64>,
    ) -> Result<ArenaAllocation, CrucibleError> {
        if name.is_empty() {
            return Err(CrucibleError::InvalidArg(
                "allocation name must be non-empty".to_string(),
            ));
        }
        if self.allocations.iter().any(|a| a.name == name) {
            return Err(CrucibleError::InvalidArg(format!(
                "duplicate arena allocation name `{name}`"
            )));
        }
        if nbytes == 0 {
            return Err(CrucibleError::InvalidArg(format!(
                "allocation `{name}` nbytes must be > 0"
            )));
        }

        let align = alignment.unwrap_or_else(|| class.default_alignment());
        if align == 0 || !align.is_power_of_two() {
            return Err(CrucibleError::InvalidArg(format!(
                "alignment {align} must be a positive power of two"
            )));
        }
        let min_align = class.min_alignment();
        if align < min_align {
            return Err(CrucibleError::InvalidArg(format!(
                "storage class {:?} requires alignment >= {min_align} B (got {align} B)",
                class
            )));
        }

        let key = Self::class_key(class);
        let cur = *self.cursors.get(key).unwrap_or(&0);
        let offset = align_up_u64(cur, align)?;
        let aligned_nbytes = align_up_u64(nbytes, align)?;
        let next_cur = offset
            .checked_add(aligned_nbytes)
            .ok_or_else(|| CrucibleError::InvalidArg("arena offset overflow".to_string()))?;
        self.cursors.insert(key, next_cur);

        let rec = ArenaAllocation {
            id: self.next_id,
            name: name.to_string(),
            storage_class: class,
            offset,
            nbytes,
            aligned_nbytes,
            alignment: align,
            retired: false,
        };
        self.next_id += 1;
        self.allocations.push(rec.clone());

        if class == ArenaStorageClass::Transient {
            self.active_transient_bytes =
                self.active_transient_bytes.saturating_add(aligned_nbytes);
            if self.active_transient_bytes > self.peak_transient_bytes {
                self.peak_transient_bytes = self.active_transient_bytes;
            }
        }
        let cur_total = self.current_active_bytes();
        if cur_total > self.peak_total_bytes {
            self.peak_total_bytes = cur_total;
        }
        Ok(rec)
    }

    /// Retire all active `Transient` allocations before final sizing.
    pub fn retire_transients(&mut self) -> u64 {
        let mut freed = 0u64;
        for alloc in &mut self.allocations {
            if alloc.storage_class == ArenaStorageClass::Transient && !alloc.retired {
                alloc.retired = true;
                freed = freed.saturating_add(alloc.aligned_nbytes);
            }
        }
        self.active_transient_bytes = 0;
        self.cursors.insert("transient", 0);
        freed
    }

    pub fn current_active_bytes(&self) -> u64 {
        self.allocations
            .iter()
            .filter(|a| !a.retired)
            .map(|a| a.aligned_nbytes)
            .sum()
    }

    pub fn report(&self) -> ArenaReport {
        let mut persistent_raw = 0u64;
        let mut persistent_aligned = 0u64;
        let mut retained = 0u64;
        let mut scratch = 0u64;

        for a in &self.allocations {
            match a.storage_class {
                ArenaStorageClass::PersistentWeights => {
                    persistent_raw = persistent_raw.saturating_add(a.nbytes);
                    persistent_aligned = persistent_aligned.saturating_add(a.aligned_nbytes);
                }
                ArenaStorageClass::RetainedStorage => {
                    retained = retained.saturating_add(a.aligned_nbytes);
                }
                ArenaStorageClass::ScratchArena => {
                    scratch = scratch.saturating_add(a.aligned_nbytes);
                }
                ArenaStorageClass::Transient => {}
            }
        }

        let host_mem = HostInfo::probe()
            .map(|h| h.physical_memory_bytes)
            .unwrap_or(0);
        let rss = process_rss_bytes().unwrap_or(0);
        let total_fixed = persistent_aligned
            .saturating_add(retained)
            .saturating_add(scratch);

        ArenaReport {
            allocation_count: self.allocations.len(),
            active_allocation_count: self.allocations.iter().filter(|a| !a.retired).count(),
            persistent_weights_bytes: persistent_raw,
            persistent_weights_aligned_bytes: persistent_aligned,
            retained_storage_bytes: retained,
            scratch_arena_bytes: scratch,
            active_transient_bytes: self.active_transient_bytes,
            peak_transient_bytes: self.peak_transient_bytes,
            total_fixed_bytes: total_fixed,
            peak_total_bytes: self.peak_total_bytes,
            page_size_bytes: PAGE_ALIGN_BYTES,
            host_physical_memory_bytes: host_mem,
            process_rss_bytes: rss,
            allocations: self.allocations.clone(),
        }
    }
}

/// Summary returned by `release_page_cache`.
#[derive(Debug, Clone, Serialize)]
pub struct PageCacheReleaseReport {
    pub files_processed: usize,
    pub bytes_released: u64,
    pub paths: Vec<String>,
}

/// Release clean file-backed OS page cache for all supplied file or directory paths
/// using `superalloy-flux` (`F_NOCACHE` + 16 KiB `MAP_SHARED` `msync(MS_INVALIDATE)` +
/// `madvise(MADV_DONTNEED)`).
pub fn release_page_cache_paths(paths: &[PathBuf]) -> Result<PageCacheReleaseReport, CrucibleError> {
    let mut expanded: Vec<PathBuf> = Vec::new();
    for p in paths {
        if !p.exists() {
            return Err(CrucibleError::InvalidArg(format!(
                "path does not exist: `{}`",
                p.display()
            )));
        }
        if p.is_dir() {
            collect_files_recursive(p, &mut expanded)?;
        } else if p.is_file() {
            expanded.push(p.clone());
        }
    }
    expanded.sort();

    let mut bytes_released = 0u64;
    let mut processed_paths = Vec::with_capacity(expanded.len());

    for file_path in expanded {
        let df = DirectFile::open_readonly(&file_path)?;
        let len = df.len()?;
        let aligned_len = (len as usize) - ((len as usize) % PAGE_SIZE_BYTES);
        if aligned_len >= PAGE_SIZE_BYTES {
            let mapped = MappedRegion::map_file_readonly(df.as_file(), 0, aligned_len)?;
            mapped.release_page_cache()?;
            bytes_released = bytes_released.saturating_add(aligned_len as u64);
        } else if len > 0 {
            // Sub-page file: opening with DirectFile sets F_NOCACHE on the fd.
            let _ = flux_align_up(len as usize, PAGE_SIZE_BYTES);
        }
        processed_paths.push(file_path.display().to_string());
    }

    Ok(PageCacheReleaseReport {
        files_processed: processed_paths.len(),
        bytes_released,
        paths: processed_paths,
    })
}

fn collect_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), CrucibleError> {
    for entry in fs::read_dir(dir).map_err(|e| CrucibleError::io("read_dir", e))? {
        let entry = entry.map_err(|e| CrucibleError::io("read_dir entry", e))?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}
