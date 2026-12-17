//! Strict 16 KiB-aligned `.safetensors` container reader/writer for `superalloy-ingot`.
//!
//! Enforces:
//! - Hard 16,384-byte (`16 KiB` = arm64 `vm_page_size`) alignment on header end and every
//!   non-`align.*` payload tensor offset (with explicit `align.*` padding tensors).
//! - 128 MiB manifest header cap.
//! - Duplicate JSON key rejection, gap-free non-overlapping span verification.
//! - Both directory-cache (`model.safetensors` + companion files + `ingot.locations`) and
//!   packed single-file `.safetensors` forms, plus keyless conversion between them.
//! - Initializer-authoritative allocation materialization (omitted spans explicitly zeroed).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};

use prost::Message;
use serde::de::{self, Deserializer, MapAccess, Visitor};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use superalloy_flux::{align_up, DirectFile, MappedRegion, PAGE_SIZE_BYTES};

use crate::error::IngotError;
use crate::proto::{
    Allocation, Initializer, LocationSet, PayloadLocation, ProtectedCore,
};

/// Mandatory 16 KiB alignment for header end and payload tensor offsets on Apple Silicon.
pub const INGOT_ALIGNMENT: usize = PAGE_SIZE_BYTES;
/// Maximum allowed safetensors JSON header length (128 MiB).
pub const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

pub const FORMAT_METADATA_VALUE: &str = "superalloy-ingot-v2";
pub const TENSOR_MANIFEST: &str = "ingot.manifest";
pub const TENSOR_LOCATIONS: &str = "ingot.locations";
pub const TENSOR_COMPANION_PAYLOAD: &str = "ingot.payload";
pub const ALIGN_TENSOR_PREFIX: &str = "align.";

/// Physical organization of an ingot core on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContainerForm {
    Packed,
    Directory,
}

/// Parsed tensor entry inside a validated safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub offset: u64,
    pub len: u64,
}

/// Validated safetensors file header and data section geometry.
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorEntry>,
    pub data_start: u64,
    pub data_len: u64,
}

impl SafetensorsHeader {
    pub fn tensor(&self, name: &str) -> Option<&TensorEntry> {
        self.tensors.get(name)
    }

    pub fn format_hint(&self) -> Option<&str> {
        self.metadata.get("format").map(String::as_str)
    }
}

/// Open, validated safetensors container backed by an immutable file descriptor.
#[derive(Debug)]
pub struct SafetensorsFile {
    path: PathBuf,
    file: DirectFile,
    header: SafetensorsHeader,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IngotError> {
        let path = path.as_ref().to_path_buf();
        let file = DirectFile::open_readonly(&path)?;
        let file_len = file.len()?;
        let header = parse_header_from_direct(&file, file_len)?;
        Ok(Self { path, file, header })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn header(&self) -> &SafetensorsHeader {
        &self.header
    }

    /// Read an entire named tensor into memory via `F_NOCACHE` `pread`.
    pub fn read_tensor(&self, name: &str) -> Result<Vec<u8>, IngotError> {
        let entry = self.header.tensors.get(name).ok_or_else(|| {
            IngotError::Safetensors(format!(
                "tensor `{name}` not found in `{}`",
                self.path.display()
            ))
        })?;
        self.read_tensor_slice(name, 0, entry.len)
    }

    /// Read a byte slice `[offset, offset + dst.len())` within a named tensor directly into `dst`
    /// via `DirectFile::pread_exact` (`F_NOCACHE`), avoiding intermediate heap allocations.
    pub fn read_tensor_slice_into(
        &self,
        name: &str,
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), IngotError> {
        let entry = self.header.tensors.get(name).ok_or_else(|| {
            IngotError::Safetensors(format!(
                "tensor `{name}` not found in `{}`",
                self.path.display()
            ))
        })?;
        let len = dst.len() as u64;
        let end = offset.checked_add(len).ok_or_else(|| {
            IngotError::Safetensors(format!("tensor `{name}` slice offset overflow"))
        })?;
        if end > entry.len {
            return Err(IngotError::Safetensors(format!(
                "tensor `{name}` slice [{offset}, {end}) exceeds length {}",
                entry.len
            )));
        }
        let file_off = self
            .header
            .data_start
            .checked_add(entry.offset)
            .and_then(|v| v.checked_add(offset))
            .ok_or_else(|| IngotError::Safetensors("file offset overflow".to_string()))?;
        if !dst.is_empty() {
            self.file.pread_exact(file_off, dst)?;
        }
        Ok(())
    }

    /// Stream SHA-256 over a named tensor in 4 MiB `F_NOCACHE` chunks (O(1) RAM even for 10+ GiB tensors).
    pub fn hash_tensor(&self, name: &str) -> Result<[u8; 32], IngotError> {
        let entry = self.header.tensors.get(name).ok_or_else(|| {
            IngotError::Safetensors(format!(
                "tensor `{name}` not found in `{}`",
                self.path.display()
            ))
        })?;
        let base_off = self
            .header
            .data_start
            .checked_add(entry.offset)
            .ok_or_else(|| IngotError::Safetensors("file offset overflow".to_string()))?;
        const CHUNK: usize = 4 * 1024 * 1024;
        let mut buf = vec![0u8; (entry.len as usize).min(CHUNK)];
        let mut hasher = Sha256::new();
        let mut remaining = entry.len;
        let mut off = base_off;
        while remaining > 0 {
            let take = (remaining as usize).min(buf.len());
            self.file.pread_exact(off, &mut buf[..take])?;
            hasher.update(&buf[..take]);
            off += take as u64;
            remaining -= take as u64;
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&hasher.finalize());
        Ok(out)
    }

    /// Read a byte slice `[offset, offset + len)` within a named tensor.
    pub fn read_tensor_slice(
        &self,
        name: &str,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>, IngotError> {
        let mut buf = vec![0u8; usize::try_from(len).map_err(|_| {
            IngotError::Safetensors(format!("slice length {len} exceeds usize"))
        })?];
        self.read_tensor_slice_into(name, offset, &mut buf)?;
        Ok(buf)
    }

    /// Zero-copy 16 KiB-aligned `mmap` of a payload tensor (padded to 16 KiB extent).
    pub fn mmap_tensor_readonly(&self, name: &str) -> Result<(MappedRegion, usize), IngotError> {
        let entry = self.header.tensors.get(name).ok_or_else(|| {
            IngotError::Safetensors(format!(
                "tensor `{name}` not found in `{}`",
                self.path.display()
            ))
        })?;
        let file_off = self
            .header
            .data_start
            .checked_add(entry.offset)
            .ok_or_else(|| IngotError::Safetensors("file offset overflow".to_string()))?;
        let logical_len = usize::try_from(entry.len).map_err(|_| {
            IngotError::Safetensors(format!("tensor length {} exceeds usize", entry.len))
        })?;
        let map_len = align_up(logical_len.max(1), INGOT_ALIGNMENT);
        let mapped = MappedRegion::map_file_readonly(self.file.as_file(), file_off, map_len)?;
        Ok((mapped, logical_len))
    }
}

/// Write a strict 16 KiB-aligned `.safetensors` file with explicit `align.*` padding tensors
/// and 16 KiB-aligned header end + trailing file extent (ready for zero-copy `mmap`).
pub fn write_aligned_safetensors(
    path: impl AsRef<Path>,
    metadata: &BTreeMap<String, String>,
    tensors: &[(&str, &[u8])],
) -> Result<(), IngotError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| IngotError::io("create_dir_all", e))?;
        }
    }

    let mut seen_names = std::collections::HashSet::new();
    for &(name, _) in tensors {
        if name.is_empty() {
            return Err(IngotError::Safetensors(
                "tensor name must be non-empty".to_string(),
            ));
        }
        if name == "__metadata__" || name.starts_with(ALIGN_TENSOR_PREFIX) {
            return Err(IngotError::Safetensors(format!(
                "reserved tensor name `{name}` cannot be supplied directly"
            )));
        }
        if !seen_names.insert(name) {
            return Err(IngotError::Safetensors(format!(
                "duplicate tensor name `{name}`"
            )));
        }
    }

    // Plan gap-free data layout with 16 KiB alignment before every payload tensor and at file end.
    enum Segment<'a> {
        Data(&'a [u8]),
        Pad(usize),
    }

    let mut segments: Vec<Segment<'_>> = Vec::new();
    let mut header_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();

    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));
    }

    let mut cursor: u64 = 0;
    let mut pad_idx: usize = 0;

    for &(name, bytes) in tensors {
        let aligned = align_up_u64(cursor, INGOT_ALIGNMENT as u64);
        if aligned > cursor {
            let pad_len = (aligned - cursor) as usize;
            let pad_name = format!("{ALIGN_TENSOR_PREFIX}{pad_idx}");
            pad_idx += 1;
            insert_tensor_meta(&mut header_map, &pad_name, cursor, aligned);
            segments.push(Segment::Pad(pad_len));
            cursor = aligned;
        }
        let end = cursor
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| IngotError::Safetensors("payload offset overflow".to_string()))?;
        insert_tensor_meta(&mut header_map, name, cursor, end);
        segments.push(Segment::Data(bytes));
        cursor = end;
    }

    // Pad trailing data extent to a 16 KiB boundary so every payload can be mmap'd cleanly.
    let final_aligned = align_up_u64(cursor.max(1), INGOT_ALIGNMENT as u64);
    if final_aligned > cursor {
        let pad_len = (final_aligned - cursor) as usize;
        let pad_name = format!("{ALIGN_TENSOR_PREFIX}{pad_idx}");
        insert_tensor_meta(&mut header_map, &pad_name, cursor, final_aligned);
        segments.push(Segment::Pad(pad_len));
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    let total_header_span = align_up(8 + header_bytes.len(), INGOT_ALIGNMENT);
    let padded_header_len = total_header_span - 8;
    if padded_header_len > MAX_HEADER_BYTES {
        return Err(IngotError::Safetensors(format!(
            "safetensors header length {padded_header_len} exceeds 128 MiB cap ({MAX_HEADER_BYTES})"
        )));
    }
    header_bytes.resize(padded_header_len, b' ');

    // Bypass macOS file page cache (`F_NOCACHE`) when writing large weight payloads (>= 1 MiB)
    // so multi-10 GiB ingot exports do not bloat unified memory or drive swap.
    let (direct_out, fallback_out) = if cursor >= 1024 * 1024 {
        let raw_out = File::create(path).map_err(|e| IngotError::io("create safetensors", e))?;
        match DirectFile::from_file_nocache(raw_out) {
            Ok(df) => (Some(df), None),
            Err(_) => (
                None,
                Some(File::create(path).map_err(|e| IngotError::io("create safetensors", e))?),
            ),
        }
    } else {
        (
            None,
            Some(File::create(path).map_err(|e| IngotError::io("create safetensors", e))?),
        )
    };
    let mut out: &File = match (&direct_out, &fallback_out) {
        (Some(df), _) => df.as_file(),
        (None, Some(f)) => f,
        (None, None) => unreachable!(),
    };
    out.write_all(&(padded_header_len as u64).to_le_bytes())
        .map_err(|e| IngotError::io("write header len", e))?;
    out.write_all(&header_bytes)
        .map_err(|e| IngotError::io("write header json", e))?;

    let zero_block = [0u8; INGOT_ALIGNMENT];
    for seg in segments {
        match seg {
            Segment::Data(bytes) => {
                out.write_all(bytes)
                    .map_err(|e| IngotError::io("write tensor data", e))?;
            }
            Segment::Pad(mut len) => {
                while len > 0 {
                    let chunk = len.min(zero_block.len());
                    out.write_all(&zero_block[..chunk])
                        .map_err(|e| IngotError::io("write align padding", e))?;
                    len -= chunk;
                }
            }
        }
    }
    out.sync_data()
        .map_err(|e| IngotError::io("sync safetensors", e))?;
    Ok(())
}

fn insert_tensor_meta(
    map: &mut serde_json::Map<String, serde_json::Value>,
    name: &str,
    begin: u64,
    end: u64,
) {
    let mut entry = serde_json::Map::new();
    entry.insert("dtype".to_string(), serde_json::Value::String("U8".to_string()));
    entry.insert(
        "shape".to_string(),
        serde_json::Value::Array(vec![serde_json::Value::from(end - begin)]),
    );
    entry.insert(
        "data_offsets".to_string(),
        serde_json::Value::Array(vec![
            serde_json::Value::from(begin),
            serde_json::Value::from(end),
        ]),
    );
    map.insert(name.to_string(), serde_json::Value::Object(entry));
}

#[inline]
const fn align_up_u64(n: u64, align: u64) -> u64 {
    (n + (align - 1)) & !(align - 1)
}

// ============================================================================
// Strict duplicate-rejecting JSON header parser
// ============================================================================

#[derive(Debug)]
struct RawHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorInfo>,
}

#[derive(Debug, Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct StrictStringMap(BTreeMap<String, String>);

impl<'de> Deserialize<'de> for StrictStringMap {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct MapVisitor;
        impl<'de> Visitor<'de> for MapVisitor {
            type Value = StrictStringMap;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object with unique string keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut map = BTreeMap::new();
                while let Some((k, v)) = access.next_entry::<String, String>()? {
                    if map.insert(k.clone(), v).is_some() {
                        return Err(de::Error::custom(format!("duplicate metadata key `{k}`")));
                    }
                }
                Ok(StrictStringMap(map))
            }
        }
        deserializer.deserialize_map(MapVisitor)
    }
}

impl<'de> Deserialize<'de> for RawHeader {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = RawHeader;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a safetensors JSON header object with unique keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut access: A) -> Result<Self::Value, A::Error> {
                let mut metadata: Option<BTreeMap<String, String>> = None;
                let mut tensors: BTreeMap<String, RawTensorInfo> = BTreeMap::new();
                while let Some(key) = access.next_key::<String>()? {
                    if key == "__metadata__" {
                        if metadata.is_some() {
                            return Err(de::Error::custom("duplicate `__metadata__` key"));
                        }
                        let StrictStringMap(m) = access.next_value()?;
                        metadata = Some(m);
                    } else {
                        let info: RawTensorInfo = access.next_value()?;
                        if tensors.insert(key.clone(), info).is_some() {
                            return Err(de::Error::custom(format!("duplicate tensor key `{key}`")));
                        }
                    }
                }
                Ok(RawHeader {
                    metadata: metadata.unwrap_or_default(),
                    tensors,
                })
            }
        }
        deserializer.deserialize_map(HeaderVisitor)
    }
}

fn parse_header_from_direct(
    file: &DirectFile,
    file_len: u64,
) -> Result<SafetensorsHeader, IngotError> {
    if file_len < 8 {
        return Err(IngotError::Safetensors(format!(
            "file too short ({file_len} bytes) for safetensors header length"
        )));
    }
    let mut len_buf = [0u8; 8];
    file.pread_exact(0, &mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES as u64 {
        return Err(IngotError::Safetensors(format!(
            "invalid safetensors header length {header_len} (max {MAX_HEADER_BYTES})"
        )));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| IngotError::Safetensors("header_len overflow".to_string()))?;
    if data_start > file_len {
        return Err(IngotError::Safetensors(format!(
            "header end {data_start} exceeds file length {file_len}"
        )));
    }
    if data_start % (INGOT_ALIGNMENT as u64) != 0 {
        return Err(IngotError::Safetensors(format!(
            "safetensors header end {data_start} is not {INGOT_ALIGNMENT}-byte aligned"
        )));
    }

    let mut header_bytes = vec![0u8; header_len as usize];
    file.pread_exact(8, &mut header_bytes)?;
    let raw: RawHeader = serde_json::from_slice(&header_bytes)
        .map_err(|e| IngotError::Safetensors(format!("invalid header JSON: {e}")))?;

    let data_len = file_len - data_start;
    let mut spans: Vec<(u64, u64, String)> = Vec::with_capacity(raw.tensors.len());
    let mut tensors = BTreeMap::new();

    for (name, info) in raw.tensors {
        if info.dtype != "U8" {
            return Err(IngotError::Safetensors(format!(
                "tensor `{name}` uses unsupported dtype `{}` (expected `U8`)",
                info.dtype
            )));
        }
        let [begin, end] = info.data_offsets;
        if begin > end || end > data_len {
            return Err(IngotError::Safetensors(format!(
                "tensor `{name}` offsets [{begin}, {end}) out of bounds (data_len={data_len})"
            )));
        }
        let byte_len = end - begin;
        if info.shape.len() != 1 || info.shape[0] != byte_len {
            return Err(IngotError::Safetensors(format!(
                "tensor `{name}` shape {:?} does not match byte length {byte_len}",
                info.shape
            )));
        }
        if !name.starts_with(ALIGN_TENSOR_PREFIX) && begin % (INGOT_ALIGNMENT as u64) != 0 {
            return Err(IngotError::Safetensors(format!(
                "payload tensor `{name}` offset {begin} is not {INGOT_ALIGNMENT}-byte aligned"
            )));
        }
        spans.push((begin, end, name.clone()));
        tensors.insert(
            name.clone(),
            TensorEntry {
                name,
                offset: begin,
                len: byte_len,
            },
        );
    }

    // Strict gap-free, non-overlapping coverage check from 0..data_len.
    spans.sort_unstable_by_key(|(b, e, _)| (*b, *e));
    let mut expected = 0u64;
    for (begin, end, name) in spans {
        if begin < expected {
            return Err(IngotError::Safetensors(format!(
                "overlapping tensor `{name}` starts at {begin} before previous end {expected}"
            )));
        }
        if begin > expected {
            return Err(IngotError::Safetensors(format!(
                "unaccounted gap [{expected}, {begin}) before tensor `{name}`"
            )));
        }
        expected = end;
    }
    if expected != data_len {
        return Err(IngotError::Safetensors(format!(
            "trailing unaccounted bytes [{expected}, {data_len}) in safetensors data section"
        )));
    }

    Ok(SafetensorsHeader {
        metadata: raw.metadata,
        tensors,
        data_start,
        data_len,
    })
}

// ============================================================================
// Ingot Container (Directory & Packed forms) + Path Security + Keyless Convert
// ============================================================================

/// Named payload entry for writing a directory or packed ingot core.
#[derive(Debug, Clone)]
pub struct NamedPayload<'a> {
    pub payload_id: [u8; 32],
    /// Relative companion path for directory form (e.g. `weights/layer-000.safetensors`),
    /// or empty string to embed inside the primary `model.safetensors`.
    pub directory_rel_path: String,
    /// Tensor name inside a packed container (e.g. `weights.layer-000`).
    pub packed_tensor_name: String,
    pub bytes: &'a [u8],
}

/// Write a packed single-file 16 KiB-aligned ingot `.safetensors` container.
pub fn write_packed_ingot(
    path: impl AsRef<Path>,
    protected_core: &ProtectedCore,
    available_deployments: Vec<String>,
    payloads: &[NamedPayload<'_>],
) -> Result<(), IngotError> {
    let manifest_bytes = protected_core.encode_to_vec();
    let mut locations = Vec::with_capacity(payloads.len());
    for p in payloads {
        locations.push(PayloadLocation {
            payload_id: p.payload_id.to_vec(),
            file: String::new(),
            tensor: p.packed_tensor_name.clone(),
        });
    }
    let loc_set = LocationSet {
        version: 2,
        locations,
        available_deployments,
    };
    let loc_bytes = loc_set.encode_to_vec();

    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), FORMAT_METADATA_VALUE.to_string());
    meta.insert("form".to_string(), "packed".to_string());

    let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(2 + payloads.len());
    entries.push((TENSOR_MANIFEST, &manifest_bytes));
    entries.push((TENSOR_LOCATIONS, &loc_bytes));
    for p in payloads {
        entries.push((p.packed_tensor_name.as_str(), p.bytes));
    }

    write_aligned_safetensors(path, &meta, &entries)
}

/// Write a directory-form 16 KiB-aligned ingot (`model.safetensors` + companion `.safetensors`).
pub fn write_directory_ingot(
    dir: impl AsRef<Path>,
    protected_core: &ProtectedCore,
    available_deployments: Vec<String>,
    payloads: &[NamedPayload<'_>],
) -> Result<(), IngotError> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir).map_err(|e| IngotError::io("create ingot dir", e))?;

    let manifest_bytes = protected_core.encode_to_vec();
    let mut locations = Vec::with_capacity(payloads.len());
    let mut primary_embedded: Vec<(&str, &[u8])> = Vec::new();

    for p in payloads {
        if p.directory_rel_path.is_empty() {
            locations.push(PayloadLocation {
                payload_id: p.payload_id.to_vec(),
                file: String::new(),
                tensor: p.packed_tensor_name.clone(),
            });
            primary_embedded.push((p.packed_tensor_name.as_str(), p.bytes));
        } else {
            let safe_path = resolve_safe_relative_path(dir, &p.directory_rel_path)?;
            let mut comp_meta = BTreeMap::new();
            comp_meta.insert("format".to_string(), FORMAT_METADATA_VALUE.to_string());
            comp_meta.insert("form".to_string(), "companion".to_string());
            write_aligned_safetensors(&safe_path, &comp_meta, &[(TENSOR_COMPANION_PAYLOAD, p.bytes)])?;
            locations.push(PayloadLocation {
                payload_id: p.payload_id.to_vec(),
                file: p.directory_rel_path.clone(),
                tensor: TENSOR_COMPANION_PAYLOAD.to_string(),
            });
        }
    }

    let loc_set = LocationSet {
        version: 2,
        locations,
        available_deployments,
    };
    let loc_bytes = loc_set.encode_to_vec();

    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), FORMAT_METADATA_VALUE.to_string());
    meta.insert("form".to_string(), "directory".to_string());

    let mut entries: Vec<(&str, &[u8])> = Vec::with_capacity(2 + primary_embedded.len());
    entries.push((TENSOR_MANIFEST, &manifest_bytes));
    entries.push((TENSOR_LOCATIONS, &loc_bytes));
    entries.extend(primary_embedded);

    write_aligned_safetensors(dir.join("model.safetensors"), &meta, &entries)
}

/// Opened ingot container holding pinned file descriptors for primary and companion files.
#[derive(Debug)]
pub struct IngotContainer {
    root_dir: PathBuf,
    form: ContainerForm,
    primary: SafetensorsFile,
    companions: HashMap<String, SafetensorsFile>,
    location_map: HashMap<[u8; 32], (String, String)>,
    location_set: LocationSet,
    protected_core: ProtectedCore,
}

impl IngotContainer {
    /// Open either a packed `.safetensors` file or a directory core (path to directory or `model.safetensors`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, IngotError> {
        let path = path.as_ref();
        let (primary_path, root_dir, explicit_dir) = if path.is_dir() {
            (path.join("model.safetensors"), path.to_path_buf(), true)
        } else {
            let parent = path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            (path.to_path_buf(), parent, false)
        };

        let primary = SafetensorsFile::open(&primary_path)?;
        if primary.header().format_hint() != Some(FORMAT_METADATA_VALUE) {
            return Err(IngotError::Safetensors(format!(
                "unexpected format hint {:?} (expected `{FORMAT_METADATA_VALUE}`)",
                primary.header().format_hint()
            )));
        }

        let manifest_bytes = primary.read_tensor(TENSOR_MANIFEST)?;
        if manifest_bytes.len() > MAX_HEADER_BYTES {
            return Err(IngotError::Safetensors(
                "manifest tensor exceeds 128 MiB cap".to_string(),
            ));
        }
        let protected_core = ProtectedCore::decode(manifest_bytes.as_slice())?;

        let loc_bytes = primary.read_tensor(TENSOR_LOCATIONS)?;
        if loc_bytes.len() > MAX_HEADER_BYTES {
            return Err(IngotError::Safetensors(
                "locations tensor exceeds 128 MiB cap".to_string(),
            ));
        }
        let location_set = LocationSet::decode(loc_bytes.as_slice())?;

        let mut has_external = false;
        let mut location_map: HashMap<[u8; 32], (String, String)> = HashMap::new();
        let mut companions: HashMap<String, SafetensorsFile> = HashMap::new();

        for loc in &location_set.locations {
            let id: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
                IngotError::Safetensors("PayloadLocation.payload_id must be 32 bytes".to_string())
            })?;
            if location_map
                .insert(id, (loc.file.clone(), loc.tensor.clone()))
                .is_some()
            {
                return Err(IngotError::Safetensors(format!(
                    "duplicate PayloadLocation for payload {}",
                    hex::encode(id)
                )));
            }
            if loc.file.is_empty() {
                if primary.header().tensor(&loc.tensor).is_none() {
                    return Err(IngotError::Safetensors(format!(
                        "primary container missing declared tensor `{}`",
                        loc.tensor
                    )));
                }
            } else {
                has_external = true;
                if !companions.contains_key(&loc.file) {
                    let comp_path = resolve_existing_companion_path(&root_dir, &loc.file)?;
                    let sf = SafetensorsFile::open(&comp_path)?;
                    companions.insert(loc.file.clone(), sf);
                }
                let sf = &companions[&loc.file];
                if sf.header().tensor(&loc.tensor).is_none() {
                    return Err(IngotError::Safetensors(format!(
                        "companion `{}` missing declared tensor `{}`",
                        loc.file, loc.tensor
                    )));
                }
            }
        }

        let form = if explicit_dir || has_external {
            ContainerForm::Directory
        } else {
            ContainerForm::Packed
        };

        Ok(Self {
            root_dir,
            form,
            primary,
            companions,
            location_map,
            location_set,
            protected_core,
        })
    }

    pub fn form(&self) -> ContainerForm {
        self.form
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn primary(&self) -> &SafetensorsFile {
        &self.primary
    }

    pub fn protected_core(&self) -> &ProtectedCore {
        &self.protected_core
    }

    pub fn location_set(&self) -> &LocationSet {
        &self.location_set
    }

    pub fn payload_len(&self, payload_id: &[u8; 32]) -> Result<u64, IngotError> {
        let (file, tensor) = self.location_map.get(payload_id).ok_or_else(|| {
            IngotError::Safetensors(format!("unknown payload id {}", hex::encode(payload_id)))
        })?;
        let sf = if file.is_empty() {
            &self.primary
        } else {
            &self.companions[file]
        };
        Ok(sf.header().tensors[tensor].len)
    }

    pub fn read_payload(&self, payload_id: &[u8; 32]) -> Result<Vec<u8>, IngotError> {
        let (file, tensor) = self.location_map.get(payload_id).ok_or_else(|| {
            IngotError::Safetensors(format!("unknown payload id {}", hex::encode(payload_id)))
        })?;
        let sf = if file.is_empty() {
            &self.primary
        } else {
            &self.companions[file]
        };
        sf.read_tensor(tensor)
    }

    pub fn read_payload_slice(
        &self,
        payload_id: &[u8; 32],
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>, IngotError> {
        let (file, tensor) = self.location_map.get(payload_id).ok_or_else(|| {
            IngotError::Safetensors(format!("unknown payload id {}", hex::encode(payload_id)))
        })?;
        let sf = if file.is_empty() {
            &self.primary
        } else {
            &self.companions[file]
        };
        sf.read_tensor_slice(tensor, offset, len)
    }

    pub fn read_payload_slice_into(
        &self,
        payload_id: &[u8; 32],
        offset: u64,
        dst: &mut [u8],
    ) -> Result<(), IngotError> {
        let (file, tensor) = self.location_map.get(payload_id).ok_or_else(|| {
            IngotError::Safetensors(format!("unknown payload id {}", hex::encode(payload_id)))
        })?;
        let sf = if file.is_empty() {
            &self.primary
        } else {
            &self.companions[file]
        };
        sf.read_tensor_slice_into(tensor, offset, dst)
    }

    /// Compute SHA-256 of the exact stored payload bytes via streaming 4 MiB `F_NOCACHE` reads.
    pub fn hash_payload(&self, payload_id: &[u8; 32]) -> Result<[u8; 32], IngotError> {
        let (file, tensor) = self.location_map.get(payload_id).ok_or_else(|| {
            IngotError::Safetensors(format!("unknown payload id {}", hex::encode(payload_id)))
        })?;
        let sf = if file.is_empty() {
            &self.primary
        } else {
            &self.companions[file]
        };
        sf.hash_tensor(tensor)
    }

    /// Keyless conversion from directory form to a single packed `.safetensors` file.
    /// Preserves `ProtectedCore` signatures and exact payload bytes verbatim.
    pub fn pack_to_file(&self, dest: impl AsRef<Path>) -> Result<(), IngotError> {
        let mut loaded: Vec<([u8; 32], String, Vec<u8>)> =
            Vec::with_capacity(self.location_set.locations.len());
        for (idx, loc) in self.location_set.locations.iter().enumerate() {
            let id: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
                IngotError::Safetensors("invalid payload_id length".to_string())
            })?;
            let bytes = self.read_payload(&id)?;
            let tensor_name = if loc.file.is_empty() {
                loc.tensor.clone()
            } else {
                format!(
                    "payload.{idx:04}.{}",
                    loc.file
                        .trim_end_matches(".safetensors")
                        .replace(['/', '\\'], ".")
                )
            };
            loaded.push((id, tensor_name, bytes));
        }

        let refs: Vec<NamedPayload<'_>> = loaded
            .iter()
            .map(|(id, tname, bytes)| NamedPayload {
                payload_id: *id,
                directory_rel_path: String::new(),
                packed_tensor_name: tname.clone(),
                bytes: bytes.as_slice(),
            })
            .collect();

        write_packed_ingot(
            dest,
            &self.protected_core,
            self.location_set.available_deployments.clone(),
            &refs,
        )
    }

    /// Keyless conversion from packed form to directory form (`model.safetensors` + companions).
    pub fn unpack_to_directory(&self, dest_dir: impl AsRef<Path>) -> Result<(), IngotError> {
        let mut loaded: Vec<([u8; 32], String, String, Vec<u8>)> =
            Vec::with_capacity(self.location_set.locations.len());
        for loc in &self.location_set.locations {
            let id: [u8; 32] = loc.payload_id.as_slice().try_into().map_err(|_| {
                IngotError::Safetensors("invalid payload_id length".to_string())
            })?;
            let bytes = self.read_payload(&id)?;
            let rel_path = if !loc.file.is_empty() {
                loc.file.clone()
            } else if loc.tensor.starts_with("frontend.") {
                String::new()
            } else {
                format!("payloads/{}.safetensors", hex::encode(id))
            };
            loaded.push((id, rel_path, loc.tensor.clone(), bytes));
        }

        let refs: Vec<NamedPayload<'_>> = loaded
            .iter()
            .map(|(id, rel, tname, bytes)| NamedPayload {
                payload_id: *id,
                directory_rel_path: rel.clone(),
                packed_tensor_name: tname.clone(),
                bytes: bytes.as_slice(),
            })
            .collect();

        write_directory_ingot(
            dest_dir,
            &self.protected_core,
            self.location_set.available_deployments.clone(),
            &refs,
        )
    }
}

/// Validate a relative companion path (rejecting absolute paths, `..`, or empty components).
pub fn resolve_safe_relative_path(root: &Path, rel: &str) -> Result<PathBuf, IngotError> {
    let rel_path = Path::new(rel);
    if rel.is_empty() || rel_path.is_absolute() {
        return Err(IngotError::PathSecurity {
            path: rel_path.to_path_buf(),
            detail: "companion path must be non-empty and relative".to_string(),
        });
    }
    let mut clean = PathBuf::new();
    for comp in rel_path.components() {
        match comp {
            Component::Normal(c) => clean.push(c),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(IngotError::PathSecurity {
                    path: rel_path.to_path_buf(),
                    detail: "path traversal component is forbidden".to_string(),
                });
            }
        }
    }
    Ok(root.join(clean))
}

/// Resolve an existing companion file beneath `root` and ensure symlink canonicalization
/// cannot escape `root`.
fn resolve_existing_companion_path(root: &Path, rel: &str) -> Result<PathBuf, IngotError> {
    let candidate = resolve_safe_relative_path(root, rel)?;
    let canonical_root = fs::canonicalize(root).map_err(|e| IngotError::io("canonicalize root", e))?;
    let canonical_target = fs::canonicalize(&candidate).map_err(|e| {
        IngotError::Safetensors(format!(
            "companion file `{}` not readable: {e}",
            candidate.display()
        ))
    })?;
    if !canonical_target.starts_with(&canonical_root) {
        return Err(IngotError::PathSecurity {
            path: candidate,
            detail: format!(
                "resolved path `{}` escapes core root `{}`",
                canonical_target.display(),
                canonical_root.display()
            ),
        });
    }
    Ok(canonical_target)
}

/// Initializer-authoritative allocation materializer writing directly into a caller-supplied
/// destination buffer (e.g. a Metal `MTLBuffer`'s shared UMA backing store) with zero intermediate
/// `Vec<u8>` copies.
pub fn materialize_allocation_into(
    alloc: &Allocation,
    initializers: &[Initializer],
    container: &IngotContainer,
    out: &mut [u8],
) -> Result<(), IngotError> {
    let total = usize::try_from(alloc.nbytes).map_err(|_| {
        IngotError::ContractValidation(format!("allocation `{}` nbytes exceeds usize", alloc.name))
    })?;
    if out.len() < total {
        return Err(IngotError::ContractValidation(format!(
            "destination buffer ({} B) smaller than allocation `{}` ({total} B)",
            out.len(),
            alloc.name
        )));
    }
    let mut matching: Vec<&Initializer> = initializers
        .iter()
        .filter(|i| i.allocation_id == alloc.id)
        .collect();
    matching.sort_unstable_by_key(|i| i.destination_offset);

    let mut prev_end = 0u64;
    for init in matching {
        let slice = init
            .source
            .as_ref()
            .and_then(|u| u.slice.as_ref())
            .ok_or_else(|| {
                IngotError::ContractValidation(format!(
                    "initializer for allocation `{}` missing source slice",
                    alloc.name
                ))
            })?;
        let end = init
            .destination_offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| {
                IngotError::ContractValidation("initializer destination overflow".to_string())
            })?;
        if init.destination_offset < prev_end {
            return Err(IngotError::ContractValidation(format!(
                "overlapping initializers in allocation `{}` at offset {}",
                alloc.name, init.destination_offset
            )));
        }
        if end > alloc.nbytes {
            return Err(IngotError::ContractValidation(format!(
                "initializer [{}, {}) exceeds allocation `{}` size {}",
                init.destination_offset, end, alloc.name, alloc.nbytes
            )));
        }
        let pid: [u8; 32] = slice.payload_id.as_slice().try_into().map_err(|_| {
            IngotError::ContractValidation("initializer payload_id must be 32 bytes".to_string())
        })?;
        let dst_start = init.destination_offset as usize;
        let dst_end = end as usize;
        // Zero any omitted gap before this initializer (omitted regions remain zeroed).
        let prev_u = prev_end as usize;
        if dst_start > prev_u {
            out[prev_u..dst_start].fill(0);
        }
        container.read_payload_slice_into(&pid, slice.offset, &mut out[dst_start..dst_end])?;
        prev_end = end;
    }
    let prev_u = prev_end as usize;
    if prev_u < out.len() {
        out[prev_u..].fill(0);
    }
    Ok(())
}

/// Initializer-authoritative allocation materializer.
///
/// Allocates `alloc.nbytes` zeroed bytes, verifies all matching initializers are disjoint and
/// in-bounds, and copies each initializer's payload slice into its `destination_offset`.
/// Omitted regions remain explicitly zeroed.
pub fn materialize_allocation(
    alloc: &Allocation,
    initializers: &[Initializer],
    container: &IngotContainer,
) -> Result<Vec<u8>, IngotError> {
    let total = usize::try_from(alloc.nbytes).map_err(|_| {
        IngotError::ContractValidation(format!("allocation `{}` nbytes exceeds usize", alloc.name))
    })?;
    let mut out = vec![0u8; total];
    materialize_allocation_into(alloc, initializers, container, &mut out)?;
    Ok(out)
}

/// Utility to tamper a byte at a given offset inside a file (used by integrity tests or tools).
pub fn read_file_bytes(path: impl AsRef<Path>, offset: u64, len: usize) -> Result<Vec<u8>, IngotError> {
    let mut f = File::open(path).map_err(|e| IngotError::io("open", e))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| IngotError::io("seek", e))?;
    let mut buf = vec![0u8; len];
    f.read_exact(&mut buf)
        .map_err(|e| IngotError::io("read_exact", e))?;
    Ok(buf)
}
