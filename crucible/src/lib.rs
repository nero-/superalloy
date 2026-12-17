//! `superalloy-crucible`: PyO3 preparation bridge (`superalloy_crucible` Python module).
//!
//! Bridges Python `smelt` preparation with native Rust `quench` (Metal 4 MSL 4.1 compiler &
//! `CaptureBinaries`-only `MTL4Archive`), `ingot` (16 KiB-aligned `.safetensors`, Protobuf
//! `PreparedContract`, Ed25519 `ProtectedCore`), and `flux` (`F_NOCACHE` + `msync` page-cache
//! release), plus `qualification`-gated zero-JIT native replay diagnostics (`ReplaySession`).

pub mod archive;
pub mod arena;
pub mod error;
pub mod export;
#[cfg(feature = "qualification")]
pub mod qualification;

use std::collections::BTreeMap;
use std::path::PathBuf;

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;
#[cfg(feature = "qualification")]
use pyo3::types::PyBytes;
use pyo3::types::{PyAny, PyDict, PyList};
use serde_json::Value;

use crate::archive::{compile_mtl4_archive_native, KernelSourceSpec};
use crate::arena::{
    align_up_u64, compute_blockwise_stride, lcm_u64, release_page_cache_paths, ArenaStorageClass,
    PreparationArenaState, PAGE_ALIGN_BYTES, STATE_ALIGN_BYTES, STRIDE_ALIGN_BYTES,
};
use crate::error::CrucibleError;
use crate::export::{
    export_ingot_native_slices, generate_ed25519_keypair_native, verify_ingot_native,
};
#[cfg(test)]
use crate::export::{export_ingot_native, export_ingot_native_with_speculative};
#[cfg(feature = "qualification")]
use crate::qualification::{
    ReplayArgBindingSpec, ReplayOpSpec, ReplaySession, DEFAULT_POISON_PATTERN_U32,
};

// ============================================================================
// JSON <-> Python conversion helpers
// ============================================================================

fn json_to_py(py: Python<'_>, val: &Value) -> PyResult<Py<PyAny>> {
    match val {
        Value::Null => Ok(py.None()),
        Value::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i.into_pyobject(py)?.into_any().unbind())
            } else if let Some(u) = n.as_u64() {
                Ok(u.into_pyobject(py)?.into_any().unbind())
            } else if let Some(f) = n.as_f64() {
                Ok(f.into_pyobject(py)?.into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        Value::String(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(map) => {
            let dict = PyDict::new(py);
            for (k, v) in map {
                dict.set_item(k, json_to_py(py, v)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(b) = obj.extract::<bool>() {
        return Ok(Value::Bool(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(Value::Number(i.into()));
    }
    if let Ok(u) = obj.extract::<u64>() {
        return Ok(Value::Number(u.into()));
    }
    if let Ok(f) = obj.extract::<f64>() {
        let num = serde_json::Number::from_f64(f).ok_or_else(|| {
            CrucibleError::InvalidArg("non-finite float in speculative parameter".to_string())
        })?;
        return Ok(Value::Number(num));
    }
    if let Ok(s) = obj.extract::<String>() {
        return Ok(Value::String(s));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            map.insert(key, py_to_json(&v)?);
        }
        return Ok(Value::Object(map));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut arr = Vec::with_capacity(list.len());
        for item in list.iter() {
            arr.push(py_to_json(&item)?);
        }
        return Ok(Value::Array(arr));
    }
    if let Ok(seq) = obj.extract::<Vec<u64>>() {
        return Ok(Value::Array(
            seq.into_iter().map(|n| Value::Number(n.into())).collect(),
        ));
    }
    Err(CrucibleError::InvalidArg(
        "unsupported Python value type for JSON conversion".to_string(),
    )
    .into())
}

fn serialize_to_py<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<Py<PyAny>> {
    let json_val = serde_json::to_value(value).map_err(CrucibleError::from)?;
    json_to_py(py, &json_val)
}

fn extract_kernel_source(obj: &Bound<'_, PyDict>) -> PyResult<KernelSourceSpec> {
    let name: String = obj
        .get_item("name")?
        .ok_or_else(|| CrucibleError::InvalidArg("kernel source dict missing `name`".to_string()))?
        .extract()?;
    let label: String = match obj.get_item("label")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => name.clone(),
    };
    let source_utf8: String = obj
        .get_item("source_utf8")?
        .ok_or_else(|| {
            CrucibleError::InvalidArg(format!("kernel `{name}` missing `source_utf8`"))
        })?
        .extract()?;
    let include_dir: Option<PathBuf> = match obj.get_item("include_dir")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            if s.is_empty() {
                None
            } else {
                Some(PathBuf::from(s))
            }
        }
        _ => None,
    };
    let req_threads_x: u32 = match obj.get_item("req_threads_x")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let support_icb: bool = match obj.get_item("support_icb")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => false,
    };
    Ok(KernelSourceSpec {
        name,
        label,
        source_utf8,
        include_dir,
        req_threads_x,
        support_icb,
    })
}

#[cfg(feature = "qualification")]
fn extract_replay_op(obj: &Bound<'_, PyDict>) -> PyResult<ReplayOpSpec> {
    let op_type: String = match obj.get_item("op_type")? {
        Some(v) if !v.is_none() => {
            if let Ok(s) = v.extract::<String>() {
                s
            } else if let Ok(n) = v.extract::<u32>() {
                n.to_string()
            } else {
                return Err(CrucibleError::InvalidArg("invalid `op_type`".to_string()).into());
            }
        }
        _ => "compute_dispatch".to_string(),
    };
    let pipeline_idx: Option<u32> = match obj.get_item("pipeline_idx")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let pipeline_label: Option<String> = match obj.get_item("pipeline_label")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => match obj.get_item("label")? {
            Some(v) if !v.is_none() => Some(v.extract()?),
            _ => None,
        },
    };
    let grid: [u32; 3] = match obj.get_item("grid")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => [1, 1, 1],
    };
    let tg: [u32; 3] = match obj.get_item("tg")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => [1, 1, 1],
    };
    let tg_mem_bytes: u32 = match obj.get_item("tg_mem_bytes")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let barrier_before: String = match obj.get_item("barrier_before")? {
        Some(v) if !v.is_none() => {
            if let Ok(s) = v.extract::<String>() {
                s
            } else if let Ok(n) = v.extract::<u32>() {
                n.to_string()
            } else {
                "none".to_string()
            }
        }
        _ => "none".to_string(),
    };
    let mut bindings = Vec::new();
    if let Some(b_any) = obj.get_item("bindings")? {
        if !b_any.is_none() {
            let b_list = b_any.cast::<PyList>()?;
            for item in b_list.iter() {
                let bd = item.cast::<PyDict>()?;
                let slot: u8 = bd
                    .get_item("slot")?
                    .ok_or_else(|| CrucibleError::InvalidArg("binding missing `slot`".to_string()))?
                    .extract()?;
                let allocation_id: u32 = bd
                    .get_item("allocation_id")?
                    .ok_or_else(|| {
                        CrucibleError::InvalidArg("binding missing `allocation_id`".to_string())
                    })?
                    .extract()?;
                let byte_offset: u64 = match bd.get_item("byte_offset")? {
                    Some(v) if !v.is_none() => v.extract()?,
                    _ => 0,
                };
                bindings.push(ReplayArgBindingSpec {
                    slot,
                    allocation_id,
                    byte_offset,
                });
            }
        }
    }
    let src_allocation_id: Option<u32> = match obj.get_item("src_allocation_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let src_offset: u32 = match obj.get_item("src_offset")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let dst_allocation_id: Option<u32> = match obj.get_item("dst_allocation_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let dst_offset: u32 = match obj.get_item("dst_offset")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let nbytes: u32 = match obj.get_item("nbytes")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    let fill_value: u8 = match obj.get_item("fill_value")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 0,
    };
    Ok(ReplayOpSpec {
        op_type,
        pipeline_idx,
        pipeline_label,
        grid,
        tg,
        tg_mem_bytes,
        barrier_before,
        bindings,
        src_allocation_id,
        src_offset,
        dst_allocation_id,
        dst_offset,
        nbytes,
        fill_value,
    })
}

// ============================================================================
// Exposed Python functions & classes
// ============================================================================

/// Compile preprocessed MSL 4.1 kernel sources into a fat `[air64 + applegpu]`
/// `.mtl4archive` via `QuenchCompiler` (`CaptureBinaries = 2` ONLY) and return
/// byte sizes, 4 MiB zstd chunk SHA-256 digests, and per-PSO compile timings.
#[pyfunction]
fn compile_mtl4_archive(
    py: Python<'_>,
    sources: Vec<Bound<'_, PyDict>>,
    output_archive_path: String,
) -> PyResult<Py<PyAny>> {
    let mut specs = Vec::with_capacity(sources.len());
    for dict in &sources {
        specs.push(extract_kernel_source(dict)?);
    }
    let out_path = PathBuf::from(output_archive_path);
    let report = py.detach(|| compile_mtl4_archive_native(&specs, &out_path))?;
    serialize_to_py(py, &report)
}

/// Convert `smelt`'s contract JSON into `superalloy-ingot`'s Protobuf `PreparedContract`,
/// validate all structural invariants, write 16 KiB-aligned `.safetensors` (`directory` or
/// `packed` form) with embedded zstd-chunked `MTL4Archive`, optional `SerializedProgramBundle`
/// (`ExecutableKind::Program`), and optional SHA-256 authenticated `FrontendAsset`s, sign with
/// Ed25519 `ProtectedCore`, and return exact digest & path metadata.
/// Raw read-only slice backed by a pinned `PyBuffer<u8>` or owned `Vec<u8>` that outlives
/// `py.detach(...)` during `export_ingot`.
#[derive(Copy, Clone)]
struct PinnedSlice {
    ptr: *const u8,
    len: usize,
}

// SAFETY: The backing `PyBuffer<u8>` (locked by Python's buffer protocol) or `Vec<u8>` stays
// pinned and immutable on the calling stack until after `py.detach(...)` completes.
unsafe impl Send for PinnedSlice {}
unsafe impl Sync for PinnedSlice {}

impl PinnedSlice {
    #[inline]
    unsafe fn as_slice<'a>(self) -> &'a [u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Caller guarantees the backing buffer is valid and immutable for `'a`.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }
}

fn pin_py_bytes_dict(
    dict: &Bound<'_, PyDict>,
    pinned_bufs: &mut Vec<PyBuffer<u8>>,
    owned_fallbacks: &mut Vec<Vec<u8>>,
) -> PyResult<BTreeMap<String, PinnedSlice>> {
    let mut map: BTreeMap<String, PinnedSlice> = BTreeMap::new();
    for (k, v) in dict.iter() {
        let name: String = k.extract()?;
        if let Ok(buf) = PyBuffer::<u8>::get(&v) {
            if buf.is_c_contiguous() && buf.item_size() == 1 {
                let len = buf.len_bytes();
                let ptr = if len == 0 {
                    std::ptr::NonNull::<u8>::dangling().as_ptr()
                } else {
                    buf.buf_ptr() as *const u8
                };
                pinned_bufs.push(buf);
                map.insert(name, PinnedSlice { ptr, len });
                continue;
            }
        }
        let bytes: Vec<u8> = v.extract()?;
        let len = bytes.len();
        let ptr = if len == 0 {
            std::ptr::NonNull::<u8>::dangling().as_ptr()
        } else {
            bytes.as_ptr()
        };
        owned_fallbacks.push(bytes);
        map.insert(name, PinnedSlice { ptr, len });
    }
    Ok(map)
}

#[pyfunction]
#[pyo3(signature = (contract_json, payloads, archive_path, output_path, output_format, signing_key_hex=None, publisher_id=None, program_bundle_json=None, frontend_assets=None, speculative=None))]
#[allow(clippy::too_many_arguments)]
fn export_ingot(
    py: Python<'_>,
    contract_json: String,
    payloads: &Bound<'_, PyDict>,
    archive_path: Option<String>,
    output_path: String,
    output_format: String,
    signing_key_hex: Option<String>,
    publisher_id: Option<String>,
    program_bundle_json: Option<String>,
    frontend_assets: Option<&Bound<'_, PyDict>>,
    speculative: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    // Pin Python `bytes`/`bytearray`/`memoryview` buffers zero-copy so exporting a 30+ GiB
    // model never allocates a duplicate Rust copy.
    let mut pinned_bufs: Vec<PyBuffer<u8>> = Vec::with_capacity(payloads.len());
    let mut owned_fallbacks: Vec<Vec<u8>> = Vec::new();
    let payload_ptrs = pin_py_bytes_dict(payloads, &mut pinned_bufs, &mut owned_fallbacks)?;

    let asset_ptrs: Option<BTreeMap<String, PinnedSlice>> = match frontend_assets {
        Some(adict) => {
            let m = pin_py_bytes_dict(adict, &mut pinned_bufs, &mut owned_fallbacks)?;
            if m.is_empty() { None } else { Some(m) }
        }
        None => None,
    };
    let speculative_json: Option<String> = match speculative {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            if let Ok(s) = obj.extract::<String>() {
                Some(s)
            } else {
                let val = py_to_json(obj)?;
                Some(serde_json::to_string(&val).map_err(CrucibleError::from)?)
            }
        }
    };
    let arch_path = archive_path.map(PathBuf::from);
    let out_path = PathBuf::from(output_path);
    let report = py.detach(|| {
        // SAFETY: `pinned_bufs` and `owned_fallbacks` remain alive and unmodified until
        // after `py.detach` returns.
        let payload_slices: BTreeMap<String, &[u8]> = payload_ptrs
            .iter()
            .map(|(k, ps)| (k.clone(), unsafe { ps.as_slice() }))
            .collect();
        let asset_slices: Option<BTreeMap<String, &[u8]>> = asset_ptrs.as_ref().map(|m| {
            m.iter()
                .map(|(k, ps)| (k.clone(), unsafe { ps.as_slice() }))
                .collect()
        });
        export_ingot_native_slices(
            &contract_json,
            &payload_slices,
            arch_path.as_deref(),
            &out_path,
            &output_format,
            signing_key_hex.as_deref(),
            publisher_id.as_deref(),
            program_bundle_json.as_deref(),
            asset_slices.as_ref(),
            speculative_json.as_deref(),
        )
    })?;
    drop(pinned_bufs);
    drop(owned_fallbacks);
    serialize_to_py(py, &report)
}

/// Open and strictly validate an exported `ingot` via `superalloy-ingot` (16 KiB alignment,
/// `PreparedContract::validate()`, payload SHA-256 digests, executable chunk authentication,
/// optional Ed25519 signature verification, and `inspect_json` report).
#[pyfunction]
#[pyo3(signature = (ingot_path, public_key_hex=None))]
fn verify_ingot(
    py: Python<'_>,
    ingot_path: String,
    public_key_hex: Option<String>,
) -> PyResult<Py<PyAny>> {
    let path = PathBuf::from(ingot_path);
    let report = py.detach(|| verify_ingot_native(&path, public_key_hex.as_deref()))?;
    json_to_py(py, &report)
}

/// Generate a fresh Ed25519 keypair returning `(signing_key_hex, verifying_key_hex)`.
#[pyfunction]
fn generate_ed25519_keypair() -> PyResult<(String, String)> {
    Ok(generate_ed25519_keypair_native()?)
}

/// Release clean OS file-backed page cache for all specified paths via `superalloy-flux`.
#[pyfunction]
fn release_page_cache(py: Python<'_>, paths: Vec<String>) -> PyResult<Py<PyAny>> {
    let path_bufs: Vec<PathBuf> = paths.into_iter().map(PathBuf::from).collect();
    let report = py.detach(|| release_page_cache_paths(&path_bufs))?;
    serialize_to_py(py, &report)
}

/// Deterministic preparation arena enforcing 16 KiB / 256 B / 128 B alignment laws
/// and reporting host UMA memory & per-class byte accounting.
#[pyclass]
pub struct PreparationArena {
    inner: PreparationArenaState,
}

#[pymethods]
impl PreparationArena {
    #[new]
    fn new() -> Self {
        Self {
            inner: PreparationArenaState::new(),
        }
    }

    #[pyo3(signature = (name, nbytes, storage_class="persistent_weights", alignment=None))]
    fn allocate(
        &mut self,
        py: Python<'_>,
        name: &str,
        nbytes: u64,
        storage_class: &str,
        alignment: Option<u64>,
    ) -> PyResult<Py<PyAny>> {
        let class = ArenaStorageClass::parse(storage_class)?;
        let rec = self.inner.allocate(name, nbytes, class, alignment)?;
        serialize_to_py(py, &rec)
    }

    fn retire_transients(&mut self) -> u64 {
        self.inner.retire_transients()
    }

    fn total_bytes(&self) -> u64 {
        self.inner.current_active_bytes()
    }

    fn peak_bytes(&self) -> u64 {
        self.inner.report().peak_total_bytes
    }

    fn report(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let rep = self.inner.report();
        serialize_to_py(py, &rep)
    }

    #[staticmethod]
    fn align_up(value: u64, alignment: u64) -> PyResult<u64> {
        Ok(align_up_u64(value, alignment)?)
    }

    #[staticmethod]
    fn lcm_alignment(values: Vec<u64>) -> PyResult<u64> {
        Ok(lcm_u64(&values)?)
    }

    #[staticmethod]
    fn blockwise_stride(py: Python<'_>, k_dim: u64, bits: u32) -> PyResult<Py<PyAny>> {
        let geo = compute_blockwise_stride(k_dim, bits)?;
        serialize_to_py(py, &geo)
    }
}

/// `qualification`-gated native Metal 4 zero-JIT replay diagnostic session.
#[cfg(feature = "qualification")]
#[pyclass]
pub struct QualificationReplay {
    session: std::sync::Mutex<ReplaySession>,
}

#[cfg(feature = "qualification")]
impl QualificationReplay {
    fn lock_session(&self) -> Result<std::sync::MutexGuard<'_, ReplaySession>, CrucibleError> {
        self.session
            .lock()
            .map_err(|_| CrucibleError::Replay("QualificationReplay mutex poisoned".to_string()))
    }
}

#[cfg(feature = "qualification")]
#[pymethods]
impl QualificationReplay {
    /// Open an exported `ingot` (directory or packed), verify & materialize its fat
    /// `.mtl4archive` strictly via `quench_archive_open` (zero `QuenchCompiler`), and
    /// materialize static rank allocations into Metal 4 shared buffers.
    #[staticmethod]
    #[pyo3(signature = (ingot_path, public_key_hex=None, deployment_id=None, rank=0))]
    fn from_ingot(
        py: Python<'_>,
        ingot_path: String,
        public_key_hex: Option<String>,
        deployment_id: Option<String>,
        rank: u32,
    ) -> PyResult<Self> {
        let path = PathBuf::from(ingot_path);
        let session = py.detach(|| {
            ReplaySession::from_ingot(
                &path,
                public_key_hex.as_deref(),
                deployment_id.as_deref(),
                rank,
            )
        })?;
        Ok(Self {
            session: std::sync::Mutex::new(session),
        })
    }

    /// Open a precompiled `.mtl4archive` file directly via `quench_archive_open` (zero JIT).
    #[staticmethod]
    fn from_archive(py: Python<'_>, archive_path: String) -> PyResult<Self> {
        let path = PathBuf::from(archive_path);
        let session = py.detach(|| ReplaySession::from_archive(&path))?;
        Ok(Self {
            session: std::sync::Mutex::new(session),
        })
    }

    #[pyo3(signature = (fn_name, archive_label="", req_threads_x=0, support_icb=false))]
    fn load_pipeline(
        &self,
        py: Python<'_>,
        fn_name: &str,
        archive_label: &str,
        req_threads_x: u32,
        support_icb: bool,
    ) -> PyResult<Py<PyAny>> {
        let rep = self
            .lock_session()?
            .load_pipeline(fn_name, archive_label, req_threads_x, support_icb)?;
        serialize_to_py(py, &rep)
    }

    #[pyo3(signature = (allocation_id, nbytes, is_scratch=false))]
    fn allocate_buffer(
        &self,
        allocation_id: u32,
        nbytes: usize,
        is_scratch: bool,
    ) -> PyResult<u64> {
        Ok(self
            .lock_session()?
            .allocate_buffer(allocation_id, nbytes, is_scratch)?)
    }

    fn set_scratch(&self, allocation_id: u32, is_scratch: bool) -> PyResult<()> {
        Ok(self.lock_session()?.set_scratch(allocation_id, is_scratch)?)
    }

    #[pyo3(signature = (allocation_id, data, offset=0))]
    fn write_buffer(&self, allocation_id: u32, data: &[u8], offset: usize) -> PyResult<()> {
        Ok(self.lock_session()?.write_buffer(allocation_id, data, offset)?)
    }

    #[pyo3(signature = (allocation_id, offset=0, length=None))]
    fn read_buffer<'py>(
        &self,
        py: Python<'py>,
        allocation_id: u32,
        offset: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.lock_session()?.read_buffer(allocation_id, offset, length)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (pattern_u32=DEFAULT_POISON_PATTERN_U32))]
    fn poison_scratch(&self, pattern_u32: u32) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.poison_scratch(pattern_u32))
    }

    fn program_bundle_json(&self) -> PyResult<Option<String>> {
        Ok(self.lock_session()?.program_bundle_json().map(ToString::to_string))
    }

    fn register_program(&self, name: &str, ops: Vec<Bound<'_, PyDict>>) -> PyResult<usize> {
        let mut parsed_ops = Vec::with_capacity(ops.len());
        for d in &ops {
            parsed_ops.push(extract_replay_op(d)?);
        }
        Ok(self.lock_session()?.register_program(name, &parsed_ops)?)
    }

    #[pyo3(signature = (name, ops_per_cb_split=250, warmup_iters=5, timed_iters=30, poison_scratch=false, poison_pattern=DEFAULT_POISON_PATTERN_U32, timeout_ms=30_000))]
    #[allow(clippy::too_many_arguments)]
    fn benchmark_registered_program(
        &self,
        py: Python<'_>,
        name: &str,
        ops_per_cb_split: u32,
        warmup_iters: u32,
        timed_iters: u32,
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
    ) -> PyResult<Py<PyAny>> {
        let rep = self.lock_session()?.benchmark_registered_program(
            name,
            ops_per_cb_split,
            warmup_iters,
            timed_iters,
            poison_scratch,
            poison_pattern,
            timeout_ms,
        )?;
        serialize_to_py(py, &rep)
    }

    #[pyo3(signature = (ops, poison_scratch=true, poison_pattern=DEFAULT_POISON_PATTERN_U32, timeout_ms=10_000, readback_allocations=None, ops_per_cb_split=0))]
    #[allow(clippy::too_many_arguments)]
    fn replay_program(
        &self,
        py: Python<'_>,
        ops: Vec<Bound<'_, PyDict>>,
        poison_scratch: bool,
        poison_pattern: u32,
        timeout_ms: u64,
        readback_allocations: Option<Vec<u32>>,
        ops_per_cb_split: u32,
    ) -> PyResult<Py<PyAny>> {
        let mut parsed_ops = Vec::with_capacity(ops.len());
        for d in &ops {
            parsed_ops.push(extract_replay_op(d)?);
        }
        let mut guard = self.lock_session()?;
        let report = guard.replay_program(
            &parsed_ops,
            poison_scratch,
            poison_pattern,
            timeout_ms,
            ops_per_cb_split,
        )?;
        let out_dict = PyDict::new(py);
        out_dict.set_item("fence_value", report.fence_value)?;
        out_dict.set_item("op_count", report.op_count)?;
        out_dict.set_item("gpu_elapsed_us", report.gpu_elapsed_us)?;
        out_dict.set_item("host_encode_us", report.host_encode_us)?;
        out_dict.set_item("scratch_poisoned", report.scratch_poisoned)?;
        out_dict.set_item("poisoned_allocations", report.poisoned_allocations)?;
        out_dict.set_item("zero_jit_archive", report.zero_jit_archive)?;
        if let Some(read_ids) = readback_allocations {
            let rb_dict = PyDict::new(py);
            for aid in read_ids {
                let raw = guard.read_buffer(aid, 0, None)?;
                rb_dict.set_item(aid, PyBytes::new(py, &raw))?;
            }
            out_dict.set_item("readbacks", rb_dict)?;
        }
        Ok(out_dict.into_any().unbind())
    }

    fn buffer_ids(&self) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.buffer_ids())
    }

    fn scratch_ids(&self) -> PyResult<Vec<u32>> {
        Ok(self.lock_session()?.scratch_ids())
    }

    fn pipeline_labels(&self) -> PyResult<Vec<String>> {
        Ok(self.lock_session()?.pipeline_labels())
    }

    fn residency_allocated_bytes(&self) -> PyResult<u64> {
        Ok(self.lock_session()?.residency_allocated_bytes())
    }
}

/// Python extension module `superalloy_crucible`.
#[pymodule]
fn superalloy_crucible(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("INGOT_PAGE_ALIGN_BYTES", PAGE_ALIGN_BYTES)?;
    m.add("STATE_ALIGN_BYTES", STATE_ALIGN_BYTES)?;
    m.add("STRIDE_ALIGN_BYTES", STRIDE_ALIGN_BYTES)?;
    m.add("QUALIFICATION_ENABLED", cfg!(feature = "qualification"))?;
    #[cfg(feature = "qualification")]
    m.add("POISON_PATTERN_U32", DEFAULT_POISON_PATTERN_U32)?;

    m.add_function(wrap_pyfunction!(compile_mtl4_archive, m)?)?;
    m.add_function(wrap_pyfunction!(export_ingot, m)?)?;
    m.add_function(wrap_pyfunction!(verify_ingot, m)?)?;
    m.add_function(wrap_pyfunction!(generate_ed25519_keypair, m)?)?;
    m.add_function(wrap_pyfunction!(release_page_cache, m)?)?;
    m.add_class::<PreparationArena>()?;
    #[cfg(feature = "qualification")]
    m.add_class::<QualificationReplay>()?;
    Ok(())
}

// ============================================================================
// Native Rust unit & Metal 4 integration tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "superalloy_crucible_test_{}_{}_{}",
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

    fn sample_contract_json() -> String {
        json!({
            "model_id": "org/test-dense-unit",
            "identity": "test-dense-unit-v1",
            "execution_abi": 6,
            "model_contract_version": 3,
            "payload_format_version": 2,
            "vocab": {
                "vocabulary": 1024,
                "input_vocabulary": 1024,
                "eos_token_ids": [2],
                "rejected_tokens": []
            },
            "sampling_defaults": {
                "temperature": 0.7,
                "top_k": 40,
                "top_p": 0.95,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "temperature_bounds": {"min": 0.1, "max": 2.0}
            },
            "vision": {
                "feature_slots": 0,
                "features_per_request": 0,
                "max_images": 0,
                "patches_per_feature": 0,
                "patch_capacities": []
            },
            "frontend": {
                "tools": {"kind": 1, "wrapping_newlines": 1, "tag_separator": "\n"},
                "reasoning": {"kind": 1, "open": "<think>", "close": "</think>", "wrapping_newlines": 0, "terminal_markers": []},
                "position_dimensions": 1,
                "assistant_marker": "<|assistant|>",
                "message_end_markers": ["<|im_end|>"]
            },
            "cache_geometry": {
                "page_tokens": 64,
                "planes": [
                    {"name": "kv.layer0.k", "unit_bytes": 4096},
                    {"name": "kv.layer0.v", "unit_bytes": 4096}
                ],
                "row_plane_name": "state.continuation_pool",
                "row_bytes": 512
            },
            "continuation": {
                "row_bytes": 512,
                "state_rows_per_request": 1,
                "regions": [
                    {"name": "final_hidden", "offset_bytes": 0, "size_bytes": 256}
                ]
            },
            "max_active": 4,
            "max_sequence_tokens": 8192,
            "prefill_chunk_size": 128,
            "page_tokens": 64,
            "completion_token_capacity": 0,
            "allocations": [
                {
                    "id": 1,
                    "name": "w.scale",
                    "storage_class": "persistent_weights",
                    "nbytes": 16384,
                    "alignment": 16384,
                    "payload_name": "w.scale"
                },
                {
                    "id": 2,
                    "name": "retained.input",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 3,
                    "name": "scratch.arena",
                    "storage_class": "scratch_arena",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 4,
                    "name": "retained.output",
                    "storage_class": "retained_storage",
                    "nbytes": 4096,
                    "alignment": 256
                },
                {
                    "id": 5,
                    "name": "state.continuation_pool",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 256,
                    "sizing": {"group": "state_rows", "unit_bytes": 512, "maximum": 32}
                },
                {
                    "id": 6,
                    "name": "kv.layer0.k",
                    "storage_class": "retained_storage",
                    "nbytes": 0,
                    "alignment": 16384,
                    "sizing": {"group": "kv_pages", "unit_bytes": 4096, "maximum": 64}
                }
            ],
            "graphs": [
                {
                    "name": "decode_b1",
                    "kind": "decode",
                    "batch_capacity": 1,
                    "token_capacity": 1,
                    "prefill_capacity": 0,
                    "state_rows_per_request": 1,
                    "arg_bindings": [
                        {"slot": 0, "allocation_id": 1, "byte_offset": 0},
                        {"slot": 1, "allocation_id": 2, "byte_offset": 0},
                        {"slot": 2, "allocation_id": 3, "byte_offset": 0},
                        {"slot": 3, "allocation_id": 4, "byte_offset": 0}
                    ]
                }
            ]
        })
        .to_string()
    }

    #[test]
    fn arena_alignment_lcm_stride_and_page_cache_release() {
        let mut arena = PreparationArenaState::new();
        let w = arena
            .allocate("weights.0", 5000, ArenaStorageClass::PersistentWeights, None)
            .expect("persistent alloc");
        assert_eq!(w.alignment, 16_384);
        assert_eq!(w.aligned_nbytes, 16_384);

        // Reject under-aligned persistent weights
        assert!(arena
            .allocate("bad_w", 1024, ArenaStorageClass::PersistentWeights, Some(256))
            .is_err());

        let r = arena
            .allocate("retained.0", 300, ArenaStorageClass::RetainedStorage, None)
            .expect("retained alloc");
        assert_eq!(r.alignment, 256);
        assert_eq!(r.aligned_nbytes, 512);

        let t = arena
            .allocate("tmp.0", 100, ArenaStorageClass::Transient, None)
            .expect("transient alloc");
        assert_eq!(t.alignment, 128);
        assert_eq!(t.aligned_nbytes, 128);
        assert_eq!(arena.report().active_transient_bytes, 128);

        let freed = arena.retire_transients();
        assert_eq!(freed, 128);
        assert_eq!(arena.report().active_transient_bytes, 0);
        assert_eq!(arena.report().peak_transient_bytes, 128);

        // Constructive LCM & blockwise K=2880 -> S=3072 -> scale stride 96 B
        assert_eq!(lcm_u64(&[16_384, 256, 128]).unwrap(), 16_384);
        let geo = compute_blockwise_stride(2880, 4).unwrap();
        assert_eq!(geo.stride_elems, 3072);
        assert_eq!(geo.row_bytes, 1536);
        assert_eq!(geo.scale_row_stride_bytes, 96);

        // Page-cache release via superalloy-flux on a 32 KiB file
        let dir = temp_dir("page_cache");
        let _cleanup = Cleanup(dir.clone());
        let file = dir.join("blob.bin");
        fs::write(&file, vec![0x3Cu8; 32_768]).unwrap();
        let rel = release_page_cache_paths(&[file]).expect("release_page_cache");
        assert_eq!(rel.files_processed, 1);
        assert_eq!(rel.bytes_released, 32_768);
    }

    #[test]
    fn compile_export_verify_and_zero_jit_poisoned_replay() {
        let dir = temp_dir("e2e_metal4");
        let _cleanup = Cleanup(dir.clone());

        let msl = r#"
            #include <metal_stdlib>
            using namespace metal;

            kernel void stage1_scale_to_scratch(
                device const float* weights [[buffer(0)]],
                device const float* input [[buffer(1)]],
                device float* scratch [[buffer(2)]],
                uint tid [[thread_position_in_grid]])
            {
                scratch[tid] = input[tid] * weights[tid] + 1.5f;
            }

            kernel void stage2_scratch_to_out(
                device const float* scratch [[buffer(0)]],
                device float* output [[buffer(1)]],
                uint tid [[thread_position_in_grid]])
            {
                output[tid] = scratch[tid] * 2.0f;
            }
        "#;

        let arch_path = dir.join("kernels.mtl4archive");
        let arch_report = compile_mtl4_archive_native(
            &[
                KernelSourceSpec {
                    name: "stage1_scale_to_scratch".to_string(),
                    label: "stage1_scale_to_scratch".to_string(),
                    source_utf8: msl.to_string(),
                    include_dir: None,
                    req_threads_x: 0,
                    support_icb: false,
                },
                KernelSourceSpec {
                    name: "stage2_scratch_to_out".to_string(),
                    label: "stage2_scratch_to_out".to_string(),
                    source_utf8: msl.to_string(),
                    include_dir: None,
                    req_threads_x: 0,
                    support_icb: false,
                },
            ],
            &arch_path,
        )
        .expect("compile_mtl4_archive_native");
        assert!(arch_report.capture_binaries_only);
        assert_eq!(arch_report.msl_version, "4.1");
        assert!(arch_report.raw_nbytes > 0);
        assert!(arch_report.compressed_nbytes > 0);
        assert!(!arch_report.chunk_sha256.is_empty());
        assert_eq!(arch_report.pipelines.len(), 2);

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().expect("keypair");
        let (_other_sk, other_pk) = generate_ed25519_keypair_native().expect("other keypair");

        // Build 1024-float weight tensor (4096 B, padded to 16 KiB payload)
        let n = 256usize;
        let mut weight_bytes = vec![0u8; 16_384];
        for i in 0..n {
            let w = (i as f32) * 0.25 + 1.0;
            weight_bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), weight_bytes);

        let bundle_json = json!({
            "version": 1,
            "pipelines": [
                {"fn_name": "stage1_scale_to_scratch", "archive_label": "stage1_scale_to_scratch", "req_threads_x": 0, "support_icb": false},
                {"fn_name": "stage2_scratch_to_out", "archive_label": "stage2_scratch_to_out", "req_threads_x": 0, "support_icb": false}
            ],
            "programs": [
                {
                    "name": "decode_b1",
                    "ops": [
                        {
                            "op": "compute_dispatch",
                            "pipeline_idx": 0,
                            "grid": [4, 1, 1],
                            "tg": [64, 1, 1],
                            "tg_mem_bytes": 0,
                            "barrier_before": 0,
                            "bindings": [
                                {"kind": "buffer_offset", "slot": 0, "allocation_id": 1, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 1, "allocation_id": 2, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 2, "allocation_id": 3, "byte_offset": 0}
                            ]
                        },
                        {
                            "op": "compute_dispatch",
                            "pipeline_idx": 1,
                            "grid": [4, 1, 1],
                            "tg": [64, 1, 1],
                            "tg_mem_bytes": 0,
                            "barrier_before": 2,
                            "bindings": [
                                {"kind": "buffer_offset", "slot": 0, "allocation_id": 3, "byte_offset": 0},
                                {"kind": "buffer_offset", "slot": 1, "allocation_id": 4, "byte_offset": 0}
                            ]
                        }
                    ]
                }
            ]
        })
        .to_string();
        let mut assets = BTreeMap::new();
        assets.insert(
            "chat_template.jinja".to_string(),
            b"{% for m in messages %}{{ m.content }}{% endfor %}".to_vec(),
        );

        let contract_json = sample_contract_json();
        let packed_path = dir.join("unit_packed.safetensors");
        let exp_packed = export_ingot_native(
            &contract_json,
            &payloads,
            Some(&arch_path),
            &packed_path,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            Some(&bundle_json),
            Some(&assets),
        )
        .expect("export packed ingot");
        assert!(exp_packed.has_mtl4_archive);
        assert!(exp_packed.has_program_bundle);
        assert_eq!(exp_packed.asset_count, 1);
        assert_eq!(exp_packed.public_key_hex, pk_hex);
        assert_eq!(exp_packed.alignment_bytes, 16_384);

        let dir_path = dir.join("unit_dir");
        let exp_dir = export_ingot_native(
            &contract_json,
            &payloads,
            Some(&arch_path),
            &dir_path,
            "directory",
            Some(&sk_hex),
            Some("superalloy-test"),
            Some(&bundle_json),
            Some(&assets),
        )
        .expect("export directory ingot");
        assert_eq!(exp_dir.output_format, "directory");
        assert!(exp_dir.has_program_bundle);
        assert_eq!(exp_dir.asset_count, 1);

        // Verify both forms with the real public key and reject wrong public key
        let ver_packed =
            verify_ingot_native(&packed_path, Some(&pk_hex)).expect("verify packed ingot");
        assert_eq!(ver_packed["signature_verified"], true);
        assert_eq!(ver_packed["alignment_verified"], true);
        assert_eq!(ver_packed["deployments"][0]["resolved_completion_token_capacity"], 8);

        let ver_dir = verify_ingot_native(&dir_path, Some(&pk_hex)).expect("verify dir ingot");
        assert_eq!(ver_dir["signature_verified"], true);
        assert_eq!(ver_dir["container_form"], "directory");

        assert!(verify_ingot_native(&packed_path, Some(&other_pk)).is_err());

        // Zero-JIT replay from exported ingot with poisoned scratch (0x7FC0_DEAD)
        #[cfg(feature = "qualification")]
        {
            let mut replay =
                ReplaySession::from_ingot(&packed_path, Some(&pk_hex), None, 0)
                    .expect("ReplaySession::from_ingot");
            assert_eq!(replay.scratch_ids(), vec![3]);
            assert!(replay.program_bundle_json().is_some());
            let p0 = replay
                .load_pipeline("stage1_scale_to_scratch", "stage1_scale_to_scratch", 0, false)
                .expect("load p0 zero-JIT");
            let p1 = replay
                .load_pipeline("stage2_scratch_to_out", "stage2_scratch_to_out", 0, false)
                .expect("load p1 zero-JIT");
            assert!(p0.zero_jit_archive && p1.zero_jit_archive);

            let mut input_bytes = vec![0u8; n * 4];
            for i in 0..n {
                let x = (i as f32) - 50.0;
                input_bytes[i * 4..(i + 1) * 4].copy_from_slice(&x.to_le_bytes());
            }
            replay.write_buffer(2, &input_bytes, 0).expect("write input");

            let ops = vec![
                ReplayOpSpec {
                    op_type: "compute_dispatch".to_string(),
                    pipeline_idx: Some(p0.pipeline_idx),
                    pipeline_label: None,
                    grid: [(n / 64) as u32, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: "none".to_string(),
                    bindings: vec![
                        ReplayArgBindingSpec { slot: 0, allocation_id: 1, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 1, allocation_id: 2, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 2, allocation_id: 3, byte_offset: 0 },
                    ],
                    src_allocation_id: None,
                    src_offset: 0,
                    dst_allocation_id: None,
                    dst_offset: 0,
                    nbytes: 0,
                    fill_value: 0,
                },
                ReplayOpSpec {
                    op_type: "compute_dispatch".to_string(),
                    pipeline_idx: Some(p1.pipeline_idx),
                    pipeline_label: None,
                    grid: [(n / 64) as u32, 1, 1],
                    tg: [64, 1, 1],
                    tg_mem_bytes: 0,
                    barrier_before: "device_flush".to_string(),
                    bindings: vec![
                        ReplayArgBindingSpec { slot: 0, allocation_id: 3, byte_offset: 0 },
                        ReplayArgBindingSpec { slot: 1, allocation_id: 4, byte_offset: 0 },
                    ],
                    src_allocation_id: None,
                    src_offset: 0,
                    dst_allocation_id: None,
                    dst_offset: 0,
                    nbytes: 0,
                    fill_value: 0,
                },
            ];

            let step = replay
                .replay_program(&ops, true, DEFAULT_POISON_PATTERN_U32, 5_000, 0)
                .expect("replay_program");
            assert!(step.scratch_poisoned);
            assert_eq!(step.poisoned_allocations, vec![3]);
            assert!(step.zero_jit_archive);
            assert!(step.host_encode_us >= 0.0);

            replay.register_program("decode_b1", &ops).expect("register_program");
            let bench = replay
                .benchmark_registered_program("decode_b1", 250, 2, 5, true, DEFAULT_POISON_PATTERN_U32, 5_000)
                .expect("benchmark_registered_program");
            assert_eq!(bench.op_count, 2);
            assert_eq!(bench.timed_iters, 5);

            let out_bytes = replay.read_buffer(4, 0, Some(n * 4)).expect("read output");
            for i in 0..n {
                let got = f32::from_le_bytes(out_bytes[i * 4..(i + 1) * 4].try_into().unwrap());
                let w = (i as f32) * 0.25 + 1.0;
                let x = (i as f32) - 50.0;
                let expected = (x * w + 1.5) * 2.0;
                assert_eq!(got.to_bits(), expected.to_bits(), "mismatch at lane {i}");
            }

            // Confirm untouched tail of scratch buffer [n*4..4096) still contains 0x7FC0_DEAD poison!
            let scratch_tail = replay
                .read_buffer(3, n * 4, Some(16))
                .expect("read scratch tail");
            let expected_pat = DEFAULT_POISON_PATTERN_U32.to_le_bytes();
            for chunk in scratch_tail.chunks_exact(4) {
                assert_eq!(chunk, expected_pat);
            }
        }
    }

    #[test]
    fn rejects_null_vision_dedupes_payloads_and_catches_tampering() {
        let dir = temp_dir("validation_tamper");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();

        // 1. Null VisionCapacity must be strictly rejected by PreparedContract::validate()
        let mut bad_val: Value = serde_json::from_str(&sample_contract_json()).unwrap();
        bad_val.as_object_mut().unwrap().insert("vision".to_string(), Value::Null);
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x11u8; 16_384]);
        let err = export_ingot_native(
            &bad_val.to_string(),
            &payloads,
            None,
            &dir.join("bad.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .unwrap_err();
        assert!(err.to_string().contains("VisionCapacity"), "got: {err}");

        // 2. Identical bytes across two payload keys deduplicate cleanly by SHA-256 payload_id
        payloads.insert("w.duplicate".to_string(), vec![0x11u8; 16_384]);
        let packed = dir.join("dedup.safetensors");
        let rep = export_ingot_native(
            &sample_contract_json(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export with duplicate payload bytes");
        assert_eq!(rep.payload_count, 1);
        assert_eq!(rep.payload_ids["w.scale"], rep.payload_ids["w.duplicate"]);

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify clean");
        assert_eq!(ver["signature_verified"], true);
        let ver_structural = verify_ingot_native(&packed, None).expect("verify structural");
        assert_eq!(ver_structural["signature_verified"], false);
        assert_eq!(ver_structural["payloads_verified"], true);

        // 3. Flip a byte in the stored weight payload -> both verified & structural checks fail!
        let mut raw = fs::read(&packed).unwrap();
        let last_non_pad = raw.len() - 16_384;
        raw[last_non_pad] ^= 0xFF;
        fs::write(&packed, &raw).unwrap();
        assert!(verify_ingot_native(&packed, Some(&pk_hex)).is_err());
        assert!(verify_ingot_native(&packed, None).is_err());
    }

    #[test]
    fn export_and_verify_ingot_with_core_parameters() {
        let dir = temp_dir("core_parameters");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut val: Value = serde_json::from_str(&sample_contract_json()).unwrap();
        val.as_object_mut().unwrap().insert(
            "core_parameters".to_string(),
            serde_json::json!([
                {
                    "name": "steering_scale",
                    "default_value": 0.0,
                    "min_value": 0.0,
                    "max_value": 1.0,
                    "affects_prefix_cache": true,
                    "parameter_index": 0
                }
            ]),
        );
        // Attach a ValueSource::CoreParameter (43) binding to the first graph using allocation 1.
        if let Some(graphs) = val.get_mut("graphs").and_then(Value::as_array_mut) {
            if let Some(g0) = graphs.first_mut().and_then(Value::as_object_mut) {
                g0.insert(
                    "inputs".to_string(),
                    serde_json::json!([
                        {
                            "allocation_id": 1,
                            "byte_offset": 0,
                            "source": 43,
                            "indexing": 5,
                            "value_offset": 0,
                            "padding": 0,
                            "core_parameter_index": 0
                        }
                    ]),
                );
            }
        }

        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x22u8; 16_384]);
        let packed = dir.join("core_params.safetensors");
        let rep = export_ingot_native(
            &val.to_string(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .expect("export with core_parameters");
        assert_eq!(rep.payload_count, 1);

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify core_parameters ingot");
        assert_eq!(ver["signature_verified"], true);
        let cp = ver["deployments"][0]["core_parameters"]
            .as_array()
            .expect("core_parameters present in inspect report");
        assert_eq!(cp.len(), 1);
        assert_eq!(cp[0]["name"], "steering_scale");
        assert_eq!(cp[0]["affects_prefix_cache"], true);
        assert_eq!(cp[0]["parameter_index"], 0);

        // Invalid range (min_value > default_value) rejected at export time.
        let mut bad = val.clone();
        bad["core_parameters"][0]["min_value"] = serde_json::json!(0.5);
        assert!(export_ingot_native(
            &bad.to_string(),
            &payloads,
            None,
            &dir.join("bad_cp.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
        )
        .is_err());
    }

    #[test]
    fn export_and_verify_ingot_with_speculative_contract() {
        let dir = temp_dir("speculative_contract");
        let _cleanup = Cleanup(dir.clone());

        let (sk_hex, pk_hex) = generate_ed25519_keypair_native().unwrap();
        let mut payloads = BTreeMap::new();
        payloads.insert("w.scale".to_string(), vec![0x33u8; 16_384]);

        // 1. Export via explicit speculative_json override.
        let spec_json = serde_json::json!({
            "method": "dflash2",
            "draft_tokens": 3,
            "ring_entries": 10,
            "target_layer_ids": [2, 6, 10],
            "ple_storage": "ssd",
            "valid_vocabulary": 1000
        })
        .to_string();
        let packed = dir.join("spec_dflash2.safetensors");
        export_ingot_native_with_speculative(
            &sample_contract_json(),
            &payloads,
            None,
            &packed,
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
            Some(&spec_json),
        )
        .expect("export with speculative contract");

        let ver = verify_ingot_native(&packed, Some(&pk_hex)).expect("verify speculative ingot");
        assert_eq!(ver["deployments"][0]["speculative"]["method"], "dflash2");
        assert_eq!(ver["deployments"][0]["speculative"]["draft_tokens"], 3);
        assert_eq!(ver["deployments"][0]["speculative"]["ring_entries"], 10);
        assert_eq!(ver["deployments"][0]["speculative"]["ple_storage"], "ssd");
        assert_eq!(ver["deployments"][0]["speculative"]["valid_vocabulary"], 1000);

        // 2. Invalid ring_entries < draft_tokens + 2 rejected at export time.
        let bad_spec = serde_json::json!({
            "method": "dflash2",
            "draft_tokens": 3,
            "ring_entries": 4,
            "ple_storage": "none"
        })
        .to_string();
        assert!(export_ingot_native_with_speculative(
            &sample_contract_json(),
            &payloads,
            None,
            &dir.join("bad_spec.safetensors"),
            "packed",
            Some(&sk_hex),
            Some("superalloy-test"),
            None,
            None,
            Some(&bad_spec),
        )
        .is_err());
    }
}
