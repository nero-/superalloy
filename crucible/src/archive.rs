//! Metal 4 (`MTLLanguageVersion4_1`) kernel compilation and `CaptureBinaries`-only
//! fat `[air64 + applegpu]` `MTL4Archive` bundling + 4 MiB zstd chunk commitment reporting.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};
use superalloy_ingot::proto::ExecutableKind;
use superalloy_ingot::{encode_executable, sha256_bytes};
use superalloy_quench::{Device, Library};

use crate::error::CrucibleError;

/// Single MSL 4.1 kernel pipeline compilation specification.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KernelSourceSpec {
    pub name: String,
    #[serde(default)]
    pub label: String,
    pub source_utf8: String,
    #[serde(default)]
    pub include_dir: Option<PathBuf>,
    #[serde(default)]
    pub req_threads_x: u32,
    #[serde(default)]
    pub support_icb: bool,
}

/// Per-PSO compile timing and hardware occupancy report.
#[derive(Debug, Clone, Serialize)]
pub struct CompiledPipelineReport {
    pub name: String,
    pub label: String,
    pub req_threads_x: u32,
    pub support_icb: bool,
    pub compile_ms: f64,
    pub max_total_threads: u32,
    pub simd_width: u32,
}

/// Complete archive compilation & 4 MiB zstd chunk commitment metadata.
#[derive(Debug, Clone, Serialize)]
pub struct ArchiveBuildReport {
    pub output_archive_path: String,
    pub device_name: String,
    pub msl_version: String,
    pub capture_binaries_only: bool,
    pub raw_nbytes: u64,
    pub raw_sha256: String,
    pub compressed_nbytes: u64,
    pub compressed_payload_id: String,
    pub chunk_nbytes: u32,
    pub chunk_sha256: Vec<String>,
    pub total_compile_ms: f64,
    pub pipelines: Vec<CompiledPipelineReport>,
}

/// Compile MSL 4.1 kernel sources via `QuenchCompiler` (`CaptureBinaries = 2` ONLY),
/// flush the fat `[air64 + applegpu]` `.mtl4archive`, and compute 4 MiB zstd chunk digests.
pub fn compile_mtl4_archive_native(
    sources: &[KernelSourceSpec],
    output_archive_path: &Path,
) -> Result<ArchiveBuildReport, CrucibleError> {
    if sources.is_empty() {
        return Err(CrucibleError::InvalidArg(
            "compile_mtl4_archive requires at least one kernel source".to_string(),
        ));
    }

    if let Some(parent) = output_archive_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| CrucibleError::io("create archive dir", e))?;
        }
    }

    let t_total = Instant::now();
    let device = Device::open(0)?;
    let dev_info = device.info()?;

    // CaptureBinaries = 2 ONLY (never CaptureDescriptors).
    let compiler = device.create_compiler(true)?;

    let mut compiled_libs: HashMap<(String, Option<PathBuf>), Library> = HashMap::new();
    let mut pipeline_reports = Vec::with_capacity(sources.len());
    // Hold built PSOs alive until archive flush completes.
    let mut built_pipelines = Vec::with_capacity(sources.len());

    for spec in sources {
        if spec.name.is_empty() {
            return Err(CrucibleError::InvalidArg(
                "kernel source `name` must be non-empty".to_string(),
            ));
        }
        if spec.source_utf8.trim().is_empty() {
            return Err(CrucibleError::InvalidArg(format!(
                "kernel `{}` has empty `source_utf8`",
                spec.name
            )));
        }
        let label = if spec.label.is_empty() {
            spec.name.clone()
        } else {
            spec.label.clone()
        };

        let lib_key = (spec.source_utf8.clone(), spec.include_dir.clone());
        if !compiled_libs.contains_key(&lib_key) {
            let lib = compiler.compile_library(&spec.source_utf8, spec.include_dir.as_deref())?;
            compiled_libs.insert(lib_key.clone(), lib);
        }
        let lib = compiled_libs.get(&lib_key).expect("library cached above");

        let t_pso = Instant::now();
        let pso = compiler.build_pipeline(
            lib,
            &spec.name,
            &label,
            spec.req_threads_x,
            spec.support_icb,
        )?;
        let compile_ms = t_pso.elapsed().as_secs_f64() * 1000.0;
        let max_total_threads = pso.max_total_threads();
        let simd_width = pso.simd_width();

        pipeline_reports.push(CompiledPipelineReport {
            name: spec.name.clone(),
            label,
            req_threads_x: spec.req_threads_x,
            support_icb: spec.support_icb,
            compile_ms,
            max_total_threads,
            simd_width,
        });
        built_pipelines.push(pso);
    }

    compiler.flush_archive(output_archive_path)?;
    drop(built_pipelines);
    drop(compiled_libs);

    let raw_bytes = fs::read(output_archive_path)
        .map_err(|e| CrucibleError::io("read flushed mtl4archive", e))?;
    if raw_bytes.is_empty() {
        return Err(CrucibleError::Replay(
            "flushed MTL4Archive file is unexpectedly empty".to_string(),
        ));
    }

    let raw_sha256 = hex::encode(sha256_bytes(&raw_bytes));
    let encoded = encode_executable(1, ExecutableKind::Mtl4Archive, &raw_bytes)?;
    let chunk_sha256 = encoded
        .resource
        .chunk_sha256
        .iter()
        .map(hex::encode)
        .collect();

    Ok(ArchiveBuildReport {
        output_archive_path: output_archive_path.display().to_string(),
        device_name: dev_info.name,
        msl_version: "4.1".to_string(),
        capture_binaries_only: true,
        raw_nbytes: raw_bytes.len() as u64,
        raw_sha256,
        compressed_nbytes: encoded.compressed_bytes.len() as u64,
        compressed_payload_id: hex::encode(encoded.payload_id),
        chunk_nbytes: encoded.resource.chunk_nbytes,
        chunk_sha256,
        total_compile_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        pipelines: pipeline_reports,
    })
}
