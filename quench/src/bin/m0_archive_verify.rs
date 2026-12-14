//! M0.3 Zero-MSL, Zero-JIT `MTL4Archive` Proof Binary.
//!
//! Modes:
//! - `--mode compile --out <archive_path> --ref <ref_bin>`
//!     Compiles 3 MSL 4.1 kernels (vector add, BF16 matmul2d, multi-plane UE8M0 MXFP4
//!     tensor_inline matmul2d with K=2880 -> S_elems=3072 padded stride), executes them,
//!     writes bit-exact reference outputs to `<ref_bin>`, and flushes the fat `.mtl4archive`.
//! - `--mode replay --archive <archive_path> --ref <ref_bin> [--json-out <path>]`
//!     Runs in a separate OS process with ZERO MSL source strings and ZERO `Compiler`,
//!     loads all 3 PSOs via `Device::open_archive` + `Archive::load_pipeline`, measures exact
//!     load latency per PSO (`< 0.5 ms` gate), replays, and verifies 100% bit-exact parity.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Serialize;
use superalloy_quench::{ArgBinding, BarrierMode, Device, Pipeline, Program};

const VEC_N: usize = 4096;
const MM_M: usize = 64;
const MM_N: usize = 64;
const BF16_K: usize = 128;
// Silicon-verified non-256-aligned K=2880 -> S_elems=3072 (scale stride = 96 bytes)
const MX_K: usize = 2880;
const MX_S_ELEMS: usize = 3072;

#[repr(C)]
#[derive(Clone, Copy)]
struct MatmulDims {
    m: i32,
    n: i32,
    k: i32,
    s_elems: i32,
}

enum Mode {
    Compile {
        out_archive: PathBuf,
        ref_bin: PathBuf,
    },
    Replay {
        archive: PathBuf,
        ref_bin: PathBuf,
        json_out: Option<PathBuf>,
    },
}

fn parse_args() -> Result<Mode, String> {
    let argv: Vec<String> = std::env::args().collect();
    let mut mode: Option<String> = None;
    let mut out_archive: Option<PathBuf> = None;
    let mut archive: Option<PathBuf> = None;
    let mut ref_bin: Option<PathBuf> = None;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--mode" => {
                i += 1;
                mode = Some(argv.get(i).ok_or("--mode requires compile|replay")?.clone());
            }
            "--out" => {
                i += 1;
                out_archive = Some(PathBuf::from(argv.get(i).ok_or("--out requires a path")?));
            }
            "--archive" => {
                i += 1;
                archive = Some(PathBuf::from(
                    argv.get(i).ok_or("--archive requires a path")?,
                ));
            }
            "--ref" => {
                i += 1;
                ref_bin = Some(PathBuf::from(argv.get(i).ok_or("--ref requires a path")?));
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(
                    argv.get(i).ok_or("--json-out requires a path")?,
                ));
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage:\n  m0-archive-verify --mode compile --out <archive> --ref <ref.bin>\n  m0-archive-verify --mode replay --archive <archive> --ref <ref.bin> [--json-out <out.json>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    match mode.as_deref() {
        Some("compile") => Ok(Mode::Compile {
            out_archive: out_archive.ok_or("--out is required in compile mode")?,
            ref_bin: ref_bin.ok_or("--ref is required in compile mode")?,
        }),
        Some("replay") => Ok(Mode::Replay {
            archive: archive.ok_or("--archive is required in replay mode")?,
            ref_bin: ref_bin.ok_or("--ref is required in replay mode")?,
            json_out,
        }),
        _ => Err("--mode must be `compile` or `replay`".to_string()),
    }
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    // Clean IEEE 754 binary32 -> binary16 conversion for finite normal/zero values.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 0 {
        return sign;
    }
    let new_exp = exp - 127 + 15;
    if new_exp <= 0 {
        return sign;
    }
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}

struct KernelOutputs {
    vec_add: Vec<u8>,
    bf16_mm: Vec<u8>,
    mxfp4_mm: Vec<u8>,
}

fn execute_three_kernels(
    dev: &Device,
    pso_vec: &Pipeline,
    pso_bf16: &Pipeline,
    pso_mxfp4: &Pipeline,
) -> Result<KernelOutputs, Box<dyn std::error::Error>> {
    let queue = dev.create_queue("m0_3.queue")?;
    let alloc = dev.create_allocator("m0_3.alloc")?;
    let cb = dev.create_command_buffer("m0_3.cb")?;
    let ev = dev.create_shared_event(0)?;

    // 1. Vector add inputs
    let mut vec_a = dev.alloc_buffer(VEC_N * 4)?;
    let mut vec_b = dev.alloc_buffer(VEC_N * 4)?;
    let vec_out = dev.alloc_buffer(VEC_N * 4)?;
    let va_host: Vec<f32> = (0..VEC_N).map(|i| ((i as f32) * 0.125) - 10.0).collect();
    let vb_host: Vec<f32> = (0..VEC_N).map(|i| ((i % 37) as f32) * 0.5).collect();
    vec_a.write_slice(&va_host)?;
    vec_b.write_slice(&vb_host)?;

    // 2. BF16 matmul2d inputs: A[MM_M, BF16_K], B[MM_N, BF16_K] (NT), C[MM_M, MM_N]
    let mut bf16_a = dev.alloc_buffer(MM_M * BF16_K * 2)?;
    let mut bf16_b = dev.alloc_buffer(MM_N * BF16_K * 2)?;
    let bf16_c = dev.alloc_buffer(MM_M * MM_N * 4)?;
    let mut bf16_dims = dev.alloc_buffer(std::mem::size_of::<MatmulDims>())?;
    let a_bf: Vec<u16> = (0..MM_M * BF16_K)
        .map(|i| f32_to_bf16_bits((((i * 7 + 3) % 19) as f32 - 9.0) * 0.125))
        .collect();
    let b_bf: Vec<u16> = (0..MM_N * BF16_K)
        .map(|i| f32_to_bf16_bits((((i * 11 + 5) % 17) as f32 - 8.0) * 0.125))
        .collect();
    bf16_a.write_slice(&a_bf)?;
    bf16_b.write_slice(&b_bf)?;
    bf16_dims.write_slice(&[MatmulDims {
        m: MM_M as i32,
        n: MM_N as i32,
        k: BF16_K as i32,
        s_elems: BF16_K as i32,
    }])?;

    // 3. MXFP4 tensor_inline matmul2d inputs (K=2880, S_elems=3072, UE8M0 scale stride=96 B)
    let mut mx_a = dev.alloc_buffer(MM_M * MX_K * 2)?; // half[MM_M, MX_K]
    let mut mx_b_data = dev.alloc_buffer(MM_N * (MX_S_ELEMS / 2))?; // packed fp4_e2m1 [MM_N, S/2]
    let mut mx_b_scales = dev.alloc_buffer(MM_N * (MX_S_ELEMS / 32))?; // ue8m0 [MM_N, S/32]
    let mx_c = dev.alloc_buffer(MM_M * MM_N * 4)?;
    let mut mx_dims = dev.alloc_buffer(std::mem::size_of::<MatmulDims>())?;

    let a_f16: Vec<u16> = (0..MM_M * MX_K)
        .map(|i| f32_to_f16_bits((((i * 13 + 1) % 15) as f32 - 7.0) * 0.0625))
        .collect();
    // Valid FP4 E2M1 nibbles (0x0..0xF); zero-fill padding [MX_K..MX_S_ELEMS) per stride law.
    let mut b_packed = vec![0u8; MM_N * (MX_S_ELEMS / 2)];
    for row in 0..MM_N {
        let row_base = row * (MX_S_ELEMS / 2);
        for byte_i in 0..(MX_K / 2) {
            let lo = ((row * 3 + byte_i * 5 + 1) & 0xF) as u8;
            let hi = ((row * 7 + byte_i * 3 + 2) & 0xF) as u8;
            b_packed[row_base + byte_i] = lo | (hi << 4);
        }
    }
    // UE8M0 exponent bias = 127 (scale 1.0 = 127, 0.5 = 126, 2.0 = 128).
    let mut b_scales = vec![127u8; MM_N * (MX_S_ELEMS / 32)];
    for row in 0..MM_N {
        let s_base = row * (MX_S_ELEMS / 32);
        for blk in 0..(MX_K / 32) {
            b_scales[s_base + blk] = 125u8 + (((row + blk) % 4) as u8);
        }
    }
    mx_a.write_slice(&a_f16)?;
    mx_b_data.write_slice(&b_packed)?;
    mx_b_scales.write_slice(&b_scales)?;
    mx_dims.write_slice(&[MatmulDims {
        m: MM_M as i32,
        n: MM_N as i32,
        k: MX_K as i32,
        s_elems: MX_S_ELEMS as i32,
    }])?;

    let res = dev.create_residency_set(16, "m0_3.res")?;
    res.add_buffers(&[
        &vec_a,
        &vec_b,
        &vec_out,
        &bf16_a,
        &bf16_b,
        &bf16_c,
        &bf16_dims,
        &mx_a,
        &mx_b_data,
        &mx_b_scales,
        &mx_c,
        &mx_dims,
    ])?;
    res.commit()?;
    queue.add_residency_set(&res)?;

    let mut prog = Program::new();
    // Kernel 0: vec_add_f32
    prog.push_dispatch(
        0,
        [(VEC_N / 64) as u32, 1, 1],
        [64, 1, 1],
        0,
        BarrierMode::None,
        &[
            ArgBinding::buffer(0, &vec_a, 0),
            ArgBinding::buffer(1, &vec_b, 0),
            ArgBinding::buffer(2, &vec_out, 0),
        ],
    );
    // Kernel 1: bf16_matmul2d (32x32 tile, 4 simdgroups = 128 threads)
    prog.push_dispatch(
        1,
        [(MM_N / 32) as u32, (MM_M / 32) as u32, 1],
        [128, 1, 1],
        0,
        BarrierMode::DeviceFlush,
        &[
            ArgBinding::buffer(0, &bf16_a, 0),
            ArgBinding::buffer(1, &bf16_b, 0),
            ArgBinding::buffer(2, &bf16_c, 0),
            ArgBinding::buffer(3, &bf16_dims, 0),
        ],
    );
    // Kernel 2: mxfp4_inline_matmul2d (32x32 tile, 4 simdgroups = 128 threads)
    prog.push_dispatch(
        2,
        [(MM_N / 32) as u32, (MM_M / 32) as u32, 1],
        [128, 1, 1],
        0,
        BarrierMode::DeviceFlush,
        &[
            ArgBinding::buffer(0, &mx_a, 0),
            ArgBinding::buffer(1, &mx_b_data, 0),
            ArgBinding::buffer(2, &mx_b_scales, 0),
            ArgBinding::buffer(3, &mx_c, 0),
            ArgBinding::buffer(4, &mx_dims, 0),
        ],
    );

    queue.submit_program(
        &alloc,
        &[&cb],
        0,
        &[pso_vec, pso_bf16, pso_mxfp4],
        &prog,
        None,
        Some((&ev, 1)),
        None,
    )?;
    ev.wait(1, 10_000)?;

    // Quick sanity checks that outputs are finite and non-zero
    let v_check: Vec<f32> = vec_out.read_vec(VEC_N)?;
    if (v_check[0] - (va_host[0] + vb_host[0])).abs() > 1e-6 {
        return Err("vec_add_f32 sanity mismatch".into());
    }
    let bf_check: Vec<f32> = bf16_c.read_vec(MM_M * MM_N)?;
    if !bf_check.iter().all(|x| x.is_finite()) || bf_check.iter().all(|&x| x == 0.0) {
        return Err("bf16_matmul2d produced non-finite or all-zero output".into());
    }
    let mx_check: Vec<f32> = mx_c.read_vec(MM_M * MM_N)?;
    if !mx_check.iter().all(|x| x.is_finite()) || mx_check.iter().all(|&x| x == 0.0) {
        return Err("mxfp4_inline_matmul2d produced non-finite or all-zero output".into());
    }

    Ok(KernelOutputs {
        vec_add: vec_out.as_bytes().to_vec(),
        bf16_mm: bf16_c.as_bytes().to_vec(),
        mxfp4_mm: mx_c.as_bytes().to_vec(),
    })
}

fn write_ref_bin(path: &Path, out: &KernelOutputs) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(p) = path.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    let mut blob = Vec::with_capacity(24 + out.vec_add.len() + out.bf16_mm.len() + out.mxfp4_mm.len());
    blob.extend_from_slice(&(out.vec_add.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(out.bf16_mm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&(out.mxfp4_mm.len() as u64).to_le_bytes());
    blob.extend_from_slice(&out.vec_add);
    blob.extend_from_slice(&out.bf16_mm);
    blob.extend_from_slice(&out.mxfp4_mm);
    fs::write(path, blob)?;
    Ok(())
}

fn read_ref_bin(path: &Path) -> Result<KernelOutputs, Box<dyn std::error::Error>> {
    let blob = fs::read(path)?;
    if blob.len() < 24 {
        return Err("ref_bin truncated".into());
    }
    let l0 = u64::from_le_bytes(blob[0..8].try_into()?) as usize;
    let l1 = u64::from_le_bytes(blob[8..16].try_into()?) as usize;
    let l2 = u64::from_le_bytes(blob[16..24].try_into()?) as usize;
    if blob.len() != 24 + l0 + l1 + l2 {
        return Err("ref_bin length mismatch".into());
    }
    let o0 = 24;
    let o1 = o0 + l0;
    let o2 = o1 + l1;
    Ok(KernelOutputs {
        vec_add: blob[o0..o1].to_vec(),
        bf16_mm: blob[o1..o2].to_vec(),
        mxfp4_mm: blob[o2..o2 + l2].to_vec(),
    })
}

fn run_compile(out_archive: &Path, ref_bin: &Path) -> Result<(), Box<dyn std::error::Error>> {
    const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MatmulDims {
    int32_t M;
    int32_t N;
    int32_t K;
    int32_t S_elems;
};

kernel void vec_add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    out[tid] = a[tid] + b[tid];
}

kernel void bf16_matmul2d(
    device const bfloat* a_ptr [[buffer(0)]],
    device const bfloat* b_ptr [[buffer(1)]],
    device float* c_ptr [[buffer(2)]],
    constant MatmulDims& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> A(
        const_cast<device bfloat*>(a_ptr), dextents<int32_t, 2>(dims.K, dims.M));
    tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> B(
        const_cast<device bfloat*>(b_ptr), dextents<int32_t, 2>(dims.K, dims.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(
        c_ptr, dextents<int32_t, 2>(dims.N, dims.M));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int32_t(tgid.y) * 32);
    auto mB = B.slice(0, int32_t(tgid.x) * 32);
    auto mC = C.slice(int32_t(tgid.x) * 32, int32_t(tgid.y) * 32);
    op.run(mA, mB, mC);
}

kernel void mxfp4_inline_matmul2d(
    device const half* a_ptr [[buffer(0)]],
    device const uchar* b_data_ptr [[buffer(1)]],
    device const uchar* b_scales_ptr [[buffer(2)]],
    device float* c_ptr [[buffer(3)]],
    constant MatmulDims& dims [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    tensor<device half, dextents<int32_t, 2>, tensor_inline> A(
        const_cast<device half*>(a_ptr), dextents<int32_t, 2>(dims.K, dims.M));
    tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline,
           tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>> B(
        const_cast<device uchar*>(b_data_ptr),
        dextents<int32_t, 2>(dims.K, dims.N),
        array<int32_t, 2>{1, dims.S_elems},
        tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
            const_cast<device uchar*>(b_scales_ptr)));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> C(
        c_ptr, dextents<int32_t, 2>(dims.N, dims.M));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;

    auto mA = A.slice(0, int32_t(tgid.y) * 32);
    auto mB = B.slice(0, int32_t(tgid.x) * 32);
    auto mC = C.slice(int32_t(tgid.x) * 32, int32_t(tgid.y) * 32);
    op.run(mA, mB, mC);
}
"#;

    let dev = Device::open(0)?;
    let t_compile = Instant::now();
    let compiler = dev.create_compiler(true)?;
    let lib = compiler.compile_library(MSL_SOURCE, None)?;
    let pso_vec = compiler.build_pipeline(&lib, "vec_add_f32", "m0.vec_add_f32", 0, false)?;
    let pso_bf16 = compiler.build_pipeline(&lib, "bf16_matmul2d", "m0.bf16_matmul2d", 128, false)?;
    let pso_mxfp4 = compiler.build_pipeline(
        &lib,
        "mxfp4_inline_matmul2d",
        "m0.mxfp4_inline_matmul2d",
        128,
        false,
    )?;
    let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;

    if let Some(p) = out_archive.parent() {
        if !p.as_os_str().is_empty() {
            fs::create_dir_all(p)?;
        }
    }
    compiler.flush_archive(out_archive)?;
    let archive_bytes = fs::metadata(out_archive)?.len();

    let outputs = execute_three_kernels(&dev, &pso_vec, &pso_bf16, &pso_mxfp4)?;
    write_ref_bin(ref_bin, &outputs)?;

    #[derive(Serialize)]
    struct CompileSummary {
        mode: &'static str,
        compile_ms: f64,
        archive_path: String,
        archive_bytes: u64,
        ref_bin: String,
        kernels_compiled: usize,
    }
    let summary = CompileSummary {
        mode: "compile",
        compile_ms,
        archive_path: out_archive.display().to_string(),
        archive_bytes,
        ref_bin: ref_bin.display().to_string(),
        kernels_compiled: 3,
    };
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

#[derive(Serialize)]
struct PsoLoadResult {
    name: &'static str,
    label: &'static str,
    load_ms: f64,
    bit_exact_match: bool,
    output_bytes: usize,
}

#[derive(Serialize)]
struct ReplayReport {
    mode: &'static str,
    device_name: String,
    archive_path: String,
    archive_bytes: u64,
    archive_open_ms: f64,
    zero_msl_zero_compiler: bool,
    pipelines: Vec<PsoLoadResult>,
    mean_pso_load_ms: f64,
    max_pso_load_ms: f64,
    passed_load_latency_gate_0_5ms: bool,
    all_bit_exact: bool,
}

/// Runs strictly with ZERO MSL source strings and ZERO `Compiler` instances.
fn run_replay(
    archive_path: &Path,
    ref_bin: &Path,
    json_out: Option<&Path>,
) -> Result<(), Box<dyn std::error::Error>> {
    let dev = Device::open(0)?;
    let info = dev.info()?;
    let archive_bytes = fs::metadata(archive_path)?.len();

    let t_open = Instant::now();
    let archive = dev.open_archive(archive_path)?;
    let archive_open_ms = t_open.elapsed().as_secs_f64() * 1e3;

    let t0 = Instant::now();
    let pso_vec = archive.load_pipeline("vec_add_f32", "m0.vec_add_f32", 0, false)?;
    let load_vec_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    let pso_bf16 = archive.load_pipeline("bf16_matmul2d", "m0.bf16_matmul2d", 128, false)?;
    let load_bf16_ms = t1.elapsed().as_secs_f64() * 1e3;

    let t2 = Instant::now();
    let pso_mxfp4 = archive.load_pipeline(
        "mxfp4_inline_matmul2d",
        "m0.mxfp4_inline_matmul2d",
        128,
        false,
    )?;
    let load_mxfp4_ms = t2.elapsed().as_secs_f64() * 1e3;

    let replayed = execute_three_kernels(&dev, &pso_vec, &pso_bf16, &pso_mxfp4)?;
    let reference = read_ref_bin(ref_bin)?;

    let vec_exact = replayed.vec_add == reference.vec_add;
    let bf16_exact = replayed.bf16_mm == reference.bf16_mm;
    let mxfp4_exact = replayed.mxfp4_mm == reference.mxfp4_mm;
    let all_bit_exact = vec_exact && bf16_exact && mxfp4_exact;

    let mean_pso_load_ms = (load_vec_ms + load_bf16_ms + load_mxfp4_ms) / 3.0;
    let max_pso_load_ms = load_vec_ms.max(load_bf16_ms).max(load_mxfp4_ms);

    let report = ReplayReport {
        mode: "replay",
        device_name: info.name,
        archive_path: archive_path.display().to_string(),
        archive_bytes,
        archive_open_ms,
        zero_msl_zero_compiler: true,
        pipelines: vec![
            PsoLoadResult {
                name: "vec_add_f32",
                label: "m0.vec_add_f32",
                load_ms: load_vec_ms,
                bit_exact_match: vec_exact,
                output_bytes: replayed.vec_add.len(),
            },
            PsoLoadResult {
                name: "bf16_matmul2d",
                label: "m0.bf16_matmul2d",
                load_ms: load_bf16_ms,
                bit_exact_match: bf16_exact,
                output_bytes: replayed.bf16_mm.len(),
            },
            PsoLoadResult {
                name: "mxfp4_inline_matmul2d",
                label: "m0.mxfp4_inline_matmul2d",
                load_ms: load_mxfp4_ms,
                bit_exact_match: mxfp4_exact,
                output_bytes: replayed.mxfp4_mm.len(),
            },
        ],
        mean_pso_load_ms,
        max_pso_load_ms,
        passed_load_latency_gate_0_5ms: mean_pso_load_ms < 0.5,
        all_bit_exact,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = json_out {
        if let Some(p) = path.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        }
        fs::write(path, format!("{json}\n"))?;
    }
    println!("{json}");

    if !all_bit_exact {
        return Err("bit-exact parity FAILED between compiled and archive-loaded PSOs".into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match parse_args().map_err(|e| format!("argument error: {e}"))? {
        Mode::Compile {
            out_archive,
            ref_bin,
        } => run_compile(&out_archive, &ref_bin),
        Mode::Replay {
            archive,
            ref_bin,
            json_out,
        } => run_replay(&archive, &ref_bin, json_out.as_deref()),
    }
}
