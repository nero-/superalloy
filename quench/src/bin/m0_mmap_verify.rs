//! M0.5 Zero-Copy 16 KiB-Aligned `mmap` + `quench_buffer_wrap_nocopy` + `MTLResidencySet`
//! + GPU Checksum + `msync(MS_INVALIDATE)` Page-Cache Release Probe.

use std::fs;
use std::path::PathBuf;
use std::ptr;
use std::time::Instant;

use serde::Serialize;
use superalloy_flux::{
    pin_current_thread_pcore, process_rss_bytes, verify_arm64_page_size, DirectFile, MappedRegion,
    PAGE_SIZE_BYTES,
};
use superalloy_quench::{ticks_to_us, ArgBinding, BarrierMode, Device, Program};

const WAVE_BYTES: usize = 2 * 1024 * 1024;

struct Args {
    size_mib: usize,
    dir: PathBuf,
    json_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut size_mib: usize = 64;
    let mut dir: PathBuf = std::env::temp_dir();
    let mut json_out: Option<PathBuf> = None;

    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--size-mib" => {
                i += 1;
                size_mib = argv
                    .get(i)
                    .ok_or("--size-mib requires a value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --size-mib: {e}"))?;
            }
            "--dir" => {
                i += 1;
                dir = PathBuf::from(argv.get(i).ok_or("--dir requires a path")?);
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(
                    argv.get(i).ok_or("--json-out requires a path")?,
                ));
            }
            "-h" | "--help" => {
                eprintln!("Usage: m0-mmap-verify [--size-mib 64] [--dir PATH] [--json-out PATH]");
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if size_mib < 2 || size_mib % 2 != 0 {
        return Err("--size-mib must be an even integer >= 2".to_string());
    }
    Ok(Args {
        size_mib,
        dir,
        json_out,
    })
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[derive(Serialize)]
struct MmapGpuReport {
    device_name: String,
    file_bytes: usize,
    page_aligned_16k: bool,
    residency_allocated_bytes: u64,
    cpu_checksum: u64,
    gpu_checksum: u64,
    checksum_exact_match: bool,
    gpu_read_us: f64,
    gpu_read_bandwidth_gb_s: f64,
    rss_before_bytes: u64,
    rss_during_gpu_bytes: u64,
    rss_after_release_bytes: u64,
    page_cache_release_ok: bool,
}

const CHECKSUM_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void sum_uint4_stride(
    device const uint4* data [[buffer(0)]],
    device ulong* partials [[buffer(1)]],
    constant ulong& count_vec4 [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid_threads [[threads_per_grid]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tgs [[threads_per_threadgroup]])
{
    ulong acc = 0;
    for (ulong idx = tid; idx < count_vec4; idx += grid_threads) {
        uint4 v = data[idx];
        acc += ulong(v.x) + ulong(v.y) + ulong(v.z) + ulong(v.w);
    }
    threadgroup ulong smem[256];
    smem[lid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tgs >> 1; s > 0; s >>= 1) {
        if (lid < s) smem[lid] += smem[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) partials[tgid] = smem[0];
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().map_err(|e| format!("argument error: {e}"))?;
    verify_arm64_page_size()?;
    pin_current_thread_pcore()?;

    let total_bytes = args.size_mib * 1024 * 1024;
    assert_eq!(total_bytes % PAGE_SIZE_BYTES, 0);

    let file_path = args.dir.join(format!(
        "superalloy_m0_mmap_gpu_{}_{}mib.bin",
        std::process::id(),
        args.size_mib
    ));
    let _cleanup = TempFileGuard(file_path.clone());

    // 1. Write deterministic weight-like payload via F_NOCACHE so file cache starts cold.
    let mut cpu_checksum: u64 = 0;
    {
        let df = DirectFile::create_readwrite(&file_path)?;
        let mut wave = vec![0u8; WAVE_BYTES];
        let n_waves = total_bytes / WAVE_BYTES;
        for w in 0..n_waves {
            for i in 0..(WAVE_BYTES / 4) {
                let v = ((w as u32).wrapping_mul(1664525))
                    ^ ((i as u32).wrapping_mul(1013904223))
                    ^ 0x1357_9BDF;
                wave[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
                cpu_checksum = cpu_checksum.wrapping_add(v as u64);
            }
            df.pwrite_exact((w * WAVE_BYTES) as u64, &wave)?;
        }
        df.sync_data()?;
    }

    let dev = Device::open(0)?;
    let info = dev.info()?;
    let queue = dev.create_queue("m0_5.queue")?;
    let alloc = dev.create_allocator("m0_5.alloc")?;
    let cb = dev.create_command_buffer("m0_5.cb")?;
    let ev = dev.create_shared_event(0)?;
    let ts_heap = dev.create_counter_heap(4, "m0_5.ts")?;
    let ts_buf = dev.alloc_buffer(64)?;

    let comp = dev.create_compiler(false)?;
    let lib = comp.compile_library(CHECKSUM_MSL, None)?;
    let pso = comp.build_pipeline(&lib, "sum_uint4_stride", "m0_5.sum_uint4", 0, false)?;

    let rss_before = process_rss_bytes()?;

    // 2. Map 16 KiB-aligned file & wrap zero-copy into Metal 4 buffer + queue MTLResidencySet
    let df_ro = DirectFile::open_readonly(&file_path)?;
    let region = MappedRegion::map_file_readonly(df_ro.as_file(), 0, total_bytes)?;
    let page_aligned_16k =
        (region.as_ptr() as usize) % PAGE_SIZE_BYTES == 0 && region.len() % PAGE_SIZE_BYTES == 0;

    let nocopy_buf = unsafe {
        dev.wrap_buffer_nocopy(region.as_void_ptr(), region.len(), None, ptr::null_mut())?
    };

    let num_groups = 1024u32;
    let partials_buf = dev.alloc_buffer((num_groups as usize) * 8)?;
    let mut count_buf = dev.alloc_buffer(16)?;
    let count_vec4 = (total_bytes / 16) as u64;
    count_buf.write_slice(&[count_vec4])?;

    let res = dev.create_residency_set(8, "m0_5.res")?;
    res.add_buffers(&[&nocopy_buf, &partials_buf, &count_buf, &ts_buf])?;
    res.commit()?;
    queue.add_residency_set(&res)?;
    let residency_allocated_bytes = res.allocated_bytes();

    let mut prog = Program::new();
    prog.push_dispatch(
        0,
        [num_groups, 1, 1],
        [256, 1, 1],
        0,
        BarrierMode::None,
        &[
            ArgBinding::buffer(0, &nocopy_buf, 0),
            ArgBinding::buffer(1, &partials_buf, 0),
            ArgBinding::buffer(2, &count_buf, 0),
        ],
    );

    let t_wall = Instant::now();
    queue.submit_program(
        &alloc,
        &[&cb],
        0,
        &[&pso],
        &prog,
        Some((&ts_heap, 0, ts_buf.gpu_address())),
        Some((&ev, 1)),
        None,
    )?;
    ev.wait(1, 30_000)?;
    let wall_us = t_wall.elapsed().as_secs_f64() * 1e6;
    let rss_during = process_rss_bytes()?;

    let partials: Vec<u64> = partials_buf.read_vec(num_groups as usize)?;
    let gpu_checksum: u64 = partials.into_iter().fold(0u64, |acc, x| acc.wrapping_add(x));
    let ts: Vec<u64> = ts_buf.read_vec(2)?;
    let gpu_read_us = if ts[1] > ts[0] {
        ticks_to_us(ts[1] - ts[0], info.timestamp_frequency_hz)
    } else {
        wall_us
    };
    let gpu_read_bandwidth_gb_s = (total_bytes as f64) / 1e9 / (gpu_read_us * 1e-6);

    // 3. Unregister residency + drop nocopy buffer + release clean page cache
    queue.remove_residency_set(&res)?;
    drop(res);
    drop(nocopy_buf);
    region.release_page_cache()?;
    let rss_after_release = process_rss_bytes()?;

    let report = MmapGpuReport {
        device_name: info.name,
        file_bytes: total_bytes,
        page_aligned_16k,
        residency_allocated_bytes,
        cpu_checksum,
        gpu_checksum,
        checksum_exact_match: gpu_checksum == cpu_checksum,
        gpu_read_us,
        gpu_read_bandwidth_gb_s,
        rss_before_bytes: rss_before,
        rss_during_gpu_bytes: rss_during,
        rss_after_release_bytes: rss_after_release,
        page_cache_release_ok: true,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(out_path) = &args.json_out {
        if let Some(p) = out_path.parent() {
            if !p.as_os_str().is_empty() {
                fs::create_dir_all(p)?;
            }
        }
        fs::write(out_path, format!("{json}\n"))?;
    }
    println!("{json}");

    if gpu_checksum != cpu_checksum {
        return Err(format!(
            "zero-copy mmap GPU checksum mismatch: cpu={cpu_checksum:#x}, gpu={gpu_checksum:#x}"
        )
        .into());
    }
    Ok(())
}
