use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use serde::Serialize;
use superalloy_flux::{
    pin_current_thread_pcore, process_rss_bytes, verify_arm64_page_size, DirectFile, HostInfo,
    MappedRegion, PAGE_SIZE_BYTES,
};

const SEQ_WAVE_BYTES: usize = 2 * 1024 * 1024; // 2 MiB waves

struct Args {
    size_mib: u64,
    random_ops: usize,
    dir: PathBuf,
    json_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut size_mib: u64 = 256;
    let mut random_ops: usize = 2048;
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
                    .parse::<u64>()
                    .map_err(|e| format!("invalid --size-mib: {e}"))?;
            }
            "--random-ops" => {
                i += 1;
                random_ops = argv
                    .get(i)
                    .ok_or("--random-ops requires a value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --random-ops: {e}"))?;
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
                eprintln!(
                    "Usage: flux-probe [--size-mib N] [--random-ops N] [--dir PATH] [--json-out PATH]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    if size_mib < 2 || size_mib % 2 != 0 {
        return Err("--size-mib must be an even integer >= 2".to_string());
    }
    if random_ops == 0 {
        return Err("--random-ops must be > 0".to_string());
    }

    Ok(Args {
        size_mib,
        random_ops,
        dir,
        json_out,
    })
}

struct TempFileGuard {
    path: PathBuf,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Serialize)]
struct SeqWaveResult {
    direction: &'static str,
    total_bytes: u64,
    wave_bytes: usize,
    elapsed_ms: f64,
    bandwidth_gb_s: f64,
    checksum: u64,
}

#[derive(Serialize)]
struct RandomGatherResult {
    workers: usize,
    block_bytes: usize,
    total_ops: usize,
    total_bytes: u64,
    elapsed_ms: f64,
    iops: f64,
    bandwidth_mb_s: f64,
    latency_us_median: f64,
    latency_us_p95: f64,
    latency_us_p99: f64,
}

#[derive(Serialize)]
struct MmapProbeResult {
    total_bytes: usize,
    page_aligned_16k: bool,
    mmap_checksum: u64,
    checksum_matches_direct_read: bool,
    scan_elapsed_ms: f64,
    scan_bandwidth_gb_s: f64,
    rss_before_bytes: u64,
    rss_after_scan_bytes: u64,
    rss_after_release_bytes: u64,
    page_cache_release_ok: bool,
}

#[derive(Serialize)]
struct FluxProbeReport {
    host: HostInfo,
    test_file_bytes: u64,
    sequential_write: SeqWaveResult,
    sequential_read: SeqWaveResult,
    random_gathers: Vec<RandomGatherResult>,
    mmap_probe: MmapProbeResult,
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn fill_wave_pattern(buf: &mut [u8], wave_idx: u64) -> u64 {
    let mut acc: u64 = 0;
    let words = buf.len() / 8;
    for i in 0..words {
        let v = (wave_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        buf[i * 8..(i + 1) * 8].copy_from_slice(&v.to_le_bytes());
        acc = acc.wrapping_add(v);
    }
    acc
}

fn checksum_u64_le(buf: &[u8]) -> u64 {
    let mut acc: u64 = 0;
    let mut chunks = buf.chunks_exact(8);
    for c in &mut chunks {
        let v = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
        acc = acc.wrapping_add(v);
    }
    acc
}

fn percentile_us(sorted_us: &[f64], p: f64) -> f64 {
    if sorted_us.is_empty() {
        return 0.0;
    }
    let idx = ((sorted_us.len() - 1) as f64 * p).round() as usize;
    sorted_us[idx.min(sorted_us.len() - 1)]
}

fn run_random_gather(
    path: &Path,
    file_bytes: u64,
    workers: usize,
    block_bytes: usize,
    total_ops: usize,
) -> Result<RandomGatherResult, String> {
    let df = Arc::new(DirectFile::open_readonly(path).map_err(|e| e.to_string())?);
    df.set_readahead(false).map_err(|e| e.to_string())?;

    let num_blocks = (file_bytes / block_bytes as u64).max(1);
    let ops_per_worker = (total_ops / workers).max(1);
    let actual_ops = ops_per_worker * workers;

    let t0 = Instant::now();
    let mut handles = Vec::with_capacity(workers);
    for w in 0..workers {
        let df_w = Arc::clone(&df);
        handles.push(thread::spawn(move || -> Result<Vec<f64>, String> {
            let _ = pin_current_thread_pcore();
            let mut rng = 0xCAFE_BABE_1234_5678u64 ^ ((w as u64 + 1) * 0x9E37_79B9_7F4A_7C15);
            let mut buf = vec![0u8; block_bytes];
            let mut lats = Vec::with_capacity(ops_per_worker);
            for _ in 0..ops_per_worker {
                let blk = xorshift64(&mut rng) % num_blocks;
                let off = blk * block_bytes as u64;
                let op_t0 = Instant::now();
                df_w.pread_exact(off, &mut buf).map_err(|e| e.to_string())?;
                lats.push(op_t0.elapsed().as_secs_f64() * 1e6);
            }
            Ok(lats)
        }));
    }

    let mut all_lats = Vec::with_capacity(actual_ops);
    for h in handles {
        let lats = h
            .join()
            .map_err(|_| "worker thread panicked".to_string())??;
        all_lats.extend_from_slice(&lats);
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    all_lats.sort_by(|a, b| a.total_cmp(b));

    let total_bytes = (actual_ops as u64) * (block_bytes as u64);
    Ok(RandomGatherResult {
        workers,
        block_bytes,
        total_ops: actual_ops,
        total_bytes,
        elapsed_ms: elapsed_s * 1e3,
        iops: (actual_ops as f64) / elapsed_s,
        bandwidth_mb_s: (total_bytes as f64) / (1024.0 * 1024.0) / elapsed_s,
        latency_us_median: percentile_us(&all_lats, 0.50),
        latency_us_p95: percentile_us(&all_lats, 0.95),
        latency_us_p99: percentile_us(&all_lats, 0.99),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().map_err(|e| format!("argument error: {e}"))?;
    verify_arm64_page_size()?;
    pin_current_thread_pcore()?;
    let host = HostInfo::probe()?;

    let total_bytes = args.size_mib * 1024 * 1024;
    let file_path = args.dir.join(format!(
        "superalloy_flux_probe_{}_{}mib.bin",
        std::process::id(),
        args.size_mib
    ));
    let _cleanup = TempFileGuard {
        path: file_path.clone(),
    };

    // 1. Sequential 2 MiB F_NOCACHE write wave
    let mut wave_buf = vec![0u8; SEQ_WAVE_BYTES];
    let num_waves = (total_bytes / SEQ_WAVE_BYTES as u64) as usize;
    let write_res = {
        let df = DirectFile::create_readwrite(&file_path)?;
        let mut write_checksum: u64 = 0;
        let t0 = Instant::now();
        for w in 0..num_waves {
            write_checksum = write_checksum.wrapping_add(fill_wave_pattern(&mut wave_buf, w as u64));
            df.pwrite_exact((w * SEQ_WAVE_BYTES) as u64, &wave_buf)?;
        }
        df.sync_data()?;
        let elapsed_s = t0.elapsed().as_secs_f64();
        SeqWaveResult {
            direction: "write",
            total_bytes,
            wave_bytes: SEQ_WAVE_BYTES,
            elapsed_ms: elapsed_s * 1e3,
            bandwidth_gb_s: (total_bytes as f64) / 1e9 / elapsed_s,
            checksum: write_checksum,
        }
    };

    // 2. Sequential 2 MiB F_NOCACHE read wave
    let read_res = {
        let df = DirectFile::open_readonly(&file_path)?;
        let mut read_checksum: u64 = 0;
        let t0 = Instant::now();
        for w in 0..num_waves {
            df.pread_exact((w * SEQ_WAVE_BYTES) as u64, &mut wave_buf)?;
            read_checksum = read_checksum.wrapping_add(checksum_u64_le(&wave_buf));
        }
        let elapsed_s = t0.elapsed().as_secs_f64();
        if read_checksum != write_res.checksum {
            return Err(format!(
                "F_NOCACHE read checksum mismatch: wrote {:#x}, read {:#x}",
                write_res.checksum, read_checksum
            )
            .into());
        }
        SeqWaveResult {
            direction: "read",
            total_bytes,
            wave_bytes: SEQ_WAVE_BYTES,
            elapsed_ms: elapsed_s * 1e3,
            bandwidth_gb_s: (total_bytes as f64) / 1e9 / elapsed_s,
            checksum: read_checksum,
        }
    };

    // 3. 1/2/4-worker 16 KiB and 64 KiB random F_NOCACHE gathers
    let mut random_gathers = Vec::new();
    for &block_bytes in &[16 * 1024usize, 64 * 1024usize] {
        for &workers in &[1usize, 2usize, 4usize] {
            let r = run_random_gather(&file_path, total_bytes, workers, block_bytes, args.random_ops)
                .map_err(|e| format!("random gather failed: {e}"))?;
            random_gathers.push(r);
        }
    }

    // 4. 16 KiB-aligned mmap + sequential checksum + page-cache drop
    let mmap_probe = {
        let rss_before = process_rss_bytes()?;
        let df = DirectFile::open_readonly(&file_path)?;
        let region = MappedRegion::map_file_readonly(df.as_file(), 0, total_bytes as usize)?;
        region.advise_sequential()?;
        let page_aligned_16k = (region.as_ptr() as usize) % PAGE_SIZE_BYTES == 0
            && region.len() % PAGE_SIZE_BYTES == 0;

        let t0 = Instant::now();
        let mmap_checksum = checksum_u64_le(region.as_slice());
        let scan_s = t0.elapsed().as_secs_f64();
        let rss_after_scan = process_rss_bytes()?;

        region.release_page_cache()?;
        let rss_after_release = process_rss_bytes()?;

        if mmap_checksum != read_res.checksum {
            return Err(format!(
                "mmap checksum mismatch: expected {:#x}, got {:#x}",
                read_res.checksum, mmap_checksum
            )
            .into());
        }

        MmapProbeResult {
            total_bytes: region.len(),
            page_aligned_16k,
            mmap_checksum,
            checksum_matches_direct_read: mmap_checksum == read_res.checksum,
            scan_elapsed_ms: scan_s * 1e3,
            scan_bandwidth_gb_s: (region.len() as f64) / 1e9 / scan_s,
            rss_before_bytes: rss_before,
            rss_after_scan_bytes: rss_after_scan,
            rss_after_release_bytes: rss_after_release,
            page_cache_release_ok: true,
        }
    };

    let report = FluxProbeReport {
        host,
        test_file_bytes: total_bytes,
        sequential_write: write_res,
        sequential_read: read_res,
        random_gathers,
        mmap_probe,
    };

    let json = serde_json::to_string_pretty(&report)?;
    if let Some(out_path) = &args.json_out {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(out_path, format!("{json}\n"))?;
    }
    println!("{json}");

    Ok(())
}
