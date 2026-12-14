//! M0.4 1,000-Dispatch Synthetic Transformer Step Shootout.
//!
//! Compares `quench_submit_program` (`CB_SPLIT in {0, 250, 500}` across 2 pipelined
//! `MTL4CommandAllocator`s + `MTLSharedEvent`) vs `MTLIndirectCommandBuffer`
//! (`optimizeIndirectCommandBuffer:` + `execute_icb`).
//!
//! Measures:
//! - Host CPU encode + commit latency µs/step (median, p95, p99, mean)
//! - GPU step execution duration µs via `MTL4CounterHeap`
//! - GPU inter-step idle gap µs (`next_start - prev_end`) via `MTL4CounterHeap`
//! - Memory RSS + `MTLDevice.currentAllocatedSize` + allocator heap drift from
//!   baseline iter (100, or iters/2 when iters < 200) to final iter (`0 B` gate).

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use serde::Serialize;
use superalloy_flux::{pin_current_thread_pcore, process_rss_bytes};
use superalloy_quench::{
    ticks_to_us, ArgBinding, BarrierMode, Buffer, CommandAllocator, CommandBuffer, CounterHeap,
    Device, DeviceInfo, IcbBatch, Pipeline, Program, Queue, SharedEvent,
};

struct Args {
    iters: usize,
    warmup: usize,
    n_ops: usize,
    json_out: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut iters: usize = 10_000;
    let mut warmup: usize = 50;
    let mut n_ops: usize = 1_000;
    let mut json_out: Option<PathBuf> = None;

    let argv: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < argv.len() {
        match argv[i].as_str() {
            "--iters" => {
                i += 1;
                iters = argv
                    .get(i)
                    .ok_or("--iters requires a value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --iters: {e}"))?;
            }
            "--warmup" => {
                i += 1;
                warmup = argv
                    .get(i)
                    .ok_or("--warmup requires a value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --warmup: {e}"))?;
            }
            "--ops" => {
                i += 1;
                n_ops = argv
                    .get(i)
                    .ok_or("--ops requires a value")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ops: {e}"))?;
            }
            "--json-out" => {
                i += 1;
                json_out = Some(PathBuf::from(
                    argv.get(i).ok_or("--json-out requires a path")?,
                ));
            }
            "-h" | "--help" => {
                eprintln!(
                    "Usage: m0-dispatch-shootout [--iters 10000] [--warmup 50] [--ops 1000] [--json-out PATH]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    if iters < 20 {
        return Err("--iters must be >= 20".to_string());
    }
    if n_ops == 0 {
        return Err("--ops must be > 0".to_string());
    }
    Ok(Args {
        iters,
        warmup,
        n_ops,
        json_out,
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Serialize)]
struct ArmMetrics {
    name: String,
    mode: &'static str,
    cb_split: u32,
    ops_per_step: usize,
    iters: usize,
    host_encode_us_median: f64,
    host_encode_us_p95: f64,
    host_encode_us_p99: f64,
    host_encode_us_mean: f64,
    gpu_step_us_median: f64,
    gpu_step_us_p95: f64,
    gpu_inter_step_gap_us_median: f64,
    gpu_inter_step_gap_us_p95: f64,
    drift_baseline_iter: usize,
    rss_baseline_bytes: u64,
    rss_end_bytes: u64,
    rss_drift_bytes: i64,
    metal_alloc_baseline_bytes: u64,
    metal_alloc_end_bytes: u64,
    metal_alloc_drift_bytes: i64,
    cmd_alloc_baseline_bytes: u64,
    cmd_alloc_end_bytes: u64,
    cmd_alloc_drift_bytes: i64,
    passes_encode_gate_150us: bool,
    passes_gap_gate_100us: bool,
    passes_zero_drift_gate: bool,
}

#[derive(Serialize)]
struct ShootoutReport {
    device: DeviceInfo,
    ops_per_step: usize,
    iters: usize,
    warmup: usize,
    arms: Vec<ArmMetrics>,
    winner_arm: String,
    winner_passes_all_gates: bool,
}

const SYNTHETIC_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void synth_norm(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    y[tid] = x[tid] * w[tid] + 1.0e-5f;
}

kernel void synth_proj(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    y[tid] = fma(x[tid], w[tid], 0.001f);
}

kernel void synth_act(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    float v = a[tid];
    y[tid] = (v / (1.0f + exp(-v))) * b[tid];
}

kernel void synth_resid(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* y [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    y[tid] = a[tid] + b[tid];
}
"#;

#[inline]
fn read_two_u64(buf: &Buffer) -> [u64; 2] {
    let mut ts = [0u64; 2];
    // SAFETY: ts_bufs are allocated with 64 bytes >= 16 bytes; GPU fence has already completed.
    unsafe {
        std::ptr::copy_nonoverlapping(buf.contents_ptr(), ts.as_mut_ptr().cast::<u8>(), 16);
    }
    ts
}

#[allow(clippy::too_many_arguments)]
fn run_direct_arm(
    dev: &Device,
    queue: &Queue,
    info: &DeviceInfo,
    allocs: &[CommandAllocator; 2],
    cbs: &[Vec<CommandBuffer>; 2],
    ev: &SharedEvent,
    seq: &mut u64,
    ts_heap: &CounterHeap,
    ts_bufs: &[Buffer; 2],
    pipelines: &[&Pipeline],
    program: &Program,
    cb_split: u32,
    warmup: usize,
    iters: usize,
) -> Result<ArmMetrics, Box<dyn std::error::Error>> {
    let cb_ptrs: [Vec<*mut superalloy_quench::ffi::QuenchCmdBuf>; 2] = [
        cbs[0].iter().map(|c| c.raw_ptr()).collect(),
        cbs[1].iter().map(|c| c.raw_ptr()).collect(),
    ];
    let pso_ptrs: Vec<*mut superalloy_quench::ffi::QuenchPipeline> =
        pipelines.iter().map(|p| p.raw_ptr()).collect();

    let mut frame_fences = [0u64; 2];

    // Warmup
    for i in 0..warmup {
        let frame = i & 1;
        if frame_fences[frame] != 0 {
            ev.wait(frame_fences[frame], 30_000)?;
            allocs[frame].reset()?;
        }
        *seq += 1;
        let next_seq = *seq;
        queue.submit_program_raw(
            &allocs[frame],
            &cb_ptrs[frame],
            cb_split,
            &pso_ptrs,
            program,
            Some((ts_heap, (frame as u32) * 2, ts_bufs[frame].gpu_address())),
            Some((ev, next_seq)),
            None,
        )?;
        frame_fences[frame] = next_seq;
    }
    for &f in &frame_fences {
        if f != 0 {
            ev.wait(f, 30_000)?;
        }
    }
    allocs[0].reset()?;
    allocs[1].reset()?;
    frame_fences = [0u64; 2];

    let drift_baseline_iter = 100usize.min(iters / 2);
    let mut rss_base = 0u64;
    let mut metal_base = 0u64;
    let mut cmd_base = 0u64;

    // Pre-touch all timing vectors before the timed loop so zero demand-paging occurs during measurement.
    let mut host_encode_us = vec![0.0f64; iters];
    let mut gpu_step_us = vec![0.0f64; iters];
    let mut gpu_gap_us = vec![0.0f64; iters];
    let mut gpu_step_len = 0usize;
    let mut gpu_gap_len = 0usize;
    let mut prev_end_tick: Option<u64> = None;

    for i in 0..iters {
        let frame = i & 1;
        if frame_fences[frame] != 0 {
            ev.wait(frame_fences[frame], 30_000)?;
            let ts = read_two_u64(&ts_bufs[frame]);
            if ts[1] >= ts[0] {
                gpu_step_us[gpu_step_len] = ticks_to_us(ts[1] - ts[0], info.timestamp_frequency_hz);
                gpu_step_len += 1;
            }
            if let Some(prev_end) = prev_end_tick {
                if ts[0] >= prev_end {
                    gpu_gap_us[gpu_gap_len] =
                        ticks_to_us(ts[0] - prev_end, info.timestamp_frequency_hz);
                    gpu_gap_len += 1;
                }
            }
            prev_end_tick = Some(ts[1]);
            allocs[frame].reset()?;
        }

        if i == drift_baseline_iter {
            rss_base = process_rss_bytes()?;
            metal_base = dev.info()?.current_allocated_bytes;
            cmd_base = allocs[0].allocated_bytes() + allocs[1].allocated_bytes();
        }

        *seq += 1;
        let next_seq = *seq;
        let t0 = Instant::now();
        queue.submit_program_raw(
            &allocs[frame],
            &cb_ptrs[frame],
            cb_split,
            &pso_ptrs,
            program,
            Some((ts_heap, (frame as u32) * 2, ts_bufs[frame].gpu_address())),
            Some((ev, next_seq)),
            None,
        )?;
        host_encode_us[i] = t0.elapsed().as_secs_f64() * 1e6;
        frame_fences[frame] = next_seq;
    }

    // Drain remaining 2 inflight frames in submission order
    let mut remaining: [(usize, u64); 2] = [(0, frame_fences[0]), (1, frame_fences[1])];
    if remaining[0].1 > remaining[1].1 {
        remaining.swap(0, 1);
    }
    for (frame, fence) in remaining {
        if fence == 0 {
            continue;
        }
        ev.wait(fence, 30_000)?;
        let ts = read_two_u64(&ts_bufs[frame]);
        if ts[1] >= ts[0] && gpu_step_len < gpu_step_us.len() {
            gpu_step_us[gpu_step_len] = ticks_to_us(ts[1] - ts[0], info.timestamp_frequency_hz);
            gpu_step_len += 1;
        }
        if let Some(prev_end) = prev_end_tick {
            if ts[0] >= prev_end && gpu_gap_len < gpu_gap_us.len() {
                gpu_gap_us[gpu_gap_len] =
                    ticks_to_us(ts[0] - prev_end, info.timestamp_frequency_hz);
                gpu_gap_len += 1;
            }
        }
        prev_end_tick = Some(ts[1]);
        allocs[frame].reset()?;
    }

    let rss_end = process_rss_bytes()?;
    let metal_end = dev.info()?.current_allocated_bytes;
    let cmd_end = allocs[0].allocated_bytes() + allocs[1].allocated_bytes();

    gpu_step_us.truncate(gpu_step_len);
    gpu_gap_us.truncate(gpu_gap_len);

    host_encode_us.sort_by(|a, b| a.total_cmp(b));
    gpu_step_us.sort_by(|a, b| a.total_cmp(b));
    gpu_gap_us.sort_by(|a, b| a.total_cmp(b));

    let enc_med = percentile(&host_encode_us, 0.50);
    let enc_mean = host_encode_us.iter().sum::<f64>() / (host_encode_us.len().max(1) as f64);
    let gap_med = percentile(&gpu_gap_us, 0.50);
    let rss_drift = (rss_end as i64) - (rss_base as i64);
    let metal_drift = (metal_end as i64) - (metal_base as i64);
    let cmd_drift = (cmd_end as i64) - (cmd_base as i64);

    Ok(ArmMetrics {
        name: format!("direct_cb_split_{cb_split}"),
        mode: "direct_mtl4",
        cb_split,
        ops_per_step: program.len(),
        iters,
        host_encode_us_median: enc_med,
        host_encode_us_p95: percentile(&host_encode_us, 0.95),
        host_encode_us_p99: percentile(&host_encode_us, 0.99),
        host_encode_us_mean: enc_mean,
        gpu_step_us_median: percentile(&gpu_step_us, 0.50),
        gpu_step_us_p95: percentile(&gpu_step_us, 0.95),
        gpu_inter_step_gap_us_median: gap_med,
        gpu_inter_step_gap_us_p95: percentile(&gpu_gap_us, 0.95),
        drift_baseline_iter,
        rss_baseline_bytes: rss_base,
        rss_end_bytes: rss_end,
        rss_drift_bytes: rss_drift,
        metal_alloc_baseline_bytes: metal_base,
        metal_alloc_end_bytes: metal_end,
        metal_alloc_drift_bytes: metal_drift,
        cmd_alloc_baseline_bytes: cmd_base,
        cmd_alloc_end_bytes: cmd_end,
        cmd_alloc_drift_bytes: cmd_drift,
        passes_encode_gate_150us: enc_med < 150.0,
        passes_gap_gate_100us: gap_med < 100.0,
        passes_zero_drift_gate: metal_drift == 0 && cmd_drift == 0,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_icb_arm(
    dev: &Device,
    queue: &Queue,
    info: &DeviceInfo,
    allocs: &[CommandAllocator; 2],
    cbs: &[CommandBuffer; 2],
    ev: &SharedEvent,
    seq: &mut u64,
    ts_heap: &CounterHeap,
    ts_bufs: &[Buffer; 2],
    icb: &superalloy_quench::IndirectCommandBuffer,
    n_ops: usize,
    warmup: usize,
    iters: usize,
) -> Result<ArmMetrics, Box<dyn std::error::Error>> {
    let mut frame_fences = [0u64; 2];

    for i in 0..warmup {
        let frame = i & 1;
        if frame_fences[frame] != 0 {
            ev.wait(frame_fences[frame], 30_000)?;
            allocs[frame].reset()?;
        }
        *seq += 1;
        let next_seq = *seq;
        queue.execute_icb(
            &allocs[frame],
            &cbs[frame],
            icb,
            0,
            n_ops as u32,
            Some((ts_heap, (frame as u32) * 2, ts_bufs[frame].gpu_address())),
            Some((ev, next_seq)),
            None,
        )?;
        frame_fences[frame] = next_seq;
    }
    for &f in &frame_fences {
        if f != 0 {
            ev.wait(f, 30_000)?;
        }
    }
    allocs[0].reset()?;
    allocs[1].reset()?;
    frame_fences = [0u64; 2];

    let drift_baseline_iter = 100usize.min(iters / 2);
    let mut rss_base = 0u64;
    let mut metal_base = 0u64;
    let mut cmd_base = 0u64;

    let mut host_encode_us = vec![0.0f64; iters];
    let mut gpu_step_us = vec![0.0f64; iters];
    let mut gpu_gap_us = vec![0.0f64; iters];
    let mut gpu_step_len = 0usize;
    let mut gpu_gap_len = 0usize;
    let mut prev_end_tick: Option<u64> = None;

    for i in 0..iters {
        let frame = i & 1;
        if frame_fences[frame] != 0 {
            ev.wait(frame_fences[frame], 30_000)?;
            let ts = read_two_u64(&ts_bufs[frame]);
            if ts[1] >= ts[0] {
                gpu_step_us[gpu_step_len] = ticks_to_us(ts[1] - ts[0], info.timestamp_frequency_hz);
                gpu_step_len += 1;
            }
            if let Some(prev_end) = prev_end_tick {
                if ts[0] >= prev_end {
                    gpu_gap_us[gpu_gap_len] =
                        ticks_to_us(ts[0] - prev_end, info.timestamp_frequency_hz);
                    gpu_gap_len += 1;
                }
            }
            prev_end_tick = Some(ts[1]);
            allocs[frame].reset()?;
        }

        if i == drift_baseline_iter {
            rss_base = process_rss_bytes()?;
            metal_base = dev.info()?.current_allocated_bytes;
            cmd_base = allocs[0].allocated_bytes() + allocs[1].allocated_bytes();
        }

        *seq += 1;
        let next_seq = *seq;
        let t0 = Instant::now();
        queue.execute_icb(
            &allocs[frame],
            &cbs[frame],
            icb,
            0,
            n_ops as u32,
            Some((ts_heap, (frame as u32) * 2, ts_bufs[frame].gpu_address())),
            Some((ev, next_seq)),
            None,
        )?;
        host_encode_us[i] = t0.elapsed().as_secs_f64() * 1e6;
        frame_fences[frame] = next_seq;
    }

    let mut remaining: [(usize, u64); 2] = [(0, frame_fences[0]), (1, frame_fences[1])];
    if remaining[0].1 > remaining[1].1 {
        remaining.swap(0, 1);
    }
    for (frame, fence) in remaining {
        if fence == 0 {
            continue;
        }
        ev.wait(fence, 30_000)?;
        let ts = read_two_u64(&ts_bufs[frame]);
        if ts[1] >= ts[0] && gpu_step_len < gpu_step_us.len() {
            gpu_step_us[gpu_step_len] = ticks_to_us(ts[1] - ts[0], info.timestamp_frequency_hz);
            gpu_step_len += 1;
        }
        if let Some(prev_end) = prev_end_tick {
            if ts[0] >= prev_end && gpu_gap_len < gpu_gap_us.len() {
                gpu_gap_us[gpu_gap_len] =
                    ticks_to_us(ts[0] - prev_end, info.timestamp_frequency_hz);
                gpu_gap_len += 1;
            }
        }
        prev_end_tick = Some(ts[1]);
        allocs[frame].reset()?;
    }

    let rss_end = process_rss_bytes()?;
    let metal_end = dev.info()?.current_allocated_bytes;
    let cmd_end = allocs[0].allocated_bytes() + allocs[1].allocated_bytes();

    gpu_step_us.truncate(gpu_step_len);
    gpu_gap_us.truncate(gpu_gap_len);

    host_encode_us.sort_by(|a, b| a.total_cmp(b));
    gpu_step_us.sort_by(|a, b| a.total_cmp(b));
    gpu_gap_us.sort_by(|a, b| a.total_cmp(b));

    let enc_med = percentile(&host_encode_us, 0.50);
    let enc_mean = host_encode_us.iter().sum::<f64>() / (host_encode_us.len().max(1) as f64);
    let gap_med = percentile(&gpu_gap_us, 0.50);
    let rss_drift = (rss_end as i64) - (rss_base as i64);
    let metal_drift = (metal_end as i64) - (metal_base as i64);
    let cmd_drift = (cmd_end as i64) - (cmd_base as i64);

    Ok(ArmMetrics {
        name: "icb_optimized".to_string(),
        mode: "icb",
        cb_split: 0,
        ops_per_step: n_ops,
        iters,
        host_encode_us_median: enc_med,
        host_encode_us_p95: percentile(&host_encode_us, 0.95),
        host_encode_us_p99: percentile(&host_encode_us, 0.99),
        host_encode_us_mean: enc_mean,
        gpu_step_us_median: percentile(&gpu_step_us, 0.50),
        gpu_step_us_p95: percentile(&gpu_step_us, 0.95),
        gpu_inter_step_gap_us_median: gap_med,
        gpu_inter_step_gap_us_p95: percentile(&gpu_gap_us, 0.95),
        drift_baseline_iter,
        rss_baseline_bytes: rss_base,
        rss_end_bytes: rss_end,
        rss_drift_bytes: rss_drift,
        metal_alloc_baseline_bytes: metal_base,
        metal_alloc_end_bytes: metal_end,
        metal_alloc_drift_bytes: metal_drift,
        cmd_alloc_baseline_bytes: cmd_base,
        cmd_alloc_end_bytes: cmd_end,
        cmd_alloc_drift_bytes: cmd_drift,
        passes_encode_gate_150us: enc_med < 150.0,
        passes_gap_gate_100us: gap_med < 100.0,
        passes_zero_drift_gate: metal_drift == 0 && cmd_drift == 0,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().map_err(|e| format!("argument error: {e}"))?;
    pin_current_thread_pcore()?;

    let dev = Device::open(0)?;
    let info = dev.info()?;
    let queue = dev.create_queue("m0_4.queue")?;
    let ev = dev.create_shared_event(0)?;
    let ts_heap = dev.create_counter_heap(8, "m0_4.ts")?;

    let comp = dev.create_compiler(false)?;
    let lib = comp.compile_library(SYNTHETIC_MSL, None)?;
    let p_norm = comp.build_pipeline(&lib, "synth_norm", "m0_4.norm", 0, true)?;
    let p_proj = comp.build_pipeline(&lib, "synth_proj", "m0_4.proj", 0, true)?;
    let p_act = comp.build_pipeline(&lib, "synth_act", "m0_4.act", 0, true)?;
    let p_resid = comp.build_pipeline(&lib, "synth_resid", "m0_4.resid", 0, true)?;
    let pipelines: [&Pipeline; 4] = [&p_norm, &p_proj, &p_act, &p_resid];

    // Ping-pong activation + weight buffers sized to fit comfortably in L2/SLC so dispatch
    // overhead & inter-step gaps are clearly exposed.
    let elems = 4096usize;
    let buf_bytes = elems * 4;
    let mut act_a = dev.alloc_buffer(buf_bytes)?;
    let mut act_b = dev.alloc_buffer(buf_bytes)?;
    let mut w_buf = dev.alloc_buffer(buf_bytes)?;
    act_a.write_slice(&vec![0.5f32; elems])?;
    act_b.write_slice(&vec![0.25f32; elems])?;
    w_buf.write_slice(&vec![0.999f32; elems])?;

    let ts_bufs = [dev.alloc_buffer(64)?, dev.alloc_buffer(64)?];

    // Build synthetic 1,000-op transformer Program (realistic barriers + rotating kernels)
    let mut program = Program::with_capacity(args.n_ops, args.n_ops * 3);
    let mut icb_batch = IcbBatch::with_capacity(args.n_ops, args.n_ops * 3);
    let grid = [(elems / 256) as u32, 1, 1];
    let tg = [256u32, 1, 1];

    for op_i in 0..args.n_ops {
        let pso_idx = (op_i % 4) as u32;
        let (src0, src1, dst) = if op_i % 2 == 0 {
            (&act_a, &w_buf, &act_b)
        } else {
            (&act_b, &w_buf, &act_a)
        };
        let barrier = if op_i > 0 {
            BarrierMode::DeviceFlush
        } else {
            BarrierMode::None
        };
        program.push_dispatch(
            pso_idx,
            grid,
            tg,
            0,
            barrier,
            &[
                ArgBinding::buffer(0, src0, 0),
                ArgBinding::buffer(1, src1, 0),
                ArgBinding::buffer(2, dst, 0),
            ],
        );
        icb_batch.push_dispatch(
            op_i as u32,
            pipelines[pso_idx as usize],
            grid,
            tg,
            0,
            barrier,
            &[(0, src0, 0), (1, src1, 0), (2, dst, 0)],
        );
    }

    let icb = dev.create_icb(args.n_ops as u32, 4, false, false)?;
    icb.encode(&icb_batch)?;

    let res = dev.create_residency_set(16, "m0_4.res")?;
    res.add_buffers(&[&act_a, &act_b, &w_buf, &ts_bufs[0], &ts_bufs[1]])?;
    res.add_pipelines(&pipelines)?;
    res.add_icbs(&[&icb])?;
    res.commit()?;
    queue.add_residency_set(&res)?;

    let allocs = [
        dev.create_allocator("m0_4.alloc0")?,
        dev.create_allocator("m0_4.alloc1")?,
    ];
    let max_cbs = ((args.n_ops + 249) / 250).max(4);
    let mut cbs0 = Vec::with_capacity(max_cbs);
    let mut cbs1 = Vec::with_capacity(max_cbs);
    for idx in 0..max_cbs {
        cbs0.push(dev.create_command_buffer(&format!("m0_4.f0.cb{idx}"))?);
        cbs1.push(dev.create_command_buffer(&format!("m0_4.f1.cb{idx}"))?);
    }
    let cb_sets = [cbs0, cbs1];

    let mut seq = 0u64;

    // Optimize ICB once before timing
    seq += 1;
    queue.optimize_icb(&allocs[0], &cb_sets[0][0], &icb, 0, args.n_ops as u32, Some((&ev, seq)))?;
    ev.wait(seq, 10_000)?;
    allocs[0].reset()?;

    let mut arms = Vec::new();
    for &split in &[0u32, 250u32, 500u32] {
        let arm = run_direct_arm(
            &dev,
            &queue,
            &info,
            &allocs,
            &cb_sets,
            &ev,
            &mut seq,
            &ts_heap,
            &ts_bufs,
            &pipelines,
            &program,
            split,
            args.warmup,
            args.iters,
        )?;
        arms.push(arm);
    }

    let icb_cbs = [
        dev.create_command_buffer("m0_4.icb0")?,
        dev.create_command_buffer("m0_4.icb1")?,
    ];
    let icb_arm = run_icb_arm(
        &dev,
        &queue,
        &info,
        &allocs,
        &icb_cbs,
        &ev,
        &mut seq,
        &ts_heap,
        &ts_bufs,
        &icb,
        args.n_ops,
        args.warmup,
        args.iters,
    )?;
    arms.push(icb_arm);

    let winner = arms
        .iter()
        .min_by(|a, b| a.host_encode_us_median.total_cmp(&b.host_encode_us_median))
        .unwrap();
    let winner_passes_all_gates = winner.passes_encode_gate_150us
        && winner.passes_gap_gate_100us
        && winner.passes_zero_drift_gate;

    let report = ShootoutReport {
        device: info,
        ops_per_step: args.n_ops,
        iters: args.iters,
        warmup: args.warmup,
        winner_arm: winner.name.clone(),
        winner_passes_all_gates,
        arms,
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
    Ok(())
}
