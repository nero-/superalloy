# Milestone M0 Roofline & Metal 4 Verification Report — Apple M5 Pro (macOS 27.2.1)

**Date:** 2026-12-14  
**Host:** `Mac17,9` — Apple M5 Pro (18-core CPU: 6 P-cores + 12 E-cores; 20-core GPU; 64 GiB unified memory; `51.84 GiB` `recommendedMaxWorkingSetSize`; `24 MHz` GPU timestamp counter)  
**OS / SDK:** `macOS 27.2.1` (`26B131`), Metal 4 (`MTLGPUFamilyMetal4 = true`, `MTLGPUFamilyApple10 = true`, `supportsPlacementSparse = true`), MSL 4.1 (`MTLLanguageVersion4_1`)  
**Protocol:** All timed GPU and NVMe measurements were executed **serially on an idle machine** under `caffeinate -i`. Raw JSON receipts live in `research/m0_raw/` and `research/m0-m5pro-roofline.json`.

---

## Executive Verdict: **ALL M0 GATES PASSED (M0.1 – M0.5)**

| Gate | Requirement (`PLAN.md §7.3`) | Measured Result on M5 Pro | Verdict |
|---|---|---|---|
| **M0.1** | Authoritative streaming UMA BW (`64 MiB – 4 GiB`, queue `MTLResidencySet`) | **297.9 GB/s read** (`298.7` max = 97.3% of 307 GB/s spec), **279.0 GB/s copy**, **252.4 GB/s write** | **PASS** |
| **M0.2** | 8-path `matmul2d` + `qmv4` roofline (`1,976` configs) + 4-artifact gate | **269/269** gate checks PASS (`|x|=1e5` BF16 outliers, `K=2880→3072` `scale_stride=96 B`, poisoned buffers); **`63.84 TOPS` INT8**, **`32.63 TF` BF16**, **`23.64 net TF` `half×MXFP4` inline**, **`275.1 GB/s` `qmv4_qa8`** | **PASS** |
| **M0.3** | Separate-process zero-MSL, zero-JIT `MTL4Archive` load (`< 0.5 ms`, bit-exact) | **`0.093 ms` mean PSO load** (`26.1 µs` for `UE8M0` MXFP4 `matmul2d`, `38.5 µs` BF16), **100% bit-exact**, `zero_msl_zero_compiler: true` | **PASS** |
| **M0.4** | 1,000-dispatch shootout (`10,000` iters): `< 150 µs` encode, `< 100 µs` GPU gap, `0 B` drift | `direct_cb_split_250`: **`129.8 µs` encode / `24.4 µs` gap / `828.7 µs` GPU step**; `icb_optimized`: **`21.25 µs` encode / `26.5 µs` gap / `950.5 µs` GPU step**; **`0 B` Metal & allocator drift** on all arms | **PASS** |
| **M0.5** | `F_NOCACHE` NVMe waves/IOPS + 16 KiB zero-copy `mmap` GPU checksum & page-cache release | **`10.82 GB/s` seq read**, **`6.84 GB/s` seq write**, **`58,008 IOPS` (16 KiB, 4 workers)**, **`211.8 GB/s` zero-copy GPU `mmap` read**, exact checksum, **100% RSS page-cache drop** (`1028.6 MiB → 4.56 MiB`) | **PASS** |

---

## M0.1 — Streaming UMA Bandwidth Ceilings

Queue-level `MTLResidencySet` over `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`, 10 warmup + 100 `MTL4CounterHeapTypeTimestamp` timed iterations:

| Op | 64 MiB (Med / Max) | 256 MiB (Med / Max) | 1 GiB (Med / Max) | 4 GiB (Med / Max) |
|---|---:|---:|---:|---:|
| **Read (`uint4`)** | 295.0 / 297.6 GB/s | **297.9 / 298.7 GB/s** | 289.0 / 297.6 GB/s | 267.0 / 286.8 GB/s |
| **Copy (`A → B`)** | **279.0 / 279.8 GB/s** | 275.9 / 276.8 GB/s | 270.9 / 272.2 GB/s | 270.0 / 270.5 GB/s |
| **Write (`uint4`)** | 226.2 / 262.9 GB/s | **252.4 / 253.9 GB/s** | 219.5 / 246.6 GB/s | 200.1 / 203.0 GB/s |

**Authoritative M5 Pro denominators:** `BW_read = 297.9 GB/s` (256 MiB) / `289.0 GB/s` (1 GiB); `BW_copy = 275.9 GB/s`; `BW_write = 252.4 GB/s`.

---

## M0.2 — 8-Path `matmul2d` & `qmv4` Roofline (`1,976` Measured Points)

### Peak Net Compute Throughput (Including Activation Pre-Pass)

| Path | Best Tile | Peak Shape `(M, N, K)` | Kernel TF/TOPS | Net E2E TF/TOPS | % of BF16 Peak |
|---|---|---|---:|---:|---:|
| **`p3_int8`** (`int8 × int8 → int32`) | `128×64` | `4096 × 11008 × 4096` | **63.84 TOPS** | **63.84 TOPS** | **195.6%** |
| **`p1_bf16`** (`bfloat × bfloat → float`) | `128×64` | `2048 × 11008 × 4096` | **32.63 TF** | **32.63 TF** | **100.0%** |
| **`p2_fp16`** (`half × half → float`) | `128×64` | `2048 × 11008 × 4096` | **32.62 TF** | **32.62 TF** | **100.0%** |
| **`p5b_bf16_int4_tgd`** (TG-dequant INT4 → long-K BF16) | `128×64` | `512 × 5120 × 5120` | 25.58 TF | **25.58 TF** | **78.4%** |
| **`p6b_mxfp4_a16_inl`** (`half × MXFP4 UE8M0` inline + $2^e$ scale) | `64×64` | `512 × 11008 × 4096` | 24.07 TF | **23.64 TF** | **72.4%** |
| **`p6a_mxfp4_a16_hdl`** (`half × MXFP4 UE8M0` `MTLTensor` handle) | `64×32` | `512 × 11008 × 4096` | 23.22 TF | **22.82 TF** | **69.9%** |
| **`p8_mxfp8_a8`** (`MXFP8 × MXFP8 UE8M0` + pack) | `64×64` | `2048 × 11008 × 4096` | 21.07 TF | **20.81 TF** | **63.8%** |
| **`p7_mxfp4_a4`** (`MXFP4 × MXFP4 UE8M0` + pack) | `64×64` | `4096 × 11008 × 4096` | 17.74 TF | **17.43 TF** | **53.4%** |
| **`p4_qa8`** (g64-looped `int8 × int4b → int32`) | `64×64` | `2048 × 11008 × 4096` | 8.98 TOPS | **8.93 TOPS** | 27.4% |
| **`p5a_bf16_int4_dir`** (g64-looped `bfloat × int4b`) | `64×32` | `512 × 11008 × 4096` | 6.45 TF | **6.45 TF** | 19.8% |

### Decode (`M = 1..64`, `4096 × 4096`) Latency & Effective Bandwidth

| `M` | Fastest 4-Bit Path | Latency | Eff. BW | Runner-Up 4-Bit Path | Latency |
|---:|---|---:|---:|---|---:|
| **1** | **`qmv4_qa8 (bm1)`** | **34.4 µs** | **275.1 GB/s (92.3% peak!)** | `qmv4_mxfp4 (bm1)` | 84.4 µs (105.9 GB/s) |
| **2** | **`qmv4_qa8 (bm2)`** | **44.8 µs** | **212.0 GB/s** | `p5b_bf16_int4_tgd (32×32)` | 85.2 µs |
| **4** | **`qmv4_qa8 (bm4)`** | **74.5 µs** | **128.0 GB/s** | `p5b_bf16_int4_tgd (32×32)` | 85.7 µs |
| **8** | **`p5b_bf16_int4_tgd (32×32)`** | **87.0 µs** | **111.0 GB/s** | `p6b_mxfp4_a16_inl (32×32)` | 90.5 µs |
| **32** | **`p6b_mxfp4_a16_inl (32×32)`** | **90.0 µs** | **108.0 GB/s** | `p5b_bf16_int4_tgd (32×32)` | 90.0 µs |
| **64** | **`p6b_mxfp4_a16_inl (64×32)`** | **117.2 µs** | **89.0 GB/s** | `p5b_bf16_int4_tgd (64×32)` | 122.8 µs |

### Four Decisive Hardware Conclusions Shaping M1

1. **On Apple M5, ONLY `int8 × int8 → int32` runs at 2× FP16/BF16 (`63.84 TOPS` vs `32.63 TFLOPS`).** Neither `MXFP4 × MXFP4` (`17.43 TF`) nor `MXFP8 × MXFP8` (`20.81 TF`) doubles FP16 compute on M5 silicon.
2. **For native OCP MXFP4, `W4A16` (`half × MXFP4` inline + per-row $2^e$ pre-scale: `23.64 net TF`) beats `W4A4` (`17.43 net TF`) by `+35.6%` while giving higher precision!** And `tensor_inline` beats host `MTLTensor` handles at every shape with zero per-expert host objects. **Do NOT use `MXFP4 × MXFP4` on M5.**
3. **Why `p4_qa8` hit `8.93 TOPS` vs `p3_int8`'s `63.84 TOPS` — and the M1 prefill unlock:** Issuing `matmul2d` inside a `K=64` inner group loop stalls M5's tensor pipeline (`8.93 TOPS` for `p4_qa8`, `6.45 TF` for `p5a_bf16_int4_dir`), whereas dequantizing into threadgroup memory for long-K `matmul2d` jumped `p5b_bf16_int4_tgd` **4×** to `25.58 TF`. In M1, `grain`'s `INT4` prefill uses `p5b_bf16_int4_tgd` (`25.6 TF`, exact g64) as the immediate baseline AND explores **long-K `int8 × int8`** (per-row / rotated-K or TG-reconstructed `int8` tiles) to approach the `63.84 TOPS` INT8 ceiling!
4. **Vectorize `qmv4_mxfp4` to match `qmv4_qa8` (`275.1 GB/s` → `~31 µs`):** `qmv4_qa8` already reached **92.3% of UMA read bandwidth** at `M=1` (`34.4 µs`), while `qmv4_mxfp4` (`84.4 µs`, `105.9 GB/s`) has a clear **2.6× speedup** waiting in M1 by adopting `qmv4_qa8`'s vectorized SIMD coalescing!

---

## M0.3, M0.4 & M0.5 Summary

- **M0.3 (`MTL4Archive` Zero-MSL / Zero-JIT):** Separate process with zero MSL source and zero `QuenchCompiler` opened `83 KiB` fat archive in `0.155 ms` and loaded all 3 PSOs (`vec_add_f32`: `0.215 ms`, `bf16_matmul2d`: `0.0385 ms`, `K=2880→3072` `mxfp4_inline_matmul2d`: `0.0261 ms`, mean **`0.093 ms`**) with **100% bit-exact replay**.
- **M0.4 (1,000-Dispatch Shootout, 10,000 iters):**
  - `direct_cb_split_250`: **`129.8 µs` host encode**, **`24.4 µs` GPU gap**, **`828.7 µs` GPU step**, **`0 B` Metal & allocator drift** (passes all gates, fastest GPU execution!).
  - `icb_optimized`: **`21.25 µs` host encode** (`6.1×` lower host CPU), **`26.5 µs` GPU gap**, **`950.5 µs` GPU step**, **`0 B` Metal & allocator drift**.
  - **M1 Choice:** Default `forge` to **`direct_cb_split_250`** (lowest GPU step time, zero ICB residency overhead, well under `< 150 µs` encode and `< 100 µs` gap), keeping `quench` ICB support ready for deep 60+ layer models if CPU encode ever binds.
- **M0.5 (`flux` NVMe + Zero-Copy `mmap`):** `F_NOCACHE` 2 MiB waves hit **`10.82 GB/s` read** / **`6.84 GB/s` write**; 4-worker random gathers hit **`58,008 IOPS` (`65.9 µs` med) at 16 KiB** and **`37,887 IOPS` (`100.4 µs` med, `2.37 GB/s`) at 64 KiB**; 1 GiB 16 KiB-aligned `mmap` + `newBufferWithBytesNoCopy:` + `MTLResidencySet` achieved exact checksum at **`211.8 GB/s` GPU read** and cleanly released 100% of file page cache (`1,078.5 MiB → 4.78 MiB`).
