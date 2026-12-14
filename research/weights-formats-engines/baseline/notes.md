# 4-bit affine-quantized linear layer, Metal 4, Apple Silicon

Targets: M5 Pro (20-core GPU, 64 GB) primary, M4 Pro and M3 Max must also work.
Format: MLX affine, group 64, uint32-packed nibbles (element 0 in the LSB),
bf16 scale + bf16 bias per group, weight-major `[N][K]`, bf16 activations.

Everything below marked "measured" was run on this machine: **Apple M5 Pro,
20-core GPU, macOS 26.6, Metal 4**, through `host.mm`'s own dispatch path.

## What is in the box

* `kernel.metal` — three entry points:
  * `qmm_gemv_bf16`, M == 1: 128 threads (4 simdgroups) × 8 rows per simdgroup
    = 32 output rows per threadgroup.
  * `qmm_tile_bf16`, M ≥ 20: BM = 32 × BN = 128, BK = 16, 128 threads,
    per-thread 4 × 8 fp32 accumulators.
  * `qmm_tile_narrow_bf16`, 2 ≤ M < 20: same body, BM = 8 (template `RPT`).
* `host.mm` — `QmmLayer`: `MTL4Compiler` (runtime compile of the source), three
  `MTLComputePipelineState`s, padded weight upload, one `MTL4ArgumentTable`,
  `MTLResidencySet`, dispatch + `MTLSharedEvent` sync. `-DQMM_SELFTEST`
  builds a random-layer vs fp32-CPU check.
* Dequant is `fma(q, scale, bias)` in fp32, accumulation fp32, output rounded to
  bf16 RNE. `MTLMathModeSafe`, because reassociating or folding `scale*q+bias`
  changes results at the bf16-ulp level and makes bit-comparison with MLX
  impossible.

## Key design decisions

1. **Padding instead of guards.** The host repacks into `Kpad = roundUp(K,1024)`,
   `Npad = roundUp(N,128)` buffers and keeps the x tail zeroed. Padded x is
   `+0.0`, so whatever the padded nibbles decode to contributes exactly zero,
   and the k-loop in every kernel is branch-free with no tail path. This is the
   biggest simplification in the code and it is exact, not approximate.
2. **Two regimes, two kernels.** At M=1 the layer is a weight stream; at M≥20 it
   is a GEMM. The `RPT` template covers the 2…19 row gap with the same GEMM body,
   so small-batch decode never runs a 32-row tile that spends most of its FMAs on
   padding. Measured crossover on K=N=4096: BM=8 wins to M=16 (0.34 ms vs
   0.46 ms), BM=32 wins from M=24 (0.46 ms vs 0.50 ms); 20 is the setting.
3. **GEMV: activation-stationary.** Each lane owns 4 consecutive packed words =
   32 codes, exactly half of one 64-element group, so a lane needs one scale and
   one bias per (row, chunk) and the scale never crosses lanes — the reduction is
   a plain `simd_sum`. The 32 activations are loaded once into registers (one
   16-byte `uint4` of words, eight `ushort4` of x) and reused by all 8 rows that
   simdgroup owns: x is read once per threadgroup. W access is a 16-byte `uint4`
   per lane per row, so a warp covers 512 contiguous bytes per row load.
4. **GEMM: dequantize once into threadgroup memory, then pure FMA.** Each k-stage
   dequantizes BK×BN = 2048 values with exactly one packed word per thread (one
   `uint2` load, one scale, one bias per column) and the inner loop is then
   float4 loads from tgmem: 4 k at a time, 4 x-loads + 8 w-loads feeding 32×RPT
   FMAs, ~10.7 FMA per load. Dequantizing into registers instead would need 64
   floats of nibble-extracted W per thread per k-block. The dequantization is
   ~1/128 of the arithmetic in a stage, and it is bit-exact.
5. **Tile choice is tgmem-driven.** 32×128×16 keeps tgmem at
   `32*20*4 + 16*128*4 = 10.75 KB`, so 2–3 threadgroups are resident per core
   (Apple GPUs expose ~32 KB of threadgroup memory per core) with 8–12
   simdgroups per core. That is why the kernel is single-buffered: double
   buffering puts it at 21.5 KB and one threadgroup per core, which loses more to
   barrier stalls than the pipelining buys. BN = 128 rather than 64 because x
   global traffic scales as N/BN.
6. **Grid swizzle (groupM = 8).** An output-stationary GEMM re-reads one operand
   `tiles/8` times. Ordering threadgroups so 8 m-tiles × all n-tiles are
   consecutive means the resident wavefront shares an 8-slice of X (≈2 MB at M =
   2048, K = 4096, fits L2) and the W rows it walks. Verified to be a bijection
   for ragged tile counts (tilesM = 1…64, tilesN = 1…32).

## Measured (M5 Pro, K = N = 4096, 4-bit, sync dispatch unless stated)

| M | kernel | ms | note |
|---|---|---|---|
| 1 | gemv | 0.32 wall / **~0.025 kernel** | ~340 GB/s of packed weights + scales, at the DRAM roofline |
| 2–8 | narrow | 0.27 | W re-read once per 8-row m-tile |
| 16 | narrow | 0.34 | |
| 24–32 | wide | 0.46 | tile is 32 rows regardless, so flat |
| 64 | wide | 0.78 | |
| 128 | wide | 1.35 | 3.18 TFLOP/s |
| 512 | wide | 4.65 | 3.7 TFLOP/s |
| 2048 | wide | 18.1 | **3.79 TFLOP/s**, ~41 % of M5 Pro fp32 peak |

Two things that only show up when you measure:

* **A synchronous dispatch costs ~0.19 ms of CPU/GPU turnaround**, 7× the M=1
  kernel itself. A decode loop that waits per layer spends 0.3 ms/token per layer
  in latency instead of 0.025 ms in work. Encode every layer of the token into
  one command buffer and signal once.
* **Encoding with a fresh `MTL4CommandBuffer` per dispatch costs ~50 µs of CPU
  per call** (measured as the async feed rate; the GPU was ~2× faster than the
  CPU could feed it and a 200-deep backlog built up). In a real engine: reuse
  command buffers and `MTL4CommandAllocator`s, reset per token, one commit.

## Expected bottleneck

**M = 1** — DRAM bandwidth, and it lands there: ~25 µs for 9.4 MB of weights +
scales is the roofline on this part. The secondary limit is issue rate, and it is
close: the inner loop costs ≈5 ops per weight element (shift, and, int→float,
dequant FMA, accumulate FMA) plus one 4-byte load, so 336 GB/s ≈ 673 G elements/s
× 5 ≈ 3.4 Top/s, roughly 3/4 of the fp32 issue budget of a 20-core M5 Pro. That
means the kernel is dual-limited: it just fits, and adding one more op per
element would make it issue-bound. The only real headroom left at M=1 is to drop
the per-element dequant FMA via `sum(w·x) = scale·sum(q·x) + bias·sum(x)` with
the group sums of x computed once per threadgroup and shared by all 32 rows.

**M = 2048** — fp32 FMA throughput: 3.79 TFLOP/s of ~9.2 TFLOP/s peak. There is
no tensor-core path in this version. `simdgroup_multiply_accumulate` on
`simdgroup_bfloat16`/`float16` is ~4× the FMA rate, but it forces the dequantized
tile through a second bf16 rounding (q ≤ 15 times a bf16 scale is not
representable in bf16) and needs the W tile stored as bf16 in tgmem plus a
fragment layout, so I would take that step only against the same fp32 reference.
The secondary bottleneck at M=2048 is x re-read: with BN=128 and 64 m-tiles, X is
read 32× without the swizzle; weights are re-read 8× (one per swizzle group,
≈67 MB), which is negligible against 68 GFLOP.

## What I would measure next, in order

1. **The bf16 `simdgroup_matrix` path at M ≥ 128.** 3.79 → ? TFLOP/s. This is the
   only lever that matters for prefill and batched serving; everything else here
   is within 10–15 % of its roofline. Watch the accuracy: it costs one extra bf16
   rounding of the weights, and needs the reference-vs-GPU check to stay at
   1 bf16 ulp.
2. **GEMV with `sum(x)` per group hoisted**, i.e. 4 ops per element instead of 5,
   to buy issue headroom at M=1: predicted 25 µs → ~22 µs if bandwidth-bound,
   more if the current kernel is silently issue-limited.
3. **Generalize the W-stage to BK = 32 / 64** (4 or 8 packed words per thread
   instead of a `uint2`). The fill is specialized to BK=16 today; BK=64 would
   make each row's read a full 32 B sector instead of 8 B and let a threadgroup
   consume a whole 64-element group per stage. Quick shim experiment at BK=32
   showed ~3 % on the GEMM (17.7 vs 18.3 ms) but with a knowingly wrong fill, so
   it is unproven.
4. **Occupancy confirmation**: run the wide tile with `MTL4CounterHeap`
   timestamps and the GPU occupancy counters to verify 2–3 threadgroups/core and
   to attribute the 59 % of peak that is missing — barrier stalls vs tgmem bank
   conflicts (the W stage's column-major writes are conflict-free, but the
   float4 reads of `Ws` are 2-way conflicted by construction: eight threads with
   n ≡ 0 mod 8 hit the same bank group).
5. **DVFS**: a 25 µs kernel followed by a 190 µs wait is exactly the pattern that
   lets clocks sag. Compare token 1 with token 100 before trusting any single
   number above, and check whether keeping 4–8 tokens of dispatches in flight
   holds the clocks up.

## Known gaps in this first version

* fp32 output is not implemented (bf16 `float_to_bf16` epilogue only); logits
  layers want fp32, which is a template on the store.
* `host.mm` binds via `MTL4ArgumentTable setAddress:atIndex:` and relies on
  shared-memory (`MTLResourceStorageModeShared`) weight buffers. A production
  loader would blit into `MTLResourceStorageModePrivate` and never touch the CPU
  for 3.5 GB of weights.
* No split-K: for large N with tiny M and few threadgroups a split-K GEMV with a
  tgmem reduction would help; not needed at N ≥ 1024.
* `wideTileMinRows` was tuned on one shape (K = N = 4096). For K = 11008 (7 B FFN
  intermediate) the balance shifts, because the narrow tile re-reads W once per
  8-row m-tile and W is bigger.
