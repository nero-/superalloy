# superalloy — 1:1 Hyperflare Architecture for Apple Silicon (Metal 4)

Updated 2026-12-14. Reconciles all November 2026 research (`research/SYNC-2026-12.md`) with:
1. Full 1:1 architectural and feature parity with **`NVIDIA/hyperflare-inference`** (through `#979`), **`local-inference-lab/hyperflare-recipes`** (through `#324`), and **`local-inference-lab/flashinfer`** (through `#339`) under **`superalloy`'s own materials-engineering taxonomy**.
2. Verified **macOS 27.2.1 Metal 4 SDK** capabilities on the local testbed (**Apple M5 Pro, 20-core GPU, 64 GB unified memory, Metal 4**), including native multi-plane `MTLTensor` `UE8M0` block-32 scales (**OCP MXFP4 / MXFP8**) and native `matmul2d` `FP4×FP4`, `FP16×FP4`, `FP8×FP8`, `FP16×FP8`, `INT8×INT4`, `BF16×INT4`, and `INT8×INT2` operands.
3. Adversarial corrections from `research/metal-kernel-review/VERDICT.md` (notably why NVFP4 is sub-optimal as a native Mac weight format and why **OCP MXFP4/MXFP8 + signed INT4 `QA8`** are Mac's ideal formats).

---

## 1. Mission & Performance Envelope

Build a native Apple Silicon inference engine that reproduces **Hyperflare's complete design, invariants, feature set, and optimization discipline 1:1** on Metal 4—beating every existing Mac engine (oMLX, Splash, TensorFold, MLX-Serve, vLLM-Metal, llama.cpp, inferd) on **prefill, decode, concurrency, memory efficiency, and flat long-context decode**.

### Sustained Long-Context Gate (Per Release, Same Binary)

```
decode(128k) >= 0.90 x decode(8k)          per stream and aggregate
decode(256k) >= 0.85 x decode(8k)
```

Five invariants enforce the flat curve (each measured per context length, never assumed):
1. **Sparse/indexed attention stays indexed** (MLA, QSA, sliding-window + sink); never fall back to dense full-context scans.
2. **Bounded indexer scan** (never unchunked $O(\text{pages})$ host or device blowup).
3. **Zero KV gather on decode/verify** (kernels read block tables directly; zero-copy rotated ring verify eliminates ring staging/retaining).
4. **Compact KV precision (`4o6kv` / FP8 / INT8)** with non-blocking offload and GDSF-clock eviction off the decode critical path.
5. **Context-invariant host/encode cost** (measured command-buffer encode time flat from 8k to 256k).

---

## 2. Materials-Engineering Architecture & Language Stack (1:1 Hyperflare Mirror)

Hyperflare's core insight is **ownership and contract separation**: *Python prepares; Rust serves; native GPU code executes prepared contracts with zero steady-state allocation or compilation.* Every subsystem maps 1:1 to its Hyperflare counterpart under a succinct metallurgy theme:

| `superalloy` Component | Hyperflare Equivalent | Language | Responsibility |
|---|---|---|---|
| **`superalloy`** (`superalloy` / `superalloy-cli`) | `flare` / `flare-cli` | **Rust** | Application library & CLI (`run`, `export`, `inspect`, `sign`, `doctor`, `models`, `lattice`), parallel HTTP/2 Hub downloads, hardlinked `.verified` core cache, publisher trust store. |
| **`smelt`** (`smelt/`) | `ignition` | **Python 3.12+** | Model-independent preparation orchestrator: planning, checkpoint inspection, kernel tuning, `CoreStorage` lifetime planning, MSL 4 compilation via `MTL4Compiler`, `MTL4Archive` binary serialization, static `Program` capture, signed `ingot` export. |
| **`alloys`** (`alloys/`) | `hyperflare-recipes` | **Python** | Model recipes (math, checkpoint mapping, state layouts, controllers, speculative wiring, qualification references) and reusable Metal 4 operator compositions. Kept strictly out of core `smelt`. |
| **`crucible`** (`crucible/`) | `heliopause` | **Rust (PyO3)** | Preparation bridge: deterministic storage allocator, constructive LCM payload assembler, `MTL4Archive` bundler, Ed25519 core signing. |
| **`ingot`** (`ingot/`) | `runtime_core` / `ModelContract` | **Rust + Protobuf** | Signed 16 KiB-aligned `.safetensors` runtime core format, versioned Protobuf `PreparedContract` validator, payload descriptors, and embedded `MTL4Archive` pipeline binaries. |
| **`forge`** (`forge/`) | `helios` | **Rust** | Zero-Python serving runtime: contract loader, GDSF-clock paged KV + `ContinuationPool`, useful-work scheduler, double-buffered replay loop, byte-exact streaming parser, strict tool grammars, HTTP/SSE/WebSocket frontend. |
| **`quench`** (`quench/`) | `helios` CUDA driver shim | **ObjC++20 / C-ABI** | Narrow (~1–2k LOC) static library wrapping macOS 27 `MTL4Device`, `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ArgumentTable`, `MTL4Archive`, `MTLTensor`, `MTLResidencySet`, and `MTLSharedEvent`. Zero ObjC overhead on hot loops. |
| **`grain`** (`grain/`) | `flashinfer` / `b12x` / Triton | **MSL 4 + MPP** | Native Metal Shading Language 4 & `MetalPerformancePrimitives` (`matmul2d`, `tensor_blockwise`) GPU kernel library. Every kernel passes the 4-artifact `metal-kernel` gate before merge. |
| **`temper`** (`temper/` + `temper-mgr/`) | `selene` / `selene-manager` | **Rust** | Tiered prefix-cache store: zero-copy unified-RAM page retention + content-addressed `F_NOCACHE` NVMe disk tier + optional cross-process shared pool (`temper-mgr`). |
| **`flux`** (`flux/`) | `eos` | **Rust** | Host OS primitives (`mmap`, `F_NOCACHE`, file locks, P/Super-core thread pinning, `recommendedMaxWorkingSetSize` probing). |
| **`lattice`** (`lattice/`) | `orbit` + `roce` | **Rust** | Multi-Mac signed-grant control plane and Thunderbolt 5 RDMA / JACCL collective transport (TP2/TP4). |

### Non-Negotiable Architectural Invariants (Ported Verbatim from Hyperflare)
1. **Zero Python at serving time.** `superalloy run INGOT` links `forge` + `quench` + `temper` + `flux` only. Diagnostic `smelt debug-serve --direct [--eager]` exists solely for qualification and fault isolation—never for serving or comparative benchmarks.
2. **`PreparedContract` is validated data, never a policy switch.** No `supports_*` / `can_*` booleans or per-model branches inside `forge`. Core `smelt/components/` is strictly bounded to the 14 `forge`-ABI interfaces (`capacity`, `collectives`, `completion`, `engram`, `sampling`, `logprobs`, `ngram_delivery`, `readiness`, `state`, `state_transfer`, `vision_delivery`, `vision_state`, `async_transfer`).
3. **Fail in `smelt`, never silently degrade in `forge`.** Unsupported capacities, shapes, quant contracts, OS/GPU-family mismatches, or memory overcommit fail before GPU allocation.
4. **Explicit 4-class storage lifetimes (`CoreStorage`).** Separate: (a) persistent weights, (b) `retained_storage` (cross-program barriers, CSF scratch, collective buffers), (c) `ScratchArena` (program-local temporaries, strip-packed), and (d) `transient` (disposable setup). Zero steady-state `MTLBuffer` allocation.
5. **No environment-variable behavior toggles.** Every option lives in the alloy declaration, config file, or CLI flag so every prepared `ingot` and benchmark receipt is self-describing.
6. **Backward-compatible versioned `ingot` cores.** Protobuf additions default cleanly; validate actual capabilities and layouts rather than gating on an ABI integer.

---

## 3. Complete 1:1 Hyperflare Feature & PR Parity Checklist

Every major mechanism from `NVIDIA/hyperflare-inference` (`#470`–`#979`), `hyperflare-recipes` (`#18`–`#324`), and `flashinfer` (`#105`–`#339`) mapped onto `superalloy`:

### A. Preparation & Execution (`smelt` → `ingot` → `forge` + `quench`)
- **Prepared `Program` Catalog (CUDA Graph Replacement):** Because Metal has no `CUgraphExec` node/edge object, `smelt` emits a static `Program` per `GraphSignature` (`op_kind`, `B`, `D`, `W`, `P`, `prefill_cap`, `confidence_width`, `speculation_mode`) containing ordered `(pipeline_id, grid, threadgroup, argument_table_bindings, barrier_flags)`.
  - Pipelines compile during `smelt` via `MTL4Compiler` and serialize via `MTL4PipelineDataSetSerializer` → `MTL4Archive` embedded in the `ingot` (zero runtime shader JIT in `forge`).
  - `forge` encodes one `MTL4CommandBuffer` per step from a double-buffered `MTL4CommandAllocator` pair, splits commits every `CB_SPLIT` layers (~16, configurable), binds an unconditional `MTLResidencySet` over all persistent/KV/state buffers, and waits once on an `MTLSharedEvent` fence.
  - Benchmark `MTL4ComputeCommandEncoder` fast replay vs. reusable command buffers / `MTLIndirectCommandBuffer` in M0 and keep the lowest host-gap winner.
- **Additive Packed Multi-Request Prefill & `TerminalPrefill` (`#479`, `#715`, `#153`, `#230`):** Non-terminal chunks run encoder-only `Prefill` (skipping `lm_head`); terminal chunks run packed `TerminalPrefill` or shared `MIXED` decode+prefill steps under one token budget.
- **Prefill Tail Chaining & Coalesced Readbacks (`#851`)** + **1D Strip-Packing Pool Compaction (`#849`)**.
- **Constructive LCM Canonical Weight Assembly & Keyless Relocation (`#831`, `#218`, `#168`)** + **Declarative `CheckpointOverlay` & Per-Request Subspace Steering Sidecars (`#475`, `#802`, `#108`)**.
- **Zero-Recapture Sleep/Wake & Cache Reset (`#905`, `#935`)** via purgeable/released Metal heaps without re-preparing programs.
- **Unified Autoregressive + Iterative Diffusion Scheduling & Typed Output Ports (`#949`–`#952`)**.
- **P/Super-Core Thread Pinning (`#576`)** & **Parallel HTTP/2 Core Downloads + Hardlinked `.verified` Cache (`v0.3.0`/`v0.3.1`, `#124`, `#125`, `#744`)**.

### B. State, Memory & Prefix Cache (`ContinuationPool` + `temper` + `flux`)
- **Complete `ContinuationPool` (`[state_rows + 1, row_bytes]`, row `0` = null state):** Holds all non-KV state (GDN/Mamba/KDA recurrent matrices, short-conv histories, sliding-window rings, sparse-attention selector tails, last hidden vectors, n-gram/Engram histories, DFlash2/DSpark draft context) with 256-byte region alignment and explicit per-kernel `ROW_STRIDE`.
- **Unified `PageId` Geometry + 4-Page Contiguous Allocator:** Decouples BLAKE2b-128 64-token prefix hashing from physical page sizes (16/32/64/128/256 tokens). Allocates 4-page aligned contiguous runs so `attn_mpp` avoids the 10–14% scattered-page verify penalty.
- **Offload-Aware GDSF-Clock Eviction (`#979`):** Greedy-Dual-Size-Frequency clock over immutable prefix checkpoints; compacts unpinned single-child ancestors by dropping snapshot rows while keeping shared pages.
- **Unified-Memory-Native Two-Tier Online KV + `temper` NVMe SSD Tier (`#906`, `#963`, `#889`, `#924`, `#750`, `#958`):**
  - On Apple Silicon UMA, **never** copy GPU KV to a second host-RAM buffer (that duplicates unified memory). Keep warm checkpoints as zero-copy retained `PageId`s in unified memory.
  - Spill evicted checkpoints (complete page chains + continuation row) to a content-addressed `F_NOCACHE` NVMe disk tier with gated background write waves, coalesced copy descriptors, urgent-vs-background queues, scheduler-owned coalesced restore tickets, fan-out shared-prompt waiting, and clean shutdown drain.
- **Engram / PLE Storage (`#470`, `#798`, `#929`):**
  - **RAM mode (UMA win):** Map resident NVFP4/FP8 PLE and Engram tables directly to GPU-visible `MTLBuffer`s—zero CPU staging copies.
  - **SSD streaming mode:** Multi-worker direct-I/O readers (`F_NOCACHE` / `pread`), 4-way two-choice `RowCache`, `--embedding-table-resident-scales` (`-50.7%` cold gather), and draft-width prefetching.
- **Tiered Expert Slab Offloading (`tiered_moe`, `#210`, `#264`, `#270`):** Opt-in bounded expert slab pool with resident CSF scales for oversized MoE models on smaller Macs.

### C. Scheduler, Speculation & Frontend (`forge`)
- **Useful-Work-Per-Second Scheduler:** Expected value / measured duration minus decode-age price; linear-price fairness; median-of-9 per-shape cost estimator (30 s TTL); funded exploration (0.2% timing refresh, 1% acceptance probe); KV-byte + state-slot admission (no compile-time lane caps); memory-repair preemption returning victims to terminal prefix checkpoints.
- **Complete Speculative Decoding Stack (`DFlash2`, `DSpark`, `Qwen/GLM MTP`, `65K History-Copy`):**
  - Single-program `propose → adaptive prefix allocation (alpha) → target verify → exact rejection sampling → rollback-by-selection + accepted-prefix commit`.
  - Shortlist-only draft & sparse top-k target verification (`#18`, `#166`, `-53.8%` verify+commit), fused target scoring + 2D probability mask + batched Markov sampling (`#463`), selector-aware pre-sliced draft logits (`#227`), 4-bit draft/Markov heads + MXFP8 draft body, FP8 draft KV (`#33`), replicated target embedding reuse, tape-and-replay recurrent commit, and automatic block narrowing under concurrency.
- **Frontend & API Surface (`#899`, `#418`, `#809`, `#814`, `#685`, `#842`):** OpenAI Chat / Completions / Responses (SSE + WebSocket) / Anthropic Messages / Count-Tokens / Health / Metrics; incremental prefix tokenization; retraction-free byte-level streaming parser; strict tool grammars with exact numeric bounds; streaming DeepSeek tool arguments; CPU-packed multimodal vision; raw pre-filter FP32 logprobs.

### D. Kernel & Precision Optimizations (`grain`)
1. **Zero-Copy 10-Entry Rotated Ring Verify & Batched Verify Commits (`#120`):** Eliminates sliding-window KV staging/retaining (-784 kernels).
2. **Native 4-Bit `4o6kv` KV Cache (`flashinfer#339`, `recipes#278`, `#276`):** Block-16 `E2M1 + E4M3` 4-or-6 L1-MAE quantization on K & V inside MSL attention registers (`-43.75%` KV bytes, `+75%` live KV, lower long-context KL than FP8).
3. **Adaptive Split-KV + 7-Mode Paged/Sparse Attention (`#290`):** Row decode (`M=1`), 4-page-grouped `attn_mpp` (`M=2..8`) + split-KV combine, `attn_shared` chunk tiles (`M=9..256`, no KV gather), fused NAX flash / sparse MLA / QSA prefill (`M≥256`) with fused MRoPE KV write (`#226`), fused QSA output gate (`#206`), and fused inv-RoPE WO epilogue (`#269`).
4. **Per-M & Per-Chip Precision Dispatch:** Decode/verify (`M ≤ 128`) stays bandwidth-bound with exact FP16/BF16 activations (`W4A16` / `qmv` / split-K tiled GEMV); prefill (`M ≥ 256`) picks the measured fastest hardware `matmul2d` path per format (`MXFP4`/`MXFP8` `UE8M0` or `QA8` `INT8×INT4`), with single-copy MoE FC2 fused scatter-add (`flashinfer#145`), bit-exact per-M `situ_experts` tiling, and autotuned expanded-vs-inline CSF (`#96`, `#185`).
5. **Opt-In Quality-Gated Precision Levers:** `--target-head-quantization mxfp8` (`#40`, `#240`), `--draft-head-quantization mxfp4|nvfp4`, exact BF16/FP16 K/V projections and MoE routers, fused hyperconnections/mHC (`#170`, `#324`), fused GDN/KDA/sconv commit (`#166`, `#266`).

---

## 4. Mac-Ideal Quantization Contract (Why Not NVFP4 as Primary)

**Container:** Always **native `safetensors`** (strictly validated: 100 MB header cap, gap-free bounds, explicit `config.json` quant metadata refuted against shapes via `bits * group == 32 * w_cols / scales_cols`). Exported `ingot` cores use 16 KiB-aligned `.safetensors` + signed Protobuf metadata + `MTL4Archive`.

### Why NVFP4 Is Sub-Optimal on Mac — And What Replaces It

NVIDIA's **NVFP4** (`E2M1`, group 16, `E4M3` block scale + `FP32` global scale) is built for Blackwell's TMA `F8_128x4` swizzle and PTX FP4 MMA. On Apple Silicon Metal 4 (`macOS 27.2.1`):
- Apple's multi-plane block-scaled `MTLTensor` hardware (`MTLTensorPlaneTypeScales`) **only supports `UE8M0` at block size 32**—not `E4M3` at block size 16.
- Group-16 `E4M3` doubles scale traffic, needs mantissa multiplication instead of pure exponent shifts, and cannot feed Apple's multi-plane `matmul2d` directly.

Therefore `superalloy` defines **Mac-native primary formats** and treats NVFP4 strictly as a **compatibility intake format** (preserving exact QAD/PTQ calibration without lossy requantization):

| Priority | Format | Storage | Hardware Fit on Mac (Metal 4 / macOS 27.2.1) | Role in `superalloy` |
|---|---|---|---|---|
| **Primary #1 (Mac-Ideal Float)** | **OCP `MXFP4` + `MXFP8`** (`E2M1`/`E4M3`, g32, `UE8M0`) | **4.25 bpw** / **8.25 bpw** | **Exact 1:1 native hardware `MTLTensor` multi-plane format** (`MTLTensorDataTypeMetalFloat4E2M1` / `MetalFloat8E4M3` + `UE8M0` block-32) + native `FP4×FP4`, `FP16×FP4`, `FP8×FP8`, `FP16×FP8` `matmul2d`. *(Verify M5 TFLOPS & FP16 activation range in M0.)* | Preferred format for Mac-native MoE weights (`DeepSeek-V4.1-Flash`, `GPT-OSS-20B`), MXFP8 projections/`lm_head`/draft bodies, and Mac-exported `ingot` cores if M0 confirms strong throughput. |
| **Primary #2 (Proven M5 Workhorse & macOS 26.4+)** | **Signed `INT4` Affine g64/32** (`QA8`: `int8 × int4b_format → int32`) | **4.5 bpw** (g64) | **Proven 223 TOPS** on M5 Ultra (`2,650 tok/s` 27B prefill, zero weight copies); pairs natively with `bfloat` (no FP16 overflow risk); works on macOS 26.4+ and 27.x. | Preferred format whenever BF16 activation range is needed or on pre-macOS-27 hosts; lossless algebraic intake for MLX affine, AWQ, GPTQ, and GGUF `Q4_0`/`Q4_K`/`Q5_K`. |
| **Compat Intake (NVIDIA QAD)** | **NVFP4** (`E2M1`, g16, `E4M3` + FP32 global, optional CSF) | **4.5 bpw** (less with CSF) | Custom MSL decode (`W4A16`) + tiled prefill (never converted lossily to affine). | Direct intake for `Qwen4-35B-A3B` QAD, `Inkling-2-Mini`, `compressed-tensors` NVFP4, and DFlash2/DSpark draft heads. |
| **Exact / Sensitive** | **BF16 / FP16** | **16 bpw** | Native `gemv16` + NAX `matmul2d`. | K/V projections, MoE routers, BF16 target `lm_head`, norms, controllers. |
| **KV Cache** | **`4o6kv` (4-bit)**, **FP8/INT8**, **BF16** | **4.5 / 8.5 / 16 bpw** | Custom MSL in-register dequant inside paged/QSA/MLA attention (no `MTLTensor` scale-plane restriction). | `4o6kv` (`-43.75%` KV bytes, beats FP8 on long-ctx KL) for QSA/D=128; FP8/INT8 default general/MLA; BF16 fallback (Gemma-4). |

---

## 5. Staged Model Bring-Up Ladder & Hardware Envelope

### Local Development Testbed (Verified 2026-12-14)
- **Machine:** **Apple M5 Pro**, 18-core CPU, **20-core GPU**, **64 GB unified memory** (~51.8 GiB `recommendedMaxWorkingSetSize`, ~303 GB/s measured read BW), **macOS 27.2.1**, **Metal 4**.
- **Safe Dev RAM Cap:** Hard cap active GPU residency at **≤ 36–40 GiB** (`~24–28 GiB` headroom for macOS/dev).

### Why We Stage Models Instead of Starting Cold on `Inkling-2-Mini`
`Inkling-2-Mini` combines 8 complex features at once (looped `6..17×3` layers, `SiTU`, `sconv`, `attn_res`, sliding+global+sink attention, `d_rel`, 128 experts, and non-native NVFP4). Bringing up a clean, native-format ladder first isolates runtime bugs from exotic model math and hits real numbers much faster:

| Stage | Target Model(s) | Format | Local M5 Pro 64 GB Footprint | What It Proves |
|---|---|---|---|---|
| **Stage 0 (Smoke / Architecture)** | **Dense 1.7B–4B** (e.g., `Qwen3-4B` / `Qwen3.5-4B`, BF16 + MXFP4/INT4) | BF16 + MXFP4 / INT4 `QA8` | **~2–5 GiB** (`4K–8K` ctx, `max_c=4`) | End-to-end `smelt → crucible → ingot → forge → quench → grain → temper` pipeline, useful-work scheduler, packed `TerminalPrefill`+`MIXED`, GDSF-clock cache, SSD restore, poisoned-scratch qualification. |
| **Stage 1A (Mac-Native MXFP4 MoE)** | **`GPT-OSS-20B`** (native OCP MXFP4, 3.6B active, sliding+full attn + sinks) | **Native MXFP4 (`UE8M0` g32)** | **~13–16 GiB** (`4K–16K` ctx, `max_c=4`) | Pure Mac-native **OCP MXFP4 `MTLTensor` MoE** speed & quality without NVFP4 overhead; sliding+full paged attention + sinks. |
| **Stage 1B (Modern Hybrid + Speculation)** | **`Qwen4-35B-A3B`** (35B / 3B active, 3:1 GDN + QSA + PLE + DFlash2) | NVFP4+CSF / MXFP8 `lm_head` + **`4o6kv`** | **~24–30 GiB** (`4K–8K` ctx, `max_c=2`, disk/RAM PLE) | Full Hyperflare hybrid suite: `ContinuationPool` (GDN+conv), QSA sparse attention, **`4o6kv` 4-bit KV**, PLE offload, sparse top-k `DFlash2` speculation, `CheckpointOverlay` steering sidecars. |
| **Stage 2 (Looped-Core + Ring Verify)** | **`Inkling-2-Mini`** (+ `DFlash2`, looped `6..17×3`, `SiTU`, `sconv`, `attn_res`) | NVFP4 + MXFP8 | **~20–24 GiB** (`4K–16K` ctx, `max_c=2..4`) | Looped physical layers, zero-copy 10-entry rotated ring verify (`#120`), 3-launch batched verify commits, vision packing, and future PHOTON (`C=4`) readiness. |
| **Stage 3 (Single M5 Ultra 256 GB)** | `Qwen4-35B-A3B`, `Inkling-2-Mini`, **`GLM-5.3-Flash`** (177 GB, 11 indexed-MLA + KDA) | MXFP4 / INT4 `QA8` / NVFP4 | **~100–210 GiB** (1M ctx, C32–C64+) | Beats every Mac engine on prefill, decode, C64+ concurrency, and passes sustained 128k/256k gate (`≥90% / ≥85%`). |
| **Stage 4 (2× & 4× M5 Ultra `lattice`)** | **`DeepSeek-V4.1-Flash-1017`** (native MXFP4 + CSF + MLA + DSpark + 188.8 GiB Engram) | **Native MXFP4 + CSF** | **456 GB (2×) / 912 GB (4×)** | TB5 RDMA/JACCL overlapped collectives, row-sharded prefill (`#23`), LCM multi-TP `ingot`s (`#831`), Engram SSD streaming (2×) & UMA residency (4×), `lattice` signed grants. |

### Performance Targets (M5 Ultra Ladder, Formula-Backed Estimates)

| Metric | 8k | 32k | 128k | 256k |
|---|---|---|---|---|
| `DeepSeek-V4.1-Flash` Decode C1, 2× M5 Ultra (TP2) | 110–140 tok/s | 108–135 | 100–125 | 96–120 |
| `DeepSeek-V4.1-Flash` Decode C8 / C16, 2× M5 Ultra | 300–420 / 420–600 | 290–400 / 400–560 | 270–370 / 370–520 | 250–340 / 340–480 |
| `DeepSeek-V4.1-Flash` Prefill, 2× M5 Ultra | 1,900–2,600* | 1,600–2,200* | 800–1,200* | 450–700* |
| `DeepSeek-V4.1-Flash` Decode C1, 4× M5 Ultra (TP4) | 220–300 tok/s | 215–290 | 200–270 | 190–250 |
| `DeepSeek-V4.1-Flash` Prefill, 4× M5 Ultra | 3,000–4,200* | 2,600–3,600* | 1,400–1,900* | 800–1,100* |

*\*Assumes proven 223 TOPS INT8 ceiling; revises upward if M0 measures native macOS 27 `metal_fp4_e2m1_format × metal_fp4_e2m1_format` above 223 TOPS on M5 silicon.*

**Multi-Node TP Tax:** At C1, ~122 collectives/token × ~36 µs JACCL ≈ 4.4 ms/token serial overhead. Track **collective ms/token** as a first-class metric and overlap reduce-scatter/all-reduce with residual-add, RMSNorm, and shared-expert GEMMs (`#175`, `#19`).

---

## 6. Verification & Kernel Discipline

1. **Every `grain` MSL kernel must pass the 4-artifact `metal-kernel` gate:**
   - Reference parity vs. FP64/PyTorch at rows `1, 8, 64, 512, 2048`.
   - Boundary shape sweep (`tile ± 1`, `N % 32 ± 1`, `K % 256 ± 64`).
   - Poisoned-buffer replay (zero/poison all disposable scratch before replay).
   - Roofline measurement against *measured* device BW and compute ceilings.
2. **Whole-Engine Qualification Harness:** Replays a command catalog (prefill, `TerminalPrefill`, `MIXED`, verify, rollback, preemption, SSD restore) through both `smelt debug-serve --direct` and Rust `forge`, checking logit parity, inactive-row sentinel isolation, zero steady-state allocation, per-slot RNG continuity, and clean shutdown drain.
3. **Formal Verification:** Rust unit/property tests, Kani proofs for sequential Rust bounds, TLA+ specs for async `temper`/`lattice` lifecycles.

---

## 7. Milestones & Hard Gates

| # | Milestone | Hardware & Model | Hard Exit Gate |
|---|---|---|---|
| **M0** | **macOS 27 Metal 4 Roofline & `quench` Spike** | Local **M5 Pro 64 GB** | Measure real M5 Pro BW + `matmul2d` TFLOPS/TOPS for `BF16`, `FP16`, `INT8×INT8`, `INT8×INT4`, `FP16×FP4`, `FP4×FP4`, `FP8×FP8`, and multi-plane `UE8M0` MXFP4/MXFP8. Prove `MTL4Compiler → MTL4PipelineDataSetSerializer → MTL4Archive` zero-JIT load and `MTL4CommandBuffer` replay from Rust via `quench`. Benchmark encoder replay vs. reusable CB / ICB. |
| **M1** | **Full 1:1 Skeleton on Stage 0 Dense Model** | Local **M5 Pro 64 GB** (`≤ 8 GiB`, `Qwen3/3.5-4B`) | Build `ingot`, `crucible`, `smelt`, `forge`, `quench`, `grain`, `temper`, `flux`. Export signed `ingot`; serve via zero-Python Rust `forge` with packed `TerminalPrefill`, `MIXED` steps, GDSF-clock cache, `F_NOCACHE` SSD restore, OpenAI SSE/WS API, and poisoned-scratch qualification passing 100%. |
| **M2** | **Mac-Native MXFP4 MoE + `Qwen4-35B-A3B` Hybrid** | Local **M5 Pro 64 GB** (`≤ 32 GiB`, `GPT-OSS-20B` & `Qwen4-35B-A3B`, `4K–8K` ctx) | Land gated `grain` kernels for MXFP4/MXFP8/QA8/NVFP4 MoE, GDN recurrent state, QSA sparse attention, **`4o6kv` 4-bit KV**, PLE offload, and sparse top-k `DFlash2` speculation. Full reference parity, `xtalk`, needle, and math checks pass. |
| **M3** | **`Inkling-2-Mini` Looped-Core + Ring Verify** | Local **M5 Pro 64 GB** (`≤ 36 GiB`, `4K–16K` ctx, `max_c=2..4`) | Land looped physical layers, zero-copy 10-entry rotated ring verify (`#120`), 3-launch batched verify commits, `SiTU` MoE, `sconv`, `attn_res`, and vision packing. Full qualification + prefix restore `< 0.5 s`. |
| **M4** | **Single-Node `M5 Ultra` Concurrency & 256k Gate** | **1× M5 Ultra 256 GB** (`Qwen4-35B`, `Inkling-2`, `GLM-5.3-Flash`) | Beat `inferd` / `oMLX` / `Splash` across prefill, C1 decode, and C32–C64+ concurrency; hit `decode(128k) ≥ 90%` and `decode(256k) ≥ 85%` of 8k rate on the same binary. |
| **M5** | **Multi-Mac `lattice` TP2/TP4 + `DeepSeek-V4.1-Flash`** | **2× & 4× M5 Ultra 256 GB** | Overlapped TB5 RDMA/JACCL collectives, row-sharded prefill (`#23`), LCM canonical multi-TP `ingot`s (`#831`), Engram SSD streaming (2×) & UMA residency (4×), `lattice` signed grants. Gates: `≥1.6×` decode at TP2, `≥2.3×` at TP4, 256k sustained gate passed, single-rank fault containment verified. |

---

## 8. Immediate Open Questions (Closed by M0 on This M5 Pro)

1. **Real M5 Pro throughput of macOS 27.2.1 `metal_fp4_e2m1_format × metal_fp4_e2m1_format` and `metal_fp8_e4m3_format × metal_fp8_e4m3_format` (with and without `UE8M0` auxiliary scale planes)** vs. `int8 × int4b_format` (`QA8`) and `bfloat × bfloat`—decides whether MXFP4 or signed INT4 `QA8` is the primary prefill workhorse.
2. **Lowest host-overhead Metal 4 submission path** for ~700–1,400 dispatches/step (`MTL4ComputeCommandEncoder` fast replay vs. reusable command buffers vs. `MTLIndirectCommandBuffer`).
3. **FP16 (`half`) activation dynamic range** when pairing with `metal_fp4`/`metal_fp8` `matmul2d` (since `MPPTensorOpsMatMul2d.h` pairs `metal_fp4/fp8` with `half`, not `bfloat`).
4. **Internal SSD random 4 KiB IOPS and sustained read bandwidth** on M5 Pro / M5 Ultra for sizing `temper` SSD restores and `Engram`/`PLE` disk streaming.
5. **TB5 RDMA / JACCL collective latency at `M = 1..64`** across 2× and 4× M5 Ultra.
