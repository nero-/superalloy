# superalloy

A native Metal 4 inference engine for Apple silicon that reproduces
`NVIDIA/hyperflare-inference`'s complete architecture, invariants, and
optimization discipline 1:1 under a materials-engineering taxonomy.

## Architecture (1:1 Hyperflare Mirror)

- **`superalloy`** (`superalloy/`, `superalloy-cli/`) — Rust app library & CLI (`flare` / `flare-cli`).
- **`smelt`** (`smelt/`) — Python model-independent preparation & export (`ignition`).
- **`alloys`** (`alloys/`) — Python model recipes & reusable operator compositions (`hyperflare-recipes`).
- **`crucible`** (`crucible/`) — Rust PyO3 prep bridge, deterministic allocator, LCM assembler & signer (`heliopause`).
- **`ingot`** (`ingot/`) — Signed 16 KiB-aligned `.safetensors` runtime core + Protobuf `PreparedContract` + embedded `MTL4Archive` (`runtime_core`).
- **`forge`** (`forge/`) — Pure Rust zero-Python serving runtime: useful-work scheduler, `ContinuationPool`, GDSF-clock prefix cache, replay loop, streaming parser, HTTP/SSE/WS frontend (`helios`).
- **`quench`** (`quench/`) — Thin ObjC++20 / C-ABI Metal 4 HAL (`MTLDevice`, `MTL4CommandQueue`, `MTL4CommandBuffer`, `MTLTensor`, `MTL4Archive`, `MTLResidencySet`).
- **`grain`** (`grain/`) — MSL 4.1 (`MTLLanguageVersion4_1`) + `MetalPerformancePrimitives` GPU kernels (`flashinfer` / `b12x`).
- **`temper`** (`temper/`, `temper-mgr/`) — Unified-memory-native tiered prefix cache + `F_NOCACHE` NVMe SSD tier (`selene` / `selene-manager`).
- **`flux`** (`flux/`) — Host OS primitives: `mmap`, `F_NOCACHE`, locks, P-core pinning (`eos`).
- **`lattice`** (`lattice/`) — Multi-Mac signed-grant control plane & TB5 RDMA/JACCL transport (`orbit` + `roce`).

## Current state

No engine code yet. Research corpora live under `research/`:

- **`research/SYNC-2026-12.md`** — **Read this first.** Reconciles the pinned November corpora with `metal-kernel-review/VERDICT.md`, verified macOS 27.2.1 Metal 4 SDK headers on this M5 Pro, and Hyperflare/Recipes/FlashInfer breakthroughs through Dec 12, 2026.
- `research/hyperflare-inference/` — Nov 8 pinned Hyperflare architectural study.
- `research/superalloy-metal-backend/` — Nov 10 M5 Ultra/Metal backend & `inferd` study.
- `research/weights-formats-engines/` — Nov 10 weight formats & Mac engine landscape (`TEST-PLAN.md` holds the baseline protocol).
- `research/metal-kernel-review/` — Nov 11 adversarial review (`VERDICT.md` records corrected claims and kernel gates).
- `research/mac-vs-rtx6000/` — Nov 11 hardware economics study.

`PLAN.md` holds the complete 1:1 feature parity checklist, quant hierarchy, staged model ladder, sustained long-context gate, and M0–M5 milestones.

## Target & Hardware Ladder

- **Local testbed (verified 2026-12-14):** Apple M5 Pro, 20-core GPU, 64 GB unified memory (~51.8 GiB working set; cap dev runs at ≤36–40 GiB), **macOS 27.2.1**, **Metal 4**.
- **Production ladder:** 1× Mac Studio M5 Ultra 256 GB (~224 GiB working set, 1.2 TB/s, one `MTLDevice` over four dies), then 2× and 4× over TB5 RDMA/JACCL (`lattice`).
- **Staged model ladder:** Stage 0 dense 1.7B–4B smoke → Stage 1 native-MXFP4 MoE (`GPT-OSS-20B`) & `Qwen4-35B-A3B` (GDN+QSA+PLE+`4o6kv`+DFlash2) → Stage 2 `Inkling-2-Mini` (looped-core, rotated ring verify, `SiTU`) → Stage 3 `GLM-5.3-Flash` (1× Ultra) → Stage 4 `DeepSeek-V4.1-Flash-1017` (2×/4× Ultra, MLA, MXFP4+CSF, DSpark, 188.8 GiB Engram).
- **Sustained long-context gate:** **decode(128k) ≥ 90% and decode(256k) ≥ 85% of the 8k rate**, per stream and aggregate, on the same binary.

## Core Decisions

- **Language, 3-repo DAG & separation:** Acyclic dependency DAG `grain` (leaf) ← `superalloy` (core) ← `alloys` (recipes), enforced by `tests/preparation/test_core_boundary.py` (`smelt/components/` holds strictly the 13 `forge`-ABI modules and never imports `alloys`). Python prepares (`smelt` + `alloys`); Rust serves (`forge` + `temper` + `flux` + `lattice`) with **zero Python at serve time**; `quench` (ObjC++20/C-ABI) bridges Metal 4; `grain` (MSL 4.1 + MPP) owns GPU kernels.
- **Weight & KV contract (updated for macOS 27.2.1 + `VERDICT.md`):**
  - Container is always strictly validated native `safetensors` (16 KiB-aligned inside signed `ingot` cores; sub-byte/1-byte `MTLTensor` rows pad `strides[1]` to 128 bytes [`align_up(K, 256)` for 4-bit, `align_up(K, 128)` for 8-bit] with `UE8M0` scale rows strided at `S_elems / 32` bytes and NT `transpose_right = true`).
  - **Primary Mac-native formats:** **OCP `MXFP4`/`MXFP8`** (`E2M1`/`E4M3`, g32, `UE8M0`—exact native macOS 27 `MTLTensor` / `tensor_blockwise` multi-plane format, paired with per-row power-of-two `bfloat → half` pre-scaling on `half × fp4_e2m1` to preserve BF16 dynamic range) and **signed `INT4` g64 affine (`QA8`: `int8_t × int4b_format → int32_t`)** (proven 223 TOPS, BF16-safe, lossless MLX/AWQ/GPTQ/GGUF `Q4_K`/`Q5_K`/`Q4_0` intake).
  - **Compatibility intake:** **NVFP4** (`E2M1`, g16, `E4M3` + FP32 global, optional CSF) is supported directly via custom MSL 4.1 kernels (`<metal_packed_numeric>` `unpack<bfloat>`) for NVIDIA QAD checkpoints (`Qwen4-35B-A3B`, `Inkling-2-Mini`, draft heads) and is **never** lossily converted to integer affine.
  - **KV cache:** Native **`4o6kv`** (block-16 `E2M1+E4M3` 4-or-6 L1-MAE), **FP8/INT8**, and **BF16** fallback.
- **Execution model:** Prepared `Program` catalog per shape bucket (with symbolic `(AllocationId, offset)` bindings rebased at load time), precompiled at `MTLLanguageVersion4_1` into fat `[air64 + applegpu]` `MTL4Archive` binaries via `MTL4Compiler` + `MTL4PipelineDataSetSerializer` (`CaptureBinaries` only; loaded via `newLibraryWithURL:` + `newArchiveWithURL:` with zero runtime shader JIT in `forge`), encoded with `MTL4CommandQueue` + `MTL4CommandBuffer` + queue-attached `MTLResidencySet` + fence-gated double-buffered `MTL4CommandAllocator`.
- **Scheduling & cache:** Useful-work-per-second scheduler over prepared programs (`Prefill`, `TerminalPrefill`, `MIXED`, speculative decode), KV-byte + state-slot admission, GDSF-clock eviction over immutable complete-state prefix checkpoints (`ContinuationPool` + `PageId` planes), zero-copy UMA retention + `F_NOCACHE` NVMe `temper` tier.

## Rules for this repository

- **Do not benchmark rival engines yet.** Baselines are for later, once there is something of ours to compare. `research/weights-formats-engines/TEST-PLAN.md` stays as the protocol to run then.
- **Kernel work follows the `metal-kernel` gate:** no `grain` kernel is reported working without a reference comparison, a boundary sweep (`tile ± 1`), a poisoned-buffer replay, and a measured roofline number against this machine's measured ceilings.
- **Xcode is not installed** on the development machine (Command Line Tools only, macOS 27.2.1 SDK). `MTL4Compiler` + `MTL4PipelineDataSetSerializer` → `MTL4Archive` work directly under CLT (no Xcode needed for prep-time compilation or zero-JIT serving); offline `xcrun metal` needs Xcode (`xcodebuild -downloadComponent MetalToolchain`).
- **No environment-variable behavior toggles** in `forge`, `smelt`, `alloys`, or `grain`. Configuration belongs in alloy declarations, config files, or CLI flags.
- **Research is written to disk.** A session that produced only chat is a session that lost its work.
