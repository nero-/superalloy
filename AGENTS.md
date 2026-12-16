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

**M0, M1, and M2 (Weeks 1–4) are 100% complete and verified on Apple M5 Pro.** All 10 Rust crates (`flux`, `quench`, `ingot`, `temper`, `temper-mgr`, `lattice`, `forge`, `superalloy`, `superalloy-cli`, `crucible` — with `#505` `CoreParameter` & zero `libpython`), Python `smelt` (HF/MLX/GGUF/NVFP4/Quark/CSF intake, calibrated quantization, `CheckpointOverlay`, DUO sidecar loader & FP64 $Q$-rotation composer, `126/126` tests), `grain` (**47 MSL 4.1 modules / 135 PSOs / 846/846 gate checks**), and `alloys` (`qwen3_dense`, `qwen3_5_gdn`, `gpt_oss`, `qwen4_moe` + DUO, `78/78` tests) are live and passing. Next up: **M3 (`Inkling-2-Mini` looped-core + rotated ring verify `#120` + `SiTU` + `sconv` + `attn_res` + vision, local M5 Pro `≤ 36 GiB`)** while M4–M5 await Mac Studio M5 Ultra hardware (`benchmarks/studio_day1_calibrate.sh` ready).

Research corpora under `research/`:

- **`research/mac-quantization-strategy/report.md`** — **2026-12-16 Quantization, Canary Ladder, CSF & `jmni-cortex`/WARMIND Strategy** (governs M2–M5 format selection, `PQA8` kill-switch, GDN `S_t` law, `DS41F-1214`, 2-phase CSF, and DUO sidecar interop).
- **`research/SYNC-2026-12.md`** — Reconciles the November corpora with `VERDICT.md`, macOS 27.2.1 Metal 4 SDK headers, Hyperflare/Recipes/FlashInfer PRs, and M0/M1/Dec-16 findings.
- `research/m0-m5pro-roofline.md`, `research/m1-stage0-qualification.json`, and `research/m2-w{1..4}-*.json` — Verified M5 Pro hardware roofline, M1 G1–G8, and M2 Weeks 1–4 receipts (`PQA8` 44.67 net TOPS GO, `4o6kv` 2.44× 32k decode, real `Qwen3-1.7B` 8-arm shootout, MoE `98.7%` roofline, fused DUO sidecar `0.044%` overhead).
- `research/{hyperflare-inference,superalloy-metal-backend,weights-formats-engines,metal-kernel-review,mac-vs-rtx6000}/` — Historical Nov 2026 corpora (`weights-formats-engines/TEST-PLAN.md` holds the post-M2 baseline protocol).

`PLAN.md` holds the complete 1:1 feature parity checklist, updated Apple10 NAX quant hierarchy, 5-rung canary ladder, Week 1–4 M2 sprint, and M0–M5 milestones.

## Target & Hardware Ladder

- **Local testbed (verified 2026-12-14):** Apple M5 Pro, 20-core GPU, 64 GB unified memory (~51.8 GiB working set; cap dev runs at ≤36–40 GiB), **macOS 27.2.1**, **Metal 4**.
- **Production ladder:** 1× Mac Studio M5 Ultra 256 GB (~224 GiB working set, 1.2 TB/s, one `MTLDevice` over four dies), then 2× and 4× over TB5 RDMA/JACCL (`lattice`).
- **5-Rung canary ladder:** Rung 0 dense + GDN (`Qwen3-1.7B`, `Qwen3-4B`, `Qwen3.5-4B`) → Rung 1 native-MXFP4 MoE (`GPT-OSS-20B`, `K=2880→3072`) → Rung 2 hybrid (`Qwen4-35B-A3B`: GDN+QSA+PLE+`4o6kv`+DFlash2+`jmni-cortex`/WARMIND DUO) → Rung 3 looped-core (`Inkling-2-Mini`: rotated ring verify, `SiTU`) → Rung 4 Studio (`GLM-5.3-Flash` 1× Ultra; `DeepSeek-V4.1-Flash-1214` 2×/4× Ultra / 1× 512 GB, native MXFP4+CSF, DSpark, 188.8 GiB Engram).
- **Sustained long-context gate:** **decode(128k) ≥ 90% and decode(256k) ≥ 85% of the 8k rate**, per stream and aggregate, on the same binary.

## Core Decisions

- **Language, 3-repo DAG & separation:** Acyclic dependency DAG `grain` (leaf) ← `superalloy` (core) ← `alloys` (recipes), enforced by `tests/preparation/test_core_boundary.py` (`smelt/components/` holds strictly the 13 `forge`-ABI modules and never imports `alloys`). Python prepares (`smelt` + `alloys`); Rust serves (`forge` + `temper` + `flux` + `lattice`) with **zero Python at serve time**; `quench` (ObjC++20/C-ABI) bridges Metal 4; `grain` (MSL 4.1 + MPP) owns GPU kernels. Keep MLX 100% out of `forge` runtime (lossless `smelt` intake only).
- **Weight, KV & Sidecar contract (updated 2026-12-16 for M0/M1 M5 Pro silicon findings):**
  - Container is always strictly validated native `safetensors` (16 KiB-aligned inside signed `ingot` cores; sub-byte/1-byte `MTLTensor` rows pad `strides[1]` to 128 bytes [`align_up(K, 256)` for 4-bit, `align_up(K, 128)` for 8-bit] with `UE8M0` scale rows strided at `S_elems / 32` bytes and NT `transpose_right = true`).
  - **Apple10 NAX quant hierarchy:** Only long-K `int8 × int8 → int32` reaches 2× BF16 (`63.84 TOPS` Pro / `223 TOPS` Ultra); **avoid simple FP8/MXFP8 (`20.81 TF`) and W4A4 MXFP4 (`17.43 TF`) on Mac.** Dual-track primary formats:
    - **W4A16 OCP `MXFP4`** (`half × fp4_e2m1` inline + per-row $2^e$ `bfloat→half` pre-scale, `4.25 bpw`, `23.64 TF`, `92.15%` decode BW) calibrated with `MR-GPTQ`/`GPTAQ` + `Midmax`/`OAS` (**never** apply `4/6` to `UE8M0` MXFP4 weights).
    - **Signed `INT4` g64 `QA8`** (`gemm_qa8_tgi8` `25.88 net TOPS`) + **`PQA8` long-K `W4A8`** (`UINT4 → int8_t` in `[-119, 119]` + offline rotations; **UNCONDITIONAL GO at `44.67 net TOPS` / `386.9 GB/s`** on M5 Pro, `+37%` over BF16 / `+90%` over MXFP4), plus **long-K `W8A8` INT8** (`48.70 net TOPS` / `63.84 raw`) for sensitive dense layers / `lm_head` / quality-first mode.
  - **Lossless intake:** `NVFP4` (custom MSL W4A16, never converted to affine), `MLX` affine 4/8b, `GGUF` (`Q4_0/Q4_1/Q8_0/Q4_K/Q5_K`; hard error on `Q6_K/Q3_K/Q2_K`), and 2-phase `CSF` (`csf_32x2_v1` / slab `csf`).
  - **KV & hybrid state:** Native **`4o6kv`** (block-16 `E2M1+E4M3` 4-or-6 L1-MAE), **FP8/INT8**, and **BF16** fallback; **GDN recurrent state `S_t` MUST remain BF16/FP32** (never 4-bit/uncompensated 8-bit).
  - **DUO Steering Sidecars (`jmni-cortex` + `WARMIND`):** Whitelist `"jmni-cortex-duo-steering-sidecar"` & `"warmind-qwen4-duo-steering-sidecar"` alongside `flare-runtime-steering-v1/v2/v3`, leave scalar `strength >= 0` uncapped, compose under orthogonal rotation $Q$ via offline FP64 $\tilde{B}_L = B_L Q^\top$, and fail closed if non-unit `attn_row_gain` meets a $Q$-rotated stream.
- **Execution model:** Prepared `Program` catalog per shape bucket (with symbolic `(AllocationId, offset)` bindings rebased at load time), precompiled at `MTLLanguageVersion4_1` into fat `[air64 + applegpu]` `MTL4Archive` binaries via `MTL4Compiler` + `MTL4PipelineDataSetSerializer` (`CaptureBinaries` only; loaded via `newLibraryWithURL:` + `newArchiveWithURL:` with zero runtime shader JIT in `forge`), encoded with `MTL4CommandQueue` + `MTL4CommandBuffer` + queue-attached `MTLResidencySet` + fence-gated double-buffered `MTL4CommandAllocator`.
- **Scheduling & cache:** Useful-work-per-second scheduler over prepared programs (`Prefill`, `TerminalPrefill`, `MIXED`, speculative decode), KV-byte + state-slot admission, GDSF-clock eviction over immutable complete-state prefix checkpoints (`ContinuationPool` + `PageId` planes), zero-copy UMA retention + `F_NOCACHE` NVMe `temper` tier.

## Rules for this repository

- **Do not benchmark rival engines yet.** Baselines are for later, once there is something of ours to compare. `research/weights-formats-engines/TEST-PLAN.md` stays as the protocol to run then.
- **Kernel work follows the `metal-kernel` gate:** no `grain` kernel is reported working without a reference comparison, a boundary sweep (`tile ± 1`), a poisoned-buffer replay, and a measured roofline number against this machine's measured ceilings.
- **Xcode is not installed** on the development machine (Command Line Tools only, macOS 27.2.1 SDK). `MTL4Compiler` + `MTL4PipelineDataSetSerializer` → `MTL4Archive` work directly under CLT (no Xcode needed for prep-time compilation or zero-JIT serving); offline `xcrun metal` needs Xcode (`xcodebuild -downloadComponent MetalToolchain`).
- **No environment-variable behavior toggles** in `forge`, `smelt`, `alloys`, or `grain`. Configuration belongs in alloy declarations, config files, or CLI flags.
- **Research is written to disk.** A session that produced only chat is a session that lost its work.
