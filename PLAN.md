# superalloy — 1:1 Hyperflare Architecture for Apple Silicon (Metal 4)

Updated 2026-12-16 (M0 & M1 Complete; Dec 16 Quantization, Canary Ladder, CSF & DUO Sidecar Strategy Integrated). Reconciles `research/SYNC-2026-12.md`, `research/m0-m5pro-roofline.md`, `research/m1-stage0-qualification.json`, and `research/mac-quantization-strategy/report.md` with:
1. Full 1:1 architectural, runtime-ABI, and feature parity with **`NVIDIA/hyperflare-inference`** (through `#979`), **`local-inference-lab/hyperflare-recipes`** (through `#324`), and **`local-inference-lab/flashinfer`** (through `#339`) under **`superalloy`'s materials-engineering taxonomy**.
2. Silicon-verified **macOS 27.2.1 Metal 4 + MSL 4.1 (`MTLLanguageVersion4_1`) SDK** contracts on the local testbed (**Apple M5 Pro, 20-core GPU, 64 GB unified memory**), including native multi-plane `MTLTensor` & inline `tensor_blockwise` `UE8M0` block-32 scales (**OCP MXFP4 / MXFP8**), `<metal_packed_numeric>` hardware `pack`/`unpack` intrinsics, `MPPTensorOpsMatMul2d` (`FP4×FP4`, `FP16×FP4`, `FP8×FP8`, `FP16×FP8`, `INT8×INT4`, `BF16×INT4`, `INT8×INT2`), and zero-source / zero-JIT fat `MTL4Archive` pipeline loading.
3. Adversarial corrections from `research/metal-kernel-review/VERDICT.md`, numerical range/stride laws verified on M5 Pro hardware, and unambiguous M0/M1 specifications ready for immediate implementation.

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

## 2. Materials-Engineering Architecture, 3-Repo Split & Invariants

Hyperflare's core insight is **ownership and contract separation**: *Python prepares; Rust serves; native GPU code executes prepared contracts with zero steady-state allocation or compilation.* Every subsystem maps 1:1 to its Hyperflare counterpart:

| `superalloy` Component | Repo | Hyperflare Equivalent | Language | Responsibility |
|---|---|---|---|---|
| **`superalloy`** (`superalloy` / `superalloy-cli`) | `superalloy` | `flare` / `flare-cli` | **Rust** | Application library & CLI (`run`, `export`, `inspect`, `sign`, `trust`, `doctor`, `models`, `lattice`), parallel HTTP/2 Hub downloads, hardlinked `.verified` core cache, publisher trust store. |
| **`smelt`** (`smelt/`) | `superalloy` | `ignition` | **Python 3.12+** | Recipe-free preparation orchestrator: planning, checkpoint inspection, kernel autotuning, `CoreStorage` lifetime planning, MSL 4.1 compilation via `MTL4Compiler`, `MTL4Archive` serialization, static `Program` capture, signed `ingot` export, and the 13 `forge`-ABI interface modules. |
| **`alloys`** (`alloys/`) | `alloys` | `hyperflare-recipes` | **Python 3.12+** | Official model recipes (math, checkpoint mapping, `ContinuationPool` layouts, controllers, speculative wiring, model-card sampling defaults), reusable Metal 4 operator compositions (`alloys/components/`), references, and qualification suites (`qualify/`). |
| **`crucible`** (`crucible/`) | `superalloy` | `heliopause` | **Rust (PyO3)** | CPython extension (`superalloy_crucible`): preparation storage allocator, `MTL4Compiler` / `MTL4Archive` bundler, constructive LCM 16 KiB payload assembler, Ed25519 core signer, and `qualification`-gated native replay diagnostics. |
| **`ingot`** (`ingot/`) | `superalloy` | `runtime_core` / `core` | **Rust + Protobuf** | Signed 16 KiB-aligned `.safetensors` runtime core format (directory & packed forms), versioned Protobuf `ServingContract` / `PreparedContract` validator, payload descriptors, symbolic relocations, and embedded `MTL4Archive` fat binaries. |
| **`forge`** (`forge/`) | `superalloy` | `helios` | **Rust** | Zero-Python serving runtime: contract loader, GDSF-clock `PrefixCheckpointCache` + `ContinuationPool`, useful-work scheduler, double-buffered replay executor, byte-exact streaming parser, `llguidance` tool grammars, Axum HTTP/SSE/WebSocket frontend. |
| **`quench`** (`quench/`) | `superalloy` | `helios` CUDA driver shim | **ObjC++20 / C-ABI + Rust** | Narrow (~1.5k LOC) static HAL wrapping macOS 27 `MTLDevice`, `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTL4Compiler`, `MTL4PipelineDataSetSerializer`, `MTL4Archive`, `MTLTensor`, `MTLResidencySet`, `MTLSharedEvent`, and `MTL4CounterHeap`. Batched C-ABI step encoding with zero per-dispatch FFI overhead. |
| **`grain`** (`grain/`) | `grain` | `flashinfer` / `b12x` | **MSL 4.1 + MPP + Python** | Leaf GPU kernel library: MSL 4.1 & `MetalPerformancePrimitives` (`matmul2d`, `tensor_blockwise`, `<metal_packed_numeric>`), kernel parameter ABI headers, Python specialization catalog, and standalone 4-artifact `metal-kernel` gate harness. |
| **`temper`** (`temper/` + `temper-mgr/`) | `superalloy` | `selene` / `selene-manager` | **Rust** | Tiered prefix-cache store: zero-copy unified-RAM retention + content-addressed `F_NOCACHE` NVMe disk tier + optional cross-process shared pool (`temper-mgr`). Zero Metal dependency inside `temper`. |
| **`flux`** (`flux/`) | `superalloy` | `eos` | **Rust** | Host OS primitives (`mmap`, `fcntl(F_NOCACHE)`, `preadv`, `flock`, `mlock`, QoS / P-core thread pinning, `recommendedMaxWorkingSetSize` probing, clean page-cache release). |
| **`lattice`** (`lattice/`) | `superalloy` | `orbit` + `roce` | **Rust** | Multi-Mac signed-grant control plane and Thunderbolt 5 RDMA / JACCL collective transport (TP2/TP4). |

### Three-Repository Acyclic Dependency DAG & Boundary Enforcement

```
grain (leaf: MSL 4.1 + MPP kernels, C-ABI param headers, Python catalog, 4-artifact gate harness)
  ▲
  ├── superalloy (Python smelt[prepare] imports grain & superalloy_crucible;
  │               Rust forge/ingot/quench/temper/flux/lattice have ZERO Python, grain, or alloys dependency)
  ▲
  └── alloys (depends on smelt[prepare], superalloy_crucible, and grain;
              exposes recipe-enabled CLI by passing Recipe tuples to smelt.cli.main(recipes=...))
```

Enforced in CI by `superalloy/tests/preparation/test_core_boundary.py` (1:1 mirror of Hyperflare's `test_core_boundary.py`):
1. **`grain` imports neither `superalloy` nor `alloys`.** Its 4-artifact gate harness compiles and runs kernels directly against `Metal.framework` so kernel verification never forms a cycle with `smelt` or `quench`.
2. **`smelt` never imports `alloys` or `qualify`**, contains no `smelt/recipes/` directory, and implements no plugin discovery framework.
3. **`smelt/components/` contains strictly the 13 `forge`-ABI runtime interface modules** (plus `__init__.py`):
   `capacity`, `collectives`, `completion`, `engram`, `grain_sampling` (mirroring `flashinfer_sampling`), `logprobs`, `ngram_delivery`, `readiness`, `sampling`, `state`, `state_transfer`, `vision_delivery`, `vision_state`.
   All model operators (projections, MoE, attention, MLA, QSA, GDN, PLE, mHC, RoPE, norms, speculative drafting) live in `alloys/components/`.
4. **Rust crates (`forge`, `ingot`, `crucible`, `quench`, `temper`, `flux`, `lattice`, `superalloy`) contain zero references to `alloys` or recipe names.**

### Non-Negotiable Architectural Invariants (1:1 Hyperflare Fidelity)

1. **Zero Python at serving time.** `superalloy run INGOT` links `forge` + `ingot` + `quench` + `temper` + `flux` + `lattice` only—no `libpython`, no `MTL4Compiler`, no shader source strings. Diagnostic `smelt debug-serve [--direct [--eager]]` (using `crucible`'s `qualification` feature for native in-process replay, or `--direct` for Python scheduling) exists solely for fault isolation and qualification—never for serving or comparative benchmarks.
2. **`PreparedContract` is validated data, never a policy switch.** No `supports_*` / `can_*` booleans, model-name enums, callbacks, or per-model branches inside `forge`. Tool parsers, reasoning parsers, image preprocessors, and image layouts use four independent typed enum selectors (enum `0` = unspecified, rejected) that never select scheduling, cache policy, text packing, or completion rules.
3. **Fail in `smelt` or admission, never silently degrade in `forge`.** Unsupported capacities, shapes, quant contracts, GPU-family mismatches, or memory overcommit fail deterministically before GPU execution. Steady-state serving performs **zero `MTLBuffer`/`MTLHeap` allocations, zero shader compilation, and zero program recapture**.
4. **Explicit 4-class `CoreStorage` lifetimes + 2 runtime-sized cache groups + symbolic Metal relocations:**
   - **Preparation/fixed classes:** (a) `PersistentWeights` (16 KiB-aligned immutable weights & rotary/metadata tables), (b) `RetainedStorage` (cross-program state, split-K/W4A16 barriers, expanded CSF scratch, collective buffers, startup-tuned outputs, persistent request-slot state), (c) `ScratchArena` (program-local temporaries, 256-byte aligned, 1D strip-packed, cleared on export and poisoned during qualification), and (d) `Transient` (disposable loading/autotuning pools retired and page-cache-dropped before final sizing).
   - **Runtime-sized dynamic groups (`Sizing`):** `STATE_ROWS` (1 allocation per rank: `ContinuationPool`) and `KV_PAGES` (1+ page planes per rank). Sized once at `forge` load time after fixed resources load, leaving `reserve_bytes` + a 64 MiB Metal driver margin and requiring `>= 8,192` cached tokens per active request.
   - **Symbolic Metal address binding (critical CUDA→Metal rule):** Because Metal assigns `MTLBuffer.gpuAddress` dynamically per process (no fixed-address `cuMemAddressReserve`), `ingot` programs encode all buffer bindings symbolically as `(AllocationId, byte_offset)` (and tensor bindings as `TensorDescId`), rebased once at `NativeModel::load` onto live `MTLBuffer.gpuAddress` / `MTLTensor.gpuResourceID`. Raw process-local pointers inside persistent buffers are forbidden unless declared in `Allocation.relocations` (`TypedRelocation` 64-bit pointer patch applied before replay).
5. **Poisoned-executor fail-stop & unconfirmed-drain retention.** Worker recovery is unsupported. Any `MTL4CommandQueueError` (`Timeout`, `OutOfMemory`, `AccessRevoked`, `NotPermitted`, `Internal`), invalid completion record, rank consensus mismatch, or worker panic transitions the executor permanently to `Poisoned`: active and new requests fail cleanly (`HTTP 500` or terminal SSE `error` without `[DONE]`; `/health` reports unhealthy). If GPU completion via `MTLSharedEvent` cannot be confirmed within the shutdown drain deadline, `NativeResources` intentionally retains all `MTLBuffer`s, `MTLHeap`s, `MTLResidencySet`s, and `MTLDevice` handles until process exit.
6. **No environment-variable behavior toggles.** Every option lives in the alloy declaration, config file, or CLI flag (`RebuildManifest` records exact `reproduction_args`). Tests may read `SUPERALLOY_RUN_METAL_TESTS=1` or snapshot paths only to locate inputs/opt into GPU tests, never to alter code behavior.
7. **Backward-compatible versioned `ingot` cores across 3 independent version domains.** `execution_abi` (descriptive, never a loading gate), `model_contract` (v1..3, validated structurally), and `payload_format` (v2). Protobuf additions preserve prior defaults (`completion_token_capacity` absent or `0` resolves to **`8`**; removed fields/enums `reserved`). Two fields strictly reject absence/out-of-range: `vision` (`VisionCapacity` must be non-null; text-only cores encode explicit all-zeros with empty `patch_capacities`) and `GraphContract.embedding_tables` (must be empty when no tables ship, and every index must be `< catalog.len()`).

---

## 3. Verified macOS 27.2.1 Metal 4 & MSL 4.1 SDK Contracts

Verified directly against `/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk` headers and live execution on this Apple M5 Pro (`macOS 27.2.1`, build `26B131`):

1. **`id<MTLDevice>` Owns All Metal 4 Factory Methods (No `MTL4Device` Protocol Exists):**
   - `MTLCreateSystemDefaultDevice()` / `MTLCopyAllDevices()` returns `id<MTLDevice>`, which exposes `newMTL4CommandQueueWithDescriptor:error:`, `newCommandAllocatorWithDescriptor:error:`, `newCommandBuffer`, `newArgumentTableWithDescriptor:error:`, `newCompilerWithDescriptor:error:`, `newPipelineDataSetSerializerWithDescriptor:`, `newArchiveWithURL:error:`, `newTensorWithDescriptor:attachments:error:`, `newResidencySetWithDescriptor:error:`, `newCounterHeapWithDescriptor:error:`, and `queryTimestampFrequency`.
   - Capability gates: `[device supportsFamily:MTLGPUFamilyMetal4]` (required) and `[device supportsFamily:MTLGPUFamilyApple10]` (M5+ neural accelerators; M4 and earlier route around Apple10 NAX tile assumptions).
2. **MSL 4.1 (`MTLLanguageVersion4_1`) Is Mandatory:**
   - `MTLLanguageVersion4_0` (macOS 26.0) does **not** expose `metal_fp4_e2m1_format`, `metal_fp8_e4m3_format`, `metal_fp8_ue8m0_format`, `tensor_plane_scales`, or `tensor_blockwise`. `quench` and `grain` must compile with `MTLCompileOptions.languageVersion = MTLLanguageVersion4_1` (macOS 27.0+).
   - Cooperative-tensor loops in MSL 4.1 use `#pragma clang loop unroll(full)` and `cT.is_valid_element(i)` (Apple's header comment `#pragma unroll full` / `cT.get_mask(i)` fails compilation under `<metal_stdlib>`).
   - Every `matmul2d` cooperative-tensor pipeline sets `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup = MTLSizeMake(32 * num_simdgroups, 1, 1)` (`MTL4ComputePipeline.h:49`).
3. **Zero-MSL, Zero-JIT `MTL4Archive` Capture & Load Contract (60 µs/PSO Verified on M5 Pro):**
   - **Capture (`smelt` / `crucible`):** Configure `MTL4PipelineDataSetSerializerDescriptor.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries` (`1 << 1`) **only**—do **not** OR `CaptureDescriptors`, which causes `serializeAsArchiveAndFlushToURL:error:` to return `NO` on macOS 27.2.1. Attach the serializer to `MTL4CompilerDescriptor.pipelineDataSetSerializer`, compile all pipelines, and call `serializeAsArchiveAndFlushToURL:error:`.
   - **Fat archive structure & load (`ingot` / `quench`):** The serialized `.mtl4archive` is a universal fat binary containing `[air64: MetalLib]` + `[applegpu: Mach-O 64-bit GPU executable]`. Because `[MTL4Archive newComputePipelineStateWithDescriptor:error:]` asserts that `computeFunctionDescriptor` and `MTL4LibraryFunctionDescriptor.library` are non-nil (and `MTLDevice` provides `newArchiveWithURL:` without `newArchiveWithData:`), `ingot` authenticates and materializes the zstd-compressed archive slice into the immutable content-addressed `.verified` blob cache, and `quench` opens **that same URL** via both `[device newLibraryWithURL:url error:&err]` (binds `air64` function stubs, zero MSL source!) and `[device newArchiveWithURL:url error:&err]` (loads `applegpu` machine code in ~60 µs/PSO, zero backend JIT!).
4. **`MTL4CommandQueue`, Unified `MTL4ComputeCommandEncoder`, `MTLResidencySet`, & Fencing:**
   - `MTL4ComputeCommandEncoder` unifies compute dispatches (`dispatchThreadgroups:threadsPerThreadgroup:`, `dispatchThreadgroupsWithIndirectBuffer:`, `executeCommandsInBuffer:`) **and** memory/blit commands (`copyFromBuffer:...`, `copyFromTensor:...`, `fillBuffer:range:value:`) in a single encoder without pass switches. Intra-encoder ordering uses `[enc barrierAfterEncoderStages:beforeEncoderStages:visibilityOptions:]` (`MTL4VisibilityOptionDevice` when flushing memory writes across dependent dispatches/blits; `MTL4VisibilityOptionNone` for execution-only barriers).
   - `MTL4CommandBuffer` is committed in arrays via `[queue commit:cbs count:n options:opts]`, fenced via `[queue signalEvent:sharedEvent value:seq]` / `[queue waitForEvent:sharedEvent value:seq]`, monitored for GPU errors via `MTL4CommitOptions addFeedbackHandler:`, and timed via `MTL4CounterHeap` (`MTL4CounterHeapTypeTimestamp`, resolved into double-buffered timing buffers).
   - **Residency:** Register persistent weights, `ContinuationPool`, `KV_PAGES` planes, `MTLTensor` handles, and any ICB-referenced `MTLComputePipelineState`s on a persistent queue-level `MTLResidencySet` via `[queue addResidencySet:set]` (up to 32 sets/queue). Never rely solely on CB-level `useResidencySet:` across resets because `[cb beginCommandBufferWithAllocator:]` clears prior CB residency attachments (`MTL4CommandBuffer.h:66`).
   - **Allocator reuse safety:** While `[cb endCommandBuffer]` detaches an `MTL4CommandAllocator` for encoding additional CBs in the same frame, `[allocator[frame] reset]` **must never be called until `sharedEvent.signaledValue >= frame_fence[frame]`** (`MTL4CommandAllocator.h:48`).
5. **`MTL4ArgumentTable` (31-Slot Cap) & `MTLTensor` vs `tensor_inline` + `tensor_blockwise`:**
   - `maxBufferBindCount <= 31`. `[enc setArgumentTable:table]` snapshots bindings at each dispatch call, so one table per encoder can update changed slots between dispatches.
   - Raw buffers bind via `[table setAddress:gpuAddr atIndex:i]`; host `MTLTensor` (`tensor_handle`) binds to `[[buffer(i)]]` via `[table setResource:tensor.gpuResourceID atBufferIndex:i]`.
   - **Shader-inline multi-plane tensors (`metal_tensor:5508-5560`):** MSL 4.1 constructs multi-plane `UE8M0` block-32 tensors directly in registers from raw `MTLGPUAddress` pointers (`tensor<device metal_fp4_e2m1_format, dextents<int32_t, 2>, tensor_inline, tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>`), enabling GPU-indexed MoE expert selection over one contiguous `[E, N, ...]` weight buffer + one `[E, N, ...]` scale buffer with zero per-expert host `MTLTensor` objects.
6. **`MPPTensorOpsMatMul2d` Transpose & Stride Alignment Laws (Verified on `K = 2880` `GPT-OSS-20B`):**
   - **Compile-time transpose rule (`MPPTensorOpsMatMul2dImpl.h:6265, 6302`):** Any `matmul2d` operand carrying `tensor_plane_scales` (`UE8M0` block-32) **requires** `transpose_left == false` for left operand `A` (`dextents(K, M)`) and **`transpose_right == true` (NT layout)** for right operand `B` (`dextents(K, N)`, `[N, K]` row-major). Never pre-transpose MXFP4/MXFP8 weights to `[K, N]`.
   - **128-byte outer stride & coupled scale-stride law:** For 2-bit, 4-bit, and 8-bit tensor formats, `K` (`dimensions[0]`) must be a multiple of **32 elements**, buffer plane byte offsets must be multiples of **128 bytes**, and data row stride `S_elems` (`strides[1]`, in elements) must be a multiple of **128 bytes** (`align_up(K, 256)` for 4-bit `MXFP4`/`INT4`; `align_up(K, 128)` for 8-bit `MXFP8`/`FP8`; `align_up(K, 512)` for 2-bit `INT2`). **Silicon-verified hardware rule:** When `S_elems > K` (e.g., `GPT-OSS-20B` `K = 2880` → `S_elems = 3072`), the `UE8M0` scale plane's physical row stride **must equal `S_elems / 32` bytes (`96 B`), NOT `K / 32` (`90 B`)**, with padding elements `[K..S_elems)` zero-filled.

---

## 4. Complete 1:1 Hyperflare Feature, ABI & PR Parity Checklist

Every major mechanism from `NVIDIA/hyperflare-inference` (`#470`–`#979`), `hyperflare-recipes` (`#18`–`#324`), and `flashinfer` (`#105`–`#339`) mapped onto `superalloy`:

### A. Preparation, Program Catalog & Execution Transport (`smelt` → `ingot` → `forge` + `quench`)
- **Complete 11-Kind Prepared `Program` Catalog + Startup Tuning Producers:**
  - Serving program kinds: `Init`, `Restore`, `Snapshot`, `Prefill` (encoder-only, skips `lm_head`), `TerminalPrefill`, `ScoredPrefill`, `Decode`, `Speculative` (explicit `B, D, W, P`; width-1 `D=0` preserves draft context; **no** standalone `proposal`, `verification`, or `packed_speculative` kinds), `Mixed` (power-of-two `B >= 2`, `W in 1..=T`, `prefill_capacity` multiple of 64, binds `prefill_row: int32[1]`), `Resume` (samples from checkpoint's saved final hidden vector on complete prompt hit), and `Vision` (`B=1`, sorted `patch_capacities` multiples of `patches_per_feature`).
  - Optional `StartupTuning` producer programs execute once at `forge` load (writing opaque persistent buffers validated via `int32[1]` status `0`), before serving starts.
- **Execution ABI 6 Transport & `(16 + T)` Completion Record Contract:**
  - Every serving program binds executor-owned `frame_index: int32[1]` and monotonic positive `submission_sequence: int64[1]`, and writes `completion_records: int64[2, C, 16 + T]` (`C = max_active.next_power_of_two()`, `T = completion_token_capacity`, default `8`).
  - Exact 16 metadata fields + `T` token fields per lane (`generation`, `submission_sequence`, `consumed_tokens`, `generated_tokens`, `token_id`, `status`, `error_code`, `reserved=0`, `emitted_count`, `offered_drafts`, `accepted_drafts`, `copy_offered_mask`, `contract_reserved=-1`, `draft_cache_consumed` [`CompletionCursor`: `max(consumed - lag, 0)` or `-1`], `reserved=0`, `verification_width`, `tokens[0..T]`), plus optional `proposal_confidence: float32[2, C, draft_capacity]`, `completion_speculative_survival: float32[2, C, T - 1]`, `readiness_timestamps: int64[2, 3*N]`, and `completion_logprobs: int32[2, C, T, 258|42]` / `prompt_logprobs: int32[2, N, 43]`.
- **Two-Frame Pipelining & Serialization Rules:**
  - Only dependency-free `Decode` and `Speculative` programs may occupy both execution frames (`inflight = 2`).
  - Active grammar constraints (`llguidance`) or host string/token stops enforce `inflight == 1` (`superalloy_constrained_max_inflight == 1`). `Prefill`, `TerminalPrefill`, `ScoredPrefill`, `Mixed`, `Resume`, `Vision`, `Init`/`Restore`/`Snapshot`, host-fed pending tokens, unknown/stale cost probes, and phase transitions drain outstanding work before replay.
- **Prefill Tail Chaining & Coalesced Readbacks (`#851`)** + **1D Strip-Packing `ScratchArena` Compaction (`#849`)**.
- **Constructive LCM Canonical Weight Assembly, 16 KiB Alignment & Keyless Relocation (`#831`, `#218`, `#168`)** + **Declarative `CheckpointOverlay` & Per-Request Subspace Steering Sidecars (`#475`, `#802`, `#108`)**.
- **Zero-Recapture Sleep/Wake & Cache Reset (`#905`, `#935`)** via `MTLPurgeableStateEmpty` / released cache heaps without re-preparing programs.
- **Unified Autoregressive + Iterative Diffusion Scheduling & Typed Output Ports (`#949`–`#952`)**.
- **QoS / P-Core Thread Pinning (`#576`)**, **Clean Core File Page-Cache Release After Load** (critical on UMA so file cache never steals wired GPU headroom), & **Parallel HTTP/2 Hub Downloads + Hardlinked `.verified` Cache + `publisher.json` Trust Revocation (`v0.3.1`, `#124`, `#125`, `#744`)**.

### B. State, Memory & Prefix Cache (`ContinuationPool` + `temper` + `flux`)
- **Complete `ContinuationPool` (`[total_rows, row_bytes]`, `total_rows >= 2`, row `0` = immutable zeroed null row):**
  - Partitioned into row `0` (null row for all inactive/padded batch lanes; kernels guard writes on `active && slot > 0`), dedicated execution rows (`1 ..= max_active * state_rows_per_request`, never aliased with KV), and prefix-checkpoint snapshot rows.
  - Holds all non-KV endpoint state (partial tail pages, GDN/Mamba/KDA FP32 recurrent matrices, short-conv/PLE histories, sliding-window rings, QSA/MLA raw selector rings & anchors, final hidden vectors, pre-mixer MTP residuals, n-gram/Engram histories, rotary offsets, `consumed_tokens`).
  - Every `StateRegion` offset and `row_bytes` is **256-byte aligned**. Every `grain` kernel indexing `ContinuationPool` takes explicit `row_stride` and uses 64-bit `ulong` offset arithmetic (`ulong(row) * ulong(row_stride) + col`).
- **Unified `PageId` Planes, Prefix Identity & 4-Page Contiguous Allocator:**
  - One logical `PageId(u32)` indexes `base + u64(id) * unit_bytes` across all `KV_PAGES` planes on a rank (main K, main V, selector/index planes, latent planes, shifted draft planes).
  - Decouples `HASH_BLOCK_TOKENS = 64` BLAKE2b-128 chained token-prefix keys from physical `page_tokens` (`16/32/64/128/256`). Domain-separates checkpoints by `offload_identity` (`BLAKE2b("superalloy-prefix-state-v1", model_id, state_mode)` + 16-byte `CacheGeometry` plane fingerprint) so ordinary-decode checkpoints never load into speculative runs.
  - Allocates 4-page aligned contiguous runs so `attn_mpp` avoids the 10–14% scattered-page verify penalty.
- **Offload-Aware GDSF-Clock Eviction, Ancestor Compaction & Fence Retirement (`#979`):**
  - Ranks unpinned leaf checkpoints and single-child unpinned ancestors (`direct_pins == 0 && child_count == 1`) by GDSF-clock / `RetentionRole` (`Endpoint < Message < Anchor`).
  - `compact_ancestor` transfers `tail_pages` to the sole `heir` child while retiring only the ancestor's `SnapshotId`.
  - **Fence-gated reuse:** Logical eviction pushes `RetiredResources { pages, snapshot, retire_after: Fence }`; physical IDs return to the free pool **only** when `advance_completed(Fence)` confirms `completed_fence >= retire_after`.
- **UMA-Native Prefix Retention + `temper` `F_NOCACHE` NVMe Tier (`#906`, `#963`, `#889`, `#924`, `#750`, `#958`):**
  - **UMA law:** Never allocate a duplicate CPU-RAM `MemoryStore` copy on Apple Silicon (CPU and GPU share physical DRAM; a host RAM copy halves usable KV capacity). Keep warm checkpoints as zero-copy `PageId`s + `SnapshotId`s in the UMA GPU cache.
  - Spill evicted checkpoints (tail page planes + complete continuation row, storing zero physical IDs so restore lands in any free IDs) directly from 16 KiB-aligned `MTLStorageModeShared` buffers (or a bounded 2-window `F_NOCACHE` intake ring) to a content-addressed `F_NOCACHE` NVMe `DiskStore` with gated background write waves, coalesced copy descriptors, urgent-vs-background I/O queues, BLAKE2b record checksums, scheduler-owned coalesced restore tickets (wait-budget `< 0.5 × replaced_prefill_time` before falling back to recompute; shared-prefix fan-out; waiter-safe cancellation), and clean shutdown drain.
- **Engram / PLE Storage (`#470`, `#798`, `#929`) & Tiered Expert Slabs (`tiered_moe`, `#210`, `#264`, `#270`):**
  - **RAM mode (UMA win):** Map 16 KiB-aligned PLE/Engram `.safetensors` planes directly into `MTLBuffer` (`newBufferWithBytesNoCopy:`)—zero staging copies.
  - **SSD streaming mode:** Multi-worker `F_NOCACHE` `pread` readers, 4-way two-choice `RowCache`, resident scales (`-50.7%` cold gather), double-buffered readiness frames, and draft-width prefetching.

### C. Scheduler, Speculation, Sampling & Frontend (`forge`)
- **Useful-Work-Per-Second Scheduler:** Maximizes `(expected priced token & delivery service + decode-age continuation value) / T - (T/2) * sum(c_i)` over all eligible physical programs (`Prefill`, `TerminalPrefill`, `Mixed`, `Decode`, `Speculative`, `Resume`, `Vision`, plus joint `(Prerequisite, Inference)` pairs); entropy-dual request price updates; median-of-9 GPU duration estimator (`MTL4CounterHeap` intervals, 30 s staleness TTL); funded exploration (0.2% timing refresh, 1% UCB acceptance probe `min(1, mean + sqrt(ln(20) / (2 * aged_weight)))`); head-of-line-nonblocking KV-byte + `SnapshotId` admission (reserving prompt + 1 output page, growing 1 page ahead of decode); terminal-checkpoint preemption and priority readmission.
- **Complete Speculative Decoding Stack (`DFlash2`, `DSpark`, `Qwen/GLM MTP`, `65K History-Copy`):**
  - Single-program `propose → optional GPU causal confidence frontier allocation (FP64 joint prefix survival) → target verify → exact chain rejection sampling → rollback-by-selection + accepted-prefix commit`.
  - `QUERY_LENGTH` (host-allocated lengths summing `<= P`) vs `SPECULATIVE_PREFIX_LIMIT` (immutable per-lane ceilings reserved in KV, allocated causally on GPU within `P`).
  - Shortlist-only draft & sparse top-k target verification (`#18`, `#166`), fused target scoring + 2D probability mask + batched Markov sampling (`#463`), selector-aware pre-sliced draft logits (`#227`), 4-bit draft/Markov heads + MXFP8 draft body, FP8 draft KV (`#33`), 8-column recurrent tape-and-replay commit.
- **Captured GPU Sampling & Philox RNG Contract:**
  - Stochastic probability sampling inside the GPU program (`sampling_mode = "general"`, temperature `> 0` required; `temperature == 0` rejected with `HTTP 400`).
  - Per-slot `Philox-4x32-10` RNG state in device memory (1-row draw per request, subsequence `0`, word offset `4 * counter`), invariant to batch packing (`B=1` vs `B=4` produces identical token streams for identical seeds!).
  - Per-slot vocabulary penalty histogram (~1 MiB/slot) initialized once on prompt admission (including prefix hits) and incremented once per committed output token.
  - Sampling defaults declared per recipe from verified model-card recommendations into `DefaultSamplingParameters` (with optional inclusive `[min, max]` clamp ranges; never read from checkpoint `generation_config.json`).
- **Frontend & API Surface (`#899`, `#418`, `#809`, `#814`, `#685`, `#842`):**
  - Routes: `/health`, `/metrics` (cardinal-safe Prometheus counters/gauges), `/v1/models`, `/v1/models/{model}`, `/api/tags`, `/api/show`, `/v1/chat/completions` (JSON + SSE), `/v1/completions`, `/v1/responses` (JSON + SSE + WebSocket), `/v1/messages`, `/v1/messages/count_tokens`.
  - Exact message/prompt endpoint token-cut mapping (no partial-BPE or mid-image splits); retraction-free byte-level UTF-8/reasoning/tool streaming parser; `llguidance` strict JSON-schema tool grammars with exact numeric bounds; CPU-packed EXIF-aware PNG/JPEG/WebP/static-GIF vision workers; `return_token_ids` + `return_token_timestamps`; HTTP admission bounded to `queue_capacity + max_active` with typed `400 / 401 / 429 / 503 / 500` error mapping.

### D. Kernel & Precision Optimizations (`grain`)
1. **Zero-Copy 10-Entry Rotated Ring Verify & 3-Launch Batched Verify Commits (`#120`).**
2. **Native 4-Bit `4o6kv` KV Cache (`flashinfer#339`, `recipes#278`, `#276`):** Block-16 `E2M1 + E4M3` 4-or-6 L1-MAE quantization on K & V inside MSL 4.1 attention registers via `<metal_packed_numeric>` hardware `pack`/`unpack` (`-43.75%` KV bytes, `+75%` live KV capacity, lower long-context KL than FP8).
3. **Independent `paged_kv_write` + Adaptive Split-KV 7-Mode Paged/Sparse Attention (`#290`):** Separate capture-safe KV-write dispatch (`slot = page * page_size + offset`; negative slots suppress writes on padded rows; required because Metal has no grid-wide barrier), followed by row decode (`M=1`), 4-page-grouped `attn_mpp` (`M=2..8`) + base-2 online softmax split-KV combine, `attn_shared` chunk tiles (`M=9..256`, zero KV gather), and fused NAX flash / sparse MLA / QSA prefill (`M>=256`) with fused MRoPE KV write (`#226`), fused QSA output gate (`#206`), and fused inv-RoPE WO epilogue (`#269`).
4. **Per-M & Per-Chip Precision Dispatch:** Decode/verify (`M <= M_cross`, measured per chip in M0; `M ≈ 31` on M5) uses bandwidth-optimal `W4A16` (`qmv` / split-K tiled GEMV with `bfloat` activations); prefill (`M > M_cross`) uses the measured fastest hardware `matmul2d` path per format (`MXFP4`/`MXFP8` `UE8M0` or `QA8` `int8_t × int4b_format`), single-copy MoE FC2 fused scatter-add (`flashinfer#145`), `situ_experts`, and autotuned expanded-vs-inline CSF (`#96`, `#185`).
5. **Opt-In Quality-Gated Precision Levers:** `--target-head-quantization mxfp8` (`#40`, `#240`), `--draft-head-quantization mxfp4|nvfp4`, `--mxfp4-w4a4` (only if KL-qualified), exact BF16/FP16 K/V projections and MoE routers, fused hyperconnections/mHC (`#170`, `#324`), fused GDN/KDA/sconv commit (`#166`, `#266`).

---

## 5. Mac-Ideal Quantization & Numerical Safety Contract

**Container:** Always **native `safetensors`** (strictly validated: 100 MB header cap (`128 MiB` for `ingot` manifest tensors), gap-free non-overlapping bounds, explicit `config.json` quant metadata refuted against shapes via `bits * group == 32 * w_cols / scales_cols`). Exported `ingot` cores enforce **16,384-byte (`16 KiB` = arm64 `vm_page_size`)** alignment on header end and all payload tensor offsets/padded `mmap` extents (`align.*` padding tensors) so `forge` can zero-copy map persistent weights directly via `mmap` + `[MTLDevice newBufferWithBytesNoCopy:]` or stream via `F_NOCACHE`.

### Format Hierarchy & Hardware Numerical Guards (Updated 2026-12-16 from M0/M1 Silicon Measurements)

Measured Apple10 NAX rooflines (`research/m0-m5pro-roofline.md`, `research/mac-quantization-strategy/report.md`) establish that **only unbroken long-K `int8 × int8 → int32` doubles BF16 throughput** (`63.84 TOPS` M5 Pro / `223 TOPS` M5 Ultra vs. `32.63 TF` / `124 TF` BF16). **Simple FP8 / `MXFP8` (`20.81 TF`, 3.07× slower than INT8), W4A4 `MXFP4` (`17.43 TF`), and short-K g64-looped `QA8` (`8.93 TOPS`) are anti-patterns on Apple M5.**

| Priority | Format | Storage | Verified macOS 27.2.1 Metal 4 Execution & Numerical Safety Contract | Role in `superalloy` |
|---|---|---|---|---|
| **Primary #1 (Mac-Native Float4)** | **W4A16 OCP `MXFP4`** (`half × fp4_e2m1` inline, g32 `UE8M0`) | **4.25 bpw** | Exact 1:1 native multi-plane `MTLTensor` & inline `tensor_blockwise` (`transpose_right=true` NT `[N, K]`, `S_elems = align_up(K, 256)`, scale stride `S_elems / 32` B). Mandatory per-row $2^e$ `bfloat → half` pre-scale + FP32 epilogue rescale (`23.64 net TF`, `274.5 GB/s` = `92.15%` M1 decode). Calibrated with `MR-GPTQ`/`GPTAQ` + `Midmax`/`OAS` (**NEVER apply `4/6` to `UE8M0` weights**). | Default native float4 format (`GPT-OSS-20B`, `DeepSeek-V4.1-Flash-1214` zero-requant on 2×/4× Ultra or 1× 512 GB, calibrated `superalloy-mxfp4`). |
| **Primary #2 (Proven M5 Integer + `PQA8` Candidate)** | **Signed `INT4` g64 `QA8`** (`gemm_qa8_tgi8` / `bf16_int4_tgd`) + **Week-1 `PQA8` Long-K `W4A8`** | **4.50 bpw** | Immediate Week-1 upgrade: MLX-#4802-style staged TG-`int8` NAX (`gemm_qa8_tgi8`, `1.20–1.29×` BF16, zero checkpoint change) over proven M1 `qmv4_qa8` (`269–275 GB/s`) + `bf16_int4_tgd` (`25.58 TF`). Time-boxed Week-1 candidate **`PQA8`** (`gemm_w4a8_longk`): QServe two-level `UINT4 → int8_t` (`[-119, 119]`) + offline `SpinQuant_no_had`/`OSTQuant`/`MagR` rotations feeding unbroken long-K `int8 × int8 → int32` (**hard kill-switch if `< 35 TOPS` on M5 Pro**). | High-throughput prefill/decode track (`superalloy-w4a8`) + lossless algebraic intake for MLX affine (g32/64/128), AWQ, GPTQ, and GGUF `Q4_0`/`Q4_1`/`Q8_0`/`Q4_K`/`Q5_K` (hard error on 16-wide `Q6_K`/`Q3_K`/`Q2_K`). |
| **Primary #3 (Quality-First 8-Bit)** | **Long-K `W8A8` `INT8`** (`int8 × int8 → int32`) | **8.00 bpw** | **Only 2× native Apple10 NAX path** (`63.84 TOPS` Pro / `223 TOPS` Ultra; `qmv8_int8` decode). Strictly dominates `MXFP8` on speed (`3.07×`), mantissa precision (`7` vs `3` bits), and bytes. | Quality-first mode (`superalloy-int8`), sensitive dense layers, high-KL attention layers, `lm_head`, and optional upcast of `DS41F-1214`'s `5.72 GiB` `MXFP8` trunk. |
| **Compat Intake (NVIDIA QAD + CSF)** | **`NVFP4` W4A16** (`E2M1` g16 `E4M3` + FP32) & **2-Phase `CSF`** (`csf_32x2_v1` / slab `csf`) | **4.50 bpw** (`-4.1–4.6%` w/ CSF) | **Never** convert `NVFP4` to integer affine (`<metal_packed_numeric>` `unpack<bfloat>` in MSL 4.1). **CSF Phase A** (`smelt/quant/csf.py`, Week 2/3, ~60 LOC NumPy) provides lossless intake/encoding; **Phase B** (`csf_expand.metal`, M3/M5 Studio-scale) expands 1 layer into shared `RetainedStorage` (`+8.12 GiB` GLM / `+12.75 GiB` DS41F). | Lossless intake for `Qwen4-35B-A3B` QAD, `Inkling-2-Mini`, `GLM-5.3-Flash`, `DS41F-1214-lossless-CSF`, and draft heads. |
| **Exact / Protected & Hybrid State** | **BF16 / FP32** | **16 / 32 bpw** | Native `gemv16` + BF16 NAX (`32.63 TF`). **GDN recurrent state `S_t` MUST remain BF16/FP32** (4-bit/uncompensated 8-bit collapses GSM8K; GDN linear weights survive 4-bit subject to KL `< 0.015`). | MoE routers, shared experts, norms, 4-stream HC mixers, GDN `S_t`, default `lm_head`, controllers. |
| **KV Cache** | **`4o6kv` (4-bit)**, **FP8 (`E4M3`)/INT8**, **BF16** | **4.5 / 8.5 / 16 bpw** | Custom MSL 4.1 in-register pack/unpack inside `paged_kv_write` and paged/QSA/MLA attention using `<metal_packed_numeric>` + `4/6` L1-MAE selector + base-2 online FP32 softmax. | `4o6kv` (`-43.75%` KV bytes; `Qwen4` only `6.25 KiB/tok` = `0.78 GiB` @ 128k) for QSA/GQA/MLA; FP8/INT8 & BF16 fallback. |

### `jmni-cortex` & `WARMIND` DUO Sidecar Contract (M2 Week 4)
- **Wire Compatibility:** `smelt` whitelists `"jmni-cortex-duo-steering-sidecar"` and `"warmind-qwen4-duo-steering-sidecar"` alongside `flare-runtime-steering-v1/v2/v3`, leaves scalar `strength >= 0` uncapped (supporting `orth4c` overshoot `~4.6`), and implements `#505` `CoreParameter` (`VALUE_SOURCE_CORE_PARAMETER = 43`, BLAKE2b prefix-hash salting, bit-exact `s == 0.0` copy) plus `#475/#802` `CheckpointOverlay`.
- **Rotation Composition:** Under orthogonal rotation $Q$ (`PQA8`/`W8A8`), `qwen_rank2` / `v2` / `v3` compose algebraically via offline FP64 pre-rotation ($\tilde{B}_L = B_L Q^\top$, zero runtime FWHT); fail closed if non-unit `deepseek_rank1` `attn_row_gain` meets a $Q$-rotated residual stream. Target `< 0.5%` fused decode overhead (`subspace_steer.metal` + fused `residual_rmsnorm` epilogue).

---

## 6. Staged Model Bring-Up Ladder & Hardware Envelope

### Local Development Testbed (M0–M3 Execution Host, Verified 2026-12-14)
- **Machine:** **Apple M5 Pro**, 18-core CPU, **20-core GPU**, **64 GB unified memory** (`51.84 GiB` `recommendedMaxWorkingSetSize`, ~303 GB/s streaming BW), **macOS 27.2.1**, **Metal 4 / Apple10 / MSL 4.1**.
- **Safe Dev RAM Cap:** Hard cap active GPU residency (`MTLResidencySet.allocatedSize`) at **≤ 36–40 GiB** (`~24–28 GiB` headroom for macOS, compiler workers, and dev tools).
- **Hardware Staging Rule:** **M0 through M3 execute 100% locally on this 64 GB M5 Pro.** Stage 3–4 / M4–M5 (`1×`, `2×`, and `4×` Mac Studio M5 Ultra 256 GB) are gated on Studio hardware arrival next month; no M0/M1 deliverable depends on multi-host hardware.

| Stage / Rung | Milestone | Target Model(s) | Format | Local M5 Pro 64 GB Footprint | What It Proves |
|---|---|---|---|---|---|
| **Rung 0 (Dense + Small GDN)** | **M1 ✓ / M2 W1–W2** | **`Qwen/Qwen3-1.7B`**, **`Qwen/Qwen3-4B`**, **`Qwen3.5-4B`** (GDN hybrid) | BF16, `W8A8` INT8, `MXFP4`, `QA8`/`PQA8` + `4o6kv` (BF16/FP32 GDN `S_t`) | **~1.5–7.9 GiB** (`4K–32K` ctx, `max_c=4`) | End-to-end 3-repo stack (M1 ✓), real HF/MLX/GGUF intake, `PQA8` `≥35 TOPS` kill-switch, `4o6kv` 32k drift, calibrated `smelt quantize`, `csf.py`, GDN `S_t` immunity, and 8-arm shootout. |
| **Rung 1 (Mac-Native MXFP4 MoE)** | **M2 W3** | **`openai/gpt-oss-20b`** (20.9B / 3.6B active, `H=I=2880`, sliding+full attn + sinks) | **Native OCP `MXFP4` (`UE8M0` g32)** + `4o6kv` | **~13–16 GiB** (`4K–16K` ctx, `max_c=4`) | Grouped `tensor_inline` MoE, `K=2880→3072` (`scale_stride=96 B`) padding rule, sliding+full attention + sinks, ModelOpt/Quark/CSF intake, `CheckpointOverlay` (`#475/#802`). |
| **Rung 2 (Modern Hybrid + Spec + Sidecars)** | **M2 W4** | **`Qwen/Qwen4-35B-A3B`** (`34.84B` core [`30 GDN + 10 QSA`, `256E/top-8`, 4-stream HC] + `20.48B` PLE + `1.5B` MTP/vision) | NVFP4 QAD / `PQA8` / `MXFP4` + **`4o6kv`** (`6.25 KiB/tok`) | **~21 GiB** (SSD PLE) / **~31.5 GiB** (+PLE) | Full hybrid suite: FP32 GDN `S_t`, QSA `D=256`, `4o6kv`, `F_NOCACHE` PLE, `DFlash2` (`B/D/W/P`), `#505` `CoreParameter=43` + `jmni-cortex`/`WARMIND` DUO sidecars (`<0.5%` decode), Studio Day-1 calibration script. |
| **Rung 3 (Looped-Core + Ring Verify)** | **M3** | **`Inkling-2-Mini`** (+ `DFlash2`, looped `6..17×3`, `SiTU`, `sconv`, `attn_res`) | NVFP4 + `W8A8` INT8 | **~20–24 GiB** (`4K–16K` ctx, `max_c=2..4`) | Looped physical layers, 3× quant-error compounding, zero-copy 10-entry rotated ring verify (`#120`), 3-launch batched verify commits, vision packing, PHOTON (`C=4`). |
| **Rung 4A (1× M5 Ultra 256 GB)** | **M4** *(Studio arrival)* | `Qwen4-35B-A3B`, `Inkling-2-Mini`, **`GLM-5.3-Flash`** (320B MoE, indexed-MLA + KDA) | `MXFP4`/`PQA8`/`NVFP4` + Phase B `csf_expand` | **~100–210 GiB** (`256K–1M` ctx, C32–C64+) | Beats every Mac engine on prefill, C1 decode, C64+ concurrency; passes sustained `128k ≥ 90%` / `256k ≥ 85%` gate on one binary. |
| **Rung 4B (2×/4× M5 Ultra `lattice`)** | **M5** *(Studio arrival)* | **`DeepSeek-V4.1-Flash-1214`** (native OCP MXFP4 `557.2B` [0% padding] + `5.7 GiB` dense + `188.8 GiB` Engram) | **Zero-Requant Native `MXFP4` + Phase B `CSF`** | **456 GB (2×) / 912 GB (4×)** *(or 1× 512 GB)* | TB5 RDMA/JACCL overlapped collectives, row-sharded prefill (`#23`), LCM multi-TP `ingot`s (`#831`), Engram SSD (2×) & UMA (4×), `lattice` signed grants. |

### Performance Targets (M5 Ultra Ladder, Formula-Backed Estimates)

| Metric | 8k | 32k | 128k | 256k |
|---|---|---|---|---|
| `DeepSeek-V4.1-Flash` Decode C1, 2× M5 Ultra (TP2) | 110–140 tok/s | 108–135 | 100–125 | 96–120 |
| `DeepSeek-V4.1-Flash` Decode C8 / C16, 2× M5 Ultra | 300–420 / 420–600 | 290–400 / 400–560 | 270–370 / 370–520 | 250–340 / 340–480 |
| `DeepSeek-V4.1-Flash` Prefill, 2× M5 Ultra | 1,900–2,600* | 1,600–2,200* | 800–1,200* | 450–700* |
| `DeepSeek-V4.1-Flash` Decode C1, 4× M5 Ultra (TP4) | 220–300 tok/s | 215–290 | 200–270 | 190–250 |
| `DeepSeek-V4.1-Flash` Prefill, 4× M5 Ultra | 3,000–4,200* | 2,600–3,600* | 1,400–1,900* | 800–1,100* |

*\*Assumes proven 223 TOPS INT8 ceiling; revises upward if M0 measures native macOS 27 `half × metal_fp4_e2m1_format` or `metal_fp4_e2m1_format × metal_fp4_e2m1_format` above 223 TOPS on M5 silicon.*

**Multi-Node TP Tax:** At C1, ~122 collectives/token × ~36 µs JACCL ≈ 4.4 ms/token serial overhead. Track **collective ms/token** as a first-class metric and overlap reduce-scatter/all-reduce with residual-add, RMSNorm, and shared-expert GEMMs (`#175`, `#19`).

---

## 7. Concrete Engineering Specifications for M0 & M1

### 7.1 Three-Repository Directory, Crate & Package Blueprint

#### Repo 1: `/Users/jg/Code/grain` (`grain` — Leaf MSL 4.1 Kernel Repo)
```text
grain/
  pyproject.toml                     # Python package `grain` (zero dep on superalloy or alloys)
  include/grain/
    common.h                         # MSL 4.1 macros, 64-bit stride helpers, base-2 softmax constants
    packed_numeric.h                 # Wrappers over <metal_packed_numeric> pack/unpack & power-of-2 row scale
    abi/                             # C/MSL shared #[repr(C)] kernel argument structs (static_assert sized)
      linear.h  attention.h  norm_rope.h  state.h  sampling.h
  kernels/
    linear/                          # gemm_bf16, mxfp4_gemm, mxfp8_gemm, qa8_gemm, act_quant, qmv4, qmv8, nvfp4_w4a16
    norm_rope/                       # rmsnorm, residual_rmsnorm, qk_norm_rope, swiglu
    attention/                       # paged_kv_write, paged_decode, paged_extend, flash_prefill_nax, kv_4o6
    moe/                             # (M2+) router_topk, moe_mxfp4, moe_qa8, moe_nvfp4, fc2_scatter, situ
    state/                           # state_copy (init/snapshot/restore), save_hidden, gather_rows
    sampling/                        # philox_sample, penalty_hist, logprobs_topk, completion_finalize
  python/grain/
    __init__.py  catalog.py  specialize.py  tuning_space.py
  harness/                           # Standalone ObjC++20 + Python 4-artifact metal-kernel gate & check_kernel.py
  benchmarks/                        # M0 bandwidth, matmul2d roofline, & dispatch microbenchmarks
```

#### Repo 2: `/Users/jg/Code/superalloy` (`superalloy` — Core Engine Repo)
Independent Rust crates sharing `--target-dir superalloy-cli/target` (mirroring Hyperflare's no-workspace per-crate `Cargo.lock` discipline, or workspace-free explicit manifests) plus recipe-free Python `smelt`:
```text
superalloy/
  pyproject.toml                     # Python package `smelt` (depends on `grain`, `superalloy_crucible`, `torch`, `transformers`, `safetensors`)
  flux/                              # crate `superalloy-flux`: mmap, F_NOCACHE, preadv, flock, mlock, P-core QoS, sysctl/working-set probe, page-cache drop
  quench/                            # crate `superalloy-quench`: build.rs + include/quench.h + csrc/quench.mm + safe Rust HAL
  ingot/                             # crate `superalloy-ingot`: proto/{runtime_core,core}.proto, 16 KiB safetensors, PreparedContract, Ed25519 ProtectedCore, .verified cache
  temper/                            # crate `superalloy-temper`: HostStore, GDSF-clock Index, F_NOCACHE DiskStore, BLAKE2b records (zero Metal dep)
  temper-mgr/                        # crate `superalloy-temper-mgr`: cross-process shared record service (`temper` binary)
  forge/                             # crate `superalloy-forge`: NativeModel relocator, PrefixCheckpointCache, UsefulWorkScheduler, 2-frame ProgramExecutor, tokenizers/Jinja/llguidance, Axum HTTP/SSE/WS
  lattice/                           # crate `superalloy-lattice`: multi-Mac signed grants & TB5 RDMA/JACCL (feature-gated stub in M1–M4; active in M5)
  superalloy/                        # crate `superalloy`: shared app library (Hub HTTP/2 downloader, trust store, session lifecycle)
  superalloy-cli/                    # crate `superalloy-cli`: `superalloy` binary (`run`, `export`, `inspect`, `sign`, `trust`, `doctor`, `models`)
  crucible/                          # crate `superalloy-crucible` (PyO3 `superalloy_crucible`): prep arena, MTL4Compiler/Archive bridge, LCM 16 KiB exporter, `qualification` replay worker
  smelt/
    cli/                             # `smelt` CLI runner accepting external `recipes: Sequence[Recipe]`
    preparation/                     # core_storage.py, scratch.py, persistent.py, contract.py, programs.py, tuning.py, runtime_core.py, runtime_core_pb2.py
    components/                      # STRICTLY the 13 forge-ABI modules: capacity, collectives, completion, engram, grain_sampling, logprobs, ngram_delivery, readiness, sampling, state, state_transfer, vision_delivery, vision_state
    direct/                          # Diagnostic `smelt debug-serve --direct [--eager]`
  tests/
    preparation/test_core_boundary.py
```

#### Repo 3: `/Users/jg/Code/alloys` (`alloys` — Official Model Recipes Repo)
```text
alloys/
  pyproject.toml                     # Python package `alloys` (depends on `smelt[prepare]` and `grain`; script `alloys = "alloys.cli:main"`)
  alloys/
    cli.py                           # Passes official Recipe catalog to smelt.cli.main(...)
    components/                      # linear.py, embedding.py, vocabulary.py, rmsnorm.py, rope.py, attention.py, sampling_ defaults
    recipes/
      qwen3_dense/                   # M1 Stage 0 recipe (`Qwen/Qwen3-4B`: BF16, MXFP4, INT4 QA8)
      gpt_oss/  qwen4_moe/  inkling2/  glm53/  deepseek41/   # M2–M5 recipes
    fixtures/                        # Deterministic finite operator tuning fixtures
    reference/                       # FP64 / canonical PyTorch numerical reference modules
  qualify/
    qualify_stage0.py                # End-to-end replay, poisoned-scratch, Philox RNG, & SSD-restore qualification driver
  tests/
```

---

### 7.2 Exact `quench` C-ABI Contract (`quench/include/quench.h`)

`quench` is the sole Metal 4 boundary in `superalloy`. All ObjC++ objects stay inside `csrc/quench.mm` under ARC (`@autoreleasepool` per FFI entry); Rust interacts strictly through `#[repr(C)]` pods and opaque handles, crossing FFI **once per command-buffer chunk** on the serving hot path:

- **Opaque Handles:** `QuenchDevice`, `QuenchQueue`, `QuenchAllocator`, `QuenchCmdBuf`, `QuenchResidencySet`, `QuenchBuffer`, `QuenchHeap`, `QuenchTensor`, `QuenchCompiler`, `QuenchArchive`, `QuenchPipeline`, `QuenchSharedEvent`, `QuenchCounterHeap`.
- **Status & Error Reporting (`QuenchStatus`):** `QUENCH_OK = 0`, `QUENCH_ERR_INVALID_ARG`, `QUENCH_ERR_UNSUPPORTED_DEVICE`, `QUENCH_ERR_COMPILE`, `QUENCH_ERR_ARCHIVE`, `QUENCH_ERR_TIMEOUT` (`MTL4CommandQueueErrorTimeout`), `QUENCH_ERR_NOT_PERMITTED`, `QUENCH_ERR_OOM` (`MTL4CommandQueueErrorOutOfMemory`), `QUENCH_ERR_ACCESS_REVOKED`, `QUENCH_ERR_INTERNAL`; paired with thread-local `const char* quench_last_error(void)` so `forge::ExecutionError` retains the exact Metal operation, domain, numeric code, and localized failure reason.
- **Device Discovery & Capabilities (`QuenchDeviceInfo`):**
  - `quench_device_open(uint32_t ordinal, QuenchDevice** out)` + `quench_device_info(const QuenchDevice*, QuenchDeviceInfo* out)` returning `name[128]`, `supports_metal4`, `supports_apple10_nax`, `supports_placement_sparse`, `recommended_max_working_set_bytes`, `current_allocated_bytes`, `max_buffer_length`, and `timestamp_frequency_hz` (`[device queryTimestampFrequency]`). Fails with `QUENCH_ERR_UNSUPPORTED_DEVICE` if `!supports_metal4`.
- **Zero-Copy & Shared Buffers / Multi-Plane Tensors / Residency:**
  - `quench_buffer_alloc(QuenchDevice*, size_t len, uint32_t flags, QuenchBuffer** out)` (`MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`; Metal 4 synchronizes via explicit barriers/events, never implicit hazard tracking!).
  - `quench_buffer_wrap_nocopy(QuenchDevice*, void* page_aligned_ptr, size_t page_aligned_len, void (*dealloc)(void*, size_t, void*), void* ctx, QuenchBuffer** out)` — enforces `ptr % 16384 == 0 && len % 16384 == 0` for zero-copy `mmap`'d `ingot` weights.
  - `quench_buffer_gpu_address(const QuenchBuffer*) -> uint64_t` and `quench_buffer_contents(const QuenchBuffer*) -> void*`.
  - `quench_tensor_create(QuenchDevice*, const QuenchTensorDesc* desc, QuenchTensor** out)` — wraps `[MTLBuffer newTensorWithDescriptor:offset:error:]` for single-plane tensors and `[MTLDevice newTensorWithDescriptor:attachments:error:]` for `UE8M0` block-32 multi-plane MXFP4/MXFP8 tensors (validating `K % 32 == 0`, 128-byte offsets, and 128-byte `strides[1]`), exposing `quench_tensor_resource_id(const QuenchTensor*) -> uint64_t` (`MTLResourceID`).
  - `quench_residency_set_create`, `quench_residency_add_buffers`, `quench_residency_add_tensors`, `quench_residency_add_pipelines`, `quench_residency_commit`, `quench_residency_allocated_bytes`, and `quench_queue_add_residency_set`.
- **Preparation-Time Compilation & Zero-JIT Archive Loading:**
  - `quench_compiler_create(QuenchDevice*, bool capture_binaries, QuenchCompiler** out)` — attaches `MTL4PipelineDataSetSerializer` with `MTL4PipelineDataSetSerializerConfigurationCaptureBinaries` (`2`) only.
  - `quench_compiler_compile_library(QuenchCompiler*, const char* msl_utf8, size_t len, const char* include_dir, ...)` — sets `MTLLanguageVersion4_1`.
  - `quench_compiler_build_pipeline(QuenchCompiler*, ..., const char* fn_name, const char* archive_label, uint32_t req_threads_x, bool support_icb, QuenchPipeline** out)`.
  - `quench_compiler_flush_archive(QuenchCompiler*, const char* file_path) -> QuenchStatus`.
  - `quench_archive_open(QuenchDevice*, const char* verified_file_path, QuenchArchive** out)` — opens `verified_file_path` via **both** `newLibraryWithURL:` and `newArchiveWithURL:`.
  - `quench_archive_load_pipeline(QuenchArchive*, const char* fn_name, const char* archive_label, uint32_t req_threads_x, bool support_icb, QuenchPipeline** out)` — zero MSL source, zero JIT.
- **Batched Zero-Overhead Step Encoding & Submission (`quench_encode_and_commit`):**
  ```c
  typedef struct {
      uint8_t  slot;          // 0..30 (MTL4ArgumentTable maxBufferBindCount = 31)
      uint8_t  kind;          // 0 = MTLGPUAddress (buffer+offset), 1 = MTLResourceID (MTLTensor)
      uint16_t _pad;
      uint64_t value;         // Resolved 64-bit GPU address or MTLResourceID
  } QuenchArgBinding;

  typedef struct {
      uint32_t op_type;       // 0 = ComputeDispatch, 1 = BufferCopy, 2 = BufferFill
      uint32_t pipeline_idx;  // Index into loaded QuenchPipeline table (for ComputeDispatch)
      uint32_t grid[3];       // threadgroupsPerGrid (or copy byte size in grid[0])
      uint32_t tg[3];         // threadsPerThreadgroup
      uint32_t tg_mem_bytes;  // [[threadgroup(0)]] dynamic shared memory (multiple of 16, or 0)
      uint32_t arg_offset;    // Start index in flat QuenchArgBinding slice
      uint16_t arg_count;     // Number of bindings to update in MTL4ArgumentTable before dispatch
      uint16_t barrier_before;// Bitmask: 0=none, 1=exec-only (VisibilityNone), 2=device-flush (VisibilityDevice)
  } QuenchOpDesc;
  ```
  `quench_submit_program(QuenchQueue*, QuenchAllocator* frame_alloc, QuenchCmdBuf* cbs, size_t n_cbs, uint32_t ops_per_cb_split, QuenchPipeline* const* pipelines, const QuenchOpDesc* ops, size_t n_ops, const QuenchArgBinding* bindings, QuenchCounterHeap* timestamps, uint32_t ts_start_idx, uint64_t resolve_buf_gpu_addr, QuenchSharedEvent* fence_event, uint64_t signal_value, QuenchCommitCallback on_error_cb, void* cb_ctx)`:
  - Encodes the entire `Program` (splitting across `cbs[0..n_cbs]` every `ops_per_cb_split` ops), writes start/end GPU timestamps into `MTL4CounterHeap`, resolves timestamps, commits `[queue commit:cbs count:n_cbs options:opts]`, and calls `[queue signalEvent:fence_event value:signal_value]` in **one C-ABI call**.

---

### 7.3 M0 Execution Specification — Metal 4 Roofline & `quench` Spike (Local M5 Pro 64 GB)

**Scope:** Implement `superalloy/quench/`, `superalloy/flux/` (memory/SSD probe subset), and `grain/{include,harness,benchmarks}/`. No `smelt`/`forge` model runtime code yet. All artifacts and raw JSON measurements land on disk (`research/m0-m5pro-roofline.{json,md}`).

| Deliverable | Exact Measurement Matrix | Hard M0 Exit Gate |
|---|---|---|
| **M0.1 Streaming UMA Bandwidth Ceiling** | Device read-only (vectorized `uint4` reduction), write-only, and copy (`A → B`) across `64 MiB, 256 MiB, 1 GiB, 4 GiB` `MTLResourceHazardTrackingModeUntracked` buffers registered in a queue-level `MTLResidencySet`. Warmup 10 iters, median/p95 of 100 timed GPU-counter-heap iters. | Establish authoritative M5 Pro 20-core `BW_read`, `BW_write`, `BW_copy` GB/s denominators (expected ~290–320 GB/s). Zero page faults; `allocatedSize` matches planned bytes. |
| **M0.2 `matmul2d` & `qmv` Compute/BW Matrix** | `M ∈ {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 2048, 4096}` × `(N, K) ∈ {(4096, 4096), (5120, 5120), (11008, 4096), (4096, 2880 [padded S=3072])}` across tiles `{32×32, 64×32, 64×64, 128×64}` (`execution_simdgroups<4>`) for all 8 paths: (1) `bfloat×bfloat→float`, (2) `half×half→float`, (3) `int8×int8→int32`, (4) `QA8` (`act_quant_int8_g64` + `int8×int4b→int32` + epilogue), (5) `bfloat×int4b` per-g64 vs TG-dequant+long-K `bfloat×bfloat`, (6) `half×MXFP4 (UE8M0 g32)` (`tensor_handle` vs `tensor_inline` + **per-row power-of-two `bfloat→half` pre-scale**), (7) `MXFP4×MXFP4→float` (`bfloat→MXFP4` pack + MMA), (8) `MXFP8×MXFP8→float` (`bfloat→MXFP8` pack + MMA), plus `qmv4` (`MXFP4` & `QA8`) at `M=1..64`. | Every kernel passes all 4 `metal-kernel` gate artifacts (including `|x| = 1e5` BF16 outlier test proving `half×MXFP4` pre-scale never overflows to `NaN`/`Inf`, plus `K=2880→3072` padded stride parity). Produces exact per-format TFLOPS/TOPS table and `qmv`→`matmul2d` `M_cross` crossover table. |
| **M0.3 Zero-MSL, Zero-JIT `MTL4Archive` Proof** | Serialize all M0 pipelines via `quench_compiler_flush_archive` (`CaptureBinaries` = `2`). Spawn a separate process with zero MSL strings and zero `QuenchCompiler`, load all PSOs via `quench_archive_open` + `quench_archive_load_pipeline`, and replay. | 100% bit-exact output match vs compiled PSOs; mean PSO load latency **`< 0.5 ms`**; zero runtime compiler invocations. |
| **M0.4 1,000-Dispatch Step Latency Shootout** | Replay a 1,000-op synthetic transformer step (realistic buffer bindings + intra-pass barriers) over 10,000 iterations comparing: (a) `quench_submit_program` with `CB_SPLIT ∈ {0 [single CB], 250, 500}` across 2 pipelined frames (`MTL4CommandAllocator[2]` + `MTLSharedEvent`) vs (b) `MTLIndirectCommandBuffer` (`optimizeIndirectCommandBuffer:`). | Winning path achieves **`< 150 µs` host CPU encode time/step** and **`< 100 µs` inter-step GPU idle gap** (`counterHeap` end-to-next-start); memory RSS and allocator heap sizes remain **strictly flat (`0 B` drift)** from iter 100 to 10,000. |
| **M0.5 `flux` `F_NOCACHE` NVMe & Zero-Copy `mmap` Probe** | Benchmark (a) `mmap` + `quench_buffer_wrap_nocopy` 16 KiB-aligned 4 GiB weight load + page-cache release vs (b) `fcntl(F_NOCACHE)` `pread` at 2 MiB sequential waves and 1/2/4-worker 16 KiB & 64 KiB random gathers. | Zero-copy `newBufferWithBytesNoCopy:` verified with `MTLResidencySet`; NVMe GB/s and 16 KiB random IOPS recorded to size `temper` write waves and PLE/Engram reader threads. |

---

### 7.4 M1 Execution Specification — Stage 0 End-to-End Skeleton (Local M5 Pro 64 GB)

**Scope:** Bring up the complete 3-repo stack (`grain` + `superalloy` [`flux`, `quench`, `ingot`, `temper`, `forge`, `crucible`, `smelt`, `superalloy`, `superalloy-cli`] + `alloys` [`qwen3_dense`, `qualify_stage0.py`]) on **`Qwen/Qwen3-4B`** (`36` layers, `H=2560`, `I=9728`, `32` Q heads / `8` KV heads, `D=128`, QK-RMSNorm, RoPE, SwiGLU) under an active serving residency ceiling of **`≤ 8 GiB`** (`≤ 12 GiB` preparation peak).

1. **Three Qualified Export Arms from One `alloys/recipes/qwen3_dense/` Recipe:**
   - **Arm A (Exact Reference):** `BF16` weights + `BF16` KV (`~7.6 GiB` weights + KV).
   - **Arm B (Mac-Native Float):** `MXFP4` (`UE8M0` g32) linear projections + `BF16` K/V projections, norms & `lm_head` + `FP8` (`E4M3`) KV (`~2.4 GiB` weights).
   - **Arm C (Mac-Native Integer):** Signed `INT4` g64 `QA8` linear projections + `BF16` K/V projections, norms & `lm_head` + `FP8` (`E4M3`) KV (`~2.5 GiB` weights).
2. **Captured `Program` Catalog & Capacities (Validated Identically in `smelt` & `forge`):**
   - `max_active = 4` (`C = 4`, `T = completion_token_capacity = 8`);
   - `Init`, `Restore`, `Snapshot`, `Decode`, and `Resume` at `B ∈ {1, 2, 4}`;
   - `Prefill` (encoder-only) and `TerminalPrefill` at `B = 1`, token capacities `{128, 256, 512, 1024, 1536, 2048}` (`prefill_chunk_size = 2048`);
   - `Mixed` at `B ∈ {2, 4}`, `W = 1`, `prefill_capacity ∈ {128, 256, 512}`;
   - `page_tokens = 64` (4-page contiguous allocator), `context_limit = 32768`, `ContinuationPool` (`row 0` null + execution rows + snapshot rows, 256 B aligned).
3. **Mandatory M1 `grain` Kernel Set (Every Kernel Passing All 4 `metal-kernel` Artifacts):**
   - `rmsnorm` & fused `residual_rmsnorm` (FP32 sum-of-squares & gains);
   - Fused `qk_rmsnorm_rope` + independent `paged_kv_write` (BF16 & FP8 KV planes; negative slot mask);
   - Linear family (`gemm_bf16`, `qmv4_mxfp4`, `gemm_mxfp4` with per-row $2^e$ `bfloat→half` pre-scale, `act_quant_int8_g64` + `gemm_qa8`, `qmv4_qa8`, `swiglu`);
   - Paged GQA attention (`D=128`, `GQA=4`): `paged_decode` (`M=1`, split-KV), `paged_extend` (`M=2..256`, zero KV gather), `flash_prefill_nax` (`M >= 256`);
   - State & GPU sampling family (`state_copy`, `save_hidden`, `gather_rows`, `penalty_hist_init`, `philox_sample` [temperature/top-k/top-p/min-p/penalties/`llguidance` mask], `logprobs_topk` [20/128 raw pre-filter FP32], `completion_finalize` [`(16+T)` records]).
4. **Eight Hard M1 Exit Gates (100% Required Before Starting M2):**
   - **G1 — Boundary Integrity:** `pytest tests/preparation/test_core_boundary.py` passes; `cargo test --locked --release` passes across `flux`, `quench`, `ingot`, `temper`, `temper-mgr`, `forge`, `superalloy`, `superalloy-cli`.
   - **G2 — Signed 16 KiB `ingot` Export & Inspection:** Both directory-cache and packed single-file `.safetensors` cores verify Ed25519 `ProtectedCore` signatures, 16 KiB payload alignment, and `superalloy inspect --json` output.
   - **G3 — Zero-Python, Zero-JIT, Zero-Alloc Native Startup:** `superalloy run INGOT` starts in **`< 2.0 s`** warm; `otool -L` and runtime VM checks confirm zero `libpython` and zero `MTL4Compiler` invocations; 1,000 multi-turn requests allocate **`0 B`** of new `MTLBuffer`/`MTLHeap` memory after startup.
   - **G4 — Poisoned-Scratch & Replay Qualification (`qualify/qualify_stage0.py`):** Interleaves `Prefill → TerminalPrefill → Decode → Mixed → Snapshot → Restore → Resume` with **every `ScratchArena` byte overwritten with `0x7FC0_DEAD` (`NaN` / poison) before every step**. Asserts:
     - Byte-exact immutability of `ContinuationPool` row `0` and all inactive request slots;
     - Full-prefill vs chunked-prefill+decode parity (Arm A BF16 top-1 agreement $\ge 99.5\%$ / max logit drift within measured NAX repeatability; Arms B & C KL divergence vs BF16 reference $< 0.015$ on qualification corpus);
     - **Bit-identical sampled token trajectories** for a seeded request regardless of whether it runs alone at `B=1` or co-scheduled with 3 noisy requests at `B=4` (Philox subsequence isolation).
   - **G5 — GDSF-Clock + `temper` `F_NOCACHE` NVMe Round-Trip:** Forces UMA checkpoint eviction under cache pressure, verifies `compact_ancestor` on single-child chains, restores evicted checkpoints from NVMe via coalesced tickets (including 2-request shared-prefix fan-out where request #1 cancels mid-read without disturbing request #2), and matches un-evicted continuation logits.
   - **G6 — Frontend, Streaming & Grammar Conformance:** Passes automated conformance suite for `/v1/chat/completions` (JSON + SSE), `/v1/responses` (SSE + WebSocket), `/v1/messages` + `/v1/messages/count_tokens`, `llguidance` JSON-schema tool calls (verifying `superalloy_constrained_max_inflight == 1`), byte-exact multi-byte UTF-8 boundary streaming without retraction, `return_token_ids` / `return_token_timestamps`, and HTTP `400 / 401 / 429 / 503 / 500` responses.
   - **G7 — Poisoned-Executor Fail-Stop & Clean Drain:** Fault-injection test confirms any completion-record violation or queue error permanently poisons the executor (`HTTP 500`, `/health` `503`), and clean `SIGTERM` drains active GPU work and `temper` disk writes before exiting `0` within `5 s`.
   - **G8 — M5 Pro Performance Floor:** Arm B/C (`Qwen3-4B` 4-bit) C1 decode achieves **$\ge 75\%$ of M0.1 measured streaming memory-bandwidth roofline** (`~85–110+ tok/s` on M5 Pro 20-core) with host command-buffer encode time **`< 150 µs/step`**.

### 7.5 M2 Execution Plan — 4-Week Local M5 Pro Sprint (`≤ 40 GiB` Cap, `report.md §5`) — **COMPLETE ✓**

All four M2 weeks passed cleanly on Apple M5 Pro with idle-GPU receipts committed under `research/m2-w{1..4}-*.json`:

| Week | Rung & Residency | Delivered (`grain` / `superalloy` / `alloys`) | Verified Idle-GPU Receipt & Result |
|---|---|---|---|
| **Week 1 ✓** | **Rung 0** (`Qwen3-1.7B/4B`, `≤ 8 GiB`) | `gemm_qa8_tgi8`, `gemm_w4a8_longk` (`PQA8`), `qmv4_pqa8`, `gemm_w8a8_int8`, `qmv8_int8`; HF/MLX/GGUF loaders; fixed live `forge` ByteLevel BPE + `ValueSource` staging + `quench` multi-CB barrier | **`m2-w1-pqa8-roofline.json`:** **`PQA8` UNCONDITIONAL GO at `44.67 net TOPS`** (`45.93 raw`, `+27.6%` over `35 TOPS` gate, `+90%` vs MXFP4), `w8a8_int8` `48.70 net TOPS`, `qmv4_pqa8` `386.9 GB/s`. **`m2-w1-rung0-qwen3-1.7b.json`:** real HF `Qwen/Qwen3-1.7B` live HTTP serving across `bf16`/`w8a8_int8`/`mxfp4`/`pqa8`. |
| **Week 2 ✓** | **Rung 0** (`Qwen3-1.7B` + `Qwen3.5-4B`, `≤ 8 GiB`) | Native block-16 `4o6kv` (`paged_kv_write/decode/extend/flash_prefill_4o6`, `D=128/256`); pure-NumPy `smelt/quant/csf.py` (`>= 4.5×` lossless) + `smelt/quant/calibrate.py` (`SmoothQuant`/`MagR`/`GPTAQ`/`Midmax`/`OAS`); `qwen3_5_gdn` (`56.95×` 4-bit `S_t` collapse proof) | **`m2-w2-4o6kv-bench.json`:** 32k decode **`2.44×` vs BF16 / `2.25×` vs FP8 (`D=128`, `0.318 ms`)**, **`2.11×` vs BF16 (`D=256, B=4`)**. **`m2-w2-{shootout,isolation}-qwen3-1.7b.json`:** locked `superalloy-w4a8` (`+0.36%` rel PPL, `2.58×` lower KL vs RTN), `superalloy-mxfp4` (`2.31×` lower KL), `superalloy-int8` (`3.47×` lower KL); proved `K`-only outlier law on unrotated GQA (`4o6_v_only` beats FP8). |
| **Week 3 ✓** | **Rung 1** (`GPT-OSS-20B`, `13.99 GiB`) | `router_topk`, `moe_mxfp4` (`K=2880→3072`), `moe_w4a8_longk`, `fc2_scatter`, `nvfp4_w4a16`, `sliding_sink_attn`; ModelOpt `NVFP4`/Quark `MXFP4`(+`CSF`) loaders + `CheckpointOverlay`; `alloys/recipes/gpt_oss/` | **`m2-w3-moe-roofline.json`:** `moe_mxfp4_decode_bm1` **`294.1 GB/s` (`98.7%` roofline) FC1 / `340.1 GB/s` FC2**, `moe_w4a8_longk` `300.9–344.9 GB/s` (`21.73 net TOPS` prefill = `1.52×` MXFP4), `nvfp4` `349.6 GB/s` / `23.23 TF`. **`m2-w3-rung1-gpt-oss-smoke.json`:** `0x7FC0_DEAD` `0.0` diff, `mean_kl = 0.00253`. |
| **Week 4 ✓** | **Rung 2** (`Qwen4-35B-A3B`, `20.66–32.35 GiB`) | `gdn_recurrence` (FP32 `S_t`), `qsa_attention` (`D=256`, `4o6kv`), `hc_mixer`, `ple_gather`, `subspace_steer_bf16` + fused `subspace_steer_residual_rmsnorm_bf16`; `#505` `CoreParameter=43` (`ingot`/`temper`/`forge`/`crucible`); `sidecar.py` (`jmni-cortex`/`WARMIND` + FP64 $\tilde{B}_L = B_L Q^\top$); `qwen4_moe`; `studio_day1_calibrate.sh` | **`m2-w4-hybrid-sidecar-bench.json`:** 37L `H=2048` fused DUO decode overhead **`+5.42 µs` (`0.044%` of 81 tok/s step, 11× below `0.5%` gate; `s=0` `-1.19 µs`)**; sparse QSA `top_k=32` `4.11×` faster at 8k. **`m2-w4-rung2-qwen4-duo-smoke.json`:** `all_passed: true`, `s=0` `0.0` bit-exact, `100%` needle retrieval, `6.25 KiB/tok` `4o6kv`, `846/846` `grain_gate` (135 PSOs). |

---

## 8. Milestones Summary (M0–M5)

| # | Milestone | Execution Host | Hard Exit Gate |
|---|---|---|---|
| **M0 ✓** | **macOS 27 Metal 4 Roofline & `quench` Spike** | **Local M5 Pro 64 GB** | **PASSED (`research/m0-m5pro-roofline.md`):** `297.9 GB/s` UMA read, `63.84 TOPS` INT8 / `32.63 TF` BF16 / `25.58 TF` `bf16_int4_tgd` / `23.64 TF` `half×MXFP4`, `0.093 ms` zero-JIT `MTL4Archive` PSO load, `129.8 µs` `direct_cb_split_250` (`0 B` drift), `10.82 GB/s` `F_NOCACHE` NVMe. |
| **M1 ✓** | **Full 1:1 Skeleton on Stage 0 (`Qwen3-4B`)** | **Local M5 Pro 64 GB** (`≤ 8 GiB`) | **PASSED (`research/m1-stage0-qualification.json`):** G1–G8 green across BF16/MXFP4/QA8; 416/416 `grain_gate`, 0 `libpython`, `35.19 ms` warm start, `0 B` drift, `0x7FC0_DEAD` replay, `F_NOCACHE` restore `0.0` diff, `91.93 tok/s` (`92.15%` roofline) MXFP4 & `87.07 tok/s` QA8 C1 decode. |
| **M2 ✓** | **Quantization Engine + `GPT-OSS-20B` + `Qwen4-35B-A3B` + DUO Sidecars** | **Local M5 Pro 64 GB** (`≤ 32–40 GiB`) | **PASSED (`research/m2-w{1..4}-*.json`):** `846/846` `grain_gate` (135 PSOs), `126/126` `superalloy` prep tests, `78/78` `alloys` tests; `PQA8` `44.67 net TOPS` GO, `4o6kv` `2.44×` 32k decode, real `Qwen3-1.7B` live HTTP & 8-arm shootout, MoE `98.7%` roofline, `#505` `CoreParameter=43` + fused DUO sidecar `0.044%` overhead, `studio_day1_calibrate.sh` ready. |
| **M3 ✓** | **`Inkling-2-Mini` Looped-Core + Ring Verify + Real QAD `Qwen4-35B-A3B` UMA NVFP4 PLE + MTP/DFlash2 + `clink`** | **Local M5 Pro 64 GB** (`≤ 36 GiB`, `4K–32K` ctx) | **PASSED (`research/m3-*.{json,md}`):** `914/914` `grain_gate` (54 modules / 153 PSOs; `philox_sample_f32` `58.8 µs`; `ring_verify_accept` `110–408 µs`), `85/85` `superalloy` Rust tests (`clink` `24/24`, zero `libpython`, zero-copy `crucible` + `F_NOCACHE` `ingot` + Darwin-chunked `flux`), `131/131` `superalloy` prep tests, `100/100` `alloys` tests. Real `local-inference-lab/Qwen4-35B-A3B-NVFP4` QAD (`32 GiB` UMA NVFP4 PLE active, **`100%` smoke**): `59.1–60.8` `none`, `63.2–79.4` `mtp`, **`159.9` STEM / `134.2` Prose / `131.1` Business / `120.5` Coding tok/s** `dflash2` (`α = 4.69–6.10`, `1.99×–2.70×`). Real `thinkingmachines/Inkling-2-Mini` (`94.74%` smoke): `26.4–26.9` `none`, `42.4` STEM `mtp`, **`63.6` Business / `62.8` Prose / `44.9` Coding / `42.7` STEM tok/s** `dflash2` (`α = 3.11–4.69`, `1.61×–2.38×`). |
| **M4** | **Single-Node `M5 Ultra` Concurrency & 256k Gate** | **1× M5 Ultra 256 GB** *(next month)* | On `Qwen4-35B-A3B`, `Inkling-2-Mini`, and `GLM-5.3-Flash`: beat `inferd` / `oMLX` / `Splash` across prefill, C1 decode, and C32–C64+ concurrency; pass `decode(128k) ≥ 90%` and `decode(256k) ≥ 85%` of 8k rate per stream and aggregate on the same binary. |
| **M5** | **Multi-Mac `lattice` TP2/TP4 + `DeepSeek-V4.1-Flash`** | **2× & 4× M5 Ultra 256 GB** *(next month)* | Overlapped TB5 RDMA/JACCL collectives, row-sharded prefill (`#23`), LCM canonical multi-TP `ingot`s (`#831`), Engram SSD streaming (2×) & UMA residency (4×), `lattice` signed grants. Gates: `≥1.6×` decode at TP2, `≥2.3×` at TP4, 256k sustained gate passed, single-rank fault containment verified. |

---

## 9. Verification & Kernel Discipline

1. **Every `grain` MSL 4.1 kernel must pass the 4-artifact `metal-kernel` gate before merge:**
   - **Reference parity** vs. FP64 or verified PyTorch at rows `1, 8, 64, 512, 2048` (including BF16 outlier inputs `|x| = 1e5` on any FP4/FP8/FP16 path).
   - **Boundary shape sweep** covering `tile ± 1`, `N % 32 ± 1`, and `K % 256 ± 64` (including non-256-aligned `K = 2880` padded-stride tensors).
   - **Poisoned-buffer replay** filling every disposable scratch/output buffer with `0x7FC0_DEAD` (`NaN`) / `0xA5` before replay to catch uninitialized reads and partial-tile mask bugs.
   - **Measured roofline report** against *measured* M0.1 streaming bandwidth and M0.2 `matmul2d` compute ceilings on the target Mac (never spec-sheet peaks, and never extrapolated from 20-core M5 Pro to 80-core M5 Ultra without re-running tuning).
2. **Whole-Engine Qualification Harness (`alloys/qualify/`):** Replays a randomized transition catalog (`Init`, `Prefill`, `TerminalPrefill`, `ScoredPrefill`, `Decode`, `Speculative`, `Mixed`, `Snapshot`, `Restore`, `Resume`, rollback, preemption, `temper` SSD restore) through both diagnostic `smelt debug-serve --direct` and zero-Python Rust `forge`, checking logit parity, inactive-row/null-row byte isolation, zero steady-state GPU allocation, Philox per-slot RNG batch invariance, and clean shutdown drain.
3. **Formal & Property Verification:** Rust unit/proptest suites, Kani bounded model proofs for sequential `ingot` parser bounds, completion-record validation (`validate_vector`), and cache page/snapshot conservation, plus TLA+ specs (`verification/forge-lifecycle/`) for async two-frame fencing, `temper` ticket lifecycles, and `lattice` rank drain.

---

## 10. Remaining Technical Risks to Prove or Falsify in M0

1. **M5 Pro `half × metal_fp4_e2m1_format` & `metal_fp4_e2m1_format × metal_fp4_e2m1_format` (`UE8M0` g32) Net TOPS vs. `QA8` (`int8_t × int4b_format`):** Both paths require a lightweight activation pre-pass (`bfloat → half` per-row $2^e$ scale vs. `bfloat → int8_t` g64 quantizer). M0.2 measures net end-to-end TFLOPS/TOPS including the pre-pass to decide whether `MXFP4` or `QA8` is the faster prefill workhorse on M5 Apple10 silicon.
2. **Single-Encoder `MTL4ComputeCommandEncoder` Replay (`CB_SPLIT`) vs. `MTLIndirectCommandBuffer`:** M0.4 determines whether `quench_submit_program`'s single-FFI-call C++ loop (`< 150 µs` target for 1,000 ops) already keeps the M5 Pro GPU 100% saturated across double-buffered frames without needing ICB pipeline residency complexity, or whether ICB wins on 60-layer decode steps.
3. **macOS Unified-Memory Wired Limit & Page-Cache Interaction Under High Residency:** On 64 GB UMA (`51.84 GiB` `recommendedMaxWorkingSetSize`), file-backed page cache from reading large `.safetensors` checkpoints competes with wired `MTLResidencySet` pages unless dropped via `F_NOCACHE` / `msync(MS_INVALIDATE)`. M0.5 verifies that `flux`'s `F_NOCACHE` + `newBufferWithBytesNoCopy:` leaves full predictable GPU working-set headroom with zero paging stalls.
4. **Internal M5 Pro NVMe Sustained Random 16 KiB / 64 KiB Direct-Read IOPS:** M0.5 establishes the exact SSD latency/bandwidth envelope for sizing `temper` restore wait-budgets and M2 `Qwen4-35B-A3B` PLE SSD vs. UMA residency modes.
