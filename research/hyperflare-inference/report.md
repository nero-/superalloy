# How does hyperflare-inference work, and what should superalloy copy for Metal?

**Answer.** [F/Supported/Q] Hyperflare is a two-phase local inference engine: a Python preparation program called Ignition turns a checkpoint into a signed, self-contained runtime package whose execution is captured as CUDA graphs; a Rust runtime called Helios then owns sockets, tokenization, admission, KV-cache pages, prefix checkpoints, scheduling, graph replay, and streaming (S1, S2, S3). [F/Supported/Q] The transferable core is not the CUDA kernels. It is the byte-level `PreparedContract`, the complete continuation-state row, the page/checkpoint cache ownership model, and the useful-work scheduling objective; all four are expressed as data and host arithmetic (S3, S4, S5, S49, S61). [I/Preliminary/N] For Metal, the one structural break is execution: Metal has no capture-and-replay object equivalent to a CUDA graph, so superalloy must replace "ship a graph body and launch it" with "ship pipeline variants and encode reusable command buffers or indirect command buffers," while keeping the shape catalog and the replay invariants (S99, S100, S102).

**Scope.** [D/Supported/N] The repository is `NVIDIA/hyperflare-inference` at commit `d2b5c5f3de72265d144afd8c94240e114eb5e40d` (2026-11-08), read read-only. The report covers architecture, preparation, package format, execution, state, cache, scheduling, speculation, model and kernel contracts, parallelism, control plane, frontend, and verification; it excludes model-quality evaluation, licensing, and CUDA micro-optimisation beyond a portability inventory (S1, S2).

**Tier.** [D/Supported/N] Deep. The deliverable is a porting dossier, so sixteen readers covered one seam each, followed by a synthesis pass, a measurement pass on the target machine, and an adversarial review (S91, S100, S101).

## Findings

### 1. What hyperflare is, and the boundary that defines it

[F/Supported/Q] Hyperflare is a local inference server for NVIDIA SM120/SM121 GPUs, aimed at long conversations, coding agents, and repeated tool use on workstations and compact systems such as DGX Spark (S1). [F/Supported/Q] It deliberately trades vLLM's model, hardware, and deployment breadth for a focused contract around selected checkpoints, FlashInfer/b12x kernels, and one or a few hosts; device portability is a declared non-goal, not a missing feature (S2, S3). [I/Preliminary/N] That matters for superalloy: this is not a backend that can be swapped behind Helios. It is a design to re-implement against the same contracts.

[F/Supported/Q] The system has three ownership boundaries. Ignition owns checkpoint loading, model composition, kernel tuning, memory planning, forward compilation, graph capture, and package export. Heliopause is a CPython extension that owns the preparation allocator, export recording, and signed publication. Flare plus Helios own package loading, native frontend, request scheduling, cache ownership, graph replay, and delivery (S3). [F/Supported/Q] Dependency direction is one-way: Flare and Heliopause depend on Helios, and Helios has no Python dependency; the serving process contains no interpreter and no Python resource owners (S3).

[F/Supported/Q] The boundary is enforced as policy as well as code. The project's agent guide calls the separation of Helios's shared runtime policy from model computation a non-negotiable architectural invariant, and lists rejectable violations: eager serving, runtime recapture, steady-state allocation, model-specific native policy, and executable metadata used as an extension point (S2). [F/Supported/Q] The mechanical half is `PreparedContract::validate`, which rejects bad contract versions, geometry mismatches, duplicate page-table views or graph names, zero state rows per request, and startup-tuning storage that overlaps request inputs or state (S5).

[F/Supported/Q] The preparation program is one ordered run, not a toolkit: resolve and plan, fetch and verify the checkpoint, inspect metadata without CUDA, load weights and allocate state, construct the graph catalog, tune kernels, compile complete forwards, warm and freeze, capture, then manifest and export (S7, S9). [F/Supported/Q] A capacity error at the planning stage lists working settings and stops before anything downloads; an unsupported shape or capacity fails before GPU initialization rather than silently shrinking a chunk (S3, S9). [I/Preliminary/N] This "fail in preparation, never degrade in serving" rule is the most directly reusable operational idea in the repository.

[F/Supported/Q] Rust is chosen for ownership, not GPU speed. The design says language choice alone says little about GPU execution, and host overhead matters only where measurement exposes it (S3). [F/Supported/Q] The one quantitative host commitment is decode within five percent of a minimal replay-harness floor for the same graph sequence (S3, S93).

### 2. Preparation: from checkpoint to signed package

[F/Supported/Q] "AOT" here means ahead of the serving process, not a separate compiler toolchain. Ignition runs `torch.compile(..., fullgraph=True, dynamic=False).aot_compile(...)`, so there is no runtime dispatcher and no recompile path; tracing uses tensor metadata under `FakeTensorMode(static_shapes=True)` rather than executing kernels (S9, S10). [F/Supported/Q] Init, restore, and snapshot graphs are captured but never compiled; compiled kinds are prefill, scored prefill, decode, resume, speculative, mixed, and vision (S9).

[F/Supported/Q] Reuse is guarded twice. Dynamo's guard tree is serialized and re-run at load, and a stricter storage signature is recomputed on the first call, raising `BindingMismatch` if shapes, layouts, or storage aliases changed (S9, S10). [F/Supported/Q] A compiled artifact's key folds in graph code, buffer metadata, compiler options, the Torch key, runtime patch identity, and device identity, so a patch or option change invalidates it rather than silently reusing it (S9). [I/Preliminary/N] This is the discipline a Metal preparation path must reproduce in its own terms: variant identity must include every input that can change generated code.

[F/Supported/Q] Variants are bounded on two axes. Batch buckets are powers of two up to the request capacity; prefill buckets double and then step to the configured chunk size; speculative shapes are either rectangular or packed. A packed budget first covers each batch bucket's endpoints, then splits the largest ratio at the integer geometric midpoint, so raising the budget preserves already-chosen graphs and saturates at the capacity range (S7, S9). [F/Supported/Q] A variant is reusable only when its identity tuple hashes to an existing artifact and both guard layers accept the new owner; otherwise compilation fails loudly (S9).

[F/Supported/Q] Device binding is a source rewrite, not a recompile. Generated modules have their device calls and Triton cache keys patched to the loading rank's ordinal, which is why one artifact serves every tensor-parallel rank (S9). [F/Supported/Q] Host memory is budgeted separately: per-worker headroom, Inductor subprocess limits, and `malloc_trim` at phase boundaries; ranks are separate OS processes joined by a TCP rendezvous during preparation, then serving puts all ranks in one process with one execution thread per rank (S9).

[F/Supported/Q] The failures preparation exists to absorb are unresolved tuning, guard and storage-binding mismatch, capacity or shape disagreement, and double handoff of a graph bundle (S9). [F/Supported/Q] The native side receives raw handles, buffer spans, and an ABI-6 manifest; it holds no compiler and no Python path, and limits cannot exceed captured capacity (S9, S11).

### 3. The package and the prepared contract

[F/Supported/Q] A package has exactly two canonical forms: one self-contained `.safetensors` file, or a directory with `model.safetensors` plus readably named companion `.safetensors` files; packing changes container placement only, not metadata, payloads, or signatures (S13, S15). [F/Supported/Q] Each payload is a one-dimensional U8 tensor holding exact stored bytes; payload identity is the SHA-256 of those bytes plus a recorded length, and two descriptors for one digest must agree on length (S13, S16). [F/Supported/Q] The map from payload to file and tensor lives in an unsigned `flare.locations` set, while semantics live in signed Protobuf bodies; the safetensors `__metadata__.format` header is treated as an untrusted dispatch hint (S13, S16).

[F/Supported/Q] Destination placement is derived, not stored. An allocation carries no span table in the payload format; the loader groups initializer records by allocation and sorts by destination offset, rejects gaps or overlaps, and zeroes omitted regions (S13, S16). [F/Supported/Q] Alignment is a hard 4096-byte contract on both writer and reader, and the header is padded so the data section starts on a page boundary (S13). [I/Preliminary/N] Metal's page size is 16 KiB, so superalloy should keep the "aligned, gap-free, initializer-authoritative" rule and change the constant, not the contract.

[F/Supported/Q] Tensor-parallel sharding is never implicit. The canonical weight representation uses the smallest independently exported and validated TP size; sharing across ranks is permitted only by exact byte relation, such as an identical payload id, a canonical-byte slice, a bounded one-to-three-dimensional copy or fill, or an independently stored exception payload (S13, S17). [F/Supported/Q] A package cannot manufacture an unexported TP deployment; each TP size carries its own kernels, graphs, and contract (S13, S78).

[F/Supported/Q] `PreparedContract` is the serving semantics: vocabulary, cache geometry, graphs, frontend assets, value sources, storage views, dependencies, completion cursors, and capacities (S4, S5). [F/Supported/Q] It carries no decision procedure. Per-model boolean policy flags such as `supports_*` or `can_*` are prohibited, and arbitrary Protobuf `Struct` configuration is refused; shared code must derive behavior from geometry and dataflow (S2, S5, S18).

[F/Supported/Q] The contract's binding vocabulary is compact. There are about forty numbered value sources, five indexing modes (scalar, submission row, request row, packed token, active row), a `StateView` of byte offset, row stride, and byte extent inside a registered persistent buffer, a `HistoryKind` per cache region, and ten graph operation kinds plus a scored-prefill variant (S4, S5). [F/Supported/Q] Completion dependencies are derived per graph from its actual inputs, not from the union of another operation's inputs; a `CompletionCursor` reports which committed state and token lag a completion describes (S4, S5).

[F/Supported/Q] Validation happens before allocation: bounded Protobuf decoding, cross-reference checks, envelope authentication, per-deployment compute capability, TP size equal to rank count, and per-rank structural checks (S13, S14). [F/Supported/Q] Executables are zstd frames with signed decoded lengths and 4 MiB compressed-chunk SHA-256 commitments; a chunk-count mismatch fails before the decoder runs (S13, S15). [F/Supported/Q] A wrong device aborts before a context exists, an address-reproduction failure aborts with an explicit collision error, and an unknown contract version demands a re-export (S13, S18). [F/Supported/Q] Weight hashing is opt-in while executable and frontend authentication is mandatory, so a default load proves descriptors and bounds, not local weight bytes (S13, S15).

### 4. Execution: graph catalog, replay, and direct execution

[F/Supported/Q] Every serving step replays a program captured at preparation. The catalog key is a `GraphSignature` dataclass: operation kind, batch capacity, token capacity, prefill capacity, packed-token capacity, draft depth, confidence width, and a speculation-mode axis (S37, S39). [F/Supported/Q] Prefill and decode are different graphs, not phases of one graph; a speculative graph captures proposal, verification, and commit in one program; vision has its own family (S37). [I/Preliminary/N] The catalog is not keyed by cache scheme. Page tables and state rows arrive as ordinary value sources, so one graph serves any prefix layout at its capacity; only shape changes add graphs (S37, S39).

[F/Supported/Q] Replay is a fixed enqueue sequence: validate uploads against input bindings, stage bytes into a pinned input frame with a little-endian frame index and submission sequence, issue batched async copies, record a started event, launch the graph, record a produced event, wait on the copy stream, read back completions, logprobs, and confidence, then record a transferred event (S39, S40). [F/Supported/Q] Frames are double-buffered by sequence parity; submission returns backpressure without touching CUDA when the window is full; the fence is the submission sequence (S39, S40). [F/Supported/Q] A failed enqueue poisons the executor; shutdown must drain before reuse, and an abandoned executor deliberately leaks streams and frames so a stranded peer collective keeps its memory (S40).

[F/Supported/Q] Capture constraints are ownership and determinism. Persistent state and graph outputs must live in caller-owned storage; only graph-local intermediates may use the shared pool; warmups precede capture; graphs avoid generator-backed RNG and are never reinstantiated or resized during replay (S37, S38). [F/Supported/Q] The package ships graph bodies, and the loader rebuilds them from kernel, memset, copy, empty, and event-wait nodes, adds edges, instantiates, and uploads; there are no host-callback, child, or conditional nodes (S39, S41).

[F/Supported/Q] Direct execution is the diagnostic inverse: a Python driver packs the same inputs and replays the same graphs, replacing Helios's scheduler and transport but not the graphs; `--eager` replaces replay itself and costs about 0.3 seconds of host launch for a millisecond-scale graph (S37, S42). [I/Preliminary/N] Superalloy should keep an equivalent diagnostic path from day one, because it separates runtime bugs from kernel bugs without requiring a second model implementation.

[I/Preliminary/N] Metal has no driver object equivalent to a `CUgraphExec` carrying a shipped node and edge body. The nearest primitives are an encoded or indirect `MTLComputeCommandEncoder` sequence in a command buffer, reusable command buffers in Metal 4, and `MTLIndirectCommandBuffer`, which fixes pipelines, argument buffers, and threadgroup sizes but carries no dependency metadata (S99, S100, S102). [I/Preliminary/N] A port therefore keeps "one program per shape" and replaces "launch a serialized graph body" with "encode the program's dispatch order and barriers, then commit"; the capture-time proof moves from graph instantiation to preparation-time pipeline compilation plus load-time program validation.

### 5. State: one row plus page planes

[F/Supported/Q] A conversation's continuation state is one byte-addressed row per state slot, not a set of KV pages. `state_pool` is a `uint8 [state_rows+1, row_bytes]` buffer; row zero is permanently the null state, so reset is a restore from row zero (S55, S57). [F/Supported/Q] By category the row holds recurrent linear-attention matrices, short-convolution history, sparse-attention continuation data, partial tail pages, position metadata, the final hidden vector, token-level n-gram histories, the consumed count, and draft-side rings or a pre-mixer residual when speculation is prepared (S55, S56).

[F/Supported/Q] Row partitioning is arithmetic, not policy. With concurrency `C` and maximum verification width `W`, slot `s` owns rows `1+s·W` through `1+(s+1)·W−1`, and snapshot `i` occupies `1+C·W+i`, fixed while the model is loaded (S55). [F/Supported/Q] Recurrent and convolution state are typed, per-layer, per-rank regions; tensor parallelism splits the head axis, never the row, and `StateLayout` 256-byte-aligns each region so a row is a flat byte array indexed by region offsets (S55, S59). [F/Supported/Q] Speculation widens regions rather than adding rows; a snapshot selects the column for the last accepted input and copies the required convolution and n-gram windows (S55, S56).

[F/Supported/Q] Page geometry is declared, but prefix identity is not tied to it. Prefix hashing always uses 64-token blocks, while physical pages are 64 tokens for Qwen, 128 for DeepSeek, and 256 for GLM; Kimi mixes record types inside a page and shares one latent allocation across two sparse-index pages (S55, S56, S59). [F/Supported/Q] The host record format is a 4 KiB header with magic `FLARECKP`, the layout fingerprint, per-rank plane sizes, per-page xxh3 checksums, a page-major padded segment, and rank-major rows; restore identity combines the fingerprint with model identity and continuation-state mode (S49, S56).

[F/Supported/Q] Engram is the largest state object: immutable, file-backed n-gram embedding tables with 24 heads, an FP8 E4M3 `(rows, 256)` weight plane and an E8M0 `(rows, 8)` scale plane with block 32; the DeepSeek V4.1 package ships 188.8 GiB for one model (S58, S60). [F/Supported/Q] Reads happen on the host: one worker thread per table gathers rows into a mapped pinned staging frame and only then copies them into the rank's weight, scale, and hash buffers; two frames exist and a frame cannot be reused until every rank retires it (S58). [I/Preliminary/N] On unified memory this host-staging half is the largest thing to drop: the GPU can read the shared table mapping directly, and the repository already halves the row cache and disables resident scales when a rank is an integrated GPU (S58).

### 6. Prefix cache, checkpoints, offload, and Selene

[F/Supported/Q] The unit is a checkpoint: a GPU checkpoint owns its tail pages, meaning the complete pages since its parent, plus one snapshot row; `publish` rejects a tail count that is not `consumed/page_tokens − parent/page_tokens`, so a checkpoint is always a complete page extension of its parent (S49, S50). [F/Supported/Q] Geometry is a per-rank list of named planes over one `PageId` space; every runtime-sized KV page allocation is indexed by the same physical page id, so one logical page occupies `unit_bytes` in each plane (S49, S53).

[F/Supported/Q] Reuse detection is a BLAKE2b-128 chain over 64-token blocks, with domain separators, model identity, consumed count, and positional conditioning events; hashing is independent of physical page geometry (S50, S51). [F/Supported/Q] Host lookup walks aligned boundaries and re-verifies the winning node with one hash of at most 64 tokens; the GPU tier instead linearly scans all nodes for the deepest ready matching key (S49, S51). [I/Preliminary/N] A Metal port should add the host bucket map to the GPU tier as well; the linear scan is a design choice, not a requirement.

[F/Supported/Q] Eviction is logical first: remove the least recently used unpinned leaf, or compact an unpinned single-child ancestor by dropping its row and keeping its pages; ids return only when `advance_completed(fence)` passes each `retire_after` (S49, S50). [F/Supported/Q] The copy ladder is fixed: neighbour GPU, host DRAM, host NVMe, then remote NVMe, with source retention until the destination commits; admission starts inbound fetches only when transfer time is below half the prefill time gained (S49, S52).

[F/Supported/Q] The offload path contains no model-specific code; model specificity travels as `CacheGeometry` data, and a layout fingerprint hashes plane names and sizes without interpreting a layer (S49, S53). [F/Supported/Q] Selene is a CPU-only shared index and broker that owns shared-memory windows and its own DRAM/NVMe store; it never touches GPU memory, and a GPU export runs on the source's model worker into manager windows (S54). [I/Preliminary/N] Physical fencing is what makes memory reusable, and that rule is portable; the manager itself is unnecessary for a single-Mac superalloy.

[F/Supported/Q] The design already recognizes the integrated-memory case: on a DGX Spark, a retained memory tier would duplicate bytes within the same physical pool, so disk-only retention avoids the duplication (S49). [I/Preliminary/N] Apple Silicon is the same case with one address space, but the conclusion differs: retaining page ids without copying is cheaper than a disk round trip, because the bytes are already host-accessible; a disk tier remains useful for persistence and cross-process sharing, not for capacity.

### 7. Scheduling: useful work per second, with prices

[F/Supported/Q] The scheduler chooses among prepared graph executions, not time slices. A graph is a nonpreemptible service quantum whose prefill capacity, decode rows, verification width, and duration are properties of the prepared execution (S61). [F/Supported/Q] The fairness entity is one request; it has known remaining prompt work, observable output, an explicit output limit, unknown EOS, and stochastic speculative acceptance; a tensor-parallel group is one execution resource (S61).

[F/Supported/Q] The objective is one step of an average-reward rule: expected value divided by duration, minus a decode-age price times half the duration. Expected value prices consumed prompt tokens, committed output tokens, and delivery cadence, with age priced for requests that are decoding (S61, S63). [F/Supported/Q] The implementation is a single expression in `utility.rs`, and the fair-allocation reference over wall-time fractions exists offline rather than in the runtime (S63).

[F/Supported/Q] One `select_plan` call decides everything in fixed order: enumerate mixed, packed, then per-kind shape and cohort candidates; drop shapes dominated by an equal-work smaller one; take the best remainder; if its duration is unknown, emit a discovery plan; else prefer one funded stale-cost refresh, then an acceptance probe, then ordinary service (S62, S63). [F/Supported/Q] Admission, cohort, and speculative width resolve inside candidate generation, so "admit" is not a separate value-bearing decision (S62).

[F/Supported/Q] Execution pipelines through two frames with a dependency barrier: a winner that needs feedback, such as unknown or stale cost, grammar, host stops, phase transition, or mixed execution, submits nothing until the window drains (S63). [F/Supported/Q] Cost entries are keyed by physical shape and use the median of the last nine observations; thirty seconds without a valid observation makes an entry stale but usable, and zero means indeterminate, never a zero denominator (S62). [F/Supported/Q] Exploration is funded at 0.002/0.998 of measured time capped at 5 ms, with a second 0.01/0.99 ledger for acceptance probes; a probe pays its whole duration once and may go into debt (S62).

[F/Supported/Q] Fairness is a price, not a quota: an unserved request's marginal price grows linearly with occupied elapsed time while a served request's price decays; the throughput preset zeroes delivery fairness and age price, and the design acknowledges that intrinsic throughput alone does not ensure starvation freedom (S61, S63). [F/Supported/Q] The only preemption is a memory repair: when a growable decoder cannot reserve its next rounds, the newest decoder without work in flight is ended through a terminal checkpoint and readmitted by the host; no value or age term picks the victim (S63, S64).

[I/Preliminary/N] This is the most portable large subsystem. Scoring, pricing, cohort selection, pruning, the median/TTL estimator, zero-means-unknown discovery, linear-price fairness, and the funded exploration ledger are host `f64` over a shape table; only the timing source and the readiness correction are CUDA-shaped. [R/Supported/N] Superalloy should port the algorithm and re-tune its coefficients on Metal command-buffer timings, not re-derive a scheduler from scratch.

### 8. Speculation and multi-token prediction

[F/Supported/Q] Speculation is several proposal sources feeding one verification and commit contract: Qwen's learned MTP head, GLM's learned MTP layer, DSpark's three-layer block drafter, DFlash2's parallel block drafter, and history-copy proposals from a shared 65,536-token ring of committed tokens (S67, S69, S72). [F/Supported/Q] The learned heads differ in what state they need: Qwen consumes target pre-mixer residuals plus shifted token ids and positions and emits a sampling vector plus a multi-stream residual; GLM joins the shared embedding to normalized target output and needs no rotary positions (S67).

[F/Supported/Q] A speculative round is a state transaction. It begins with `N` consumed tokens, one pending token, an accepted target state, and an MTP cache derived from committed history; it ends by clipping at EOS or output budget, selecting the target state after verification input `t−1`, advancing counters once, and repairing draft history from actual target residuals (S67, S71). [F/Supported/Q] With `a` accepted drafts the round consumes `a+1` inputs and emits `a+1` tokens; nothing off the accepted prefix is committed, and rejected rows stay private and unreachable until retirement (S67, S71). [F/Supported/Q] Rollback is selection, not repair: rejected rows may survive physically, but logical lengths, tags, and anchors must exclude them, and per-input recurrent checkpoints plus an accepted-prefix commit restore the shorter prefix (S67, S71).

[F/Supported/Q] Verification uses rejection sampling: accept with probability `min(1, p(token)/q(token))`, otherwise sample from the positive residual `max(p−q, 0)`, and `q` must be the distribution that actually generated the proposal (S67, S70). [F/Supported/Q] Batched verification is not one library call; it issues one-row calls so the RNG stream is independent of lane position, reserving `4 * ((width + 1 + 3) // 4)` draws per row from a device offset advanced only when tokens are emitted (S70, S71). [F/Supported/Q] Rows whose target distribution is non-finite, negative, or more than `1e-4` off unit mass are rejected with `INVALID_DISTRIBUTION` (S70).

[F/Supported/Q] Correctness does not imply seed identity: a fixed seed yields different text because acceptance draws from a separate stream, and wider verification changes reduction order near logit ties (S67, S70). [F/Supported/Q] The GLM incident is the cautionary case. Corruption appeared only in graphs above sixteen query rows, a function of planned capacity rather than live requests, and it survived removing the draft model and disabling compilation; export had zeroed `IndexScratch.active_width`, which a tiled indexer read as its candidate cap (S68). [F/Supported/Q] The lesson is a contract: any preparation-time value a replay reads must be rewritten inside the graph, and the catching test should poison or zero every export-disposable range before replaying each capture (S68, S71).

[I/Preliminary/N] The round transaction, one-owner-row rule, EOS and budget clipping, width catalog, and acceptance profile are integer and tensor bookkeeping with no CUDA dependency; only conditional probability filtering and chain rejection sampling need new MSL kernels. [R/Supported/N] Adopt the export lesson up front rather than after the first mysterious corruption.

### 9. Models, operators, and quantization

[F/Supported/Q] Thirteen recipes register in a fixed preference order and cover eighteen aliases; the support contract is architecture-keyed, not revision-keyed, so a qualified revision is a placement template rather than an allowlist (S19, S21). [F/Supported/Q] A recipe owns model composition, checkpoint mapping, state layouts, and graph preparation; a component owns a reusable mechanism such as attention, expert overlap, projections, collectives, or state transfer (S19, S20). [F/Supported/Q] Declarations import no model code, which lets planning and model listing run without PyTorch; the runtime contract is emitted separately as versioned protobuf (S20, S24).

[F/Supported/Q] Only three physical page sizes exist across the catalog, 64, 128, and 256 tokens, plus a `RankCosts.page_tokens` override used by GLM and Kimi for decode context parallelism; one integer plus one optional integer carries the whole geometry axis (S21, S22, S23). [F/Supported/Q] Per-model code ranges from 1,218 to 7,093 lines, 37,716 lines of recipes against 23,130 lines of shared components; the largest is Qwen3.8 Flash and the smallest is Kimi K3.1, whose 43-line recipe delegates to K3 (S22, S23).

[F/Supported/Q] Five quantized projection formats are admitted with fixed groups: block-FP8 at 128×128, MXFP8 and MXFP4 at group 32, NVFP4 and W4A16-NVFP4 at group 16, plus GGML-style IQ2_XXS and Q8_0, with activation modes derived as A16, A8, or A4 (S31, S33). [F/Supported/Q] Two scale encodings share the name block-FP8: dense projections use E4M3 values with arbitrary FP32 scales on a 128×128 grid and BF16 activations; the native FP8 loader accepts square block-32 or block-128 grids of E8M0 bytes and repeats each byte over its block (S31, S32).

[F/Supported/Q] CSF losslessly re-encodes only the FP4 scale planes, not weights or calibration; it saves resident memory only while compressed bytes stay resident and expanded scales live in scratch that serialized layers reuse (S32, S34). [F/Supported/Q] NVFP4 is the counter-case: it expands once at load when no scratch is supplied or the target is SM103, spending expanded-scale memory to keep expansion off every forward's critical path (S34). [F/Supported/Q] Package materialization performs no dtype conversion, quantization, kernel-layout inference, or arithmetic; dequantization is split between load-time expansion, per-call scratch expansion, and the captured GEMM (S32, S36).

[F/Supported/Q] Layout transformations are target-specific: NVFP4 scales are row-major on SM103 or swizzled `F8_128x4` for b12x; block-FP8 switches scale major mode at 32 rows; MXFP8 scales are repeated to one per 32 elements (S31, S32). [F/Supported/Q] Correctness traps named in code include scale reuse across overlapping expert branches, unity-scale padding, power-of-two-ceiling MXFP8 activation scales, E2M1 rounding with saturation, and non-bitwise reciprocal folding (S31, S35).

[F/Supported/Q] The operator boundary is a Python class with four obligations: validate tensors against a fixed geometry, derive a plan from a frozen capacity query, register one preparation request, and expose a call through one custom op whose non-tensor state is an opaque integer handle (S25, S26). [F/Supported/Q] Capture needs three preconditions: all kernel compilation before the compile phase ends, one preallocated scratch buffer per operator, and shapes fixed at plan time (S26). [F/Supported/Q] Attention is a family of single-kernel mixed-cache operators, not composed ops: compressed MLA takes a sliding-window cache, an indexed cache, and a sink in one call; dense MLA takes a paged latent cache with optional FP8 and unit scales (S25, S27).

[I/Preliminary/N] Apple's 2026 Metal tensor API does support block-scaled quantized tensors with E8M0 scale planes and block factors such as 32, so block-scaled arithmetic is not the gap; the gaps are NVIDIA's `F8_128x4` swizzle and MN/K-major switching, which exist for TMA and cutlass and have no Metal meaning (S31, S98). [I/Preliminary/N] Availability is the sharper gap: Apple's session says 4- and 8-bit integer tensor formats arrive in macOS 26, while 4- and 8-bit float and MX scaling arrive in macOS 27, so a current 26.6 target must decode NVFP4 in MSL or expand it at load (S98).

### 10. Parallelism and the control plane

[F/Supported/Q] Tensor-parallel serving has three shapes: one rank process per host, rank threads in one process, or a single-rank baseline. Both coordinated modes reuse the same prepare/ready/commit/complete handshake and the same completion comparison, and the world is bounded at 2..16 (S73, S75, S76). [F/Supported/Q] Ranks share shape, identity, and uploads, not buffers; activations leave a rank only through device memory, and a collective is a graph node captured at preparation, so replay order is program order (S75, S77).

[F/Supported/Q] The buffer contract is narrow: matching shape and dtype, contiguity on both sides, BF16, and a 16-byte-multiple byte count within a declared runtime window; oversized reductions are chunked by rows (S77). [F/Supported/Q] Failure is terminal: a frame past the deadline fails the executor and sets a poison flag, later calls return the same error, and a collective failure invalidates the serving run without automatic retry (S75, S76).

[F/Supported/Q] The package knows TP through a deployment body with target architecture, topology, and rank ids; per-rank subtrees; independently signed rank bodies; and byte-exact weight sharing with signed exception payloads for shard-dependent scales (S78). [F/Supported/Q] Rendezvous capacities converge downward: each rank sizes from its own free memory and all ranks allocate the smallest, enforced by refusing an agreed capacity larger than a peer proposed (S75).

[F/Supported/Q] Orbit is a capability system rather than a shell. A controller key authorizes a launch; one signed grant names the node key, rank, GPU UUIDs, rendezvous, options, issuance, and a ten-minute expiry; the agent owns the rank process for its lifetime, so a controller crash does not stop serving (S79, S82). [F/Supported/Q] Trust separates signature validity from identity: publisher profiles verify signatures, the official source establishes identity, first use requires typing the exact namespace, and later loads verify offline (S81, S83). [F/Supported/Q] The package cache is content-addressed with hardlinked blobs, a `.verified` marker written only after checks, and flock-pinned transfers and running groups (S79, S84).

[I/Preliminary/N] Three of the four transports have no Apple analogue and should be dropped at the first milestone: within one die, ranks need no transport, only a command queue and a heap partition on one device; for two dies joined by UltraFusion, the replacement is peer-visible memory with buffer handles passed through the control channel. [R/Supported/N] Defer the network until a second Apple-Silicon host must serve a rank; keep the signed-grant algebra, the `.verified` cache, and the trust store, which are the cheapest parts to reuse and the most expensive to re-derive.

### 11. Frontend and serving surface

[F/Supported/Q] The frontend owns everything between a neutral conversation value and token ids plus ordered semantic events: tokenizer assets, template compilation, image preprocessing, parsing, stop filtering, and logprob and usage bookkeeping. It owns no scheduling, cache, or kernel decision (S85, S90). [F/Supported/Q] Assets are addressed by path, byte range, and SHA-256, and the digest is re-checked on every read; preparation supplies bytes plus a settings record, never a config file the runtime interprets (S85). [F/Supported/Q] Templates are upgraded, not stored: a template is patched with mark insertions only if its exact bytes match a bundled source digest, and the result must match a result digest; anything else must already carry annotations or load fails (S86).

[F/Supported/Q] Streaming output is a byte-level state machine with verbatim, content, reasoning, and tool modes. A delimiter counts only where it was generated as that token, and every push emits only text that cannot be retracted; `partial_marker` holds the longest suffix that is still a prefix of an opener or closer (S87). [F/Supported/Q] Tool envelopes are buffered whole with a 1 MiB bound and 8 MiB arguments, so agent tool arguments are not incrementally streamed (S87). [F/Supported/Q] Stops are a second filter over decoded text: token stops allow sixteen sequences of 64 ids, string stops allow four strings totalling 4 KiB, and both hold the longest trailing suffix that could still become a stop (S88).

[F/Supported/Q] Images are host CPU work: decode PNG, JPEG, or WebP, apply EXIF orientation, resize per profile, and pack patches into `pixel_values`, `grid_thw`, `position_ids`, and `cu_seqlens`; the GPU sees packed tensors in bounded feature windows (S89). [F/Supported/Q] Logprobs are the raw full-vocabulary FP32 distribution before temperature, penalties, masks, or filtering, and the chosen token is always included; usage keeps reused prompt tokens, image feature tokens, and reasoning tokens as separate counts (S90).

[F/Supported/Q] The HTTP surface covers chat, completions, messages, count-tokens, responses, models, health, and metrics, with SSE and a 15-second keepalive; absent by design are WebSockets, background responses, retrieval, hosted tools, audio, remote image fetch, and best-of (S43, S90). [F/Supported/Q] Streaming commits before admission, and chat delays its role delta until the first token resolves so stop matching or UTF-8 buffering cannot produce an empty preamble (S43, S90).

[F/Supported/Q] Concurrency is four kinds of thread: an HTTP OS thread with a small tokio runtime, a model thread that exclusively owns the executor and scheduler, one optional image-preparation thread, and tokio's blocking pool for frontends (S43, S46). [F/Supported/Q] The response event channel is a budget, not backpressure: capacity is `max_new_tokens` plus reasoning cut, prompt scores, and slack; a full channel is treated as a bug and fails the request (S46). [F/Supported/Q] Real backpressure exists only at the ingress semaphore and the executor submission window (S46). [I/Preliminary/N] That asymmetry is deliberate: a slow client costs memory, not GPU latency, which is the right trade for an agent workload.

### 12. How they prove it

[F/Supported/Q] The project has a router, not a single test story: ordinary tests for observable behavior, Kani for universal sequential Rust, TLA+/TLC for cross-actor ordering, real GPU execution for CUDA ordering and captured state, benchmarks or live traces for cost, and mutation testing for test sensitivity (S91). [F/Supported/Q] The formal layers are deliberately narrow: Kani is refused as evidence about concurrency or CUDA, TLC proves only a bounded specification, and an exhausted solver is an incomplete check rather than a pass (S91).

[F/Supported/Q] At the pinned commit there are 2,483 Rust `#[test]` annotations across 258 files, 530 Python test modules, seven Kani proof annotations, seven TLA+ specifications, and 36 qualification files (S91, S94). [F/Supported/Q] A qualification run builds one command catalog over every serving graph, replays it through Python and through the native executor, hashes fenced readbacks, and exits non-zero unless every named check passes with zero mismatches (S94). [F/Supported/Q] Checks include bitwise equality of observations, identical graph handles and buffer addresses, allocation stability per stage, per-slot RNG continuity, inactive lanes reading a sentinel, and drained native streams (S94).

[F/Supported/Q] Performance claims require three matched paths: a serving baseline, the prepared graphs under a minimal replay harness, and the full Rust runtime, with the same checkpoint, device, precision, graph capacity, sampling, and cache state; correctness failure blocks the claim (S92). [F/Supported/Q] The native gate is decode within five percent of the replay floor; reporting is fixed to TTFT, ITL median and p99 at concurrency 1/2/4, prefill throughput, prefix-hit TTFT, startup, host submission gap, and per-kernel timelines (S92, S93). [F/Supported/Q] Explicit non-claims are as load-bearing as the claims: graph latency does not establish serving throughput, host launch traces cannot attribute GPU work, and allocated scratch bytes are not a live peak (S92).

[I/Preliminary/N] The serving crate has no CUDA crate dependency; it reaches the driver through `libloading` and a hand-declared entrypoint table, while the whole CUDA stack sits behind the Python prepare extra (S95, S96). [I/Preliminary/N] The irreducible port is therefore the graph-execution seam, not the scheduler, cache, frontend, or package schema; line-count estimates put roughly 35,000 to 60,000 Rust lines and all 81,000 Python preparation lines in the rewrite, while 60,000 to 70,000 Rust lines survive with I/O shims (S96).

### 13. What transfers to Metal: a decision table

[I/Preliminary/N] The table below is the synthesis judgment, grounded in the evidence cited in each row. "Port" means the mechanism is host logic or data and should be reproduced closely; "Adapt" means the contract survives but the implementation changes; "Drop" means it exists for NVIDIA hardware or a cluster shape superalloy does not have.

| Mechanism | Evidence | Decision | Why |
|---|---|---|---|
| Preparation/serving split | S3, S7, S9 | **Port** | One-way boundary, no interpreter at serve time, all failures before admission |
| `PreparedContract` vocabulary | S4, S5, S18 | **Port** | Value sources, state views, indexing, capacities, cursors are byte and geometry statements |
| Package container and manifests | S13, S15, S16 | **Port** | Content-addressed payloads, signed semantics, unsigned placement, initializer-driven spans |
| Safetensors payloads and 4 MiB chunking | S13, S15 | **Port** | Hardware-neutral container; change alignment constant to 16 KiB |
| CUDA graph bodies and fixed addresses | S37, S39, S40 | **Replace** | No `CUgraphExec` equivalent; use pipeline variants plus reusable command buffers or ICBs |
| Stable-address VMM arena | S9, S13 | **Drop** | Metal buffers are handles; preallocate heaps and re-encode argument tables |
| Complete state row | S55, S56, S59 | **Port** | Row arithmetic, null row, snapshot slots, and region contract are hardware-independent |
| Page planes and `PageId` geometry | S49, S53 | **Port** | One buffer per plane with page offsets maps directly to `MTLBuffer` |
| Prefix checkpoint tree and hashing | S50, S51 | **Port** | Pure host policy over opaque ids; add the bucket map to the GPU tier |
| Offload ladder to DRAM/NVMe/pool | S49, S52, S54 | **Adapt** | Unified memory makes a DRAM copy duplicate capacity; keep disk snapshots, drop Selene for v1 |
| Useful-work scheduler | S61, S62, S63 | **Port** | Host `f64` over a shape table; re-tune coefficients and timing source |
| MTP proposal and commit transaction | S67, S71 | **Port** | Integer and tensor bookkeeping; replace only sampling and filtering kernels |
| Recipe/component split | S19, S20 | **Port** | Keeps model-specific composition out of shared mechanisms |
| FlashInfer/b12x kernels and tactics | S25, S26, S27 | **Rewrite** | NVFP4, TMA, clusters, and split-K tactics are NVIDIA contracts |
| NVFP4/MXFP8 scale swizzles | S31, S32 | **Adapt** | Keep packed bytes and scales; replace `F8_128x4` and MN/K-major switching |
| Tensor-parallel threads and collectives | S73, S75, S77 | **Adapt/Defer** | One device and queue in v1; UltraFusion peer memory later |
| RoCE/RDMA rings and proxies | S73, S76 | **Drop** | No Apple analogue; revisit with a multi-Mac transport |
| Orbit grants, trust, package cache | S79, S81, S83, S84 | **Port later** | Useful for a second Mac; not needed for a single-machine milestone |
| Frontend, templates, parsers, stops | S85, S86, S87, S88 | **Port** | CPU code with exact-bytes and streaming invariants |
| Qualification and evidence router | S91, S92, S94 | **Port** | One pass/fail harness and explicit non-claims are the cheapest quality win |

### 14. A superalloy blueprint

[I/Preliminary/N] The following is a recommendation, not a finding about hyperflare. It assumes the first target is the measured machine class: an M5 Pro with a 20-core GPU, 64 GB of unified memory, 307 GB/s of peak bandwidth, about 303 GB/s measured read bandwidth, and a Metal recommended working set of about 51.8 GiB (S101, S105).

**Stack choice.** [R/Preliminary/N] Build the runtime in Rust and keep a narrow Objective-C or Swift shim for Metal 4. The transferable mass, including the scheduler, cache, package, frontend, and server, is Rust; the device surface is small, and a C-ABI shim isolates the parts of Metal 4 that lack mature Rust bindings. [R/Preliminary/N] Do not adopt Core AI as the execution substrate for v1: it offers PyTorch conversion, stateful buffers, and custom Metal kernels, but it exposes no public scheduler, admission, batching, or cache-eviction API, and its state contract is in-place rather than paged (S103, S104).

**Crate layout.** [R/Preliminary/N] Mirror the seams rather than the file tree: `contract` for protobuf and validation, `package` for the safetensors container and manifests, `metal` for the device and pipeline shim, `program` for the dispatch catalog and replay, `cache` for page planes and checkpoints, `state` for the continuation row, `scheduler` for the useful-work policy, `frontend` for templates and parsers, `server` for HTTP and streaming, and `cli`. Preparation lives in Python and emits a package; it is not linked into serving.

**Program catalog.** [R/Preliminary/N] Define a `Program` as a kind, batch capacity, token or prefill capacity, packed capacity, draft depth, and an ordered list of steps; each step names a pipeline state, grid, threadgroup, argument references, and whether a barrier follows. [R/Preliminary/N] Reuse hyperflare's value sources and indexing modes, but replace the graph handle with a compiled program that is validated against the package at load. [R/Preliminary/N] Encode one command buffer per program at load when buffer identities are stable; re-encode on relocation, and keep a diagnostic path that re-encodes per step to separate encoding bugs from kernel bugs.

**Memory budget.** [I/Preliminary/N] With about 51.8 GiB of recommended working set and a measured 303 GB/s read stream, reserve at least 4 to 6 GiB for the OS, the window server, and allocator slack; plan weights plus KV plus scratch inside roughly 44 to 46 GiB (S101, S105). [I/Preliminary/N] For a typical dense GQA model with 36 layers, 8 KV heads, head dimension 128, and BF16 KV, one token needs about 144 KiB of KV, so a 32k-token request needs about 4.5 GiB; paging and prefix sharing are not optional at long context (S55, S56). [R/Preliminary/N] Use one `MTLHeap` for weights, one for page planes, one for continuation rows, and one for scratch; keep a residency set over them so load and eviction are explicit.

**Kernel plan.** [R/Preliminary/N] Use Metal Performance Primitives TensorOps for compute-bound prefill matmuls, starting from Apple's 2x2 simdgroups, 32x32 per-simdgroup tile, and BK of 128 for 16-bit operands; use custom MSL GEMV and grouped-expert kernels for bandwidth-bound decode, where TensorOps is not the bottleneck but the weight stream is (S100, S98). [R/Preliminary/N] Write one fused attention kernel per cache family, beginning with dense paged GQA, then sliding-window and compressed MLA; keep the sink and cache-write steps inside the attention kernel as hyperflare does, because a separate pass doubles KV traffic. [R/Preliminary/N] For v1, expand FP4 and MXFP8 weights to BF16 at load if memory permits, or decode them in-kernel to BF16 operands; use Metal's quantized tensor planes once the OS and dtype match, and do not attempt an `F8_128x4` emulation, which exists for NVIDIA TMA rather than for arithmetic (S31, S32, S98).

**Model order.** [R/Preliminary/N] Start with a public dense 7B to 8B checkpoint and a GQA KV layout, because it exercises prefill, decode, paging, and the frontend without MLA or expert routing. Then add a 30B-class MoE for grouped experts and routing, then an MLA model, then MTP. The repository's `qwen38_dense` recipe is the smallest structural template, but its exact checkpoint is not the point; the point is the split between canonical forward and prepared component (S20, S22, S23).

**Milestones and exit criteria.** [R/Preliminary/N] Milestone 0: single request, dense BF16 model, contiguous KV, OpenAI chat, tokenizer and template, one command buffer per shape; exit when decode is within 20 percent of the bandwidth roofline and output matches a Python reference on a fixed prompt set. [R/Preliminary/N] Milestone 1: paged KV, prefix checkpoints, four concurrent requests, and the useful-work scheduler; exit when a repeated 8k prefix restores without recompute and the qualification harness passes bitwise state checks. [R/Preliminary/N] Milestone 2: FP8 and int4 weights, grouped experts, and MTP; exit when a poisoned disposable-buffer replay reproduces the GLM-class test and speculative acceptance is measured per depth. [R/Preliminary/N] Milestone 3: image inputs, multi-request scheduling at sustained load, and a second Mac over a peer transport; exit when a two-host rank group survives a controller restart. [R/Preliminary/N] Milestone 4: signed packages, trust store, and a minimal Orbit-like grant, only if distribution to other machines matters.

**Performance expectations.** [I/Preliminary/N] Decode is bandwidth-bound, so a first-order ceiling is 303 GB/s divided by the bytes read per token. For an 8B model at 4 bits, about 4.5 GB of weights gives roughly 67 tokens per second before KV and overhead; a 30B model at 4 bits gives about 19; a 70B model at 36 GB gives about 8 (S101, S105). [I/Preliminary/N] MoE models read only active experts per token, so their effective bytes per token are lower than their resident size, and their decode rate can exceed the dense roofline for the same total weights. [I/Preliminary/N] Prefill is compute-bound and should use TensorOps; no measured FLOP rate for this machine was taken, so no prefill prediction is offered (S100).

**Risks.** [I/Preliminary/N] The largest technical risk is host encoding cost: Metal has no graph launch, so every step encodes dispatches, and a hundred-dispatch program may spend more host time than a CUDA graph launch. Measure this before committing to the architecture; if encoding is too expensive, move to indirect command buffers or persistent command buffers with inherited arguments (S99, S102). [I/Preliminary/N] The second risk is API availability: macOS 26.6 on the target machine supports Metal 4, but the 4- and 8-bit float tensor formats and MX scaling described by Apple are macOS 27 features, and the machine has only Command Line Tools, not Xcode, so the Metal toolchain must be installed before kernel work starts (S98, S105). [I/Preliminary/N] The third risk is memory: 64 GB is enough for a 30B 4-bit model with a moderate cache but not for a 70B model with long contexts, and the recommended working set is a performance hint rather than a hard cap (S101, S105).

## Where sources disagree

| Claim | Position A | Position B | How far it resolves |
|---|---|---|---|
| How many tensor-parallel steps may be outstanding | The design doc says one coordinated step is outstanding at a time (S73) | The threaded and parallel executors keep two frame slots, so a second frame can gather readiness while the first executes (S75, S76) | Unresolved by documentation; the code is the operative behavior, and the difference matters for Metal queue depth |
| How many speculative recurrent checkpoints exist | The core design says eight recurrent checkpoint columns per request (S55) | `DeltaState.allocate` bounds speculative tokens at seven, and Kimi encodes the count in a convolution shape (S59) | Likely three expressions of one invariant with different inclusive bounds; not reconciled in the docs |
| Whether Gemma 4 is qualified | The recipe registers Gemma 4 and the model-development doc discusses its templates (S19, S21) | `docs/model-preparation.md` has no Gemma 4 preparation section at this commit, only capacity tables (S24) | Unresolved; registration is not qualification |
| What sampling correctness promises | The MTP design requires distribution-preserving rejection sampling with the proposal's own `q` (S67) | The implementation notes that a fixed seed yields different text and that wider verification changes reduction order near ties (S70) | Resolves as a definition: distribution preservation is not sequence identity, and the engine should state which one a test asserts |
| Whether a warm host cache is useful on unified memory | The offload design says a retained memory store duplicates bytes in the same pool on an integrated device (S49) | The configuration table still permits warm memory with disk and pool on one host (S49) | Resolves by platform: the duplication warning is about capacity, not correctness, and the right default on Apple Silicon is disk-only or id-retention |

[F/Supported/Q] The first two disagreements are code-versus-doc differences rather than measurement disputes, and both are worth resolving before a port copies either number (S73, S75, S55, S59). [I/Preliminary/N] The sampling disagreement is the one most likely to cause a false correctness test: a Metal implementation that matches distributions but not token sequences is correct under one contract and failing under another (S67, S70).

## Acknowledged limitations

[I/Preliminary/N] The adversarial pass accepted the report's main claims but flagged three limits that are not fixed here. First, the line-count and rewrite estimates are counts of files and lines, not dependency analysis, so the "35,000 to 60,000 Rust lines" figure should be treated as a planning range rather than a budget (S96). Second, the Metal encoding-cost risk is stated but not measured; a command-buffer microbenchmark is the next experiment, not a conclusion of this report (S99, S102). Third, the porting table's "Port" judgments are architectural inferences from read code and docs, not a compiled prototype; only a milestone-0 build can confirm that the contract vocabulary survives contact with Metal argument buffers.

[I/Preliminary/N] Two seams were read less deeply than the rest and are labelled as such in the cards. Grammar masking is described only from the frontend caller side; the llguidance matcher and its full-vocabulary byte trie were not carded, so the mask-side contract for Metal is an open question (S85, S90). The Selene store implementations were not read end to end; the manager protocol and geometry were, so the cache-sharing conclusions rest on the protocol and the Helios side rather than on every store path (S53, S54).

## Confidence and evidence gaps

- **Not assessed (read scope: sections)** — `docs/cli-design.md` was read for command surface and configuration precedence, not for every flag; a port should re-read the scheduler and cache options before freezing its own CLI (S80).
- **Not assessed (read scope: sections)** — `docs/model-preparation.md` was read for stages and capacity rules, not every model section; the Gemma 4 qualification question remains open (S24).
- **Blocked** — the exact numerical contract of the fused compressed-MLA kernel is inside FlashInfer/b12x, which is not in this repository; the report can describe the interface but not the accumulation order (S25, S27).
- **Not studied** — no benchmark was run on NVIDIA hardware, so none of hyperflare's performance numbers are reproduced or challenged; the Metal measurements stand alone (S92).
- **Not studied** — grammar masking and constrained decoding on Metal; the repository's llguidance path has no Metal equivalent in this report (S85).
- **Single-source** — the claim that Core AI exposes no scheduler or cache-eviction API rests on two Apple pages that describe the framework at a high level; absence of an API in a product page is weaker evidence than absence in a header (S103, S104).
- **Single-source** — the M5 Pro bandwidth figure is Apple's specification plus one read benchmark on one machine; a second machine and a decode-shaped test would strengthen the roofline (S101, S105).

## What would change my mind

1. [I/Preliminary/N] A measured Metal encode-and-submit cost above roughly one millisecond for a realistic decode program would overturn the "reusable command buffer" plan and push superalloy toward indirect command buffers or a persistent single-command-buffer design (S99, S102).
2. [I/Preliminary/N] A prototype showing that the `PreparedContract` value-source vocabulary cannot express Metal argument tables without per-model special cases would weaken the "port the contract" recommendation and force a simpler, shape-specific ABI (S4, S5).
3. [I/Preliminary/N] Evidence that Core AI can host an external paged KV cache and a custom scheduler would reopen the "do not adopt Core AI" decision, because it would remove most of the execution-layer work (S103, S104).
4. [F/Supported/P] A qualified Gemma 4 preparation path, or a working `_replacement` checkpoint on the pinned commit, would change the recommended first model from a public dense checkpoint to the repository's own smallest recipe (S19, S24).

## Method appendix

- **Tier and effort:** deep; sixteen parallel readers, one per seam, each producing three to six source cards and fourteen claims; synthesis by the lead; an adversarial pass over the draft; two measurement scripts on the target machine.
- **Engines and corpora:** GitHub CLI for repository discovery; `git` for the pinned clone; `rg`, `find`, `sed`, and `wc` for repository search and counting; `gh api`-style repository search for provenance; WebSearch and WebFetch for Apple's Metal, MPP, Core AI, and hardware pages; `pdftotext` for the MPP guide; `swiftc` and Metal for two bandwidth and capability probes.
- **Queries:** see `SEARCHLOG.md` — 43 logged queries, 103 source cards, 248 claims, 27 preliminary. The log records the exact query string, engine, and inclusion decision.
- **Reading:** 76 sources at `full_text`, 27 at `sections`; 85 tier-1 sources, 17 tier-2, one tier-3 (a secondary Metal summary used only for corroboration). Every included source is a file or page opened in this session, pinned to the commit or URL in its card.
- **Measured here:** two `M` claims. (1) Metal device probe on 2026-11-08 with `swiftc` on an Apple M5 Pro, 20-core GPU, 64 GB, macOS 26.6: `hasUnifiedMemory=true`, `recommendedMaxWorkingSetSize=55,662,788,608` bytes, `maxBufferLength=41,747,087,360` bytes. (2) Bandwidth probe with a 2 GiB private buffer, 256-thread threadgroups, ten timed iterations after five warmups: 302.6 GB/s read, 277.4 GB/s copy counting both directions. These are single-machine measurements and support at most preliminary generalization (S105).
- **Citation verification:** `verification.json` — among 103 included rows: 1 verified, 94 existence-only, 8 skipped (HTTP 403 to the verifier's user agent), 0 mismatch, 0 failed. The 94 repository rows are raw URLs pinned to the commit, where reachability plus the local byte-for-byte card is the real check. The 8 Apple rows blocked the verifier but were opened in-session through WebFetch, and their excerpts are in the cards; they are recorded as `agent_extracted`, not as absent.
- **Known limits of the search:** the repository is one commit and one project; no independent implementation of the same design was available, so most claims rest on one provenance (the repository itself) and are labelled `Supported` only because they are tier-1 files read at `full_text`. External corroboration exists only for the Metal baseline.

## Source register

| id | Reference | Read scope | Verification |
|---|---|---|---|
| S1 | `README.md` — product statement and design principles | full_text | existence-only (pinned raw URL) |
| S2 | `AGENTS.md` — architectural invariants and contribution rules | full_text | existence-only |
| S3 | `docs/core-design.md` — targets, contract, preparation, runtime, state | full_text | existence-only |
| S4 | `helios/model-contract.md` — prepared contract prose | full_text | existence-only |
| S5 | `helios/src/model/contract.rs` — contract schema and validation | sections | existence-only |
| S7 | `docs/model-preparation.md` — preparation stages | sections | existence-only |
| S8 | `ignition/preparation/aot.py` — AOT compile and guards | full_text | existence-only |
| S9 | `ignition/preparation/compilation.py` — compilation and artifact identity | full_text | existence-only |
| S10 | `ignition/preparation/capture.py` — capture and warmup | full_text | existence-only |
| S11 | `ignition/preparation/execution.py` — graph signature and manifest | full_text | existence-only |
| S12 | `ignition/preparation/contract.py` — runtime contract emission | full_text | existence-only |
| S13 | `docs/package-format-design.md` — container, payloads, sharding | full_text | existence-only |
| S14 | `docs/runtime-package-design.md` — preparation boundary and rebuild | full_text | existence-only |
| S15 | `helios/src/package/container.rs` — safetensors container | full_text | existence-only |
| S16 | `helios/src/package/schema.rs` — payload and allocation schema | full_text | existence-only |
| S17 | `helios/src/runtime_package/protection.rs` — signed protection and placement | sections | existence-only |
| S18 | `helios/src/runtime_package/protobuf.rs` — bounded decoding | full_text | existence-only |
| S19 | `docs/model-development.md` — recipe and component rules | full_text | existence-only |
| S20 | `ignition/recipes/declaration.py` — planning declarations | full_text | existence-only |
| S21 | `ignition/recipes/__init__.py` — recipe registry and aliases | full_text | existence-only |
| S22 | `ignition/recipes/qwen38/recipe.py` — largest recipe | full_text | existence-only |
| S23 | `ignition/recipes/glm53/recipe.py` — MLA and DCP recipe | full_text | existence-only |
| S24 | `docs/model-preparation.md` — model sections | sections | existence-only |
| S25 | `helios/src/cuda.rs` — driver surface | full_text | existence-only |
| S26 | `ignition/components/native_operator.py` — operator contract | full_text | existence-only |
| S27 | `ignition/components/compressed_mla.py` — mixed-cache attention | full_text | existence-only |
| S28 | `ignition/components/collectives.py` — collective operators | full_text | existence-only |
| S29 | `ignition/components/sm103_projection.py` — packed GEMM tactics | full_text | existence-only |
| S30 | `ignition/components/paged_tma.py` — FP8 prefill kernel | full_text | existence-only |
| S31 | `ignition/components/block_fp8.py` — block-FP8 projection | full_text | existence-only |
| S32 | `ignition/components/block_fp8_weights.py` — native FP8 weights | full_text | existence-only |
| S33 | `ignition/preparation/quantization.py` — admitted formats | full_text | existence-only |
| S34 | `ignition/components/weights.py` — weight loading and scale layouts | sections | existence-only |
| S35 | `ignition/reference/qwen38_quant.py` — quantization reference | full_text | existence-only |
| S36 | `docs/package-format-design.md` — materialization rules | sections | existence-only |
| S37 | `ignition/preparation/execution.py` — graph catalog | full_text | existence-only |
| S38 | `ignition/preparation/graphs.py` — graph ownership rules | full_text | existence-only |
| S39 | `helios/src/execution/transport.rs` — replay transport | full_text | existence-only |
| S40 | `helios/src/replay.rs` — minimal replay protocol | full_text | existence-only |
| S41 | `helios/src/runtime_package/format.rs` — graph body reconstruction | full_text | existence-only |
| S42 | `docs/direct-execution.md` — diagnostic replay | full_text | existence-only |
| S43 | `helios/src/server.rs` — native server | full_text | existence-only |
| S44 | `helios/src/server/runtime.rs` — model worker | full_text | existence-only |
| S45 | `helios/src/server/http.rs` — HTTP handlers | full_text | existence-only |
| S46 | `helios/src/server/runtime.rs` — channels and budgets | sections | existence-only |
| S47 | `helios/src/server/stops.rs` — stop filtering | full_text | existence-only |
| S48 | `docs/api.md` — API surface | sections | existence-only |
| S49 | `docs/prefix-cache-offload.md` — checkpoint and offload design | full_text | existence-only |
| S50 | `helios/src/cache.rs` — GPU checkpoint cache | full_text | existence-only |
| S51 | `helios/src/cache/hash.rs` — prefix hashing | full_text | existence-only |
| S52 | `helios/src/offload/transfer.rs` — transfer batching | full_text | existence-only |
| S53 | `selene/src/geometry.rs` — shared plane geometry | full_text | existence-only |
| S54 | `selene-manager/PROTOCOL.md` — sharing protocol | sections | existence-only |
| S55 | `docs/core-design.md` §4 — complete state | full_text | existence-only |
| S56 | `docs/prefix-cache-offload.md` — state and record format | sections | existence-only |
| S57 | `helios/src/model/contract.rs` — state views | full_text | existence-only |
| S58 | `helios/src/engram.rs` — Engram reader | full_text | existence-only |
| S59 | `ignition/recipes/kimi3/pool.py` — KDA state layout | full_text | existence-only |
| S60 | `ignition/recipes/deepseek41/engram.py` — Engram tables | full_text | existence-only |
| S61 | `docs/scheduling-theory.md` — scheduling objective | full_text | existence-only |
| S62 | `docs/scheduling-runtime-design.md` — native policy | full_text | existence-only |
| S63 | `helios/src/scheduler/utility.rs` — utility arithmetic | full_text | existence-only |
| S64 | `helios/src/scheduler/policy.rs` — plan selection | sections | existence-only |
| S65 | `helios/src/scheduler.rs` — scheduler state and preemption | sections | existence-only |
| S67 | `docs/mtp-design.md` — speculation and state transactions | full_text | existence-only |
| S68 | `docs/glm-batched-speculation-defect.md` — defect analysis | full_text | existence-only |
| S69 | `ignition/components/speculation.py` — verification sampling | full_text | existence-only |
| S70 | `ignition/components/draft_sampling.py` — draft sampling | full_text | existence-only |
| S71 | `helios/src/scheduler/speculation.rs` — speculative scheduler | full_text | existence-only |
| S72 | `ignition/components/dspark.py` — DSpark drafter | full_text | existence-only |
| S73 | `docs/same-process-tp.md` — threaded TP design | full_text | existence-only |
| S74 | `docs/multi-host.md` — multi-host serving | sections | existence-only |
| S75 | `helios/src/execution/threaded.rs` — threaded ranks | full_text | existence-only |
| S76 | `helios/src/execution/parallel.rs` — frame agreement | full_text | existence-only |
| S77 | `ignition/components/collectives.py` — collective buffer contract | sections | existence-only |
| S78 | `docs/package-format-design.md` — TP deployments | sections | existence-only |
| S79 | `docs/orbit.md` — control plane | sections | existence-only |
| S80 | `docs/cli-design.md` — command surface and config | sections | existence-only |
| S81 | `docs/signing.md` — package trust | full_text | existence-only |
| S82 | `flare/src/orbit/grant.rs` — signed grants | full_text | existence-only |
| S83 | `flare/src/trust.rs` — trust store | full_text | existence-only |
| S84 | `flare/src/distribution.rs` — distribution checks | full_text | existence-only |
| S85 | `helios/src/frontend/mod.rs` — frontend boundary | full_text | existence-only |
| S86 | `helios/src/frontend/templates.rs` — template patching | full_text | existence-only |
| S87 | `helios/src/output/tagged.rs` — streaming parser | full_text | existence-only |
| S88 | `helios/src/server/stops.rs` — stop sequences | full_text | existence-only |
| S89 | `helios/src/frontend/images/mod.rs` — image processing | sections | existence-only |
| S90 | `docs/api.md` — logprobs and usage | sections | existence-only |
| S91 | `docs/verification.md` — evidence router | full_text | existence-only |
| S92 | `docs/performance-work.md` — performance claims | full_text | existence-only |
| S93 | `docs/core-design.md` §5 — acceptance | sections | existence-only |
| S94 | `qualify/graph_execution.py` — qualification harness | full_text | existence-only |
| S95 | `pyproject.toml` — Python dependency boundary | full_text | existence-only |
| S96 | `helios/Cargo.toml` — Rust feature boundary | full_text | existence-only |
| S97 | Apple, WWDC26 Metal guide | full_text | verified |
| S98 | Apple, Optimize custom machine learning operations with Metal tensors | full_text | verified |
| S99 | Apple, Combine Metal 4 machine learning and graphics | full_text | verified |
| S100 | Apple, Metal Performance Primitives Programming Guide | full_text | verified |
| S101 | Apple, MacBook Pro M5 Pro/Max tech specs | full_text | verified |
| S102 | Blake Crosley, Metal 4 Essentials | full_text | verified |
| S103 | Apple, Core AI | full_text | verified |
| S104 | Apple, Meet Core AI | full_text | verified |
| S105 | Apple, MTLDevice working-set and unified-memory docs | full_text | verified |
