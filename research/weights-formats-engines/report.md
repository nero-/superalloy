# Why does every Mac engine use its own quant format, is safetensors not enough, and how do the others get concurrency right?

**Answer.** [F/Supported/Q] safetensors is a container, not a quantization scheme: it defines an 8-byte length, a JSON header of dtype/shape/offsets, and one contiguous buffer, and it deliberately specifies no group size, no scale dtype, no bit order and no kernel layout (S301, S302). [F/Supported/Q] vLLM does use safetensors, but the numbers live in AWQ, GPTQ, FP8-block or ModelOpt tensors whose unpacking is CUDA-kernel-specific, and hyperflare uses safetensors as a payload box for its own records rather than as a portable weight format (S307, S308, S305). [F/Supported/Q] MLX quant exists because Apple GPUs had no block-scaled tensor instruction before M5, so the winning kernel dequantizes group-64 affine codes into a 16-bit threadgroup tile and runs an fp16 `matmul2d`; even today no MLX kernel feeds 4- or 8-bit operands to the tensor unit (S313, S355). [R/Supported/N] Superalloy should therefore read ecosystem safetensors directly and repack at load into one affine layout — the repacks are value-exact for AWQ, GPTQ, GGUF Q4_K/Q5_K and NVFP4/MXFP4 — and should not invent a proprietary format or reimplement K-quant kernels.

**Answer, concurrency and prefill.** [F/Supported/Q] The engine that scales concurrency does one thing the others do not: it packs a decode row for every admitted sequence and prefill chunks for newly admitted ones into one forward under a token budget, admits by KV bytes rather than by sequence count, and preempts back to a prefix snapshot; Splash instead caps decode at four lanes in a compile-time ABI and never shares a forward between prefill and decode, which bounds it near 265-390 tok/s (S367, S368, S372). [F/Supported/Q] Prefill on the M5 Ultra is compute-bound and the largest measured lever is dtype: int8 activations on packed 4-bit weights took a 27B from 1,841 to 2,650 tok/s at 16k, against 124 TFLOPS fp16 and 223 TOPS int8 measured on the same machine (S361). [I/Preliminary/P] The reproducible prefill ceiling for that model and engine class is roughly 3,300-3,700 tok/s, and the 15-23% chunk-policy wins and 2-19% attention-layout wins sit below it (S361, S363, S365).

**Scope.** [F/Supported/Q] Eight Apple-Silicon engines and MLX itself at pinned commits, plus the safetensors specification, vLLM's quantization documentation, and the four benchmark provenances that exist for Mac engines (S301, S308, S385). Model quality, pricing, and app UX are out of scope; one engine (TensorFold) is read from its documentation and kernel sources, not executed.

**Tier.** [F/Supported/Q] Deep: sixteen readers, one seam each, 92 source cards, 210 claims, plus a lead synthesis and adversarial pass (S331, S343, S355).

## Findings

### 1. safetensors answers transport, never arithmetic

[F/Supported/Q] A safetensors file is an 8-byte little-endian length, an N-byte JSON header beginning with `{`, and one byte buffer; each tensor entry is a dtype, a shape, and a start and end offset into that buffer, end exclusive (S301). [F/Supported/Q] The reference validator requires the tensors to tile the buffer in header order with no gaps and rejects a file with trailing bytes, so a conforming file has no padding at all and a tensor may begin at any byte offset; a GPU path that needs aligned buffer starts must copy or sub-allocate (S301, S302). [F/Supported/Q] The dtype enum already carries `F4`, `F8_E4M3` and `F8_E8M0`, but the published JSON schema admits only integer and float widths, and MLX reads the FP8 names as raw `uint8` with no `F4` support, so legal files exist that major engines cannot load (S302).

[F/Supported/Q] `__metadata__` is string-to-string only; in the seven repositories surveyed every writer that sets it sets exactly one key, `format`, with value `pt` or `mlx` (S301, S306). [F/Supported/Q] Quantization parameters are not in the file: transformers stores a `quantization_config` in `config.json`, MLX stores `quantization` there, and TensorFold reads the MLX key before the legacy one (S303, S332). [I/Preliminary/P] The split is systematic and load-bearing: AWQ's `version: "gemm"` and `"gemv"` describe two incompatible intra-int32 packings, so two files with identical dtypes and shapes need different unpacking code (S307, S302).

[F/Supported/Q] Every scheme in this corpus is stored in valid safetensors as ordinary `U32`, `U8` or `BF16` tensors: MLX packs eight 4-bit codes per `uint32` low-to-high, hyperflare's NVFP4 puts two E2M1 codes per byte with a per-row E4M3 base plus offsets, and oMLX rewrites ternary codes from `U32` into base-3 `U8` without touching the container (S313, S310, S337). [F/Supported/Q] Hyperflare is the clearest case: payloads are one-dimensional `U8` blobs, and its own documentation says safetensors supplies framing and offsets while protobuf supplies typed metadata, with format, block size, scale atom geometry, tile order and row rotation re-declared in its records (S305). [I/Supported/N] "Just use safetensors" is therefore already true of every engine here, and it decides nothing about whether the bytes can be computed on; a loader that says "we read safetensors" has chosen a parser, and a loader that says "we read affine, bits 4, group 64" has chosen a kernel.

### 2. Three separable layers, and only the first is portable

[F/Supported/Q] The corpus separates cleanly into numeric encoding (bit width, group size, scale dtype, zero-point, bias, global scale), checkpoint packing (nibble order, axis order, scale-tensor orientation), and kernel layout (vendor tiles and swizzles such as CUDA's `F8_128x4`, MLX's output-major uint32 with per-group scales, and hyperflare's prepared catalog of scale atoms, tile order and row rotation) (S311, S312). [F/Supported/Q] MLX proves the numeric layer is already portable: it has `QuantizationMode` for affine, mxfp4, mxfp8 and nvfp4, with group 16 for nvfp4 and 32 for the MX modes, a float32 global scale legal only for nvfp4, and Metal kernels that read all three (S312, S315).

[F/Supported/Q] Layers two and three are what resist porting. An AWQ `qweight` needs a transpose before MLX can read it, a ModelOpt NVFP4 scale tensor needs reorienting to output-major, and no scheme in this corpus is consumable by a Metal kernel with zero repacking today (S307, S310). [I/Preliminary/P] The practical consequence: the question is not which container to use but which *kernel layout* to standardize on, and how many source packings one loader can map into it without requantizing.

### 3. Why MLX quant exists, and what it actually does

[F/Supported/Q] MLX's default weight format is per-group asymmetric affine quantization along the input dimension, `w = scale*q + bias`, with unsigned `q`, float scale and float bias of the model dtype, one pair per group of 32, 64 or 128 consecutive values of a row; legal widths are 1,2,3,4,5,6 and 8, with 4-bit and group 64 as defaults (S316, S313). [F/Supported/Q] The quantizer is not textbook min/max: it takes the group's magnitude-dominant extreme, may store a negative scale, and sets the bias to that extreme, so `q = 0` decodes exactly to an input element (S313). [F/Supported/Q] Weights are `uint32` with last dimension K times bits over 32, scales and biases have the last dimension K over the group size, and packing is little-endian within each word (S313).

[F/Supported/Q] Three kernel families consume those bytes. Vector kernels for decode fold the bias into the activation sum and return `scale*accum + sum*bias`, so a group costs one fma and no materialized weights (S313, S355). Block GEMM for prefill dequantizes packed words into a `threadgroup T` tile of 16-bit values and runs a simdgroup MMA (S355). NAX swaps the instruction for `mpp::tensor_ops::matmul2d` with a 16x32x16 descriptor, gated on macOS 26.2 and GPU generation 17 or later, but the operands are still 16-bit (S355, S357).

[F/Supported/Q] Attention and every quantized path share one limit: the tensor unit always sees 16-bit operands, including for mxfp4, mxfp8 and nvfp4, so quantization buys bandwidth and not FLOPs, and the dequantize step sits on the critical path of a compute-bound prefill (S355, S358). [F/Supported/Q] That is the honest answer to "why MLX quant": it is the cheapest encoding that a pre-M5 Apple GPU could dequantize into fp16 at memory speed, and it remains the layout every MLX kernel is written against, not a hardware format (S313, S355).

[I/Preliminary/P] Its costs are metadata and rigidity. At group 64 with fp16 scale and bias, a 4-bit model carries 0.5 extra bits per weight (4.5 bpw); group 32 costs 1.0 (5.0 bpw); mxfp4 with its 8-bit scale is 4.25 bpw and needs no bias (S313). The group size also leaks into kernel eligibility: NAX wants K divisible by 64, and the block loader requires a column tile not to straddle a group (S355).

### 4. Every ecosystem format, and what Metal can do with it today

| Format         | Numeric encoding                                              | Checkpoint packing                                                                          | Metal status                                                                                | Evidence   |
| -------------- | ------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | ---------- |
| MLX affine     | group 32/64/128 affine, scale + bias                          | uint32 8 codes/word, output-major                                                           | Native in MLX; the de facto serving layout                                                  | S313, S355 |
| AWQ int4       | group 128, asymmetric, zero-point                             | int32 packed as input-major with eight output columns per word, interleaved 0,2,4,6,1,3,5,7 | Not native; mlx-lm transposes and rewrites `bias = -z*s`, value-exact                       | S307, S373 |
| GPTQ int4      | group 128, zero-point, optional `g_idx`                       | int32 packed, `(in,out)`                                                                    | Not native; mlx-lm routes it through the AWQ unpack, vllm-metal refuses it                  | S373, S319 |
| FP8 block W8A8 | E4M3, 128x128 `weight_scale_inv`                              | per-tensor E4M3                                                                             | vllm-metal dequantizes to bf16 at load; MLX has no FP8 weight mode except mxfp8             | S307, S373 |
| NVFP4          | E2M1, group 16, E4M3 scale, FP32 global                       | uint8 two codes/byte, low nibble first                                                      | MLX has nvfp4 kernels; ModelOpt packing needs scale reorientation                           | S310, S312 |
| MXFP4 / MXFP8  | E2M1 or E4M3, group 32, E8M0 scale                            | uint8 blobs                                                                                 | MLX has both modes; Splash reads both                                                       | S312, S328 |
| GGUF Q4_K      | 256-weight super-block, 8 sub-blocks of 32, `d*sc*q - dmin*m` | fp16 `d`/`dmin` + packed 6-bit scales                                                       | Identical to affine group 32 (`scale=d*sc`, `bias=-dmin*m`); vllm-metal repacks bit-for-bit | S349, S373 |
| GGUF Q6_K      | 16-wide sub-groups                                            | 210 bytes per 256                                                                           | Cannot express as affine; vllm-metal keeps raw bytes and a custom kernel                    | S349, S373 |

[F/Supported/Q] The conversions that are lossless are lossless for one reason: a per-group integer zero point can be carried into MLX's float bias. MLX's own GGUF importer already does exactly that for Q4_0/Q4_1/Q8_0, setting `biases[i] = -8 * scales[i]` and repacking nibbles without changing any decoded value (S317, S373). [F/Supported/Q] vllm-metal extends the same identity to Q4_K, setting `scale = d*sc` and `bias = -dmin*m` in float32 and claiming bit-for-bit agreement with gguf's dequantizer (S373). [F/Supported/Q] AWQ follows the same algebra, `(w - z)*s` to `w*s + b` with `b = -z*s`, and the mlx-lm test states that the checkpoint's scales and zero-points survive the repack intact (S307, S373).

[F/Supported/Q] The conversions that are not lossless are not close: FP8 dequantized to bf16 is exact per element but gives up a two-to-one memory saving (and vllm-metal takes that loss anyway), and GGUF Q6_K/Q3_K/Q2_K have 16-wide sub-groups that affine at 32 or 64 cannot express, so they need requantization or a raw-block kernel (S307, S349). [F/Supported/Q] The silent killers are orders, not arithmetic: GGUF packs MXFP4/NVFP4 nibbles half-split (byte j holds elements j and j + block/2) while ModelOpt packs consecutive pairs, and llama.cpp's converter rewrites the planes rather than reinterpreting them (S373). [F/Supported/Q] The NVFP4 global scale is a separate companion tensor applied at inference, so a loader that ignores it serves weights off by a constant factor (S373, S310).

[F/Supported/Q] The sharpest evidence that a wrong format contract silently degrades output rather than failing is a group-size bug: inferd 0.2.0 assumed group 64 on a group-128 checkpoint, the MoE experts loaded wrongly, and the model "computed garbage at plausible speeds" with top-1 wrong on every check sequence until the loader read the group size from `config.json` (S381, S373).

### 5. The engine landscape, mechanism by mechanism

[F/Supported/Q] **Splash** reads the widest set of ecosystem checkpoints — mlx-lm affine/mxfp4/nvfp4, ModelOpt NVFP4 and FP8, llm-compressor NVFP4/FP8, and GGUFs from Q2_K to Q8_0, IQ1-IQ4, MXFP4, NVFP4 and Prism ternary — but no kernel ever reads their bytes: every start repacks target, draft and vision tensors into one in-memory plane-split image with 64-row tiles, a 32-element group atom and `plane0`/`plane1`/`meta` planes, described by a 44-entry format table (S325, S326). [F/Supported/Q] MLX affine is one entry in that table, so MLX and GGUF targets run on the same kernels, and the repack requantizes nothing (S326, S330). [F/Supported/Q] Its batching is a compile-time four-lane ABI with one kernel binding per lane, its decode plan and its advertised concurrency, which is why 64 agents got 32 of 96 requests refused and why throughput plateaus at four lanes times 70-110 tok/s per stream (S327, S368). [F/Supported/Q] Splash's prefill runs 2,048-token chunks with a 128-row unsplit tile and adds a block-sparse attention path for Flash-Next; its own M5 Pro numbers are 363 tok/s prefill at 32K with 74 tok/s decode, and a 2,048-token chunk at 559 tok/s against llama.cpp's 374 (S329). [F/Supported/Q] Its Neural Engine split is a per-channel FFN split admitted only on a measured 5% gain: 8 of 34 channel units on an M5 Max, 14-15 on an M5 Pro, 25-26 on an M6, with a breaker that stops a losing split (S330).

[F/Supported/Q] **TensorFold** is a Zig engine that serves Metal and CUDA from one binary and states its weight contract explicitly: it keeps packed words, scales and biases at their stored precision, does not convert *values* during loading, and lists GGUF, AWQ, GPTQ, NVFP and MXFP as formats that "require their own readers and kernels" (S332). [F/Supported/Q] That "no conversion" promise is about arithmetic, not layout: every quantized projection is re-laid-out at load into a 32-row lane tile of uint32 code words with interleaved bf16 scale and bias, copied on the host with the bytes unchanged, and only routing by capability decides which modules get the tile (S334). [F/Supported/Q] Its decode kernel keeps codes exact — widening 32 codes to bf16 by ORing a constant and paying the zero-point in the epilogue against the input row's group sums — while its prefill kernel has 32 threads dequantize one 64-column group into a threadgroup bf16 tile that every simdgroup reads, so both paths are bit-identical reimplementations of MLX's NAX kernels and the bet is layout and schedule, not arithmetic (S333, S335). [F/Supported/Q] Its prompt width and K-split are per-chip constants measured over every layer's matrix, 2,048 rows on generation 17 and 512 on earlier chips (S335). [F/Supported/Q] Its M5 Ultra numbers are 1,904.9 and 1,856.9 tok/s for cold 2K and 8K prompts at 4-bit with 47.7 tok/s decode, and 1,325/1,269/1,171 tok/s native prefill at 2k/8k/32k through its served API — which trails mlx-lm's 1,216/1,860/1,699 at 8k and 32k in the same table (S331). [F/Supported/Q] On one DGX Spark at 48 requests with 16 in flight it reports 161.7 tok/s against vLLM's 132.1, evidence that its scheduler, not its kernels, carries its multi-stream case (S331). [F/Supported/Q] Its prefill policy widens to 2,048-row frames on M5 when nothing else decodes, narrows to 512 when something does, and gives a long prompt at most a quarter of its own time while replies decode (S331).

[F/Supported/Q] **oMLX** does not implement continuous batching itself: its scheduler delegates token-level batching to mlx-lm's `BatchGenerator`, and MLX's batched KV is a dense left-padded cache with no block table (S337). [F/Supported/Q] What it builds is a vLLM-shaped host-side block manager with reference counts, chain-hash dedup, copy-on-write and 256-token blocks, plus a tiered cache that writes one safetensors file per block named by SHA-256, with recurrent state in sidecar files (S340). [F/Supported/Q] Its prefill is serial by default (`prefill_batch_size=1`, 2,048-token chunks, chunked prefill off), so N concurrent long prompts become a queue and the measured TTFT median equals the maximum, 29.5 s for the last of 32 agents (S337, S342). [F/Supported/Q] It reads MLX affine only, plus BF16/FP16, FP8/MXFP8, Gemma 4 QAT and ModelOpt NVFP4 as sources for its own oQ writer; AWQ and GPTQ have no path, and a GGUF "runs only on an external engine" (S337, S338). [F/Supported/Q] Its one format-relevant kernel, `oq_a8_nax`, decodes packed Q4/Q5/Q6 codes straight into int8 tensor-op fragments and multiplies them against int8 activations through the M5 int8 path, with no unpacked int8 weight matrix ever materialized; inferd ported it and measured 2,650 against 2,385 tok/s at 16k without 22.7 GiB of copies (S341, S361).

[F/Supported/Q] **MLX-Serve** is a Zig server with no Metal host code: it compiles MLX from pinned sources with M5 NAX kernels and reaches it through hand-written mlx-c FFI, adding 195 shared and 141 per-plugin MSL files through MLX's JIT custom-kernel API (S343). [F/Supported/Q] It accepts dense, affine 2-8 bits at group 32/64/128, nvfp4, mxfp4, mxfp8, fp8-rows and fp8-block128 in place, with no dequantized shadow copy, and refuses unknown modes by name; there is no AWQ or GPTQ branch (S344). [F/Supported/Q] Batching is a per-architecture verdict rather than a mode: one MLX inference thread, batched decode only where safe, a serial path with a recorded reason otherwise, and above 1,024 KV tokens it attends per slot with its own view so padding is not paid (S345). [F/Supported/Q] Prefill is per slot and chunked from a memory-priced ladder, yields to decoders for at most a quarter of wall time at chunk boundaries, and narrows to 2,048 tokens while anyone decodes (S346). [F/Supported/Q] Its benchmarks are context-free (median of three, code-completion prompt), but inferd's independent sweep resolves context: 224/209/191 tok/s decode and 1,962/1,878/1,731 tok/s prefill at 8k/16k/32k, with 67.6 GiB peak wired against inferd's 198.1 (S343, S387).

[F/Supported/Q] **vLLM Metal** is the proof that vLLM's scheduler and safetensors checkpoints run on a Mac: upstream supplies the scheduler, paged KV block management, chunked prefill, sampling and the OpenAI frontend, mlx_lm supplies the token-wise math, and the plugin replaces only attention plus M5 NAX prefill (S321, S323). [F/Supported/Q] Its pages are 16 tokens regardless of the scheduler's 144- or 160-token block: a zero-copy reshape splits each scheduler block into kernel blocks with expanded block tables (S321). [F/Supported/Q] Its quant intake is narrow and literal: AWQ only at 4-bit, group 128, zero-point and GEMM packing, repacked by mlx-lm into affine; GPTQ raises a hard error; FP8 must arrive as bf16 or MXFP8; GGUF is the widest native path (S322, S319). [F/Supported/Q] Its measured grouped-NAX prefill cuts TTFT by 18.8/13.9/11.5% on M5/M5 Pro/M5 Max for a 144-query continuation over a 31k cached prefix, but only 5.9/2.0/3.8% on a cold 32k prompt, and a broader six-head rule regressed 36% on 20-core parts (S320).

[F/Supported/Q] **llama.cpp** is the mainstream path and its layout is co-designed with its kernels: Q4_0 is 18 bytes per 32 weights with one fp16 scale and an implicit `-8` offset, K-quants raise the block to 256 weights with an fp16 `d`/`dmin` pair and 12 bytes of packed 6-bit sub-scales, and MXFP4/NVFP4/IQ families add codebooks (S349). [F/Supported/Q] ggml-metal picks kernels by the token count of the step: mat-vec up to 8 rows, a small-batch kernel for 2-8, a simdgroup-MMA band up to 16 rows with dtype-specific lower bounds measured on an M3 Ultra, and a tiled mat-mat kernel above that (S350). [F/Supported/Q] It does use M5 tensor units, but narrowly: `has_tensor` maps to `MTLGPUFamilyMetal4`, the tile becomes a 64x128 `matmul2d` with a 32-element K step, and the path is enabled by a device-name allowlist because it measured about 5% slower on an M2 Ultra (S351). [F/Supported/Q] The server fuses one batch per iteration: every generating slot contributes one token and a prefilling slot contributes prompt tokens up to `n_batch`, so prefill and decode of different requests share one `llama_decode`, with KV as one tensor per layer and per-sequence cell ranges (S353). [F/Supported/Q] Its committed Apple numbers are M2 Ultra: a 7B Q8_0 at 1,565.9 tok/s prefill and 79.7 tok/s decode, a 20B MXFP4 at 2,713 and 130, and 32 streams lifting aggregate decode from 130 to 536 (S354).

[F/Supported/Q] **Exo, OdyssAI-X, pd-bridge and MLC** show the multi-node and disaggregated end. Exo has two transports and two sharding modes, and is the only Mac engine with a real disaggregation path in-tree: `ENABLE_DISAGGREGATION`, a rank-0 prefill server streaming per-layer `KVChunk` and `ArraysState` frames (S391). [F/Supported/Q] OdyssAI-X is exo-derived over JACCL RDMA and documents that quantized KV combined with continuous batching silently corrupts output today (S393). [F/Supported/Q] pd-bridge is the most direct evidence about where each platform is strong: prefill on two DGX Spark GB10 nodes at 1,944-2,077 tok/s against 423 tok/s for the M3 Ultra decoder alone, giving 42.6 s to 28.2 s at 25k and 205.8 s to 72.9 s at 82k, with decode unchanged (S392). [F/Supported/Q] MLC exposes disaggregation as three router calls that presume a shared addressable KV layout (S394).

[F/Supported/Q] **inferd**, the phase-2 baseline, remains the concurrency reference: 149.9 to 893.9 tok/s at 1 to 64 agents on one M5 Ultra at 16k, with mixed decode and prefill rows in one step, admission by KV bytes, preemption back to a snapshot-carrying prefix cache, and DFlash2 speculation that narrows its verify block as concurrency rises (S367, S387).

### 6. Why the concurrency curves differ

[F/Supported/Q] Splash's plateau is a constant, not a limit: `SPLASH_MAXIMUM_BATCH_WIDTH 4u` sizes its draft-attention and block-indexer arrays, its decode plan and its advertised concurrency, and Splash never shares a forward between prefill and decode because they use different Metal graphs (S368). [I/Preliminary/P] Four lanes at its observed 70-110 tok/s per stream bounds it at 280-440 tok/s, which is where the measured 265-390 plateau sits, so no further explanation is needed (S368, S387).

[F/Supported/Q] MLX itself has no paged or ragged attention: `scaled_dot_product_attention` takes one KV length per batch plus a mask, and there is no `cu_seqlens` or page table in the fast-attention signature (S370). [F/Supported/Q] Every MLX-based engine therefore chooses a workaround: mlx-serve pads each slot's KV to the group's longest, caps the group by a 1.5x padding-waste ratio, and pushes the longest slots to a serial path; oMLX uses a dense left-padded `BatchKVCache` and leaves chunked prefill off; vLLM Metal writes its own paged varlen kernel and bills per-request lengths (S345, S337, S321).

[F/Supported/Q] llama.cpp takes the fourth route: it fuses prefill and decode into one batch per iteration and keeps one unified KV tensor per layer with per-sequence cell ranges, so prompt reuse, context shift and slot persistence are bookkeeping rather than kernel work (S353). [I/Preliminary/P] The mechanisms sort by cost. Mixed decode-plus-prefill steps, admission by bytes rather than count, priority, preemption with resume and chunk ordering are scheduler-only and cheap. A block-table attention kernel with ragged row launches is a kernel change. Dropping pad-to-longest inside MLX needs a framework signature change, which is why every engine that needed it wrote its own kernel (S368, S370).

### 7. Prefill: the levers, ranked by measured effect

[F/Supported/Q] The dominant lever is dtype on packed weights. On one M5 Ultra a 27B 4-bit model prefills at 1,841 tok/s at 16k on the bf16 path, 2,555 with PF8 (group-free int8 weights and rotated per-row int8 activations, costing 22.7 GiB of copies) and 2,650 with QA8 (int8 activations on packed 4-bit weights, no copies, returning 23 GiB to the KV pool) (S361). [I/Preliminary/P] That is +44% end to end, and the two int8 variants differ by 11% only because one keeps the shipped format — a formatting decision, not math (S361).

[F/Supported/Q] The lever's size is a chip property: on an M4 Pro without GPU neural accelerators the prefill GEMM is 93.0% of an 8k prefill and attention is 3.8%, so no attention work can pay more than about 4% there (S361). [F/Supported/Q] Headroom is bounded by the measured tensor rate of 124 TFLOPS fp16 and 223 TOPS int8: at 2,650 tok/s a 27B needs about 143 TFLOP/s of model FLOPs, roughly 64% of the int8 rate, and a GEMM at 90% of 223 TOPS implies 3,300-3,700 tok/s (S361). [I/Preliminary/P] Exceeding that needs a cheaper dtype on the tensor units, fewer FLOPs per token, or a second machine.

[F/Supported/Q] Attention layout is a short-query, long-prefix lever: vLLM Metal's grouped NAX prefill gains 18.8/13.9/11.5% TTFT on a 144-query continuation over 31k cached tokens, but only 5.9/2.0/3.8% on a cold 32k prompt, and the same six-head layout that gained 12.5% at 10 cores regressed 36.3% at 20 and 33.2% at 40 (S363). [F/Supported/Q] Chunk policy is worth 6-23%: 2,048-row chunks beat 1,024 by 5.9-10.5% on a 35B MoE at 16k, and TensorFold's arrival-order prefill with 8,192-token chunks gives the eighth of eight users a first token at 26.4 s against 31.6 s at 2,048 (S361, S365). [F/Supported/Q] Fusing same-input prompt projections into one grid is worth +9.5% prefill on one stream for Qwen3.8 BF16 (S365).

[F/Supported/Q] Tile and walk-order tuning does not reproduce: the mlx.fast entry claiming a prefill gain from a prompt row-block band was withdrawn, and inferd's bit-identical port measured 963 to 959-962 tok/s at 1,065 tokens with the GEMM already at about 58 of 64 bf16 TFLOPS (S362). [F/Supported/Q] The whole mlx.fast span from 1.669 to 1.780 is +4% prefill against -7% decode, about forty pieces worth 0.1-1% each (S362).

[F/Supported/Q] The Neural Engine split is a small-Mac lever, not an Ultra lever: Splash admits 8 of 34 channel units on an M5 Max behind a 5% gate, and inferd's independent M4 Pro sweep moved 122/114 to 212/218 tok/s at 26 units, while nothing measures the split on an 80-core Ultra and Splash's own calibration gives it 3.8% there (S330, S361).

### 8. Disaggregated prefill is real, and it is the fallback if one node is not enough

[F/Supported/Q] pd-bridge puts prefill on two DGX Sparks and decode on one Mac Studio over ordinary 10 GbE, cutting cold-prompt latency from 42.6 to 28.2 s at 25k, 205.8 to 72.9 s at 82k, and 732.3 to 200.3 s at 241k, with decode unchanged at 23-25 tok/s (S392). [F/Supported/Q] It does not move a KV cache: a vLLM hook runs the Mac's exported projection weights plus a port of MLX pooling on the Spark GPU and ships about 10 KB per token, against 256 KiB per token for the plain-attention RDMA path whose overhead was 1.32 s (S392). [I/Preliminary/P] That is the clearest confirmation of the platform asymmetry this whole study assumes — Mac decode is strong, Mac prefill trails a CUDA box — and it is also a warning: the mechanism is a model-specific attention port, not a transport feature.

### 9. What superalloy should do

[R/Supported/N] **One runtime layout, ecosystem intake.** Adopt MLX's affine triple as the serving layout: uint32 packed codes, one float scale and one float bias per group, group 32 or 64, output-major. It is the only format every kernel family in MLX is written against, and AWQ, GPTQ, GGUF Q4_K/Q5_K and NVFP4/MXFP4 all map onto it value-exactly (S313, S373, S317). Keep safetensors as the interchange container, and do not invent a proprietary one: TensorFold proves a per-start host repack into a private tile layout is compatible with leading single-stream results, so the repack belongs in the loader, not in a new file format (S334, S331).

[R/Supported/N] **Repack at load, requantize only where algebra forbids it.** AWQ needs a transpose plus zero-to-bias; GPTQ needs a transpose plus the v1 `zeros += 1` fix; GGUF Q4_K/Q5_K map through `scale = d*sc`, `bias = -dmin*m`; NVFP4/MXFP4 need a nibble-plane reorder and the global scale stored explicitly; FP8 must be dequantized or kept only as mxfp8; Q6_K/Q3_K/Q2_K need requantization because their sub-groups are 16 wide (S373, S349). Record in the artifact which path produced it — "reordered" and "requantised" must not look alike (S373).

[R/Supported/N] **Validate the contract, not just the file.** Parse the header with a 100 MB cap, offsets inside the data section, and `prod(shape) * dtype_bytes == end - begin`, and reject rather than clamp (S301, S302). Pin bits, group size, scale dtype, mode, nibble order and the presence of companion scales from `config.json`; the group-128-as-64 incident is the failure this prevents (S381, S301).

[R/Supported/N] **Write the prefill GEMM first, in int8 on packed 4-bit weights.** It is the only double-digit lever proven on the target chip, it needs no weight copy, and it returns KV memory. Model it on `oq_a8_nax`: decode codes into int8 fragments, quantize activations per row per 64-group, run the int8 tensor op, and fold the group zero-point into a per-group activation sum (S341, S361). Do not spend prefill time on walk order or attention tiling before the GEMM reaches 85-90% of the measured int8 rate (S362).

[R/Supported/N] **One mixed step, admitted by bytes.** Copy inferd's shape: a decode row for every admitted sequence plus prefill chunks for newly admitted ones under one token budget, admission by KV blocks needed plus a generation reserve, preemption back to a snapshot-carrying prefix cache, and a verify block that narrows as concurrency rises (S367, S372). Do not cap lanes in a compile-time ABI; Splash's four is the single clearest cause of its plateau (S368).

[R/Supported/N] **Write a paged, ragged attention kernel, and keep MLX out of that path.** MLX has no block table and no `cu_seqlens`; every engine that needed paging wrote its own kernel, and vLLM Metal shows the portable split: scheduler blocks stay coarse and the kernel page is 16 tokens, translated by zero-copy reshape and an expanded block table (S370, S321).

[R/Supported/N] **Two kernel families with a per-chip table.** One vector family for decode, one tiled family for prefill, each with a NAX variant and a simdgroup fallback, and thresholds measured per chip: MLX's own crossover is 33/25/13 rows on generation-17 non-ultra parts and 32/18/12 on ultra parts, and it disables the MMA mat-vec kernel on ultra silicon entirely (S355). Attention layouts must be admitted by a measured per-core table, because a 12.5% gain at 10 cores became a 36% regression at 20 (S363).

[R/Supported/N] **Treat the Neural Engine as an any-Mac feature with a 5% gate.** Channel-split the dense FFN, run W8A8 with rotated activations, calibrate the unit count per Mac and keep a breaker; it is worth +29% on an M6 and nothing on an M5-class GPU (S330, S361).

[R/Supported/N] **Publish a benchmark that a rival can reproduce.** Separate prefill and decode rates with real token counts, a 1k/8k/32k/128k grid with per-trial nonces, at least five trials with median and spread, the checkpoint revision and quant scheme, the engine commit and flags, chip/GPU/RAM/macOS/power state, concurrency as completion over wall with the overlap fraction, cold and cached TTFT separately, raw rows, and a label for author-run versus third-party (S385, S387).

[R/Supported/N] **Defer disaggregation and multi-node TP.** Interleaved prefill and decode on one node is worth 3.2-3.5x at 8-32 agents; disaggregation pays only when a model does not fit or a CUDA prefill node is available, and every multi-Mac MLX engine inherits MLX's lack of paged attention (S367, S392, S391).

### 10. A format decision table for the implementation

| Question              | Answer                                                                         | Evidence   |
| --------------------- | ------------------------------------------------------------------------------ | ---------- |
| Container             | safetensors, validated strictly                                                | S301, S302 |
| Runtime weight layout | MLX affine, uint32 packed, scale+bias per group, output-major                  | S313, S355 |
| Group size            | 64 for dense, 32 where a checkpoints ships it; reject a mismatch by name       | S313, S381 |
| Scale/bias dtype      | the model dtype (fp16/bf16); fp32 legal but not free                           | S313, S332 |
| AWQ intake            | accept, transpose + `bias = -z*s`, lossless                                    | S307, S373 |
| GPTQ intake           | accept only with `g_idx` handled and v1 zeros fixed, else refuse               | S373, S319 |
| GGUF intake           | repack Q4_K/Q5_K; requantize or raw-block Q6_K and below                       | S373, S349 |
| FP8 intake            | dequantize at load, or keep only as mxfp8; never silently to 4-bit             | S307, S373 |
| NVFP4/MXFP4 intake    | nibble-plane reorder plus explicit global scale                                | S310, S373 |
| Unsafe defaults       | inferring packings from tensor shapes                                          | S381       |
| Metadata              | `config.json`-style scheme descriptor plus a packing field; not `__metadata__` | S301, S303 |
| What not to build     | K-quant kernels, AWQ/GPTQ runtime kernels, a proprietary container             | S373, S349 |

## Where sources disagree

| Claim                                      | Position A                                                                                            | Position B                                                                                                                                     | How far it resolves                                                                                     |
| ------------------------------------------ | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Macs are slow at prefill                   | Earlier Mac comparisons report 44-50 s for a 32k prompt (S387, summarizing earlier cross-engine runs) | Native engines now measure 2,650 tok/s at 16k and 1,171-1,699 at 32k on the same class of machine (S361, S331)                                 | Resolves by engine generation: the ceiling moved with int8 kernels and batching, not with hardware      |
| Which engine is fastest                    | mlx-serve leads single-stream at 8k-32k, Splash from 64k and at every prefill length (S387)           | TensorFold reports the fastest single stream in other contexts; oMLX reports the fastest prefill at 16k (S331, S338)                           | Unresolved: no controlled multi-engine campaign with fixed weights exists                               |
| Whether safetensors is enough              | vLLM and hyperflare both store weights in safetensors (S308, S305)                                    | The same files need scheme-specific unpacking, and a wrong group size loads cleanly and computes garbage (S381)                                | Resolves as a distinction: the container is enough for transport, not for arithmetic                    |
| Whether MLX affine is the right target     | Every MLX kernel is written against it and all major formats map onto it losslessly (S313, S373)      | TensorFold serves MLX affine but trails mlx-lm at 8k-32k, and Splash repacks it into its own plane image rather than serving it (S331, S326)   | Partly unresolved: the layout is compatible, but whether it is the *fastest* Metal layout is unmeasured |
| Whether the Neural Engine pays             | +29% on M6, +73% on an M4 Pro at 8k (S361, S330)                                                      | +3% on an M5 Pro, nothing on an M5 Max, 3.8% calibrated on the Ultra (S330, S361)                                                              | Resolves per chip: an M4/M6 lever, not an M5 lever                                                      |
| Whether quantized KV is safe with batching | 8-bit KV measured at most ~0.0002 nats KL and +16-19% throughput at 32k (S379, S381)                  | OdyssAI-X documents silent corruption when quantized KV meets continuous batching; vllm-metal refuses non-model KV dtype entirely (S393, S321) | Unresolved and engine-specific; a correctness gate, not a tuning knob                                   |

[I/Supported/N] The sharpest disagreement is whether the affine layout is the *fastest* choice on M5 tensor units. The compatibility case is settled; the performance case is not, because no source measures an AWQ or GGUF layout against MLX affine in the same engine on the same shape, and the one engine that avoided conversion (vllm-metal) still needed two kernel paths (S373, S319). [I/Preliminary/P] The test is cheap and should be run before locking the format: one 4-bit tensor, two packings, one matmul kernel, M of 1, 8, 64, 512 and 2,048.

## Acknowledged limitations

[I/Preliminary/P] Three limits are not fixed here. First, nothing was executed: no engine was built, no checkpoint converted, and no kernel timed on this machine, so every recommendation is an inference from read code and other people's measurements (S343, S361). Second, TensorFold is the weakest slice: its cards came from documentation and kernel sources after a first attempt crashed, and its numbers are self-reported through a comparison harness rather than a cold client run (S331). Third, the benchmark record is fragmented — one community archive, one engine author's lab notebook, one academic study, and one single-model contest — so cross-engine rankings are not established (S385, S387, S388, S389).

[I/Preliminary/P] Two seams were read more thinly than the rest. GPTQ's `g_idx` and `desc_act` layout is documented in vLLM but not verified in any carded loader, and vllm-metal refuses the format outright, so the GPTQ intake rule in the decision table is the least certain row (S373, S319). The ANE split's private `AppleNeuralEngine` client was read for mechanism but not for legality or App Store policy (S330).

## Confidence and evidence gaps

- **Not assessed** — no engine was run, so the int8 prefill claim, the 64-agent curve and the format-repack cost are all second-hand (S361, S367).
- **Blocked** — Apple's tensor-op throughput for FP4/FP8 on M5 is unpublished; the 3,300-3,700 tok/s ceiling assumes int8 and would move if a cheaper tensor dtype is exposed (S361).
- **Not studied** — no same-engine A/B of MLX affine versus AWQ or GGUF packing exists; the format recommendation rests on compatibility, not measured speed (S373).
- **Not studied** — the conversion cost per gigabyte and whether repacked artifacts are cached across runs (S373).
- **Single-source** — TensorFold's rates come from its own recipe page with a stated harness, not an independent run (S331).
- **Single-source** — the vllm-metal prefill gains are operator-level measurements on three M5 variants with no 80-core host (S320).
- **Contested** — the mlx.fast leaderboard figures differ between the organisers' page and inferd's snapshot, and the page names no kernel or repository (S389).
- **Not assessed** — quantized-KV plus continuous batching: one source reports silent corruption, another reports 8-bit KV as near-lossless, and neither tests the combination on the target model (S395, S381).

## What would change my mind

1. [I/Preliminary/P] A same-engine measurement showing a GGUF or AWQ block layout beating MLX affine by more than 10% on M5 tensor units would move the recommendation from "one affine layout" to "two layouts, one per phase".
2. [I/Preliminary/P] A measured FP4 or FP8 tensor rate on M5 above twice the int8 rate would raise the prefill ceiling and make MXFP4/NVFP4 the primary format rather than a repack target.
3. [I/Preliminary/P] Evidence that MLX can take a block table in its fast-attention signature would remove the main reason to write a custom attention kernel, and change the engine's layering.
4. [I/Preliminary/P] A controlled multi-engine benchmark at fixed weights and 32k+ context could overturn the "no engine is fastest" conclusion and redirect effort to copying a specific design.
5. [I/Preliminary/P] A superalloy prototype showing repack at load costs more than a few seconds per model would push toward caching prepared artifacts, changing the packaging story.

## Method appendix

- **Tier and effort:** deep; sixteen parallel readers across eight pinned repositories and five external source families; lead synthesis and adversarial pass. Prior corpora: `research/hyperflare-inference/`, `research/superalloy-metal-backend/`.
- **Engines and corpora:** `gh` for repository discovery; `git` for pinned clones; `rg`, `find`, `sed`, `wc` for source reading; WebFetch for the safetensors specification, vLLM quantization documentation, HF docs, MLX docs, the vLLM Metal blog, SiliconBench, and engine homepages. Nothing was built or executed.
- **Queries:** see `SEARCHLOG.md` — 34 logged queries, 92 source cards, 225 claims, 20 preliminary.
- **Reading:** 24 sources at `full_text`, 68 at `sections`; 51 tier-1, 33 tier-2, 8 tier-3. Every included source was opened in this session and pinned to a commit or URL.
- **Measured here:** none. This report contains no first-hand benchmark; every number is attributed to the source that reported it, with machine and method where the source states them.
- **Citation verification:** `verification.json` — among included rows: 2 verified, 89 existence-only, 1 skipped, 0 mismatch, 0 failed. Repository rows are raw URLs pinned to a commit; the skipped row is Apple's Core AI documentation, which returns 403 to the verifier and was opened through WebFetch.
- **Known limits of the search:** one engine's slice is documentation-only; no independent replication of any engine's M5 Ultra numbers was found; and the public benchmark archive is community-contributed without hardware attestation.

## Source register

| id   | Reference                                                       | Read scope | Verification   |
| ---- | --------------------------------------------------------------- | ---------- | -------------- |
| S301 | safetensors README / format specification                       | full_text  | existence-only |
| S302 | safetensors `src/tensor.rs` and JSON schema                     | full_text  | existence-only |
| S303 | Hugging Face Transformers quantization and AWQ docs             | full_text  | existence-only |
| S304 | MLX safetensors writer and `mx.quantize` contract               | sections   | existence-only |
| S305 | hyperflare package-format design, quantization, checkpoint      | sections   | existence-only |
| S306 | safetensors consumers in TensorFold, oMLX, vllm-metal, inferd   | sections   | existence-only |
| S307 | vllm-metal quantization and AWQ loader                          | full_text  | existence-only |
| S308 | vLLM quantization documentation                                 | sections   | existence-only |
| S309 | hyperflare `quantization.py`                                    | full_text  | existence-only |
| S310 | hyperflare `qwen38_quant.py` NVFP4/MXFP8 decoder                | full_text  | existence-only |
| S311 | hyperflare TP layout and package format                         | sections   | existence-only |
| S312 | MLX `QuantizationMode` and `fp_quantized.h`                     | full_text  | existence-only |
| S313 | MLX `quantized.h` / `quantized.metal`                           | full_text  | existence-only |
| S314 | MLX `quantized_nax.h`, `nax.h`, device gate                     | sections   | existence-only |
| S315 | MLX `fp_quantized.h`, `fp4.h`, `fp8.h`                          | full_text  | existence-only |
| S316 | MLX `ops.cpp` quantize contract                                 | sections   | existence-only |
| S317 | MLX `gguf_quants.cpp` GGUF intake                               | full_text  | existence-only |
| S318 | mlx-lm `convert.py` and `utils.quantize_model`                  | sections   | existence-only |
| S319 | vllm-metal supported models and GGUF docs                       | full_text  | existence-only |
| S320 | vllm-metal `docs/gqa-prefill.md`                                | full_text  | existence-only |
| S321 | vllm-metal `platform.py`, synthetic backend                     | full_text  | existence-only |
| S322 | vllm-metal AWQ config and loader                                | full_text  | existence-only |
| S323 | vLLM Metal v0.28.0 blog                                         | full_text  | existence-only |
| S325 | Splash README and docs                                          | full_text  | existence-only |
| S326 | Splash `QuantFormat.h`, `ExecutionGeometry.h`                   | full_text  | existence-only |
| S327 | Splash scheduler and bootstrap                                  | sections   | existence-only |
| S328 | Splash `docs/models.md`                                         | full_text  | existence-only |
| S329 | Splash `docs/performance.md`                                    | full_text  | existence-only |
| S330 | Splash `docs/internals.md`                                      | sections   | existence-only |
| S331 | TensorFold `docs/recipes/qwen3.8-27b.md`                        | full_text  | existence-only |
| S332 | TensorFold `docs/quantization.md`                               | full_text  | existence-only |
| S333 | TensorFold Metal affine matmul kernels                          | sections   | existence-only |
| S334 | TensorFold Metal checkpoint loader                              | sections   | existence-only |
| S335 | TensorFold prefill kernels (Metal and CUDA)                     | sections   | existence-only |
| S336 | TensorFold `docs/recipes/exl3.md`                               | sections   | existence-only |
| S337 | oMLX scheduler                                                  | sections   | existence-only |
| S338 | oMLX quantization docs and formats                              | sections   | existence-only |
| S339 | oMLX prefill and packed prefill                                 | sections   | existence-only |
| S340 | oMLX paged cache and SSD tier                                   | sections   | existence-only |
| S341 | oMLX `oq_a8_nax.metal`                                          | full_text  | existence-only |
| S342 | oMLX benchmark results                                          | sections   | existence-only |
| S343 | MLX-Serve README, AGENTS, benchmarks                            | full_text  | existence-only |
| S344 | MLX-Serve quant layouts                                         | sections   | existence-only |
| S345 | MLX-Serve batching and scheduler                                | sections   | existence-only |
| S346 | MLX-Serve prefill chunking                                      | sections   | existence-only |
| S347 | MLX-Serve Metal kernels                                         | sections   | existence-only |
| S348 | MLX-Serve benchmark table                                       | sections   | existence-only |
| S349 | llama.cpp ggml common blocks and quant sources                  | sections   | existence-only |
| S350 | llama.cpp Metal dispatch                                        | sections   | existence-only |
| S351 | llama.cpp Metal device and tensor path                          | sections   | existence-only |
| S352 | llama.cpp flash attention and KV cache                          | sections   | existence-only |
| S353 | llama.cpp server batching                                       | sections   | existence-only |
| S354 | llama.cpp M2 Ultra benchmark record                             | full_text  | existence-only |
| S355 | MLX `quantized.cpp`, `quantized.h` dispatch and dequant         | full_text  | existence-only |
| S356 | MLX `quantized_nax` staged loader                               | full_text  | existence-only |
| S357 | MLX `nax.h` and `matmul2d` descriptor                           | full_text  | existence-only |
| S358 | MLX FP4/FP8 quantized kernels                                   | full_text  | existence-only |
| S359 | MLX steel attention and fast SDPA                               | full_text  | existence-only |
| S361 | inferd RESULTS: PF8/QA8, ANE sweep, chunk width, hardware rates | sections   | existence-only |
| S362 | inferd `docs/research/mlxfast-1780.md`                          | full_text  | existence-only |
| S363 | vllm-metal grouped NAX prefill measurements                     | full_text  | existence-only |
| S364 | Splash internals: ANE split and prefill tiles                   | sections   | existence-only |
| S365 | TensorFold optimization ledger                                  | sections   | existence-only |
| S367 | inferd scheduler and RESULTS                                    | sections   | existence-only |
| S368 | Splash scheduler and batch ABI                                  | sections   | existence-only |
| S369 | MLX-Serve batching verdict                                      | sections   | existence-only |
| S370 | MLX core fast attention signature                               | full_text  | existence-only |
| S371 | vllm-metal scheduler seam                                       | sections   | existence-only |
| S372 | TensorFold concurrency                                          | sections   | existence-only |
| S373 | llama.cpp and mlx-lm conversion paths                           | full_text  | existence-only |
| S374 | GGUF block formats and `llama-quantize`                         | sections   | existence-only |
| S375 | MLX `mx.quantize` specification                                 | full_text  | existence-only |
| S376 | mlx-lm `utils.py` and `convert.py`                              | sections   | existence-only |
| S377 | vllm-metal GGUF and AWQ loaders                                 | sections   | existence-only |
| S378 | TensorFold quantization doc                                     | full_text  | existence-only |
| S379 | inferd quantization and KV experiment tables                    | sections   | existence-only |
| S380 | inferd `a8_quality.py`                                          | full_text  | existence-only |
| S381 | inferd RESULTS: KV KL, task scores, group-size defect           | sections   | existence-only |
| S382 | inferd TESTING reference-logit gates                            | sections   | existence-only |
| S383 | llama.cpp `quantize.cpp`                                        | sections   | existence-only |
| S384 | SiliconBench (arXiv 2609.19169)                                 | sections   | existence-only |
| S385 | mlx-chronos methodology                                         | full_text  | existence-only |
| S386 | mlx-chronos sealed results archive                              | full_text  | existence-only |
| S387 | inferd cross-engine tables                                      | sections   | existence-only |
| S388 | SiliconBench evaluation                                         | sections   | existence-only |
| S389 | mlx.fast leaderboard                                            | full_text  | existence-only |
| S391 | exo placement, transport, disaggregation                        | sections   | existence-only |
| S392 | pd-bridge repository and results                                | full_text  | existence-only |
| S393 | OdyssAI-X                                                       | full_text  | existence-only |
| S394 | MLC-LLM microserving docs                                       | sections   | existence-only |
| S395 | Apple Core AI documentation                                     | sections   | existence-only |
| S396 | inferd oMLX comparison results                                  | full_text  | existence-only |
