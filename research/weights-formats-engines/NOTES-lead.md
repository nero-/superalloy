# Lead notes — phase 3

Working notes, not evidence. Question framing to keep the synthesis honest.

## The user's question, decomposed

1. "Why MLX quant — can't we just use safetensors?"
   - safetensors is a **container**: header + tensor bytes. It carries no
     quantization semantics.
   - vLLM does use safetensors, but the *scheme* is AWQ/GPTQ/FP8/compressed-
     tensors, described in `config.json`/`quantization_config`, and consumed by
     CUDA kernels (Marlin, cutlass, triton).
   - Flare uses safetensors as a **payload container for device bytes** (cubins,
     NVFP4 with CSF scales), not as a portable weight format.
   - So "use safetensors" is already true everywhere; the real question is
     *which numeric encoding + packing can a Metal kernel read at speed*.

2. "Would standard formats work on Metal?"
   - Hypotheses to test with evidence:
     a. Yes at the container level; no at the layout level without a repack.
     b. Apple tensor ops now take 4/8-bit float + E8M0 block scales (macOS 27),
        which is MXFP4/MXFP8-shaped, not AWQ/GPTQ group-64 affine-shaped.
     c. MLX affine exists because pre-M5 Apple GPUs had no block-scaled tensor
        op, so the fastest path was dequantize-to-16-bit then matmul2d.
     d. Decode is bandwidth-bound, so any 4-bit packing works if the kernel
        reads it; prefill is compute-bound, so the dtype the tensor op sees
        decides the ceiling.

3. "Someone made concurrency work; can we make prefill work?"
   - Concurrency = scheduler + paged KV + admission + prefix cache (host logic).
   - Prefill = GEMM dtype + tile + attention kernel + batch size (device work).

## Engines in scope

| engine | language | quant | batching | notes |
|---|---|---|---|---|
| inferd | C++/ObjC++ | MLX affine + W4A8/QA8 | continuous, no lane cap | baseline from phase 2 |
| Splash | ? | ? (pruned?) | limited | ANE split, agent focus |
| TensorFold | Zig | ? | arrival-order | single-stream leader |
| oMLX | Python | MLX | continuous + tiered KV | oq_a8_nax origin |
| mlx-serve | Zig/Swift | ? | ? | no-Python |
| vLLM Metal | Python + MLX | ? | vLLM scheduler | proves vLLM-on-Mac |
| llama.cpp | C/C++ | GGUF K-quants | slots | mainstream path |
| MLX | C++/Metal | affine + fp4/fp8 | none (lib) | kernel substrate |

## Format map to fill

| format | container | packing | scales | zeros/bias | Metal kernel today |
|---|---|---|---|---|---|
| MLX affine 4/8 | safetensors | uint32 nibbles/bytes | bf16 per group | bias bf16 per group | MLX quantized_* |
| AWQ int4 | safetensors | int32 packed | fp16 per group | zero-points | none native |
| GPTQ int4 | safetensors | int32 packed + g_idx | fp16 | zero-points | none native |
| FP8 W8A8 | safetensors | e4m3 | fp32 per block | none | MLX fp8? |
| MXFP4/MXFP8 | safetensors | e2m1/e4m3 | e8m0 per 32 | none | Apple tensor plane |
| NVFP4 | safetensors | e2m1 | e4m3 per 16 + fp32 global | none | Apple fp4? |
| GGUF Q4_K etc | GGUF | super-blocks | fp16 sub-scales | min | llama.cpp Metal |

## Synthesis outline

1. Answer: container vs encoding; what runs today; what is fast.
2. Safetensors: what it is, what it does not define.
3. The three quant families and their Metal paths.
4. Why MLX affine exists and what it costs.
5. The engine landscape, mechanism by mechanism.
6. Concurrency: what the winners share.
7. Prefill: ranked levers with numbers.
8. Recommendation: format contract + conversion rules + kernel order.
9. Disagreements, gaps, what would change the answer.
