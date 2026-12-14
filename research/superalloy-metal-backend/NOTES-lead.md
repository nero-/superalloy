# Lead notes — phase 2

Not a deliverable. Working notes for synthesis.

## Target

- Mac Studio M5 Ultra 256 GB: 36-core CPU (10 super + 20 performance), 80-core GPU,
  32-core Neural Engine, 1.2 TB/s unified memory. 256 GB requires the 36/80 config.
- A single M5 Ultra fuses two M5 Max dies; macOS presents it as one GPU (confirm).
- Multi-Mac TP: RDMA over Thunderbolt 5, macOS 26.2+, MLX JACCL, fully connected
  mesh, `rdma_ctl enable` in recovery. 2–4 nodes measured; 5-node cluster has
  kernel panics and command-buffer timeouts.
- Working-set budget measured by inferd: 224 GiB (M5 Ultra 256 GB); inferd peaks
  at 198.1 GiB wired with a 140 GiB KV pool.

## Inferd numbers

- M5 Ultra ceilings: 1,135–1,142 GB/s streaming read; 124 TFLOPS fp16 4096³;
  223 TOPS int8; decode-shaped GEMM ~760 GB/s (67% peak).
- 27B 4-bit + DFlash2, single stream: 191 tok/s decode at 8k; prefill 1,455
  tok/s at 8k, 1,730 at 16k; QA8 int8 prefill 2,650 tok/s at 16k.
- 64 agents x 16k: 893.9 tok/s (0.4.1, 3 trials); 128 agents: ~941 tok/s,
  292–294 W; 160 agents up to 1,656 tok/s when fitted.
- 8-bit KV: +16–19% at 32k, 2x tokens/GiB.
- Host: 1,377 dispatches per speculative cycle at 3–4 µs; 0.5 ms host per step
  vs MLX 8.6 ms; CB_SPLIT 16 layers.
- Splash total flattens at 265–390 tok/s from 8 agents; inferd keeps rising.
- Per-chip: M4/M3 have no neural accelerators; NAX kernels wrong on M4; ANE split
  pays on M6 (+29%) and M4 Pro (+91%), not M5.

## DGX Spark

- 6,144 CUDA cores, 20-core Arm, 128 GB LPDDR5x, 273 GB/s, 1 PFLOP FP4 sparse,
  1,000 TOPS, 140 W SoC, ConnectX-7.
- Benchmarks: GPT-OSS 20B 2,053 prefill / 49.7 decode; Llama 8B FP8 7,991 / 20.5;
  Llama 70B FP8 803 / 2.7; GPT-OSS 120B 60.6 decode empty, 40.5 at 32k.
- Controlled comparisons are scarce. Direct Mac-vs-Spark pieces:
  Mac 27B 46.3 tok/s vs Spark 11.8 single stream; dual Spark 32k prefill 17 s vs
  Mac 44–50 s; Mac cached 16k 21 s vs Spark 8.3 s; Mac peaks ~66 tok/s at 4 users,
  dual Spark keeps rising. Different engines/quantization; directional only.

## Hypothesis to test

- The Mac prefill/concurrency reputation is mostly a software-stack statement:
  M1–M4 lack neural accelerators; MLX/llama.cpp do not batch like inferd.
  M5 Ultra + NAX + int8 + continuous batching reaches 2,650 tok/s prefill and
  894 tok/s at 64 agents, which is not slow.
- Remaining Spark advantages: FP4 tensor throughput (~4x dense FP16), mature
  FlashInfer/b12x kernels, CUDA graph replay, NVFP4; prefill-heavy multi-user.
- Remaining Mac advantages: 1.2 TB/s bandwidth (decode), 256 GB one-box capacity,
  unified memory, cheaper concurrency, ANE on small chips.

## Outline

1. Answer and scope.
2. What DGX Spark actually does well: hardware, library, runtime.
3. What makes an M5 Ultra fast: measured ceilings and inferd's kernel stack.
4. Why Mac prefill was slow and what fixed it.
5. Why Mac concurrency was slow and what fixed it.
6. Memory: KV, hybrid state, prefix, SSD.
7. Tensor parallelism: inside an Ultra vs across Macs; MLX/JACCL, limits.
8. Any-Mac fallback matrix.
9. Superalloy backend blueprint: stack, kernels, scheduler, TP, milestones.
10. Disagreements, gaps, what would change the answer.
