> **2026-12-14 Sync:** This corpus is a pinned Nov 10 snapshot. Several numbers and kernel claims were later corrected in [`../metal-kernel-review/VERDICT.md`](../metal-kernel-review/VERDICT.md), and macOS 27.2.1 SDK findings + Dec 2026 Hyperflare updates are reconciled in [`../SYNC-2026-12.md`](../SYNC-2026-12.md) and [`../../PLAN.md`](../../PLAN.md).
> **Phase 3 (weight formats, MLX quant vs safetensors, engine landscape):** see `../weights-formats-engines/report.md`.

# superalloy metal backend research

Deep read of `Incept5-AI/inferd` at commit
`205b90adeb6228f261d604d8f8556ef056bd259a`, plus the DGX Spark/NVIDIA side of
`NVIDIA/hyperflare-inference`, Apple's M5 Ultra/Metal/MLX material, and the
multi-Mac RDMA path. The question: what backend and kernel design makes
superalloy fast on an M5 Ultra 256 GB, and what still works on any Mac?

Read `report.md` first. It is the deliverable: about 11,000 words, 224 labelled
claims, 93 source cards, a porting blueprint, a TP recommendation, and an
any-Mac fallback matrix. `adversarial.md` records the review; `DEADENDS.md`
records what could not be found or run.

## The short version

- **The Mac prefill/concurrency reputation is a software-stack statement.**
  Inferd on one M5 Ultra measures 2,650 tok/s prefill (27B 4-bit, QA8 int8 on
  packed weights), 191 tok/s single-stream decode with DFlash2, and 894 tok/s
  aggregate at 64 agents (941 at 128). The older MLX/llama.cpp path is the one
  that produces 44-50 s for a 32k prompt.
- **DGX Spark's edge is FP4 tensor throughput plus a mature CUDA library, not
  bandwidth.** GB10 has 1 PFLOP NVFP4 sparse (~500 TFLOPS dense) on 273 GB/s;
  the M5 Ultra has 124 TFLOPS fp16, 223 TOPS int8, and 1,142 GB/s measured.
  The published "2.4-3x prefill" is two Sparks on vLLM against one Mac on
  llama.cpp/MLX, not a controlled single-node comparison.
- **Copy inferd's backend, not hyperflare's CUDA components.** The proven
  pattern is: MLX affine group-64 weights, `qmv` for M<=2, W4A8 int8 for
  3-255 rows, QA8/MLX NAX for prefill, seven attention modes, 8-bit paged KV,
  continuous batching with KV-budget admission, prefix/state snapshots, an SSD
  tier, DFlash2, one command buffer per step split every 16 layers, and a
  residency set over every buffer.
- **Tensor parallelism is not the first scaling mechanism.** Inside one M5
  Ultra, macOS exposes one `MTLDevice` and four dies; TP is threadgroup tiling,
  not a distributed protocol. Across Macs, TB5 RDMA/JACCL gives 1.69x decode at
  two nodes and 2.58x at four on a 27B, but two request-sharded replicas give
  about 2.0x for fleet throughput and do not touch the model. Use TP only for
  models that do not fit one 256 GB node or for a single-stream latency floor.
- **Any Mac means a kernel matrix, not a flag.** NAX requires
  `MTLGPUFamilyApple10` (M5+); M4/M3 fall back to simdgroup kernels; the Neural
  Engine split pays on M6/M4 Pro, not M5; builds are bound to the host macOS;
  and memory is sized from `recommendedMaxWorkingSetSize`, not nominal RAM.

## Files

| File | What it is |
|---|---|
| `QUESTION.md` | Scope, criteria, tier, falsifier |
| `report.md` | The synthesis and the superalloy backend blueprint |
| `adversarial.md` | Review verdict, findings, declined-to-judge list |
| `claims.jsonl` | 224 claim rows with type, status, evidence, sources, quote |
| `sources.jsonl` | 93 source rows with path/URL, read scope, cohort |
| `sources/S201...S296.md` | One card per source, pinned to a commit or URL |
| `fragments/P01...P16` | The sixteen per-seam findings and claim fragments |
| `SEARCHLOG.md` | Every query, engine, inclusion decision |
| `verification.json` | Citation verification output |
| `NOTES-lead.md` | Working notes; not evidence |

## Verify the paperwork

```sh
python3 ~/.agents/skills/research/scripts/check_claims.py . --strict
python3 ~/.agents/skills/research/scripts/verify_citations.py . --mailto you@example.com
```

The first must exit 0 with no findings. The second exits 0 with 3 verified,
83 existence-only, 7 skipped (Apple/leaderboard HTTP 403 to the verifier),
0 mismatch, 0 failed.

## What this corpus does not answer

- Whether inferd's numbers replicate independently; they are author-run.
- Whether one DGX Spark prefills faster than one M5 Ultra on the same model and
  engine; no controlled test exists.
- What the M5 Ultra Neural Engine adds; it was never measured.
- Whether multi-Mac TP beats request sharding at concurrency above one; every
  TP measurement is batch 1.
- Whether a Rust-plus-C-ABI runtime matches C++/ObjC++ on the hot path; no
  prototype was built.
