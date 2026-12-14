> **2026-12-14 Sync:** This corpus is a pinned Nov 10 snapshot. Its claims that NVFP4/MXFP4 map losslessly onto MLX affine and that 4-bit operands do not reach `matmul2d` were refuted in [`../metal-kernel-review/VERDICT.md`](../metal-kernel-review/VERDICT.md) and superseded by verified macOS 27.2.1 Metal 4 SDK headers (`UE8M0` multi-plane MXFP4/MXFP8 + native `FP4`/`FP8`/`INT4` `matmul2d`). Read [`../SYNC-2026-12.md`](../SYNC-2026-12.md) and [`../../PLAN.md`](../../PLAN.md) for the current quantization contract.

# Weights, formats, and the Mac engine landscape

Phase 3 of the superalloy research: why every Mac engine uses its own quant
format, whether safetensors is enough, how the other engines work, and what
actually makes prefill and concurrency fast on Apple silicon.

Read `report.md` first: 92 source cards, 225 labelled claims, a format decision
table, a per-engine comparison, and a ranked prefill lever list. `adversarial.md`
records the review; `DEADENDS.md` records what could not be found or run.

## The three answers

**1. safetensors is a container, not a quantization scheme.** It defines a
header of dtypes, shapes and byte offsets and one contiguous buffer — no group
size, no scale dtype, no bit order, no kernel layout. vLLM does use it, but the
numbers live in AWQ/GPTQ/FP8/ModelOpt tensors whose unpacking is CUDA-specific.
Hyperflare uses it as a payload box for its own records. Every engine here reads
safetensors; the question was never the container.

**2. MLX quant exists because Apple GPUs had no block-scaled tensor op.** Affine
group-64 `w = scale*q + bias` is the cheapest thing to dequantize into an fp16
threadgroup tile before `matmul2d`, and every MLX kernel is written against it.
Even today no MLX kernel feeds 4- or 8-bit operands to the tensor unit. AWQ,
GPTQ, GGUF Q4_K/Q5_K and NVFP4/MXFP4 all map onto affine value-exactly — a
per-group zero point becomes a float bias — so the right move is ecosystem intake
plus a load-time repack, not a proprietary format.

**3. Concurrency was solved by scheduling; prefill is being solved by dtype.**
The engine that scales does one mixed step (a decode row per sequence plus
prefill chunks under a token budget), admits by KV bytes, and preempts back to a
prefix snapshot. Splash caps decode at four lanes in a compile-time ABI and never
shares a forward, which is why it plateaus near 265-390 tok/s. On the M5 Ultra,
int8 activations on packed 4-bit weights took a 27B from 1,841 to 2,650 tok/s at
16k; the plausible ceiling is 3,300-3,700 tok/s.

## Engines covered

Splash · TensorFold · oMLX · MLX-Serve · vLLM Metal · llama.cpp · Exo ·
OdyssAI-X · pd-bridge · MLC · Core AI · inferd (baseline from phase 2).

## Files

| File | What it is |
|---|---|
| `QUESTION.md` | Scope, criteria, tier, falsifier |
| `report.md` | The synthesis, decision table and blueprint deltas |
| `adversarial.md` | Review verdict, findings, declined-to-judge list |
| `claims.jsonl` | 225 claim rows with type, status, evidence, sources, quote |
| `sources.jsonl` | 92 source rows with path/URL, read scope, cohort |
| `sources/S301...S396.md` | One card per source, pinned to a commit or URL |
| `fragments/Q01...Q17` | The sixteen per-seam findings and claim fragments |
| `SEARCHLOG.md` | Every query, engine, inclusion decision |
| `verification.json` | Citation verification output |
| `merge.py`, `fix_*.py` | The merge and lint-repair scripts used to build the ledger |

## Verify the paperwork

```sh
python3 ~/.agents/skills/research/scripts/check_claims.py . --strict
python3 ~/.agents/skills/research/scripts/verify_citations.py . --mailto you@example.com
```

The first exits 0 with no findings. The second exits 0 with 2 verified, 89
existence-only, 1 skipped (Apple Core AI returns 403 to the verifier), 0
mismatch, 0 failed.

## What this corpus does not answer

- Whether the affine layout is the *fastest* Metal layout, as opposed to the most
  compatible one: no same-engine A/B of two packings exists.
- What a load-time repack costs per gigabyte, or whether engines cache it.
- The M5's fp4/fp8 tensor throughput, which would move the prefill ceiling.
- Which Mac engine is fastest overall: no controlled multi-engine benchmark with
  fixed weights and context exists.
