> **2026-12-14 Sync:** This corpus is a pinned Nov 8 snapshot (`d2b5c5f3`). For Dec 2026 Hyperflare updates (`#470`–`#979`), macOS 27.2.1 Metal 4 SDK findings, and the current metallurgy architecture (`forge`/`smelt`/`ingot`/`quench`/`grain`/`temper`), see [`../SYNC-2026-12.md`](../SYNC-2026-12.md) and [`../../PLAN.md`](../../PLAN.md).
> **Phase 2 (M5 Ultra 256 GB, kernel backend, inferd, multi-Mac TP):** see `../superalloy-metal-backend/report.md`.

# hyperflare-inference research

Deep read of `NVIDIA/hyperflare-inference` at commit
`d2b5c5f3de72265d144afd8c94240e114eb5e40d` (2026-11-08), aimed at building
**superalloy**, a Metal/Apple-Silicon engine with the same architecture.

Read `report.md` first. It is the deliverable: 10,000 words, 248 labelled
claims, 103 source cards, and a porting decision table. `adversarial.md` records
the review and the claims the review declined to judge.

## The short version

- Hyperflare is two programs. **Ignition** (Python) turns a checkpoint into a
  signed `.safetensors` package of captured CUDA graphs. **Helios** (Rust) serves
  that package with no Python: requests, frontend, paged KV cache, prefix
  checkpoints, scheduling, graph replay, streaming.
- The transferable ideas are the **prepared contract** (value sources, state
  views, graph catalog, capacities), the **complete continuation row** (recurrent
  and convolution state beside partial KV pages), the **checkpoint cache** (one
  immutable page chain plus one state row per endpoint), and the **useful-work
  scheduler** (expected value per graph duration, with prices for age and
  fairness).
- The one hard break for Metal is execution. There is no CUDA-graph equivalent:
  replace "ship a graph body and launch it" with "ship pipeline variants and
  encode reusable command buffers or indirect command buffers," keeping the
  shape catalog and replay invariants.
- The target M5 Pro has 307 GB/s peak and 303 GB/s measured read bandwidth, a
  ~51.8 GiB recommended working set, and 64 GB unified memory. Decode is
  bandwidth-bound: about 303 divided by the bytes read per token.
- Every CUDA-specific mechanism is identified: NVFP4/MXFP8 scale swizzles, TMA,
  CTA clusters, split-K tactics, fixed-address VMM, RDMA/RoCE, and the CUDA graph
  executable. The report's table says port, adapt, replace, or drop for each.

## Files

| File | What it is |
|---|---|
| `QUESTION.md` | Scope, inclusion criteria, tier, falsifier |
| `report.md` | The synthesis and the superalloy blueprint |
| `adversarial.md` | Adversarial review, verdict, declined-to-judge list |
| `claims.jsonl` | 248 claim rows with type, status, evidence, sources, quote |
| `sources.jsonl` | 103 source rows with path/URL, read scope, cohort |
| `sources/S*.md` | One card per source, pinned to the commit or URL |
| `fragments/` | The 16 per-seam findings files and claim fragments |
| `SEARCHLOG.md` | Every query, engine, inclusion decision |
| `verification.json` | Citation verification output |
| `CONVENTIONS.md` | The protocol the 16 readers followed |

## Verify the paperwork

```sh
python3 ~/.agents/skills/research/scripts/check_claims.py . --strict
python3 ~/.agents/skills/research/scripts/verify_citations.py . --mailto you@example.com
```

The first must exit 0 with no findings. The second exits 0 here with 1 verified,
94 existence-only, 8 skipped (Apple 403 to the verifier's user agent), and no
mismatch or failure.

## What this corpus does not answer

- Whether hyperflare's NVIDIA performance claims hold; no NVIDIA hardware was run.
- The numerical contract inside FlashInfer/b12x; it is outside the repository.
- Whether Metal 4's macOS 27 tensor formats are available on the current 26.6
  target; the SDK headers were not available.
- Whether a Rust + Objective-C shim binds the Metal 4 tensor and ML APIs cleanly;
  no prototype was built.
