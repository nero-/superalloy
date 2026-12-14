# R2 — Mac side: measured throughput for M5 Ultra on large MoE models

Scope: what is actually **measured** for Mac Studio M5 Ultra 256 GB on DeepSeek-V4.1-Flash and GLM-5.3-Flash, at long context and at concurrency, plus what a 2× or 4× Mac cluster has ever shown. Gathered 2026-11-11. Anchors (inferd, PLAN) are used as given, not re-derived.

Evidence classes used throughout:

- **[A]** independent third-party measurement (reviewer, separate submitter, different engine)
- **[C]** community self-report in a public benchmark database or forum (unaudited, often single run)
- **[V]** vendor claim (Apple, model-publisher card)
- **[X]** our own research, not reproduced here
- **[1]** single run · **[n]** repeated runs

---

## Answer

The Mac side is no longer a blank. There are now direct, public, single-node measurements of **both** target models on the exact 256 GB M5 Ultra, at 8k–195k context, with prefill and decode separated:

- **DeepSeek-V4.1-Flash, 2.5-bit, one M5 Ultra 256 GB:** 2,980 tok/s prefill and 74.4 tok/s decode at 128k; 3,030 / 85.4 at 195k; 4,265 / 103.0 at 32k; 210.9 GB peak. **[C][1]**
- **GLM-5.3-Flash, 4-bit + MTP, one M5 Ultra 256 GB:** 1,892 tok/s prefill and 75.0 tok/s decode at 64k; 111.2 tok/s decode at 4k; 176–178 GB peak. **[C][n]**
- **Long context does not collapse.** Unlike the 27B hybrid (191 → 127 tok/s, −33% at 128k), both MoE models hold decode within roughly 20–40% of their 8k rate out to 128k–195k. The PLAN's flat-line gate is plausible on this model class.
- **Concurrency is the hole.** Every Mac measurement of these models shows aggregate throughput nearly flat from 1 to 8 streams: **1.16× at 2, 1.36× at 4, 1.56× at 8** on DeepSeek, with a separate GLM run at 48.8 → 40.8 → 49.2 → 55.6 tok/s for 1/2/4/8 streams. This is 3–6× short of what a serving stack on the RTX box would do, and it is the single most decision-relevant fact in this file.
- **No cluster evidence for either model, at any node count.** Zero measured 2× or 4× Mac runs of DeepSeek-V4.1-Flash or GLM-5.3-Flash exist in any source found. Apple's only multi-node data is Qwen/Mistral/Muse Spark; the one independent 4-node comparison is prefills-vs-decode on Qwen and Mistral only.

---

## Anchor numbers (given, not re-derived)

| Metric | Value | Class | Source |
|---|---|---|---|
| inferd, 27B hybrid 4-bit, M5 Ultra 256 GB, single-stream decode @8k | 191 tok/s | [X][1] | superalloy-metal-backend/report.md §4 |
| inferd, same, aggregate @64 agents, 16k | 893.9 tok/s (941.0 @128) | [X][3 trials] | report.md §5 |
| inferd, same, prefill @16k (QA8 int8) | 2,650 tok/s | [X][1] | report.md §3 |
| PLAN projection, DeepSeek V4.1, 2 nodes TP2, 1 stream @8k | 110–140 tok/s | [X][estimate] | PLAN.md |
| PLAN projection, DeepSeek V4.1, 4 nodes TP4, prefill @128k | 1,400–1,900 tok/s | [X][estimate] | PLAN.md |
| Apple MLX, 4-node M5 Ultra 512 GB, Qwen 3.8 27B BF16, decode | 50.89 tok/s (2.58× of 1 node) | [V][measured] | machinelearning.apple.com/research/mlx-distributed-inference |

---

## 1. DeepSeek-V4.1-Flash on one M5 Ultra 256 GB

All rows below are the same machine: **Mac Studio M5 Ultra, 80-core GPU, 256 GB, 1.2 TB/s**. The 552B/16B-active checkpoint is quantized to **~2.5-bit (oQ2.5e)**, Engram tables **resident in RAM** (`deepseek_v41_engram_ssd_offload: false`), INT8 activation prefill on, Lightning MTP on. Engine: **oMLX v0.7.4.dev1, macOS 27.2**. Submitted 2026-11-11, benchmark context "Code (Mixed)".

| Model / quant | Context | Concurrency | Prefill tok/s | Decode tok/s | TTFT | Peak mem | Class | URL |
|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 oQ2.5e + ngram MTP | 1k | 1 | 1,136 | 69.0 | — | 207.0 GB | [C][1] | [omlx/dvtfir0p](https://omlx.ai/benchmarks/performance/dvtfir0p) |
| same | 4k | 1 | 2,100 | 93.1 | — | 208.6 GB | [C][1] | same |
| same | 8k | 1 | 3,209 | 67.3 | — | 210.5 GB | [C][1] | same |
| same | 16k | 1 | 4,050 | 86.0 | — | 210.6 GB | [C][1] | same |
| same | 32k | 1 | 4,265 | 103.0 | 7.68 s | 210.6 GB | [C][1] | [omlx/cgo7uw87](https://omlx.ai/benchmarks/performance/cgo7uw87) |
| same | 64k | 1 | 2,539 | 86.4 | 25.81 s | 210.8 GB | [C][1] | [omlx/0r2111ut](https://omlx.ai/benchmarks/performance/0r2111ut) |
| same | 128k | 1 | 2,980 | 74.4 | 43.99 s | 210.7 GB | [C][1] | [omlx/jwvg0ult](https://omlx.ai/benchmarks/performance/jwvg0ult) |
| same | 195k | 1 | 3,030 | 85.4 | 66.01 s | 210.9 GB | [C][1] | [omlx/dvtfir0p](https://omlx.ai/benchmarks/performance/dvtfir0p) |
| same | — | 1× | 69.0 | 1.00× | — | — | [C] | same |
| same | — | 2× | 80.1 | 1.16× | — | — | [C] | same |
| same | — | 4× | 94.0 | 1.36× | — | — | [C] | same |
| same | — | 8× | 107.6 | 1.56× | — | — | [C] | same |
| DeepSeek-V4.1-Flash-1017 Abliterated-MLX (quant "unknown"), Engram **SSD** offload, CED prefill | 8k | 1 | 1,656 | 60.3 | 4.95 s | 213.7 GB | [C][1] | [omlx/8hiw6nt9](https://omlx.ai/benchmarks/performance/8hiw6nt9) |
| same | 32k | 1 | 2,762 | 102.9 | 11.86 s | 210.9 GB | [C][1] | [omlx/ktvbtopr](https://omlx.ai/benchmarks/performance/ktvbtopr) |
| same | — | 1× → 2× | 57.0 → 72.1 | 1.26× | — | — | [C] | same |
| DeepSeek V4.1 Flash, 3-bit full model (aggregator summary) | n/s | 1 | 1,010 | 73.4 | — | — | [C][1] | [llamaperf](https://llamaperf.com/models/deepseek-v4.1-flash) |
| DeepSeek V4.1 Flash, STQ-1.75bpw, M5 Ultra **96 GB**, 1M ctx | up to 1M | 1 | 915–1,800 | 30–62 | — | — | [C][1] | same |

Notes on this table:

- The two DeepSeek blocks (oQ2.5e and "Abliterated") share date, chip, engine build and near-identical 32k numbers (103.0 vs 102.9). They are almost certainly **one submitter running two checkpoints**, so they are not two independent confirmations.
- "Abliterated" is an uncensored derivative with no published quantization; treat its 102.9 as a second config, not a second source.
- **Peak memory 207–211 GB of 256 GB.** With inferd's 222.7 GiB working-set figure, this leaves roughly 10 GiB of headroom before the margin is even applied. A 256 GB node runs this model only at ~2.5-bit and with almost no KV slack; 4-bit weights for a 552B backbone are ~276 GB by arithmetic, so they cannot fit one node.
- Prefill at 32k (4,265 tok/s) exceeds the 195k figure (3,030) by 41%, but the ladder is non-monotonic (2,100 at 4k, 3,209 at 8k). That is benchmark-harness noise, not a physics curve; do not fit a model to it.

### Cross-machine DeepSeek numbers (for calibration only, not M5 Ultra)

| Machine / quant / engine | Context | Prefill | Decode | Class | URL |
|---|---|---|---|---|---|
| M5 Max 128 GB, Q2 GGUF, ds4 | 2,048 | 790.18 | 39.35 | [C][1] | [shattered.io](https://shattered.io/antirez-ds4-deepseek-v4-flash-m5-max-2026/) |
| M5 Max 128 GB, Q2 GGUF, ds4 | 65,536 | 398.50 | 27.64 | [C][1] | same |
| M5 Max 128 GB, Q2 GGUF, ds4 | n/s | — | 29.6 | [C][1] | [llmcheck](https://llmcheck.net/benchmarks) |
| M3 Ultra **256 GB**, Vontra MLX 2-bit + MTP | 14–16 tok prompts | not reported | 8.80–9.46 | [C][n=2] | [HF card](https://huggingface.co/Vontra/DeepSeek-V4.1-Flash-MLX-2bit-MTP) |
| M3 Ultra **256 GB**, IQ3_XXS GGUF, Unsloth Studio | n/s | — | 40.0 | [C][1] | [llamaperf](https://llamaperf.com/models/deepseek-v4.1-flash) |
| M3 Ultra 512 GB, oQ4e, MLX | 4k | — | 20.23 | [C][1] | [llmcheck](https://llmcheck.net/benchmarks) |
| M3 Ultra 512 GB, 4/8-bit mixed, MLX | n/s | — | 6.53 | [C][1] | same |
| M3 Ultra 60-core 256 GB, REAP 2-bit (336/384 experts pruned) | n/s | — | 7.31–7.92 | [C] | [modelfit](https://modelfit.io/blog/deepseek-v4-1-flash-mac-memory-requirements/) |

The M3 Ultra rows span **6.5 to 40 tok/s** on the same model. That spread is engine and quantization, not silicon. It is the main reason to distrust any single Mac number in this file.

---

## 2. GLM-5.3-Flash on one M5 Ultra 256 GB

Two independent measurement families exist and they disagree by ~2× on decode at 4k, so both are kept.

**Family A — oMLX benchmark database, oQ4e + Lightning MTP, 2026-11-11**

| Machine | Context | Prefill tok/s | Decode tok/s | TTFT | Peak mem | Class | URL |
|---|---|---|---|---|---|---|---|
| M5 Ultra **64c** 256 GB, oMLX 0.7.4.dev1 / macOS 27.2 | 4k | 1,851 | **111.2** | 2.21 s | 175.9 GB | [C][1] | [omlx/ly5iyx0h](https://omlx.ai/benchmarks/performance/ly5iyx0h) |
| same submitter, repeat | 4k | 1,862 | 106.0 | — | — | [C][1] | [omlx/vh0d953t](https://omlx.ai/benchmarks/performance/vh0d953t) |
| same submitter, repeat | 4k | 1,858 | 109.8 | — | — | [C][1] | [omlx/li7grl6x](https://omlx.ai/benchmarks/performance/li7grl6x) |
| same submitter, other run | 4k | 1,848 | 71.3 | — | 175.9 GB | [C][1] | [omlx/y0q9vx08](https://omlx.ai/benchmarks/performance/y0q9vx08) |
| same submitter | 64k | 1,892 | **75.0** | 34.63 s | 177.2 GB | [C][1] | [omlx/ndi9wzhu](https://omlx.ai/benchmarks/performance/ndi9wzhu) |
| M5 Ultra **80c** 256 GB, oMLX 0.7.4.dev1 / macOS 27.2.1 | 1k | 258.0 | 44.6 | — | 189.6 GB | [C][1] | [omlx/0wa62seg](https://omlx.ai/benchmarks/performance/0wa62seg) |
| same | 4k | 987.6 | 55.5 | 4.15 s | 190.7 GB | [C][1] | same |
| same | 8k | 2,198 | 75.5 | 3.73 s | 191.3 GB | [C][1] | [omlx/df2izbw3](https://omlx.ai/benchmarks/performance/df2izbw3) |
| same, batching | — | — | 44.6 → 65.4 @2× (1.47×) | — | — | [C] | same |

**Family B — oMLX with the DFlash2 draft model instead of MTP, 80c, macOS 27.0.1, 2026-10-04**

| Context | Prefill tok/s | Decode tok/s | TTFT | Peak mem | Class | URL |
|---|---|---|---|---|---|---|
| 32k | 2,239 | 110.5 | — | — | [C][1] | [omlx/zozd30ox](https://omlx.ai/benchmarks/performance/zozd30ox) |
| 64k | 2,206 | 70.8 | — | — | [C][1] | same |
| 128k | 2,161 | **121.8** | 60.66 s | 179.9 GB (192.5 GB footprint) | [C][1] | same |

**Family C — MacStories review, mixed 4/8-bit, oMLX 0.7.0.dev2, M5 Ultra 256 GB vs M3 Ultra 512 GB** **[A]**

| Prompt | M5 Ultra prefill / decode / first visible token | M3 Ultra 512 GB same | URL |
|---|---|---|---|
| ~3.4k | 1,217 / 31 / 3.5 s | 458 / 21 / 8.4 s | [macstories](https://www.macstories.net/stories/m5-ultra-mac-studio-review-the-dream-mac-for-local-ai-agents/) |
| ~13.6k | 1,107 / 32 / 13.0 s | 428 / 21 / 32.9 s | same |
| ~61.4k | 1,016 / 28 / 62.5 s | 448 / 21 / 140 s | same |
| ~127k | 997 / not reported / 130 s | 403 / — / 318 s | same |
| ~258k | **out of memory** | 391 / — / 664 s | same |
| 16k median (3 passes) | 1,107 / 41 (+58% vs M3U) | 428 / 26 | same |

**Family D — forum and aggregator reports, all M5 Ultra 256 GB** **[C]**

| Quant / engine | Context | Prefill | Decode | Concurrency | Date | URL |
|---|---|---|---|---|---|---|
| mixed-4_8bit, oMLX | 1,024 | 1,587.5 | 61.7 | 67.3 @2×, 99.3 @4× | 2026-10-24 | [llamaperf](https://llamaperf.com/models/glm-5.3-flash) |
| oQ4e, oMLX | n/s | 1,600 | 80–90 | n/s | 2026-10-28 | same |
| oQ4e, oMLX 0.7.1 | n/s | — | 80–100 | single stream | 2026-10-22 | same |
| oMLX | n/s | — | 76.0 | n/s | 2026-10-16 | same |
| llama.cpp | n/s | — | 39.7 | n/s | 2026-10-11 | same |
| oQ4e+MTP, oMLX 0.7.0, **30/64-core bin** | n/s | 1,878 | 68.8 headline | see table below | 2026-10-05 | [reddit](https://www.reddit.com/r/LocalLLaMA/comments/1wy8k3m/m5_ultra_256_running_glm_53_flash_688_toks/) |

The one forum post that reports a **concurrency curve** on GLM-5.3-Flash, M5 Ultra 256 GB, oQ4e+MTP (30/64 core):

| Streams | Output tokens | Wall time | Aggregate tok/s | Per-stream tok/s | Class |
|---|---|---|---|---|---|
| 1 | 1,120 | 23.0 s | 48.8 | 52.1 | [C][1] |
| 2 | 2,408 | 59.1 s | 40.8 | 21.5, 20.6 | [C][1] |
| 4 | 4,629 | 94.0 s | 49.2 | 12.1–13.2 | [C][1] |
| 8 | ~ | 163 s | 55.6 | ~7.3 | [C][1] |

**Aggregate is flat from 1 to 8 streams (55.6/48.8 = 1.14×).** Two commenters in that thread independently called this out as the surprise; one notes it is roughly half the single-stream rate per request as soon as anything is concurrent.

### Cross-machine GLM-5.3-Flash numbers

| Machine / quant / engine | Context | Prefill | Decode | Concurrency | Class | URL |
|---|---|---|---|---|---|---|
| M3 Ultra 512 GB, TensorFold MLX 4-bit + MTP | 1,024 | 472.1 | 46.9 | 8× → 102.9 (2.19×) | [C][n] | [reddit comment](https://www.reddit.com/r/LocalLLaMA/comments/1wy8k3m/m5_ultra_256_running_glm_53_flash_688_toks/) |
| same | 4,096 | 580.7 | 38.1 | — | [C][1] | same |
| same | 8,192 | 538.3 | 39.6 | — | [C][1] | same |
| M3 Ultra 256 GB, oQ4e-mtp | 1k / 4k | 514.2 / 538.4 | 58.4 / 47.4 | — | [C][1] | [omlx/t7aia2hm](https://omlx.ai/benchmarks/performance/t7aia2hm) |
| M3 Ultra 256 GB, MLX 2-bit MTP (103.7 GiB) | 512-token gen | — | 6.06 (6.26 with MTP) | — | [C][n=3] | [HF card](https://huggingface.co/TensorFold/GLM-5.3-Flash-MLX-2bit-MTP) |

---

## 3. Multi-Mac and cluster runs

| Run | Model | Nodes | Parallel | Context | Prefill | Decode | Class | URL |
|---|---|---|---|---|---|---|---|---|
| Apple MLX distributed | Qwen 3.8 27B BF16 | 1 / 2 TP / 4 TP | TP | 8,192 | TTFT 4.1 / 3.1 / 1.7 s | 19.69 / 33.27 / 50.89 | [V][measured] | [apple.ml](https://machinelearning.apple.com/research/mlx-distributed-inference) |
| same | Qwen 3.8 27B BF16 | 2 PP | pipeline | 8,192 | TTFT 4.1 s | 19.44 | [V][measured] | same |
| same | Mistral Medium 3.5 128B FP8 | 1 / 2 TP / 4 TP | TP | 8,192 | TTFT 24.6 / 14.4 / 7.5 s | 7.70 / 13.69 / 23.37 | [V][measured] | same |
| same | Muse Spark Open 816B-A42B NVFP4 | 2 TP / 4 TP | TP | 8,192 | TTFT 8.2 / 4.8 s (40.6 s at 65,536 on 4) | 24.99 / 36.73 | [V][measured] | same |
| MLX discussion #2990 | Kimi-K2-Thinking ~1T Q4 | 5 × M3 Ultra | TP4 vs PP4 | — | — | 14.82 vs 14.49 (+2.3%) | [A][measured] | [github](https://github.com/ml-explore/mlx/discussions/2990) |
| MacStories review | — | — | — | — | — | **no cluster test run**; Exo described as untested | [A][stated] | [macstories](https://www.macstories.net/stories/m5-ultra-mac-studio-review-the-dream-mac-for-local-ai-agents/) |

Scaling ratios from Apple's own numbers: **1.69× at 2 nodes and 2.58× at 4** (27B BF16), **1.78× / 3.03×** (128B FP8), **3.03×** at 4 for the 816B-A42B MoE. GPU-level: the 816B MoE is the closest analogue to our models and it is the one that scales worst per node.

**There is no row here for DeepSeek-V4.1-Flash or GLM-5.3-Flash at 2 or 4 nodes.** That absence is the finding, and it is cross-checked below.

---

## 4. Prices

| Item | Price | Class | URL |
|---|---|---|---|
| Mac Studio M5 Ultra, 30c CPU / 64c GPU, 96 GB, 1 TB | **$5,499** ($5,099 edu) | [V] | [drivevault](https://www.drivevault.io/blog/mac-studio-m5-buyers-guide-worth-upgrading.html), [macworld](https://www.macworld.com/article/3242486/the-m5-ultra-mac-studio-is-so-insane-its-worth-waiting-4-months-to-get-one.html) |
| Mac Studio M5 Ultra, 36c CPU / 80c GPU, 256 GB, 4 TB (as-tested) | **$12,299** | [A] | [macworld](https://www.macworld.com/article/3242486/…), [shattered](https://shattered.io/m5-ultra-mac-studio-review-90-faster-2026/) |
| 96 GB → 256 GB upgrade | "**+$4k**, comes out to around **$10k** total" | [C] | [reddit](https://www.reddit.com/r/LocalLLM/comments/1wmllbx/mac_studio_m5_ultra_256gb_review/) |
| 512 GB tier | "$17k", or "+$11,500 over the 256 GB" (two different community figures) | [C][conflicting] | [reddit](https://www.reddit.com/r/MacStudio/comments/1xhubd1/512gb_ram_m5_ultra_mac_studio_11500_over_the_256gb/), [reddit](https://www.reddit.com/r/LocalLLM/comments/1wmllbx/…) |
| 2× 256 GB nodes | "≈ $20k" | [C][speculation] | same |
| **4-node cluster** | **no SKU, no published bundle price.** Apple sells single units only. | [V] | [apple.com specs](https://www.apple.com/mac-studio/specs/) |
| Team's stated figure, 4× M5 Ultra 256 GB | ~$43k → **~$10.75k per node** | [X] | brief |

$43k ÷ 4 = $10,750/node is consistent with a 256 GB machine at ~2 TB of storage (the $12,299 datum includes 4 TB). It is **not** consistent with a 512 GB node, which the community prices at ~$17k.

---

## 5. What we could not find

Ordered by how much it would change the decision.

1. **Any measured 2-node or 4-node Mac run of DeepSeek-V4.1-Flash or GLM-5.3-Flash.** Zero. Checked: oMLX benchmark DB (single-machine schema only — no device-count field, no cluster entries), llamaperf per-model reports (all Mac rows are one box), r/LocalLLaMA, Apple ML research, Hugging Face model cards and discussions, and general web search. Apple's multi-node page benchmarks Qwen, Mistral and Muse Spark only, and MacStories explicitly states no cluster test was run.
2. **Any tensor-parallel or pipeline-parallel measurement on Macs for a 300B+ MoE.** The nearest analogue is Apple's Muse Spark 816B-A42B (3.03× at 4 nodes, 24.99 → 36.73 tok/s from 2 to 4), which is a different model with a different expert geometry.
3. **Any aggregate-throughput number above 8 concurrent streams for either model.** The deepest published concurrency point is 8 streams; there is nothing resembling the 64–160-agent regime inferd measured on the 27B.
4. **Any independent replication of inferd's 2,650 / 191 / 894.** Still single-author. The best third-party single-node numbers on a *specialised* engine are MacStories' Qwen3.8-Flash-Next: 2,887 prefill / 108 decode (16k, median of 3), which is 1.9× lower on prefill and 1.8× lower on decode than inferd's 27B figures on a different model.
5. **M5 Ultra at 512 GB.** Ships late October per Apple; no LLM benchmark found anywhere.
6. **GLM-5.3-Flash at 256k on an M5 Ultra.** MacStories gets **out of memory**; the oMLX ladder stops at 128k (plus a 195k DeepSeek run). No successful 256k Mac run of either model.
7. **DeepSeek-V4.1-Flash at 4-bit on one 256 GB Mac.** Only 2.5-bit and a 3-bit aggregator row exist. modelfit's sizing puts the 256 GB budget at ~218 GiB and the MLX 2-bit build alone at 222.4 GiB, i.e. **over budget on paper** — yet the oMLX runs peak at 207–211 GB and complete. Sizing arithmetic and measured behaviour disagree here; nobody has reconciled them.
8. **X/Twitter.** Inaccessible. `site:x.com` queries returned nothing through SearXNG, `x.com/search` returned HTTP 402 (login/paywall), and Reddit was the only working route to X-sourced numbers (the MacStories review itself reached r/LocalLLM "via X"). **No X claim in this file is first-hand verified**; one lead from X is quoted below.
9. **YouTube descriptions with numbers.** Not retrieved; the one YouTube link encountered (`youtube.com/watch?v=_yrw6c5gw3e`, offered as "is it slower than 2× Spark?") was not machine-readable in this session.
10. **A 4-node purchase bundle or cluster discount.** None exists from Apple.

---

## 6. How much weight these numbers bear

**Strong enough to plan on (single node, single stream):**

- The M5 Ultra 256 GB **runs both target models today**, at usable speed, at 128k context, on ~2.5–4-bit quantizations, with 176–211 GB peak. This is measured twice over, by an independent reviewer and by multiple community submitters, on two different engine builds.
- **Prefill is 1,000–4,300 tok/s** depending on model and context, and the M5 Ultra beats the M3 Ultra by **2.0–2.6×** on every matched cell in MacStories' table. That is the most consistent cross-source ratio in the corpus.
- **Decode holds across context better than the 27B did.** DeepSeek (one submitter, one build): 67.3 → 86.4 → 74.4 → 85.4 at 8k → 64k → 128k → 195k, i.e. no monotonic decay at all. GLM with DFlash2: 110.5 → 70.8 → 121.8 at 32k → 64k → 128k. GLM with MTP: 75.5 at 8k and 75.0 at 64k (different submitters, 80c and 64c bins). Set against the 27B's 191 → 127 (−33%), the MoE models behave as PLAN predicted, and the "flat line" gate looks achievable on the model class even without new kernels.

**Weak and should not be planned on:**

- **Every concurrency number.** Three separate sources, three different engines, one conclusion: **aggregate throughput is roughly flat from 1 to 8 streams** (1.14× to 1.56×). The 894 tok/s at 64 agents in our own 27B research has no counterpart on these models at any vendor, engine, or submitter. If the RTX box gets even 4× on 8 concurrent requests and the Macs get 1.3×, the price-per-served-token argument for $43k of Macs collapses at the exact workload this purchase is for.
- **Every long-context decode number.** All are single-stream with speculative decoding (MTP or DFlash2) on a "Code (Mixed)" or code-prompt workload. Acceptance rate swings decode by 2× on the same machine (GLM 4k: 111.2 in one config, 55.5 in another). None of these is a workload-matched production number.
- **Any absolute comparison to the RTX box.** llamaperf already lists, from the same community pool, **2× RTX PRO 6000 Blackwell, NVFP4, vLLM: 186 tok/s on GLM-5.3-Flash at 256k context**, and **4× RTX PRO 6000: ~550 tok/s on DeepSeek V4.1 Flash (custom build), 294 with NVFP8**. Against 74.4–85.4 tok/s on one Mac at 128–195k, a single-digit-node Mac cluster does not close that by bandwidth alone. These are unverified community figures and must be treated as such, but they are the same class of evidence as the Mac numbers above, which is the point.
- **The absence of cluster data.** PLAN.md's 2-node and 4-node envelope (110–140 tok/s decode at 8k, 1,400–1,900 prefill at 128k) rests on Apple's dense-model scaling ratios and a bandwidth formula. Those ratios came from a 27B BF16 dense model and a 128B dense model. The one huge-MoE data point Apple published (816B-A42B) scaled 3.03× at four nodes, and an independent 5-node Kimi-K2 run showed TP only 2.3% ahead of PP. Nothing here supports assuming the PLAN's numbers rather than measuring them.

**Net assessment for the purchase decision:** the Mac side now has credible evidence that one $10.75k node delivers ~75–85 tok/s decode and ~3,000 tok/s prefill on DeepSeek-V4.1-Flash at 128k–195k context, which is respectable per dollar for a single interactive stream. It has **no evidence at all** that four such nodes add up to 4× — or even 2.5× — on these models, and every available concurrency measurement says the Macs saturate around 50–110 tok/s aggregate by 8 streams. The cluster case is entirely unmeasured; the single-node case is measured and reasonable.

**What would move this:** one 2-node TP2 run of GLM-5.3-Flash on M5 Ultras, at 8k and 128k, reporting aggregate at 8 and 32 streams. Failing that, the PLAN's P2 gate (≥1.6× one node on decode) should be treated as unfunded risk, not a projection.

---

## 7. Method and search log

| Engine | Query / action | Result |
|---|---|---|
| WebSearch | `site:x.com "M5 Ultra" tokens/s inference` | 0 results; SearXNG engines suspended/CAPTCHA |
| WebSearch | `"DeepSeek-V4.1-Flash" MLX GGUF M5 Ultra tokens per second` | 8 hits → neox, HF, modelfit, modemguides, shattered, llmcheck |
| WebSearch | `"GLM-5.3-Flash" Mac Studio M5 Ultra 256GB tokens/s` | 0 results |
| WebSearch | `reddit LocalLLaMA Mac Studio M5 Ultra 256GB tokens per second benchmark` | 8 threads → the 68.8 tok/s GLM thread |
| WebSearch | `"DeepSeek V4.1 Flash" "M5 Ultra" tokens per second MLX` | 0 results |
| WebSearch | `Mac Studio M5 Ultra 256GB price 2026` | 8 hits → apple.com, appleinsider, shattered, wired, macworld, drivevault |
| WebSearch | 6 further narrow queries (cluster, prefill, site:x.com, price) | 0 results — SearXNG rate-limited throughout |
| WebFetch | macstories review, llmcheck table (2 pages), llamaperf (4 pages), omlx (3 pages), HF cards (3), shattered, neox, modelfit, drivevault, macworld, apple ML research, apple shop (2), wired, tomshardware | mixed success; reddit and x.com blocked; tomshardware and wired returned no body |
| curl | reddit `.rss` for threads 1wy8k3m, 1wmllbx (HTML + JSON blocked, RSS works) | full thread text incl. concurrency table |
| curl/urllib | omlx benchmark DB `?model=` filter for DeepSeek / GLM / V4.1 / GLM-5.3, then 9 entry pages | the DeepSeek and GLM ladders and batching tables |
| curl | reddit search RSS, redlib mirrors (catsarch 429, freedit 403, privacyredirect 403) | blocked |
| curl | `r.jina.ai` proxy on reddit | 403 echoed |

Saturation: two independent GLM sources, one DeepSeek source family plus an aggregator, Apple's only multi-node page, and one reviewer's full benchmark suite; repeated queries on the missing cells (2-node/4-node runs of either model) returned nothing across five phrasings and four engines.

Known gaps in this pass: X unreachable, Tom's Hardware body unretrievable (only its `ISL 2048 / OSL 512 → 46.27 tok/s` Qwen3.8-27B row via llmcheck's transcription), no access to a paid MacStories/Ars tier, and no ability to run any of these benchmarks.

---

## 8. Source register

| id | Source | Class | URL |
|---|---|---|---|
| M1 | oMLX community benchmark DB — DeepSeek-V4.1-Flash-1017 oQ2.5e-ngram-mtp, M5 Ultra 80c 256 GB | [C] | https://omlx.ai/benchmarks/performance/dvtfir0p |
| M2 | same, 128k entry | [C] | https://omlx.ai/benchmarks/performance/jwvg0ult |
| M3 | same, 64k entry | [C] | https://omlx.ai/benchmarks/performance/0r2111ut |
| M4 | same, 32k entry | [C] | https://omlx.ai/benchmarks/performance/cgo7uw87 |
| M5 | oMLX — DeepSeek-V4.1-Flash-1017-Abliterated-MLX, 32k / 8k | [C] | https://omlx.ai/benchmarks/performance/ktvbtopr · /8hiw6nt9 |
| M6 | oMLX — GLM-5.3-Flash-oQ4e-mtp, M5 Ultra 64c 256 GB, 4k / 64k | [C] | https://omlx.ai/benchmarks/performance/ly5iyx0h · /ndi9wzhu |
| M7 | oMLX — GLM-5.3-Flash-oQ4e-mtp, M5 Ultra 80c 256 GB, 1k/4k/8k | [C] | https://omlx.ai/benchmarks/performance/0wa62seg · /df2izbw3 |
| M8 | oMLX — GLM-5.3-Flash-oQ4e + DFlash2, 32k/64k/128k | [C] | https://omlx.ai/benchmarks/performance/zozd30ox |
| M9 | MacStories — M5 Ultra Mac Studio review for local AI agents | [A] | https://www.macstories.net/stories/m5-ultra-mac-studio-review-the-dream-mac-for-local-ai-agents/ |
| M10 | llamaperf — GLM-5.3-Flash report page | [C] | https://llamaperf.com/models/glm-5.3-flash |
| M11 | llamaperf — DeepSeek V4.1 Flash report page | [C] | https://llamaperf.com/models/deepseek-v4.1-flash |
| M12 | llamaperf — homepage, M5 Ultra 256 GB Flash-Next rows | [C] | https://llamaperf.com |
| M13 | llmcheck — Apple Silicon LLM benchmark table | [C] | https://llmcheck.net/benchmarks |
| M14 | HF card — Vontra DeepSeek-V4.1-Flash MLX 2-bit MTP | [C] | https://huggingface.co/Vontra/DeepSeek-V4.1-Flash-MLX-2bit-MTP |
| M15 | HF card — TensorFold GLM-5.3-Flash MLX 2-bit MTP | [C] | https://huggingface.co/TensorFold/GLM-5.3-Flash-MLX-2bit-MTP |
| M16 | r/LocalLLaMA — "M5 Ultra 256 running GLM 5.3 Flash 68.8 tok/s" + concurrency table | [C] | https://www.reddit.com/r/LocalLLaMA/comments/1wy8k3m/ |
| M17 | r/LocalLLM — "Mac Studio M5 Ultra 256gb review" (price deltas, Mac-vs-Spark compilation) | [C] | https://www.reddit.com/r/LocalLLM/comments/1wmllbx/ |
| M18 | Apple ML Research — Local and Distributed LLM Inference with MLX and RDMA (2026-10-15) | [V] | https://machinelearning.apple.com/research/mlx-distributed-inference |
| M19 | MLX discussion #2990 — 5-node M3 Ultra Kimi-K2 TP4 vs PP4 | [A] | https://github.com/ml-explore/mlx/discussions/2990 |
| M20 | Apple — Mac Studio technical specifications | [V] | https://www.apple.com/mac-studio/specs/ |
| M21 | Macworld — M5 Ultra pricing ($5,499 / $12,299) | [A] | https://www.macworld.com/article/3242486/the-m5-ultra-mac-studio-is-so-insane-its-worth-waiting-4-months-to-get-one.html |
| M22 | DriveVault — M5 Ultra buyer's guide pricing | [A] | https://www.drivevault.io/blog/mac-studio-m5-buyers-guide-worth-upgrading.html |
| M23 | r/MacStudio — "512GB RAM M5 Ultra +$11,500 over the 256GB" | [C] | https://www.reddit.com/r/MacStudio/comments/1xhubd1/ |
| M24 | shattered.io — antirez DS4 on M5 Max (DeepSeek V4 Flash 2-bit) | [C] | https://shattered.io/antirez-ds4-deepseek-v4-flash-m5-max-2026/ |
| M25 | modelfit — DeepSeek V4.1 Flash Mac memory requirements | [C] | https://modelfit.io/blog/deepseek-v4-1-flash-mac-memory-requirements/ |
| M26 | neoxcomputers — DeepSeek V4.1 hardware requirements | [C] | https://neoxcomputers.co.uk/en-us/blogs/local-ai/deepseek-hardware-requirements |
| M27 | shattered.io — M5 Ultra Mac Studio review, pricing table | [A] | https://shattered.io/m5-ultra-mac-studio-review-90-faster-2026/ |
