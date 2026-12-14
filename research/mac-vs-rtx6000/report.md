# Mac Studio M5 Ultra vs 4× RTX PRO 6000: purchase decision

Date: 2026-11-11. Prices USD, before sales tax.
Inputs: `R1-lil-rtx6000.md` (measured RTX), `R2-mac-numbers.md` (measured Mac),
`R3-rtx-build.md` (build and BOM), `R4-economics.md` / `anchor_model.py` (cost model).
All measured rows are labelled; projections are labelled.

---

## Bottom line

**The real choice is build vs buy. To build superalloy: 2× Mac Studio 256 GB
(~$21.5k). To buy a working stack today: 4× RTX with Flare ($72k). Four Macs is
the weakest Mac buy — it costs 2× the 2-node config for ~1.4× the throughput,
and it does not beat the RTX rig on throughput per dollar. It is justified only
by capacity: 912 GB, resident Engram, 4-bit DeepSeek, 256k.**

Why the Macs:

- **Build, not buy.** The RTX alternative is Flare, which is a complete, mature
  stack — a valid choice, but a different project. The Macs are the only way to
  own and test the engine.
- One Mac is measured at **74.4 tok/s DeepSeek @128k** and **111.2 GLM @4k**.
  Two nodes project to ~119/178 C1. Both models fit, DeepSeek at 2.5-bit.
- **The concurrency gap is oMLX's, not the platform's.** inferd runs
  Qwen3.8-Flash-Next (MoE) at **1,656 tok/s at 160 agents on one M5 Ultra**,
  and a 27B at 894 at 64 (4.7×). At that scaling, two Macs reach ~257/385 C8
  and beat the RTX on $/M at C8.
- **$21.5k vs $72k**, 0.7 kW vs 1.7 kW (Max-Q), no 240 V circuit.

Why the RTX rig:

- Your Flare Max-Q anchor: **DeepSeek 320+ tok/s C1 and ~12k prefill** — 2.7×
  the projected 2-Mac C1 and 2.5× the prefill.
- At C8 it is **805–898 tok/s vs 89–172 on oMLX today** (4.7–10×); an
  inferd-class engine projects 257–385, narrowing that to 2.1–3.1×. It also
  runs DeepSeek at 4-bit quality instead of 2.5-bit.
- It works on day one. The Mac cluster is unmeasured; the RTX numbers are not.

The trade in one line: at $72k the RTX is **1.3–2.2× more expensive per token at
C1**. At C8 it is **1.4–3× cheaper against oMLX**, but **8–45% more expensive
against the inferd exponent** ($0.82/$0.74 vs $0.76/$0.51). The C8 row is oMLX,
not the silicon: **inferd already scales 4.7× at 64 agents on a 27B on one
Mac**, and superalloy's plan is 300–600 tok/s at C8 on two nodes. If that lands,
the RTX's remaining wins are prefill (2–3×) and 4-bit DeepSeek.

### Why not 4 Macs

| | 2× Mac | 4× Mac | 4× RTX Max-Q |
|---|---:|---:|---:|
| Capex | $21.5k | $43k | $72k |
| DS C1 / C8 (projected) | 119 / 172 | 171 / 247 | 320 / 805 |
| GLM C1 / C8 (projected) | 178 / 89 | 255 / 128 | 281 / 898 |
| Prefill (DS / GLM) | 4.8k / 3.0k | 6.9k / 4.4k | 12k / 13.8k |
| Usable memory | 456 GB | 912 GB | 384 GB |
| $/M DS C1 / C8 | $1.64 / $1.13 | $2.28 / $1.58 | $2.07 / $0.82 |
| $/M GLM C1 / C8 | $1.09 / $2.19 | $1.53 / $3.04 | $2.35 / $0.74 |

Four Macs cost 2× the 2-node config for ~1.4× the throughput, so $/M rises 40%
at C1 and ~40% at C8. Against the RTX rig they are cheaper in capex but lose on
throughput at every concurrency and lose on $/M at C8. Their one real advantage
is **912 GB usable**: only 4 Macs hold DeepSeek's 298 GB *and* Engram's 203 GB
resident, at 4-bit, with 411 GB of KV left. Two Macs stream Engram and run
DeepSeek at 2.5-bit; the RTX rig streams Engram too.

So: buy 4 Macs only if **resident Engram + 4-bit DeepSeek on Metal** is the
requirement. Otherwise 2 Macs (build) or 4 RTX (buy).

---

## 1. What is actually measured

### Mac — one M5 Ultra 256 GB, 1.2 TB/s (measured)

| Model / quant | Context | Prefill | Decode | Peak mem | Source |
|---|---:|---:|---:|---:|---|
| DeepSeek-V4.1-Flash, oQ2.5e + MTP | 8k | 3,209 | 67.3 | 210.5 GB | oMLX `dvtfir0p` |
| same | 32k | 4,265 | 103.0 | 210.6 GB | oMLX `cgo7uw87` |
| same | 64k | 2,539 | 86.4 | 210.8 GB | oMLX `0r2111ut` |
| same | 128k | 2,980 | **74.4** | 210.7 GB | oMLX `jwvg0ult` |
| same | 195k | 3,030 | 85.4 | 210.9 GB | oMLX `dvtfir0p` |
| DeepSeek, 8 streams | — | — | 107.6 aggregate (1.56×) | — | oMLX `dvtfir0p` |
| GLM-5.3-Flash, oQ4e + MTP | 4k | 1,851 | **111.2** (repeats 106.0/109.8) | 175.9 GB | oMLX `ly5iyx0h` |
| same | 64k | 1,892 | **75.0** | 177.2 GB | oMLX `ndi9wzhu` |
| GLM-5.3, oQ4e + DFlash2 | 128k | 2,161 | 121.8 | 192.5 GB | oMLX `zozd30ox` |
| GLM-5.3, 8 streams | — | — | 55.6 aggregate (1.14×) | — | r/LocalLLaMA |
| GLM-5.3, MacStories mixed 4/8-bit | 13.6k | 1,107 | 32 | — | MacStories |

Two independent families agree on GLM within ~2×; the spread is quantization and
speculation, not silicon. The DeepSeek numbers are one submitter, one engine.

**No 2-node or 4-node run of either model exists** in any source searched
(oMLX, llamaperf, HF, Apple, Reddit, MacStories). The Mac cluster case is
entirely projected.

### RTX Max-Q 300 W, 4 cards (the quoted SKU, per user)

| Model | C1 | C1 @128k | C8 | C16 | 32k prefill | 128k prefill | Source |
|---|---:|---:|---:|---:|---:|---:|---|
| GLM-5.3, MTP3 | **281.3** | 257.3 | 897.6 | 1,128 | 13,816 | 13,955 | wiki curated |
| DeepSeek, Flare | **320+** | — | — | — | **~12,000** | — | user, 2026-11-11 |
| DeepSeek, vLLM DSpark K7 | 249.1 | 244.0 | 805.5 | — | 17,982 | — | wiki curated |

The Flare run is the highest C1 on any RTX SKU here and has the lowest prefill;
the vLLM run has the higher prefill. Both are 300 W parts. The $72k is all-in:
at R3's $18.25k host, the card line is ~$13.4k each. Confirm the per-card line
and the SKU; the quote is what governs.

### RTX Workstation 600 W, 4 cards (reference if the quote is 600 W)

| Model | C1 | C1 @128k | C8 | C16 | 32k prefill | 128k prefill | KV pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM-5.3, MTP3, best run | **333.2** | 323.4 | 1,033.7 | 1,433 @64k | 18,045 | 17,467 | 7.0M |
| GLM-5.3, median of 9 | 315.4 | 303.1 | 1,005 | 1,411 | 15,179 | 14,945 | — |
| DeepSeek-V4.1, DSpark K7, best | **269.3** | 270.5 | 908.8 | 1,244 @128k | 21,779 | 20,198 | 9.7M |
| DeepSeek-V4.1, median of 26 | 239.2 | 232.8 | 811.4 | 986 | 18,380 | 17,395 | — |

Run IDs `Vsw9dXTr0l2f` (GLM) and `mi_DaHLVPf5y` (DS), both `integrity=stock`,
`comparable=true`, Threadripper PRO 9985WX, one node. Decode includes
speculation; it is not a kernel rate.

### Two cards, GLM only (192 GB, 600 W)

| Config | C1 | C1 @128k | C8 @128k | 32k prefill | KV pool |
|---|---:|---:|---:|---:|---:|
| 2× RTX 6000, 600 W, MTP3 | **222.6** | 213.8 | 682.7 | 13,924 | 1.84M |

Run `x3mfxAFmc2pY`, `integrity=stock`. No 2-card DeepSeek run exists, and the
supported NVFP4/4-bit checkpoints (~298 GB resident) do not fit 192 GB, so
2× RTX is a GLM-only box.

---

## 2. What each option costs

| Option | Capex | Power under load | Circuit | Notes |
|---|---:|---:|---|---|
| 2× Mac 256 GB | **$21.5k** | 0.7 kW | 120 V | 456 GB usable, both models |
| 4× Mac 256 GB | **$43k** | 1.4 kW | 120 V | 912 GB usable, Engram resident |
| 2× RTX 6000 Max-Q + host | **$45k** (quote-consistent) | 0.8 kW | 120 V | 192 GB, GLM only |
| 4× RTX 6000 Max-Q + host | **$72k** actual quote | **1.7 kW** (2.3–3.0 kW at 600 W) | 120 V 20 A at Max-Q; 240 V at 600 W | 384 GB, both models |

The $72k figure is the user's actual quote at current market prices with
discounts. R3's component BOM totals $68,250 at $12.5k/card plus an $18.25k
host; the 2-card variant of the same rig is therefore ~$45k, though a smaller
consumer host could bring it to ~$32k. Do not substitute list-price trackers for
the quote; they do not include the same SKU, memory, storage, or discount.

Sales tax/duty (~$5–6k) may still be outside the quote — confirm. A 4-card
600 W box is 68–72 dBA and 8–10k BTU/h; the Max-Q version is ~1.7 kW (~5.8k
BTU/h) and quieter. The Macs are near-silent and need no circuit work.

Mac prices: $12,299 for 256 GB/4 TB as tested; $10.75–10.9k for 256 GB/2 TB;
512 GB is ~$17k (community figures, conflicting). Four 256 GB nodes at the
team's $43k figure is consistent; 512 GB nodes are not.

Usable memory is taken as **228 GB per 256 GB node** (user-confirmed), i.e.
456 GB for two nodes and 912 GB for four. Earlier planning used 196 GiB
(210 GB) per node, which was a 12% safety margin on a measured 222.7 GiB
working set — a budget figure, not the hardware ceiling. Real capacity is
~8% higher; the Engram-residency conclusions do not change with the margin.

---

## 3. Cost per million tokens

Measured anchors, 24/7 duty, 3-year amortization (Mac 40% resale, RTX 30%),
electricity $0.30/kWh. Mac cluster speeds are **projections**: 2 nodes ×1.6,
4 nodes ×2.3 (Apple's 816B MoE scaled 1.47× from 2→4; 128B dense scaled 3.04×
from 1; Mistral 1.78× at 2). RTX is measured.

`R4-economics.md` prints higher Mac cluster figures (e.g. GLM 261 tok/s at two
nodes). That implies 2.35× scaling, above every measured Apple ratio, so this
report does not use those levels; it uses the measured single-node numbers
times the Apple scaling band. R4's curve shapes and its C≈7 crossover survive
the substitution; its absolute Mac levels do not.

| Case | 2× Mac | 4× Mac | 2× RTX (~$43k) | 4× RTX Max-Q ($72k) |
|---|---:|---:|---:|---:|
| GLM C1 | **$1.09** | $1.53 | $1.72 | $2.35 |
| GLM C8 | $2.19 | $3.04 | **$0.56** | $0.74 |
| GLM C16 | — | — | — | **$0.59** |
| DS C1 @128k | **$1.64** | $2.28 | n/a | $2.07 |
| DS C8 | $1.13 | $1.58 | n/a | **$0.82** |
| DS C16 | — | — | — | **$0.66** |

If the quote is actually 600 W Workstation cards, the RTX column is
GLM $2.34 / $0.75 / $0.55 and DS $2.89 / $0.86 / $0.79 (higher power offsets
much of the throughput).

At 4 h/day the capex dominates and the ranking is the same: 2× Mac is cheapest
at C1 (GLM $4.92, DS $7.37 per M); 2× RTX wins GLM at C8 ($2.89); 4× Max-Q
wins DS at C8 ($4.13).

Three things fall out:

1. **2× Mac is the cheapest way to serve one stream of either model.** It is
   also the only cheap way to serve DeepSeek at all. Against 4× Max-Q at C1 it
   is 1.3× cheaper on DeepSeek and 2.2× on GLM.
2. **2× RTX is the cheapest way to serve many GLM streams.** At C8 it is
   2.9× cheaper per token than 2 Macs and 10× faster in aggregate (projected
   Mac cluster) — but it cannot run DeepSeek.
3. **4× Mac never wins on $/token.** It costs 2× the 2× Mac and delivers
   ~1.4×, because cluster scaling is sublinear. Buy it for capacity
   (912 GB, Engram resident, 256k), not for throughput per dollar.

At the actual $72k Max-Q quote, the 4-card rig's advantage is **throughput and
quality, not cost efficiency**: at C8 DeepSeek it is 27% cheaper per token than
2 Macs ($0.82 vs $1.13), while delivering 4.7× the tokens per second (805 vs
172 projected) and costing 3.3× as much. At C1 it is 1.3× more expensive per
token on DeepSeek and 2.2× on GLM. That is a serving-capacity purchase.

### What if superalloy fixes C8?

The Mac C8 row above is **the current oMLX/MLX engine**, not a hardware
ceiling. Decode is weight-read-bound at C1; a batched step should read the
active weights once and amortize that read across the batch, lifting aggregate
toward the compute roofline. The Mac engines do not do this well — 1.14–1.56×
at 8 streams versus the RTX stack's 2.65×. That is a scheduler gap.

The hardware has the headroom. Two M5 Ultras at 7–15% of 248 bf16 TFLOPS put
the C8 compute ceiling at roughly **300–600 tok/s** for these active-parameter
counts. Superalloy's plan targets **300–420 tok/s at 8 agents and 420–600 at
16** on two nodes — exactly this fix.

If it lands:

| 2-node Mac scenario | DS C8 | GLM C8 | $/M DS | $/M GLM |
|---|---:|---:|---:|---:|
| Today (oMLX, projected ×1.6) | 172 | 89 | $1.13 | $2.19 |
| inferd 27B exponent (0.37) applied | 257 | 385 | $0.76 | $0.51 |
| Superalloy plan, low | 300 | 300 | $0.65 | $0.65 |
| Superalloy plan, high | 420 | 600 | $0.46 | $0.32 |
| 4× RTX Max-Q (measured) | 805 | 898 | $0.82 | $0.74 |

At the low end of the plan, two Macs beat the $72k RTX rig on $/token at C8;
at the high end they beat it by 1.8–2.3×, at 30% of the capex. **The Mac case
is a bet on this table, and the bet is the project.** The numbers elsewhere in
this report use today's engine because that is what is measured; they should
not be read as the hardware's limit.

**The existence proof is inferd, not oMLX.** On one M5 Ultra 256 GB, a 27B
hybrid 4-bit model runs **191 tok/s single stream @8k** and **893.9 tok/s
aggregate at 64 agents @16k** (941.0 at 128 agents), with 2,650 tok/s prefill
@16k. That is **4.7× aggregate for 64× the load on one node**, versus oMLX's
1.56× at 8 on the target models. Its scaling exponent is
`log(4.68)/log(64) ≈ 0.37`; applied to the two-node C1 rates that predicts
**~257 tok/s DeepSeek and ~385 tok/s GLM at C8**, in the same band as the plan.

**The better analogue is Qwen3.8-Flash-Next**, because it is an MoE like GLM
and DeepSeek. On the same one-node M5 Ultra, inferd runs it (125B-A6B, 4-bit,
~104 GiB, MTP) at **1,655.8 tok/s at 160 agents** and 1,604.7 at 128, at
**5.51 tokens/joule with 2,400/2,400 correct**. Its batch-1 decode step is
11.18 ms (~89 steps/s before MTP). For scale, 2× RTX Max-Q on the same model
measure C1 195 / C8 841 / C16 1,240 with 10.1k prefill. One Mac delivers more
aggregate at 160 agents (1,656) than two RTX cards do at C16 (1,240) — not the
same concurrency point, but the same order — at roughly half the hardware cost,
and far behind on prefill (2.9k vs 10.1k). This is the closest measured analogue
to the target models, and the strongest evidence that the C8 plan is plausible
rather than aspirational.

The caveat is real — 125B-A6B is not a 552B/10B-active MoE — but it
establishes that Apple silicon can scale MoE concurrency when the engine
batches properly. oMLX is not that engine; inferd is the model superalloy is
built from.

---

## 4. The five facts that decide it

1. **Decode flatness is solved on both.** RTX holds 91–100% of 8k decode at
   128k; the Mac holds within 20–40% from 8k to 195k on DeepSeek and to 128k on
   GLM. The PLAN's flat-line gate is achievable on this model class without new
   kernels. This is not the differentiator.
2. **Prefill is the RTX's biggest win.** 12–22k tok/s vs 1.9–4.3k on one Mac
   (Max-Q 12–14k, 600 W 15–22k). Even projected ×2.3 for four Macs
   (4.4–9.9k) leaves a 1.7–5× gap. For 128k agent prompts, RTX TTFT is seconds;
   Mac TTFT is tens of seconds.
3. **Concurrency is oMLX's weakness, not the Mac's.** Every oMLX measurement of
   these models is flat from 1 to 8 streams (1.14–1.56× aggregate), while the
   RTX stack scales 2.65×. But inferd, on the same silicon, scales **4.7× at 64
   agents on a 27B** (191 → 894 tok/s) — proof that the scheduler, not the DRAM,
   sets this line. At C8 the target-model weight read should be amortized
   across the batch, and the compute roofline is ~300–600 tok/s on two nodes;
   oMLX's 89–172 is 1.7–6.7× below that. Superalloy's one-mixed-step scheduler,
   paged attention and int8 prefill exist to close it; the plan targets
   300–420 at 8 agents and 420–600 at 16. **This is the central bet of the
   project; the measured C8 numbers are the baseline it has to beat, not the
   hardware's limit.** Do not book the fix before it ships, but do not price
   the Macs as if it cannot.
4. **Memory per dollar favors the Mac.** 456 GB usable for $21.5k vs 192 GB for
   ~$45k. That is why 2× Mac runs both models and 2× RTX runs only GLM. It is
   also why DeepSeek on one Mac is 2.5-bit: 4-bit weights (~298 GB) plus Engram
   (203 GB) = 501 GB, which exceeds 456 GB at 2 nodes, so Engram streams. Only
   4 Macs (912 GB usable) hold the whole working set resident.
5. **The quote is Max-Q, and the SKU is the value case.** At 300 W the measured
   C1 is 281 GLM / 320 DeepSeek, with 12–14k prefill. If the $72k is for
   **600 W Workstation** cards instead, add ~15–20% C1 and ~30% prefill and the
   RTX column improves to GLM $2.34 / DS $2.89 per M at C1. At $72k it is 3.3×
   the 2-Mac capex for 1.6–2.7× C1 and 4.7–10× C8; a 240 V circuit is needed
   only at 600 W.

---

## 5. The single choice

**The deciding question is whether you fund the C8 fix. If yes, buy 2 Macs and
build it. If no, buy the RTX rig and run Flare. Do not buy 4 Macs unless
resident Engram + 4-bit DeepSeek on Metal is a hard requirement.**

- The Mac's bad C8 number is the engine, not the silicon; the plan's 300–600
  tok/s at C8 would make the Macs cheaper per token than the RTX at C8 as well
  as C1. That is the upside you are buying.
- The RTX's C8 number is measured and works today; it does not depend on
  shipping a scheduler. That is the downside protection you are buying.
- Prefill stays an RTX win either way: 12–14k measured vs a 4.4–6.9k Mac
  projection (and a 1.9–2.6k plan target). The engine does not close that gap
  because it is compute-bound, not scheduler-bound.

If Macs:

1. **Buy 2× M5 Ultra 256 GB.** $21.5k. Both models run today; DeepSeek at
   2.5-bit with Engram resident, GLM at 4-bit. This is the only option that
   runs the engine you are building.
2. **Measure the 2-node TP2 step immediately.** Gate: ≥1.6× one node on decode
   and ≥1.5× on prefill, at 8k and 128k, at 8 and 32 streams. Until then, the
   2-node numbers here are projections.
3. **Step to 4 nodes only for capacity, not speed.** 912 GB, resident Engram,
   4-bit DeepSeek and 256k are the reasons; $/token is not. If those are not
   required, 2 nodes is the better Mac buy.

If RTX:

1. **Buy the 4-card rig at $72k** only after confirming the SKU (300 W Max-Q
   vs 600 W Workstation) and that all four slots see P2P (`nvidia-smi topo -m`
   shows PIX/PXB, not SYS). The quote is Max-Q per your Flare run, so expect
   320 DeepSeek C1 / 12k prefill and 281 GLM / 13.8k prefill.
2. **Accept that superalloy is parked.** The rig runs Flare/vLLM/SGLang. If
   the engine is still the plan, this purchase does not serve it.
3. **The 4-card rig is the only option here that runs DeepSeek at 4-bit with
   concurrency.** At C8 it is 4.7× the projected 2-Mac aggregate and 14%
   cheaper per token; at C1 it is 1.5× more expensive per token.

---

## 6. What would flip the recommendation

- **A measured 2-node Mac TP2 run at ≥1.6× and ≥5× C8 aggregate.** Then 4 Macs
  become a credible serving option and the RTX case weakens further.
- **GLM at 256k OOMing on 2 Macs.** One 256 GB Mac already OOMs at 258k
  (MacStories). Two nodes should fix it; if they do not, the RTX rig is the
  only remaining 256k-capable option here.
- **A sustained need for ≥8 concurrent streams.** Measured Mac concurrency
  saturates around 50–110 tok/s aggregate; RTX does 683–1,411. That is not a
  price question. If superalloy's batching fixes it, the Mac case strengthens;
  until it is measured, do not underwrite it.
- **GLM-only is acceptable.** A 2-card RTX box (~$45k at the same per-card
  price) runs GLM at 222.6 C1 / 683 C8 / 13.9k prefill, beats 2 Macs at C8,
  and is cheaper than the four-card rig. It cannot run DeepSeek.
- **DeepSeek quality at 2.5-bit proving unacceptable.** The Mac measurement is
  oQ2.5e; RTX is NVFP4 (~4-bit). If 2.5-bit is not good enough, the Mac needs
  4 nodes for 4-bit, and the cheap-Mac case weakens.

---

## 7. Unmeasured and must be closed

1. **Mac TP2/TP4 for these models.** Zero public runs. Everything about 2- and
   4-node Mac throughput here is a scaled projection.
2. **Mac C8+ aggregate beyond 8 streams.** Deepest published point is 8.
3. **Mac 256k.** No successful run of either model at 256k; GLM OOMs on one node.
4. **DeepSeek 4-bit on Mac.** No run; only 2.5-bit/3-bit. Weight bytes, KV
   bytes/token, and Engram residency at 4-bit are unresolved.
5. **RTX SKU.** Confirm the quoted cards are 300 W Max-Q (as your Flare run
   implies) rather than 600 W Workstation or Server Edition; that is the one
   spec that moves the measured numbers by 10–30%.
6. **RTX 4-card P2P topology.** A documented split-NUMA host had to disable P2P
   (`NCCL_P2P_DISABLE=1`), a silent 2× tax. Require `PIX/PXB` between all pairs.
7. **Engram streaming on both.** Mandatory at 4× RTX and at 2× Mac; only 4× Mac
   holds it resident. Miss latency sits in the decode path.

---

## 8. Sources

Measured:

- RTX: Local Inference Lab public DB, `https://docker.local-inference-lab.ai/api/bench/runs`
  (386 runs); wiki clone `research/mac-vs-rtx6000/wiki` at `e61a154`. Run pages
  `.../bench/runs/Vsw9dXTr0l2f`, `/mi_DaHLVPf5y`, `/x3mfxAFmc2pY`. Max-Q GLM
  row from `models/glm-5.3-flash.md`; Max-Q DeepSeek vLLM row from
  `models/deepseek-v4.1-flash.md`; **DeepSeek Flare Max-Q 320+/12k is the
  user's 2026-11-11 measurement**, not in the DB.
- Mac: oMLX benchmark DB `omlx.ai/benchmarks/performance/{dvtfir0p, cgo7uw87,
  0r2111ut, jwvg0ult, ly5iyx0h, ndi9wzhu, zozd30ox}`; MacStories M5 Ultra
  review; r/LocalLLaMA `1wy8k3m`; Apple ML distributed-inference paper.
- inferd concurrency anchors: `research/superalloy-metal-backend/report.md`
  §3–5 — 27B hybrid: 191 C1 @8k, 893.9 @64 agents/16k, 941.0 @128, 2,650
  prefill @16k; Qwen3.8-Flash-Next MoE: 1,655.8 @160 agents, 1,604.7 @128,
  5.51 tok/J, 2,400/2,400 correct, 11.18 ms batch-1 step.
- Cost/build: R3 BOM; `R4-economics.md` and `anchor_model.py`; NVIDIA datasheet;
  Macworld/DriveVault for Mac prices.

Projections: PLAN.md Mac 2/4-node envelope; this report's $/M table
(`anchor_model.py`, 3-year amortization, $0.30/kWh).
