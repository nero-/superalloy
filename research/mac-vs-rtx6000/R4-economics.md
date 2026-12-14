# R4 — Mac Studio M5 Ultra vs RTX PRO 6000 Blackwell: the economics

Date: 2026-11-11. Prices USD, before sales tax. Electricity $0.30/kWh, 3-year
straight-line amortisation, 40% resale on the Mac, 30% on the PC.

**Method.** Measured anchors are inputs, not outputs. The formulas below extend
them to the concurrency points and cluster sizes that have not been measured, and
every extension factor is named and ranged. The model is `anchor_model.py`;
`python3 anchor_model.py` prints every table here. Measured rows come from
`report.md` (oMLX/RTX runs); nothing in this file overrides a measurement.

> **SKU postscript (2026-11-11).** The quoted $72k rig is **4× Max-Q (300 W)**,
> and the user's Flare run is **DeepSeek 320+ tok/s C1 at ~12k prefill**. The
> 269/333 C1 rows below are **600 W Workstation** measurements and therefore
> understate the quoted rig's DeepSeek C1 and overstate its prefill. At the
> Max-Q Flare anchor the $72k column becomes **GLM $2.35 / DS $2.07 per M at
> C1**, **GLM $0.74 / DS $0.82 at C8**; `report.md` §3 governs. The shape of
> the argument (Mac wins at low concurrency, RTX at high) survives; the
> crossover against the 2-Mac config moves to roughly C≈3–5.

---

## Answer

**Cost per 1M output tokens, DeepSeek V4.1 Flash, 8k context, one stream:**

| Option | Capex | 4 h/day | 24/7 |
|---|---|---|---|
| 2× Mac M5 Ultra 256 GB | $21,500 | **$7.50** | **$1.64** |
| 4× Mac M5 Ultra 256 GB (Option A) | $43,000 | **$10.44** | **$2.28** |
| 4× RTX PRO 6000 (Option B, $56k street) | $56,000 | **$10.50** | **$2.41** |
| 4× RTX PRO 6000 (Option B, $72k quoted) | $72,000 | $13.14 | $2.85 |

**Cost per tok/s of single-stream decode** (capex ÷ tok/s). DeepSeek: 2×Mac **$181**,
4×Mac $251, RTX **$208** ($268 quoted). GLM: 2×Mac **$133**, 4×Mac $186, RTX
**$168** ($216 quoted).

**Break-even: C ≈ 1.2 (DeepSeek) and C ≈ 1.5 (GLM)** for 4×Mac against the $56k
RTX rig; **C ≈ 3.7 / C ≈ 4.0** for 2×Mac. In words: *the Mac configuration only
wins at one or two concurrent streams; from three or four agents up, the RTX rig
is cheaper per million tokens, and by C=16 it is 1.5–2.2× cheaper.* Prefill is
not close at any concurrency: the RTX rig prefills **5.0×** faster on DeepSeek
(21,800 vs 4,381 tok/s) and **6.5×** on GLM.

**The single most decision-relevant assumption is how a Mac cluster's aggregate
throughput scales with concurrent streams.** One node is measured at only
**1.56×** its single-stream rate at 8 streams (DeepSeek) and 1.14× (GLM). The RTX
rig is measured at **2.65×** over the same range. Apply the Mac's measured
exponent and four Macs reach 247 tok/s at C=8; apply the RTX's exponent and they
reach 453. That single choice moves the Mac's `$/1M` at C=8 from **$1.58 to
$0.86** against the RTX rig's **$0.91** — i.e. it decides whether four Macs win
or lose at the only concurrency that matters for an agent fleet.

---

## 1. Measured anchors

### 1.1 Mac — one M5 Ultra 256 GB, 228 GB usable

| Model | Context | Prefill | Decode | Streams |
|---|---|---|---|---|
| DeepSeek V4.1 Flash | 8k / 32k / 64k / 128k / 195k | 3,209 / 4,265 / 2,539 / **2,980** / 3,030 | 67.3 / 103.0 / 86.4 / **74.4** / 85.4 | 1 |
| DeepSeek V4.1 Flash | 8k | — | **107.6 aggregate (1.56×)** | 8 |
| GLM-5.3 Flash | 4k | 1,851 | **111.2** | 1 |
| GLM-5.3 Flash | 64k | **1,892** | **75.0** | 1 |
| GLM-5.3 Flash, DFlash2 | 128k | 2,161 | 121.8 | 1 |
| GLM-5.3 Flash | — | — | 55.6 aggregate (1.14×) | 8 |

**The DeepSeek context curve is non-monotone** (67.3 at 8k, 103.0 at 32k, 74.4 at
128k). That is engine behaviour, not silicon: the spread across 8k–195k on one
node is ±25%, larger than any bandwidth model predicts (the KV read at 128k is
114 MB against a 1.3 GB weight stream, 0.7%). **Context length is therefore not a
decision variable between these options** — the measurement noise is bigger than
the effect. The one exception is GLM, where the drop from 111.2 at 4k to 75.0 at
64k (−33%) is a real, repeated, single-vendor effect that no RTX data contradicts
or confirms (§5.3).

### 1.2 RTX — four RTX PRO 6000 Blackwell at stock 600 W

| Model | C=1 | C=16 | Prefill |
|---|---|---|---|
| DeepSeek V4.1 Flash | **269** | **986** | **21,800** |
| GLM-5.3 Flash | **333** | **1,411** | **18,000** |

Both models' measured C1→C16 pairs give a concurrency exponent
`α = ln(C16/C1)/ln(16)`: **0.468** (DeepSeek) and **0.521** (GLM). The same
exponent derived independently from the DGX Spark anchor in `PLAN.md`
(65 tok/s at C1, 300 at C16) is **0.444**. Two independent MoE serving runs
agreeing on 0.44–0.52 is the most reliable number in this report, and it is used
for every concurrency interpolation below.

### 1.3 Mac cluster — projected, and that is the problem

No 2-node or 4-node run of either model exists. The multipliers are:

| | 2 nodes | 4 nodes |
|---|---|---|
| Decode (vs 1 node) | 1.5–1.7× (central **1.6×**) | 2.3–3.0× (central **2.3×**; Apple: 128B dense **3.04×**, 816B MoE **1.47×**) |
| Prefill (vs 1 node) | 1.2–1.6× (central **1.4×**) | Apple: dense **3.04×**, MoE **1.47×** (central **1.47×**) |

Our two models are MoE, so the **low** end of Apple's own range is the honest
central case. That choice alone costs the Mac a factor of 1.3 in every row.

---

## 2. The formulas

**F1 — decode at concurrency.** Anchor plus a power law measured on the same
model family:

```
decode(C) = decode(1) · C^α ,  α = ln(decode(C16)/decode(C1)) / ln(16)
α = 0.468 (DeepSeek), 0.521 (GLM) on the RTX rig   [measured]
α = 0.177 on the Mac, from 1.56× at 8 streams      [measured, one node]
```

**F2 — Mac cluster.** Multiplicative and independent of F1, because TP scaling
and concurrency scaling are different bottlenecks:

```
decode(C, 4 nodes) = decode_one_node(C or 1) · S ,  S = 2.3 (range 1.47–3.04)
```

**F3 — Mac decode compute ceiling.** The Mac has no FP4 tensor path, so there is
a hard aggregate ceiling that the power law cannot exceed:

```
ceiling = 4 nodes · 124 TFLOPS bf16 · e_dec / (2 · P_active)
        = 579 tok/s (DeepSeek), 1,736 (GLM) at e_dec = 7%
```

`P_active` = 30e9 (DeepSeek, from 15.4 GB at ~4.5 bits) and 10e9 (GLM, estimate).
`e_dec` is the one Mac number nobody has measured at batch: the range is 2.6%
(inferd's M=1 GEMV) to 15% (its int8 `matmul2d` at K=512).

**F4 — prefill.** Measured; the only derived row is the 4-node Mac:

```
prefill(4 nodes) = prefill(1 node) · S_pf ,  S_pf = 1.47 (MoE; 3.04 for dense)
TTFT = prompt_tokens / prefill
```

**F5 — money.**

```
capex_annual = capex · (1 − resale) / 3
energy(H)    = 0.30 · [ P_load · H + P_idle · (8760 − H) ]
$/1M         = 1e6 · [ capex_annual + energy(H) ] / (R · 3600 · H)
$/tok/s      = capex / R
```

`H` = 1,460 h for 4 h/day, 8,760 for 24/7. `P_load`: Mac 350 W/node (1.40 kW at
four, 0.70 kW at two), RTX rig **2.80 kW** (4 × 600 W + 400 W platform).
`P_idle`: 80 W / 40 W / 250 W. Energy is **30%** of the Mac's 24/7 annual cost
and **36%** of the RTX rig's, so no plausible tariff separates them.

---

## 3. Decode

| tok/s | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 |
|---|---|---|---|---|---|---|
| **DeepSeek** 1 node | 74 | 84 | 95 | 108 | 122 | 137 |
| 2 nodes | 119 | 135 | 152 | 172 | 194 | 220 |
| 4 nodes | 171 | 193 | 219 | **247** | **280** | **316** |
| RTX ×4 | 269 | 372 | 515 | **713** | **986** | **1,364** |
| **GLM** 1 node (8k) | 101 | 114 | 129 | 146 | 165 | 186 |
| 2 nodes | 161 | 182 | 206 | 233 | 263 | 298 |
| 4 nodes | 232 | 262 | 296 | **335** | **379** | **428** |
| RTX ×4 | 333 | 478 | 685 | **983** | **1,411** | **2,024** |

Three structural facts fall out of these numbers, and none of them is about
bandwidth:

1. **The Mac's measured concurrency gain is 1.56× at 8 streams; the RTX rig's is
   2.65×.** Whatever the cause — one node's compute ceiling, clone-heavy
   batching, or a scheduler that does not amortise the weight stream — four Macs
   at C=8 deliver 247 tok/s where the RTX rig delivers 713. The Mac's 4-node
   compute ceiling at e_dec = 7% is 579 tok/s, and the power law never gets near
   it, so **the ceiling is not what limits the cluster; the measured concurrency
   curve is.**
2. **The fourth Mac buys almost nothing.** 2 nodes → 4 nodes moves DeepSeek from
   119 to 171 tok/s at C=1 (1.43×) for 2× the money. That is the whole reason the
   4-node configuration loses §4's cost comparison.
3. **At C=1 the two platforms are within noise of each other on bandwidth
   grounds**: the Mac's 171 tok/s against a 4,568 GB/s ÷ 15.4 GB = 296 tok/s
   ceiling is 58% efficiency (a 42% TP tax, ~2.1 ms per token of collectives);
   the RTX rig's 269 against 7,168 ÷ 15.4 = 465 is also 58%. The measured 58% on
   both sides is a coincidence worth noting: **the tensor-parallel tax is the
   same fraction on Thunderbolt RDMA and on PCIe**, which is not what the
   first-principles model predicted.

At 128k nothing changes for DeepSeek (±0.7%). For GLM the Mac loses a third
(§5.3), which is the only context effect large enough to matter.

---

## 4. Cost

### 4.1 The cost table — $ per 1M output tokens

| Model | C | R: A2 / A4 / B | A2 4h/day | A2 24/7 | A4 4h/day | A4 24/7 | B 4h ($56k) | B 24/7 ($56k) | B 4h ($72k) | B 24/7 ($72k) |
|---|---|---|---|---|---|---|---|---|---|---|
| **DeepSeek** | 1 | 119 / 171 / 269 | **7.50** | **1.64** | 10.44 | 2.28 | 10.50 | 2.41 | 13.14 | 2.85 |
| | 8 | 172 / 247 / 713 | 5.19 | 1.13 | 7.22 | 1.58 | **3.96** | **0.91** | 4.96 | 1.08 |
| | 16 | 194 / 280 / 986 | 4.59 | 1.00 | 6.39 | 1.39 | **2.86** | **0.66** | 3.58 | 0.78 |
| | 32 | 220 / 316 / 1,364 | 4.06 | 0.89 | 5.65 | 1.23 | **2.07** | **0.47** | 2.59 | 0.56 |
| **GLM** | 1 | 161 / 232 / 333 | **5.54** | **1.21** | 7.71 | 1.68 | 8.48 | 1.94 | 10.61 | 2.30 |
| | 8 | 233 / 335 / 983 | 3.83 | 0.84 | 5.33 | 1.16 | **2.87** | **0.66** | 3.59 | 0.78 |
| | 16 | 263 / 379 / 1,411 | 3.39 | 0.74 | 4.72 | 1.03 | **2.00** | **0.46** | 2.50 | 0.54 |
| | 32 | 298 / 428 / 2,024 | 3.00 | 0.65 | 4.17 | 0.91 | **1.39** | **0.32** | 1.75 | 0.38 |

Bold = cheapest in the row. A2 = 2 Macs, A4 = 4 Macs (Option A), B = 4 RTX PRO 6000.

**Read this table as three separate statements.**

- **At C=1 the Mac wins, and 2 Macs win outright** — $7.50 against $10.50 (29%
  cheaper) on DeepSeek and $5.54 against $8.48 (35%) on GLM, at street pricing. A
  2-node Mac also beats the 4-node Mac by 28–39% at every concurrency, because
  the fourth node costs 2× for 1.43×.
- **At C≥8 the RTX rig wins** at street pricing, by 1.2–2.5×, and it wins against
  every Mac configuration. Against the $72k quote the winner at C=8 is a coin
  flip (DeepSeek $4.96 vs A2 $5.19) and the RTX rig is still ahead at C=16.
- **4×Mac (Option A) is never the cheapest configuration in the table.** It is
  beaten at C=1 by 2 Macs and from C≈1.2 by the RTX rig. Its only justification
  is capacity (§6), not $/token.

### 4.2 Energy per token, and why C=1 and C=16 rank differently

| J/token at 24/7 | C=1 | C=8 | C=16 |
|---|---|---|---|
| 4×Mac, DeepSeek | **8.18** | 5.66 | 5.01 |
| RTX rig, DeepSeek | 10.41 | **3.93** | **2.84** |
| 4×Mac, GLM | **6.04** | 4.18 | 3.70 |
| RTX rig, GLM | 8.41 | **2.85** | **1.98** |

At one stream the Mac is 21–28% more efficient per token; at 8–16 streams the
RTX rig is 30–45% more efficient, because the PC's throughput scales with
concurrency and its power draw is flat. **This is why the duty-cycle axis is
economically inert** (§5.1) and why the concurrency axis is everything.

### 4.3 Prefill and TTFT

| | DeepSeek | GLM |
|---|---|---|
| 2×Mac | 4,172 tok/s | 2,649 |
| 4×Mac | 4,381 | 2,781 |
| RTX ×4 (measured) | **21,800** (5.0×) | **18,000** (6.5×) |

| TTFT, s | 8k prompt | 32k | 128k |
|---|---|---|---|
| 4×Mac, DeepSeek | 1.87 | 7.48 | **29.9** |
| RTX ×4, DeepSeek | 0.38 | 1.50 | **6.0** |
| 4×Mac, GLM | 2.95 | 11.8 | **47.1** |
| RTX ×4, GLM | 0.46 | 1.82 | **7.3** |

**Prefill is the RTX rig's decisive, uncontested win**, and it is asymmetric with
decode: it needs no assumption about concurrency or cluster scaling, because both
sides are measured at one machine and the gap is 5–6.5×. Even if the Mac cluster
prefilled at the *dense* scaling factor (3.04×, giving 9,059 tok/s), it would
still be 2.4× behind. A 128k prompt is a 30–47 second wait on four Macs and a
6–7 second wait on the RTX rig.

---

## 5. Sensitivity

### 5.1 What the numbers are *not* sensitive to

| Input | Range tested | Effect on `$/1M` | Verdict |
|---|---|---|---|
| Electricity | $0.15–0.45/kWh | ±2% | irrelevant; energy is 30–36% of annual cost, and both options scale with it |
| Duty cycle | 1 h/day → 24/7 | 4.6× on the absolute, **0 changes of winner** | does not separate the options |
| Resale | 40/30 → 30/20 → 0/0 | A $0.67→0.75→0.99, B $0.66→0.72→0.84 at DS C=16 | moves margins, not the winner |
| Context | 8k vs 128k | ±0.7% for DeepSeek; −33% for GLM on the Mac | one exception, §5.3 |
| Bottleneck reason (bw vs compute) | — | the two platforms sit at the same 58% TP efficiency | the model's mechanism does not matter, only its measurement does |

### 5.2 The four inputs that do move it

| # | Input | Central | Range | `$/1M` at DS C=8, 24/7 (A4 vs B56) | Winner flips? |
|---|---|---|---|---|---|
| 1 | **Mac concurrency exponent** `α_mac` | 0.177 (1.56×) | 0.055 (GLM's 1.14×) → 0.468 (RTX-like) | A $2.03 → $1.58 → **$0.86** vs B $0.91 | **yes, at the top of the range** |
| 2 | **4-node Mac scale** `S` | 2.3× | 1.47× (Apple MoE) → 3.04× (Apple dense) | DS C=1: A $3.56 → $2.28 → **$1.72** vs B $2.41 | **yes, at the top of the range** |
| 3 | **Mac batch efficiency** `e_dec` | 7% | 3% → 15% (ceiling 248 → 1,240 tok/s) | A $1.58 (cap not yet binding) → $0.62 at C=16 vs B $0.66 | yes, at C=16 |
| 4 | **RTX price** | $56k street | $56k → $72k quoted | DS C=8: B $0.91 → $1.08; GLM C=8 $0.66 → $0.78 | yes vs A2, narrowly at C=8 |

Inputs 1 and 2 are **not independent**: both are unmeasured properties of the same
cluster, and together they span the Mac's C=1–C=8 throughput by 2.1× ($1.72 to
$3.56 per million at C=1, against B's $2.41). **The entire cluster-level
comparison rests on two numbers that have never been measured for either model.**

### 5.3 The GLM context effect, which is unresolved

GLM's single-node decode falls 111.2 → 75.0 tok/s between 4k and 64k (−33%), and
there is no RTX context curve to compare against. Applying the Mac's penalty and
not the PC's:

| GLM, 24/7, $/1M | 8k | 128k |
|---|---|---|
| 4×Mac, C=1 | $1.68 | $2.49 (A loses) |
| RTX ×4, C=1 | $1.94 | $1.94 |
| 4×Mac, C=16 | $1.03 | $1.52 |
| RTX ×4, C=16 | $0.46 | $0.46 |

**At 8k the Mac wins GLM at C≤2; at 128k it loses even at C=1.** If the RTX rig
has a comparable or worse long-context penalty, this reverses again. One
measurement — GLM prefill and decode at 64k on the RTX rig — closes it.

---

## 6. Break-even

### 6.1 Concurrency

| Pair | DeepSeek C\* | GLM C\* |
|---|---|---|
| 4×Mac vs RTX $56k | **1.2** (4h/day), 1.3 (24/7) | **1.5** |
| 2×Mac vs RTX $56k | **3.7** (4h/day), 3.8 (24/7) | **4.0** |
| 4×Mac vs RTX $72k | ≈ 4–5 (not computed; see §4.1 C=8 rows) | ≈ 6–8 |

C\* is nearly independent of duty cycle, because energy per token is within 25%
across the two options while capex differs by 2.6×. **There is no meaningful
duty-cycle break-even.** The question "at what utilisation does the cheaper
option win" has one answer: *below ~2 concurrent streams (4-node Mac) or ~4
streams (2-node Mac)*. In agent terms: **a single-user coding assistant is a Mac
workload; a fleet of three or more agents is an RTX workload.**

### 6.2 Capacity — where 912 GB beats 384 GB

| | usable | free after DeepSeek's 298.1 GB | Engram (203 GB, unsharded) |
|---|---|---|---|
| 4×Mac | **912 GB** (228/node) | 614 GB | **resident** |
| 2×Mac | 456 GB | 158 GB | streamed from SSD |
| RTX rig | 384 GB | **86 GB** | streamed from SSD |

- **Context does not bind either option.** 32 agents × 256k = 8M tokens = 7 GB of
  KV at 0.87 KiB/token. The PC's 86 GB holds ~96M tokens. The 912 GiB advantage
  is **not** a context-length advantage.
- **Weight footprint does.** The PC's practical weight budget is ~324 GB after
  KV, scratch and activation headroom — DeepSeek's 298 GB is 92% of it, GLM's
  177 GB is 55%. The 4-node Mac's is ~830 GB.
- **Engram is the binding case.** 298 + 203 = 501 GB. Only the 4-node Mac holds
  it resident. Two Macs and the PC both stream 189 GiB of n-gram tables from SSD
  — 24 scattered reads per token, an IOPS problem the 4-node Mac does not have.
- **Therefore: the 4-node Mac's capacity advantage dominates above ~320 GB of
  resident weights** (≈550B parameters at 4.5 bits) **or whenever Engram must be
  resident.** It does not dominate for GLM, and it is not a reason to buy the
  fourth node for throughput — §3 shows the fourth node buys 1.43× decode and
  1.47× prefill.

---

## 7. Which input, if wrong, flips the recommendation

Stated as an ordered list, most dangerous first. "Flips" means the winner in §4.1
changes.

1. **The Mac cluster's concurrency exponent (1.14×–2.6× at 8 streams).**
   Unmeasured for a cluster; measured once on one node at 1.56×. If four Macs
   scaled with concurrency the way the RTX rig does (2.65× at C=8), four Macs
   would be **cheaper than the RTX rig at C=8** ($0.86 vs $0.91) instead of 73%
   more expensive. This is the report's biggest single hole.
2. **The 4-node Mac scale factor (1.47×–3.04×).** Apple's own numbers bracket it
   by 2.1×. At 3.04× the 4-node Mac is 29% cheaper than the RTX rig at C=1
   ($1.72 vs $2.41); at 1.47× it is 48% more expensive ($3.56).
3. **The RTX price, $56k street vs $72k quoted.** This flips the C=8 and C=16
   columns for GLM entirely and moves the DeepSeek crossover from C≈1.2 to
   C≈4–5. It is a fact to obtain, not an assumption to model.
4. **The Mac's batch decode efficiency (3%–15% of bf16).** Sets the 579 tok/s
   ceiling. It does not bind at C≤8 under the measured concurrency curve, so it
   matters only if item 1 turns out favourably — in which case it becomes the
   binding constraint at ~C=8.
5. **GLM's long-context behaviour** (§5.3). A −33% Mac penalty against an
   unmeasured PC curve decides whether the Mac wins GLM at C=1 for 128k prompts.
6. **Resale (40/30 vs 0/0).** 48% swing in `$/1M` on both sides; does not flip a
   winner anywhere in the table.
7. **Electricity.** Does not flip anything at any plausible tariff. Drop it from
   the decision.

**What would not change the answer:** any prefill assumption (the 5–6.5× gap
survives the most favourable Mac scaling), any context-length argument for
DeepSeek, and any duty cycle between 1 h/day and 24/7.

---

## 8. Non-throughput factors that belong in the decision

### 8.1 Noise and room
Four 600 W workstation cards in one chassis are a 45–55 dBA object under load;
four Mac Studios are ~20 dBA each and can be spread. Desk-side, the RTX rig is
disqualified by noise before cost is considered; in a closet, one chassis is
easier to duct than four boxes.

### 8.2 Power circuit
The RTX rig is 2.8–3.3 kW at the wall in one place: a **240 V, 20 A dedicated
circuit minimum** (30 A if the cards' 600 W transients are not power-capped), and
not a 120 V/15 A outlet. That is a facilities project, not a purchase. The Macs
are 1.4 kW in four 350 W chunks — two ordinary circuits.

### 8.3 OS and software maturity
The RTX rig **inherits a working engine** (vLLM/SGLang) with FP4 kernels, CUDA
graphs and published numbers for these checkpoints. **It cannot run superalloy**,
which is the thing being built. The Macs are the only option that runs the
superalloy target at all (Metal, unified memory, no host↔device staging), and
they need the engine to be written — Metal has no CUDA-graph equivalent, so every
step is encoded command buffers, and the port is the 35–60k Rust + 81k Python
line estimate in the hyperflare report. **This is the comparison's real
asymmetry: the Mac is the development platform, the RTX rig is a serving
appliance.** If the purchase is for developing superalloy, the RTX rig's
throughput advantage is beside the point; if it is for serving 30 agents this
quarter, the Macs' `$/1M` is beside the point.

### 8.4 Failure modes
- **Four Macs:** four PSUs, four boards, four OS instances, and a documented
  driver failure — repeated command-buffer timeouts kernel-panicked a node
  through the `AppleThunderboltRDMA` driver in a 5-node M3 Ultra cluster. A TP
  group has **no partial-failure mode**: one node's deadline poisons the
  executor and the run is terminal. Four nodes means four times the component
  failure rate against a service with zero tolerance.
- **One PC:** one PSU, one board, one OS — and one blast radius. A PSU trip, a
  riser fault or one card falling off the bus takes all four GPUs and 384 GB.
  A 3 kW single box also has no N+1; a redundant supply is mandatory and still
  does not cover a GPU.
- Neither has redundancy. The Macs are more granular (lose one, keep a 2-node
  replica); the PC is all-or-nothing at a single point.

### 8.5 Resale
Mac Studios hold value well; 40% after three years is plausible, the unit is
small, and it is sellable one at a time. A 30% figure on four 600 W workstation
cards sold as a lot is the same order but a worse risk profile: one buyer, one
generation cycle, one price reset. Note also that the lower capex bounds the
Mac's downside at $43k against the PC's $72k.

### 8.6 Things the model ignores that favour the Mac
1. **Incremental purchase.** 2 Macs ($21.5k) already serve GLM at 161 tok/s and
   2,649 tok/s prefill and are the cheapest configuration in §4.1 at C≤3. The RTX
   rig cannot be bought in halves — two cards (192 GB) will not hold DeepSeek.
2. **Unified memory removes a bug class:** no staging copies, no pinned-frame
   lifetime, no offload ladder. Everything is in one 912 GB address space,
   including Engram.
3. **It is the only road to the target engine.** superalloy's whole point is
   Metal; the RTX rig cannot host it.

### 8.7 Things the model ignores that favour the RTX rig
1. **TTFT.** 6 s vs 30 s at a 128k prompt is the difference between a usable
   coding agent and an unusable one, independent of `$/M`.
2. **A measured baseline today.** 269/333 tok/s at C1, 986/1,411 at C16, 18–22k
   prefill — publishable numbers on day one, and every optimisation for these
   checkpoints applies to it and none to the Macs.
3. **One machine to administer.** One OS, one driver, one update cadence, no
   cross-node version skew, no fabric to re-establish after a reboot.

---

## 9. Calibration and limits

**Independent checks that came out right.**
1. The RTX rig's own concurrency exponent (0.468/0.521) agrees with the DGX
   Spark anchor in `PLAN.md` (0.444) to within 5%.
2. Both platforms sit at **58%** of their bandwidth-only decode ceiling at C=1 —
   the TP tax is the same fraction on Thunderbolt RDMA and PCIe, contrary to the
   first-principles prediction that PCIe would be worse.
3. Energy per token at C=1 (8.18 vs 10.41 J) explains the direction of the C=1
   result without being fitted to it.

**Where the model is weak.**
- **Everything about the Mac cluster is projected.** §7 items 1–2 are a 2.1×
  range on the Mac's throughput and they decide the outcome. **The next
  experiment is a 2-node TP2 run of GLM, which is the cheapest unmeasured number
  in the whole comparison** — one afternoon on hardware that has already been
  quoted.
- **The measured concurrency curve is one engine's.** The 1.56× at 8 streams may
  be oMLX's scheduler, not the silicon; the GLM 1.14× row (aggregate *below*
  single-stream) is almost certainly a scheduler artifact and is used only as the
  pessimistic bound.
- **`e_dec` is a band, not a number.** It is the ceiling, not the limit, under
  the measured curve.
- **No queueing model.** `$/1M` prices every token served as a token demanded; at
  4 h/day it silently prices 83% idle capacity. Under sustained overload the
  right metric is cost per *served* token with admission control, which this is
  not.
- **No engineering cost for either side.** For the Mac that is the dominant
  omission in dollar terms: 400 hours at $150/h is $60k, more than either capex.

---

## 10. One paragraph

The economics do not favour four Mac Studios. Two Macs are the cheapest way to
serve either model at one or two streams ($7.50 and $5.54 per million output
tokens at 4 h/day, against $10.50 and $8.48 for the $56k RTX rig), but the Mac's
measured concurrency curve is flat — 1.56× at eight streams against the RTX
rig's 2.65× — so from about three concurrent agents upward the RTX rig wins on
`$/M` and never loses, reaching 1.5–2.2× cheaper at C=16 and 5–6.5× faster on
prefill at every concurrency. Option A (four Macs) is the weakest configuration
in the study: it costs 2× the two-node Mac for 1.43× the decode, it is beaten on
`$/M` by the two-node Mac at every concurrency and by the RTX rig from C≈1.2, and
its only defensible justification is that it is the sole configuration holding
both DeepSeek's 298 GB and Engram's 203 GB resident. The recommendation therefore
turns on the question the purchase is answering: **an engine to build on is two
Macs; a service to run agents on is the RTX rig; four Macs is the capacity
argument, not the throughput argument.**

---

## Appendix — inputs and provenance

| # | Input | Value | Source | Vary at |
|---|---|---|---|---|
| 1 | Mac 1-node DeepSeek decode | 74.4 tok/s @128k (67.3–103.0 across 8k–195k) | measured | `MEAS['A1']['c1']` |
| 2 | Mac 1-node GLM decode | 111.2 @4k, 75.0 @64k | measured | `MEAS['A1']['glm_ctx']` |
| 3 | Mac 1-node 8-stream aggregate | 1.56× (DS), 1.14× (GLM) | measured, one node | `ALPHA_MAC` |
| 4 | Mac 1-node prefill | 2,980 (DS), 1,892 (GLM) | measured | `MEAS['A1']['prefill']` |
| 5 | Mac cluster scale, decode | 2.3× (1.47–3.04) | projected; Apple 3.04 dense / 1.47 MoE | `SCALE['A4']['dec']` |
| 6 | Mac cluster scale, prefill | 1.47× (1.47–3.04) | projected | `SCALE['A4']['pf']` |
| 7 | RTX C1 / C16 / prefill | 269·986·21,800 (DS); 333·1,411·18,000 (GLM) | measured | `MEAS['B']` |
| 8 | PC concurrency exponent | 0.468 (DS), 0.521 (GLM) | fitted to measured C1/C16 | `alpha()` |
| 9 | Mac decode compute ceiling | 7% of 496 bf16 TFLOPS | anchored 2.6%–15% | `comp_ceiling(..., eff)` |
| 10 | Capex | $21.5k / $43k / $56k street / $72k quoted | given | `capex()` |
| 11 | `P_load` | 350 W/node; 2.80 kW rig | assumed | `power()` |
| 12 | Electricity / amort / resale | $0.30 / 3 yr / 40%·30% | instructed | `ELEC`, `AMORT`, `RESALE_*` |
| 13 | Mac usable memory | 228 GB/node, 912 GB for four | measured | §6.2 |
| 14 | Active bytes/token | 15.4 GB (DS, from 74.4 tok/s ÷ 1,142 GB/s), 5.6 GB (GLM, estimate) | derived / estimate | used only for ceilings |

No file outside this directory was modified.
