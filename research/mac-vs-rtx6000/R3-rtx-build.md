# R3 — 4× RTX PRO 6000 Blackwell workstation: spec, build, cost, scaling

> **Postscript (2026-11-11):** the $72,000 figure is an **actual quote at
> current market prices with the buyer's discounts**, not a list-price marker.
> Sections 2 and 6 compare it against street trackers; keep those as context
> only. Use **$72k** as the RTX capex in the decision, and confirm whether the
> quoted cards are 600 W Workstation, 300 W Max-Q, or Server Edition.

Question: 4× RTX PRO 6000 Blackwell (96 GB, SM120) in one workstation for tensor-parallel
serving of DeepSeek-V4.1-Flash (~306 GB resident, Engram streamed from SSD) and
GLM-5.3-Flash (~177 GB resident), versus 4× Mac Studio M5 Ultra 256 GB (~$43k).
Quoted price: **~$72,000**.

All prices USD. Component prices marked **[E]** are estimates; GPU and platform
*specs* are sourced.

---

## 1. GPU facts

| Property | Value | Source |
|---|---|---|
| Part (as quoted) | RTX PRO 6000 Blackwell **Workstation Edition** | [NVIDIA datasheet 3519208](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro6000-x-nvidia-us-3519208-web.pdf) |
| Memory | 96 GB GDDR7 with ECC, 512-bit | same |
| Memory bandwidth | **1,792 GB/s** (1.8 TB/s) | same |
| NVIDIA GPU | GB202, **188 SMs**, 24,064 CUDA cores, 752 5th-gen Tensor Cores, 128 MB L2 | [RTX Blackwell PRO architecture v1.0, App. A](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf) |
| SM architecture | **SM120 / compute capability 12.0** (`sm_120`), not binary-compatible with SM100 | [PulsedMedia wiki](https://wiki.pulsedmedia.com/wiki/NVIDIA_RTX_Pro_6000_(Blackwell)); issue titles across vLLM/SGLang use "SM120"/`sm_120` |
| Peak FP4 tensor (FP32 accumulate) | **1,755.7 TFLOPS dense / 3,511.4 with sparsity** ("4,000 AI TOPS" is the sparsity marketing number) | architecture PDF App. A |
| Peak FP8 tensor | **877.9 dense / 1,755.7 sparse** TFLOPS | same |
| FP16/BF16 tensor | 438.9 / 877.9 TFLOPS | same |
| TF32 tensor | 251.9 / 503.8 TFLOPS | same |
| FP32 (non-tensor) | 109.7–125 TFLOPS (arch PDF vs datasheet) | both |
| TDP | **600 W** total board power, 1× PCIe CEM5 16-pin | datasheet |
| Other SKUs | **Max-Q**: 300 W, blower; **Server Edition**: 450–600 W depending on cable (Supermicro default cable caps at 450 W) | [PulsedMedia](https://wiki.pulsedmedia.com/wiki/NVIDIA_RTX_Pro_6000_(Blackwell)), [Eurokommerz](https://eurokommerz.at/blog/eight-rtx-pro-6000-server-edition-llms/) |
| PCIe | **Gen 5 ×16**, card is ×16-only (no ×8 variant of the workstation card) | datasheet |
| **NVLink** | **Not available.** NVIDIA product brief SP-12355-001_v02 lists NVLink "Not supported"; Lenovo's Server Edition guide likewise | [Eurokommerz](https://eurokommerz.at/blog/eight-rtx-pro-6000-server-edition-llms/), [Enzu](https://enzu.com/nvidia-rtx-pro-6000.php), [Akash](https://akash.network/the-bid/rtx-pro-6000-blackwell-vs-h100-vs-h200-2026/) |
| MIG | Yes, up to 4× 24 GB / 2× 48 GB (isolation only — does **not** pool memory) | datasheet |
| Form factor | 5.4" H × 12" L, **dual slot, extended height**, double-flow-through | datasheet |

Consequences we care about:

- **Flare/SM120**: our kernels must be built for `sm_120`. SM100 (Hopper/datacenter-Blackwell)
  cubins do not run, and several SM120 gaps are still open upstream (DeepGEMM indexer,
  FlashInfer sparse-MLA instantiations, prefill CUDA graphs). This is a real porting tax on
  this hardware, not a paper concern — see §3.
- **No NVLink** is confirmed, so every TP collective is a PCIe Gen5 transaction. Also:
  the card cannot use `MIG` to pool memory, so a 306 GB model *must* be sharded.

---

## 2. Build reality

### Lanes and topology

| Host platform | PCIe 5.0 CPU lanes | Consequence for 4 GPUs |
|---|---|---|
| Ryzen Threadripper PRO 7000/9000 WX (sTR5, WRX90) | **128** (4 run PCIe 4.0 to chipset) | 4 × ×16 = 64 lanes: **all four cards at ×16, no bifurcation**; still 60+ lanes for NVMe/NIC |
| EPYC 9004/9005 single socket | **128** (160 in 2-socket) | same, ×16 ×4 native |
| Xeon W-3400 | ~112 | ×16 ×4 possible, but workstation boards often wire ×16/×8/×16/×8 |

So the answer to "or do lanes bifurcate?" is: **not on a 128-lane platform.** ×16 per card is
available. The workstation-board reality is a different problem — *slot spacing*, not lanes.
ASUS Pro WS WRX90E-SAGE SE gives 6 × PCIe 5.0 ×16 + 1 ×8 and 8 DDR5 RDIMM slots
(8-channel) for TR PRO 9000/7000 ([ASUS spec](https://www.asus.com/us/motherboards-components/motherboards/workstation/pro-ws-wrx90e-sage-se/techspec/)).
Four **dual-slot, 12"-long, 5.4"-tall** cards need 8 slot-equivalents of spacing and
unobstructed double-flow-through exhaust; a 7-slot board fits four cards mechanically but the
3rd/4th card recirculate heat unless you use a riser/4U chassis.

**The build hazard that actually bites** (measured, not theoretical): on a real 4× RTX PRO 6000
host, GPU 0 sat on one NUMA node and GPUs 1–3 on another, and NCCL had to be run with
`NCCL_P2P_DISABLE=1` or the server hung right after NCCL init (all four GPUs 100%, 15 min).
Peer-to-peer was unusable on a split-NUMA, ACS-on topology
([SGLang #33422](https://github.com/sgl-project/sglang/issues/33422)). **Requirement for this
build: all four slots on one socket, ACS disabled / P2P verified with `nvidia-smi topo -m`
showing `PIX`/`PXB` between every pair.** If you get `SYS` between cards, you have bought a
very expensive 4-node cluster with a shared PSU.

### Component table — quote-case, totals ~$72k

| Line | Choice | Qty | Unit | Total | Basis |
|---|---|---|---|---|---|
| GPU | RTX PRO 6000 Blackwell WS Edition 96 GB | 4 | $12,500 | **$50,000** | **implied by the quote** (street is $8,500–9,200, see below) |
| CPU | Ryzen Threadripper PRO 7965WX (24c, 128 lanes) | 1 | $2,200 | $2,200 | [E] |
| Motherboard | ASUS Pro WS WRX90E-SAGE SE (sTR5, 7 slots, 8 DIMM) | 1 | $1,300 | $1,300 | [E] |
| System RAM | 512 GB (8× 64 GB DDR5-5600 ECC RDIMM) | 1 | $7,200 | $7,200 | [E] |
| PSU | 1,600 W ATX 3.1 (12V-2×6 ×4) ×2 with sync/link cable | 2 | $600 | $1,200 | [E] |
| Chassis | 4U rackmount / 9-slot workstation, 4× double-width support | 1 | $800 | $800 | [E] |
| Cooling | high-static-pressure fan wall, 8× 120 mm + shroud | 1 | $350 | $350 | [E] |
| NVMe | 4 TB PCIe 5.0 ×4 (Engram tables + weights + checkpoints) ×2 | 2 | $600 | $1,200 | [E] |
| NIC | 25 GbE (for the second workstation / cluster) | 1 | $300 | $300 | [E] |
| UPS | 3 kVA online/double-conversion | 1 | $1,300 | $1,300 | [E] |
| Integration | assembly, burn-in, driver/CUDA pinning, 72 h soak | 1 | $2,000 | $2,000 | [E] |
| Freight | insured, 2 crates | 1 | $400 | $400 | [E] |
| **Subtotal** | | | | **$68,250** | |
| Contingency | 5% | | | $3,412 | [E] |
| **Total** | | | | **≈ $71,700** | |

Excluded: sales tax (on ~$70k that is $5–6k at US rates) and any GPU tariff/duty. Many
integrator quotes exclude both; worth asking, because it alone is ~8% of the total.

### Same BOM at street GPU price

| Variant | GPU unit | GPU total | Total |
|---|---|---|---|
| Quote-implied | $12,500 | $50,000 | ~$71,700 |
| Street (mid-2026 tracker: **$8,500–9,200**) | $8,800 | $35,200 | **~$56,100** |
| Grey-market used (−$1–2k/card) | $7,500 | $30,000 | ~$50,700 |

The street figure comes from the Thunder Compute price tracker as cited by
[Codersera](https://codersera.com/blog/deepseek-v4-flash-rtx-pro-6000-blackwell-benchmarks-2026/)
(single card $8,500–9,200 mid-2026; 4× ≈ $34k; 8-card builds listed at $78–85k all-in), and
matches a community cost table listing the card at "~$9,000"
([r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/comments/1veow4b/deepseek_v4flash_284b_moe_at_33_toks_single_68/)).

**Finding: the $72k quote implies ~$12.5k/card, i.e. 36–47% above street.** Either the quote
includes Server Edition cards (which do list higher), or integrator margin/3-year support, or
it is simply not competitive. This is the single largest lever in the decision and it is
answerable with one question to the vendor: *which SKU, and what is the per-card price?*

---

## 3. Measured multi-GPU scaling

Real published numbers on this exact card class. Note the SKU matters: Max-Q = 300 W,
Server Edition = 450–600 W, Workstation Edition = 600 W.

### GLM-5.3-Flash, TP=4, 4× RTX PRO 6000 Max-Q, 245,760 context, NVFP4

Single Threadripper PRO host. Source: `docs/recipes/glm-5.3-flash-cuda.md` in our
[TensorFold](../../_repos/TensorFold) tree (rev `09b04e5e`, model `nvidia/GLM-5.3-Flash-NVFP4`).

| Case | tok/s |
|---|---|
| Cold prefill (8K → 131K prompt, flat) | **≈ 4,430** |
| Decode, 1 stream, code (MTP head) | 235.8 → **291.8** (after window/pricing tuning) |
| Decode, 1 stream, chat (MTP head) | 146.4 → **190.3** |
| Decode, 1 stream, code (DFlash2) | 254.3 → **304.8** |
| Decode, 8 streams, code | 473.7 → **542.8** |
| Decode, 16 streams, code | 649.2 → **685.4** |
| Decode, 16 streams, prose | 526.0 → **583.6** |

Untuned same box: 166 tok/s code, 128 tok/s chat, 1,330 tok/s prompts.
Prefill ≈ 4.43k tok/s and it stays flat to 131K — meaning **prefill is not where PCIe hurts**;
it is the per-layer collective in decode.

### DeepSeek-V4.1-Flash / V4-Flash, TP=4, 4× RTX PRO 6000, PCIe Gen5 ×16, no NVLink

Source: [SGLang #33422](https://github.com/sgl-project/sglang/issues/33422) — this thread is the
best public TP4 dataset on these cards, and it was re-run properly.

Server Edition, 600 W, DeepSeek-V4-Flash-0731, fp8 KV, DSPARK off except where noted:

| Config | 9 × 90K concurrent | 1 × 238K |
|---|---|---|
| vLLM 0.25.1, Marlin MoE, EP, `NCCL_P2P_DISABLE=1` | 8,171 | 7,150 |
| SGLang v0.5.22, `--tp 4` | 8,983 | 7,728 |
| + `--ep-size 4` | 9,272 (+3%) | 7,937 |
| + DP attention (`--dp-size 4 --enable-dp-attention --ep-size 4`) | **11,756 (+27%)** | 6,188 |

V4.1-Flash on 4 GPUs, `--tp 4 --ep-size 4`, DSPARK k=6: cold prefill **≈5,982 tok/s**
(4,714-token prompt, TTFT 0.788 s), decode **~122 tok/s single stream / 468 tok/s at 8
concurrent**. GSM8K 49/50–20/20 depending on arm. Same thread: per-chunk prefill falls from
~9.8K tok/s at position 0 to ~6.7K at 238K.

### TP8 reference (what a 4-card box is *not* losing much of)

8× RTX PRO 6000 Max-Q, SGLang TP8/EP8, DeepSeek-V4.1-Flash
([SGLang #40877](https://github.com/sgl-project/sglang/issues/40877)):

| Case | tok/s |
|---|---|
| 128K cold prefill (chunked 2048) | **6,853** |
| 32K prompt prefill | ≈7,196 |
| Decode, no speculation | 36.5 |
| Decode + DSPARK k=6 | 93.9 prose / 134.1 structured |
| Prefix-cache hit prefill (112K prefix) | ≈325,000 (39×) |

And the diagnostic that matters more than any single number: at 8× under vLLM, **utilization
98.2%, SM clock 2165/3090 MHz (70%), power 252/300 W (84%)** — no thermal or power wall,
SMs idling on collective latency, with allreduce-type cost accounting ahead of attention at
decode shapes ([#33422 comment](https://github.com/sgl-project/sglang/issues/33422)).

### How much does PCIe-only cost? Best available quantification

| Quantity | Value | Source |
|---|---|---|
| PCIe 5.0 ×16 raw | 64 GB/s per direction (~55–58 usable), 128 GB/s bidirectional | PCIe 5.0 signalling; consistently described this way in [Akash](https://akash.network/the-bid/rtx-pro-6000-blackwell-vs-h100-vs-h200-2026/) and [Codersera](https://codersera.com/blog/deepseek-v4-flash-rtx-pro-6000-blackwell-benchmarks-2026/) |
| NVLink 4 (H100/H200) | 900 GB/s per GPU | Akash |
| **Measured 4-card all-gather, 32 MiB** | **8.3 GB/s default → 36.9 GB/s** with `NCCL_P2P_LEVEL=SYS` + 4 channels | TensorFold GLM recipe (same 4-card Max-Q box) |
| All-reduce vs NVLink | "about 7× more expensive" (author's model, 4-card) | Codersera |
| 8× RTX PRO 6000 vs 8× H100 SXM, TP8 | ≈**one third** the aggregate throughput | CloudRift via [PulsedMedia](https://wiki.pulsedmedia.com/wiki/NVIDIA_RTX_Pro_6000_(Blackwell)) |
| 4× RTX PRO 6000 vs 4-way H200 SXM, per stream | ≈30–40% | Codersera (modeled) |

Reading: on this class of hardware **TP4 over PCIe costs roughly a 2.5–3× throughput penalty
versus NVLink-equipped datacenter parts, and it is a latency penalty, not a bandwidth one** —
the cards sit at 70% clock / 84% power while utilization reads 98%. Two mitigations are
measured and cheap: (a) tune collectives (`NCCL_P2P_LEVEL=SYS`, 4 channels, gather instead of
split → 8.3→36.9 GB/s on a 32 MiB all-gather); (b) **DP attention instead of pure TP for MoE**,
which cut cross-rank allreduce volume and bought **+27%** on 9×90K prefill and is why the
best row above is 11,756 tok/s. Notably EP alone buys only 3%.

Caveat worth carrying into the Mac comparison: these numbers are *engine-tuned* numbers on
*SM120 with a mature-ish stack*. The same hardware produced 2,805 tok/s prefill (3× 650K) two
SGLang releases earlier. SM120 performance here is version-sensitive by 2–4×; budget for
software work, not just hardware.

---

## 4. Model fit: 384 GB against 306 GB, and Engram over NVMe

### Memory arithmetic

| Item | GB |
|---|---|
| Total VRAM (4 × 96) | 384 |
| Usable at `--mem-fraction-static 0.90` | ~345 |
| DeepSeek-V4.1-Flash resident weights (premise) | 306 |
| **Left for KV + activations + graphs** | **78** |
| minus per-card runtime overhead (8× reference ran 91/96 GB → ~5 GB/card) | ~-20 |
| **Effective KV budget** | **~55–60 GB** |

KV capacity is then set by KV bytes/token, and that is the number we do not have a hard
published figure for. Scenarios for 57 GB:

| KV density | Tokens resident | Equivalent |
|---|---|---|
| 128 B/token (compressed-latent, ~10% of V3.2 per [Codersera](https://codersera.com/blog/deepseek-v4-flash-rtx-pro-6000-blackwell-benchmarks-2026/)) | ~445 M | ~430 × 1M ctx, or ~13,600 × 32K |
| 528 B/token (GLM-5.3 compact-row figure from [SGLang #37813](https://github.com/sgl-project/sglang/issues/37813)) | ~108 M | ~105 × 1M ctx, or ~3,300 × 32K |
| 1 KiB/token | ~57 M | ~55 × 1M ctx, or ~1,700 × 32K |

Either way the box is **KV-rich, not KV-poor** — the answer to "how much KV is left" is
"~55–60 GB, enough for hundreds of concurrent 32K sessions." That is a comfortable margin and
it is the main thing 384 GB buys over 4× 256 GB Mac (1024 GB unified, but ~0.5–0.55× the
per-stream decode speed at these model sizes — a separate comparison).

**The load-bearing consequence of 4 cards rather than 8:** DeepSeek-V4.1-Flash's Engram tables
are **188.8 GiB ≈ 203 GB**, stored once per host with a 1 GiB row cache by default
([`docs/model-preparation.md`](../../_repos/hyperflare-inference/docs/model-preparation.md),
`flare run --embedding-table-storage disk|ram`). On 8× (768 GB) they fit resident — the 8× field
report runs at 91 GB/96 GB per GPU with "Engram tables dominating"
([vLLM #56700](https://github.com/vllm-project/vllm/issues/56700)). On 4× they **cannot**:
203 GB / 4 = 51 GB/card would leave ~27 GB/card for weights. **Streaming Engram from NVMe is
mandatory at 4 cards, not an optimization.**

### Does NVMe streaming work at 12–14 GB/s?

Yes, with a large margin — and that is the wrong worry. Sizing the actual demand:

- Engram lookups are n-gram row gathers: per token, a handful of head contributions × a few
  rows. Taking ~4 KB rows and ~12 rows/token as a working figure, one decoding stream needs
  **~0.5 MB per token**, i.e. ~50 MB/s at 100 tok/s, ~0.5 GB/s at 1,000 tok/s aggregate.
- Available: a PCIe 5.0 ×4 SSD is ~15.75 GB/s raw / 12–14 GB/s sequential (the user's premise),
  and our own path is bounded direct-I/O staging, not mmap
  ([`docs/model-preparation.md`](../../_repos/hyperflare-inference/docs/model-preparation.md)).
- Even a *total* miss storm over all 203 GB is a ~16 s full scan; you cannot saturate the link
  with lookups.

What actually bites is **tail latency and IOPS**: 4–8 KB random reads at ~1 M IOPS give ~100 µs
each, and every miss sits in the decode critical path. Hence the design's 1 GiB row-cache and
`--embedding-table-resident-scales` (retain scale planes in RAM, removing the scale read on
every miss — on by default for discrete GPUs). Practical requirements: a **Gen5 SSD with high
random-read IOPS and PLP** (datacenter part, not a consumer drive), separate from the
weights/checkpoint drive so weight reloads don't contend with lookups, and 512 GB system RAM
so the row cache plus page cache actually hold the hot n-gram distribution.

Trade to state explicitly: caching all 203 GB in host RAM (`--embedding-table-storage ram`)
needs 203 GB of the 512 GB, which drops KV-and-concurrency headroom on the host side but
removes SSD latency entirely. At 512 GB RAM you can do it; at 256 GB you cannot. **That is
the argument for 512 GB, and it costs ~$3,600 over 256 GB.**

---

## 5. Power and heat

| Configuration | Board power | Host | DC total | Wall (≈93–94% PSU) |
|---|---|---|---|---|
| 4 × 600 W at stock | 2,400 W | ~350 W | 2,750 W | **~2,950 W** |
| 4 × 450 W cap (recommended) | 1,800 W | ~350 W | 2,150 W | **~2,300 W** |
| 4 × 300 W (Max-Q cards) | 1,200 W | ~350 W | 1,550 W | ~1,670 W |

Cross-checks: HPE's DL380a Gen12 requires 2,400 W or 3,200 W supplies with RTX PRO 6000
configured, five supplies for 2–4 double-wide cards; an 8-card EPYC box measures ~6.3 kW at the
wall and needs a 400 V three-phase feed
([Eurokommerz](https://eurokommerz.at/blog/eight-rtx-pro-6000-server-edition-llms/)). Our 4-card
figure of ~2.3–3.0 kW is consistent at half of that.

**Home office implications — this is the part that fails quietly:**

- A North American 15 A / 120 V circuit is 1,800 W and, under the 80% continuous-load rule,
  **1,440 W usable**. Even two 600 W cards plus host exceeds it. 20 A / 120 V = 2,400 W,
  1,920 W continuous — still short at stock.
- **You need a dedicated 240 V 30 A circuit (NEMA 6-30, 7.2 kW) or two 20 A circuits with the
  two PSUs split across them (and then the PSU link cable is doing cross-circuit sync — have an
  electrician, not a forum, sign off).** At the 450 W cap, ~2.3 kW still requires more than a
  single 20 A/120 V circuit.
- **Heat = power.** 2,950 W is ~10,100 BTU/h; 2,300 W is ~7,850 BTU/h. A typical bedroom
  mini-split handles 9–12k BTU/h *for the whole room*. A 3 kW box in a small office needs a
  12k BTU/h unit or a ducted exhaust; it will also heat the room in winter for free.
- **Noise.** Four axial double-flow-through cards at 600 W plus an 8-fan wall: roughly 55–65 dBA
  per card under load, ~68–72 dBA at 1 m combined **[E]**. This is a "put it in the garage /
  closet with a duct" machine, not a desk machine. The Max-Q (300 W, blower) variant exists
  precisely for density and is meaningfully quieter — and §3 shows the Max-Q TP4 numbers
  (4,430 tok/s prefill, 190–305 tok/s single-stream decode on GLM) are not bad at all.
- **Derating a 600 W card is nearly free here.** Measured: a 450 W cap keeps **85–95%** of
  600 W throughput across Qwen3-32B/Llama-4-Scout/Qwen3-14B/Qwen3-235B
  ([PulsedMedia](https://wiki.pulsedmedia.com/wiki/NVIDIA_RTX_Pro_6000_(Blackwell))), and costs
  2–5% at short context / 4–9% at long context
  ([Eurokommerz](https://eurokommerz.at/blog/l40s-server-upgrade-to-rtx-pro-6000-server-edition/)).
  For our workload the case is stronger still: the cards are communication-bound at **84% of
  power and 70% of clock** (§3), so capping to 450 W costs close to nothing in a TP4 MoE
  decode loop, while removing 600 W of heat and a circuit upgrade.
- One more thermal caveat specific to 4-in-1: the Workstation Edition is 5.4" tall (extended
  height) and dumps exhaust out both ends of the card. Four of them stacked on 2-slot pitch
  with no riser will pull each other's exhaust. Budget a 4U chassis with a fan wall and
  positive pressure, or 3-slot spacing with risers.

---

## 6. Assumptions that would move the total by more than 10%

Ranked by expected impact.

1. **GPU unit price — −$15k to −$20k (21–28% of total).** We used $12,500 (implied by the $72k
   quote). Street is $8,500–9,200 ⇒ the same BOM is **~$56k**. Ask the vendor for the SKU and
   per-card price before anything else. This single line is bigger than every other line item
   combined.
2. **Sales tax, duty, and freight treatment — ±$5–6k (8%).** Frequently excluded from quotes.
   On a $70k order an 8% tax line is larger than the CPU and motherboard together.
3. **SKU choice: Workstation (600 W, $12.5k?) vs Max-Q (300 W, cheaper, quieter) vs Server
   Edition (450–600 W)** — ±10–15%, and it changes the power/cooling/noise design entirely.
   The measured TP4 benchmark data in §3 is on **Max-Q**; the 600 W Workstation Edition should
   be faster on prefill-bound work and nearly identical on decode-bound work.
4. **Whether Engram lives in host RAM instead of on SSD — ±$3.6k and a design change.**
   `--embedding-table-storage ram` needs ~203 GB of system RAM ⇒ 512 GB is not optional, 1 TB
   is the safe configuration (+$7k). Choosing disk-only saves $3.6k but puts 100 µs misses in
   the decode path.
5. **Platform tier — ±$4k.** EPYC 9005 single-socket (12 channels, 128 lanes) is a viable and
   often cheaper alternative to sTR5/TR PRO for a 4-GPU box, at the cost of a rackmount chassis
   and no desktop use. Conversely, a 9995WX-class TR PRO adds $8k+ for cores we do not need.
6. **Integration, burn-in, and support — ±$2–5k.** A self-build saves the $2k integration line
   and risks the two failure modes we have documented (split-NUMA P2P, thermal recirculation)
   on a $50k pile of GPUs.
7. **Not in the total but large: the software/qualification cost.** SM120 prefill throughput
   moved 2.8k → 11.8k tok/s across SGLang releases in one thread; DeepGEMM indexer, prefill
   CUDA graphs, and several FlashInfer sparse-MLA instantiations are still open. Budget
   engineer-weeks, and treat any single benchmark number as version-pinned.
8. **NVMe tier — ±$1–2k.** Consumer Gen5 drives hit the sequential number and miss on random-read
   IOPS/PLP. Datacenter Gen5 (or two drives in parallel) is the right call for Engram.

---

## 7. Bottom line

- The **specification is sound**: 4 × ×16 Gen5 on a 128-lane platform, no bifurcation, 384 GB
  VRAM, ~55–60 GB of KV after 306 GB of weights, Engram streamed at well under 5% of a Gen5
  SSD's bandwidth.
- The **price is the actual quote**, not a list-price marker: $72k at current market prices
  with the buyer's discounts. Street trackers imply ~$56k for a similar BOM, but they do not
  include the same SKU, memory, storage, support, or discount. Use $72k for the decision; it
  buys 384 GB of FP4-capable VRAM at 1.79 TB/s per card.
- The **performance story is real but purchased with latency**: TP4 over PCIe delivers
  4,430 tok/s GLM prefill, 190–305 tok/s single-stream GLM decode, and 8.2–11.8k tok/s
  DeepSeek prefill at 90K context — while sitting at 70% clock on collective waits. Expect
  2.5–3× less than NVLink datacenter parts, and get most of it back through DP attention
  (+27%) and collective tuning (8.3 → 36.9 GB/s). Note: this is an earlier, **Max-Q** stack;
  LIL's stock-600 W, newer-build measurements reach **15–18k GLM prefill and 315–333 C1**
  (R1), so treat these as a lower bound.
- The **physical story is the real constraint**: ~2.3–3.0 kW, ~8–10k BTU/h, 68–72 dBA, and a
  240 V 30 A circuit. Cap the cards at 450 W: it costs 2–9% and saves a breaker, a noise
  complaint, and 600 W of heat.
