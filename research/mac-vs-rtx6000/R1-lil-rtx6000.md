# R1 — Local Inference Lab: measured RTX PRO 6000 numbers

Scope: what 2× and 4× RTX PRO 6000 Blackwell actually deliver on the two target
models, from the Local Inference Lab wiki and their public benchmark database.
No projections here; every number is a recorded run.

Sources:

- Wiki clone at `research/mac-vs-rtx6000/wiki`, commit `e61a154`
  (2026-11-10 daily summary), `origin=https://github.com/local-inference-lab/rtx6kpro`.
- Public benchmark DB: 386 runs, facts_version 4, fetched 2026-11-11 from
  `https://docker.local-inference-lab.ai/api/bench/runs`.
  Run pages are `https://docker.local-inference-lab.ai/bench/runs/<id>`.

The DB is community-submitted. Each run carries `comparable`, `integrity`
(`stock` / `modified` / `unknown_image` / `unverified`), `power_w`, `variant`,
`build`, `tp`, `dcp`, `spec`, `kv_tokens`. I only use `comparable=true` and
`integrity=stock` for headline rows, and give both the median and the best run
because spread between builds is large.

**User-supplied anchor (2026-11-11):** DeepSeek-V4.1-Flash on **4× RTX PRO 6000
Max-Q (300 W) on Flare** runs **320+ tok/s single stream and ~12k tok/s
prefill**. That is the highest C1 for this model on any RTX SKU here, and it is
lower prefill than the 600 W vLLM runs below. It is not in the LIL DB. Treat the
SKU split as the headline: **Max-Q = ~320 C1 / 12k prefill; Workstation 600 W =
~269 C1 / 21.8k prefill** on the same model with different engines.

---

## 1. Card variants (this matters more than the headline)

| Variant | TDP | Notes | Relative to 600 W stock |
|---|---:|---|---|
| Workstation Edition | 600 W | dual-slot blower/flow-through | baseline |
| Server Edition | 450–600 W | passive, cable-dependent cap | ~same |
| Max-Q | 300 W | dense/quiet | ~96% C1 decode, ~70% at C64 |

Measured in the wiki (`hardware/gpu-configs.md`): power-capping 600 W → 300 W
costs ~4% single-user, ~30% at 64 concurrent; 500 W is within noise of 600 W.
The Max-Q SKU can take a GDDR7 memory-clock offset, which is why several Max-Q
runs in the DB are faster than stock 600 W runs at the same nominal power.

Consequence: quoted numbers are meaningless without the SKU. The archived
curated table below is on **Max-Q**; the current public DB peak is on **600 W
Workstation** cards.

---

## 2. GLM-5.3-Flash, 4 GPUs, TP4/DCP1

### Curated wiki figures

| Source / condition | C1 | C8 aggregate | 32K prefill | Notes |
|---|---:|---:|---:|---|
| Stock Workstation 600 W, R35 → wheel image, MTP3 | 247.12 → **249.33** | 872.67 → **875.86** | 15,332 → **15,580** | archived 2026-09-19 guide |
| Stock Workstation 600 W, DFlash2 K7 | 211.23 → **219.83** | 673.26 → **717.84** | 15,538 → **15,734** | same |
| Max-Q 300 W + VRAM OC, MTP3 | **281.3** | **897.6** | **13,816** | current page, 5×30 s warmed |
| Max-Q 300 W + VRAM OC, DFlash2 K7 | **229.0** | **702.6** | **13,955** | same |

Startup-to-startup spread on the Max-Q box: MTP3 C1 265.7–277.0, DFlash2
212.9–225.2. So quote ~±5%, not three significant figures.

### Public DB peak, 600 W Workstation, TP4, MTP3

Run `Vsw9dXTr0l2f`, build `karmic-kraken-beta-20261005`, checkpoint
`GLM-5.3-Flash-NVFP4-MXFP8-CSF-QAD`, 4× 600 W, DCP1, 32 seqs, 7,012,113 KV
tokens, Threadripper PRO 9985WX, node-local CPU root ports, `force_a16=true`.

| Metric | Value |
|---|---:|
| C1 decode @ 0 ctx | **333.2 tok/s** |
| C1 decode @ 64K | **333.2 tok/s** |
| C1 decode @ 128K | **323.4 tok/s** (97% of 0 ctx) |
| C8 aggregate @ 0 ctx | 1,033.7 tok/s |
| C8 aggregate @ 64K | 963.1 tok/s |
| C16 aggregate @ 64K | 1,433.2 tok/s (89.6 tok/s/user) |
| Prefill 32K | **18,045 tok/s** |
| Prefill 128K | **17,467 tok/s** |

Near-identical run `dVXilts0-7ie`: C1 330.9, C1@128K 322.9, C16@0 1,498.1,
C16@128K 1,385.4, prefill 18,028 / 17,444. That is the strongest stock
GLM-5.3 configuration in the public DB.

### Robustness across stock 600 W TP4 MTP runs

9 runs: median C1 315.4, C1@128K 303.1, C16@0 1,410.9, C8@0 1,005,
prefill 15,179 / 14,945. Best 333.2. Worst 233.3 (a lower-tuned
NVFP4-MXFP8 image at 4.8k prefill).

### TP2 — two cards, 192 GB

| Condition | C1 | C1@128K | 32K prefill |
|---|---:|---:|---:|
| 2× 600 W Workstation, MTP3 | **222.6** | 213.8 | **13,924** |
| 2× 600 W Workstation, MTP3 (second run) | 186.6 | 175.6 | 12,810 |
| 2× Max-Q 300 W, MTP3 | 178.9 | 167.6 | 9,307 |

Two cards hold 192 GB; GLM-5.3 resident is ~177 GB, so this fits with little KV
headroom (the runs above record no C16 cells). TP2 at 600 W keeps ~67% of TP4
C1 and ~77% of TP4 prefill — the model is compute-light enough that PCIe TP
scaling is good.

---

## 3. DeepSeek-V4.1-Flash, 4 GPUs, TP4/DCP1

### Curated wiki figures, stock Workstation 600 W

| Condition | C1 | C8 aggregate | 32K prefill | KV tokens |
|---|---:|---:|---:|---:|
| Community R38 → wheel image, DSpark K7 | 250.87 → **256.59** | 808.17 → **830.82** | 20,079 → **20,234** | 4,714,406 |
| Same, indexed PCIe plan lookup | 254.92 | 799.57 | 20,577 | 4,763,329 |
| Max-Q 300 W + VRAM OC, DSpark K7 | **249.1** | **805.5** | **17,982** | 4,727,748 |

### Public DB peak, 600 W Workstation, TP4, DSpark K7

Run `mi_DaHLVPf5y`, build `karmic-kraken-beta-20261001`, checkpoint
`deepseek-ai/DeepSeek-V4.1-Flash`, 4× 600 W, DCP1, 32 seqs, **9,670,727 KV
tokens**, Threadripper PRO 9985WX.

| Metric | Value |
|---|---:|
| C1 decode @ 0 ctx | **269.3 tok/s** |
| C1 decode @ 64K | 274.7 tok/s |
| C1 decode @ 128K | **270.5 tok/s** (flat) |
| C8 aggregate @ 0 ctx | 908.8 tok/s |
| C8 aggregate @ 64K | 894.0 tok/s |
| Prefill 32K | **21,779 tok/s** |
| Prefill 128K | **20,198 tok/s** |

Median of 26 comparable stock 600 W TP4 DSpark runs: C1 239.2, C1@64K 236.9,
C1@128K 232.75, C16@0 986, C8@0 811.4, prefill 18,380 / 17,395. Best C16@128K
in a stock run is 1,244 (run `BBTEQRQETqQm`, C1 269.3, prefill 20,969).

Caveats specific to this model:

- The DB's fastest DS4.1 row (`5tFynzISBXWN`, C1 290.3, C16@0 1,607) is
  `integrity=unknown_image`, `comparable=false`; it is not a clean reference.
- The `*-abliterated-native-overnight` checkpoints run at 300–400 W with
  `spec=off` and still post 287–304 C1. Those are different checkpoints and
  builds, not a controlled spec ablation.
- No run in this DB reports Disk-Engram vs RAM-Engram separately except via
  the build notes; the curated wiki says the 4× numbers are RAM Engram.
- 9.67M logical KV tokens is a server-wide pool, not a per-request context
  limit. It comfortably covers 256K × 8 concurrent (2.1M) with room to spare.

---

## 4. Context flatness

The hard requirement is decode flatness, and this is where the RTX numbers are
strong:

| Model | C1 @0 | C1 @64K | C1 @128K | Retention @128K |
|---|---:|---:|---:|---:|
| GLM-5.3 (best stock) | 333.2 | 333.2 | 323.4 | 97% |
| DeepSeek-V4.1 (best stock) | 269.3 | 274.7 | 270.5 | 100% |
| Qwen3.5-397B (4×, MTP5, wiki) | 152 | — | 130 @ ~128K | ~86% |

The flat line is bought by compressed/indexed attention plus a 4M–10M token KV
pool, not by luck. Any Mac projection that assumes flat decode has to reproduce
those two mechanisms, not just the weight bytes.

C16 at long context is the weaker cell: GLM 1,385 aggregate at 128K vs 1,498 at
0 (92%); DS 1,244 at 128K vs ~1,000 at 0 across the wider set. Aggregate
throughput holds because per-user decode falls while the batch grows.

---

## 5. Speculation is part of these numbers

All headline GLM figures use MTP3 (draft_tokens=3); all DeepSeek figures use
DSpark K7 (`draft_tokens=7`). These are **emitted tokens**, not kernel rates.
GLM's C1 verifier rate is 112 steps/s for MTP3 and 87.6 for DFlash2; the
difference between 281 emitted and 112 verifier steps is the acceptance gain.
When superalloy is compared like-for-like, compare against no-spec reactor
rates or implement equivalent speculation.

There is no clean no-spec stock TP4 row for either model in the DB, so the
speculation multiplier cannot be derived from this dataset alone. Do not quote
"RTX does 333 tok/s" without the MTP3 qualifier.

---

## 6. Reconciliation with the earlier corpus

- The curated stock table (249 GLM / 257 DS) and the DB peak (333 GLM / 269 DS)
  are different builds: R35 wheel image 2026-09-19 vs Karmic Kraken beta
  20261005. The 34% GLM jump is a build/checkpoint/tuning delta, not a
  measurement disagreement.
- The Max-Q curated table (281 GLM / 249 DS) is the *quiet, dense* SKU. The
  600 W Workstation card adds ~18% GLM C1 and ~30% GLM prefill in the DB.
- TensorFold's 4× Max-Q GLM recipe (4,430 prefill, 190–305 C1) is a
  differently-tuned, earlier stack. The same SKU in LIL's curated table shows
  13.8k prefill. Use TensorFold for its collective-tuning finding, not for the
  performance ceiling.
- The old "Spark TP4" reference (61.6–70.3 C1 at 8K) is a 4× GB10 cluster, not
  this hardware. It is not comparable to 4× RTX PRO 6000 and should not be used
  as the RTX anchor.

---

## 7. What this means for the purchase decision

Facts to carry into `report.md`:

1. A 4× 600 W RTX box is a **315–333 tok/s C1, 1.4–1.5k C16, 15–18k prefill**
   machine on GLM-5.3 at 0–128K, with ~7M KV tokens. On DeepSeek V4.1 it is
   **239–269 C1, ~1.0–1.24k C16, 17–22k prefill**, with 4.7–9.7M KV tokens.
2. A 2× 600 W RTX box (192 GB) runs GLM at **~180–223 C1** and 9–14k prefill,
   but cannot hold DeepSeek V4.1's ~306 GB resident set.
3. Decode is flat to 128K on both models. This is the bar the Mac projection of
   110–140 C1 at 8K falling to 96–120 at 256K must beat or match per dollar.
4. Price is not settled: R3 shows the $72k quote implies $12.5k/card while
   street is $8.5–9.2k, i.e. **~$56k** for the same BOM. At $56k the 4× RTX box
   is ~1.3× the 4× Mac capex, not ~1.7×.
5. Power/heat is real: 2.3–3.0 kW and 8–10k BTU/h. The Mac is ~1.4 kW for four
   nodes and needs no 240 V circuit.

The unresolved RTX-side inputs (carry to the main report): whether the $72k
quote is Workstation or Server edition; whether stock 600 W cards can sustain
333 tok/s in a 4-card chassis without derating; and DeepSeek's Engram placement
(disk vs RAM) on a 512 GB host, which R3 flags as mandatory streaming at 4 cards.

---

## Reproduction

```bash
# full public DB snapshot
curl -sL https://docker.local-inference-lab.ai/api/bench/runs -o runs.json

# stock 600 W TP4, both target families, best C1
jq -r '.runs[] | select(.gpu=="RTX PRO 6000 Blackwell Workstation Edition"
  and .tp==4 and .power_w==600 and .comparable==true and .integrity=="stock")
  | [.id,.checkpoint,.spec,.decode["1@0"],.decode["1@131072"],.prefill["32768"]]
  | @tsv' runs.json | sort -k4 -nr
```

Wiki pages used: `hardware/gpu-configs.md`, `models/glm-5.3-flash.md`,
`models/deepseek-v4.1-flash.md`, `docs/unified-vllm-docker.md`,
`benchmarks/karmic-kraken-serving.md`, and the archived stock tables under
`archive/serving-guides/karmic-kraken-beta-20260919-.../models/`.
