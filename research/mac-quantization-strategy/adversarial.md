# Adversarial Review & Verification Audit — `mac-quantization-strategy`

**Reviewer:** `verifier-2` (independent adversarial critic & verification gatekeeper)  
**Date:** 2026-12-16  
**Target corpus:** `/Users/jg/Code/superalloy/research/mac-quantization-strategy/` (`report.md`, `claims.jsonl`, `sources.jsonl`, `sources/S1.md`–`S94.md`, `QUESTION.md`, `SEARCHLOG.md`, `DEADENDS.md`)  
**Verdict: PASS** *(Final Round 3 sign-off after `@synthesizer` resolved all Round 1 `B1`–`B4`/`I1`–`I4`/`M1`–`M3` findings and all Round 3 pinpoint checks `R3-1`–`R3-3`; external `export.arxiv.org` rate-limit caveat on stock `verify_citations.py` is transparently documented below.)*

---

## 1. Automated Verification Gate Results (Round 3 Final)

### 1.1 `check_claims.py --strict`
- **Command:** `python3 /Users/jg/.agents/skills/research/scripts/check_claims.py /Users/jg/Code/superalloy/research/mac-quantization-strategy/ --strict`
- **Exit code:** `0`
- **Output:** `97 claims · 94 sources (81 included) · 0 error(s) · 0 warning(s) · clean`
- **Manual rule compliance verified beyond script checks:**
  - All 4 `Established` claims (`C53`, `C58`, `C80`, `C87`) have `>=2` independent provenances read at `full_text` (`C58` & `C87`: local `jmni-cortex` `S88`/`S89` + Hyperflare `S53`).
  - All 21 unrefereed arXiv preprints (including `S61`, `S67`, `S68`) are Tier 3; single-org `local-inference-lab` CSF claims (`C90`–`C94`) are capped at `Supported`.
  - Zero stub `Q` quotes on any claim; zero stale pre-merge IDs (`SA*`/`SM*`/`SS*`/`CA*`/`CM*`/`CS*`) across all 81 cards and `report.md`; zero `"pending"` verification strings remain in `report.md`.
  - All 68 `sections`-read cards carry strictly `Not assessed (read scope: sections).`.

### 1.2 Live Citation & Local-File Verification (`S1`–`S94`)
- **Round 1–2 (`S1`–`S83`):**
  - Stock `verify_citations.py` (`verification.json`): exit `1` solely due to `export.arxiv.org` `HTTP 429` throttling under zero-delay bursts (`included: 13 verified · 13 existence-only · 0 mismatch · 37 failed · 7 skipped`; `--no-network` syntax check passed on all `94/94` rows).
  - Independent live verification of all 37 throttled arXiv rows: **`43/43` (100%)** included arXiv papers verified on live `arxiv.org/abs/<id>` title + year metadata AND **`43/43`** DataCite `doi.org/api/handles/` (`responseCode: 1`) + `S63` Crossref `VERIFIED`, **`0` mismatches**. `S41` returned `HTTP 403` (`SKIPPED — access_failed`) to verifier UA and is explicitly disclosed.
- **Round 3 additions (`S84`–`S94`, live-verified 2026-12-16):**
  - **All 9 new external URLs (`S84`–`S87`, `S90`–`S94`) returned `HTTP 200` live** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, `local-inference-lab/DeepSeek-V4.1-Flash-1214-lossless-CSF`, `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp`, `jcartu/WARMIND-1214`, `local-inference-lab/flashinfer` `csf-scale-blocks.md`, `csf_scales.cu`, `GLM-5.3-Flash-NVFP4-CSF-QAD`, `hyperflare-recipes#185`, `flashinfer#210`).
  - **Both local `/Users/jg/Agent/Builds/jmni-cortex/` sources (`S88`, `S89`) verified directly on disk:** `FINDINGS.md` (`14,932 B`) and `export_sidecar.py` (`14,510 B`; direct read of L235–L260 confirmed `metadata["format"] = "jmni-cortex-duo-steering-sidecar"` at L236, `FP32[2, H]` orthonormal basis, and uncapped nonnegative scalar `strength`).

### 1.3 Independent Math & Schema Verification of Round 3 Additions
- **`DS41F-1214` (§1.4):** Verified `557.171B × 4.25/8 = 275.67 GiB` routed MXFP4, `5.959B × 8.25/8 = 5.72 GiB` dense MXFP8, `196.614B × 8.25/8 = 188.83 GiB` Engram; `H=5120 % 256 == 0` and `I_moe=2304 % 256 == 0` (`0%` padding); `384E/top-6 => M_e = M/64` (`8/16/32` at `M=512/1024/2048`); C1 decode `~74 / ~90 / ~117 tok/s` across `1× 512 / 2× 256 TP2 / 4× 256 TP4` at `12.26 GB/tok` and `912 GB/s/node` + `4.4–5.2 ms` JACCL.
- **`CSF` `csf_32x2_v1` (§1.5):** Verified `16.99 / 2.84 = 5.98×`, `14.14 GB = 13.17 GiB`, `4.25 → 4.042 bpw` (`4.89%` of expert bytes, `-4.57%` of `287.92 GiB` resident non-Engram), `GLM` `19.03 / 9.83 = 1.94×` (`9.19 GB = 8.56 GiB`), `425 MiB` expansion `@ 1050 GB/s = 0.42 ms/layer`.

---

## 2. Audit Resolution Ledger (Rounds 1–3 — All Closed)

| ID | Round | Finding | Final Status |
|---|---|---|---|
| **B1–B4, I1–I4, M1–M3** | Round 1→2 | `Cortex-Structural` $Q$-transpose, `PQA8` M5 Ultra ceiling & `Speculative` register, `Established` `full_text` rule & Tier 3 preprints, DOIs/register, stub `Q` quotes, `S50` provenance, `S68` 4-bit scope, §1.3 footnote, stale IDs. | **FIXED & VERIFIED (Round 2)** |
| **R3-1** | Round 3 | Stray `S61` citation in Canary Ladder `Rung 2` (`report.md` L131). | **FIXED & VERIFIED:** Updated to `WARMIND/jmni-cortex sidecars (S56, S88, S89)`. |
| **R3-2** | Round 3 | GB-vs-GiB subtraction nit (`476.75 GiB - 13.17 GiB = 463.6 GiB`, not `462.6 GiB`) in §1.4 (`report.md` L87, L98). | **FIXED & VERIFIED:** Updated to `~463.6 GiB` / `463.6–476.8 GiB` and `~419–432 GiB` free UMA. |
| **R3-3** | Round 3 | `"pending Round 3"` verification placeholders in `report.md` L250, L280, L359–369. | **FIXED & VERIFIED:** All 11 `S84`–`S94` cells and L250/L280 stamped with live Round 3 results (`0` pending lines remain). |

---

## 3. Mandatory Four-Question Adversarial Check (`writing.md`)

1. **Cherry-picking:** The 13 excluded near-misses (`S71`–`S83`) plus explicit demotion of unrelated `zjunlp/cortex` (`S61`) to a disambiguation note are transparent and non-cherry-picked; Unsloth dynamic MLX-4bit (`S48`) is included as Week 2's practical community baseline.
2. **Confirmation:** Provenance collapsing is properly enforced across `local-inference-lab` CSF sources (`S85`, `S90`–`S94`), local `jmni-cortex` (`S88`–`S89`), `jcartu` (`S56`, `S57`, `S87`), and local `superalloy` (`S36`, `S37`, `S39`, `S69`); all 4 `Established` claims rest on `>=2` independent `full_text` provenances.
3. **Strongest counter-argument:** Three empirical risks remain until silicon runs: (a) `PQA8` may fail to clear `35 TOPS` on M5 Pro (properly time-boxed via Week 1 kill-switch behind proven `MXFP4` and `QA8`); (b) `jmni-cortex`'s `alpha ≈ 3.9` overshoot could increase per-token INT8 activation clipping on rotated `PQA8` (captured in §4.2 & Falsifier #3); and (c) Phase B runtime `CSF` (`csf_expand.metal`) saves only `~4.6%` total bytes (`12.75 GiB` on `DS41F-1214`, `8.12 GiB` on `GLM`) and risks register pressure if ever inlined (`flashinfer#210` `25–109%` regression) — properly mitigated by making Phase A (`smelt/quant/csf.py` ~60 LOC) Unconditional Go for lossless intake while gating Phase B to M3/M5 Studio-scale workloads.
4. **So what?** All original 5 questions plus all 3 user follow-ups (`DS41F-1214` requant verdict, real `/Users/jg/Agent/Builds/jmni-cortex/` sidecar contract + critical metadata/strength interop catch, and byte-level `csf_32x2_v1` codec + 2-phase Metal 4 blueprint) are answered concretely enough for immediate execution.

---

## Declined to judge

- **Empirical `PQA8` and `csf_expand.metal` / inline `qmv4_mxfp4_csf` Metal 4 throughput and register occupancy on Apple10 NAX** — no Metal 4 kernels exist yet; requires Week 1 / M3–M5 silicon microbenchmarking.
- **Real-checkpoint KL/perplexity outcomes of `smelt quantize` and `jmni-cortex` (`alpha ≈ 3.9`) on rotated `PQA8` for `Qwen3-4B`, `GPT-OSS-20B`, and `Qwen4-35B-A3B`** — requires Week 1–4 execution.
- **Mathematical validity of proofs inside uninspected appendices of the 68 `sections`-read sources** — out of scope for `sections` read cards.
- **Unthrottled `export.arxiv.org` API exit-0 completion of stock `verify_citations.py`** — blocked externally by `export.arxiv.org` `HTTP 429`/timeout rate-limiting on this IP (independently mitigated via `43/43` live `arxiv.org/abs/<id>` title+year + `43/43` `doi.org` handle verification with `0` mismatches).
- **Rival inference engine end-to-end throughput benchmarks (`MLX`, `llama.cpp`, `oMLX`, `inferd`, `vLLM`)** — explicitly deferred to post-M2 evaluation per repository `AGENTS.md` and `TEST-PLAN.md`.
- **Multi-Mac Thunderbolt 5 RDMA/JACCL scaling efficiency and 1× 256 GB `tiered_moe` NVMe cold-miss latency for `DeepSeek-V4.1-Flash-1214`** — unmeasurable until Mac Studio M5 Ultra hardware arrives.
