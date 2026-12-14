# Verdict — adversarial review of the metal-kernel skill

2026-11-11. Six independent reviewers, each against pinned source code, plus two
findings from the lead. The skill was **wrong in ways that mattered**, and is now
corrected. This file records what was found, what changed, and what is still
uncertain.

## Headline

| | before review | after review |
|---|---|---|
| Source claims audited | — | 52 (R1) + 15 (R2) + 72 (R3) + 26 (R5) |
| Blocking errors found | — | **10** (R4) + 5 wrong claims (R2) + 7 wrong claims (R1) + 4 wrong numbers (R3) |
| Script false positives on 453 real kernels | 137 (52.6% of files) | **3 files (0.7%)** |
| Script false negatives | 13 rule bypasses | 0 known for the rules that remain; two rules retired |
| Gate | 3 artifacts, one unexecutable | 4 artifacts, all executable |

**A kernel engineer following the first version would have shipped a kernel that
was silently wrong in five places.** That is the reviewed finding, not a rhetorical
one: the five are B1–B5 below, and each came with a file and line.

## The blocking findings, and how each was closed

| # | Finding | Closed by |
|---|---|---|
| B1 | The decode formula was unsigned-only, while the skill recommended an XOR flip to signed; off by `kOff·S·Σx` per group | Both forms now in `kernel-patterns.md` §1, with the flip as a type-level property |
| B2 | The int8 group loop is `(K/64)/4` with no remainder path; no `K % 256` / `N % 32` requirement anywhere | Added to §3 and to the gotchas, with the reason |
| B3 | The int8 path needs a separate activation-quantizer dispatch; it appeared in no pattern and no step | New pattern §0, with its output layout and ordering |
| B4 | Paged attention had no softmax at all: no base-2 scale, running max, rescale, or split renormalisation | §4 now states all five numerics rules |
| B5 | No KV-store kernel, and no statement that it must be a separate dispatch | §4, with the no-grid-barrier reason |
| B6 | The gate's roofline artifact was unexecutable: no formula, and no M5 Pro tensor figure existed | Step 8 gives the byte terms, the time formula, and requires measuring ceilings first |
| B7 | The gate could not see boundary-shape bugs | Fourth artifact: an exact-match sweep at tile±1, `N % 32 ± 1`, `K % 256 ± 64` |
| B8 | "Mask partial tiles" conflated three mechanisms | §4 splits clamp / arithmetic mask / zero-write, and forbids early return before a barrier |
| B9 | Step 2 asked only for M bands; every kernel also hard-codes GQA group, head dim, page size and divisibility | Step 2 now lists the constants and the host assertions |
| B10 | The numeric contract covered weights only, not activations | Step 1 adds the activation contract, with the KL cost of getting it wrong |

## Claims corrected (R1, R2, R5)

- **4-bit operands do reach `matmul2d`.** The first version said they never do. The
  SDK lists `int4b_format` / `uint4b_format` combinations, and TensorFold passes
  packed codes as `tensor<device uint4b_format>` with no dequant. What no engine
  does is fold an affine group scale into one long-K MMA — that is the real
  constraint, and it is now what the skill says.
- **`sizeof(T) == 2` and "destination accumulates in float"** were wrong as
  constraints: 1-byte and 4-bit operands are legal, and the integer path
  accumulates int32.
- **The NAX gate is per implementation, not one rule**: macOS 26.2 + generation 17
  is MLX's; `MTLGPUFamilyMetal4` + a device allowlist is llama.cpp's (which records
  M4 as neutral, not wrong); `MTLGPUFamilyApple10` is inferd's, with a recorded M4
  Pro failure.
- **`4.375` bits per weight at group 128** → 4.25; and fp32 Q4_K metadata costs
  6.0 bits at group 32.
- **`bias = -8·scale` is Q4_0 only.** Q4_1 uses its stored minimum; Q8_0 is
  `-128·scale`.
- **NVFP4 and MXFP4 do not map onto affine**: E2M1 is a codebook, not an integer
  grid. They moved out of the lossless table.
- **Q4_K needs a nibble de-interleave** before the g32 identity holds: group 2j is
  the low nibble of `qs[0:32]`, group 2j+1 the high nibble of the same bytes.
- **"Splash, TensorFold and vLLM Metal converged on one layout"** was false; only
  vLLM Metal did. Splash keeps a 44-entry table including raw K-quants.
- **"Shapes cannot distinguish 4-bit/128 from 8-bit/64"** was backwards. The
  invariant is `bits × group == 32 × w_cols / scales_cols`, and the skill now says
  read the declaration then refute it with shapes.
- **The residency-set story was misattributed.** The 81 ms per cycle came from tape
  sizing, not the set; the set's own gain on an M5 was zero; the 2.8 tok/s case is
  36× on an M3 Ultra, not 30×. The skill now says default-on for small RAM or high
  pressure, flag it, log the wired total.
- **"Hundreds of prompt rows"** was an 18-row step.
- **Scattered pages cost 10–14% per verify step**, not 10–22%; 22% was the whole
  grouped-allocation recovery.
- **One invented debug entry** (wrong attention lengths from non-adjacent pages —
  those kernels resolve pages through the table) was deleted. Remaining entries are
  labelled *recorded* or *plausible*.

## Numbers corrected (R3, 11 misattributed)

The two most damaging were mixed pairs: "1,841 → 2,650 tok/s" compared PF8's start
with QA8's finish (PF8 is 1,841 → 2,555; QA8 is 2,385 → 2,650), and "823–837 with
int8-on-packed weights on M5 Pro" was PF8, a rotated-int8 path with a 22.7 GiB copy
that collapsed the KV pool. Also fixed: a dispatch figure and a cycle time from
different machines, a cross-chip TFLOP/s comparison, the 4-bit crossover (M ≈ 31,
not 54), the matvec-to-GEMM row table's missing axis, and the M6/M4 Pro rates
labelled as `matmul2d` peaks when they are quantized-GEMM rates.

## The checker: from anti-correlated to useful

The first version flagged 222 of 422 real kernels (52.6%) and missed 13 bootstrapped
hazards. Rewritten against R6's evidence:

- comments and strings stripped before every rule, so a comment cannot satisfy one;
- structural rules scoped to function bodies, and silenced when a quoted include
  could hide the barrier or the MMA helper;
- the mask regex accepts `0xFu`, `0x0f0f0f0f` and decimal masks;
- `MK12` **retired**: it could not distinguish an fp32 accumulator from fp32
  operands and fired on legitimate code;
- exit 2 for unreadable input (missing file, mode 000, UTF-16, NUL bytes) instead
  of a traceback that collides with "findings";
- suppressions require a reason and are printed, in text and JSON.

Measured after the rewrite: **3 of 453 real kernels flagged (0.7%)**; the
no-skill baseline is still caught (MK11); the template is clean; the crafted
hazard file still yields 2 errors and 5 warnings; the missing-file path exits 2.

## What is still uncertain

- The checker's remaining rules are pattern tests. `MK11` cannot see a hand-rolled
  MMA behind a quoted include, and `MK06` cannot see a barrier in a helper; both
  stay silent in that case rather than guess.
- The gate's fourth artifact is new and has not been run against a real kernel yet.
  Its first use will probably change its wording.
- R4's COSTLY items are mostly applied, but the paged-attention section still
  compresses what a production kernel does; it is a checklist, not a design.
- No superalloy kernel exists, so nothing here has been validated by shipping one.
  The claim this review supports is narrower: the instructions no longer contain
  the errors that were found, at lines, by six reviewers who were told to break
  them.

## Provenance

Reports: `R1-formats.md`, `R2-tensor-unit.md`, `R3-numbers.md`, `R4-procedure.md`,
`R5-debug.md`, `R6-script.md`. Lead findings: `F0-sdk-int4.md`,
`F1-baseline-repro.md`. The skill's `metadata.tested` records this outcome.
