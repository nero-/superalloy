# Adversarial review — phase 3

Reviewer: lead agent, reading the draft cold against the source cards.
Date: 2026-11-10. Target: `report.md`, 92 sources, 225 claims.

## Verdict

**PASS after revision.** The first draft was REVISE on two citation-ID errors, one
over-general format claim, and one recommendation that contradicted the strongest
evidence. All four are fixed; the rest are labelled or listed as declined.

## Findings and resolutions

### F1 — Fourteen source IDs were shifted by one (fixed)

The Q16 reader wrote cards S391-S396 in a different order than its claims and my
draft assumed: S391 is exo, S392 is pd-bridge, S393 is OdyssAI-X, S394 is MLC,
S395 is Core AI, S396 is inferd's oMLX comparison. The report cited pd-bridge as
S391 and exo as S393. Every reference and the whole S39x register were rewritten
against the actual card titles, and the register was re-checked mechanically
against `sources.jsonl`.

### F2 — Twelve card URLs were malformed (fixed)

Composite URLs separated by semicolons, an annotation inside a URL field, and
three cards pointing at `github.com/incoai/inferd` or `github.com/inferd/inferd`
instead of `Incept5-AI/inferd` made the citation verifier fail 13 rows. The URL
fields now hold one identifier each; the verifier reports 2 verified, 89
existence-only, 1 skipped, 0 mismatch, 0 failed.

### F3 — "Just use safetensors is not an answer" was too broad (fixed)

The draft implied safetensors is inadequate. It is not: it is the container every
engine in this corpus uses, and TensorFold serves leading single-stream numbers
from MLX-affine safetensors after a per-start repack. The report now separates
the container (sufficient, and already universal) from the numeric contract
(insufficient, and necessarily separate), and states that the question is which
kernel layout to standardize on, not which container.

### F4 — The "no conversion" reading of TensorFold contradicted its loader (fixed)

The draft repeated TensorFold's documentation that it "does not convert a
checkpoint during loading". Its loader re-lays-out every quantized projection at
load into a 32-row lane tile with interleaved bf16 scale and bias; no value
changes, but the layout does. The report now states the distinction and uses it
as evidence for the load-time repack recommendation rather than against it
(S332, S334).

### F5 — The format recommendation is compatibility, not speed (retained, disclosed)

The evidence establishes that AWQ, GPTQ, GGUF Q4_K/Q5_K and NVFP4/MXFP4 all map
onto the affine layout value-exactly. It does not establish that affine is the
*fastest* layout on M5 tensor units, because no source measures two packings in
one engine on one shape. The report says so in three places and proposes the
cheap test (S313, S373, S331).

### F6 — TensorFold's numbers are self-reported (retained, disclosed)

Its 1,904.9 and 1,856.9 tok/s figures come from a two-process comparison harness
with warm weights and no prompt cache, and its served-API table loses to mlx-lm
at 8k and 32k. The report prefers the ranking to the absolute and marks the slice
as documentation-only (S331).

### F7 — One engine was never executed and one slice crashed (retained, disclosed)

No engine was built or run for this corpus. The TensorFold slice lost a first
reader to an incomplete tool call after three cards; the retry completed all six
cards, the claims and the fragment, but no timing was reproduced. The
acknowledged-limitations section names this as the weakest slice.

### F8 — Cross-engine rankings are not established (retained, disclosed)

Four benchmark provenances exist and none is a controlled campaign: a community
archive without hardware attestation, one engine author's lab notebooks, one
academic study with an EXO-affiliated author, and a single-model contest whose
control is the vendor under test. The report's disagreement table says so and
uses bands, not rankings.

### F9 — Quantized-KV plus batching is genuinely contested (retained, disclosed)

One source measures 8-bit KV as near-lossless and faster at 32k; another reports
silent corruption when quantized KV meets continuous batching; vLLM Metal refuses
any non-model KV dtype. The report keeps all three and puts the pair in the
correctness gate rather than the tuning table.

### F10 — The mlx.fast numbers are contested in the corpus (retained, disclosed)

The organisers' leaderboard and inferd's snapshot disagree, and the page names no
kernel or repository. The report cites it only for the negative result that its
prefill span is small.

## Declined to judge

- **Which Mac engine is fastest.** No controlled multi-engine campaign with fixed
  weights, precision and context exists (S385-S389).
- **Whether affine is faster than GGUF or AWQ packing on M5.** Unmeasured; the
  test is specified but not run (S313, S373).
- **Conversion throughput.** No source reports GB/s or seconds for a repack, so
  the cost of a prepare step is unknown (S334, S373).
- **FP4/FP8 tensor throughput on M5.** Apple publishes none, and no engine in this
  corpus measures an fp4 tensor op end to end (S361, S365).
- **GPTQ `g_idx` and `desc_act` handling.** Documented in vLLM, refused by
  vllm-metal, and not verified in any loader read here (S373, S319).
- **Legality of the Neural Engine path.** The private `AppleNeuralEngine` client
  was read for mechanism only (S330).
- **Licensing for commercial reuse.** MLX and llama.cpp are MIT, vllm-metal,
  Splash, TensorFold, oMLX and mlx-serve are Apache-2.0 or MIT, and no
  compatibility review was performed (S343, S325).
- **Model quality beyond the cited KL and task scores.** No evaluation was run
  (S379, S381).
