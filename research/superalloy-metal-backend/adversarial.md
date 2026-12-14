# Adversarial review — phase 2

Reviewer: lead agent, reading the draft cold against the source cards.
Date: 2026-11-08. Target: `report.md`, 93 sources, 224 claims.

## Verdict

**PASS after revision.** The first draft was REVISE on one internal contradiction
and one over-broad headline. Both are fixed; the remaining objections are
labelled as inference or listed under "declined to judge".

## Findings and resolutions

### F1 — The dispatch-cost numbers contradicted each other (fixed)

The draft said both "about 1 ms to encode about 1,400 dispatches" and "3-4
microseconds per dispatch, 4.1-5.5 ms per 1,377-dispatch cycle". Those cannot
both describe the same measurement unless one is host submission and the other
is GPU scheduling, and the source never separates them. The report now states
the contradiction, adds it to the disagreements table, and tells the implementer
to plan on the conservative figure and measure the split (S267, S272).

### F2 — The headline was broader than the evidence (fixed)

The draft said "The M5 Ultra is not a slow prefill or concurrency machine".
The evidence is a 27B hybrid model on inferd, not every model or workload. The
sentence now scopes itself to that model class and a native Metal engine, and
the limitations section says the cross-model generalization is untested
(S243, S261).

### F3 — Inferd's numbers are author-run and mostly single-run (retained, disclosed)

Almost every headline cell is one run, Studio single-agent cells move +/-10%
between runs, and only some sweeps use three or five trials. No independent
replication of the 2,650 tok/s prefill or the 894 tok/s at 64 agents was found.
The report uses bands and states this in the evidence gaps (S243, S208).

### F4 — The Spark-versus-Mac comparison is not controlled (retained, disclosed)

The only head-to-head is two Sparks on vLLM TP=2 against one Mac on
llama.cpp/MLX, with cold-start wall-clock and an extrapolated 128k result. The
source itself shows a 34% decode swing from the engine alone. The report calls
the 2.4-3x claim contested and does not use it as a hardware fact (S252, S253).

### F5 — The four-die/one-device inference is partly derived (retained, labelled)

Apple states the quad-die package and the single-GPU view separately; the
conclusion that intra-node tensor parallelism is threadgroup tiling is an
inference. It is labelled `I/Preliminary/P` and the open question asks whether
a kernel reaches 300 GB/s or the full 1.2 TB/s for a dense stream (S274, S278).

### F6 — Tensor-parallel scaling is batch-1 and model-dependent (retained, disclosed)

Apple's 2.58x/3.03x results are batch 1, and the 5-node Kimi K2 result shows TP
only 2.3% ahead of pipeline. The report states both and recommends request-level
sharding before TP. It does not claim TP scales with agents (S280, S281).

### F7 — The 2,400-2,700 tok/s prefill envelope is one 16k cell (retained, labelled)

QA8's 2,650 tok/s is measured at 16k only; 8k and 32k, and run-to-run spread,
are unpublished. The report says "plan" that band, not "guarantee" it, and the
open questions call for the missing cells (S261, S263).

### F8 — The one-node 64-slot concurrency cap is a configuration, not a hardware limit (retained, disclosed)

The 64-slot cap comes from `max_running` and 160 state slots in inferd's shipped
Studio configuration. Raising `max_running` to 128 costs 18.4 GiB of state and
still leaves 151 GiB of pool, allowing 128 at 16k and 32k. The report presents
both numbers (S291, S222).

### F9 — Verification is partly existence-only (retained, disclosed)

Three rows verified by title, 83 reachable-only, seven blocked by HTTP 403 to
the verifier. The blocked Apple and leaderboard pages were opened in-session
through WebFetch and are marked `agent_extracted`; skipped is recorded as
blocked, not absent (S273-S278, S288).

### F10 — The report recommends C++/ObjC++ over the phase-1 Rust plan (retained, labelled)

This is a judgment from the only proven M5 Ultra implementation, not a finding
that Rust cannot meet the target. The report gives the Rust-plus-C-ABI option
and says the evidence favors C++/ObjC++ for the hot path because it is the
measured implementation (S201, S202).

## Declined to judge

- **Independent replication.** No third party has reproduced inferd's M5 Ultra
  numbers; the report treats them as targets, not facts (S243).
- **Controlled Spark-versus-M5-Ultra benchmark.** None exists; the report does
  not manufacture one from different models and engines (S252, S253).
- **M5 Ultra hardware.** No 256 GB Studio was available; this session runs on an
  M5 Pro, so the target numbers are inferd's and reviewers' (S273, S275).
- **Multi-node tensor parallelism.** No two-Mac TP was built; MLX's and the
  5-node cluster's numbers are the only evidence, and both are batch 1 (S280,
  S281).
- **FP4/FP8 Metal tensor rates.** No measured rate exists for the M5 Ultra;
  Apple describes the formats for macOS 27 but publishes no throughput (S265,
  S261).
- **Models outside the Qwen hybrid family.** Inferd's MoE and other-model ports
  are smoke-tested, not tuned; the report's kernel and scheduler claims are
  strongest for the 27B hybrid (S201, S243).
- **Private Neural Engine API.** The ANE split uses a private
  `AppleNeuralEngine` client loaded with `dlopen`; no legal or App Store review
  was performed (S239, S237).
- **Licensing.** MLX is MIT, inferd and hyperflare are Apache 2.0, but no
  licence compatibility review for a commercial superalloy was performed
  (S285, S202).
