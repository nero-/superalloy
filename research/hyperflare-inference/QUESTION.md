# How does hyperflare-inference work, and what transfers to a Metal engine?

**Question.** How does NVIDIA `hyperflare-inference` work end to end — preparation
pipeline, package contract, runtime, cache/state model, scheduling, kernels,
distribution — and which mechanisms, contracts, and invariants should a
Metal/Apple-Silicon engine called **superalloy** reproduce, replace, or drop?

**Decision it informs.** The architecture and first milestones of `superalloy`.
Every finding should be usable by someone writing MSL/Metal compute or Rust/Swift
host code, not only by someone reading about NVIDIA GPUs.

**Scope.**

- Repository: `NVIDIA/hyperflare-inference`, pinned to commit
  `d2b5c5f3de72265d144afd8c94240e114eb5e40d` (2026-11-08), cloned read-only at
  `research/_repos/hyperflare-inference`.
- Include: architecture docs, Rust runtime (`helios`, `flare`, `selene*`, `eos`),
  Python preparation (`ignition`, `heliopause`), tests/qualification that state
  behavioural contracts, and packaging/signing.
- Exclude: model quality/benchmark scores as portability evidence, licensing and
  legal analysis, CUDA kernel micro-optimisation detail beyond an inventory of
  the operator contract, and any claim that NVIDIA-specific performance numbers
  will hold on Apple hardware.

**Inclusion criteria.** (1) The file is in the pinned commit and was opened in
this session. (2) It states or implements a mechanism, contract, invariant, or
failure mode that affects the serving path. (3) It is load-bearing for a
porting decision, not incidental.

**Exclusion criteria.** (1) Vendored third-party code that only repeats an
upstream library. (2) Generated files and lockfiles. (3) Test fixtures with no
contract value. (4) Docs superseded by code at the same commit (record the
disagreement instead). (5) Model-specific numerical tuning with no structural
lesson.

**Tier.** deep. The deliverable is a porting dossier; 16 parallel readers cover
one seam each, then a synthesis pass and an adversarial pass.

**What finding would change the answer.** If the design's central value lives
in CUDA-only mechanisms (graph replay, FlashInfer/b12x kernels, NVFP4/CSF
decode, RDMA rings) rather than in its preparation/serving boundary and state
contracts, the port thesis weakens to "reuse the contracts, not the engine".
Conversely, evidence that the package contract and scheduler are
hardware-agnostic would make a faithful Metal port viable.

**Adaptation of the research skill.** This is repository archaeology, not a
literature review. Sources are files pinned to one commit; each source card
records path, line range, and verbatim excerpt. Tiers: `1` = primary source
code or normative design doc; `2` = secondary project doc; `3` = test or
example. Cohort is `hyperflare-repo@d2b5c5f` for all repository files; external
sources, if any are added during synthesis, get their own cohort.
