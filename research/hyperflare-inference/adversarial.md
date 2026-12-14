# Adversarial review

Reviewer: lead agent, reading the draft cold against the source cards.
Date: 2026-11-08. Target: `report.md`, 103 sources, 248 claims.

## Verdict

**PASS after revision.** The first draft was REVISE: one factual error, one
unverified count, one missing card reference, and one inaccurate verification
summary were found and fixed. The remaining objections are either labelled as
inference in the report or listed under "declined to judge" below.

## Findings and resolutions

### F1 — "Apple GPUs have no block-scaled MMA" was false (fixed)

The draft's quantization section said Apple GPUs have no block-scaled MMA and
must dequantize to BF16. S98 says the 2026 Metal tensor API supports quantized
tensor planes with E8M0 scales and block factors such as 32. The real gaps are
NVIDIA's `F8_128x4` swizzle and the OS availability of FP4/FP8 tensor formats.
The paragraph now states both, and the blueprint points to Metal's quantized
planes as a later path (S98, S100).

### F2 — The Rust test count was wrong (fixed)

The draft repeated "2,305 Rust test functions" from a reader's summary. A direct
count at the pinned commit gives 2,483 `#[test]` annotations across 258 files.
The report now uses the measured count and names the method (S91, S94).

### F3 — A source was cited with no register row (fixed)

`S66` appeared in the method appendix and register but had no card. It was
removed; the register now matches the 103 source cards exactly.

### F4 — The citation-verification summary overstated the result (fixed)

The draft said the Apple pages resolved as verified or existence-only and that
no included row failed. The verifier recorded 8 Apple rows as skipped (HTTP 403
to its user agent). The report now states 1 verified, 94 existence-only, 8
skipped, 0 mismatch, 0 failed, and explains that the blocked pages were opened
in-session through WebFetch and are marked `agent_extracted` in their cards.

### F5 — The "no graph capture" claim is an argument from absence (retained, disclosed)

No Apple document in the evidence says "Metal has no graph capture." The claim
rests on the absence of a capture API in the Metal 4 command model and on the
session's description of reusable command buffers. It is labelled
`I/Preliminary/N`, and the report says a measured encoding-cost experiment is
the next test. It must not be upgraded to a finding without that experiment.

### F6 — Every repository source shares one provenance (retained, disclosed)

All 94 repository cards have cohort `hyperflare-repo@d2b5c5f`. `Supported`
claims therefore rest on the skill's one-strong-source allowance, not on two
independent provenances. Cross-file agreement is evidence about one project's
consistency, not independent corroboration. The evidence-gaps section says so.

### F7 — The stack and model recommendations are judgment (retained, labelled)

The Rust-plus-ObjC-shim choice, the Core AI rejection, the public 7B–8B first
model, and the milestone criteria are recommendations, not findings. They are
labelled `R/Preliminary/N` and the report says they are the lead's synthesis.

### F8 — The decode roofline ignores KV and MoE traffic (retained, labelled)

The 67/19/8 tokens-per-second examples divide bandwidth by weight bytes only.
They omit KV reads, expert routing, scratch traffic, and host overhead. The
report calls them first-order ceilings and states the assumption. The MoE
sentence explains why the dense roofline is not the right bound for MoE.

### F9 — The porting table is inference, not a prototype (retained, labelled)

Every "Port", "Adapt", "Replace", and "Drop" cell is an architectural judgment
from read code and docs. No Metal prototype was built. The acknowledged
limitations section says a milestone-0 build is what can confirm the contract
survives contact with argument buffers.

### F10 — The search-log row count was wrong (fixed)

The draft said 48 queries; the log has 43 data rows. Corrected.

### F11 — One claim had an illegal label (fixed)

`C-A10-01` was typed `D` with evidence `Q`; the lint rejects a quote on a
definition. It is a source statement, so it is now `F/Supported/Q`. This was
caught by `check_claims.py --strict`, not by reading.

## Declined to judge

- **NVIDIA performance claims.** No NVIDIA hardware was available. The report
  describes the claim methodology and cites it; it does not reproduce or
  challenge any performance number (S92).
- **FlashInfer/b12x numerical contracts.** The fused compressed-MLA and
  chain-speculative-sampling accumulation orders live in a dependency outside
  the repository. The report describes their interfaces and leaves the
  numerical contract unassessed (S25, S27, S67).
- **Metal 4 API availability on macOS 26.6.** The target machine reports Metal 4,
  but the 4- and 8-bit float tensor formats and MX scaling are described as
  macOS 27 features, and no Xcode SDK was available to inspect headers. The
  report labels the version boundary as vendor-session evidence (S98, S105).
- **Rust bindings for Metal 4.** No prototype was built to test whether the
  ML encoder, tensor, and argument-table APIs bind cleanly through an
  Objective-C shim. The stack recommendation is therefore a judgment.
- **Core AI's ability to host external paged state.** The public pages and
  session describe in-place state views but no external paging or cache
  eviction. Absence in a product page is not absence in the framework (S103,
  S104).
- **Checkpoint availability.** The repository names specific checkpoints and
  revisions. Whether each is publicly downloadable, and whether the named
  model versions exist outside the project, was not checked.
- **Licensing.** The repository is Apache 2.0 with third-party notices, but no
  licence analysis was performed; a port that reuses code needs its own review.
