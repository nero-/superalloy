# Adversarial review of the metal-kernel skill

Started 2026-11-11. Target: `~/.agents/skills/metal-kernel/`, eight files, 152 body
lines.

## Why

The skill was built from two research corpora and one baseline run. Neither is a
content audit: the corpora could be wrong in the same way twice, and the baseline
tests whether one agent skips a step, not whether the instructions are true. A
wrong kernel skill is worse than no skill, because it is followed with
confidence.

## Protocol

Six independent reviewers, each given one attack surface and the pinned source
code, told to find errors and to justify "correct" with a file and line. They do
not see each other's reports and are told explicitly not to trust the research
corpora, which are the thing under audit.

| id | surface | file |
|---|---|---|
| R1 | weight formats and repack algebra | `R1-formats.md` |
| R2 | tensor-unit claims, gating, instruction choice | `R2-tensor-unit.md` |
| R3 | every number and threshold, with its machine | `R3-numbers.md` |
| R4 | procedure completeness and actionability | `R4-procedure.md` |
| R5 | debug playbook causality — recorded vs plausible | `R5-debug.md` |
| R6 | the static checker: false negatives and false positives | `R6-script.md` |

Verdict vocabulary: CORRECT, WRONG, UNSUPPORTED, OVERBROAD, MISATTRIBUTED;
severity BLOCKING, COSTLY, COSMETIC. "UNSUPPORTED" is not "false": it means no
source records it, which for a debugging claim is enough to demote it to
"plausible" or delete it.

## Resolution rule

- WRONG or MISATTRIBUTED: fix the text, or delete the claim.
- UNSUPPORTED and load-bearing: soften to the empirical form ("no engine read
  here does X"), or move it to the debug playbook where it is labelled plausible.
- OVERBROAD: add the scope, or split the claim.
- COSTLY omission: add the step.
- Script false negative: add the rule and a minimal repro under `/tmp`, then
  re-test.

A claim cannot be closed by arguing with the reviewer. It closes when the file
changes or the reviewer's counter-evidence is shown to be wrong, at a line.

## Result

See `VERDICT.md` when the six reports are in. The skill's `metadata.tested` field
records the outcome, not the intent.
