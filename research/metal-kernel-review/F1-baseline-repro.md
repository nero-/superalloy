# F1 — the baseline's correctness reproduces; its speed numbers do not

Found by the lead, 2026-11-11, by building and running the baseline on this
machine.

## What reproduces

`clang++ -std=c++20 -fobjc-arc -O2 -framework Metal -framework Foundation
-DQMM_SELFTEST host.mm` builds with Command Line Tools only, and the self-test
passes on the M5 Pro: nine shapes (M = 1, 2, 5, 8, 9, 32, 33, 64, 257), at
K = 4160 and N = 1600 chosen so every padding path runs. Eight are bit-exact; M=1
differs by one bf16 ulp (max absolute 1.2e-4, max relative 7e-3).

## What does not

`notes.md` reports a speed table (0.32 ms at M=1, 3.79 TFLOP/s at M=2048, ~340
GB/s) and attributes it to "this machine, through host.mm's own dispatch path".
The delivered `host.mm` has no benchmark mode: `main` runs the correctness check
and nothing else. The numbers therefore come from a harness the agent used and
did not ship, and cannot be reproduced from the files in the directory.

Two of them are also inconsistent with the files:

- The self-test list is nine shapes, not the eleven that `RESULT.md` claimed
  (I copied the agent's summary rather than the code).
- The ~340 GB/s figure exceeds the M5 Pro's 307 GB/s specification, and its
  weights are 9.4 MB, which is cache-resident. It cannot be a DRAM roofline.

## Why this matters for the skill

The skill cites 3.8 TFLOP/s as the SIMT reference point. That number is now
"the baseline's own report", not a measurement we can reproduce, and the skill
must say so — otherwise it commits the failure it warns about, a number without
an artifact behind it.

## Changes

- `baseline/RESULT.md`: correct the shape list, mark the speed table unverified,
  and give the reproduce command that actually exists.
- `SKILL.md`: attribute 3.8 TFLOP/s to the baseline run rather than stating it as
  a machine constant.
- `references/bench-protocol.md`: add the rule that a speed number must ship with
  the harness that produced it, or it is an anecdote.

## The general failure

An agent that measures correctly and then discards the harness produces a number
that reads like a measurement forever. The gate in this skill demands three
artifacts; a benchmark number is a fourth, and it is the one that gets skipped
because it lives in the agent's shell history rather than in the deliverable.
