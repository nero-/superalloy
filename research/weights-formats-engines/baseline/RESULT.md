# Baseline run: a competent agent writes this kernel without the skill

2026-11-11. One ds41 agent, given only the task ("4-bit affine linear layer,
Metal 4, M5 Pro primary, M4 Pro and M3 Max must work") and no skill, reference
corpus or pointers. It produced 1,031 lines across `kernel.metal`, `host.mm`,
`notes.md`, compiled and ran them on this machine, and verified against an fp32
CPU reference at M = 1, 2, 5, 8, 9, 16, 32, 33, 64, 257.

This is the quality baseline for the `metal-kernel` skill: what a strong agent
does by default, and which of the skill's steps it skips.

## What it got right, without being told

- **A real reference and a bit-exact check.** An fp32 CPU implementation plus a
  `-DQMM_SELFTEST` build, compared at eleven shapes, to 1 bf16 ulp.
- **Two regimes with a measured threshold, not a guessed one.** GEMV at M=1,
  BM=8 from 2 to 19 rows, BM=32 above; the crossover at 20 was measured
  (0.34 vs 0.46 ms at M=16, 0.46 vs 0.50 at M=24).
- **Padding instead of bounds checks.** Host pads K to a multiple of 1,024 and N
  to 128, keeps the activation tail zeroed, and every k-loop is branch-free.
- **Host hygiene.** `MTL4Compiler` compile at init, three pipeline states, an
  `MTL4ArgumentTable`, an `MTLResidencySet`, one commit per dispatch.
- **Honest measurement and honest gaps.** It reported kernel time separately from
  wall time, found a 0.19 ms synchronous turnaround and ~50 µs per fresh command
  buffer, and listed what it had not implemented.

## What it got wrong, which is what the skill exists for

1. **No tensor path at all.** Three SIMT kernels of fp32 FMAs, 3.79 TFLOP/s at
   M=2048, against a measured bf16 tensor rate an order of magnitude higher on
   this chip family. Its own note calls the tensor path "the only lever that
   matters for prefill" and then prices the remaining work at "10-15%", which is
   the error the skill's step 3 and pattern 3 exist to prevent.
2. **A cache-resident roofline, described as DRAM.** Its M=1 test streams 9.4 MB
   of weights and reports ~340 GB/s "at the DRAM roofline" on an M5 Pro whose
   specification is 307 GB/s. The number is above the machine's bandwidth: the
   weights were cache-resident, which is exactly the trap in
   `references/bench-protocol.md`.
3. **A numerics worry used to defer the fast path.** It declined `simdgroup_matrix`
   because dequantizing `q * scale` to bf16 rounds twice. The shipped bf16 and
   int8 tensor paths hold KL near 1e-3 with top-1 intact, so the worry is a
   measurement, not a reason to ship at 4 TFLOP/s.

## What this changes in the skill

- MK11 added to `scripts/check_kernel.py`: a matmul-shaped kernel with no MMA
  instruction is flagged. It fires on this baseline and on nothing in the
  template.
- Step 3 now says a plain fp32 FMA GEMM is "a different machine" and that the
  double-rounding worry is measured, not assumed.
- Two gotchas and one rationalisation added, both in the agent's own terms.

## What this says about the skill's value

Triggering is not the hard part; this agent never needed to be told what a kernel
is. The skill's marginal contribution is three forced decisions a competent agent
skips when it is moving fast: the tensor path, the residency of the weights under
measurement, and the artifact gate that makes "done" mean something. That is a
narrower claim than "an expert kernel engineer", and it is the claim the evidence
supports.

## What reproduces, and what does not

The correctness self-test reproduces on this machine: eight shapes bit-exact, M=1 within one bf16 ulp. The **speed table in `notes.md` does not reproduce**: the delivered `host.mm` has no benchmark mode, so the milliseconds and TFLOP/s came from a harness the agent did not ship. Treat 3.79 TFLOP/s at M=2048 as the baseline's own report, not as a measurement this directory can regenerate, and note that its ~340 GB/s at M=1 exceeds the M5 Pro's 307 GB/s specification because the 9.4 MB weight set is cache-resident.

## Reproduce

```bash
cd research/weights-formats-engines/baseline
clang++ -std=c++20 -fobjc-arc -O2 -framework Metal -framework Foundation \
        -DQMM_SELFTEST host.mm -o qmm_selftest && ./qmm_selftest
python3 ~/.agents/skills/metal-kernel/scripts/check_kernel.py kernel.metal host.mm
```

Note for the project: this proves runtime MSL compilation through
`MTL4Compiler` works here with Command Line Tools only. Xcode is needed for
offline `xcrun metal` builds, not for this path.
