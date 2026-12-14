# R5 — debug playbook causality: recorded, plausible, invented

Reviewer R5, 2026-11-11. Surfaces audited: every entry in
`references/debug-playbook.md` (14) and every line of the `## Gotchas` list in
`SKILL.md` (12). 26 entries total.

Method: for each symptom→cause pair, search the pinned sources for a record of
*that cause*, not of the symptom. A symptom with no cause, or a cause with no
symptom, is not a recorded entry. Verdicts:

- **RECORDED** — a source states this cause for this symptom.
- **PLAUSIBLE** — mechanically sound, but no source records it. Acceptable only
  while it is labelled as a hypothesis, not as "a recorded root cause".
- **INVENTED** — contradicted by a source, or implausible.
- **MISATTRIBUTED** — the incident is real, the cause attached to it is not.

Line format: `VERDICT | entry | source | correction`.

## Verdicts

### Wrong output

```
RECORDED | group-128 checkpoint read as group 64: garbage at plausible speed | inferd/docs/RESULTS.md:1163-1168; inferd/engine/src/moe.h:29-33 | exact words in source ("garbage at plausible speeds", "top-1 wrong on every check sequence"); fix is config.json read + refuse, as stated
RECORDED | wrong only above 256 rows: build target assumes the build host's OS | inferd/engine/build.sh:2-4; inferd/docs/RESULTS.md:946; inferd/engine/tools/release_gate.sh:11 | 256 is real and exact (">= 256 rows"); it is the deployment target being lowered, not "a kernel path"
RECORDED | wrong only on M4-class/pre-NAX parts: tensor path taken where absent | inferd/docs/MACHINES.md:176-182; inferd/engine/src/qwen35.h:528; inferd/engine/src/gpu.h:20-21 | 601-token chunk, cos 0.29, recorded; gate is OS + GPU gen in MLX, supportsFamily(Apple10) in inferd
INVENTED | correct logits, wrong attention lengths: 128-key tile spans non-adjacent pages | NONE; contradicted by inferd/docs/ARCHITECTURE.md:311-312, :353-356 | non-adjacent group falls back per page or per 64-key half; the recorded cost is 10-14% per verify step, a speed cost, never wrong lengths
RECORDED | NaN/inf after a long prompt: buffer sized for the wrong row count | inferd/docs/MACHINES.md:183-186 | drafter `fc` K=25,600 overflowed the W4A8 a8 scratch past ~0.68 x max_tokens rows; draft context filled with NaN, `reserve_a8` fixed it
RECORDED | garbage in one projection: in-place load-time transform not undone | inferd/docs/ARCHITECTURE.md:152-166; inferd/docs/research/mlxfast-1780.md:251-253; inferd/engine/src/dflash.h:189-191 | stated as a rule ("forgets the flip reads garbage") plus real flipped-weight bugs; "only in one projection" has no source instance
PLAUSIBLE | wrong only when a disposable buffer is reused: zeroed field or missing barrier | NONE | nearest records are a deliberate stale read (`qwen35.h:2456`, SKIP=qsa) and a wrong-offset row view (`dflash.h:189-191`); neither is a zeroed dispatch field
```

### Slow output

```
RECORDED | far below the bandwidth roofline at M=1: each weight read more than once | inferd/docs/EXPERIMENTS.md:82 (G15) | each lane re-read 8 rows x 16 activations, ~8x the weight bytes, 104-281 ms vs 36 ms; "25%" and "30%" are invented thresholds (records are 67% of peak, EXPERIMENTS.md:56)
RECORDED | correct at M=1, collapses at M=8-32: register spill or no split-K | inferd/docs/EXPERIMENTS.md:69 (G2), :70 (G3) | both halves recorded: qmv4 spills at R>=4 (381 ms at R=8); split-K 50 -> 27 ms at M=8-32
RECORDED | prefill at half the compute rate: K too short for the tensor op | inferd/docs/EXPERIMENTS.md:93 (G26), :108 (A5); inferd/docs/RESULTS.md:908 | K=64-per-MMA is the recorded limit and PF8 is +39%; "grouped path lost to bf16 at prefill sizes" is unsupported (G5, :72, shows parity)
RECORDED | step costs far more host time than GPU time: split at the wrong granularity | inferd/engine/src/qwen35.h:2305-2307; inferd/engine/src/gpu.h:35-36 | 350-780 ms vs 45 ms is exact, cause "not found"; "pipeline compiled during the step" is unrecorded; its embedded 81 ms residency clause is the misattribution in gotcha 7
RECORDED | throughput collapses with a large KV pool: no residency set | inferd/engine/src/gpu.h:41-42 | M3 Ultra, 140 GiB pool, 4k follow-up 2.8 tok/s vs 100 with the set; this is the one clean residency record
RECORDED | a kernel that wins on one Mac loses on another: threshold tuned per core count | vllm-metal/docs/gqa-prefill.md:59-64 | 10 cores -12.51/-11.83%, 20 cores +36.29/+36.65%, 40 cores +33.15/+36.63%; source forbids pooling the rows (different head geometries)
RECORDED | benchmark improves, product does not: win offset downstream | inferd/docs/EXPERIMENTS.md:96 (G29); inferd/docs/MACHINES.md:130 | 147 -> 125 tok/s end to end (the "15% slower") while per-step rose 12-15%; recorded
```

### Gotchas

```
RECORDED | group size inferred from shapes | inferd/docs/RESULTS.md:1163-1168 | same incident as playbook entry 1; "loads cleanly" is exact (identical shapes at 8-bit/g64)
RECORDED | NAX is gated twice: macOS 26.2+ and GPU gen 17+ | mlx/mlx/backend/metal/device.cpp:1046-1063 | gate is real but is `gen >= (arch == 'p' ? 18 : 17)`; "17 or later" is wrong for 'p' parts
RECORDED | the build is bound to the OS: wrong logits at 256+ rows | inferd/engine/build.sh:2-4; inferd/docs/RESULTS.md:946 | recorded as "do not lower the deployment target"; the remedy is that, not "refuse a mismatched host" as the primary control
RECORDED | in-place XOR flip needs a matching reader; 15-20% for int8 | inferd/docs/ARCHITECTURE.md:152-166 | "one forgotten reader returns garbage" is the source's own warning; no dated incident is attached
RECORDED | scratch sizing is a correctness bug: S x M x N split-K floats | inferd/docs/EXPERIMENTS.md:325-327; inferd/engine/src/qwen35.h:77-78, :518 | recorded: sized for a narrower projection than the split rule could catch, corrupted logits, fixed by kSplitMaxN
RECORDED | prompt-row steps invert the command-buffer split, 350-780 vs 45 ms | inferd/engine/src/qwen35.h:2305-2307 | cause "not found" is the source's own phrase; the recorded step had 18 rows, so "hundreds of prompt rows" is wrong
MISATTRIBUTED | missing residency set is a 30x regression: 81 ms/cycle, 2.8 tok/s | inferd/docs/EXPERIMENTS.md:349-354, :134 (K9); inferd/engine/src/gpu.h:35-42 | 81 ms was 97 verify tapes / 177 GiB from one-shot prefill, and K9 measured no gain from the set after; 2.8 vs 100 is 36x, on a 140 GiB pool only
RECORDED | large threadgroup tiles spill: 64-row int4 tile 10x slower than 32 | inferd/docs/EXPERIMENTS.md:78 (G11) | exact: "32 x 128 beat the others at every M; 64-row tiles spill (10x slower)"
RECORDED | repacked layout: 12-15% on M5 Max, slower on M5 Ultra, acceptance 2.82 -> 2.33 | inferd/docs/EXPERIMENTS.md:96 (G29); inferd/docs/MACHINES.md:130; inferd/docs/research/mlxfast-1780.md:126-127 | all three real; acceptance drop is "(cause not found)" and later read as a different-text effect, not a drafter fault
PLAUSIBLE | cache-resident benchmarks lie: 340 GB/s against a 307 GB/s specification | inferd/docs/EXPERIMENTS.md:77 (G10); inferd/docs/ARCHITECTURE.md:907; inferd/docs/TESTING.md:281 | mechanism recorded (SLC-served micro-benchmark, "misleading"); 340, 307, 9.4 MB and "M5 Pro" appear in no source here — 9.4 MB is consistent with a 4-bit 4096x4096 layer plus scales
PLAUSIBLE | a SIMT GEMM disguised: fp32 FMA lands at 3.8 TFLOP/s | NONE | no repository record; the skill's own baseline is 4 TFLOP/s (SKILL.md frontmatter). Measured f32 ALU is 14.8 TFLOP/s (EXPERIMENTS.md:58), so a naive GEMM at 3.8 is plausible
RECORDED | walk-order and swizzle tuning are not prefill levers: 963 -> 959-962 tok/s | inferd/docs/research/mlxfast-1780.md:114, :53, :135 | bit-identical QMM_BAND prototype, 963 -> 961/959/962, 8k 858 -> 849/827, kept off; "swizzle" and "a claimed gain was withdrawn" are the skill's words, not the source's
```

## Counts

| verdict | n |
|---|---:|
| RECORDED | 21 |
| PLAUSIBLE | 3 |
| INVENTED | 1 |
| MISATTRIBUTED | 1 |
| total | 26 |

## The two failures

### INVENTED — "correct logits, wrong attention lengths" (playbook, wrong output)

No source records a wrong-attention-length symptom at all. The page-geometry
material that does exist is a *performance* record:

- `inferd/docs/ARCHITECTURE.md:311-312`: the 128 x 48 x 256 matmul runs "when the
  four pages are physically contiguous (the allocator arranges that, section 8),
  **else per page or per 64-key half**." The kernel does not read past a
  non-adjacent group; it degrades to a smaller tile.
- `inferd/docs/ARCHITECTURE.md:353-356` and `EXPERIMENTS.md:131` (K6), `:132`
  (K7), `:313`, `:360-363`: non-contiguous pages cost 10-14% per verify step
  (10-22% in the v11 note). Symptom is step time, cause is allocator order.
- `EXPERIMENTS.md:116` (A13) is the only "256" cap in attention, and it is a
  speed choice, not a correctness boundary.

The entry is worse than unsupported: it teaches an engineer that a correctness
bug is possible where the engine has a fallback, and it names a check ("log the
physical page ids per tile") that would return consecutive ids on any healthy
pool and prove nothing. Delete it, or rewrite it as the recorded pair: *steps at
128k-256k get 10-14% slower after the pool fragments; log page ids per group and
if they are not consecutive look at `alloc_block`/`EVICT_BATCH`*. Note also that
the same playbook already carries that allocator story correctly under the
KV-pool entry.

### MISATTRIBUTED — "a missing residency set is a 30x regression"

Three claims, one source:

1. **81 ms per cycle at 16 sequences** — real, and already diagnosed in the
   repository as something else. `EXPERIMENTS.md:349-354`: symptom 16 x 6k at
   276 tok/s with ~150 ms/cycle unaccounted; evidence the host sat in
   `waitUntilCompleted`, 81 ms/cycle between submission and GPU start
   ("residency work"); **cause: `spec_test` prefilled all prompts in one step,
   sizing the GDN verify tapes for 96k tokens (97 buffers, 177 GiB), all bound
   every cycle**; fix: prefill one prompt per step, 758 tok/s, 93 ms/cycle.
2. **No gain from the set** — `EXPERIMENTS.md:134` (K9) records `MTLResidencySet`
   as "no gain once the tape sizing was fixed (16 x 6k)", opt-in;
   `MACHINES.md:133` repeats "no measured gain (`RESIDENCY=1` opt-in)".
3. **"30x"** — not recorded anywhere. The only tok/s pair is
   `gpu.h:41-42`: M3 Ultra, 140 GiB KV pool, 4k follow-up 2.8 tok/s, 100 with
   the set, 77 with a 64 GiB pool and no set. That is 36x, on one machine, with
   a pool near the working-set limit; `RESULTS.md:1583` shows the same pool also
   failing allocation under `RESIDENCY=1` ("ran out of GPU memory at the
   prime").

The engine's own comment (`gpu.h:35-38`) still asserts the residency cause for
the 81 ms, which is how the claim survived into the skill, but the dated
post-mortem in the same repository contradicts it. Two further records make the
absolute form unsafe: `splash/docs/internals.md:1113-1126` measures a
queue-attached set over everything as 10%, 37%, 2.7x and 5.8x *slower* per
decode cycle at 6/9/10/12 GiB of KV extents at 88% of the limit, and
`:1150-1152` measures a 10x cycle from 18 GiB of expert chunks in a queue set.
Residency is a sizing decision, not a free 30x.

Rewrite as: *every buffer bound by every command buffer is re-made resident per
submission; on the M3 Ultra a 140 GiB pool cost 2.8 vs 100 tok/s (4k follow-up),
77 with a 64 GiB pool and no set. It is not free: 81 ms/cycle at 16 x 6k was
traced to 97 verify tapes (177 GiB) bound per cycle, and Splash measures an
over-broad set 2.7-10x slower. Size the set to the working set; do not attach
the whole pool.*

## Causes stated more confidently than the source allows

1. **Residency (gotcha 7, and the same clause inside playbook entry 11)** —
   "is a 30x regression" / "cost 81 ms per cycle". Both are stated as facts
   about a missing set; see above. The 2.8 tok/s half is the only clean record.
2. **NAX gate (gotcha 2)** — "GPU generation 17 or later" drops
   `gen >= (arch == 'p' ? 18 : 17)` (`device.cpp:1059`). A part can pass the
   stated rule and fail the real one.
3. **Per-chip transfer (gotcha 9)** — "cut drafter acceptance" reads as a
   property of the layout. G29 says "(cause not found)"; `mlxfast-1780.md:126-127`
   later found it very likely a different-text effect ("bf16 activations vs
   W4A8's int8" changes the target's own continuation). Keep the number, drop
   the causal phrasing, and note the two sources disagree on the 8-row time
   (`MACHINES.md:130` 35.9 -> 31.5 ms; `EXPERIMENTS.md:96` 35.9 -> 30.9 ms).
4. **Prompt-row split (gotcha 6)** — "hundreds of prompt rows" is wrong: the
   recorded step is "the step that ends a 16k prompt (18 rows)". "Cause never
   found" is right, and the source's partial observation (the GPU idled between
   the early command buffers while the host encoded) is worth keeping.
5. **Prefill compute rate (playbook)** — the "+39%" is recorded, but 5 points of
   it are bit-identical GDN prefill kernels (`RESULTS.md:908`), and "the grouped
   path lost to bf16 at prefill sizes" has no measurement; `EXPERIMENTS.md:72`
   (G5) has quantized and bf16 prefill level at 1,707 / 1,632 / 1,699 tok/s. The
   nearest record is the open question at `:274`, "an int8 prefill tile that
   beats the bf16 ceiling | needs a different tile design".
6. **Roofline thresholds (playbook)** — "within about 25% of streaming
   bandwidth", "if it lands at 30%". No source frames a matvec this way; the
   records are 67% of peak for the decode-shaped GEMM (`EXPERIMENTS.md:56`), 87%
   for bf16 decode (G5) and ~815 GB/s for W4A8 at 3-16 rows on the Ultra
   (`MACHINES.md:130`). Give the threshold as a measured band, or cite one.
7. **Cache-resident numbers (gotcha 10)** — the mechanism is recorded twice
   (`EXPERIMENTS.md:77`, `ARCHITECTURE.md:907`); 340 GB/s, 307 GB/s, 9.4 MB and
   the machine are not. The 9.4 MB figure is arithmetically consistent with a
   4-bit 4096 x 4096 layer (8.4 MB codes + 1.0 MB scales), so it is probably a
   real hand calculation, but it is not a record and should not be presented as
   "one reported 340 GB/s against a 307 GB/s specification".
8. **Cross-chip threshold (playbook entry 13)** — the three numbers are exact,
   but `gqa-prefill.md:66-67` says in terms: "These rows have different head
   geometries and must not be pooled into a cross-device speedup." The playbook
   pools them ("a 12.5% win at 10 cores became a 36% loss at 20"). Keep the
   numbers, say the geometries differ.
9. **SIMT baseline (gotcha 11)** — "3.8 TFLOP/s" has no repository record and
   conflicts with the skill's own frontmatter ("a SIMT-only GEMM at 4
   TFLOP/s"). Cite the baseline run or give a range.

## What the good entries have in common

Every RECORDED entry above can be traced to a dated post-mortem with a symptom,
an ablation and a fix: `EXPERIMENTS.md` §12 for NaN, group size, scratch and the
tape sizing; `MACHINES.md` for the M4 and the drafter `fc` overflow;
`qwen35.h`'s comments for the split and the row-view offset. The three
PLAUSIBLE entries are the ones with no such post-mortem, and two of them (SIMT,
cache-resident) are load-bearing teaching points rather than fixes — they
should say so in the text.
