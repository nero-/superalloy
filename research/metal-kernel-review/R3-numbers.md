# R3 — Number audit of the metal-kernel skill

Reviewed 2026-11-11. Files audited: `~/.agents/skills/metal-kernel/SKILL.md`,
`references/chip-matrix.md`, `references/kernel-patterns.md`.

Method: every number was traced to an opaque primary source, not to a summary
or to the claim ledger (`research/superalloy-metal-backend/claims.jsonl`,
`research/weights-formats-engines/claims.jsonl`). The ledger was consulted only
to see where a skill number may have come from, and twice it was the corrupting
step (P11-04, P12-08). Machine, shape, date and stated-machine were checked
separately for each number.

Legend: `path:line` is the primary source of the value, not the place the skill
cites. Where a source is a code comment or code constant, that is treated as
opaque and acceptable.

---

## A. `references/chip-matrix.md`

VERDICT | number and claim | source path:line | correction
---|---|---|---
CORRECT | matmul2d/MPP present on M5 and later | mlx/backend/metal/device.cpp:1059 | gate is `gen >= 17` (18 for phone parts), so "M5-and-later in practice" holds
CORRECT | NAX needs macOS 26.2 and gen 17 (18 phone) | mlx/backend/metal/device.cpp:1053-1059 | exact: `gen >= (arch=='p' ? 18 : 17)`, SDK 26.2 — this is MLX's gate, not inferd's
CORRECT | 1,135–1,142 GB/s streaming read, M5 Ultra | inferd/results/micro-2026-10-29-r2.txt:2-4 | 1,137.7 / 1,141.7 / 1,134.8 GB/s at 1/4/16 GiB; both ends rounded up, defensibly
CORRECT | 124.2 TFLOP/s fp16 matmul2d at 4096³, 128×64 tile | same:8 | 1.107 ms, NT; kernel really is `matmul2d` (micro/kernels.metal:31-32, execution_simdgroups<4>)
CORRECT | 63.8 TFLOP/s at the 64×32 tile | same:5 | non-transposed variant; the transposed one is 63.9 (line 6)
CORRECT | 223 TOPS int8×int8→int32, 4096³, M5 Ultra | inferd/docs/ARCHITECTURE.md:51; EXPERIMENTS.md:57 | Ultra, 30 Oct, study log "W4A8" — no separate micro-bench line exists
WRONG | "decode-shaped MLP GEMM flat at 0.23 ms from M=1 to M=64" | inferd/docs/RESULTS.md:1608; micro:9-30 | source says 0.23–0.24 ms (M=1 0.227, M=64 0.238, 32×128): keep the range
CORRECT | M5 Pro ~292 GB/s effective decode | inferd/docs/MACHINES.md:13 | 16 GB weight pass / 55 ms = 291 GB/s; "effective", not peak
CORRECT | M5 Pro 27B 4-bit prefill 424–463 tok/s at 8k GPU-only | inferd/docs/RESULTS.md:909 | 3 Nov, PF8-off arm; note MACHINES.md:52 lists a different day at 451–475
MISATTRIBUTED | 823–837 tok/s "with int8-on-packed-weights" | inferd/docs/RESULTS.md:909 vs :1123-1133 | 823–837 is PF8 (rotated int8, +22.7 GiB copies); packed-weight QA8 has only first-token numbers (9.3/39.7 → 5.9/25.7 s)
CORRECT | M6 ~159 GB/s effective | inferd/docs/MACHINES.md:12 | 16 GB / 100 ms plain decode step = 160 GB/s; M6, 12-core
MISATTRIBUTED | M6 "~15 TFLOP/s" in the fp16 matmul2d column | inferd/docs/MACHINES.md:53 | that is MLX quantized-GEMM prefill throughput (~80% of bf16 peak), not a measured matmul2d ceiling
CORRECT | M6 Neural Engine 22.7 TFLOP/s | inferd/docs/MACHINES.md:67 | one FFN unit, 1,024 rows, 0.71 ms
CORRECT | M4 Pro ~225 GB/s effective | inferd/docs/MACHINES.md:17 | 15 GB at 15 tok/s = 225 GB/s, 20-core, no NAX
MISATTRIBUTED | M4 Pro "~6.2 TFLOP/s" in the matmul2d column | inferd/docs/MACHINES.md:68, :214 | that is MLX `mlx_qmm_sg` at 2,048 rows, simdgroup path, 4-bit weights — not matmul2d, not fp16
CORRECT | 1.2 TB/s spec real to ~5% | micro:2-4 | 1,200 → 1,141.7 is 4.9% below spec
CORRECT | int8/fp16 ratio 1.8× | ARCHITECTURE.md:51 | 223/124.2 = 1.80
CORRECT | 33/25/13 max-vector rows, gen-17 non-ultra | mlx/backend/metal/quantized.cpp:92-112 | read straight from `get_qmv_batch_limit`
CORRECT | 32/18/12 on ultra-class parts | quantized.cpp:113-129 | the `case 'd'` branch
CORRECT | MLX keeps the vector kernel on ultra parts | quantized.cpp:89-147 | arch-letter decode ('d' = ultra) matches S314
CORRECT | prefill prompt frame 2,048 rows on gen 17, 512 earlier | TensorFold/docs/recipes/qwen3.8-27b.md:66 | TensorFold, not a "ledger"; M5 = 2,048 only when nothing else decodes
MISATTRIBUTED | "1,024 for routed-expert models" as a prompt frame | TensorFold/docs/recipes/qwen3.8-flash-next.md:306 | 1,024 is the grouped-expert kernel's window, a different shape; and it is a recipe doc
CORRECT | split K below 480 tiles on ≥60 cores, else 3× cores | inferd/engine/src/qwen35.h:1323 | literal: `g.cores >= 60 ? 480 : 3 * g.cores`
CORRECT | cap 6× cores for 16-row, 12× for 32-row tiles | qwen35.h:1328 | `(TM == 16 ? 6 : 12) * g.cores`
CORRECT | ANE 8 of 34 FFN units on an M5 Max | splash/docs/internals.md:962 | Splash's calibration, best of its sweeps
CORRECT | 14–15 units on an M5 Pro | splash/docs/internals.md:962-963 | same sentence, same source
CORRECT | 25–26 units on an M6 | splash/docs/internals.md:963 | same; not inferd's 24 (MACHINES.md:67) — different engine, both true
CORRECT | split admitted only on a predicted 5% gain | splash/docs/internals.md:964 | "The split runs if T there gains 5% on the GPU alone"
CORRECT | Splash's calibration gives the Ultra 3.8% | inferd/docs/EXPERIMENTS.md:186; MACHINES.md:71 | second-hand: Splash's own docs do not state it; do not confuse with RESULTS.md:1261 (attention = 3.8%)
CORRECT | repack +12–15% on M5 Max, slower on Ultra, 2.82→2.33 | inferd/docs/EXPERIMENTS.md:96 | lane4, G29; acceptance drop's cause never found
CORRECT | 12.5% gain at 10 cores, 33–36% loss at 20/40 | vllm-metal/docs/gqa-prefill.md:62-65 | −12.51/−11.83 at 10; +36.29/+36.65 at 20; +33.15/+36.63 at 40 — kernel timings, different head geometries
CORRECT | no 80-core NAX host measured; Ultra optimum unknown | vllm-metal/docs/gqa-prefill.md:66 | "No available NAX execution host / Not measured"
CORRECT | 16 GB / 1.14 TB/s = 14 ms; measured 16.7–17.1 ms | inferd/docs/MACHINES.md:39; RESULTS.md:1608 | 14.0 ms floor, Studio
CORRECT | 93% of an 8k prefill is the GEMM, no NAX | inferd/docs/MACHINES.md:213 | M4 Pro, PROF_KERNELS 93.0%
CORRECT | ~90% of peak with NAX | inferd/docs/MACHINES.md:51 | MLX qmm ~115 of the 124 bf16 ceiling, Studio
UNSUPPORTED | "crossover near M = 54 rows (108 FLOP per byte)" M5 Ultra | — | derived 124 TFLOPS/1.14 TB/s, not a measurement; only in ledger P11-04 (type I, Preliminary). Label it arithmetic

## B. `references/kernel-patterns.md`

VERDICT | number and claim | source path:line | correction
---|---|---|---
CORRECT | two-row matvec spills by M=8: 381 ms per step | inferd/docs/ARCHITECTURE.md:243-244; EXPERIMENTS.md G2:66 | qmv4, R=8
CORRECT | split below 480 tiles on ≥60 cores; counts 8,4,2 | inferd/engine/src/qwen35.h:1321-1330 | literal loop `for (int c : {8, 4, 2})`
CORRECT | grid cap 6× / 12× cores by tile height | qwen35.h:1328 | as above
NOTE | split-K scratch needs S×M ≤ 1,024 rows and N ≤ 34,816 | qwen35.h:77-78 | not in the skill: `kSplitRows` 1024, `kSplitMaxN` 34816 are what make "size the scratch for the widest projection" actionable
CORRECT | int8 × int4 signed is 15–20% faster than unsigned | inferd/docs/EXPERIMENTS.md:75 | G8, in-place `q ^ 8` flip
CORRECT | kOff 8 for 4-bit, 128 for 8-bit | inferd/engine/src/qwen35.h (a8 epilogue); EXPERIMENTS.md:57 | matches `S·sx·Σ(q−kOff)xq + …` in ARCHITECTURE.md:154
CORRECT | bf16 dequant-into-threadgroup reached ~115 TFLOP/s on M5 Ultra | inferd/docs/ARCHITECTURE.md:254 | MLX NAX qmm at 2,048 rows; 115/124 = 92.7%, "~90%" is the source's own rounding
WRONG | packed-int8 path "raised a 27B from 1,841 to 2,650 tok/s at 16k" | inferd/docs/RESULTS.md:1131 vs :908 | QA8 is 2,385 (PF8) → 2,650, Studio 16k; 1,841 → 2,555 is PF8. The pair given double-counts PF8
MISATTRIBUTED | "32–47 TOPS at 64-wide K vs 87–99 with all of K" | inferd/engine/kernels/pf8.metal:2-4 | laptop M5 Max, 4096×6144×2560, and the preceding bullet is Ultra — machine omitted, reader infers Ultra
CORRECT | 64-wide K runs lose to bf16 at prefill sizes | pf8.metal:4-5 | "W4A8's per-row-per-64-group scales force 64-wide runs"
CORRECT | mode table: 1 / 2–5 / 6–8 / 9–256 / ≥64 | inferd/docs/ARCHITECTURE.md:280-286 | modes 0/5/4/6/1 with `NAX_MPP_MIN` 6, `CHUNK_TILE_MAX` 256, `FLASH_ROWS` 64
CORRECT | 2–5 rows use a 32-row tile; 6–8 a 48-row tile | ARCHITECTURE.md:282-283 | `q_pack32`/`attn_mpp8…r32` vs `q_pack48`/`attn_mpp8`
CORRECT | a 32-token page is exactly one 32-position tile | ARCHITECTURE.md:309, :305 | attn_paged_nax packs 6 heads × ≤5 rows in one 32-row tile
CORRECT | a 128-key group needs four adjacent pages, 128×48×256 | ARCHITECTURE.md:313-317, :352-354 | per-128-key-group matmul; allocator keeps groups of 4
MISATTRIBUTED | "scattered pages cost 10–22% per verify step at long context" | inferd/docs/ARCHITECTURE.md:370-372; EXPERIMENTS.md:313 | per verify step at 128k–256k is 10–14%; the 22% is the total recovery from grouped allocation
CORRECT | 1,024 / 128 / max(128, 2×cores) threadgroups per layer | ARCHITECTURE.md:297-300 | `ATTN_SPLIT_TGS` 1024, `_MPP` 128, `_ONE` max(128, 2×cores)
CORRECT | grouped layout tuned at 10 cores regressed ~36% at 20/40 | vllm-metal/docs/gqa-prefill.md:64-65 | duplicate of chip-matrix row; still correct
CORRECT | folding split-K saved 290 dispatches and ran 0.8 ms slower | inferd/engine/src/qwen35.h:1506-1507 | 23.9 → 24.7 ms at 8 rows, Studio
CORRECT | a final-store branch made the kernel 1.7× slower | inferd/docs/EXPERIMENTS.md:76 | G9; became a template parameter
CORRECT | one command buffer per step, committed in ~16-layer chunks | ARCHITECTURE.md:212, :799 | `CB_SPLIT` = 16 in the server, 0 in tools
MISATTRIBUTED | "1,377 dispatches at 3–4 µs" | inferd/docs/EXPERIMENTS.md:62 | machine is the M5 Max laptop, 30 Oct; the skill states none and pairs it with an Ultra figure
MISATTRIBUTED | "4–5.5 ms of a 29 ms cycle" | inferd/docs/ROADMAP.md:147-149 | 29.1 ms is the Studio (Ultra) single-stream cycle at 5.3 tok/cycle; 4.1–5.5 ms is laptop dispatch cost
CORRECT | fusion: 1,300 → 698 dispatches, 16.9 → 11.2 ms | inferd/docs/RESULTS.md:632 | Qwen3.8-Flash-Next, Mac Studio, 1 Nov; "a different model" is right

## C. `SKILL.md`

VERDICT | number and claim | source path:line | correction
---|---|---|---
MISATTRIBUTED | "3.8 TFLOP/s against tens on the tensor path" | research/weights-formats-engines/baseline/notes.md:70; baseline/RESULT.md:64 | it is the baseline agent's own report: M5 Pro, M=2048, K=N=4096, 4-bit SIMT, 18.1 ms; RESULT.md says it cannot be regenerated. "Tens" is the M5 Ultra's 124 — no M5 Pro tensor number exists, so the comparison crosses chips
CORRECT | the baseline called the tensor path "a 10-15% lever" | baseline/RESULT.md:31-35 | verbatim in its own note
CORRECT | cache-resident trap: 9.4 MB, 340 GB/s vs 307 GB/s spec, M5 Pro | baseline/notes.md:70, :92; RESULT.md:34-36 | M=1, K=N=4096 one layer; machine is stated
CORRECT | 16-bit and int8 paths hold KL near 1e-3 | inferd/docs/RESULTS.md:1131, :909 | QA8 0.00123, PF8 0.00144, W4A8 band ~0.002
CORRECT | 64-row int4 tile was 10× slower than 32 rows | inferd/docs/EXPERIMENTS.md:78 | G11, "64-row tiles spill (10× slower)"
CORRECT | XOR flip is 15–20% faster for int8 activations | EXPERIMENTS.md:75 | same G8 as pattern 2
MISATTRIBUTED | "81 ms per cycle at 16 sequences" | inferd/engine/src/gpu.h:35-36 | value right, machine omitted: M5 Ultra, 16 × 6k, 30 Oct (EXPERIMENTS.md:349-352)
CORRECT | a 140 GiB KV pool fell to 2.8 tok/s without the set | gpu.h:41-42 | M3 Ultra, 4k follow-up, 2.8 → 100 tok/s with the set
UNSUPPORTED | "a missing residency set is a 30x regression" | gpu.h:41-42 | measured ratio is 36× (2.8 → 100), and it is the M3 Ultra case; the 81 ms case is the M5 Ultra. No source states 30×
WRONG | splitting a step "that carries hundreds of prompt rows" cost 350–780 ms vs 45 ms | inferd/engine/src/qwen35.h:2305-2307 | the step was 18 rows, ending a 16k prompt, on Flash-Next (2 Nov); the GPU idled between early buffers. Fix the shape and name the model
MISATTRIBUTED | 963 → 959–962 tok/s for a bit-identical walk-order port | inferd/docs/research/mlxfast-1780.md:114 | value right, machine omitted: the M5 Max laptop, QMM_BAND RB 4/8/16, 1,065-token prefill

## D. Metadata and uncited numbers

VERDICT | number and claim | source path:line | correction
---|---|---|---
WRONG | metadata: baseline "shipped a SIMT-only GEMM at 4 TFLOP/s" | baseline/notes.md:70 | body and source both say 3.79 → "3.8"; the frontmatter's 4 disagrees with its own body
UNSUPPORTED | metadata: "triggering 10/10 on a 10-query probe set" | — | no artifact in either skill directory or the research tree; the skill ships `scripts/check_kernel.py`, not a probe set

---

## Counts

| Verdict | Rows |
|---|---:|
| CORRECT | 53 |
| WRONG | 4 |
| UNSUPPORTED | 3 |
| MISATTRIBUTED | 11 |
| NOTE (omission) | 1 |
| **Total audited** | **72** |

By file: chip-matrix 36 rows (30 C, 1 W, 1 U, 4 M); kernel-patterns 23 rows
(17 C, 1 W, 4 M, plus 1 omission note); SKILL.md 13 rows (11 in the body:
6 C, 1 W, 1 U, 3 M; 2 in frontmatter metadata: 1 W, 1 U).

## Blocking items

1. **chip-matrix, M5 Pro row: "823–837 with int8-on-packed-weights".** The
   number is PF8 (Hadamard-rotated int8 with a +22.7 GiB weight copy), not
   QA8 (packed weights). They are different kernels from different days, and
   on the M5 Pro the PF8 arm was forced: the KV pool fell 28.9 → 6.2 GiB and
   every 16k context was evicted (RESULTS.md:911). The packed-weight path has
   no 8k tok/s figure at all on that machine, only first-token 9.3/39.7 →
   5.9/25.7 s.

2. **kernel-patterns §3: "1,841 to 2,650 tok/s at 16k".** Mixed pair. PF8 is
   1,841 → 2,555; QA8 is 2,385 → 2,650 (both Studio 16k, RESULTS.md:908, 1131).
   As written the bullet credits the packed-weight change with PF8's gain plus
   its own.

3. **kernel-patterns §8: "1,377 dispatches … of a 29 ms cycle".** Two machines
   fused into one sentence. 1,377 dispatches at 3–4 µs is the M5 Max laptop
   (EXPERIMENTS.md:62, "Max, 10-30"); 29.1 ms is the Studio's single-stream
   cycle at 5.3 tokens/cycle (ROADMAP.md:147). On the laptop the step is
   32–45 ms and throttles.

4. **SKILL.md: "3.8 TFLOP/s against tens on the tensor path".** It is the
   baseline's own unreproducible self-report (M5 Pro, M=2048, K=N=4096, 4-bit,
   fp32 SIMT — baseline/notes.md:70, disowned in baseline/RESULT.md:64), while
   "tens" comes from the M5 Ultra's 124.2. The frontmatter says 4 TFLOP/s for
   the same run. Keep 3.79 as the baseline's report, name the M5 Pro, and stop
   presenting it as a measurement of the tensor path on the same chip.

5. **SKILL.md: "a step that carries hundreds of prompt rows … 350–780 ms".**
   The incident was an 18-row step ending a 16k prompt on Qwen3.8-Flash-Next
   (qwen35.h:2305-2307, 2026-11-02 night). The mechanism is right (GPU idle
   between early command buffers), the shape is wrong, and a reader will
   disable the split for the wrong kind of step.

6. **kernel-patterns §4: "scattered pages cost 10–22% per verify step".**
   Per verify step at 128k–256k is 10–14% on three separate docs
   (ARCHITECTURE.md:370, MACHINES.md:121, RESULTS.md:364). The 22% is the whole
   recovery from grouped allocation (EXPERIMENTS.md:313: 128k × 4 241 → 270,
   256k × 1 95 → 111). Do not attach 22% to a single verify step.

7. **chip-matrix, M6 and M4 Pro rows: 15 and 6.2 TFLOP/s sit under "fp16
   matmul2d".** Both are quantized-GEMM/prefill rates on the simdgroup path
   (MACHINES.md:53, :68, :214). The table's whole purpose is telling a reader
   what the tensor path will give them per chip, and these two cells are the
   only figures in it that are not matmul2d.

## Non-blocking, worth fixing

- "flat at 0.23 ms" → 0.23–0.24 ms (RESULTS.md:1608).
- "1,024 for routed-expert models" is a grouped-expert kernel window
  (recipes/qwen3.8-flash-next.md:306), not a prompt frame, and the source is a
  recipe, not "one engine's ledger".
- "30x regression" → 36× (2.8 → 100 tok/s), and it is the M3 Ultra case; the
  81 ms/cycle case is the M5 Ultra.
- "32–47 TOPS … 87–99" is the M5 Max laptop at 4096×6144×2560 (pf8.metal:2-4);
  say so, since the previous bullet is the Ultra.
- The M=54 / 108 FLOP-per-byte crossover is arithmetic from 124 TFLOPS and
  1.14 TB/s, not a measurement; label it derived.
- The skill omits the two constants that make the split-K scratch rule
  actionable: `kSplitRows` 1024 (S×M) and `kSplitMaxN` 34816 (qwen35.h:77-78).
- `963 → 959–962` needs "M5 Max laptop" attached (mlxfast-1780.md:114).
