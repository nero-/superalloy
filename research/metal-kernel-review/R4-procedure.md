# R4 — Procedure audit: completeness and actionability

Reviewed 2026-11-11. Files audited: `~/.agents/skills/metal-kernel/SKILL.md`
(196 lines), `references/kernel-patterns.md`, `references/bench-protocol.md`,
with `references/chip-matrix.md`, `references/format-contract.md`,
`references/debug-playbook.md`, `assets/kernel-template.metal` and
`scripts/check_kernel.py` read for consistency.

## Method

I played the part: a competent engineer with the skill and nothing else, on an
M5 Pro (20 cores, 64 GB, gen-17 non-ultra, NAX present), writing three kernels —
(a) an int8 prefill GEMM, (b) a decode matvec, (c) a paged attention kernel —
for a 27B hybrid. For each step I asked two questions: *could I execute this
without guessing*, and *if I execute it exactly as written, is the result
wrong or slow*. Every claim below was then checked against the pinned sources,
not against the corpora that produced the skill:
`inferd/engine/kernels/{qa8,w4a8,pf8,attn_paged,qmvb}.metal`,
`inferd/engine/src/{qwen35.h,scheduler.h,gpu.h,ane.h}`,
`splash/runtime/metal/kernels/{common/paged_attention_tile.h,common/paged_store_row.h,prefill/paged_attention*.metal,shared/kv_stage.metal}`,
`mlx/backend/metal/kernels/steel/gemm/nax.h`. Line numbers point at the primary
source of the value or constraint, not at a summary.

Two things I did with the tooling rather than by reading:

- `python3 scripts/check_kernel.py` on `inferd/engine/kernels/qa8.metal` +
  `qwen35.h` returns 2 errors and 2 warnings on a kernel that is correct and
  shipped (MK01/MK02 because the gate and the fallback live in other files;
  MK10 because `& 0x0f0f0f0f` is not matched as a mask).
- A four-line kernel with two unmasked nibble shifts, a GEMM-shaped entry point
  and no MMA instruction at all scans **clean, exit 0**.

So the scan is not merely "not the gate" (which `SKILL.md:157` says); on this
evidence it is anti-correlated with correctness at the margins, and an engineer
who uses it as a smoke test is worse off than one who does not.

## Findings

Severity: BLOCKING = following the text produces a wrong kernel or an
unfollowable step. COSTLY = works, but slow, fragile, or burns a debugging
cycle. COSMETIC = misleading wording.

| # | severity | location | problem | exact replacement text |
|---|---|---|---|---|
| B1 | BLOCKING | `references/kernel-patterns.md:§1` (decode matvec formula) | The formula accumulates **unsigned** codes (`q·x`, `scale·acc + bias·Σx`). `SKILL.md:114-115` recommends XOR-flipping packed codes to signed for the int8 path (`q^8`), after which §1 is short by `kOff·S·Σx` per group and silently wrong. §2 has the corrected form; §1 never points at it. `w4a8.metal:8-10` states the algebra the flip requires. | "Unsigned codes only: `Σ(q·x)` then `S·acc + B·Σx`. Flipped/signed codes need `Σ(q−kOff)·x` and `(B + kOff·S)·Σx`, kOff 8 (4-bit) or 128 (8-bit); see §2. One reader that forgets returns garbage." |
| B2 | BLOCKING | `references/kernel-patterns.md:§3` (int8 activations) | The group loop is `groups = K/64` and `nblk = groups/4` — integer divisions with no remainder path (`qa8.metal:64,117`). Any K not divisible by 256 drops its last one to three groups and returns a plausible wrong answer. The host gate that prevents this (`K % 256 == 0 && N % 32 == 0`, `qwen35.h:1159-1161`) is nowhere in the skill. | "Require `K % 256 == 0` and `N % 32 == 0` for the int8 path: the group loop is `(K/64)/4` with no remainder, so a shorter K silently drops its tail groups. Assert both in host and kernel." |
| B3 | BLOCKING | `references/kernel-patterns.md:§3`, `SKILL.md:5` (dequantization) | The int8 prefill path needs a **separate activation-quantizer kernel encoded before the GEMM**, producing a K-permuted int8 row plus `[group][row] = (amax/127, amax/127·Σq)`. It is a third of the path's work, appears in no pattern, no step, and no ordering statement; a GEMM written from §3 reads uninitialised bytes. | "Add pattern 'activation quantizer', encoded immediately before every int8 GEMM in the same command buffer: one simdgroup per (row, 64-group) writes the permuted int8 row and `[g][m] = (amax/127, that × Σq)`; the GEMM reads both." |
| B4 | BLOCKING | `references/kernel-patterns.md:§4` (paged attention) | There is no softmax in the paged-attention pattern at all: no `1/sqrt(HeadDim)` score scale, no base-2 fold, no running max, no lazy rescale of the fp32 accumulator, no renormalisation on split combine. Every one is mandatory and each fails silently. `paged_attention_tile.h:155-157,215-250`, `attn_paged.metal:107,173`. | "Scale scores by `1/sqrt(HeadDim)·log2(e)` (0.1275 at Dh 128, 0.0902 at 256) so one `exp2` serves. Keep a per-row running max; when it grows rescale the accumulator and the sum by `exp2(old−new)`; sum the denominator in fp32." |
| B5 | BLOCKING | `references/kernel-patterns.md:§4`, `SKILL.md:5` | No KV-store kernel exists among the eight patterns, and nothing says it must be a **separate dispatch that completes before the attention reads it**. A Metal kernel has no grid-wide barrier, so fusing the append into the attention kernel races every other threadgroup reading that page. `paged_attention_store.metal:3-7` is a separate kernel for this reason. | "Write the new K/V rows in their own kernel, one dispatch ahead of the attention reading them. Metal has no grid-wide barrier: a write fused into attention races every other threadgroup touching that page." |
| B6 | BLOCKING | `SKILL.md:8` and the gate, artifact 3 | "Against the measured ceiling" is unexecutable: no formula, and `chip-matrix.md:27` has **no** fp16 `matmul2d` figure for an M5 Pro (the stated target): both tensor columns read "not measured here". The gate's third artifact cannot be produced from the skill's own data. | "Measure your ceilings first, on your chip: a 4096³ fp16 `matmul2d` kernel for the tensor rate, one full weight walk for bandwidth. Then `t = max(bytes/BW, 2MNK/peak)`, `bytes = 2MK + NK·bits/8 + 4NK/group`, intensity = FLOP/byte." |
| B7 | BLOCKING | `SKILL.md:24-31` (the gate) | Three artifacts miss the **boundary-shape** class: a kernel correct at M=512 and wrong at M=BM±1, at N%32=1, or at K%256=64 passes top-1 and cosine forever. inferd's own QA8 gate crosses chunks 1/24/256/1536 for exactly this reason (`RESULTS.md:1135`). | "Add a fourth artifact: an exact-match sweep of boundary shapes — M at tile−1, tile, tile+1; N % 32 ± 1; K % 256 ± 64; both head dims — against the reference within 1e-6, per shape, not on prompts." |
| B8 | BLOCKING | `references/kernel-patterns.md:§4` "Constraint", `SKILL.md:5` "Mask partial tiles" | Unactionable, and "mask" is the wrong single verb. Correct kernels use three distinct mechanisms: clamp the *address* (`min(page, last)`, `min(row, M-1)`), mask the *arithmetic* (one unsigned compare covering causal and window ends), and zero-*write* rows past `active_rows`. Also an inactive simdgroup must not return early before a threadgroup barrier. `attn_paged.metal:92,173`; `paged_attention_tile.h:404-405,492-495`; `qa8.metal:75-77`. | "Three rules, not one: clamp every address (`min(row, M-1)`, `min(page, last)`), mask the arithmetic with one unsigned compare against a per-row limit, and zero-write output rows past `active_rows`. Never early-return ahead of a threadgroup barrier." |
| B9 | BLOCKING | `SKILL.md:2` (shape contract) | Step 2 asks only for M bands and one threshold. Every source kernel hard-codes KV heads and query-heads-per-KV-head, head dim, page tokens and stride divisibility, and a wrong constant is silently plausible: inferd needed a second `GQ_` template for 6 vs 8 (`attn_paged.metal:54-56`), and splash rejects a query stride not divisible by the page (`paged_attention_tile.h:49`). | "List the compile-time constants beside the M bands: KV heads, query heads per KV head, head dim, page tokens 32, every divisibility (K % 256, N % 32, stride % 32). Assert each in the host before encoding." |
| B10 | BLOCKING | `SKILL.md:1` (numeric contract) | The contract covers the **weights only**. Nothing states the activation contract: signed int8, **one scale per row per 64-group**, `amax/127`, no zero point, and the `Σq` term carried alongside. One scale per row instead costs KL 0.049 / top-1 89% (`qa8.metal:14-16`), and `pf8.metal:4-6` shows the escape hatch is a load-time Hadamard rotation of both weights and activations. | "Add the activation contract: signed int8, one scale per row per 64-group, `amax/127`, no zero point, `(sx, sx·Σq)` per group. One scale per row needs a sign-flipped 512-wide Hadamard rotation on weights and activations, else it costs 20× in KL." |
| C1 | COSTLY | `SKILL.md:3` ("Choose what the tensor unit sees") | No decision procedure. The choice is decidable from four numbers, and the wrong default is 4–10× slow with no signal that a choice was missed. Nor is the descriptor's signature explained: `matmul2d_descriptor(M,N,K,f,f,f,mode)` takes three unexplained booleans that differ between MLX's GEMM (`nax.h:401-408`, `true`) and QA8's (`qa8.metal:96-99`, `false`); a wrong flag computes a plausible wrong tile. | "Decide from numbers: int8 activations iff `K % 256 == 0`, `N % 32 == 0`, `M ≥ 256`, `K ≥ 1024`; else bf16-dequantize-into-threadgroup. Record the descriptor's three booleans; validate one 16×32 tile against a scalar loop." |
| C2 | COSTLY | `references/kernel-patterns.md:§3` last sentence | "Per-group scales that force 64-wide runs lose to bf16 at prefill sizes" contradicts the bullet four lines above it. QA8 **is** per-group int8 on packed weights and cut M5 Pro first token from 9.3 s to 5.9 s at 4k (39.7 → 25.7 s at 16k, `RESULTS.md:1133`). Followed literally, the sentence deletes the skill's own headline win. | "Per-group scales cost the wide K run; per-group int8 still won 1.6× on first token because it needs no weight copy. Compare the paths at equal memory, not against a group-free bound: rotation buys rate and costs copies." |
| C3 | COSTLY | `references/kernel-patterns.md:§4` second Constraint | "A 128-key group needs four physically adjacent pages for a single 128×48×256 matmul" is one engine's layout, not a constraint: both sources resolve every 32-token page through the table (`attn_paged.metal:112`, `paged_attention_tile.h:345-350`). Following it as written forces an allocator rewrite (4-page groups, batched eviction) for a gain measured from a different cause. | "Contiguity is a layout choice, not a requirement: both engines resolve each 32-token page through the table. Only a kernel loading one 128×D slab needs four adjacent pages, so measure scattered versus contiguous before constraining the allocator." |
| C4 | COSTLY | `references/kernel-patterns.md:§4` table and note | "Chunk tiles claim 9–256 rows only when the sequence's start position passes a threshold" — the threshold never appears — and "read the dispatch condition in the source before copying the table" is unactionable for anyone without that source. Half the table's rows overlap by the author's own admission. | "Give the condition: chunk tiles at 9–256 new rows when the start position is past 1,024, gather+flash otherwise; name the chip and core count each row was measured on. A table needing another repository is not a table." |
| C5 | COSTLY | `SKILL.md:6`, `references/kernel-patterns.md:§8` ("exactly one `waitUntilCompleted` per step") | False in two shipped configurations on the target machine. A tree step must build the tree from GPU output mid-step and so waits there (`scheduler.h:1810`); the Neural Engine split, which `chip-matrix.md:45-47` gives 14–15 units on an M5 Pro, costs "three command buffers and two host waits a layer" (`ane.h:325`). | "One wait per dependency the host must observe, not per step: a tree build needs one mid-step, and an ANE split costs three command buffers and two waits a layer. Log both counts per step." |
| C6 | COSTLY | `SKILL.md:6` vs `SKILL.md:119-122` | Step 6 orders a fixed layer-chunk split; the gotcha says a prompt-carrying step must use 0 or pay 350–780 ms against 45 ms. An engineer implementing step 6 as written builds the one configuration the gotcha forbids, and nothing in step 6 says the width is conditional. | "Keep split width a per-step parameter, defaulted to 0 whenever the step carries more than ~64 prompt rows: a fixed 16-layer split cost 350–780 ms of host time against 45 ms unsplit, and the cause was never found." |
| C7 | COSTLY | `references/bench-protocol.md:7-18` (recorded columns) | GB/s is never defined as *which* bytes. At group 64 with bf16 scale and bias the metadata is 0.5 bits per weight — 11% of the read, the same size as the protocol's own 10% noise threshold, and enough to move a verdict between "good" and "excellent". `format-contract.md:31-34` has the numbers; the bench protocol does not. | "Define bytes term by term: `2·M·K` activations + `N·K·bits/8` weights + `4·N·K/group` scale and bias, plus the KV read for attention. State which terms are counted: metadata alone is 11% at group 64, 4-bit." |
| C8 | COSTLY | `SKILL.md:29` (gate artifact 2) | "Every disposable buffer filled with garbage" names no buffer and no pattern. Filling with zeros hides exactly the uninitialised-read bugs it targets; filling with NaN returns NaN everywhere and proves nothing. Neither a reader nor a script can execute this sentence. | "Name the buffers — split partials, activation-quant row, page table, attention scratch, output before its first write — and the pattern: `0xCD`, never 0 or NaN. Run twice for identical output, then once with NaN to find who reads it." |
| C9 | COSTLY | `references/bench-protocol.md:36-43` | Nothing requires run-to-run determinism. splash keeps its split denominator in original order precisely because "a parallel sum … changes speculative acceptance on real model prompts" (`paged_attention_tile.h:444-445`). Top-1, cosine and a poisoning replay all pass a kernel whose last bits vary per run and whose sampler therefore diverges. | "Add: identical input must produce bit-identical output across three fresh processes. Fix reduction order explicitly — split order, not a tree sum — because a parallel denominator changes speculative acceptance on real prompts and no gate artifact would show it." |
| C10 | COSTLY | `references/kernel-patterns.md:§4, §7` | On the tensor path the probabilities are cast to bf16 before P·V, so three things follow that the text never states: the denominator must be summed from the fp32 exponentials, V's per-token quantisation scale must be folded into P, and masked positions must be forced to exactly `0.0f` so a garbage V cannot leak through the cast. `paged_attention_tile.h:236-262`. | "Sum the denominator from fp32 exponentials before casting P to bf16; fold V's per-token scale into P; force masked positions to exactly `0.0f` before the cast, so no stored value can leak through a zero probability." |
| C11 | COSTLY | `references/chip-matrix.md:65-67` | "The weight-stationary crossover sits near M = 54 rows (108 FLOP per byte)" is only true for 16-bit weights. At 4-bit + metadata (0.5625 B/weight) intensity is `2M/0.5625`, so the crossover is M ≈ 31. An engineer on a 4-bit 27B keeps the matvec 1.7× too long and loses the tensor path at rows where it already wins. | "State the dtype: 108 FLOP/byte pairs with 16-bit weights, i.e. M ≈ 108. At 4.5 bits per weight the crossover is M ≈ 31, so a 4-bit model switches at 32 rows, not 54." |
| C12 | COSTLY | `references/chip-matrix.md:37-39` | "33/25/13 rows on generation-17 non-ultra parts, 32/18/12 on ultra-class parts" gives three numbers and no axis. The axis is the projection's own size: 33 when K ≤ 2048 and N ≤ 2048, 25 up to 4096, 13 beyond (`mlx/backend/metal/quantized.cpp:89-99`). An M5 Pro engineer cannot pick a threshold without it, and the same function has a third rule (a `qmv_mma` path for M ≤ 16 when N/K is large) that the table drops entirely. | "Give the axis: 33 rows when both K and N are ≤ 2048, 25 to 4096, 13 beyond, on gen-17 non-ultra; plus a separate rule for M ≤ 16 with large N/K. Say which are per-chip." |
| C13 | COSTLY | `SKILL.md:124-127` vs `references/kernel-patterns.md:§8` | "Treat it as required, not free" is overbroad and contradicted by the source it came from: inferd defaults the residency set **off** on NAX hardware because it measured no gain on an M5 ("otherwise opt-in on M5: no gain", `gpu.h:43`), and turned it on to stop a 32 GB machine unwiring weights. | "Default on below 32 GB of RAM or past ~80% of the working set; on 64 GB NAX parts the measured gain was zero. Make it a flag logging the wired total, and re-measure per chip." |
| C14 | COSTLY | `SKILL.md:116-118` ("Scratch sizing is a correctness bug") | The gotcha covers split-K partials only. The int8 path also needs `max_tokens·K` bytes plus `8·max_tokens·K/64` of `float2`, sized from the widest projection (`qwen35.h:1166-1170`). Allocating that lazily mid-step adds a buffer after the residency set was committed and puts an allocation inside the timed region `bench-protocol.md:40` forbids. | "Allocate every scratch before the first step from the widest projection: int8 activation row `max_tokens·K`, its `(sx, sx·Σq)` pairs `8·max_tokens·K/64`, split partials `S·M·N` floats. Add each to the residency set and commit it once, at load." |
| C15 | COSTLY | `SKILL.md:4` ("a CPU or MLX implementation") | A reference that is not shape-identical measures its own error, not the kernel's. For attention that means the same page table and the same per-row position array; for a bf16 path it means weights rounded to bf16 first. As written, an engineer gathers a contiguous KV in the reference and then debugs a difference that is an indexing choice. | "The reference must take the same page table, the same per-row position array, and the same operand rounding. Otherwise the cosine difference is the reference's layout or rounding, not the kernel's, and the gate cannot tell the two apart." |
| C16 | COSTLY | `references/kernel-patterns.md:§4` (missing) | Nothing says what happens to draft rows the sampler rejects. splash writes **every** speculative row to its final slot and lets `committed_tokens` hide the rejected suffix, which is why its page-table contract demands room for uncommitted rows (`paged_attention_store.metal:3-7`, `paged_attention_tile.h:47-52`). A kernel that writes only accepted rows needs a second pass nobody budgeted. | "Write every speculative row to its final page slot; the committed length hides the rejected suffix and the next command overwrites it. Size the page table and KV extent for committed plus draft rows." |
| X1 | COSMETIC | `SKILL.md:1` ("never from tensor shapes") vs `references/format-contract.md:63-67` | The two read as a contradiction: step 1 forbids shapes, format-contract's first validation gate is "declared bits and group size against packed and scale shapes". The intent is distinguishable-but-refutable, and it is not said. | "Read the declaration from metadata, then refute it with packed and scale shapes. Shapes cannot identify a packing; they can prove a declared one impossible, which is the cheapest check a loader has." |
| X2 | COSMETIC | `references/kernel-patterns.md:§4` third Constraint | "1,024 threadgroups per layer in general, 128 when only the small-tile kernel runs, and max(128, 2× cores) for a lone sequence" — three constants with no unit of work and no core count attached, in a section whose own trap says admission thresholds are per core count. | "Key the rule on cores: `max(128, 2×cores)` for a lone sequence, `12×cores` capped by tile count otherwise. A layout that gained 12.5% at 10 cores lost 36% at 20, so no constant survives a core-count change." |
| X3 | COSMETIC | `SKILL.md:7` ("three prompt classes") vs `references/debug-playbook.md:95` | Step 7 asks for "at least three prompt classes"; the debug playbook's isolation order asks for "three shapes (1, 8, 512 rows)". The playbook's version is the one that catches kernel bugs; step 7's version catches model bugs. Two different artifacts share one name. | "Cite the playbook: top-1 and cosine at rows 1, 8 and 512 for the kernel gate, and separately on three prompt classes for the model. A prompt-class test at one length cannot show a tile-boundary defect; a shape sweep can." |
| X4 | COSMETIC | `assets/kernel-template.metal:77-79` | The template's partial-tile comment restates the unactionable instruction and adds "A kernel without this reads and writes past the buffer", which is only half true: the address clamp (B8) is what prevents the read, the mask only prevents the write. | "Clamp the address so the read is in bounds, then mask the store. `min(row, M-1)` for the operand read, `if (row < M)` for the store; without the clamp the last tile reads past the buffer." |

## The gate: which failure class it cannot see

Named precisely: **shape-boundary and bit-instability failures**. Three artifacts
— a reference comparison on real prompts, a poison replay, and a roofline — are
all evaluated at whichever M the engine happens to use. Every kernel in the
corpus had a defect that lived at a boundary: the group-128-read-as-64 case
(`SKILL.md:104-106`) is a boundary in the weight contract; the macOS 26 build
that went wrong at 256 rows (`SKILL.md:110-112`) is a boundary in M; the page
geometry that read across four non-adjacent pages (`debug-playbook.md:27-31`)
is a boundary in the page table. Poisoning does not find them because the
buffers are *in* bounds; a roofline does not find them because they are wrong,
not slow; a prompt-level top-1 does not find them because the engine's own M
never lands on the bad tile more than once in a thousand rows.

The second class it cannot see is **the host**: a kernel can pass all three
artifacts and lose the step, which is precisely the 350–780 ms prompt-split
incident (`SKILL.md:119-122`) and the 81 ms-per-cycle residency incident
(`SKILL.md:124`). Both are step-level and both are invisible to a
kernel-level gate. One end-to-end step measurement, stated as a gate artifact,
would have caught both.

## Ordering errors

Three steps happen in the wrong place relative to each other:

1. **Step 2 fixes the dispatch threshold; step 8 measures the crossover.**
   `bench-protocol.md:26-27` says the crossover row is an artifact of the sweep,
   so `dispatch.md` cannot be final before `bench.tsv`. As written the threshold
   is a guess frozen before the evidence, and nothing in the procedure reopens
   it. This is also the per-chip table's whole point (`chip-matrix.md:36-43`),
   which cannot be built from one machine.

2. **Step 6 allocates and sizes buffers after step 3 chose the path.** The int8
   path's activation scratch (C14) is sized from the widest projection and must
   be in the residency set before the first submission. Step 6 comes after, so
   the natural reading is to allocate when the buffer is first needed — which is
   inside a timed step.

3. **Step 7 proves numerics after step 5 wrote the kernel, and the numeric
   contract in step 1 did not include activations.** The int8 activation scale
   policy (B10) is a quality decision that must be made before the kernel, not
   discovered at KL 0.049. `w4a8.metal:5-6` records that the per-group choice
   was worth 20× in KL; it is a contract line, not a tuning knob.

## Anything in the references that would install a wrong kernel

Ranked by how quietly it fails: B1 (§1's unsigned formula plus the flip
gotcha — wrong by a constant per group, plausible everywhere), B4 (§4 omits
softmax entirely — busy writing, no maths), C3 (allocator constraint asserted
as a kernel requirement — a redesign that buys nothing), C11 (the crossover
arithmetic is one dtype off — the matvec is kept 1.7× too long), C2 (a
sentence that deletes the section's own headline win). C4 is the only entry
that is simply not executable.

## Verdict

**Followable, but not as written for these three kernels**: an engineer will
produce a compile-clean, plausible kernel and be silently wrong in five places
(B1, B2, B3, B4, B5) and unable to satisfy the gate's third artifact on the
stated machine (B6) — 10 BLOCKING rows, 16 COSTLY, 4 COSMETIC. The skeleton is
sound and the failure taxonomy at the top of `SKILL.md` is the right one; what
is missing is the prologue pass (B3), the KV store (B5), the softmax block (B4),
the activation contract (B10), and the divisibility and compile-time-constant
gates (B2, B9) — all of which every source engine carries as code and none of
which the procedure carries as text.
