# R6 — adversarial review of `check_kernel.py`

Target: `/Users/jg/.agents/skills/metal-kernel/scripts/check_kernel.py` (253 lines, 12 rules).
Method: read the source, then (a) run it over 422 real `.metal` files + the 98 `steel/**.h`
headers from llama.cpp, MLX and TensorFold, (b) hand-write one hazard file and one
well-written decoy per rule. All artefacts in `/tmp/mk-review/`; the skill and the
repositories were not modified.

**Headline: 12/12 rules are bypassable; every rule has at least one false negative.
222 of 422 real files are flagged (52.6%), and 131 of those flags are on code that is
correct. Two crash tracebacks exist, both exiting 1 — the same code as "findings".**

---

## 1. What the script actually tests

Everything is substring matching on raw file text, comments included. The ten-plus rules
collapse to:

| rule | real predicate |
|---|---|
| MK01 | `"matmul2d"` present AND none of 11 gate words anywhere in metal+host |
| MK02 | `"matmul2d"` present AND none of 5 fallback words anywhere in the metal file |
| MK03 | none of 5 residency words in host |
| MK04 | none of 11 cache words in host |
| MK05 | host has `threadgroup: MTLSizeMake(<int>` and that first int > 1024 (second loop is `pass`, dead code) |
| MK06 | `"threadgroup"` anywhere AND some `for (` AND no `barrier` anywhere in the file |
| MK07 | host has `dispatchThread*` AND none of 10 mask words in the kernel |
| MK08 | regex `(half|bfloat)\s+(acc\w*)` |
| MK09 | `makeComputePipelineState` inside a body whose *function name* contains step/encode/dispatch/submit/generate/run_once |
| MK10 | ≥2 occurrences of `>> <digit>` AND zero matches of `&\s*0[xX]?0*[fF]\b` |
| MK11 | kernel named *gemm/qmm/matmul/linear* + a `for(…k…=` + no tensor token |
| MK12 | substring `simdgroup_matrix<float` |

`threadgroup` in MK06 matches the attribute `[[threadgroup_position_in_grid]]`, which is
why the rule fires on 78 files. This is the root of the largest false-positive class.

---

## 2. Corpus results

`python3 check_kernel.py --json <file>` over all three repositories:

```
files 422   flagged 222
MK01 70   MK02 69   MK06 78   MK10 81   MK11 8   MK12 37
MK03/04/05/07/08/09: 0  (host file never supplied)
```

Verification of each flagged class (see `/tmp/mk-review/flagged.json`, `classify.py`):

| rule | flags | confirmed true positives | false positives |
|---|---|---|---|
| MK06 | 78 | **1** (`TensorFold/.../nemotron/attn_partial.metal`: `threadgroup half Ps[SG*16*TK]` filled, then read by `matmul2d`, no `barrier` anywhere) | **77** — 76 files have no threadgroup storage at all, only `[[threadgroup_position_in_grid]]`; 1 (`ops/qmv.metal`) matched the word inside a comment |
| MK10 | 81 | 0 demonstrated | **≥44** with no nibble extraction (`llama/argsort.metal` bitonic `col & k`, `llama/misc.metal`, `mlx` fp8 codecs, `qwen27/norm_xs.metal` where the shifts are `t >> 2` indexing masked by `& 3`); the rest are correctly masked with `0xFu`, which the mask regex cannot see |
| MK11 | 8 | 3 (`tf_bf16_linear`, `tf_exl3_matmul`, `c_gemm` are plain SIMT loops) | **5** — TensorFold files that use `frag<T>` + `mma_16x32<…>` from `nax.h`, i.e. real tensor-unit MMA in a spelling the token list lacks |
| MK12 | 37 | ~31 (qwen3_5/qmm_* do dequantize into fp32 *operands*) | **3 hard** — `core/tile_qmm.metal` (line 114 `simdgroup_matrix<bfloat,8,8> a,b` with line 110 fp32 `P` as accumulator), `core/tile_qmv_rows.metal`, `qwen27/attention_prompt_sg.metal`; plus `mlx/kernels/conv.metal` and `llama/kernels/ssm.metal` (fp32 paths, nothing quantized) |
| MK01/MK02 | 70/69 | 0 demonstrated | **61 each** are TensorFold `nemotron/`, `flashnext/` files whose gate lives in the Zig loader (`device.responds("supportsFamily:")` in `zig/tests/core_lane_projection.zig`); 9 each are llama/MLX tensor kernels where the script clears MK01 once you pass `ggml-metal-device.m` |

Two structural observations from the corpus run:

* MK01 is only satisfied by *some* spelling of a gate in the *scanned files*. llama.cpp clears
  it when you pass `ggml-metal-device.m`; MLX clears it with `device.cpp`; TensorFold never
  clears it because the gate is spelled `responds("supportsFamily:")` in Zig. A project-wide
  gate is invisible by construction, so the default invocation cries wolf on every tensor kernel.
* MK02 says "in the same file", and `llama/kernels/fa_tensor.metal` keeps failing even with the
  host supplied, because llama.cpp's fallback is `mul_mm.metal`. Cross-file fallbacks are the
  normal layout; the rule cannot see them.

---

## 3. False negatives — one table row per rule

All repros are in `/tmp/mk-review/cases/`. Invocation is
`python3 check_kernel.py <metal> [host]`; each row was run and produced **no finding**.

| rule | missed case (file or minimal repro) | why it matters | suggested check (regex or logic, ≤20 words) |
|---|---|---|---|
| MK01 | `fn01_comment_gate.metal` — real `matmul2d`, gate only in `// TODO: gate on supportsFamily(...)`. Also `fn01b_dead_gate.metal`, gate inside `#if 0` → silent | The gate the rule is named after can be satisfied by prose. Zero-cost bypass, and it is exactly how an unshipped gate is written | Strip comments and `#if 0` first; then require `supportsFamily\|has_tensor\|is_nax_available\|@available` in remaining code |
| MK02 | `fn02_comment_fallback.metal` — comment says "scalar fallback is not written yet" | The word "fallback"/"scalar" is a 5-word deny-list; a `float scalar` variable also satisfies it | Require a *kernel definition*: `kernel\s+void\s+\w*(simdgroup\|scalar\|nonnax)\|simdgroup_matrix\s*<` on stripped code |
| MK03 | `fn03_host.mm` — comment `// TODO(MK-71): add a residency_set` | Residency set is a 81 ms/cycle cost (the rule's own justification) and a TODO comment silences it | Match calls only: `newResidencySet\|requestResidency\|useResidencySet\|addResidencySet` on stripped host code |
| MK04 | `fn04_host.mm` — `MTLLibrary` loaded once, `newComputePipelineStateWithFunction` called inside `encode_step`; MK04 silent (MK09 fires) | `MTLLibrary` and `newFunctionWithName` are in the cache deny-list, so *any* host that loads a library looks cached, which is nearly all of them | Warn when pipeline creation and a dispatch/encode call occur in the same function, regardless of library hints |
| MK05 | `fn05_swift.swift` (`MTLSize(width: 2048, …)`), `fn05b_host.mm` (`setThreadgroupMemoryLength(65536, 0)`, the `pass` loop at lines 159-160), `fn05c_host.mm` (`MTLSizeMake(64, 2048, 1)` — height ignored) | 2048 in Swift is the same runtime encode error as 2048 in ObjC; 64 KB threadgroup memory is the same class of bug | Parse `threadsPerThreadgroup:` then all three ints (`MTLSize\(width:` too); flag any dimension or product > 1024 |
| MK06 | `fn06_comment_barrier.metal` — tile write, then cross-lane read, `barrier` only in a comment; also any file where a barrier exists in an unrelated function | The one rule that guards a real race cannot see *which* loop lacks the barrier | Require a threadgroup declaration and the `for (` in the same function; warn if that function has no `threadgroup_barrier` |
| MK07 | `fn07_kernel.metal` (unrelated `if (w[gid] > 0u)`), `fn07b_min_mask.metal` (unrelated `min(v, 6.0f)`), both dispatched by thread count | Mask deny-list includes `if (` and `min(`, i.e. essentially every kernel; the last-tile overrun is unflagged | Require a mask on the *index*: `(gid\|row\|idx\|i)\s*[<>=]\s*(M\|n\|rows\|cols)` or `min\(\s*(gid\|row)` |
| MK08 | `fn08_float16_acc.metal` — `float16_t acc = 0.0h;` in a K loop → silent (fires MK11 instead) | TensorFold does `typedef half float16_t;` (`prefill/gemm_nax.metal:4-5`), so every alias-typed accumulator is invisible; Metal's own headers use `float16_t` | Accept `(half\|bfloat\|float16_t\|bfloat16_t)\s+\w*(acc\|sum\|dot)\w*\s*[=;\[]` |
| MK09 | `fn09b_objc.mm` (`- (void)encodeStep:`), `fn09_host.mm` (helper `build_states()` called from `llama_graph_compute`), `fn09d_brace_string.mm` (a `@"}"` literal truncates the body), `fn09e_elseif.mm` (`else if` body becomes a "function" named `if`) | ObjC is *the* Metal host language and `find_functions` cannot match a method signature; the brace counter also counts braces inside strings | Add an ObjC/Swift signature pattern (`^[-+]\s*\(.*\)\s*\w+`), skip string literals, and warn on every non-init function that builds a pipeline |
| MK10 | `fn10_nonliteral_shift.metal` — `word >> (4 * j)` with no mask at all → 0 literal shifts, silent | `>> (4*j)` / `>> (BITS*j)` is the normal spelling in real dequantizers (llama `dequantize.h`, the skill's own template) | Count `>>` unconditionally; mask = `(&\|%)\s*(0[xX])?0*[fF]+[uUlL]*\b` or a named `mask` variable |
| MK11 | `fn11_comment_mma.metal` — real SIMT gemm, `simdgroup_matrix` mentioned only in a comment → silent | Same comment-token bypass as MK01/02; a reviewer trusts "no MMA" silently | Token match on stripped code, plus add `mma_16x32\|frag<\|simdgroup_float8x8\|make_filled_simdgroup` |
| MK12 | `fn12_template_operand.metal` — `simdgroup_matrix<T,8,8>` in a `template <typename T>` kernel, host instantiates with `T = float` → silent | Generated/specialised kernels (all of TensorFold's `qmm_*`) hide the operand type behind a template parameter | Flag `simdgroup_matrix<\s*(T\|typename\|\w+_t)\s*,` when the translation unit has no `simdgroup_matrix<float` and a `template<` |
| — | `utf16_ungated.metal` — a real MK01 hazard saved as UTF-16 is read with `errors="replace"`, so it scans as empty → "clean scan", exit 0 | Fail-open: any encoding mistake (UTF-16, BOM+Latin-1, a NUL-padded fragment) converts a hazardous kernel into a passing one | If the decoded text has no `kernel` token or >2% U+FFFD, exit 2 "unparsable", never 0 |

Five of these thirteen rows (MK01, MK02, MK03, MK06, MK11) plus three false positives in §4b
are one and the same defect: **the rule reads comments.** A single comment-stripping
pre-pass closes them all at once.

---

## 4. False positives — the skill's own template and good kernels

### 4a. The template

`assets/kernel-template.metal` scans clean (0 errors, 0 warnings *and* `--strict`).
That is not because it is clean — it is because line 1 is
`// check-kernel: allow MK01, MK02, MK06, MK07`. Remove that line (`/tmp/mk-review/tmpl_nopragma.metal`)
and the shipped skeleton reports an **error** (MK01) on a file that is by design a skeleton
whose host lives elsewhere. So the template demonstrates the allowlist, not the rules. Two
of the four allowed rules (MK01, MK02) are precisely the ones the template's own comments say
are resolved in the copy's host file — a permanent, structural exemption.
Note also that MK02 does *not* fire on the stripped template: the fallback is satisfied by the
comment on line 51 (`metal::simdgroup_matrix<bfloat16_t, 8, 8>  // classic steel path`), which
is the MK02 false negative of §3 demonstrated on the skill's own asset.

### 4b. Confirmed false positives on real code

| file | flag | why a reviewer calls it noise |
|---|---|---|
| 77 files (llama `binbcast.metal`, `rope.metal`, `quantize.metal`, `upscale.metal`, `tri.metal`, MLX `steel/gemm/loader.h`, …) | MK06 | No threadgroup storage in the file; `threadgroup` only in `[[threadgroup_position_in_grid]]` |
| `llama/kernels/argsort.metal`, `misc.metal`, `mul_mm.metal`, `mlx/deepseek_v41/fp8_mma.metal`, `qwen27/norm_xs.metal` (44 files) | MK10 | Pure bit tricks: `col & k`, `t >> 2`, `>> 16`, `& 0xFF` — no packed codes |
| `TensorFold/core/tile_qmm.metal` | MK12 | fp32 is the *accumulator*; operands are `simdgroup_matrix<bfloat,8,8>` — the exact design the rule recommends |
| `TensorFold/prefill/gemm_nax.metal` and 4 others | MK11 | Uses `frag<T>` + `mma_16x32` from `nax.h`; real tensor-unit MMA, unrecognised spelling |
| `llama/kernels/fa_aux.metal` | MK12 | fp32 flash-attention, nothing quantized; the match is inside `make_filled_simdgroup_matrix<float, 8>` — a factory call, not even a declaration (`fp12_factory.metal`) |
| `mlx/kernels/conv.metal`, `llama/kernels/ssm.metal` | MK12 | fp32 conv transform matrices / fp32 SSM; the message says "quantized GEMM" |
| `fp05_host.mm` | MK05 | Only a comment: `// never ask for threadgroup: MTLSizeMake(2048, 1, 1)` |
| `fp08_comment_half_acc.metal` | MK08 | The comment says "do not declare a half acc"; the code accumulates in `float` |
| `fp09_prototype_steals_body.mm` | MK09 | `void encode_graph(…);` is a **prototype**; `find_functions` gives it the *next* function's body, so a load-time `newComputePipelineState` is reported inside `encode_graph()` |
| `fp10_0xfu_mask.metal` | MK10 | Correct code: `(word >> 4) & 0xFu`. The mask regex `&\s*0[xX]?0*[fF]\b` fails on `0xFu` because `u` is a word character — the canonical spelling, and the one the skill's own template uses on line 44 |
| `fp11_mma_alias.metal` | MK06 + MK11 | Correct `mma_16x32` kernel with `threadgroup_position_in_grid` |
| `fp12_fp32_mma.metal` | MK12 | Pure fp32 SGEMM, no 16-bit data exists to use |

FP totals: **131 on real code** (MK06 77, MK10 44, MK11 5, MK12 5) plus **6 crafted decoys**.
Separately, 122 TensorFold MK01/MK02 flags are project-level noise (gate and fallback chosen
by the Zig loader at build time) — I counted those apart because one could argue they are
literally true.

---

## 5. Crash behaviour

Required: exit 0/1 with a message, never a traceback. Actual:

| input | output | exit | verdict |
|---|---|---|---|
| empty file | `0 error(s), 0 warning(s)` / "clean scan" | 0 | passes silently — an empty file is a pass |
| unterminated `/*` comment | same | 0 | no message, no warning; the file is unparsable and reported clean |
| no kernel functions (constants + struct only) | same | 0 | pass |
| 4 KB of `/dev/urandom` | same | 0 | binary file reads as "clean scan" |
| UTF-16 file with a real MK01 hazard | same | 0 | **fail-open** |
| directory | `error: adir is not a file` | 2 | correct |
| missing path | `error: … is not a file` | 2 | correct |
| no argument | argparse usage | 2 | correct |
| unreadable file (mode 000) | `PermissionError` traceback | **1** | violates "never traceback"; 1 == "findings" |
| `~zzz/foo.metal` | `RuntimeError: Could not determine home directory.` traceback from `Path.expanduser()` | **1** | same collision |

Two fixes: wrap `read_text` and `expanduser` in `try/except OSError, RuntimeError` → exit 2
with `error:`, and reserve 1 for findings only. A `--strict` run is also required for
MK10/MK12 to fail at all: `tp10_unmasked_literal.metal` (a genuinely unmasked nibble
decode) exits **0** without `--strict`, 1 with it.

---

## 6. The `check-kernel: allow` pragma

Behaviour confirmed by experiment (`/tmp/mk-review/cases/pragma_*.metal`):

| case | result |
|---|---|
| `// check-kernel: allow MK01, MK02  reviewed: …` (`pragma_ok.metal`) | both suppressed, exit 0 — works |
| `// check-kernel: allow MK01` with **no reason** (`pragma_noreason.metal`) | MK01 suppressed, MK02 still reported — **yes, honoured without a reason** |
| `// check-kernel: allow MK01, MK02, MK03 … MK12` with no reason (`pragma_all_noreason.metal`) | 0 findings, `--json` reports `"findings": []`, exit 0 with `--strict` — **every rule can be disabled by one comment** |
| lowercase `// check-kernel: allow mk01` | **not** honoured (the character class is `[A-Z0-9,\s]`); a silent mismatch, no warning |
| pragma in the **host** file (`pragma_host.mm`) | suppresses **kernel** rules too — the allowlist is global across both files |

Footguns, in order of severity:

1. **A reason is a comment that the code never checks for.** The docstring says "always with a
   reason on the same line", but the regex stops at the rule IDs and ignores the rest. An
   allowlist with no reason is silently honoured, and there is no output difference between
   "clean" and "12 rules suppressed".
2. **Suppression is invisible.** The report prints `0 error(s), 0 warning(s)` and `--json`
   emits `findings: []`. There is no `suppressed: 12` counter, so a reviewer cannot tell a
   verified file from a gagged one. `pragma_all_noreason.metal` is the minimal example.
3. **File-wide, not line/function-wide**, and it crosses the kernel/host boundary. A pragma
   left in a host file after a review silently exempts the kernel.
4. **Case sensitivity**: `allow mk01` is a no-op that reads as an approval.

Suggested: require a non-empty reason after the rule list (≥8 chars), echo
`N finding(s) suppressed by allowlist` in both text and JSON, and reject unknown or
duplicate rule IDs.

---

## 7. Rule-by-rule: could I produce a false negative?

All twelve: yes. Ten of them via one mechanism (a comment contains the token the rule tests
for), the other two via spellings the regex does not know.

| rule | FN | mechanism | one-line reason it is not hypothetical |
|---|---|---|---|
| MK01 | yes | `fn01_comment_gate.metal`, `fn01b_dead_gate.metal` | the gate is written as a TODO before it is written as code |
| MK02 | yes | `fn02_comment_fallback.metal` | "fallback not written yet" is exactly the comment that precedes the hazard |
| MK03 | yes | `fn03_host.mm` | a TODO naming `residency_set` is the most likely text in a host with no residency set |
| MK04 | yes | `fn04_host.mm` | every Metal host loads a `MTLLibrary`, so the rule almost never fires |
| MK05 | yes | `fn05_swift.swift`, `fn05b_host.mm`, `fn05c_host.mm` | Swift spelling, 64 KB threadgroup memory, non-width dimensions |
| MK06 | yes | `fn06_comment_barrier.metal`; also any file with a barrier in a different function | the file-level "any barrier" test cannot attribute a barrier to a loop |
| MK07 | yes | `fn07_kernel.metal`, `fn07b_min_mask.metal` | `if (` and `min(` appear in every kernel |
| MK08 | yes | `fn08_float16_acc.metal` | `float16_t`/aliases are the conventional spelling; TensorFold defines the alias in its own header |
| MK09 | yes | `fn09b_objc.mm`, `fn09_host.mm`, `fn09d_brace_string.mm`, `fn09e_elseif.mm` | ObjC methods, helper indirection, braces in strings, `else if` |
| MK10 | yes | `fn10_nonliteral_shift.metal` | `>> (4*j)` is the dominant spelling in real dequantizers |
| MK11 | yes | `fn11_comment_mma.metal` | the fallback tensor path is often described in a comment first |
| MK12 | yes | `fn12_template_operand.metal` | template-parameterised kernels are the whole TensorFold corpus |

---

## 8. The three most important fixes

1. **Strip comments and string literals once, up front, and run every rule against the
   stripped text.** One pre-pass (`re.sub(r"/\*.*?\*/|//[^\n]*|\"(?:\\.|[^\"\\])*\"", " ", text, flags=S)`,
   plus dropping `#if 0` regions) removes five of the thirteen false-negative rows (MK01,
   MK02, MK03, MK06, MK11) and three false positives (the `fp05` comment, `fp08`, and the
   MK11 half of `fp11`), and it fixes the skill's own template MK02 case. Today the gate, the
   fallback, the barrier and the MMA instruction can all be supplied by prose, which is the
   cheapest way to make this script useless.
2. **Make MK06 mean what it says.** Require a `threadgroup <type> name[…]` declaration and
   the `for (` in the *same function*, and the barrier in that function; drop the bare
   `"threadgroup" in text` test. This alone removes 77 of the 131 real false positives
   (98.7% of MK06's corpus flags, including every `[[threadgroup_position_in_grid]]` hit)
   while keeping the one true positive (`attn_partial.metal`).
3. **Fix the MK10 mask regex and split MK12's accumulator from its operands.**
   `&\s*0[xX]?0*[fF]\b` rejects `& 0xFu` and `& 0xF0u` (word-boundary on `u`), so correct
   code is warned about while unmasked `>> 4` in *real* files with a non-literal shift count
   is missed; count `>>` unconditionally and accept `0[xX]0*[fFlL]+[uUlL]*` and named
   `mask` variables. For MK12, flag `simdgroup_matrix<float>` only when it is a
   multiply *source* whose partner is 16-bit; an fp32 accumulator with
   `simdgroup_matrix<bfloat,8,8>` operands is the recommended design and must never warn.

Runner-up (do it in the same commit): catch `OSError`/`RuntimeError` and return 2, so a
permission error or a `~user` path stops looking like "1 = findings", and report
`suppressed: N` for the allowlist.

---

## 9. Repro index (`/tmp/mk-review/`)

```
analyze.py, classify.py, flagged.json     corpus run + per-rule classification
cases/fn01_comment_gate.metal             MK01 FN: gate in a comment
cases/fn01b_dead_gate.metal               MK01 FN: gate inside #if 0
cases/fn02_comment_fallback.metal         MK02 FN: "scalar fallback not written yet"
cases/fn03_host.mm                        MK03 FN: residency_set in a TODO
cases/fn04_host.mm                        MK04 FN / MK09 TP: per-step pipeline, library loaded
cases/fn05_swift.swift                    MK05 FN: MTLSize(width: 2048)
cases/fn05b_host.mm                       MK05 FN: setThreadgroupMemoryLength(65536)
cases/fn05c_host.mm                       MK05 FN: threadsPerThreadgroup height 2048
cases/fn06_comment_barrier.metal          MK06 FN: barrier word in a comment
cases/fn07_kernel.metal + fn07_host.mm    MK07 FN: unrelated `if (`
cases/fn07b_min_mask.metal                MK07 FN: unrelated `min(`
cases/fn08_float16_acc.metal              MK08 FN: float16_t accumulator
cases/fn09_host.mm                        MK09 FN: helper build_states() from graph_compute
cases/fn09b_objc.mm                       MK09 FN: ObjC method encodeStep:
cases/fn09c_brace_string.mm               MK09 body extraction vs strings
cases/fn09d_brace_string.mm               MK09 FN: @"}" truncates the body
cases/fn09e_elseif.mm                      MK09 FN: else-if body
cases/fn09f.swift                         MK09 TP: Swift func step() (fires correctly)
cases/fn10_nonliteral_shift.metal         MK10 FN: >> (4*j) unmasked
cases/fn11_comment_mma.metal              MK11 FN: simdgroup_matrix in a comment
cases/fn12_template_operand.metal         MK12 FN: simdgroup_matrix<T,8,8>
cases/fp05_host.mm                        MK05 FP: 2048 in a comment
cases/fp08_comment_half_acc.metal         MK08 FP: "half acc" in a comment
cases/fp09_prototype_steals_body.mm       MK09 FP: prototype inherits the next body
cases/fp10_0xfu_mask.metal                MK10 FP: correct & 0xFu masking
cases/fp11_mma_alias.metal                MK06+MK11 FP: mma_16x32 / frag<T>
cases/fp12_fp32_mma.metal                 MK12 FP: pure fp32 SGEMM
cases/fp12_factory.metal                  MK12 FP: make_filled_simdgroup_matrix<float,8>
cases/tp01_ungated.metal, tp08_half_acc.metal, tp10_unmasked_literal.metal,
cases/tp05_1024.mm, tp05_1025.mm         controls that do fire, proving the rules can work
cases/pragma_ok.metal                     allow + reason
cases/pragma_noreason.metal               allow without a reason (honoured)
cases/pragma_all_noreason.metal           all 12 rules suppressed by one comment
cases/pragma_order.metal, pragma_lower.metal, pragma_host.mm
cases/empty.metal, unterm.metal, nokernel.metal, binary.metal, utf16_ungated.metal, noperm.metal
```

Real-corpus confirmations quoted above come from:
`llama.cpp/ggml/src/ggml-metal/kernels/{argsort,binbcast,fa_aux,fa_tensor,mul_mm,rope,ssm,upscale,tri,misc}.metal`,
`mlx/mlx/backend/metal/kernels/{conv,ssm}.metal`, `mlx/.../steel/gemm/loader.h`, `steel/*/nax.h`,
`TensorFold/zig/kernels/metal/{core/tile_qmm,core/tile_qmv_rows,prefill/gemm_nax,qwen27/norm_xs,nemotron/attn_partial,drama3/dense,ops/qmv}.metal`.
