# R1 — format claims in `metal-kernel` checked against pinned source

Audited files:

- `/Users/jg/.agents/skills/metal-kernel/SKILL.md`
- `/Users/jg/.agents/skills/metal-kernel/references/format-contract.md`
- (one claim about `scripts/check_kernel.py`, which SKILL.md makes)

Evidence is only the pinned trees under
`/Users/jg/Code/superalloy/research/_repos/` (paths abbreviated `_repos/...`).
Nothing here is taken from
`research/weights-formats-engines/`.

Pinned-tree facts used below, recorded once:

- `_repos/mlx/mlx/version.h:7-9` → **0.32.5**, not v0.32.3.
- `_repos/mlx/mlx/ops.cpp:5214` → affine group sizes are 32, 64, 128.
- `_repos/mlx/mlx/ops.cpp:5221` → affine bits are 1,2,3,4,5,6,8 (7 rejected).
- `_repos/mlx/mlx/ops.cpp:142` → the only shape invariant MLX checks is
  `w.shape(-1)*32/bits == scales.shape(-1)*group_size`, i.e. **bits×group**.

## Claims table

CORRECT = verified at a line. WRONG = source contradicts. UNSUPPORTED = no
pinned source supports or refutes. OVERBROAD = true of the cited case, stated
as universal.

```
CORRECT     | w = scale * q + bias                              | _repos/mlx/mlx/backend/metal/kernels/quantized.h:3081
CORRECT     | q unsigned, element 0 in the LS bits             | _repos/mlx/mlx/backend/metal/kernels/quantized.h:3036-3047
CORRECT     | accum dot then scale*acc + sum*bias once/group    | _repos/mlx/mlx/backend/metal/kernels/quantized.h:333
OVERBROAD   | Affine, group 64 (32 where a checkpoint ships it) | _repos/mlx/mlx/ops.cpp:5214 | group 128 is supported and shipped; it is AWQ's default (_repos/mlx-lm utils.py:116) and the group the doc's own gate-1 incident is about (_repos/inferd/engine/src/moe.h:29)
CORRECT     | weights uint32, last dim = K * bits / 32          | _repos/mlx/mlx/ops.cpp:5271
CORRECT     | one scale and one bias per group, model dtype     | _repos/mlx/mlx/ops.cpp:5273 + quantized.h:2973-2974
CORRECT     | 4.5 bits/weight at group 64, fp16 metadata        | arithmetic 4+32/64; _repos/splash/runtime/metal/abi/QuantFormat.h:178 (af4g64 = 36 B / 64)
CORRECT     | 5.0 bits/weight at group 32                       | arithmetic 4+32/32; _repos/splash/runtime/metal/abi/QuantFormat.h:176 (af4g32 = 20 B / 32)
WRONG       | 4.375 bits/weight at group 128                    | _repos/splash/runtime/metal/abi/QuantFormat.h:179 (af4g128 = 68 B / 128 = 4.25) | should be 4.25; 4.375 = 4 + 48/128, i.e. fp16 scale + **fp32** bias, which contradicts the sentence's own "fp16 scale and bias"
CORRECT     | quantizer takes the magnitude-dominant extreme    | _repos/mlx/mlx/ops.cpp:5250-5256 and _repos/mlx/mlx/backend/metal/kernels/quantized.h:2961-2967
CORRECT     | quantizer may store a negative scale              | _repos/mlx/mlx/backend/metal/kernels/quantized.h:2962 (`scale = side ? scale : -scale`)
CORRECT     | bias set to that extreme; q=0 decodes exactly     | _repos/mlx/mlx/backend/metal/kernels/quantized.h:2965-2967, 2973-2974 (bias cast back to a value that was already dtype T)
CORRECT     | a kernel assuming positive scale breaks           | _repos/mlx/mlx/backend/metal/kernels/quantized.h:2962 (real checkpoints do carry negative scales; dequant is a bare mul-add at :3081)
CORRECT     | quantizer is not min/max (independent corroboration) | _repos/TensorFold/docs/quantization.md ("the bias at the larger-magnitude edge of a group, a signed scale that puts zero on the grid")
CORRECT     | AWQ: transpose, de-interleave word order, -zero*scale | _repos/mlx-lm utils.py:104 (shifts 0,4,1,5,2,6,3,7), :148-155, :172
OVERBROAD   | AWQ: fp16 rounding of the bias is the only change | _repos/mlx-lm utils.py:172,177 | bias is fp32-built then cast to fp16, but the reader then also rounds `q*scale` and the add; "only change" understates two extra roundings
UNSUPPORTED | GPTQ: zeros += 1 for v1 only                      | _repos/mlx-lm utils.py:569-571 | mlx-lm routes 'gptq' to the same transform with no version branch and no +1; no v1 handling exists in any pinned tree
CORRECT     | mlx-lm rejects any checkpoint carrying g_idx      | _repos/mlx-lm utils.py:121-126 (raises on any `.g_idx`)
OVERBROAD   | GPTQ: route g_idx per group                       | _repos/mlx-lm utils.py:121-126 | contradicts the same row's note; if g_idx is rejected there is nothing to route
CORRECT     | GGUF Q4_K/Q5_K: scale = d*sc, bias = -dmin*m      | _repos/llama.cpp/ggml/src/ggml-quants.c:1546-1557 (Q4_K), Q5_K same plus qh bit
CORRECT     | Q4_K/Q5_K scale/bias must be fp32 for bit-for-bit | _repos/vllm-metal/vllm_metal/gguf/mlx_native.py:13-19, :335-345
OVERBROAD   | GGUF Q4_K: group 32 falls out exactly             | _repos/llama.cpp/ggml/src/ggml-quants.c:1551-1558 | groups are byte-interleaved: group 2j = low nibbles of qs[0:32], group 2j+1 = high nibbles of the same bytes (_repos/vllm-metal .../mlx_native.py "_split_nibble_chunks"); a scale/bias swap alone reads element 1 where element 32 lives
WRONG       | Q4_0/Q4_1/Q8_0: zero-point becomes -8*scale       | _repos/mlx/mlx/io/gguf_quants.cpp:46, :68, :91 | -8*scale is Q4_0 only; Q4_1 takes the stored fp16 m as bias (:68); Q8_0 is -128*scale (:91). A Q8_0 repacked at -8*scale is 16x wrong
CORRECT     | that is what MLX's own GGUF importer does         | _repos/mlx/mlx/io/gguf_quants.cpp:102-153 (only Q4_0, Q4_1, Q8_0; :357-359 dispatch; all other types throw)
WRONG       | NVFP4/MXFP4 map onto affine losslessly            | _repos/llama.cpp/ggml/src/ggml-quants.c:581-587 (E2M1 codebook, not an integer grid); _repos/splash/runtime/metal/abi/QuantFormat.h:46-52, :186-187 (separate NVFP4/MXFP4 formats) | codes are e2m1 values {0,.5,1,1.5,2,3,4,6}; only reordering nibbles cannot express them in scale*q+bias. Needs a codebook or codes widened to 8 bit
OVERBROAD   | NVFP4/MXFP4: keep the global scale as its tensor  | _repos/splash/runtime/metal/abi/QuantFormat.h:48-52 | NVFP4 has an fp32 global g; MXFP4 has only the per-32 E8M0 byte (_repos/llama.cpp/ggml/src/ggml-common.h:214-218) and no global scale
CORRECT     | GGUF packs half-split, ModelOpt consecutive pairs | _repos/llama.cpp/ggml/src/ggml-quants.c:583-586; _repos/TensorFold/docs/quantization.md ("input 2i in the low nibble of byte i")
CORRECT     | MXFP8: group 32, E8M0 scale                       | _repos/mlx/mlx/backend/metal/kernels/fp_quantized.metal:254 (mxfp8,32,8); fp_quantized.h:2562 (fp8_e8m0)
UNSUPPORTED | MXFP8 usable where the kernel has a scale-plane   | _repos/splash/docs/models.md:69 | the one engine that names mxfp8 explicitly refuses it ("refuses any other format, naming the module (mxfp8)"); no pinned tree has a working mxfp8 path
CORRECT     | Q6_K/Q3_K/Q2_K are 16-wide sub-groups             | _repos/llama.cpp/ggml/src/ggml-common.h:313, :360; dequant loops step 16 (ggml-quants.c q2_K/q3_K/q6_K)
CORRECT     | affine at 32 or 64 cannot express them            | _repos/vllm-metal/vllm_metal/gguf/raw_block.py:5-8 | scope note: Q3_K/Q6_K are affine at group 16 (fixed offsets -4 / -32), so the blocker is MLX's group set (ops.cpp:5214), not affinity
UNSUPPORTED | FP8 block 128x128                                 | _repos/splash/runtime/metal/abi/QuantFormat.h:52-54, :186 | both engines model FP8 as one fp32 g per tensor/row over 256 values; no 128x128 block appears in any pinned tree. ("exact in bf16" is right: e4m3 fits bf16)
CORRECT     | AWQ version gemv differs from gemm packing       | _repos/vllm-metal/vllm_metal/quant/awq_config.py:22
CORRECT     | group-128 read as 64 computes garbage             | _repos/inferd/engine/src/moe.h:29-32 (cos -0.3, top-1 wrong on every sequence)
OVERBROAD   | one nibble order per file, not per tensor         | _repos/mlx/mlx/io/gguf_quants.cpp:13-29 vs _repos/llama.cpp/ggml/src/ggml-quants.c:1551-1558 | Q4_0 puts element j and j+16 in byte j; Q4_K puts j and j+32 in byte j. A Q4_K_M file mixes qtypes (llama-quant.cpp:715-722), so unpacking must key on the per-tensor qtype
CORRECT     | companion global scale present for NVFP4, applied | _repos/mlx/mlx/ops.cpp:4937-4955 (global scale legal only for nvfp4, scalar fp32); _repos/splash/runtime/metal/abi/QuantFormat.h:48-49
CORRECT     | in_features % block_elems == 0, reject not pad    | _repos/mlx/mlx/ops.cpp:5272-5273; _repos/mlx/mlx/io/gguf_quants.cpp:121-126
CORRECT     | scale dtype is part of the contract               | _repos/mlx/mlx/ops.cpp:4901-4915 (result_type(scales,biases)); _repos/TensorFold/docs/quantization.md (bf16/fp16/fp32 accepted only with matching metadata dtypes)
CORRECT     | Q4_K_M is a per-layer mixture                     | _repos/llama.cpp/src/llama-quant.cpp:715-722 (Q6_K on some layers); tools/quantize/quantize.cpp:62-64
CORRECT     | quant params in sibling config.json               | _repos/mlx-lm utils.py:518 (`quantization`), :569 (`quantization_config`)
UNSUPPORTED | safetensors must tile exactly with no padding     | _repos/mlx/mlx/io/safetensors.cpp:127, :186-202 | the pinned loader checks only size, bounds and non-overlap; it never requires exact tiling, so this cannot be used as an accept/reject gate
OVERBROAD   | MLX kernel families include matmul2d for affine   | _repos/mlx/mlx/backend/metal/kernels/quantized.h (0 hits for matmul2d) | affine has qmv (vector) and qmm (simdgroup MMA) only; matmul2d appears only in dense steel/NAX GEMM, attention and gated delta
CORRECT     | TensorFold re-lays affine out, does not replace it | _repos/TensorFold/docs/quantization.md ("keeps packed words, scales and biases at their stored precision ... does not convert a checkpoint during loading")
WRONG       | Splash re-lays it out rather than replacing it    | _repos/splash/runtime/metal/abi/QuantFormat.h:88-127, :150-160 | Splash's ABI carries 44 formats, incl. raw GGUF blocks q4k/q5k/q6k/q3k/q2k/iq*/pq20 alongside af<b>g<g>
WRONG       | Splash, TensorFold and vLLM Metal converged on one layout | _repos/splash/runtime/metal/abi/QuantFormat.h:98-126 (per-GGUF-type formats) and _repos/TensorFold/docs/quantization.md ("GGUF, AWQ, GPTQ, NVFP... require their own readers") | only vLLM Metal converged; Splash implements foreign block layouts internally, TensorFold does not accept them at all
CORRECT     | the engine that kept raw blocks pays a second path | _repos/vllm-metal/vllm_metal/gguf/raw_block.py:5-8, :47-48 (separate qmv kernels plus a transient dequant above batch 8)
CORRECT     | no 4-bit/8-bit operand reaches the tensor unit     | _repos/mlx/mlx/backend/metal/kernels/quantized.h:226-333 (SIMT dot) and :2790 qmm (simdgroup MMA on 16-bit); _repos/llama.cpp/ggml/src/ggml-metal/kernels/mul_mv_mma.metal:605 dequantizes to threadgroup first | verified in MLX and llama.cpp; Splash and inferd not re-verified this pass
CORRECT     | matmul2d needs macOS 26.2 and GPU gen 17+         | _repos/mlx/mlx/backend/metal/device.cpp:1046-1061 | gen is 18 for architecture 'p' (`gen >= (arch == 'p' ? 18 : 17)`); a copied gate at 17 admits unsupported 'p' parts
OVERBROAD   | shapes cannot distinguish 4-bit/128 from 8-bit/64 | _repos/mlx/mlx/ops.cpp:142 (only bits*group is checked) | with in_features K from config.json, bits = 32*w_cols/K and group = K/scales_cols are both fixed; the ambiguity exists only when K is itself inferred (_repos/inferd/engine/src/moe.h:30)
WRONG       | scan exits 1 on no mask / 4-bit mask / residency  | /Users/jg/.agents/skills/metal-kernel/scripts/check_kernel.py:32 (MK03 warn), :44 (MK07 warn), :54 (MK10 warn), :247-249 (exit 1 only on errors; warnings need --strict) | three of the seven named hazards are warnings: the scan exits 0 with no residency set, no partial-tile mask, or unmasked nibble shifts
WRONG       | distilled from MLX v0.32.3                       | _repos/mlx/mlx/version.h:7-9 | the pinned tree is 0.32.5
```

## Blocking

Ordered by what produces silently wrong numbers first.

1. **`4.375` at group 128 is wrong; it is 4.25** (format-contract.md:34).
   Every weight-budget and admission check built on that number is 0.125
   bpw too high. Splash's own ABI block (`af4g128` = 68 B per 128) is the
   independent check. The only arithmetic that yields 4.375 is fp16 scale +
   fp32 bias, which breaks the doc's "model dtype" rule it states two lines
   earlier.
2. **"group 32 falls out exactly" for Q4_K/Q5_K will read the wrong
   elements** (format-contract.md:47). The Q4_K 32-groups are not a contiguous
   nibble stream: group 2j is the low nibble of `qs[0:32]`, group 2j+1 is the
   high nibble of the *same bytes* (`ggml-quants.c:1551-1558`). Scale/bias
   conversion alone yields a matrix with elements permuted inside every 64
   block — right bandwidth, right scale, garbage logits. The row needs
   "de-interleave: chunk of 32 bytes -> groups 2j (low) and 2j+1 (high)".
3. **The Q4_0/Q4_1/Q8_0 row's `bias = -8*scale` is a 16x error for
   Q8_0** (format-contract.md:48). `gguf_quants.cpp:46/68/91`: Q4_0 -8*scale,
   Q4_1 the stored `m` verbatim, Q8_0 -128*scale. Split the row.
4. **NVFP4/MXFP4 do not map onto affine at all** (format-contract.md:49).
   The codes are E2M1 floats; `scale*q + bias` cannot express them, and
   MXFP4 has no global scale. Under a heading that says "maps onto affine
   losslessly" this will be implemented as a nibble reorder and produce
   wrong weights at MLX speed. Either a codebook kernel or 8-bit widened
   codes (doubling storage), or keep the block format — which is what both
   Splash and vLLM Metal do.
5. **The "converge on one layout" rule rests on a false premise**
   (format-contract.md:88-90). Splash's ABI enumerates raw q4k/q5k/q6k/q3k/
   q2k/iq*/pq20 layouts next to `af<b>g<g>`; TensorFold refuses GGUF/AWQ/GPTQ
   entirely. The honest rule is the opposite of what the doc implies:
   foreign block layouts are the norm in shipping engines, and the
   "second kernel family" cost is the usual price, not a mistake to avoid.
6. **"One nibble order per file" is false for the format that matters most**
   (format-contract.md:69). A Q4_K_M file mixes Q4_K and Q6_K tensors
   (`llama-quant.cpp:715-722`), and GGUF nibble semantics differ per qtype
   (`Q4_0`: byte j holds j and j+16; `Q4_K`: byte j holds j and j+32).
   Unpacking must be keyed on the per-tensor qtype.
7. **The group-128 hedge is stated backwards in SKILL.md:50** ("Shapes cannot
   distinguish 4-bit group 128 from 8-bit group 64"). With `in_features` from
   config.json both are fully determined; the ambiguity exists only when K is
   inferred from the shapes. As written, a careful implementer will reject
   valid group-128 checkpoints — the exact failure the next bullet warns
   about. State the invariant instead: `bits*group = 32*w_cols/scales_cols`
   (which is literally MLX's check, `ops.cpp:142`).
8. **The scan's exit code does not cover three cited hazards**
   (SKILL.md:152-155). MK03, MK07 and MK10 are `warn`; exit 1 needs `--strict`.
   The two incidents the document ranks highest (missing residency set, no
   partial-tile mask) pass a green scan.

## Missing, and would cause a wrong implementation

- **The group-64-only kernel must split group 128, not reject it.** A group
  of 128 becomes two 64-groups with the same scale and bias, exact, codes
  untouched (`inferd/engine/src/moe.h:32-33`). The doc says only "reject a
  mismatch", which turns the most common MLX checkpoint into a load error.
- **Code bits at 3/5/6 straddle the uint32 boundary.** "element 0 in the LSBs"
  plus "last dim = K*bits/32" reads as nibble-aligned; MLX's 5- and 6-bit
  readers take bits across two words (`quantized.h:518-529`), and vLLM
  Metal's packer handles the straddle explicitly (`_pack_codes_le`). Say the
  packing is one little-endian bit string per row.
- **fp32 metadata is not a free choice.** Bit-for-bit Q4_K needs fp32
  scale/bias, which costs 2 bits/weight at group 32 — 6.0 bpw, not 4.5. The
  document asserts both and never reconciles them.
- **The Q4_K header is a 12-byte 6-bit field pack, not two arrays.** `sc` and
  `m` come from `get_scale_min_k4` over 12 bytes, and Q5_K adds `qh` bit
  planes (`mlx_native.py:_parse_kquant_scale_mins`). "scale = d*sc,
  bias = -dmin*m" hides the decode.
- **Bias is a per-group constant, so codes never cover 0..2^bits-1 exactly and
  must not be zero-pointed.** Both the scale sign and the offset come from
  the group; a signed-SIMD `dp4a` or any implicit `-2^(bits-1)` offset breaks.
  Only the AWQ-symmetric case has the fixed -2^(bits-1) (`mlx-lm utils.py:174-177`).
- **AWQ ships group 128 and bits 4 only.** mlx-lm hard-rejects `bits != 4`
  and defaults group 128 (`utils.py:113-116`); vllm-metal rejects any group
  but 128, `zero_point: false`, and `version: gemv`. The document's "group 64"
  serving layout is not what any pinned AWQ path produces.
- **`zero_point: false` (symmetric AWQ) is a separate branch**: bias =
  -2^(bits-1)*scale, exact in fp16 because the factor is a power of two. The
  AWQ row covers only the qzeros case.
- **MLX's GGUF importer stops at three types.** Q4_0/Q4_1/Q8_0 only
  (`gguf_quants.cpp:102-153`); every k-quant throws. Worth one line so nobody
  expects `mx.load` to be the reference for a Q4_K repack.
- **The version pin is stale**: mlx/version.h says 0.32.5. Not blocking, but
  the ledger cites 0.32.3 and the GPU-generation gate it cites has since
  grown the `arch == 'p' ? 18 : 17` branch (`device.cpp:1055-1056`).

## Not scored (no source in the pinned trees)

These are measurement or provenance claims that `_repos/` cannot settle, so
they are neither confirmed nor refuted here: the 3.8 TFLOP/s SIMT figure, the
"tens of TFLOP/s" tensor-path figure, KL ≈ 1e-3 for the 16-bit and int8 paths,
81 ms/residency cycle, 2.8 tok/s, 350-780 ms of host time, 963 → 959-962
tok/s, 340 vs 307 GB/s, 10x for a 64-row int4 tile, 12-15% M5 Max gains,
M4-class NAX wrongness, the macOS 26 → 27 logits failure, and the claim that
the probe set triggers 10/10.
