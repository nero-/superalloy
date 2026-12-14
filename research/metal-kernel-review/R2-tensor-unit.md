# R2 — tensor-unit claims in `metal-kernel`

Audited documents:

- `/Users/jg/.agents/skills/metal-kernel/SKILL.md`
- `/Users/jg/.agents/skills/metal-kernel/references/kernel-patterns.md`
- (where the claim lives there rather than in those two files: `assets/kernel-template.metal`)

Method: every claim was re-derived from source at the pinned commits below. The audited
directory `research/weights-formats-engines/` was not consulted. Line numbers are from these
trees:

| tree | commit | date |
|---|---|---|
| `mlx` | fc344c9 | 2026-11-06 |
| `llama.cpp` | aa75ff3 | 2026-11-10 |
| `TensorFold` | fb8fdf3 | 2026-11-10 |
| `splash` | 9124ff2 | 2026-11-05 |
| `inferd` | 205b90a | 2026-11-08 |
| `vllm-metal` | c8fb906 | 2026-11-10 |

Paths below are relative to `/Users/jg/Code/superalloy/research/_repos/`.

## Counts

| verdict | count |
|---|---|
| CORRECT | 8 |
| WRONG | 5 |
| OVERBROAD | 2 |
| UNSUPPORTED | 0 |

The zero is not a compliment: it means every claim I attacked turned out to have *some* source.
The failures are all in the same place — the document's central assumption about operand
width.

## Verdicts

`VERDICT | claim | evidence | correction`

```
WRONG      | No kernel feeds 4-bit or 8-bit operands to the tensor unit                                  | TensorFold/zig/kernels/metal/core/lane_projection.metal:71             | TensorFold passes packed 4-bit codes as a uint4b_format tensor operand to matmul2d; no dequant at all.
WRONG      | Assume 4-bit or 8-bit operands never reach matmul2d (SKILL.md:61)                              | inferd/engine/kernels/w4a8.metal:59-63                                 | int8 tensor x int4b_format tensor go straight into matmul2d with an `int` destination; pf8.metal:125-131 is int8 x int8.
WRONG      | Every one of those trees dequantizes to 16-bit or runs an int8 path (SKILL.md:164)              | TensorFold/zig/kernels/metal/core/lane_projection.metal:68-80          | Both width branches bypass dequantization: bits==4 is uint4b_format, bits==8 is uint8_t, and the epilogue does scale*P + bias*sum(x).
OVERBROAD  | matmul2d needs macOS 26.2 and GPU generation 17 or later                                        | mlx/mlx/backend/metal/device.cpp:1052-1059                             | That is MLX's NAX gate only, and 'p' arch needs gen 18; llama.cpp gates on MTLGPUFamilyMetal4 + device name; Splash runs matmul2d on Apple9.
CORRECT    | NAX produced wrong results at prefill sizes on an M4 Pro                                        | inferd/engine/src/gpu.h:19-21                                          | None. The same comment shows the working gate is `supportsFamily:MTLGPUFamilyApple10` (gpu.h:26), not the macOS 26.2 + gen-17 pair.
CORRECT    | The descriptor is 16x32x16                                                                      | mlx/mlx/backend/metal/kernels/steel/gemm/nax.h:401-408                 | None for MLX. It is not the fastest: Splash uses 16x32x32, inferd measures peak at 128x64 (inferd/docs/EXPERIMENTS.md:55).
CORRECT    | bm 32/64, bn 64, bk 64                                                                          | mlx/mlx/backend/metal/quantized.cpp:1001-1003                          | None.
CORRECT    | llama.cpp's tile is 64x128 with a 32-element K step                                             | llama.cpp/ggml/src/ggml-metal/ggml-metal-impl.h:8-14                   | None; NRB=128, NRA=64, K step = SZ_SIMDGROUP*N_MM_NK = 32 (mul_mm.metal:44-45,70-74).
WRONG      | sizeof(T)==2 is required on the tensor path                                                     | inferd/engine/kernels/w4a8.metal:60-62                                 | 1-byte (int8_t, uint8_t) and 4-bit (int4b_format, uint4b_format) operands are accepted; no such static_assert exists in MLX.
CORRECT    | Decode applies scale*acc + sum*bias once per group, sum(x) over the group                       | mlx/mlx/backend/metal/kernels/quantized.h:333                          | None; `sum` is reloaded per group at quantized.h:1016-1028 and multiplies `bias` there, not in the inner loop.
CORRECT    | Epilogue reconstructs with kOff 8 for 4-bit and 128 for 8-bit                                   | inferd/engine/kernels/w4a8.metal:6-8                                   | None; w4a8.metal:19 gives the masks (q ^ 8, q ^ 0x80) that make kOff 8 and 128 literal.
CORRECT    | int8 pays only over long K: 32-47 TOPS at a 64-wide run, 87-99 with all of K                    | inferd/engine/kernels/pf8.metal:3                                      | None, but the claim is shape-bound: M5 Max, 4096 x 6144 x 2560, and 256 -> 72, 512 -> 83 sit between the two ends.
CORRECT    | int8 x int4 signed codes measured 15-20% faster than the unsigned pair                          | inferd/engine/kernels/w4a8.metal:6                                     | None.
WRONG      | The matmul2d destination accumulates in float                                                   | inferd/engine/kernels/pf8.metal:131                                    | The integer path accumulates `int` (also w4a8.metal:68); assets/kernel-template.metal:52 states float unconditionally.
OVERBROAD  | Weights get flipped in place because it is faster                                               | inferd/engine/kernels/w4a8.metal:60-61                                 | The flip is what makes the codes legal int4b_format values; the 15-20% is a second-order win on top of a type requirement.
```

## Blocking items

### B1. "Four-bit and eight-bit operands never reach `matmul2d`" is false, and it is the document's load-bearing assumption

SKILL.md:61 tells the reader to *assume* the impossible and then prove a vendor claim with a
throughput measurement. Two independent trees in this repository ship the exact thing the
sentence denies, on the same instruction:

1. `TensorFold/zig/kernels/metal/core/lane_projection.metal`

   ```metal
   #if TF_BITS == 4
   #define TF_STAGE_CODES(raw)
   #define TF_GROUP_PRODUCT(g) \
       tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b( \
         (device uchar*)W + ((size_t)tile * KG + (g)) * (NT * GS / 2), dextents<int32_t, 2>(GS, NT)); \
       auto a = tA.slice((g) * GS, 0); \
       ...
       op.run(a, b, P);
   #elif TF_BITS == 8
       tensor<device uint8_t, ...> b(...);
   ```

   (lines 68-81; the cooperative variant repeats it at 259/265 with `b` pointing directly at
   device weights, and the threadgroup staging form at 200 uses
   `tensor<threadgroup uint4b_format>`.)

   These are live. `zig/src/core/affine4_lane.zig:12` builds `lane.Layout{ .bits = 4,
   .group = 64, .cooperative = order == null, .reg = order != null }`, and
   `zig/src/core/lane_projection.zig:253` binds `tf_lane_pair` / `tf_lane` from that Layout.
   For bits 4 and 8 the codes are the operand; `TF_STAGE_CODES` is deliberately empty.

2. `inferd/engine/kernels/w4a8.metal:59-63`

   ```metal
   auto tA = tensor<device int8_t, DT2, tensor_inline>((device int8_t*)U, DT2(K, M));
   using WE = metal::conditional_t<BITS == 4, int4b_format, int8_t>;
   using WP = metal::conditional_t<BITS == 4, uchar, int8_t>;  // int4b_format tensors take a byte pointer
   auto tW = tensor<device WE, DT2, tensor_inline>((device WP*)Wq, DT2(K, N));
   constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
   ```

   with `get_destination_cooperative_tensor<AT, WT, int>()` at line 68.

3. `inferd/engine/kernels/pf8.metal:125-131` — int8 x int8, `int` destination, one matmul2d
   run over `dynamic_extent` K.

So the assertion holds for MLX (no int8 tensor operand anywhere in
`mlx/backend/metal/kernels/steel/`), llama.cpp (`mul_mm.metal` dequantizes every block type
into a half/bfloat threadgroup tile before the MMA) and Splash (kernel operands are bf16,
`runtime/metal/kernels/shared/gguf_float.metal:220-260`), and fails for TensorFold (4-bit and
8-bit) and inferd (int8, and int8 x int4).

Consequences to fix:

- SKILL.md:61-62 — "Assume ... never reach `matmul2d`" must become a width decision with the
  two shipped counter-examples named, otherwise an implementer steals a conversion step they
  do not need, or skips the one they do.
- SKILL.md:164 — the rationalisation row must lose "No kernel in ... TensorFold ... does".
- kernel-patterns.md:26 — "exact codes are widened and the zero-point is paid in the epilogue"
  is only true of `tf_lane`'s register path; `tf_lane`/`tf_lane_pair` keep the codes packed.

### B2. `sizeof(T) == 2` is not a property of the tensor path

kernel-patterns.md:119-120 and `assets/kernel-template.metal:48-52` present it as a constraint
("fp32 inputs are not accepted by the aligned tile kernels", "the destination accumulates in
float"). Both halves are too strong:

- Operand width: 1 byte (`int8_t`, `uint8_t` — `pf8.metal:125-126`,
  `lane_projection.metal:79`), 1 byte holding two 4-bit codes (`int4b_format`,
  `uint4b_format` — `w4a8.metal:60-62`, `lane_projection.metal:71`). There is no
  `sizeof(T)==2` assert in MLX to inherit the rule from.
- Accumulator: `int` for the integer path (`pf8.metal:131`, `w4a8.metal:68`), and inferd keeps
  a second float destination from the same int accumulators (`w4a8.metal:69`).

An implementer who trusts the template will either reject a legal 4-bit-operand design or write
a float accumulator on an int8 path — the second is a silent-corruption class bug for
`|sum_k a w| > 2^24`.

### B3. "macOS 26.2 and GPU generation 17" is one tree's gate, presented as the instruction's

`mlx/.../device.cpp:1046-1063`:

```cpp
bool is_nax_available() {
#ifdef MLX_METAL_NO_NAX
  return false;
#else
    if (__builtin_available(macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) { can_use_nax = true; }
    auto arch = d.get_architecture().back();
    auto gen = d.get_architecture_gen();
    can_use_nax &= gen >= (arch == 'p' ? 18 : 17);
```

Three problems with quoting it as "`matmul2d` needs ...":

1. It gates *NAX kernels*, not the instruction; the function is named `is_nax_available` and is
   consumed at `quantized.cpp:644/710/1205`.
2. `gen` is the number inside the architecture string, parsed as characters 3 and 2 from the end
   (`device.cpp:689-697`), so 17 is the M5-class entry in *that* scale. Nothing in the tree
   translates it, and the skill repeats the raw number. The 18 for `'p'` (phone) is dropped.
3. Other trees express the same practical cut differently, so the reader cannot reconcile them:
   - llama.cpp: `has_tensor = supportsFamily:MTLGPUFamilyMetal4`, then disabled unless the
     device *name* contains M5/M6/A19/A20 (`ggml-metal-device.m:1147-1164`), plus a runtime
     compile probe of a `matmul2d(16,16,dynamic_extent)` kernel (`:1167-1205`).
   - inferd: `[dev supportsFamily:MTLGPUFamilyApple10]` (`engine/src/gpu.h:26`).
   - Splash: floor is `MTLGPUFamilyApple9` with an enforced macOS 26.4
     (`runtime/metal/DeviceCapabilities.hpp:19-27`) and `block_indexer_score` compiles matmul2d
     with bf16 operands and no class check (`runtime/metal/kernels/shared/block_indexer.metal:261`,
     dispatch at `runtime/ops/BlockIndexer.cpp:121`).

   llama.cpp's own note at `ggml-metal-device.m:1152-1155` — "M2 Ultra: ~5% slower; M4, M4 Max:
   no significant difference" — is a first-party statement that the tensor API *runs correctly*
   on M4. It does not contradict B1's neighbours (inferd measures MLX's NAX kernels wrong on an
   M4 Pro), but it does contradict "needs generation 17".

Fix: state the gate per tree, and give the actionable identity — Apple10 (M5+) is where the
neural accelerators are (`splash/runtime/metal/DeviceCapabilities.hpp:9-13`, which is the numeric
translation the skill is missing), and MLX's `gen >= 17` is the same cut in a different scale.

## Missing content that would change an instruction choice

1. **`int4b_format` versus `uint4b_format`.** The skill never names either type. They differ in
   signedness, and choosing wrongly is an off-by-8 per code unless compensated:
   `w4a8.metal:60` (signed, after flipping with `q ^ 8`) against
   `lane_projection.metal:71` (unsigned, raw `q`, no offset). The `+8S` term that pays for the
   flip is in `w4a8.metal:8`.
2. **Why the group scale must be an epilogue FMA.** MLX affine groups cannot be expressed by the
   instruction's own block scaling — `inferd/docs/EXPERIMENTS.md:57` records "block scales only
   power-of-two `fp8_ue8m0` per 32 (cannot carry MLX's affine group scales)". That, and not
   taste, is what forces `scale*acc + sum*bias` (MLX) or `fma(s, P, fma(bb, xs, C))`
   (`lane_projection.metal:164-171`) on every path including the 4-bit-operand one.
3. **`dynamic_extent` K.** Both fast paths make K dynamic so one `op.run` covers the projection
   (`pf8.metal:127`, `llama.cpp/.../mul_mm.metal:70-72`). A static-K descriptor is the mechanism
   behind the 32-47 TOPS number the document already quotes.
4. **Tile size is the rate, and the template's tile is half peak.** `assets/kernel-template.metal:48`
   offers 16x32x16 as *the* tensor path; inferd measures 124 TFLOPS at 128x64, 121 at 64x64 and
   64 at 64x32 for the same 4096³ fp16 problem (`inferd/docs/EXPERIMENTS.md:55`). An implementer
   copying the template lands on the 64-TFLOPS end without being told.
5. **The OS floor differs per tree** (MLX 26.2 via `__builtin_available`; Splash enforces 26.4
   while its own comment says the MPP kernels need 26.2,
   `DeviceCapabilities.hpp:19-21`). "Gate at runtime" is right, but the deployment target must be
   read from the tree being ported.
6. **Which tree to copy for which path.** The document says "every one dequantizes to 16-bit or
   runs an int8 path" as if the two are interchangeable. They are different projects: MLX has no
   int8 tensor path at all, and the int8/W4A8 numbers quoted throughout kernel-patterns.md §2-§3
   are inferd's. Say so once, so a reader does not go looking for `kOff` in MLX.

## Evidence appendix (verbatim)

MLX NAX gate, `mlx/mlx/backend/metal/device.cpp:1046-1063` — quoted above.

MLX tile choice, `mlx/mlx/backend/metal/quantized.cpp:1000-1003`:

```cpp
  // Use smaller bm when one block covers all of M. Only qmm_t_nax has a 32-row
  // instantiation.
  int bm = (transpose && M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;
```

MLX decode algebra, `mlx/mlx/backend/metal/kernels/quantized.h:333`:

```cpp
  return scale * accum + sum * bias;
```

with the group reload at `:1016` (`U sum = load_vector<T, U, values_per_thread, bits>(x, x_thread);`)
inside the `k += block_size` loop, and `block_size == group_size`.

TensorFold 4-bit operand and epilogue, `lane_projection.metal:164-171`:

```metal
    const float xs0 = TF_SUM_VALUE(fm, g);
    const float xs1 = TF_SUM_VALUE(fm + 8, g);
    ...
          C[i] = fma(s[f][j], P[...], fma(bb[f][j], r ? xs1 : xs0, C[i]));
```

inferd int8 x int4, `w4a8.metal:59-69`; int8 x int8 with int destination, `pf8.metal:119-132`.

inferd M4 Pro statement, `engine/src/gpu.h:19-21`:

```cpp
  // GPU neural accelerators (Apple10 family: M5 and later). Without them (M4 Pro, 2026-11-01) MLX's NAX kernels we
  // vendor (mlx_qmm, mlx_attn) compute wrong results at prefill sizes, so callers route around them. NAX_GPU=0/1
  // overrides the detection.
```

llama.cpp tensor-API gate, `ggml/src/ggml-metal/ggml-metal-device.m:1147-1164`:

```objc
                dev->props.has_tensor = [dev->mtl_device supportsFamily:MTLGPUFamilyMetal4_GGML];
                ...
                // - M2 Ultra:   ~5% slower
                // - M4, M4 Max: no significant difference
                if (getenv("GGML_METAL_TENSOR_ENABLE") == NULL &&
                    ![[dev->mtl_device name] containsString:@"M5"] &&
                    ...
```

llama.cpp tile, `ggml-metal-impl.h:8-14`: `SZ_SIMDGROUP 16`, `N_MM_NK 2`,
`N_MM_BLOCK_X 4`, `N_MM_BLOCK_Y 2`, `N_MM_SIMD_GROUP_X/Y 2` => NRA 64, NRB 128,
`N_MM_NK_TOTAL` 32; `mul_mm.metal:70-74` passes `NRB, NRA, dynamic_extent` to the descriptor.
