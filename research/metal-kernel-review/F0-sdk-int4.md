# F0 — the skill was wrong about 4-bit tensor operands

Found by the lead during review setup, 2026-11-11, in the installed SDK rather
than in any repository. Blocking: it changes step 3 of the skill.

## What the skill said

> "Assume 4-bit or 8-bit operands never reach `matmul2d`; if a vendor API claims
> otherwise, prove it with a throughput measurement before designing around it."

and, in the rationalisations table:

> "No kernel in MLX, TensorFold, llama.cpp, Splash or inferd does; every one
> dequantizes to 16-bit or runs an int8 path."

## What the SDK says

`/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h`
lists the supported operand combinations, and they include:

```
//  half     int4b_format   half
//  half     int4b_format   float
//  half     uint4b_format  half
//  half     uint4b_format  float
//  int8_t   int4b_format   int32_t
//  uint8_t  uint4b_format  int32_t
//  bfloat   int4b_format   bfloat
//  bfloat   uint4b_format  bfloat
//  bfloat   int4b_format   float
//  bfloat   uint4b_format  float
```

and the implementation maps the types explicitly:

- `__impl/MPPTensorOpsTypes.h:113-117` — `int4b_format` → `__tensor_ops_datatype_int4`,
  `uint4b_format` → `__tensor_ops_datatype_uint4`, behind `__HAVE_INT4B_FORMAT_TYPE__`.
- `__impl/MPPTensorOpsMatMul2dImpl.h:2505-2528` — the source data type may be
  `uint8_t/int8_t/uint4b_format/int4b_format/float/half/bfloat`; the destination
  may be `float/half/bfloat/int32_t`.
- `MPPTensorOpsMatMul2dImpl.h:4264` treats either operand being int4 as a distinct
  implementation branch.

So a 4-bit weight operand can feed the tensor instruction, paired with a bf16 or
half activation operand.

## Why the skill still says "dequantize first" — but for a better reason

The affine group scale is per output column and per 64-element K group. A single
`matmul2d` over all of K sums every group into one accumulator, so the scale
cannot be applied afterwards. The options are:

1. Run one MMA per 64-element K group and scale each partial before accumulating.
   That is exactly the shape that made int8-on-4-bit lose to bf16 at prefill in
   the engine we measured (32-47 TOPS at a 64-wide K run against 87-99 with all
   of K), so it is likely to lose again here.
2. Use hardware block-scale planes, which apply the scale inside the instruction.
   Those are the quantized tensor formats Apple described for a later OS; they are
   not in this SDK (`tensor_blockwise` / plane-scales headers are absent), so they
   are not an option on macOS 26.
3. Dequantize into a 16-bit threadgroup tile and use one long-K MMA. What every
   engine we read does, and what the skill should keep recommending *as the
   default*.

The empirical statement was true — none of the five engines uses an int4
operand — but the API statement was false, and a kernel engineer who reads the
header would rightly distrust the rest of the document.

## What changed

- Step 3 now states both facts and makes the choice a measurement, with the
  per-group-scale reason spelled out.
- The rationalisations row is rewritten: the engines dequantize because of the
  scale geometry, not because the instruction is unavailable.
- `references/kernel-patterns.md` gains the int4-operand variant under pattern 3,
  marked unmeasured, with the exact experiment to run.

## The experiment this creates

One shape, two kernels, same reference: `int4b_format × bfloat16` MMA with
per-group scaled accumulation, against bf16 threadgroup dequantize plus one MMA
over all of K. Shapes M = 1, 8, 64, 512, 2048; N = 5120; K = 5120. Report
TFLOP/s and top-1. If the int4 path wins at prefill, it is a genuine advantage
over every engine we read; if it loses, the skill's default is confirmed with a
reason instead of an assumption.
