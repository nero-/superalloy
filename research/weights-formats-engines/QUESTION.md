# Why does every Mac engine use its own quant format, why not plain safetensors, and how do the other engines get concurrency (and prefill) right?

**Question.** (1) What do the major Apple-Silicon inference engines actually
do — Splash, TensorFold, oMLX, MLX-Serve, vLLM Metal, llama.cpp/Metal, Exo and
the rest — and which of their mechanisms should superalloy adopt? (2) Is
safetensors sufficient as a weight format, why does MLX quantization exist,
what does vLLM/hyperflare store in their safetensors, and what would it take
for superalloy to consume standard (AWQ/GPTQ/FP8/MXFP4/NVFP4) checkpoints
directly on Metal? (3) Which concurrency and prefill techniques in these
engines are portable, and which are tied to one model or one chip?

**Decision it informs.** superalloy's checkpoint/quantization contract, its
conversion-vs-direct-consumption choice, and the prefill/concurrency kernel
roadmap for the M5 Ultra 256 GB target with any-Mac fallback.

**Scope.**

- Repositories pinned at `research/_repos/`:
  - `incoai/splash` `9124ff2ce1e6d19dab6bb0f2aa94b214b1271ce2`
  - `ashhart/TensorFold` `fb8fdf3d8501255058a3221452164c56cb9a57ca`
  - `jundot/omlx` `1de88e785948246b46d3dfe70a353d68609b557d`
  - `ddalcu/mlx-serve` `9191fbdf697df333cac19ec7a93eaa1098ce3ad5`
  - `igurss/mlx-chronos` `4c34f48828a234aac2980292e6a1732b457d8300`
  - `vllm-project/vllm-metal` `c8fb906f5783bf9f6dbe2c310cb39f081c387848`
  - `ml-explore/mlx` `fc344c986c4169d99f76b5d95ae6b4a58a359a63`
  - `ggml-org/llama.cpp` `aa75ff3239f9cc675b081697deda9e1b112345c6`
  - Prior corpora: `research/hyperflare-inference/`, `research/superalloy-metal-backend/`.
- External: safetensors specification and HF docs, vLLM quantization docs,
  MLX quantization docs, Apple Metal tensor/quantized-format docs, engine
  homepages and benchmark pages.
- Include: weight layout and quantization semantics, kernel paths that consume
  them, batching/concurrency mechanisms, prefill mechanisms, measured rates.
- Exclude: pricing, app UX, image/video/audio generation, licensing beyond a
  compatibility note, and model quality except where a quant scheme is
  reported to break outputs.

**Out of scope.** Building or running any engine, downloading checkpoints,
benchmarking on this machine (no M5 Ultra here), and vendor marketing claims
that carry no machine or method.

**Tier.** deep. Sixteen readers cover one seam each across eight repositories
and the external specifications; the lead synthesizes and runs an adversarial
pass.

**What finding would change the answer.** If a standard safetensors quant
format (AWQ/GPTQ/FP8/MXFP4/NVFP4) can be consumed by a Metal kernel at the same
throughput as MLX's affine format, then superalloy should read ecosystem
checkpoints directly and skip a proprietary conversion. If instead the affine
group layout is materially faster on M5 tensor units, superalloy should keep a
prepare/convert step. If prefill speed in the fastest engines comes from a
model-specific trick rather than a general kernel technique, the prefill plan
must be re-scoped.

**Source IDs and prefixes.** `S301`–`S396`; claim prefixes `Q01`–`Q16`.
Tiers: 1 = source code or normative specification; 2 = vendor/project design
documentation or vendor session; 3 = secondary benchmark, blog, or forum.
Cohorts: `splash@9124ff2`, `tensorfold@fb8fdf3`,
`omlx@1de88e7`, `mlxserve@9191fbd`, `chronos@4c34f48`,
`vllm-metal@c8fb906`, `mlx@fc344c9`, `llamacpp@aa75ff3`,
`hf-safetensors`, `vllm-quant-docs`, `apple-metal-2026`,
`hyperflare-repo@d2b5c5f`, `inferd@205b90a`.
