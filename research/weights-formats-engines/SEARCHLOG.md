# Search log — weights, formats, engines

Date 2026-11-10. Repositories pinned in `QUESTION.md`. Every row was run in this
session; "hits" is an approximate match count or number of results returned.

| date | engine | exact query | hits | screened | included |
|---|---|---|---|---|---|
| 2026-11-10 | gh | `gh search repos splash --limit 6` | 6 | 2 | `incoai/splash` |
| 2026-11-10 | gh | `gh search repos tensorfold --limit 6` | 6 | 2 | `ashhart/TensorFold` |
| 2026-11-10 | gh | `gh search repos omlx --limit 6` | 6 | 3 | `jundot/omlx` |
| 2026-11-10 | gh | `gh search repos mlx-serve --limit 6` | 6 | 2 | `ddalcu/mlx-serve` |
| 2026-11-10 | gh | `gh search repos "mlx inference engine" --limit 10` | 10 | 3 | `igurss/mlx-chronos`, `Odyssai-eu/OdyssAI-X` |
| 2026-11-10 | gh | `gh search repos "metal llm inference" --limit 10` | 10 | 0 | none (no engine with published numbers) |
| 2026-11-10 | gh | `gh search repos vllm-metal --limit 6` | 6 | 3 | `vllm-project/vllm-metal` |
| 2026-11-10 | git | `git clone --depth 1` for splash, TensorFold, omlx, mlx-serve, mlx-chronos, vllm-metal, mlx, llama.cpp | 8 | 8 | all eight pinned |
| 2026-11-10 | shell | `git rev-parse HEAD` in each clone | 8 | 8 | commit pins |
| 2026-11-10 | shell | `ls; head -20 README.md` in each engine repo | 40 | 8 | engine identity and claims |
| 2026-11-10 | shell | `find mlx -name "*quant*" -path "*nn*"`; `ls mlx/backend/metal/kernels \| grep fp4\|fp8\|quant` | 12 | 2 | MLX quantized layout and kernels |
| 2026-11-10 | rg | `rg -n "quant\|safetensors\|prefill\|batch\|scheduler"` across splash/TensorFold/omlx/mlx-serve/vllm-metal | 900+ | 40 | per-engine cards |
| 2026-11-10 | webfetch | safetensors README / format spec | 1 | 1 | S301 |
| 2026-11-10 | webfetch | safetensors `src/tensor.rs`, JSON schema | 2 | 2 | S302 |
| 2026-11-10 | webfetch | HF Transformers quantization overview + AWQ docs | 2 | 2 | S303 |
| 2026-11-10 | webfetch | docs.vllm.ai quantization index, AWQ, GPTQ, FP8, compressed-tensors, ModelOpt | 6 | 4 | S308 |
| 2026-11-10 | webfetch | mlx docs quantization | 1 | 1 | S316 |
| 2026-11-10 | webfetch | vllm.ai blog 2026-09-22 vllm-metal v0.28.0 | 1 | 1 | S323 |
| 2026-11-10 | webfetch | arXiv 2609.19169 SiliconBench | 1 | 1 | S388 |
| 2026-11-10 | shell | `sed -n '1,240p' docs/ARCHITECTURE.md` (inferd, for cross-reference) | 1 | 1 | prior corpus reuse |
| 2026-11-10 | rg | `rg -n "PD\|disagg\|KVChunk\|ArraysState" exo` | 40 | 2 | S393 |
| 2026-11-10 | webfetch | exo, pd-bridge, OdyssAI-X repositories | 3 | 3 | S391, S392, S394, S395 |
| 2026-11-10 | webfetch | MLC-LLM docs; Apple Core AI API index | 2 | 2 | S396 |
| 2026-11-10 | shell | `sed -n` on llama.cpp ggml-common.h, ggml-quants.c, ggml-metal-ops.cpp, mul_mm.metal | 6 | 4 | S349–S352 |
| 2026-11-10 | shell | `sed -n` on llama.cpp server-context.cpp, llama-kv-cache.cpp | 2 | 2 | S353 |
| 2026-11-10 | shell | `sed -n` on mlx quantized.cpp, quantized.h, quantized_nax.h, fp_quantized.h | 8 | 5 | S313–S315, S355–S358 |
| 2026-11-10 | shell | `sed -n` on splash runtime/metal/abi/*.h, docs/internals.md, docs/performance.md | 5 | 3 | S325–S330 |
| 2026-11-10 | shell | `sed -n` on vllm-metal platform.py, awq_loader.py, docs/gqa-prefill.md | 4 | 3 | S319–S322 |
| 2026-11-10 | shell | `sed -n` on omlx scheduler.py, paged_cache.py, oq_a8_nax.metal | 4 | 3 | S337–S342 |
| 2026-11-10 | shell | `sed -n` on mlx-serve AGENTS.md, benchmarks.md, native.zig, prefill_chunk.zig | 4 | 3 | S343–S348 |
| 2026-11-10 | shell | `sed -n` on mlx-chronos methodology, results archive | 3 | 2 | S385, S386 |
| 2026-11-10 | shell | `sed -n` on TensorFold docs/quantization.md, recipes, metal kernels | 6 | 6 | S331–S336 |
| 2026-11-10 | shell | `sed -n` on inferd RESULTS/EXPERIMENTS (quality, dispatch, prefill rows) | 4 | 3 | S361, S362, S379–S382 |
| 2026-11-10 | shell | `sed -n` on mlx_lm convert/utils (scratch copy) | 2 | 1 | S318 |

Saturation: after sixteen slices, one review pass added no new engine family
with published prefill/decode numbers on Apple silicon.

## Notes on coverage

- `mlx-lm` itself is not a clone in `_repos`; the reader working on MLX checkpoint
  contract downloaded `convert.py` and `utils.py` into `_scratch/` and carded them
  with their line numbers.
- `exo`, `pd-bridge`, and `OdyssAI-X` were cloned by their reader into
  `work/Q16/` rather than `_repos`, because they are evidence for one slice only.
- Two agents were relaunched or continued: the TensorFold slice crashed once
  (incomplete tool call) after writing three cards, and the Q16 reader stopped
  after its claim ledger; the second TensorFold run completed the cards, and the
  lead composed `fragments/Q16.md` from the reader's claims before the reader's
  own version replaced it.
