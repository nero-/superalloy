# Search log — superalloy metal backend

Date 2026-11-08. Repositories pinned: `Incept5-AI/inferd` at
`205b90adeb6228f261d604d8f8556ef056bd259a`, `NVIDIA/hyperflare-inference` at
`d2b5c5f3de72265d144afd8c94240e114eb5e40d`. Every row was run in this session.
"Query" is the exact search string or command; "screened" is pages/files opened;
"included" is source cards that survived.

| date | engine | exact query | hits | screened | included |
|---|---|---|---|---|---|
| 2026-11-08 | git | `git clone --depth 1 https://github.com/Incept5-AI/inferd.git` | 1 | 1 | inferd repo |
| 2026-11-08 | git | `git rev-parse HEAD` / `git log -1` | 1 | 1 | commit pin 205b90a |
| 2026-11-08 | shell | `du -sh inferd; ls engine docs bench results` | 1 | 6 | source map |
| 2026-11-08 | shell | `wc -l docs/*.md engine/src/* engine/kernels/*` | 1 | 4 | architecture, results, machines |
| 2026-11-08 | rg | `rg -n "^#{1,3} " docs/ARCHITECTURE.md docs/RESULTS.md docs/MACHINES.md` | 80 | 3 | S201, S219, S243 |
| 2026-11-08 | shell | `sed -n '1,240p;240,520p;520,760p;760,918p' docs/ARCHITECTURE.md` | 4 | 1 | S201, S219, S237, S267 |
| 2026-11-08 | shell | `sed -n '1,291p' docs/MACHINES.md` | 1 | 1 | S223, S262, S291 |
| 2026-11-08 | shell | `sed -n '/^## (b) Mac Studio/,/^## (c)/p' docs/RESULTS.md` | 1 | 1 | S222, S243 |
| 2026-11-08 | shell | `sed -n '/^## (i) int8 prefill/,/^## (j)/p' docs/RESULTS.md` | 1 | 1 | S263 |
| 2026-11-08 | shell | `sed -n '/^## (r) QA8/,/^## (s)/p' docs/RESULTS.md` | 1 | 1 | S263 |
| 2026-11-08 | shell | `sed -n '/^## Caveats/,/^## /p' docs/RESULTS.md` | 1 | 1 | S243 |
| 2026-11-08 | shell | `sed -n '1,120p' docs/EXPERIMENTS.md` | 1 | 1 | S221, S236, S244 |
| 2026-11-08 | rg | `rg -n "KV8|attn_mpp|W4A8|QA8|PF8|CB_SPLIT|RESIDENCY" docs engine/src engine/kernels` | 420 | 12 | S208, S212, S267, S272 |
| 2026-11-08 | rg | `rg -n "fits\(|admit|preempt|snapshot|BlockTuner" engine/src/scheduler.h` | 96 | 1 | S220, S226, S233 |
| 2026-11-08 | rg | `rg -n "spill|SPILL|F_NOCACHE|checksum" engine/src/spill.h docs/CONTEXTS.md` | 88 | 2 | S227, S228 |
| 2026-11-08 | rg | `rg -n "ane_|ANE_|IOSurface|MIL|kANEF" engine/src/ane.h engine/kernels/ane.metal docs` | 140 | 4 | S237, S239, S240, S241 |
| 2026-11-08 | rg | `rg -n "affine_qmm|steel_attention|nax|matmul2d" engine/third_party/mlx engine/kernels` | 210 | 6 | S285, S286, S287 |
| 2026-11-08 | rg | `rg -n "draft|spec_accept|BlockTuner|DFlash" engine/src/dflash.h engine/kernels/spec.metal engine/src/scheduler.h` | 180 | 4 | S231, S232, S234 |
| 2026-11-08 | websearch | `Mac Studio M5 Ultra 256GB specifications memory bandwidth` | 8 | 5 | S273, S274, S275 |
| 2026-11-08 | webfetch | `apple.com/mac-studio/specs/` | 1 | 1 | S273 |
| 2026-11-08 | webfetch | `apple.com/newsroom/2026/08/... M5 Ultra` | 1 | 1 | S274 |
| 2026-11-08 | webfetch | `tomshardware.com/.../apple-mac-studio-m5-ultra-review` | 1 | 1 | S275 |
| 2026-11-08 | webfetch | `developer.apple.com/documentation/metal/mtldevice/hasunifiedmemory` | 1 | 1 | S276 |
| 2026-11-08 | webfetch | `developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize` | 1 | 1 | S277 |
| 2026-11-08 | webfetch | `developer.apple.com/.../finding-multiple-gpus-on-an-intel-based-mac` | 1 | 1 | S278 |
| 2026-11-08 | websearch | `DGX Spark LLM inference benchmark prefill decode tokens per second 2026` | 8 | 6 | S249, S250, S251, S252, S253 |
| 2026-11-08 | webfetch | `docs.nvidia.com/dgx/dgx-spark/hardware.html` | 1 | 1 | S249 |
| 2026-11-08 | webfetch | `nvidia.com/en-us/products/workstations/dgx-spark/` | 1 | 1 | S250 |
| 2026-11-08 | webfetch | `spheron.network/blog/dgx-spark-vs-rtx-5090-for-local-llms-tokens-per-second-2026/` | 1 | 1 | S251 |
| 2026-11-08 | webfetch | `mindstudio.ai/blog/m5-ultra-vs-dual-dgx-spark` | 1 | 1 | S252 |
| 2026-11-08 | webfetch | `presenc.ai/research/local-llm-tokens-per-second-benchmarks-2026` | 1 | 1 | S253 |
| 2026-11-08 | websearch | `Mac Studio M5 Ultra LLM inference prefill tokens per second MLX benchmark` | 8 | 5 | S280, S288 |
| 2026-11-08 | webfetch | `machinelearning.apple.com/research/mlx-distributed-inference` | 1 | 1 | S280 |
| 2026-11-08 | webfetch | `ml-explore.github.io/mlx/build/html/usage/distributed.html` | 1 | 1 | S283 |
| 2026-11-08 | webfetch | `github.com/ml-explore/mlx/discussions/2990` | 1 | 1 | S281 |
| 2026-11-08 | websearch | `JACCL MLX Thunderbolt RDMA tensor parallel Mac Studio benchmark 2026` | 8 | 4 | S282, S284 |
| 2026-11-08 | webfetch | `developer.apple.com/documentation/.../tn3205` | 1 | 1 | S282 |
| 2026-11-08 | webfetch | `jeffgeerling.com/blog/... rdma thunderbolt` | 1 | 1 | S284 |
| 2026-11-08 | shell | `grep -n "ANeFfn\|ANE_UNITS\|ANE_MIN_ROWS" docs/ARCHITECTURE.md docs/MACHINES.md` | 24 | 2 | S237, S238 |
| 2026-11-08 | shell | `grep -n "recommendedMaxWorkingSetSize\|KV_MARGIN\|0.12" engine/tools/server.mm` | 12 | 1 | S291 |
| 2026-11-08 | shell | `grep -n "group\|bits\|scale" engine/src/weights.h` | 40 | 1 | S293 |
| 2026-11-08 | rg | `rg -n "page_tokens|BF16 main KV|QSA|continuation" docs/core-design.md docs/tp-checkpoint-layout.md` | 60 | 2 | S294, S295 |
| 2026-11-08 | rg | `rg -n "NVFP4|MXFP8|block_fp8|group" ignition/preparation/quantization.py` | 32 | 1 | S296 |
| 2026-11-08 | websearch | `"M5 Ultra" "DGX Spark" benchmark same model prefill decode comparison` | 8 | 4 | S252, S253 |
| 2026-11-08 | webfetch | `contracollective.com/blog/dgx-spark-vs-mac-studio-m5-ultra-local-llm-2026` | 1 | 1 | S252 |
| 2026-11-08 | webfetch | `ml-explore.github.io/mlx/.../distributed` | 1 | 1 | S283 |
| 2026-11-08 | shell | `grep -n "0.4.1\|893.9\|941.0\|128 agents" docs/RESULTS.md` | 18 | 1 | S222, S243 |
| 2026-11-08 | shell | `grep -n "2,650\|2,555\|PF8\|QA8" docs/RESULTS.md` | 22 | 1 | S263 |
| 2026-11-08 | shell | `grep -n "1,377\|0.5 ms\|CB_SPLIT\|residency" docs/ARCHITECTURE.md docs/EXPERIMENTS.md` | 30 | 2 | S267, S272 |
| 2026-11-08 | shell | `grep -n "122\|212\|335\|488\|ANE" docs/MACHINES.md` | 26 | 1 | S262 |

Saturation: after the sixteen slice readers, a review pass found no new source
family outside the repository, Apple documentation, NVIDIA DGX Spark material,
and the MLX distributed material already carded; search stopped.
