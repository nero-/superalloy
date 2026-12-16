# Unified Search Log — `mac-quantization-strategy`

**Tier:** Deep (3 coordinated workstreams: `arxiv-quant`, `mac-formats`, `sidecar-arch`)  
**Date:** 2026-12-16 (Updated with Round 3 follow-ups: `DS41F-1214`, `jmni-cortex`, `CSF`)  
**Coverage:** 74 logged query rows across **10 distinct engines/APIs** (`search_web`, `openalex`, `crossref`, `arxiv_api`, `arxiv_direct`, `github_api`, `github_raw`, `huggingface_api`, `huggingface_raw`, `http_direct`, `local_repo`, `local_fs`, `local_sdk`). All canonical source IDs below (`S1`–`S94`) match `sources.jsonl`.

| Date | Engine | Workstream | Exact Query / Target | Hits | Screened | Included (Canonical IDs) |
|---|---|---|---|---:|---:|---|
| 2026-12-16 | search_web | arxiv-quant | `"Four Over Six" OR "4o6" FP4 NVFP4 MXFP4 quantization arxiv` | 7 | 3 | 1 (S12) |
| 2026-12-16 | search_web | arxiv-quant | `"MR-GPTQ" OR "GPTAQ" OR "Quartet" OR "FP-Quant" MXFP4 NVFP4 quantization arxiv 2025 2026` | 12 | 5 | 3 (S11, S16, S18) |
| 2026-12-16 | search_web | arxiv-quant | `"QServe" W4A8 progressive quantization "SpinQuant" "FlatQuant" "OSTQuant" arxiv` | 7 | 4 | 4 (S3, S4, S5, S7) |
| 2026-12-16 | search_web | arxiv-quant | `quantization "Gated DeltaNet" OR "Mamba" OR "linear attention" OR "hybrid" LLM arxiv 2024 2025 2026` | 10 | 6 | 2 (S30, S35) |
| 2026-12-16 | search_web | arxiv-quant | `"MoE" quantization "expert" mixed precision "MXFP4" OR "QMoE" OR "EAQuant" OR "MC-MoE" arxiv 2024 2025 2026` | 10 | 7 | 4 (S13, S27, S28, S29) |
| 2026-12-16 | search_web | arxiv-quant | `"Unveiling the Potential" MXFP4 OR "Overflow-Aware Scaling" OR "Macro Block Scaling" OR "MicroMix" OR "ParetoQ" arxiv` | 7 | 4 | 3 (S13, S17, S19) |
| 2026-12-16 | search_web | arxiv-quant | `"Why Gated DeltaNet Survives 4-Bit Quantization" OR "Joint KV-Cache and Recurrent-State Quantization" arxiv` | 4 | 2 | 2 (S30, S35) |
| 2026-12-16 | search_web | arxiv-quant | `"Quamba" OR "MambaQuant" OR "speculative decoding" quantization draft "QSpec" OR "lm_head" quantization sensitivity arxiv 2024 2025 2026` | 5 | 4 | 2 (S32, S33) |
| 2026-12-16 | search_web | arxiv-quant | `"QTIP" "QuIP#" "AQLM" "BitNet" "HQQ" "AWQ" "GPTQ" quantization arxiv id` | 8 | 7 | 6 (S21, S22, S23, S24, S25, S26) |
| 2026-12-16 | search_web | arxiv-quant | `"SmoothQuant" "Atom" "Microscaling Data Formats" Rouhani "MambaQuant" "Quamba2" arxiv id` | 4 | 4 | 3 (S1, S10, S32) |
| 2026-12-16 | search_web | arxiv-quant | `"QuaRot" "DuQuant" "OSTQuant" "MagR" "Atom" quantization arxiv id` | 5 | 5 | 5 (S2, S6, S7, S8, S9) |
| 2026-12-16 | search_web | arxiv-quant | `"EAQuant" "MxMoE" "MC-MoE" "QMoE" "MoQE" arxiv id` | 5 | 5 | 3 (S27, S28, S29) |
| 2026-12-16 | search_web | arxiv-quant | `"Quantization-Aware Distillation" OR "QAD" NVFP4 OR MXFP4 OR "Quest" FP4 OR "FP-Quant" arxiv 2025 2026` | 8 | 4 | 1 (S15) |
| 2026-12-16 | search_web | arxiv-quant | `"Unsloth Dynamic 2.0" OR "KL divergence" mixed-precision LLM quantization OR "lm_head" OR "router" quantization sensitivity arxiv 2025 2026` | 7 | 4 | 1 (S34) |
| 2026-12-16 | search_web | arxiv-quant | `"A KL Lens on Quantization" arxiv id` | 1 | 1 | 1 (S34) |
| 2026-12-16 | search_web | arxiv-quant | `"Minseok Shin" "Joint KV-Cache and Recurrent-State Quantization" arxiv` | 2 | 1 | 1 (S35) |
| 2026-12-16 | arxiv_api | arxiv-quant | `ti:"QServe" OR ti:"QuaRot" OR ti:"SpinQuant" OR ti:"FlatQuant" OR ti:"DuQuant" OR ti:"OSTQuant" OR ti:"MagR"` | 0 (HTTP 429) | 0 | 0 |
| 2026-12-16 | arxiv_api | arxiv-quant | `all:"MXFP4" AND all:"quantization" AND cat:cs.LG` | 0 (HTTP 429) | 0 | 0 |
| 2026-12-16 | openalex | arxiv-quant | `QServe W4A8KV4 quantization` | 6 | 6 | 1 (S3) |
| 2026-12-16 | openalex | arxiv-quant | `MXFP4 quantization LLM` | 6 | 6 | 1 (S5) |
| 2026-12-16 | openalex | arxiv-quant | `SpinQuant rotation quantization` | 6 | 6 | 2 (S4, S5) |
| 2026-12-16 | openalex | arxiv-quant | `Gated DeltaNet quantization` | 6 | 4 | 0 |
| 2026-12-16 | openalex | arxiv-quant | `Bridging the Gap Between Promise and Performance Microscaling FP4` | 5 | 5 | 1 (S20) |
| 2026-12-16 | openalex | arxiv-quant | `Unveiling the Potential of Quantization with MXFP4` | 5 | 5 | 1 (S14) |
| 2026-12-16 | openalex | arxiv-quant | `A KL Lens on Quantization` | 5 | 2 | 1 (S34) |
| 2026-12-16 | openalex | arxiv-quant | `W4A8 progressive quantization LLM 2025 2026` | 5 | 5 | 0 |
| 2026-12-16 | crossref | arxiv-quant | `SmoothQuant accurate efficient post-training quantization` | 3 | 3 | 0 |
| 2026-12-16 | crossref | arxiv-quant | `QuaRot outlier-free 4-bit inference rotated LLMs` | 3 | 3 | 1 (S2) |
| 2026-12-16 | crossref | arxiv-quant | `Microscaling Data Formats for Deep Learning` | 3 | 3 | 0 |
| 2026-12-16 | arxiv_direct | arxiv-quant | Direct full-text retrieval of 35 arXiv papers (`arxiv.org/abs/`, `arxiv.org/html/`, `arxiv.org/pdf/`) | 35 | 35 | 35 (S1–S35) |
| 2026-12-16 | local_repo | mac-formats | `read_file` on `PLAN.md`, `research/SYNC-2026-12.md`, `research/m0-m5pro-roofline.{md,json}`, `research/m1-stage0-qualification.json`, `research/metal-kernel-review/VERDICT.md`, `research/weights-formats-engines/{report.md,TEST-PLAN.md}` | 9 | 9 | 9 (S36, S37, S39, S51) |
| 2026-12-16 | local_repo | mac-formats | `find` + `git log` + `read_file` across `/Users/jg/Code/{grain,superalloy,alloys}` (`catalog.py`, `quant_math.py`, `qwen3_dense/spec.py`, `qmv4_mxfp4.metal`, `gemm_qa8.metal`, `smelt/preparation/tuning.py`) | 12 | 12 | 12 (S37, S39) |
| 2026-12-16 | local_sdk | mac-formats | `rg "metal_fp4_e2m1_format\|metal_fp8_e4m3_format\|int8_t\|int4b_format"` on macOS 27.2.1 `MetalPerformancePrimitives.framework/Headers/{MPPTensorOpsMatMul2d.h,__impl/MPPTensorOpsMatMul2dImpl.h}` | 2 | 2 | 2 (S38) |
| 2026-12-16 | search_web | mac-formats | `"Qwen4-35B-A3B" OR "Qwen3.8-Flash-Next" architecture checkpoint NVFP4 MXFP4 HuggingFace` | 13 | 13 | 0 (seed -> S46–S48) |
| 2026-12-16 | search_web | mac-formats | `"ml-explore/mlx" quantization mxfp4 nvfp4 mxfp8 affine Metal NAX 2026` | 11 | 11 | 0 (seed -> S43, S44) |
| 2026-12-16 | search_web | mac-formats | `"mlx-lm" quantize affine mxfp4 nvfp4 "mlx-community" safetensors 2026` | 11 | 11 | 0 (seed -> S45) |
| 2026-12-16 | search_web | mac-formats | `"Apple M5 Ultra" GPU cores memory bandwidth neural accelerators 2026` | 7 | 7 | 0 (seed -> S40; excl S79) |
| 2026-12-16 | search_web | mac-formats | `site:machinelearning.apple.com OR site:apple.com "M5" "Neural Accelerators" OR "M5 Ultra" GPU tensor matrix 2025 2026` | 8 | 8 | 0 (seed -> S40–S42) |
| 2026-12-16 | search_web | mac-formats | `"M5" "Neural Accelerator" "int8" OR "BF16" OR "FP8" OR "MXFP4" TFLOPS TOPS Apple10 Metal 4` | 11 | 11 | 0 (excl S80; verified via S36, S50) |
| 2026-12-16 | search_web | mac-formats | `"M5 Ultra" UltraFusion "four dies" OR "quad-die" OR "dual-die" "1.2 TB/s" memory bandwidth 2026` | 5 | 5 | 0 (excl S79; verified via S40, S42) |
| 2026-12-16 | search_web | mac-formats | `site:apple.com/newsroom "M5 Ultra" "Mac Studio" 2026` | 7 | 7 | 0 (confirmed Aug 25, 2026 launch -> S40) |
| 2026-12-16 | huggingface_api | mac-formats | `GET /api/models?search=Qwen4-35B-A3B&limit=20` + `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B+mlx/NVFP4/MXFP4` + raw `config.json`, `index.json`, `README.md` | 65 | 20 | 9 (S46, S47, S48) |
| 2026-12-16 | huggingface_api | mac-formats | `GET /api/models/{openai/gpt-oss-20b,Qwen/Qwen3-4B,Qwen/Qwen3-1.7B,Qwen/Qwen3-30B-A3B}?blobs=true` + raw `config.json` | 4 | 4 | 2 (S49) |
| 2026-12-16 | github_api | mac-formats | `GET /repos/ml-explore/{mlx,mlx-lm}/commits/main`, `pulls/{4802,5066}`, `contents/mlx_lm/quant` + raw kernel/quant source reads | 14 | 14 | 13 (S43, S44, S45; excl S78) |
| 2026-12-16 | http_direct | mac-formats | `curl -sL` on `apple.com/mac-studio/specs/`, `machinelearning.apple.com/research/{exploring-llms-mlx-m5,mlx-distributed-inference}`, Apple Newsroom M5 | 4 | 4 | 3 (S40, S41, S42) |
| 2026-12-16 | local_repo | mac-formats | `read_file` on `research/weights-formats-engines/sources/{S312,S313,S355,S361}.md` & `research/superalloy-metal-backend/sources/{S244,S258,S294}.md` | 7 | 7 | 3 (S50, S51) |
| 2026-12-16 | local_repo | sidecar-arch | `rg -n -i "(cortex\|warmind\|sidecar\|checkpointoverlay\|subspace.?steer\|steering)" /Users/jg/Code/{superalloy,alloys,grain}/` | 12 | 12 | 1 (S69) |
| 2026-12-16 | local_repo | sidecar-arch | `rg -n -i "(warmind\|cortex.?sidecar\|sidecar.?cortex)" /Users/jg/Code/` | 0 | 0 | 0 |
| 2026-12-16 | local_repo | sidecar-arch | `rg -n -i "(cortex\|warmind\|sidecar\|checkpointoverlay\|steering\|overlay)" research/_repos/hyperflare-inference/` | 26 | 26 | 0 (Nov 8 snapshot predates PRs) |
| 2026-12-16 | search_web | sidecar-arch | `"cortex" "warmind" sidecar OR LLM OR steering OR model` | 3 | 3 | 1 (S56) |
| 2026-12-16 | search_web | sidecar-arch | `"warmind" sidecar OR LLM OR AI OR inference OR adapter` | 2 | 2 | 1 (S57) |
| 2026-12-16 | search_web | sidecar-arch | `"cortex" sidecar LLM OR inference OR hyperflare OR steering` | 9 | 9 | 0 |
| 2026-12-16 | search_web | sidecar-arch | `"hyperflare-inference" OR "hyperflare-recipes" "CheckpointOverlay" OR "sidecar" OR "steering"` | 4 | 4 | 1 (S55) |
| 2026-12-16 | github_api | sidecar-arch | `GET /repos/NVIDIA/hyperflare-inference/pulls/{475,802,505,108,1123}` & `local-inference-lab/hyperflare-recipes/pulls/{108,244,348,437,468,469,470,471}` | 13 | 13 | 5 (S52–S55, S58, S70) |
| 2026-12-16 | github_api | sidecar-arch | `GET /search/issues?q=repo:local-inference-lab/hyperflare-recipes+steering+OR+sidecar+OR+cortex+OR+warmind` & `NVIDIA/hyperflare-inference` | 58 | 30 | 2 (S52–S54, S58) |
| 2026-12-16 | huggingface_api | sidecar-arch | `GET /api/models` (`search=warmind`, `steering-sidecar`, `author=jcartu`, `filter=steering-sidecar`, `filter=flare`, `search=cortex+flare`, `search=cortex+lora`) | 150+ | 50 | 3 (S56, S57, S59; excl S82) |
| 2026-12-16 | github_api | sidecar-arch | `GET /users/jcartu/repos?per_page=100` & `GET /repos/jcartu/WARMIND/git/trees/main?recursive=1` | 120+ | 25 | 1 (S57) |
| 2026-12-16 | search_web | sidecar-arch | `site:huggingface.co "Cortex" "Steering" OR "Sidecar" OR "FLARE" OR "DUO-FLARE"` | 4 | 4 | 1 (S61) |
| 2026-12-16 | search_web | sidecar-arch | `"Cortex: Consolidating Context into Parametric Memory" OR "zjunlp" "Cortex" arxiv OR huggingface` | 5 | 5 | 1 (S61) |
| 2026-12-16 | search_web | sidecar-arch | `"cortex" "WARMIND" OR "cortex" "jcartu" OR "cortex" "JMNI-Labs" OR "cortex" "grimjim" OR "cortex" "weightless"` | 3 | 3 | 0 (excl S81, S83) |
| 2026-12-16 | search_web | sidecar-arch | `"activation steering" "quantization" OR "steering vectors" "4-bit" OR "abliteration" "quantization" arxiv OR paper` | 4 | 4 | 1 (S68) |
| 2026-12-16 | openalex | sidecar-arch | `GET /works?search="activation steering" quantization` & `GET /works?search=LoRA quantization rotation Hadamard` | 20 | 20 | 3 (S63, S67, S68) |
| 2026-12-16 | crossref | sidecar-arch | `GET /works/10.18653/v1/2024.findings-emnlp.444` | 1 | 1 | 1 (S63) |
| 2026-12-16 | arxiv_direct | sidecar-arch | Direct HTML/PDF fetches (`arxiv.org/html/{2406.11717,2407.08044,2509.17428,2404.00456,2305.14314,2310.08659,2309.14717,2602.04428}` & `pdf/2610.20399.pdf`) | 9 | 9 | 9 (S2, S61–S68) |
| 2026-12-16 | search_web | sidecar-arch | `site:cortex.eco "warmind" OR "sidecar" OR "steering" OR "hyperflare"` & `"cortex" "steering sidecar" OR "cortex sidecar" "qwen4"` | 4 | 4 | 0 (saturation pass) |
| 2026-12-16 | local_fs | sidecar-arch | `find /Users/jg/Agent -maxdepth 4 -iname "*cortex*" -o -iname "*warmind*" -o -iname "*sidecar*"` (`/Users/jg/Agent/Builds/jmni-cortex/`) | 4 | 4 | 2 (S88, S89) |
| 2026-12-16 | huggingface_api | mac-formats | `GET /api/models` (`search=DeepSeek-V4.1-Flash`, `author=local-inference-lab`, `author=jcartu`, `search=1214`, `author=deepseek-ai`) | 115 | 25 | 8 (S84–S87) |
| 2026-12-16 | search_web | mac-formats | `"DeepSeek-V4.1-Flash-1214" OR "DeepSeek-V4.1-Flash" MXFP4 CSF Engram HuggingFace 2026` | 11 | 11 | 0 (seed -> S84–S87) |
| 2026-12-16 | huggingface_raw | mac-formats | Direct `curl` reads of `config.json`, `README.md`, `?blobs=true` for `deepseek-ai/DeepSeek-V4.1-Flash-{1214,1017}`, `local-inference-lab/DeepSeek-V4.1-Flash-1214-{lossless-CSF,FLARE,TrellisMX-2.35bpw-FLARE}`, `mlx-community/oQ4e-ngram-mtp`, `ddalcu/MLX-Serve-Lossless`, `jcartu/WARMIND-1214` | 8 | 8 | 8 (S84–S87) |
| 2026-12-16 | local_repo | mac-formats | `rg` on `research/_repos/hyperflare-inference/ignition/recipes/deepseek41/` and `research/mac-vs-rtx6000/R2-mac-numbers.md` | 17 | 5 | 2 (cross-check) |
| 2026-12-16 | search_web | arxiv-quant | `"CSF" "hyperflare" OR "local-inference-lab" OR "DeepSeek-V4.1-Flash" compression MXFP4` | 7 | 4 | 0 (seed -> S90–S94) |
| 2026-12-16 | github_api | arxiv-quant | `repos/local-inference-lab/{hyperflare-recipes,flashinfer}` trees + PRs `#96`, `#185`, `#441`, `#210`, `#499` | 129 | 12 | 2 (S93, S94) |
| 2026-12-16 | github_raw | arxiv-quant | Direct full-text retrieval of `docs/csf-scale-blocks.md`, `scripts/encode_csf.py`, `csrc/csf_scales.cu`, `mxfp4_csf.py`, `csf_encode.py`, `csf_inline.py`, `compact_csf_metadata_sm120.md` | 9 | 9 | 2 (S90, S91) |
| 2026-12-16 | huggingface_raw | arxiv-quant | Direct README/storage-contract retrieval for `local-inference-lab/DeepSeek-V4.1-Flash-1214-lossless-CSF`, `GLM-5.3-Flash-NVFP4-CSF-QAD`, `Qwen3.8-Flash-Next-NVFP4-MXFP8-CSF-QAD` | 5 | 4 | 2 (S85, S92) |

```
saturation: All three workstreams plus Round 3 follow-ups reached primary-source saturation on 2026-12-16:
- arxiv-quant: two consecutive gap-targeted passes added 0 new included sources after S14, S20, S31, S34, S35; CSF follow-up retrieved authoritative primary spec, encoder, CUDA kernels, PR benchmarks, and HF storage contracts directly (S85, S90–S94).
- mac-formats: direct GitHub/HuggingFace/Apple/SDK verification closed all hardware, format, MLX/GGUF, readiness, and DS41F-1214 requant pillars (S84–S87) with zero unresolved factual contradictions.
- sidecar-arch: user follow-up resolved Cortex directly to local `/Users/jg/Agent/Builds/jmni-cortex/` (S88, S89 read at full_text), superseding the initial public-web disambiguation of unrelated paper S61.
```
