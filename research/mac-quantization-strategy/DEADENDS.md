# Dead Ends, Failed Probes & Superseded Leads

Consolidated across all three research workstreams (`arxiv-quant`, `mac-formats`, `sidecar-arch`) on 2026-12-16 so future sessions do not repeat failed lookups or rely on stale assumptions.

## API & Retrieval Dead Ends

1. **`export.arxiv.org/api/query` returned HTTP 429 / timeouts on this IP (2026-12-16).**
   - *Tried:* Concept-block search queries (`ti:"QServe"...`, `all:"MXFP4"...`), single-ID lookup (`id_list=2405.04532v3`), and unredirected `curl -sG` queries.
   - *Workaround:* Switched discovery to OpenAlex (`api.openalex.org`), Crossref (`api.crossref.org`), and `search_web`; retrieved full metadata and text directly from `https://arxiv.org/abs/<id>`, `https://arxiv.org/html/<id>`, and `https://arxiv.org/pdf/<id>.pdf`; verified DataCite DOIs (`10.48550/arXiv.<id>`) via `https://doi.org/api/handles/`.
2. **Crossref metadata lookup (`api.crossref.org/works/10.48550/arXiv.*`) returns HTTP 404.**
   - *Why:* `10.48550/*` DOIs are registered with DataCite, not Crossref. Handle resolution via `doi.org/api/handles/10.48550/arXiv.<id>` succeeds (`responseCode: 1`) and resolves directly to `https://arxiv.org/abs/<id>`.
3. **Web search snippet misattributed `arXiv:2611.23388` to Minseok Shin's recurrent-state quantization paper.**
   - *Outcome:* Opening `https://arxiv.org/abs/2611.23388` directly revealed `arXiv:2611.23388v1` is **QDA: Closed-Loop LLM Quantization Design with Agents** (MIT Han Lab, evaluating `GLM-5.3-Flash` 320B and `Qwen3.6-35B-A3B`), included as `S31`. A targeted follow-up found the true ID **`arXiv:2611.38968v1`**, opened and verified as `S35`.
4. **GitHub Code Search API without auth (`api.github.com/search/code`) returned HTTP 401.**
   - *Workaround:* Fetched repository trees (`git/trees/main?recursive=1`) and raw files directly from `raw.githubusercontent.com`.
5. **`mlx_lm/quant/README.md` returned HTTP 404 at `ml-explore/mlx-lm@7c8a2a6f1a62` (`S78`).**
   - *Resolution:* Listed `mlx_lm/` via GitHub Contents API and read `mlx_lm/LEARNED_QUANTS.md` plus `mlx_lm/quant/{awq,dwq,dynamic_quant,gptq,utils}.py` directly (`S45`).
6. **`https://www.apple.com/newsroom/2026/08/` archive index returned JS-rendered listing with no static `href`.**
   - *Resolution:* Directly fetched Apple's live specification page `https://www.apple.com/mac-studio/specs/` (`S40`) and Apple Machine Learning Research's M5 Ultra article (`S42`).
7. **`arxiv.org/html/2610.20399` (Cortex) returned HTTP 404 (no HTML render published).**
   - *Resolution:* Downloaded `https://arxiv.org/pdf/2610.20399.pdf` and extracted full text with `pdftotext` (`278,173` bytes; `S61`).
8. **`search_web` query `site:github.com "cortex" "steering" "safetensors" OR "cortex" "hyperflare" OR "cortex" "warmind"` returned `no summary returned from GenerateContent`.**
   - *Workaround:* Covered directly via GitHub Issues/Repos API and HuggingFace Models API.

## Corpus, Codebase & Ecosystem Dead Ends / Superseded Leads

9. **Initial public-web search for `Cortex-Steering-Sidecar` (resolved by user follow-up to `/Users/jg/Agent/Builds/jmni-cortex/`):**
   - *Tried:* HuggingFace API (`filter=steering-sidecar`, `filter=flare`, `search=cortex+flare`, `search=cortex+lora`, `author=jcartu`), all 40+ `jcartu` GitHub repos, `local-inference-lab` repos/PRs, `r/LocalLLaMA`, and two gap-targeted web passes. Initially surfaced unrelated external academic paper `Cortex: Consolidating Context into Parametric Memory` (`arXiv:2610.20399`, `zjunlp/cortex`, `S61`) plus unrelated hits (`cortex.eco` `S81`, `cortex-ai-nova` full-weight fine-tune `S82`, `mnemo-cortex` MCP server `S83`).
   - *Resolution:* After user clarification (`"I meant cortex from ~/Agents folder. Its the same as warmind."`), `/Users/jg/Agents` did not exist (singular directory `/Users/jg/Agent`), and full-text inspection of **`/Users/jg/Agent/Builds/jmni-cortex/`** located the exact local **JMNI Cortex (`jmni-cortex`)** `orth4c` epistemic-abstention-preserving abliteration & Flare DUO runtime steering sidecar toolkit (`S88`, `S89`). `arXiv:2610.20399` (`S61`) is explicitly demoted to an unrelated external disambiguation reference and is NOT the user's Cortex.
10. **Local `research/_repos/hyperflare-inference/` clone dates from 2026-11-08.**
    - *Why it misled initially:* Predates `#475`, `#505`, `#802`, `#1123` and `hyperflare-recipes#108`–`#471`. Resolved by reading live GitHub PRs and `main` branch source files directly (`S52`–`S55`, `S58`, `S70`).
11. **Stale November 10, 2026 claim in `research/weights-formats-engines/report.md` ("no MLX kernel feeds 4- or 8-bit operands to the tensor unit").**
    - *Superseded on 2026-11-27:* `ml-explore/mlx` PR #4802 (`c91080830a`, hardened 2026-12-14 in PR #5115 `4b128c50c2`) added `qmm_t_int_nax_staged_impl` unpacking 4/6/8-bit affine weights to `threadgroup int8_t` for `16×64×32` `int8 × int8 → int32` NAX `matmul2d` (`S43`, `S44`). MLX's `fp_quantized_nax.h` (`MXFP4`/`MXFP8`/`NVFP4`) **still** dequantizes to 16-bit in threadgroup memory at `aac30e05e2ce`.
12. **Stale M0 `qmv4_mxfp4` bottleneck (`105.9 GB/s` in `research/m0-m5pro-roofline.md` & `smelt/preparation/tuning.py:78`).**
    - *Superseded in M1:* `grain@4073591` (`qmv4_mxfp4.metal`) fixed `qmv4_mxfp4` via zero-LUT IEEE-754 FP16 bit-identity decode, reaching **`274.52 GB/s` (`92.15%` UMA roofline, `91.93 tok/s`)** end-to-end on 36-layer `Qwen3-4B` (`S37`). `smelt/preparation/tuning.py:78` still holds the stale `105.9` constant and must be refreshed in Week 1.
13. **Conflating `Qwen3.8-Flash-Next` (48 layers, 512 experts) with released `Qwen/Qwen4-35B-A3B` (40 layers, 256 experts).**
    - *Resolution:* Direct fetch of `Qwen/Qwen4-35B-A3B/raw/main/config.json` (`S46`) established the exact released geometry: **40 layers (`30 GDN + 10 QSA`), 256 routed experts (`top-8 + 1 shared`), `20.625 KiB/tok` BF16 KV+selector, `34.84B` text core (`3.13B` active), `20.48B` layer-2 PLE, `56.82B` total (`113.65 GB` BF16)**.
14. **HQQ (`S75`) and Unsloth Dynamic 2.0 (`S76`) lack primary peer-reviewed or arXiv papers.**
    - *Resolution:* Excluded as Tier-5 blogs/engineering releases; KL-guided mixed-precision methodology is anchored instead in opened arXiv papers `S31` (`QDA`) and `S34` (`A KL Lens on Quantization`).
15. **Unpublished Apple10 NAX internal ALU/pipeline schematics.**
    - *Resolution:* Recorded exact measured M0.2 ceilings (`S36`) and macOS 27.2.1 SDK signatures (`S38`); labelled the microarchitectural explanation (1× FP16/BF16 + 2× INT8 matrix arrays with dequant/scale overhead on FP8/FP4) explicitly as `[I/Supported/N]`.
