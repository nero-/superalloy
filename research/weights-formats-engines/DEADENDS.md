# Dead ends and non-attempts — phase 3

## Search dead ends

- **No controlled multi-engine Mac benchmark exists.** The four provenances found
  are a community archive that disclaims hardware attestation, one engine
  author's lab notebooks, one academic nine-engine study, and a single-model
  contest controlled by the vendor. Queries for a neutral head-to-head returned
  SEO comparisons and restatements.
- **No measured fp4/fp8 tensor rate on M5.** Apple publishes formats and no
  throughput; no engine in this corpus reports an end-to-end fp4 matmul.
- **No A/B of two weight packings in one engine.** The compatibility claim is
  settled; the performance claim is not, and nothing found tests it.
- **GPTQ internals.** vLLM documents `g_idx` and `desc_act`; vllm-metal refuses
  GPTQ outright; no carded loader implements it, so the intake rule stays the
  least certain line in the decision table.
- **Conversion cost.** No source states seconds or GB/s for a load-time repack,
  including TensorFold, which performs one.
- **mlx-lm is not cloned.** A reader downloaded `convert.py` and `utils.py` into
  `_scratch/` and carded them with line numbers; the repository itself was not
  pinned in `_repos`.

## Tooling dead ends

- **No engine was built or run.** Every number here is second-hand, attributed to
  the source that reported it.
- **No M5 Ultra hardware.** The session runs on an M5 Pro 64 GB, so the Ultra
  figures are inferd's, Splash's and TensorFold's own.
- **No checkpoints downloaded.** No AWQ, GPTQ, GGUF or NVFP4 file was opened, so
  the packing claims rest on code and documentation, not on bytes.
- **TensorFold slice crash.** The first reader stopped with an incomplete tool
  call after three cards; the retry completed the slice from documentation and
  kernel sources. No timing was reproduced.
- **Q16 reader stopped at claims.** The lead composed a fragment from the claim
  ledger; the reader's own version then landed and replaced it. The cards, not
  the prose, are the evidence.

## Deliberate non-attempts

- **Reading every engine in full.** Each slice targeted the format contract, the
  loader, the batching path and the prefill kernel, not the UI, media generation
  or model zoo.
- **Reproducing engine benchmarks.** Impossible without the target hardware and
  the named checkpoints.
- **Reimplementing a converter.** The report specifies what a prepare step must
  validate; it does not claim a tested implementation.
- **Legal review.** Licenses were noted, not analysed for compatibility.
- **Model quality evaluation.** KL and task scores are quoted from inferd; none
  was run here.
