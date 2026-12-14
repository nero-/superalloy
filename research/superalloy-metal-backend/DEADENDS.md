# Dead ends and non-attempts — phase 2

## Search dead ends

- **A controlled DGX Spark versus M5 Ultra benchmark does not exist in the
  sources found.** The only head-to-head is two Sparks on vLLM TP=2 against one
  Mac on llama.cpp/MLX, with cold-start wall-clock and an extrapolated 128k
  result. Queries that looked for a same-model, same-engine comparison returned
  SEO comparisons or restatements of that one run.
- **No independent replication of inferd's M5 Ultra numbers.** The project is
  days old and its benchmarks are author-run. Searches found no third-party
  review of inferd on a 256 GB Studio.
- **No M5 Ultra Neural Engine measurement.** Inferd never measured it; the only
  number is Splash's 3.8% calibration. Any claim about the ANE on the Ultra is
  inference.
- **No dense FP4, FP8, or FP16 peak for GB10.** NVIDIA publishes only 1 PFLOP
  NVFP4 sparse. The ~500 TFLOPS dense figure is a halving inference, not a
  vendor number.
- **No JACCL bandwidth or latency measurement on M5 Ultra.** Apple publishes
  end-to-end times; the per-collective cost is derived from them.
- **No multi-node tensor-parallel measurement with inferd's kernels.** MLX's
  runtime is the only measured stack, and it is batch 1.

## Tooling dead ends

- **No M5 Ultra hardware.** The target machine is a Mac Studio 256 GB; this
  session runs on an M5 Pro 64 GB. Target numbers are inferd's and reviewers',
  not measured here.
- **No NVIDIA hardware.** No DGX Spark was available; Spark numbers are vendor
  and independent published benchmarks, not reproduced.
- **No Xcode or Metal toolchain.** The host has Command Line Tools only, so no
  Metal kernel was compiled or benchmarked for this report.
- **No inferd build or run.** The repository was read-only; its binaries,
  model checkpoints, and release gate were not executed.
- **No multi-Mac cluster.** No Thunderbolt RDMA, `rdma_ctl`, JACCL, or MLX
  distributed run was attempted.
- **NVIDIA product page fetch failed.** The main DGX Spark product page closed
  the socket; the hardware guide and whitepaper were used instead.
- **Apple documentation is JavaScript-rendered.** HTML pages return only a
  title to WebFetch; the JSON data endpoints were used for
  `recommendedMaxWorkingSetSize` and `hasUnifiedMemory`.
- **One privacy/analysis page returned HTTP 403.** The Apple-cluster summary on
  windowsforum was not readable; the underlying Apple research page was used.

## Deliberate non-attempts

- **Building a prototype.** The report is a porting dossier; no superalloy code
  was written, so every kernel and scheduler recommendation is an inference.
- **Running inferd's 64/128-agent sweeps.** They require the 27B checkpoint, a
  drafter, and a 256 GB Studio; none was available.
- **Reproducing the 5-node M3 Ultra cluster.** Its kernel panics and command
  buffer timeouts are reported by one author and were not investigated.
- **Legal review.** MLX MIT, inferd Apache 2.0, hyperflare Apache 2.0, and the
  private ANE API were noted, not reviewed.
- **Model quality.** No benchmark of answer quality, coding, or tool use was
  run; the report's performance numbers are throughput and latency only.
