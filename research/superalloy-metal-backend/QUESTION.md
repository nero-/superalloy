# What backend and kernel design makes superalloy fast on an M5 Ultra 256 GB, and still work on any Mac?

**Question.** Given a primary target of a Mac Studio M5 Ultra with 256 GB and tensor
parallelism, plus a requirement to run on any Apple Silicon Mac, what should
superalloy copy from hyperflare-inference's DGX-Spark-serving backend and from
inferd's native Metal engine for (a) prefill compute, (b) decode bandwidth,
(c) multi-agent concurrency, (d) KV/prefix/hybrid state, (e) tensor parallelism,
and (f) per-chip fallback?

**Decision it informs.** The backend and kernel roadmap for superalloy: which
kernels to write first, how to encode and schedule them, how to budget memory,
which parallelism to use, and which Macs to support at each milestone.

**Scope.**

- `Incept5-AI/inferd` at commit `205b90adeb6228f261d604d8f8556ef056bd259a`
  (2026-11-08), cloned read-only at `research/_repos/inferd`. A C++/Objective-C++
  and Metal engine for Apple Silicon with continuous batching, paged KV,
  prefix cache, SSD tier, DFlash2 speculation, and measured M5 Ultra results.
- `NVIDIA/hyperflare-inference` at commit
  `d2b5c5f3de72265d144afd8c94240e114eb5e40d`, already read in
  `research/hyperflare-inference/`. This pass adds the backend/kernel
  performance seam: Spark hardware, b12x/FlashInfer, NVFP4, graph capture, MTP,
  scheduling, and what makes DGX Spark fast.
- Apple: Mac Studio M5 Ultra specifications, Metal 4/Metal Performance
  Primitives, MLX/MLX distributed, RDMA over Thunderbolt, Neural Engine.
- NVIDIA: DGX Spark / GB10 specifications and independent LLM benchmarks.
- Include only mechanisms that change prefill, decode, concurrency, memory, or
  multi-Mac scaling.

**Exclusion criteria.** (1) Model-quality or benchmark-leaderboard claims
without a methodology. (2) Licensing beyond a note on reuse. (3) CUDA kernel
micro-optimisation with no portable lesson. (4) Non-Apple hardware except the
DGX Spark comparison. (5) Speculation about unannounced hardware.

**Tier.** deep. Two repositories, one prior corpus, and vendor documentation;
sixteen readers cover one seam each, then synthesis and an adversarial pass.

**What finding would change the answer.** If Metal prefill cannot exceed a few
hundred tokens/s on the target model even with int8/TensorOps/Neural Engine,
then a Mac Studio cannot replace a DGX Spark for prefill-heavy agent fleets and
superalloy should optimize for decode/concurrency and offload prefill. If
Thunderbolt tensor parallelism cannot beat a single 256 GB node on real
all-reduce traffic, then multi-Mac TP is a scaling story only for models that
do not fit one node. If inferd's concurrency gains depend on its specific
27B hybrid model and do not generalize, the scheduler copy is less valuable.

**Adaptation of the research skill.** Repository sources are files pinned to a
commit; web sources are pages opened in this session. Source IDs are `S201` to
`S296`; claims use `P01` to `P16`. Tiers: 1 = source code or normative vendor
specification; 2 = design doc or vendor session; 3 = secondary benchmark or
blog. Cohort is `inferd@205b90a`, `hyperflare-repo@d2b5c5f`,
`apple-m5-ultra-2026`, `nvidia-dgx-spark`, `mlx-distributed-2026`, or
`metal-secondary-2026`.
