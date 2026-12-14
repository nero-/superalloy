# superalloy

A native Metal 4 inference engine for Apple silicon reproducing `NVIDIA/hyperflare-inference`'s architecture, invariants, and optimization discipline 1:1 under a materials-engineering taxonomy.

## Three-Repository Split

- **[`nero-/superalloy`](https://github.com/nero-/superalloy)** (this repo) — Core engine: `smelt` (Python prep), `crucible` (Rust PyO3 prep bridge), `ingot` (signed 16 KiB `.safetensors` + Protobuf `PreparedContract` + `MTL4Archive`), `forge` (zero-Python Rust serving runtime), `quench` (ObjC++20 / C-ABI Metal 4 HAL), `temper` (unified-memory + `F_NOCACHE` NVMe prefix cache), `flux` (host OS primitives), `lattice` (multi-Mac TB5 RDMA/JACCL control plane), and `superalloy-cli`.
- **[`nero-/alloys`](https://github.com/nero-/alloys)** — Model recipes, reusable operator compositions, qualification drivers, and model test suites.
- **[`nero-/grain`](https://github.com/nero-/grain)** — Native MSL 4 + `MetalPerformancePrimitives` GPU kernel library and 4-artifact kernel verification harness.

## Start Here

- [PLAN.md](PLAN.md) — Architecture, 1:1 Hyperflare parity checklist, Mac-ideal quant contract, staged model ladder, and M0–M5 gates.
- [AGENTS.md](AGENTS.md) — Engineering invariants and repo rules.
- [research/SYNC-2026-12.md](research/SYNC-2026-12.md) — Reconciliation of the November research corpora with `VERDICT.md`, macOS 27.2.1 Metal 4 SDK headers, and Dec 2026 Hyperflare updates.
