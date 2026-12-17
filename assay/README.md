# Assay (`superalloy-assay`)

**Materials-science precision benchmarking, API validation, and native Apple Silicon hardware telemetry observatory for `superalloy` (`forge` + `temper` + `lattice`).**

Ported from [`original-el8/astrolabe`](https://github.com/original-el8/astrolabe) (Apache-2.0) to Apple Silicon (`macos-aarch64`) with zero Python dependencies, zero `libpython` linkage, and zero environment-variable behavior toggles.

## Quick Start

```bash
# Check host GPU/CPU load, unified memory pressure, and thermal throttling before timing
assay hygiene

# Discover running local `superalloy run` processes, mDNS gateways, SSH Macs, and `lattice` clusters
assay discover

# Launch interactive Ratatui observatory TUI
assay

# Run headless qualification suites against a `forge` endpoint
assay --url http://127.0.0.1:8000 run --suites smoke,decode,prefill --json baseline.json --markdown baseline.md

# Run speculative & quality eval suites
assay --url http://127.0.0.1:8000 run --suites speed-bench,evals,tool-eval --json candidate.json

# Side-by-side A/B/C comparison (e.g., baseline vs MTP vs DFlash2)
assay compare baseline.json mtp.json dflash2.json
```

## Architecture & Taxonomy

- **`forge`** — Serving runtime (`GET /metrics` Prometheus exposition 0.0.4, accepting `superalloy_*` and fallback `helios_*` metrics).
- **`temper`** — Unified-memory-native + NVMe prefix cache (verified cold prefill via `Δreused_tokens == 0`, warm prefix speedup & branching).
- **`lattice`** — Multi-Mac cluster control plane (`~/.config/superalloy/lattice.toml` or `--lattice-config`).
- **Native Apple Silicon Telemetry** — Live `sysctl`, `ioreg -r -d 1 -w 0 -c IOAccelerator`, `vm_stat`, `pmset -g therm`, and optional `superalloy doctor --json` probing (locally and over remote SSH macOS).

## License

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.
