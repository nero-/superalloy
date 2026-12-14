# Test plan for this Mac (M5 Pro, 20-core GPU, 64 GB, macOS 26.6)

Written 2026-11-10. Superalloy has no engine yet, so this phase measures
*existing* engines to fix the envelope and the reference numbers. Everything
here runs on this machine as-is except the kernel microbenchmark, which needs
Xcode (currently only Command Line Tools are installed).

## Machine facts

- MacBook Pro Mac17,9, Apple M5 Pro, 18 CPU cores, 20-core GPU, 64 GB.
- Metal working set: 55,662,788,608 bytes (about 51.8 GiB), measured in phase 1.
- macOS 26.6.2. No Xcode; `xcrun metal` unavailable. 525 GB free disk.
- Python 3.14.8, no MLX installed. Use a 3.12 venv; MLX and oMLX target 3.11–3.13.

## Model choice

| Role | Model | Size | Why |
|---|---|---|---|
| Primary benchmark | `mlx-community/Qwen3.8-27B-4bit` + `incoai/Qwen3.8-27B-DFlash2` | ~15 GB + ~3 GB | The model every published number in phases 2–3 uses, so 1,900 tok/s cold prefill, 2,650 with QA8, 191 decode and 894 at 64 agents are directly comparable |
| Smoke / bring-up | `mlx-community/Qwen3.5-9B-4bit` (or any 4–9B dense GQA) | ~5–6 GB | Fast iteration, small download, exercises the same code path; use it for the first correctness gate |
| MoE / concurrency | `mlx-community/Qwen3.6-35B-A3B-4bit` | ~18–20 GB | Best measured speed per GiB on 64 GB Macs; exercises routed experts |
| Do not use on this Mac | Qwen3.8-Flash-Next 4-bit | ~104 GB | Exceeds the working set; it is a 256 GB-only model |

Revisions inferd's docs pin: 27B at `10c35caa`, drafter at `015e7956`. Confirm
they still resolve before downloading; if not, take the current revision and
record it.

## Engines, and what each is for

1. **inferd 0.4.1, macOS 26 arm64 build** — the measurement oracle and the
   number to beat. Binary release, no Xcode. Do not use the macOS 27 build.
2. **mlx-lm** — the correctness reference. Compare top-1 and cosine of logits
   for any superalloy output, exactly as inferd's `ref_logits.py` does.
3. **llama.cpp (GGUF Q4_K_M)** — a second independent baseline, to tell whether
   a number is engine-specific or platform-specific.

## Commands

```sh
# 1. inferd, macOS 26 build
cd ~/Downloads
gh release download v0.4.1 -R Incept5-AI/inferd \
  -p 'inferd-0.4.1-macos26-arm64.tar.gz*'
shasum -a 256 -c inferd-0.4.1-macos26-arm64.tar.gz.sha256
tar xzf inferd-0.4.1-macos26-arm64.tar.gz && cd inferd-0.4.1
./install.sh --model 27b          # ~17 GB into ~/models
./run.sh start --model 27b        # sizes itself from 64 GB
./run.sh status 8300

# 2. MLX reference
python3.12 -m venv ~/.venvs/mlx && ~/.venvs/mlx/bin/pip install -U mlx-lm
~/.venvs/mlx/bin/python -m mlx_lm.generate \
  --model mlx-community/Qwen3.8-27B-4bit \
  --prompt 'def add(a, b):' --max-tokens 64

# 3. llama.cpp
brew install llama.cpp
llama-server -m ~/models/qwen3.8-27b-q4_k_m.gguf -c 8192 -np 4
```

Sizing on 64 GB: inferd's own row is `16 1024 24 30 147456` with an SSD tier
(16 agents, 1,024 step tokens, 24 GiB KV, 30 snapshots, 147k context). Start at
8k contexts and 8 agents, then raise.

## What to record, and against what

- Prefill and decode separately, at 2k/8k/32k prompts, one stream, greedy,
  nonce at the start of every prompt so no cache hits.
- Agents at 1/4/8/16 on 8k and 16k contexts: aggregate tok/s, per-stream tok/s,
  worst TTFT, last-agent-done wall time.
- On this chip phase-2 says to expect roughly 450–475 tok/s prefill GPU-only,
  823–837 with PF8 at 8k, and 292 GB/s effective decode bandwidth. If measured
  numbers land far below that, the harness is wrong, not the hardware.

## The one thing that needs Xcode

The format A/B (affine vs GGUF-block packing, one 4-bit tensor, M = 1/8/64/512/
2048) is a Metal microbenchmark and cannot run until Xcode and the Metal
toolchain are installed:

```sh
xcodebuild -downloadComponent MetalToolchain   # ~690 MB, needs Xcode first
```

Install Xcode before the first superalloy kernel, not before the baselines.
