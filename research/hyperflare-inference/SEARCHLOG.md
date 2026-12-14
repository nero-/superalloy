# Search log — hyperflare-inference

Date 2026-11-08. Repository pinned at `d2b5c5f3de72265d144afd8c94240e114eb5e40d`.
This is code archaeology: "query" means a repository search or an external
lookup that changed what was included. Every row was actually run in this
session. Hits are approximate (`rg` match counts or returned links); screened
means files/pages opened; included means the source cards that survived.

| date | engine | exact query | hits | screened | included |
|---|---|---|---|---|---|
| 2026-11-08 | gh | `gh search repos hyperflare --limit 20` | 3 | 1 | repo `NVIDIA/hyperflare-inference` |
| 2026-11-08 | find | `find /Users/jg -iname "*hyperflare*"` | 1 | 1 | local image only; repo not present |
| 2026-11-08 | websearch | `hyperflare-inference github` | 0 | 0 | none (SearXNG engines throttled) |
| 2026-11-08 | websearch | `"hyperflare" inference engine LLM` | 1 | 0 | none (irrelevant) |
| 2026-11-08 | git | `git clone --depth 1 https://github.com/NVIDIA/hyperflare-inference.git` | 1 | 1 | repository root |
| 2026-11-08 | git | `git rev-parse HEAD` / `git log -1` | 1 | 1 | commit pin d2b5c5f |
| 2026-11-08 | shell | `find . -name "*.rs" \| xargs wc -l` | 420 files | 6 crates | `flare`, `helios`, `heliopause`, `selene`, `selene-manager`, `eos` |
| 2026-11-08 | shell | `find . -name "*.py" \| xargs wc -l` | 1086 files | 3 dirs | `ignition`, `tests`, `qualify` |
| 2026-11-08 | shell | `ls docs; grep '^## ' docs/*.md` | 62 docs | 12 docs | core-design, runtime-package-design, package-format-design, prefix-cache-offload, scheduling-theory, scheduling-utility, scheduling-runtime-design, scheduling-oracle, mtp-design, orbit, multi-host, api |
| 2026-11-08 | rg | `rg -n "^## " AGENTS.md docs/core-design.md docs/runtime-package-design.md` | 34 | 3 | AGENTS, core-design, runtime-package-design |
| 2026-11-08 | shell | `du -sh */` | 16 | 8 | component size map |
| 2026-11-08 | shell | `ls helios/src/{cache,execution,scheduler,model,engram,offload,runtime_package,package,replay,server,frontend,output}` | 120 | 12 | runtime module map |
| 2026-11-08 | shell | `ls ignition/{components,preparation,direct,reference,cli,recipes}` | 140 | 6 | preparation module map |
| 2026-11-08 | shell | `for d in selene selene-manager eos heliopause flare; cat $d/README.md` | 3 | 3 | selene-manager, heliopause, flare READMEs |
| 2026-11-08 | shell | `sed -n '1,140p' docs/core-design.md` | 1 | 1 | core-design §Why, §Architecture |
| 2026-11-08 | shell | `sed -n '348,470p;945,1120p' docs/core-design.md` | 2 | 2 | execution contract, graph interface |
| 2026-11-08 | shell | `sed -n '1,140p' docs/scheduling-theory.md` | 1 | 1 | scheduling objective |
| 2026-11-08 | shell | `sed -n '1,120p' docs/runtime-package-design.md` | 1 | 1 | preparation boundary, VMM arena |
| 2026-11-08 | shell | `system_profiler SPHardwareDataType; sw_vers` | 1 | 1 | M5 Pro, 20-core GPU, 64 GB, macOS 26.6 |
| 2026-11-08 | shell | `system_profiler SPDisplaysDataType` | 1 | 1 | Metal 4 support on M5 Pro |
| 2026-11-08 | shell | `xcrun -sdk macosx metal --version; xcodebuild -version` | 0 | 0 | no Metal toolchain: CLT only, Xcode absent |
| 2026-11-08 | websearch | `Apple Metal 4 MTLTensor machine learning framework 2026` | 8 | 6 | S97, S98, S99, S100, S102 |
| 2026-11-08 | webfetch | `developer.apple.com/wwdc26/guides/metal/` | 1 | 1 | S97 |
| 2026-11-08 | webfetch | `developer.apple.com/videos/play/wwdc2026/330/` | 1 | 1 | S98 |
| 2026-11-08 | webfetch | `developer.apple.com/videos/play/wwdc2025/262/` | 1 | 1 | S99 |
| 2026-11-08 | webfetch | `blakecrosley.com/blog/metal-4-essentials` | 1 | 1 | S102 |
| 2026-11-08 | curl | `curl -sL developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf` | 1 | 1 | S100 (13 pages, pdftotext) |
| 2026-11-08 | webfetch | `apple.com/macbook-pro/specs/` | 1 | 1 | S101 (M5 Pro 307 GB/s, 64 GB) |
| 2026-11-08 | websearch | `M5 Pro memory bandwidth GB/s specifications unified memory` | 8 | 4 | S101 cross-check (support.apple.com, notebookcheck) |
| 2026-11-08 | rg | `rg -n "graph\|capture\|replay" docs/direct-execution.md docs/runtime-package-design.md` | 96 | 2 | graph/replay slice |
| 2026-11-08 | rg | `rg -n "page\|checkpoint\|recurrent\|restore" docs/prefix-cache-offload.md` | 210 | 1 | cache/state slice |
| 2026-11-08 | rg | `rg -n "PreparedContract\|value source\|storage view\|capacit" AGENTS.md docs/core-design.md` | 74 | 2 | contract slice |
| 2026-11-08 | rg | `rg -n "cuda\|nvcc\|nccl\|flashinfer\|b12x\|rdma\|rocm" --glob Cargo.toml --glob pyproject.toml` | 58 | 10 | portability inventory (A16) |
| 2026-11-08 | rg | `rg -n "engram\|recurrent\|ssm\|mamba" helios ignition docs` | 143 | 4 | state slice (A10) |
| 2026-11-08 | rg | `rg -n "selene.v2\|record\|fence\|pool" selene-manager/PROTOCOL.md` | 88 | 1 | Selene sharing slice (A09) |
| 2026-11-08 | rg | `rg -n "page_size\|64\|checkpoint" docs/prefix-cache-offload.md helios/src/cache.rs` | 61 | 2 | page geometry |
| 2026-11-08 | shell | `sed -n '1,160p' docs/mtp-design.md` | 1 | 1 | speculative state transaction |
| 2026-11-08 | shell | `sed -n '1,120p' docs/model-preparation.md` | 1 | 1 | preparation stages |
| 2026-11-08 | shell | `sed -n '1,100p' docs/package-format-design.md` | 1 | 1 | package canonical forms |
| 2026-11-08 | shell | `sed -n '1,100p' docs/orbit.md` | 1 | 1 | control plane |
| 2026-11-08 | shell | `ls tests qualify verification benchmarks scripts` | 5 | 5 | test/qualification surface |
| 2026-11-08 | shell | `grep -rn "sm_120\|sm120\|SM121" docs README.md AGENTS.md` | 22 | 2 | target hardware |
| 2026-11-08 | shell | `grep -n "Hardware\|Operators" AGENTS.md` | 2 | 1 | hardware scope |

Saturation: after the 16 slice readers, two consecutive review passes added no
new included source outside the Metal baseline, so repository search stopped.
