# Dead ends and non-attempts

Recorded so a later session does not repeat them.

## Search dead ends

- **Local filesystem search for "hyperflare"** found only `~/Pictures/hyperflare.png`
  and no clone. The project was found by `gh search repos hyperflare`, not by a
  web search; the local SearXNG returned zero relevant links for
  `hyperflare-inference github` and was throttled on Brave/Google/DuckDuckGo.
- **Public commentary.** No independent analysis, paper, or third-party benchmark
  of hyperflare-inference was found. The report therefore rests on the repository
  itself plus Apple's Metal documentation. This is why almost every claim is
  `Supported` on one provenance, not `Established`.
- **Apple documentation as HTML.** `developer.apple.com/documentation/...` pages
  render through JavaScript and return only a title to WebFetch. The JSON data
  endpoints (`/tutorials/data/documentation/...json`) work and were used for
  `recommendedMaxWorkingSetSize` and `hasUnifiedMemory`.
- **Verifier access to Apple pages.** `verify_citations.py` receives HTTP 403
  from `developer.apple.com`, `apple.com`, and the MPP PDF, even though the same
  pages were fetched successfully in-session through WebFetch. They are recorded
  as skipped (blocked), not as absent; their cards say `agent_extracted`.
- **SearXNG throttling.** Several searches reported "brave: too many requests"
  or DuckDuckGo CAPTCHA. Queries that depended on them were re-run through
  `developer.apple.com` or dropped; none were counted as evidence.

## Tooling dead ends

- **No Xcode.** The target machine has Command Line Tools only; `xcrun metal`
  and `xcodebuild` are unavailable. Metal kernels were not compiled offline.
  The two probes compiled Swift with `swiftc` and created the compute library at
  runtime with `device.makeLibrary(source:)`.
- **No NVIDIA hardware.** The repository was not built, its CUDA tests were not
  run, and its qualification harness was not executed. Nothing in this corpus
  reproduces an NVIDIA performance number.
- **No `torch`/FlashInfer environment.** The preparation pipeline was read, not
  run. The b12x/FlashInfer numerical contracts are outside the repository and
  were not inspected.
- **No Metal 4 SDK headers.** The 4- and 8-bit float tensor formats and MX
  scaling are described in a WWDC26 session as macOS 27 features; the current
  machine runs macOS 26.6 and has no SDK to confirm the exact availability
  boundary. This is an open question, not a finding.

## Deliberate non-attempts

- **Reading all 1,086 Python files.** Sixteen slices targeted load-bearing
  modules and docs. Generated fixtures, model-specific numerical tuning, and
  vendored third-party code were excluded.
- **Rebuilding the package format.** The safetensors/protobuf schema was read
  for its contract, not reimplemented. The "port" judgment is architectural.
- **Auditing the TLA+ and Kani proofs.** The verification router and the shape
  of the checks were read; the proofs were not re-run or proved.
- **Licence analysis.** No legal review of Apache 2.0, third-party notices, or
  model-asset terms was performed.
- **Checkpoint availability.** Whether the named checkpoints and revisions are
  publicly downloadable was not checked.
