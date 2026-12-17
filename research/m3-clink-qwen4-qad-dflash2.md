## CLINK — superalloy Observatory  ·  `qwen4-35b-qad-dflash2`
> **Apple M5 Pro** `Mac17,9` (20c GPU, 64 GiB UMA) · mode `apple-silicon`
-# `Standard` · seed `42` · agg `ovl` · tool `clink v0.1.0`

**Smoke** `19/19`  ·  **Prefill** `1969 t/s`  ·  **C1** `85.3 t/s`

```text
PREFILL · cold sweep
──────────────────────────────────────────────────
Len                TTFT     tok/s  Cold  Ndl
512               743ms       788   YES   OK
rand-624          781ms       865   YES   OK
1K                848ms      1262   YES   OK
rand-1472         925ms      1633   YES   OK
chunk-1 (2047)    1.06s      1969   YES   OK
2K                1.06s      1966   YES   OK
chunk+1 (2049)    1.06s      1965   YES   OK
rand-3824         2.22s      1754   YES   OK
4K                2.32s      1788   YES   OK
8K                5.73s      1435   YES   OK
Warm temper prefix: cold=4526.8ms warm=173.8ms speedup=26.04x reused=6720 tok branch_ok=true
Deep-ctx retention: 32K/8K=--  128K/8K=--

DECODE · 4-Domain Sweep (AGG:OVL)
──────────────────────────────────────────────────
Domain      C     Agg    /Req  Stp/s  Alpha  ITLp95
Prose     C1     71.8    71.8   26.7   2.66  38.3ms
STEM      C1     78.4    78.4   27.7   2.83  37.4ms
Business  C1     85.3    85.3   27.1   3.15  38.4ms
Coding    C1     70.1    70.1   26.9   2.58  38.4ms

```
