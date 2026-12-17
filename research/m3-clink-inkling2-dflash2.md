## CLINK — superalloy Observatory  ·  `inkling2-mini-dflash2`
> **Apple M5 Pro** `Mac17,9` (20c GPU, 64 GiB UMA) · mode `apple-silicon`
-# `Standard` · seed `42` · agg `ovl` · tool `clink v0.1.0`

**Smoke** `18/19`  ·  **Prefill** `1058 t/s`  ·  **C1** `57.2 t/s`

```text
PREFILL · cold sweep
──────────────────────────────────────────────────
Len                TTFT     tok/s  Cold  Ndl
512               930ms       576   YES   OK
rand-624          968ms       657   YES   OK
1K                1.22s       859   YES   OK
rand-1472         1.48s      1006   YES   OK
chunk-1 (2047)    2.06s      1005   YES   OK
2K                1.96s      1057   YES   OK
chunk+1 (2049)    1.95s      1058   YES   OK
rand-3824         3.65s      1051   YES    -
4K                4.09s      1006   YES    -
8K                8.86s       926   YES    -
Warm temper prefix: cold=5810.5ms warm=5859.4ms speedup=0.99x reused=0 tok branch_ok=true
Deep-ctx retention: 32K/8K=--  128K/8K=--

DECODE · 4-Domain Sweep (AGG:OVL)
──────────────────────────────────────────────────
Domain      C     Agg    /Req  Stp/s  Alpha  ITLp95
Prose     C1     51.8    51.8   13.6   3.78  80.0ms
STEM      C1     57.2    57.2   14.6   3.92  75.0ms
Business  C1     49.8    49.8   14.1   3.54  81.2ms
Coding    C1     44.3    44.3   13.9   3.19  79.0ms

```
