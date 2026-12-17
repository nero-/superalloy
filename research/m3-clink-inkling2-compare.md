CLINK MULTI-RECEIPT COMPARE (baseline: m3-clink-inkling2-none.json)
==========================================================================================

>>> m3-clink-inkling2-none.json vs m3-clink-inkling2-mtp.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   94.74 %      94.74 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                26.40 tok/s   25.10 tok/s     -4.9%    0.95x  REGRESSED
Decode    Prose C1 alpha               1.00 tok/st    2.31 tok/st   +130.8%    2.31x  BETTER
Decode    Prose C1 steps              26.82 st/s    5.18 st/s    -80.7%    0.19x  REGRESSED
Decode    Prose C1 TTFT p50          414.20 ms    462.86 ms      +11.7%    0.89x  REGRESSED
Decode    Prose C1 ITL p50            38.13 ms     43.68 ms      +14.6%    0.87x  REGRESSED
Decode    Prose C1 ITL p95            39.32 ms     86.16 ms     +119.1%    0.46x  REGRESSED
Decode    STEM C1 agg                 26.60 tok/s   42.37 tok/s    +59.3%    1.59x  BETTER
Decode    STEM C1 alpha                0.98 tok/st    3.69 tok/st   +274.5%    3.75x  BETTER
Decode    STEM C1 steps               27.45 st/s   10.76 st/s    -60.8%    0.39x  REGRESSED
Decode    STEM C1 TTFT p50           443.67 ms    459.83 ms       +3.6%    0.96x  REGRESSED
Decode    STEM C1 ITL p50             37.57 ms     81.96 ms     +118.2%    0.46x  REGRESSED
Decode    STEM C1 ITL p95             39.25 ms     87.16 ms     +122.1%    0.45x  REGRESSED
Decode    Business C1 agg             26.87 tok/s   35.64 tok/s    +32.6%    1.33x  BETTER
Decode    Business C1 alpha            1.00 tok/st    3.50 tok/st   +250.0%    3.50x  BETTER
Decode    Business C1 steps           27.29 st/s    7.92 st/s    -71.0%    0.29x  REGRESSED
Decode    Business C1 TTFT p50       409.28 ms    498.85 ms      +21.9%    0.82x  REGRESSED
Decode    Business C1 ITL p50         37.27 ms     61.67 ms      +65.5%    0.60x  REGRESSED
Decode    Business C1 ITL p95         38.70 ms     87.28 ms     +125.5%    0.44x  REGRESSED
Decode    Coding C1 agg               26.74 tok/s   26.10 tok/s     -2.4%    0.98x  REGRESSED
Decode    Coding C1 alpha              1.00 tok/st    2.50 tok/st   +150.0%    2.50x  BETTER
Decode    Coding C1 steps             27.16 st/s    4.97 st/s    -81.7%    0.18x  REGRESSED
Decode    Coding C1 TTFT p50         406.78 ms    463.88 ms      +14.0%    0.88x  REGRESSED
Decode    Coding C1 ITL p50           37.50 ms     42.48 ms      +13.3%    0.88x  REGRESSED
Decode    Coding C1 ITL p95           38.95 ms     87.70 ms     +125.2%    0.44x  REGRESSED

>>> m3-clink-inkling2-none.json vs m3-clink-inkling2-dflash2.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   94.74 %      94.74 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                26.40 tok/s   62.79 tok/s   +137.8%    2.38x  BETTER
Decode    Prose C1 alpha               1.00 tok/st    4.43 tok/st   +342.9%    4.43x  BETTER
Decode    Prose C1 steps              26.82 st/s   13.95 st/s    -48.0%    0.52x  REGRESSED
Decode    Prose C1 TTFT p50          414.20 ms    407.45 ms       -1.6%    1.02x  ~FLAT
Decode    Prose C1 ITL p50            38.13 ms     68.86 ms      +80.6%    0.55x  REGRESSED
Decode    Prose C1 ITL p95            39.32 ms     71.24 ms      +81.2%    0.55x  REGRESSED
Decode    STEM C1 agg                 26.60 tok/s   42.70 tok/s    +60.5%    1.61x  BETTER
Decode    STEM C1 alpha                0.98 tok/st    3.11 tok/st   +215.4%    3.15x  BETTER
Decode    STEM C1 steps               27.45 st/s   12.88 st/s    -53.1%    0.47x  REGRESSED
Decode    STEM C1 TTFT p50           443.67 ms    412.42 ms       -7.0%    1.08x  BETTER
Decode    STEM C1 ITL p50             37.57 ms     68.92 ms      +83.5%    0.55x  REGRESSED
Decode    STEM C1 ITL p95             39.25 ms     72.23 ms      +84.0%    0.54x  REGRESSED
Decode    Business C1 agg             26.87 tok/s   63.62 tok/s   +136.8%    2.37x  BETTER
Decode    Business C1 alpha            1.00 tok/st    4.69 tok/st   +369.2%    4.69x  BETTER
Decode    Business C1 steps           27.29 st/s   13.13 st/s    -51.9%    0.48x  REGRESSED
Decode    Business C1 TTFT p50       409.28 ms    411.47 ms       +0.5%    0.99x  ~FLAT
Decode    Business C1 ITL p50         37.27 ms     69.71 ms      +87.1%    0.53x  REGRESSED
Decode    Business C1 ITL p95         38.70 ms     73.67 ms      +90.3%    0.53x  REGRESSED
Decode    Coding C1 agg               26.74 tok/s   44.87 tok/s    +67.8%    1.68x  BETTER
Decode    Coding C1 alpha              1.00 tok/st    4.09 tok/st   +309.1%    4.09x  BETTER
Decode    Coding C1 steps             27.16 st/s    7.83 st/s    -71.2%    0.29x  REGRESSED
Decode    Coding C1 TTFT p50         406.78 ms    410.39 ms       +0.9%    0.99x  ~FLAT
Decode    Coding C1 ITL p50           37.50 ms     39.17 ms       +4.5%    0.96x  REGRESSED
Decode    Coding C1 ITL p95           38.95 ms    100.48 ms     +158.0%    0.39x  REGRESSED
