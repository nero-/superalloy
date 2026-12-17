CLINK MULTI-RECEIPT COMPARE (baseline: m3-clink-qwen4-qad-none.json)
==========================================================================================

>>> m3-clink-qwen4-qad-none.json vs m3-clink-qwen4-qad-mtp.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                  100.00 %     100.00 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                60.76 tok/s   64.24 tok/s     +5.7%    1.06x  BETTER
Decode    Prose C1 alpha               1.00 tok/st    2.56 tok/st   +155.6%    2.56x  BETTER
Decode    Prose C1 steps              61.72 st/s    9.18 st/s    -85.1%    0.15x  REGRESSED
Decode    Prose C1 TTFT p50          363.22 ms    356.52 ms       -1.8%    1.02x  ~FLAT
Decode    Prose C1 ITL p50            16.42 ms     16.75 ms       +2.0%    0.98x  ~FLAT
Decode    Prose C1 ITL p95            16.85 ms     34.99 ms     +107.6%    0.48x  REGRESSED
Decode    STEM C1 agg                 59.13 tok/s   66.88 tok/s    +13.1%    1.13x  BETTER
Decode    STEM C1 alpha                1.00 tok/st    2.88 tok/st   +187.5%    2.88x  BETTER
Decode    STEM C1 steps               60.07 st/s    8.49 st/s    -85.9%    0.14x  REGRESSED
Decode    STEM C1 TTFT p50           363.59 ms    356.28 ms       -2.0%    1.02x  BETTER
Decode    STEM C1 ITL p50             16.87 ms     16.66 ms       -1.2%    1.01x  ~FLAT
Decode    STEM C1 ITL p95             17.65 ms     34.94 ms      +98.0%    0.51x  REGRESSED
Decode    Business C1 agg             60.27 tok/s   79.39 tok/s    +31.7%    1.32x  BETTER
Decode    Business C1 alpha            1.00 tok/st    3.13 tok/st   +213.3%    3.13x  BETTER
Decode    Business C1 steps           61.22 st/s   18.90 st/s    -69.1%    0.31x  REGRESSED
Decode    Business C1 TTFT p50       363.69 ms    358.22 ms       -1.5%    1.02x  ~FLAT
Decode    Business C1 ITL p50         16.41 ms     17.63 ms       +7.4%    0.93x  REGRESSED
Decode    Business C1 ITL p95         17.80 ms     36.15 ms     +103.0%    0.49x  REGRESSED
Decode    Coding C1 agg               60.52 tok/s   63.24 tok/s     +4.5%    1.04x  BETTER
Decode    Coding C1 alpha              1.00 tok/st    2.36 tok/st   +136.4%    2.36x  BETTER
Decode    Coding C1 steps             61.48 st/s   11.04 st/s    -82.0%    0.18x  REGRESSED
Decode    Coding C1 TTFT p50         363.48 ms    357.53 ms       -1.6%    1.02x  ~FLAT
Decode    Coding C1 ITL p50           16.33 ms     16.88 ms       +3.4%    0.97x  REGRESSED
Decode    Coding C1 ITL p95           17.17 ms     35.02 ms     +103.9%    0.49x  REGRESSED

>>> m3-clink-qwen4-qad-none.json vs m3-clink-qwen4-qad-dflash2.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                  100.00 %     100.00 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                60.76 tok/s  134.17 tok/s   +120.8%    2.21x  BETTER
Decode    Prose C1 alpha               1.00 tok/st    5.70 tok/st   +470.0%    5.70x  BETTER
Decode    Prose C1 steps              61.72 st/s   21.30 st/s    -65.5%    0.35x  REGRESSED
Decode    Prose C1 TTFT p50          363.22 ms    357.85 ms       -1.5%    1.02x  ~FLAT
Decode    Prose C1 ITL p50            16.42 ms     35.85 ms     +118.4%    0.46x  REGRESSED
Decode    Prose C1 ITL p95            16.85 ms     37.70 ms     +123.7%    0.45x  REGRESSED
Decode    STEM C1 agg                 59.13 tok/s  159.86 tok/s   +170.4%    2.70x  BETTER
Decode    STEM C1 alpha                1.00 tok/st    6.10 tok/st   +510.0%    6.10x  BETTER
Decode    STEM C1 steps               60.07 st/s   25.38 st/s    -57.8%    0.42x  REGRESSED
Decode    STEM C1 TTFT p50           363.59 ms    352.68 ms       -3.0%    1.03x  BETTER
Decode    STEM C1 ITL p50             16.87 ms     35.99 ms     +113.3%    0.47x  REGRESSED
Decode    STEM C1 ITL p95             17.65 ms     36.80 ms     +108.6%    0.48x  REGRESSED
Decode    Business C1 agg             60.27 tok/s  131.06 tok/s   +117.5%    2.17x  BETTER
Decode    Business C1 alpha            1.00 tok/st    5.70 tok/st   +470.0%    5.70x  BETTER
Decode    Business C1 steps           61.22 st/s   20.80 st/s    -66.0%    0.34x  REGRESSED
Decode    Business C1 TTFT p50       363.69 ms    373.50 ms       +2.7%    0.97x  REGRESSED
Decode    Business C1 ITL p50         16.41 ms     36.02 ms     +119.5%    0.46x  REGRESSED
Decode    Business C1 ITL p95         17.80 ms     39.57 ms     +122.3%    0.45x  REGRESSED
Decode    Coding C1 agg               60.52 tok/s  120.55 tok/s    +99.2%    1.99x  BETTER
Decode    Coding C1 alpha              1.00 tok/st    4.69 tok/st   +369.2%    4.69x  BETTER
Decode    Coding C1 steps             61.48 st/s   24.87 st/s    -59.5%    0.40x  REGRESSED
Decode    Coding C1 TTFT p50         363.48 ms    374.69 ms       +3.1%    0.97x  REGRESSED
Decode    Coding C1 ITL p50           16.33 ms     36.46 ms     +123.3%    0.45x  REGRESSED
Decode    Coding C1 ITL p95           17.17 ms     39.75 ms     +131.5%    0.43x  REGRESSED
