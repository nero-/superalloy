ASSAY MULTI-RECEIPT COMPARE (baseline: m3-assay-inkling2-none.json)
==========================================================================================

>>> m3-assay-inkling2-none.json vs m3-assay-inkling2-mtp.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   89.47 %      94.74 %        +5.9%    1.06x  BETTER
Decode    Prose C1 agg                19.18 tok/s   18.71 tok/s     -2.4%    0.98x  REGRESSED
Decode    Prose C1 alpha               0.98 tok/st    0.98 tok/st     +0.0%    1.00x  ~FLAT
Decode    Prose C1 steps              19.78 st/s   19.30 st/s     -2.4%    0.98x  REGRESSED
Decode    Prose C1 TTFT p50          804.36 ms    825.40 ms       +2.6%    0.97x  REGRESSED
Decode    Prose C1 ITL p50            52.31 ms     53.60 ms       +2.5%    0.98x  REGRESSED
Decode    Prose C1 ITL p95            55.84 ms     57.44 ms       +2.9%    0.97x  REGRESSED
Decode    STEM C1 agg                 19.23 tok/s   18.74 tok/s     -2.5%    0.97x  REGRESSED
Decode    STEM C1 alpha                1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    STEM C1 steps               19.53 st/s   19.04 st/s     -2.5%    0.97x  REGRESSED
Decode    STEM C1 TTFT p50           764.50 ms    782.78 ms       +2.4%    0.98x  REGRESSED
Decode    STEM C1 ITL p50             51.95 ms     53.36 ms       +2.7%    0.97x  REGRESSED
Decode    STEM C1 ITL p95             55.52 ms     56.96 ms       +2.6%    0.97x  REGRESSED
Decode    Business C1 agg             19.20 tok/s   18.40 tok/s     -4.2%    0.96x  REGRESSED
Decode    Business C1 alpha            1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Business C1 steps           19.50 st/s    0.29 st/s    -98.5%    0.01x  REGRESSED
Decode    Business C1 TTFT p50       764.20 ms    786.70 ms       +2.9%    0.97x  REGRESSED
Decode    Business C1 ITL p50         52.21 ms     53.60 ms       +2.7%    0.97x  REGRESSED
Decode    Business C1 ITL p95         55.61 ms     57.63 ms       +3.6%    0.96x  REGRESSED
Decode    Coding C1 agg               19.17 tok/s   18.65 tok/s     -2.7%    0.97x  REGRESSED
Decode    Coding C1 alpha              1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Coding C1 steps             19.47 st/s   18.95 st/s     -2.7%    0.97x  REGRESSED
Decode    Coding C1 TTFT p50         764.15 ms    781.57 ms       +2.3%    0.98x  REGRESSED
Decode    Coding C1 ITL p50           52.26 ms     53.75 ms       +2.8%    0.97x  REGRESSED
Decode    Coding C1 ITL p95           55.60 ms     57.22 ms       +2.9%    0.97x  REGRESSED

>>> m3-assay-inkling2-none.json vs m3-assay-inkling2-dflash2.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   89.47 %      94.74 %        +5.9%    1.06x  BETTER
Decode    Prose C1 agg                19.18 tok/s   22.33 tok/s    +16.5%    1.16x  BETTER
Decode    Prose C1 alpha               0.98 tok/st    8.00 tok/st   +712.5%    8.12x  BETTER
Decode    Prose C1 steps              19.78 st/s    0.71 st/s    -96.4%    0.04x  REGRESSED
Decode    Prose C1 TTFT p50          804.36 ms    792.93 ms       -1.4%    1.01x  ~FLAT
Decode    Prose C1 ITL p50            52.31 ms     53.12 ms       +1.6%    0.98x  ~FLAT
Decode    Prose C1 ITL p95            55.84 ms     58.90 ms       +5.5%    0.95x  REGRESSED
Decode    STEM C1 agg                 19.23 tok/s   18.62 tok/s     -3.2%    0.97x  REGRESSED
Decode    STEM C1 alpha                1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    STEM C1 steps               19.53 st/s   18.91 st/s     -3.2%    0.97x  REGRESSED
Decode    STEM C1 TTFT p50           764.50 ms    790.51 ms       +3.4%    0.97x  REGRESSED
Decode    STEM C1 ITL p50             51.95 ms     53.73 ms       +3.4%    0.97x  REGRESSED
Decode    STEM C1 ITL p95             55.52 ms     57.54 ms       +3.6%    0.96x  REGRESSED
Decode    Business C1 agg             19.20 tok/s   18.50 tok/s     -3.6%    0.96x  REGRESSED
Decode    Business C1 alpha            1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Business C1 steps           19.50 st/s   18.79 st/s     -3.6%    0.96x  REGRESSED
Decode    Business C1 TTFT p50       764.20 ms    787.58 ms       +3.1%    0.97x  REGRESSED
Decode    Business C1 ITL p50         52.21 ms     54.10 ms       +3.6%    0.97x  REGRESSED
Decode    Business C1 ITL p95         55.61 ms     57.56 ms       +3.5%    0.97x  REGRESSED
Decode    Coding C1 agg               19.17 tok/s   18.50 tok/s     -3.5%    0.97x  REGRESSED
Decode    Coding C1 alpha              1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Coding C1 steps             19.47 st/s   18.79 st/s     -3.5%    0.97x  REGRESSED
Decode    Coding C1 TTFT p50         764.15 ms    793.31 ms       +3.8%    0.96x  REGRESSED
Decode    Coding C1 ITL p50           52.26 ms     53.70 ms       +2.7%    0.97x  REGRESSED
Decode    Coding C1 ITL p95           55.60 ms     57.71 ms       +3.8%    0.96x  REGRESSED
