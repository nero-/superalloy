ASSAY MULTI-RECEIPT COMPARE (baseline: m3-assay-qwen4-qad-none.json)
==========================================================================================

>>> m3-assay-qwen4-qad-none.json vs m3-assay-qwen4-qad-mtp.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   94.74 %      94.74 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                42.94 tok/s   43.02 tok/s     +0.2%    1.00x  ~FLAT
Decode    Prose C1 alpha               1.00 tok/st    3.00 tok/st   +200.0%    3.00x  BETTER
Decode    Prose C1 steps              43.62 st/s    0.68 st/s    -98.4%    0.02x  REGRESSED
Decode    Prose C1 TTFT p50          526.02 ms    528.37 ms       +0.4%    1.00x  ~FLAT
Decode    Prose C1 ITL p50            23.29 ms     23.33 ms       +0.2%    1.00x  ~FLAT
Decode    Prose C1 ITL p95            23.49 ms     23.53 ms       +0.2%    1.00x  ~FLAT
Decode    STEM C1 agg                 42.91 tok/s   42.87 tok/s     -0.1%    1.00x  ~FLAT
Decode    STEM C1 alpha                1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    STEM C1 steps               43.59 st/s   43.55 st/s     -0.1%    1.00x  ~FLAT
Decode    STEM C1 TTFT p50           526.03 ms    528.17 ms       +0.4%    1.00x  ~FLAT
Decode    STEM C1 ITL p50             23.32 ms     23.34 ms       +0.1%    1.00x  ~FLAT
Decode    STEM C1 ITL p95             23.49 ms     23.52 ms       +0.1%    1.00x  ~FLAT
Decode    Business C1 agg             42.90 tok/s   42.96 tok/s     +0.1%    1.00x  ~FLAT
Decode    Business C1 alpha            1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Business C1 steps           43.58 st/s   43.64 st/s     +0.1%    1.00x  ~FLAT
Decode    Business C1 TTFT p50       524.34 ms    526.54 ms       +0.4%    1.00x  ~FLAT
Decode    Business C1 ITL p50         23.30 ms     23.30 ms       -0.0%    1.00x  ~FLAT
Decode    Business C1 ITL p95         23.50 ms     23.49 ms       -0.1%    1.00x  ~FLAT
Decode    Coding C1 agg               43.02 tok/s   42.07 tok/s     -2.2%    0.98x  REGRESSED
Decode    Coding C1 alpha              1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Coding C1 steps             43.71 st/s    0.67 st/s    -98.5%    0.02x  REGRESSED
Decode    Coding C1 TTFT p50         524.53 ms    526.73 ms       +0.4%    1.00x  ~FLAT
Decode    Coding C1 ITL p50           23.26 ms     23.24 ms       -0.1%    1.00x  ~FLAT
Decode    Coding C1 ITL p95           23.45 ms     23.44 ms       -0.1%    1.00x  ~FLAT

>>> m3-assay-qwen4-qad-none.json vs m3-assay-qwen4-qad-dflash2.json <<<
SUITE     METRIC                        BASELINE     CANDIDATE      DELTA  SPEEDUP  STATUS
------------------------------------------------------------------------------------------
Smoke     Pass rate                   94.74 %      94.74 %        +0.0%    1.00x  ~FLAT
Decode    Prose C1 agg                42.94 tok/s   42.86 tok/s     -0.2%    1.00x  ~FLAT
Decode    Prose C1 alpha               1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Prose C1 steps              43.62 st/s   43.54 st/s     -0.2%    1.00x  ~FLAT
Decode    Prose C1 TTFT p50          526.02 ms    526.48 ms       +0.1%    1.00x  ~FLAT
Decode    Prose C1 ITL p50            23.29 ms     23.34 ms       +0.2%    1.00x  ~FLAT
Decode    Prose C1 ITL p95            23.49 ms     23.48 ms       -0.1%    1.00x  ~FLAT
Decode    STEM C1 agg                 42.91 tok/s   42.91 tok/s     +0.0%    1.00x  ~FLAT
Decode    STEM C1 alpha                1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    STEM C1 steps               43.59 st/s   43.60 st/s     +0.0%    1.00x  ~FLAT
Decode    STEM C1 TTFT p50           526.03 ms    526.95 ms       +0.2%    1.00x  ~FLAT
Decode    STEM C1 ITL p50             23.32 ms     23.33 ms       +0.1%    1.00x  ~FLAT
Decode    STEM C1 ITL p95             23.49 ms     23.51 ms       +0.1%    1.00x  ~FLAT
Decode    Business C1 agg             42.90 tok/s   43.01 tok/s     +0.3%    1.00x  ~FLAT
Decode    Business C1 alpha            1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Business C1 steps           43.58 st/s   43.69 st/s     +0.3%    1.00x  ~FLAT
Decode    Business C1 TTFT p50       524.34 ms    524.95 ms       +0.1%    1.00x  ~FLAT
Decode    Business C1 ITL p50         23.30 ms     23.26 ms       -0.2%    1.00x  ~FLAT
Decode    Business C1 ITL p95         23.50 ms     23.50 ms       -0.0%    1.00x  ~FLAT
Decode    Coding C1 agg               43.02 tok/s   42.89 tok/s     -0.3%    1.00x  ~FLAT
Decode    Coding C1 alpha              1.00 tok/st    1.00 tok/st     +0.0%    1.00x  ~FLAT
Decode    Coding C1 steps             43.71 st/s   43.57 st/s     -0.3%    1.00x  ~FLAT
Decode    Coding C1 TTFT p50         524.53 ms    525.24 ms       +0.1%    1.00x  ~FLAT
Decode    Coding C1 ITL p50           23.26 ms     23.33 ms       +0.3%    1.00x  ~FLAT
Decode    Coding C1 ITL p95           23.45 ms     23.54 ms       +0.4%    1.00x  ~FLAT
