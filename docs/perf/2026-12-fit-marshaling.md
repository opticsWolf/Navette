# Fit request and reply marshaling

The 0.12.2 release build ran on Windows with Python 3.14.6. Each cell reports
the median of seven rounds. The baseline uses the standard-library writer in
both runs, even when `orjson` is installed. The raw samples are in
[baseline_0.12.2.jsonl](../../validation/benches/fit/results/baseline_0.12.2.jsonl).

| Bands × points | `orjson` installed | `to_json` (ms) | `json.dumps` (ms) | `evaluate` (ms) | `fit` (ms) | Reply `json.loads` (ms) | Reply text (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 × 2001 | No | 21.60 | 15.32 | 62.11 | 69.12 | 16.89 | 1,127,528 |
| 16 × 2001 | Yes | 21.12 | 14.80 | 60.64 | 67.27 | 16.72 | 1,127,528 |
| 1 × 2001 | No | 1.33 | 0.93 | 5.84 | 9.11 | 1.21 | 71,570 |
| 1 × 2001 | Yes | 1.33 | 0.92 | 5.19 | 8.43 | 1.01 | 71,570 |
| 16 × 51 | No | 0.68 | 0.44 | 2.87 | 3.34 | 0.46 | 32,148 |
| 16 × 51 | Yes | 0.59 | 0.35 | 2.30 | 2.90 | 0.46 | 32,148 |
