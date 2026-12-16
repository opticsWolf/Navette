# Fit request and reply marshaling

Both release builds ran on Windows with Python 3.14.6. Each timing is the
median of seven rounds. The benchmark limits each fit to four solver
iterations and times `json.dumps` on a prebuilt document.

## 0.12.2 baseline

The baseline uses the standard-library writer in both runs, even when
`orjson` is installed. The raw samples are in
[baseline_0.12.2.jsonl](../../validation/benches/fit/results/baseline_0.12.2.jsonl).

| Bands × points | `orjson` installed | `to_json` (ms) | `json.dumps` (ms) | `evaluate` (ms) | `fit` (ms) | Reply `json.loads` (ms) | Reply text (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 × 2001 | No | 21.60 | 15.32 | 62.11 | 69.12 | 16.89 | 1,127,528 |
| 16 × 2001 | Yes | 21.12 | 14.80 | 60.64 | 67.27 | 16.72 | 1,127,528 |
| 1 × 2001 | No | 1.33 | 0.93 | 5.84 | 9.11 | 1.21 | 71,570 |
| 1 × 2001 | Yes | 1.33 | 0.92 | 5.19 | 8.43 | 1.01 | 71,570 |
| 16 × 51 | No | 0.68 | 0.44 | 2.87 | 3.34 | 0.46 | 32,148 |
| 16 × 51 | Yes | 0.59 | 0.35 | 2.30 | 2.90 | 0.46 | 32,148 |

## 0.12.3 release build

`fit()` and `evaluate()` use the private array path in both runs.
`problem.to_json()` can use `orjson` when installed. If its output contains
`null`, the writer falls back to preserve rejection of non-finite optional
settings. The raw samples are in
[0.12.3.jsonl](../../validation/benches/fit/results/0.12.3.jsonl).

| Bands × points | `orjson` installed | `to_json` (ms) | `json.dumps` (ms) | `evaluate` (ms) | `fit` (ms) | Reply `json.loads` (ms) | Reply text (bytes) |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 × 2001 | No | 16.80 | 14.99 | 10.60 | 16.99 | 0.040 | 3,419 |
| 16 × 2001 | Yes | 4.09 | 14.72 | 10.88 | 17.36 | 0.043 | 3,419 |
| 1 × 2001 | No | 1.07 | 1.06 | 2.30 | 4.97 | 0.013 | 682 |
| 1 × 2001 | Yes | 0.24 | 0.98 | 2.25 | 5.50 | 0.014 | 682 |
| 16 × 51 | No | 0.45 | 0.36 | 0.99 | 1.67 | 0.038 | 3,383 |
| 16 × 51 | Yes | 0.15 | 0.36 | 1.05 | 1.65 | 0.040 | 3,383 |

For 16 bands sharing 2,001 wavelengths, evaluation took 51.51 ms less
without `orjson` and fitting took 52.13 ms less.
The optional writer made `to_json()` 5.17× as fast as the baseline with
`orjson` installed. The evaluation reply has 3,419 bytes of JSON plus
512,256 bytes of NumPy values and retained indices.

## Result verification

Both 0.12.3 runs matched the complete local 0.12.2 `evaluate()` and `fit()`
reports bit-for-bit on the 16-band case. The comparison included parameters,
χ², covariance, correlation, every curve array, and report metadata.
The direct JSON and array doors also matched across the regression cases.
The Windows needle digest and the `bench_eval` fingerprint
`62003.29065983721 / e2db154d6946ee40` passed with the existing pins.
The 17-case simulate/refine matrix matched the baseline's merit, residual,
and final thickness fingerprints at 1, 8, 16, and the default thread count.
Wall-clock timings varied across rounds. The largest apparent shifts changed
direction or magnitude when the build order was reversed and the one-thread
outliers were rerun with alternating builds on a single CPU.
