# `history-data/` — raw data behind `docs/perf/HISTORY.md`

These are copies of the raw result files cited by
[`../HISTORY.md`](../HISTORY.md). They were mined from two read-only folders
on the development machine (`D:\navette_perf_forensics\` and
`D:\navette_rebench\`) and from this repository. Nothing here was edited:
sizes are the origin sizes, and files that were UTF-16 on disk are still
UTF-16 (`item5__battery.txt`, `item5__timings.txt`,
`item5__preview-*.txt`, `pass2__battery.txt`, `pass3__battery.txt`,
`pass3__summary_4way.txt`). Convert with
`iconv -f UTF-16LE -t UTF-8 <file>` before reading them in a shell.

Naming: `<campaign>__<original file name>`. Origin paths are given per file
below. Sizes are the origin sizes as copied into this working tree; the
repository's `.gitattributes` (`* text=auto`) stores text files with LF, so a
fresh checkout on a machine with `core.autocrlf` on will report slightly
different byte counts for `.py`/`.ps1`/`.txt` files while the content is the
same. `D:\navette_perf_forensics\*REPORT.md` files are **not** copied here
because `docs/perf/2026-12-*.md` in the repository are byte-for-byte copies
of them (verified with `diff`); see the index in `../HISTORY.md` §11.

Totals: **104 data files** (plus this README), **3.88 MB** (3 882 444 bytes). Nothing was skipped for the
25 MB cap. Binaries, built extension snapshots, `target/` trees and the
`item5/tree` checkout (about 1.9 GB) were not copied — they are build output,
not measurements; their origins are named in `../HISTORY.md` §11.

## Conventions in every JSONL file

* `stage` — the build label (`07ca063`, `db7c08a`, `c586130`, `p3_c5`,
  `base_al`, `c1_al`, `p1` …). The meaning of each label is in
  `../HISTORY.md` §2.4 and §4.
* `threads` — `RAYON_NUM_THREADS`; `"default"` means the pool default, 32 on
  this host (16 physical cores / 32 SMT threads, Ryzen 9 5950X).
* `round` — interleaved round number; every stage appears once per round.
* matrix files carry `sim_us`, `sim_merit_us`, `an_ms`, `fd_ms`, `merit`,
  `merit_hex`, `resid_sha256`, `an_d_sha256`, `fd_d_sha256` plus the case
  geometry (`n_films`, `n_wl`, `n_angles`, `points`).
* `bench_eval`-shaped files (`item5__item5_trials.jsonl`, `pass2__*.jsonl`) carry
  `simulate_us`, `simulate_blocks_us`, `simulate_min_us`, `refine_us`,
  `refine_min_us`, `merit`, `merit_fingerprint`, `residual_sha256`,
  `refine_fingerprint`, `refine_thickness_sha256`, `exit`.
* medians quoted in `../HISTORY.md` are medians over the rounds in the file,
  recomputed from these records, not copied from a report.

## item5 — pass 1 (`db7c08a`), `D:\navette_perf_forensics\item5\`

| File | Origin | Size | Holds |
|---|---|---:|---|
| `item5__item5_trials.jsonl` | `item5\item5_trials.jsonl` | 85 946 | The 120-run final pass-1 campaign: 5 stage builds (`baseline`, `p1`, `p2`, `p3`, `p4`) × 4 thread counts × 6 interleaved rounds, `bench_eval` `simulate` + 2-iteration `refine_us`, with fingerprints. Source of `../HISTORY.md` §4.1. |
| `item5__item5_trial_preview.jsonl` | `item5\item5_trial_preview.jsonl` | 34 644 | The earlier 48-run preview of the same harness (`baseline` vs `workspace`, 6 rounds × 4 thread counts). High-host-load run that mispredicted the direction at one thread and exposed the fixed-split regression at 32 threads. |
| `item5__timings.txt` | `item5\timings.txt` | 3 770 | The worker's condensed per-stage table (UTF-16) — the numbers transcribed into `docs/perf/2026-12-pass1-item5.md`. |
| `item5__battery.txt` | `item5\battery.txt` | 21 104 | Full verification battery log for pass 1 (UTF-16): fmt, clippy, `cargo test`, pytest, 7 check tools, 11 review scripts, 7 examples, bench fingerprint; `FAILED STEPS:` empty. |
| `item5__preview-adaptive.txt` | `item5\preview-adaptive.txt` | 2 074 | Preview summary (UTF-16) of the first adaptive-P2 prototype: 1 T 164.271 → 177.993 µs (apparent regression), stated as 6 rounds. |
| `item5__preview-revised-p2.txt` | `item5\preview-revised-p2.txt` | 2 054 | Preview summary (UTF-16) of the revised P2: default-thread `simulate` 41.938 → 82.125 µs (+96 %) — the fixed-minimum-split dead end. |
| `item5__preview-workspace.txt` | `item5\preview-workspace.txt` | 3 218 | Preview summary (UTF-16) with four stages (`baseline`, `p1`, `p2`, `workspace`) and the same default-thread regression (44.698 → 86.361 µs). |
| `item5__worker_done.txt` | `item5\worker_done.txt` | 1 015 | The pass-1 worker's closing report: 155.755 → 130.483 µs at 1 T, all fingerprints matched, battery exit 0. |
| `item5__run-item5.py` | `item5\run-item5.py` | 4 616 | The pass-1 measurement driver (stage builds, rotating stage/thread order, 11 blocks × 120 calls). |
| `item5__summarize.py` | `item5\summarize.py` | 1 705 | The script that turned `item5_trials.jsonl` into `item5__timings.txt`. |
| `item5__build-stage.ps1` | `item5\build-stage.ps1` | 1 128 | The per-stage release build script for the five snapshots. |

The item5 folder also held five build snapshots (`baseline`, `p1`, `p2`, `p3`,
`p4`) and a `workspace` copy. They were opened and listed, not copied: each is
97 files — the repository's own `docs/`, `rust/navette/data/CIE*.json` and
`Cargo` files — and none of them holds a result file, a log or a report, so
there is no measurement in them that is not already in the JSONL and TXT files
above. `item5\tree` (a checkout of the repository without `.git`, predating
`docs/perf/`) is likewise not copied: it is a source snapshot, and the four
documents in it that differ from the current tree are analysed in
`../HISTORY.md` §12, which cites the snapshot explicitly so a reader can tell
which version of a quoted line is being discussed.

## pass2 — second pass (`opticsWolf/perf-pass2`), `D:\navette_perf_forensics\pass2\`

| File | Origin | Size | Holds |
|---|---|---:|---|
| `pass2__final_aligned.jsonl` | `pass2\final_aligned.jsonl` | 145 454 | The pass-2 final campaign: 6 stage builds (`base_al`, `c1_al`, `c2_compact_al`, `c3_dep_al`, `c4_norm_al`, `c5_al`) × 4 thread counts × 8 interleaved aligned rounds = 192 processes. Source of §4.2. |
| `pass2__b1_al.jsonl` | `pass2\b1_al.jsonl` | 36 121 | B1 (P7 + `s_left` reuse) vs `c5_al`, 6 aligned rounds: `simulate` and `refine`. Merit `…83791 / 43dc154d6946ee40`. |
| `pass2__b2_al.jsonl` | `pass2\b2_al.jsonl` | 54 302 | `c5_al` / `b1_al` / `b2_al` (AVX2) in one interleaved file, 6 rounds. Merit `…83721 / e2db154d6946ee40` for B2. |
| `pass2__c1_al.jsonl` | `pass2\c1_al.jsonl` | 36 266 | `c1_al` vs `base_al` (p-pol hypot short-circuit + smooth-interface mul), 6 rounds. |
| `pass2__c2_al.jsonl` | `pass2\c2_al.jsonl` | 54 358 | The **rejected** capped-pool prototype (`c2_al`) beside `base_al`/`c1_al`, 6 rounds: 32 T `simulate` 39.360 → 39.621 µs. |
| `pass2__c2_compact_al.jsonl` | `pass2\c2_compact_al.jsonl` | 54 608 | The committed compact intensity sweep (`c2_compact_al`) beside `base_al`/`c1_al`, 6 rounds. |
| `pass2__c3_dep_al.jsonl` | `pass2\c3_dep_al.jsonl` | 54 722 | `c3_dep_al` (per-thread `FieldsScratch`, flat deposits, merit inside the LM pool), 6 rounds. |
| `pass2__c4_norm_al.jsonl` | `pass2\c4_norm_al.jsonl` | 54 596 | `c4_norm_al` (normal-incidence s = p symmetry fast path), 6 rounds. |
| `pass2__c5_al.jsonl` | `pass2\c5_al.jsonl` | 54 406 | `c5_al` (shared `CachedSolverBase` across LM evaluations), 6 rounds. |
| `pass2__battery.txt` | `pass2\battery.txt` | 21 672 | Pass-2 battery log (UTF-16). Records `fmt` exit 1 and `tool check_exposure.py` exit 1 and `FAILED STEPS: fmt, tool check_exposure.py` — see `../HISTORY.md` §9 for how this disagrees with the report. |
| `pass2__battery_pass2.ps1` | `pass2\battery_pass2.ps1` | 1 596 | The battery script itself (step list and exit-code capture). |
| `pass2__bench_pass2.py` | `pass2\bench_pass2.py` | 7 015 | The aligned pass-2 harness (11 blocks, interleaved stages/threads, merit + residual + refine fingerprints). |
| `pass2__bench_refold_cmp.py` | `pass2\bench_refold_cmp.py` | 3 114 | The `bench_refold` and 10-film LM comparison harness behind §4.2's refold/LM rows. |
| `pass2__check_dev.py` | `pass2\check_dev.py` | 2 000 | Sanity check that the built extension is the release profile and computes the recorded merit. |
| `pass2__build_snap.ps1` | `pass2\build_snap.ps1` | 1 015 | Snapshot builder for the six aligned stage builds. |
| `pass2__prof_main.rs` | `pass2\prof\src\main.rs` | 11 648 | The instrumented LTO micro-profiler used for the sub-phase breakdown (`solver_arrays`, `inv_n_cache`, prologue, deposits). |
| `pass2__prof_Cargo.toml` | `pass2\prof\Cargo.toml` | 322 | Manifest of that profiler crate. |
| `pass2__proposal_b1_p7_and_sleft.patch` | `pass2\proposal_b1_p7_and_sleft.patch` | 18 376 | The **pass-2** B1 patch (P7 plus `s_left` reuse). Superseded by the pass-3 B1 patch, which is `s_left` only. |
| `pass2__proposal_b2_avx2_simd.patch` | `pass2\proposal_b2_avx2_simd.patch` | 39 504 | The first B2 AVX2 patch, as measured in pass 2 (no numerical guards). |

## pass3 — third pass (`opticsWolf/perf-pass3`), `D:\navette_perf_forensics\pass3\`

| File | Origin | Size | Holds |
|---|---|---:|---|
| `pass3__matrix_baseline.jsonl` | `pass3\matrix_baseline.jsonl` | 522 465 | 3 stages (`07ca063`, `db7c08a`, `c586130`) over the full 17-case matrix × 4 thread counts × 3 rounds; `sim_us`, `an_ms`, `fd_ms`. The "where did pass-2 gains hold" evidence. |
| `pass3__matrix_final_4way.jsonl` | `pass3\matrix_final_4way.jsonl` | 464 244 | 4 stages (`07ca063`, `db7c08a`, `c586130`, `p3_c5`) over the same 17 cases × 4 thread counts × 2 rounds (544 records). Source of §4.3. |
| `pass3__matrix_b1_b2.jsonl` | `pass3\matrix_b1_b2.jsonl` | 245 303 | 3 stages (`p3_c5`, `p3_b1`, `p3_b2`) over 12 matrix cases (the rough/interface and `wl_61`-only cases were dropped) × 4 thread counts × 2 rounds. Source of §4.4. |
| `pass3__p3_c1.jsonl` | `pass3\p3_c1.jsonl` | 126 457 | `c586130` vs `p3_c1` (commit `19266d5`, parallel column-major QR): 7 cases × 4 threads × 3 rounds. |
| `pass3__p3_c2.jsonl` | `pass3\p3_c2.jsonl` | 126 273 | `p3_c1` vs `p3_c2` (commit `56d6902`, zero-copy flat deposits + parallel Jacobian assembly): 7 cases × 4 threads × 3 rounds. |
| `pass3__p3_c3.jsonl` | `pass3\p3_c3.jsonl` | 144 136 | The **rejected** coarser-task experiment (`WORK_PER_TASK = 384` + parallel `1/n` cache) vs `p3_c2`: 8 cases × 4 threads × 3 rounds. |
| `pass3__p3_c3_opt.jsonl` | `pass3\p3_c3_opt.jsonl` | 123 025 | `p3_c2` vs `p3_c3_opt`. By its measured signature (fd_lm −48.8 %/−44.2 %/−40.7 %/−26.1 % on `base`) this is the LM optics-cache commit `235664d`, not the rejected `p3_c3`. See `../HISTORY.md` §9. |
| `pass3__p3_c4.jsonl` | `pass3\p3_c4.jsonl` | 126 930 | `p3_c3_opt` vs `p3_c4` (commit `0000f70`, shared admittances and roughness factors): 7 cases × 4 threads × 3 rounds. |
| `pass3__p3_c5.jsonl` | `pass3\p3_c5.jsonl` | 180 672 | `p3_c4` vs `p3_c5` (commit `e32579d`, 1-step alternating-layer reuse): 10 cases × 4 threads × 3 rounds. |
| `pass3__summary_4way.txt` | `pass3\_summary_4way.txt` | 43 668 | The worker's own 4-way summary report text (UTF-16): per-case `sim`, `an`, `fd` with `vs old` / `vs p2` percentages. Independently reproduces `../HISTORY.md` §4.3. |
| `pass3__battery.txt` | `pass3\battery.txt` | 22 706 | Pass-3 battery log (UTF-16); every step exit 0, `FAILED STEPS:` empty. |
| `pass3__battery_pass3.ps1` | `pass3\battery_pass3.ps1` | 1 691 | Pass-3 battery script. |
| `pass3__build_baselines.ps1` | `pass3\build_baselines.ps1` | 672 | Baseline snapshot builder. |
| `pass3__build_snap.ps1` | `pass3\build_snap.ps1` | 1 032 | Aligned-baseline snapshot builder. |
| `pass3__proposal_b1_sleft_reuse.patch` | `pass3\proposal_b1_sleft_reuse.patch` | 6 408 | The B1 patch that shipped: `s_left` reuse only, `simulate` bit-exact. Identical to `docs/perf/patches/proposal_b1_sleft_reuse.patch` apart from a BOM. |
| `pass3__proposal_b2_avx2_simd.patch` | `pass3\proposal_b2_avx2_simd.patch` | 19 724 | The B2 patch that shipped (with the later guard fix on top). Identical to `docs/perf/patches/proposal_b2_avx2_simd.patch` apart from a BOM. |

## rebench — the 0.10 → 0.11 investigation, `D:\navette_rebench\logs\`

The ten cargo build logs are stored with a `.txt` extension: the repository's
`.gitignore` ignores `*.log`, and these files are cited evidence rather than
build output to be regenerated.

| File | Origin | Size | Holds |
|---|---|---:|---|
| `rebench__rebench_default_idle.jsonl` | `logs\rebench_default_idle.jsonl` | 133 533 | 24 interleaved default-thread (32) rounds at ~1 % host load: 0.10.0 / 0.11.0 / head. Source of §5.1. |
| `rebench__rebench_default.jsonl` | `logs\rebench_default.jsonl` | 89 020 | The 16-round default-thread sample taken at 91–100 % external load. |
| `rebench__rebench_controlled.jsonl` | `logs\rebench_controlled.jsonl` | 48 372 | 9 pinned single-thread rounds (affinity + `HIGH_PRIORITY_CLASS`), the N = 1 control. |
| `rebench__scaling_1.jsonl` | `logs\scaling_1.jsonl` | 19 102 | 4 interleaved pinned rounds at N = 1 (= 158 µs, the serial control). |
| `rebench__scaling_2.jsonl` | `logs\scaling_2.jsonl` | 19 095 | Pinned N = 2. |
| `rebench__scaling_4.jsonl` | `logs\scaling_4.jsonl` | 18 891 | Pinned N = 4. |
| `rebench__scaling_8.jsonl` | `logs\scaling_8.jsonl` | 18 993 | Pinned N = 8 — the thread count where the ~2 % gap appears. |
| `rebench__scaling_16.jsonl` | `logs\scaling_16.jsonl` | 19 054 | Pinned N = 16. |
| `rebench__scaling_32.jsonl` | `logs\scaling_32.jsonl` | 19 082 | Pinned N = 32 (41–43 µs, the SMT cliff). |
| `rebench__focus_8.jsonl` | `logs\focus_8.jsonl` | 38 041 | 8 further interleaved rounds at N = 8 (the "focus" sample). |
| `rebench__focus_16.jsonl` | `logs\focus_16.jsonl` | 38 095 | 8 further interleaved rounds at N = 16. |
| `rebench__bench_eval_defaults.jsonl` | `logs\bench_eval_defaults.jsonl` | 3 929 | 18 runs of the unmodified `bench_eval.py` (best-of 5 × inner 50, no warm-up): per-phase µs and merit for 0.10.0 / 0.11.0 / head. |
| `rebench__cand_7abe705.jsonl` | `logs\cand_7abe705.jsonl` | 23 990 | Bisect round at N = 1 with `7abe705` between the 0.10.0 and 0.11.0 anchors. |
| `rebench__cand_300c170.jsonl` | `logs\cand_300c170.jsonl` | 16 636 | Bisect round at N = 1 with `300c170`. |
| `rebench__cand_2d748b0.jsonl` | `logs\cand_2d748b0.jsonl` | 28 634 | Bisect round at N = 8 with `2d748b0`. |
| `rebench__cand8_7abe705.jsonl` | `logs\cand8_7abe705.jsonl` | 28 682 | Bisect round at N = 8 with `7abe705` (the commit that measures *faster* than 0.10.0). |
| `rebench__cand8_300c170.jsonl` | `logs\cand8_300c170.jsonl` | 28 653 | Bisect round at N = 8 with `300c170` (the first commit in the 0.11 band). |
| `rebench__bisect_ndarray.jsonl` | `logs\bisect_ndarray.jsonl` | 51 032 | 8 interleaved N = 8 rounds of `d9faa79` and `c9e964d` (the ndarray bump) beside both anchors. |
| `rebench__align_8.jsonl` | `logs\align_8.jsonl` | 38 615 | N = 8, forced function alignment (`-align-all-functions=6`,
`-align-all-nofallthru-blocks=5`): `7abe705`, `300c170` and both rebuilt with alignment. |
| `rebench__align_16.jsonl` | `logs\align_16.jsonl` | 38 745 | The same alignment experiment at N = 16. |
| `rebench__eval_010.txt` | `logs\eval_010.txt` | 6 972 | Source excerpt of `SmatrixContext::simulate` / `simulate_inner` at `v0.10.0`, used for the byte-identical comparison. |
| `rebench__eval_011.txt` | `logs\eval_011.txt` | 7 905 | The same excerpt at `v0.11.0`. |
| `rebench__sa_010.txt` | `logs\sa_010.txt` | 7 660 | `DesignStack::solver_arrays` excerpt at `v0.10.0`. |
| `rebench__sa_011.txt` | `logs\sa_011.txt` | 8 358 | `DesignStack::solver_arrays` excerpt at `v0.11.0`. |
| `rebench__sim_v0.10.0.txt` | `logs\sim_v0.10.0.txt` | 3 030 | `SmatrixContext::simulate` excerpt, 0.10.0. |
| `rebench__sim_v0.11.0.txt` | `logs\sim_v0.11.0.txt` | 3 030 | `SmatrixContext::simulate` excerpt, 0.11.0. |
| `rebench__pysim_v0.10.0.txt` | `logs\pysim_v0.10.0.txt` | 2 910 | PyO3 `simulate` binding excerpt, 0.10.0. |
| `rebench__pysim_v0.11.0.txt` | `logs\pysim_v0.11.0.txt` | 2 910 | PyO3 `simulate` binding excerpt, 0.11.0. |
| `rebench__simulate_inner_both.txt` | `logs\simulate_inner_both.txt` | 11 124 | `simulate_inner` side-by-side at 0.10.0 / 0.11.0 for the byte comparison. |
| `rebench__buildlog_0.10.0.txt` | `logs\build_0.10.0.log` | 2 398 | `cargo build --release -p navette-py` log, 0.10.0 tree. |
| `rebench__buildlog_0.11.0.txt` | `logs\build_0.11.0.log` | 2 398 | Build log, 0.11.0 tree. |
| `rebench__buildlog_head.txt` | `logs\build_head.log` | 2 394 | Build log, `dev_0_12` head tree. |
| `rebench__buildlog_d9faa79.txt` | `logs\build_d9faa79.log` | 2 414 | Build log, bisect commit. |
| `rebench__buildlog_c9e964d.txt` | `logs\build_c9e964d.log` | 2 414 | Build log, bisect commit. |
| `rebench__buildlog_2d748b0.txt` | `logs\build_2d748b0.log` | 2 414 | Build log, bisect commit. |
| `rebench__buildlog_7abe705.txt` | `logs\build_7abe705.log` | 2 414 | Build log, bisect commit. |
| `rebench__buildlog_300c170.txt` | `logs\build_300c170.log` | 2 414 | Build log, bisect commit. |
| `rebench__buildlog_7abe705_al.txt` | `logs\build_7abe705_al.log` | 2 576 | Build log, `7abe705` rebuilt with forced alignment. |
| `rebench__buildlog_300c170_al.txt` | `logs\build_300c170_al.log` | 2 524 | Build log, `300c170` rebuilt with forced alignment. |

## rebench harness — `D:\navette_rebench\`

| File | Origin | Size | Holds |
|---|---|---:|---|
| `rebench-harness__rebench_simulate.py` | `rebench_simulate.py` | 6 784 | The `simulate` harness: warm-up blocks, N timed blocks of `inner` calls, best/min/median block mean, merit and bit pattern printed. |
| `rebench-harness__run_rebench.py` | `run_rebench.py` | 2 221 | Driver for the default-thread interleaved runs. |
| `rebench-harness__run_align.py` | `run_align.py` | 1 772 | Driver for the forced-alignment rebuilds (`align_8`/`align_16`). |
| `rebench-harness__run_bench_defaults.py` | `run_bench_defaults.py` | 2 040 | Driver for the unmodified `bench_eval.py` sample. |
| `rebench-harness__run_bisect.py` | `run_bisect.py` | 2 093 | Driver for the bisect commits. |
| `rebench-harness__run_candidate.py` | `run_candidate.py` | 2 144 | Driver for one candidate commit beside both anchors. |
| `rebench-harness__run_default_more.py` | `run_default_more.py` | 2 158 | Driver for the extra default-thread rounds. |
| `rebench-harness__run_focus.py` | `run_focus.py` | 2 070 | Driver for the focused N = 8 / N = 16 samples. |
| `rebench-harness__run_idle.py` | `run_idle.py` | 1 761 | Driver for the quiet-host default sample. |
| `rebench-harness__run_scaling.py` | `run_scaling.py` | 2 224 | Driver for the pinned per-thread scaling runs. |
| `rebench-harness__summary.py` | `summary.py` | 3 869 | Builds the consolidated tables in `2026-12-rebench-0.10-vs-0.11.md`. |
| `rebench-harness__analyze.py` | `analyze.py` | 3 692 | Earlier analysis scratch (medians and ratios per stage). |
| `rebench-harness__build_aligned.sh` | `build_aligned.sh` | 700 | The aligned rebuild command (`RUSTFLAGS` with the two `llvm-args`). |

## forensics

| File | Origin | Size | Holds |
|---|---|---:|---|
| `forensics__inspect_pdb.py` | `D:\navette_perf_forensics\inspect_pdb.py` | 4 486 | The `dbghelp` PDB reader used for the `.data`/`.text` symbol-shift evidence (mimalloc globals moving by `+0x80` at `300c170`). |

## rebench0121 — the 0.12.1 re-run, `D:\navette_rebench_0121\`

Written after `../HISTORY.md`, for
[`../2026-12-rebench-0.12.1.md`](../2026-12-rebench-0.12.1.md).

| File | Holds |
|---|---|
| `rebench0121__07ca063.jsonl`, `rebench0121__8ceea66.jsonl`, `rebench0121__eec2453.jsonl` | One build each: 17 matrix cases × 3 thread counts × 6 rounds, 306 records. |
| `rebench0121__run.py` | The script that ran it (`--rounds 6`). |

## In-repo bench results cited by `../HISTORY.md`

The five files below are already tracked in the repository; they are copied
here so the folder is self-contained for the older campaigns.

| File | Origin | Size | Holds |
|---|---|---:|---|
| `benches__eval_baseline.json` | `validation/benches/synthesis/results/eval_baseline.json` | 1 141 | The only committed `simulate` artifact before 0.12: 0.8.1 / `366b75bc`, 2026-11-13, 39.508 µs `simulate`, merit `…837934`, best-of 5 × inner 50, no warm-up, with the "cross-machine comparison is meaningless" note. |
| `benches__lm_breakdown.json` | `validation/benches/synthesis/results/lm_breakdown.json` | 19 128 | 12-case LM cost breakdown at 0.8.1 / `d011ab3`: analytic and FD wall time, `eval_share`, `rest_share`, and 20/50/200/1000-iteration budgets. |
| `benches__basin_backends.json` | `validation/benches/synthesis/results/basin_backends.json` | 57 530 | 7-backend optimizer comparison at 0.7.27 / `603c699` on a 2-core Linux box (builtin, minpack_lm, trf, argmin GN/TR, basin_lm_qr, basin_trf; 21 repetitions). |
| `benches__backside_speed_before.json` | `validation/benches/smatrix/results/backside_speed_before.json` | 101 | Legacy backside path, median 0.549 ms (60 reps). |
| `benches__backside_speed_after.json` | `validation/benches/smatrix/results/backside_speed_after.json` | 302 | Legacy 0.504 ms, backside-only 0.311 ms, full 0.587 ms (60 reps). |

## Not copied

Nothing was dropped for size. Not copied on purpose:

* `D:\navette_perf_forensics\item5\head.tar` (12.7 MB) — a source tarball of the
  tree, not a measurement.
* `item5\math-proof.exe`, `norm-proof.exe`, `*.pdb` (about 4.4 MB total) — the
  IEEE-754 proof programs; their sources (`math-proof.rs`, `norm-proof.rs`) are
  small but the binaries are build output.
* `item5\p1` … `p4`, `item5\target`, `item5\workspace`, `item5\baseline`,
  `item5\tree`, `pass2\snaps`, `pass2\target-aligned`, `pass3\snaps`,
  `pass3\target-aligned`, `D:\navette_rebench\target-*`,
  `D:\navette_rebench\{0.10.0,0.11.0,head,bisect}` — built extensions, cargo
  trees and a repository checkout (~1.9 GB).
* `D:\navette_perf_forensics\{REPORT.md,item5\REPORT.md,pass2\REPORT.md,pass3\REPORT.md}`
  — byte-identical copies are tracked at `docs/perf/2026-12-*.md`.
* `D:\navette_rebench\REPORT.md` — byte-identical to
  `docs/perf/2026-12-rebench-0.10-vs-0.11.md` (CRLF/LF only).
