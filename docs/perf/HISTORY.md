# Navette performance and trial history

**Scope.** Everything this project did about speed, memory layout and
bit-exactness between the first performance review of the 0.12 cycle and
0.12.1, plus the earlier optimisation eras that the 0.12 work built on. It
covers measurements, hypotheses that failed, ideas that were rejected, and
the four numerical defects a pre-release review found in the AVX2 kernel.

**What it is not.** It is not a plan (there is no proposal section), not a
benchmark harness, and not a substitute for the reports it cites — those are
kept verbatim under `docs/perf/`. It is the one place where the *whole*
sequence, including the dead ends, is written down.

**Evidence rule.** Every number below comes from a file or a commit named
next to it. Nothing was measured for this document: no builds, no benchmark
runs. Where a number came from a report without raw data, the text says so.
Where two sources disagree, §9 shows both. Anything marked *(inference)* is
my reasoning over the evidence, not a recorded result.

**Raw data.** Every cited JSONL/CSV/JSON result is copied into
[`history-data/`](history-data/README.md) (108 data files, 4.68 MB) under a name
that says where it came from, with sizes and origins in that folder's
README. Files above 50 KB are never pasted here; they are summarised with a
derived table and linked. The medians in this document were recomputed from
those records, not copied from the reports, so a reader can re-derive them
(commands in Appendix A).

**Companion reports (verbatim, unchanged):**

| Report | Covers |
|---|---|
| [`2026-12-rebench-0.10-vs-0.11.md`](2026-12-rebench-0.10-vs-0.11.md) | The alleged ~5 % 0.10 → 0.11 slowdown: 326 processes (308 harness + 18 `bench_eval`), bisect, PE/PDB layout inspection |
| [`2026-12-forensics.md`](2026-12-forensics.md) | Code-reading forensics and proposals P1–P9 |
| [`2026-12-pass1-item5.md`](2026-12-pass1-item5.md) | Pass 1 (`db7c08a`): P1–P4 as implemented |
| [`2026-12-pass2.md`](2026-12-pass2.md) | Pass 2: five bit-exact commits, profiling, first B1/B2 |
| [`2026-12-pass3.md`](2026-12-pass3.md) | Pass 3: 17-case matrix, five commits, B1/B2 on the matrix |
| [`2026-12-review-0.12.1-accuracy.md`](2026-12-review-0.12.1-accuracy.md) | 0.12.1 accuracy review: four AVX2 defects, ablations, mpmath matrix, `lm_check.py` |
| [`2026-12-rebench-0.12.1.md`](2026-12-rebench-0.12.1.md) | The released 0.12.1 build measured again against 0.12.0 and `07ca063` with raw data; confirms the published gains, finds the `wl_61` 16-thread regression, and records its small-grid `simulate` fix for 0.13.0 |

That table is only the 0.12 campaign's own reports. The design, review and
planning documents that carry the *earlier* eras' measurements — the smatrix
port, the 0.6.x remediations, the forward golden baseline, the Basin backends —
and the rules this campaign ran on are tracked in the repository already, so
they are cited rather than copied. §12 summarises what each contributes and
records which snapshot every quote comes from.

**Contents**

1. [What this document is](#1-what-this-document-is)
2. [The machine, the fixtures, the rules](#2-the-machine-the-fixtures-the-rules)
3. [Timeline](#3-timeline)
4. [Campaign results](#4-campaign-results)
5. [Solution paths, problem by problem](#5-solution-paths-problem-by-problem)
6. [The idea ledger](#6-the-idea-ledger)
7. [What impacted what](#7-what-impacted-what)
8. [The accuracy side: 0.12.1](#8-the-accuracy-side-0121)
9. [Where sources disagree, or are missing](#9-where-sources-disagree-or-are-missing)
10. [Open items](#10-open-items)
11. [Source index](#11-source-index)
12. [The design, review and planning record](#12-the-design-review-and-planning-record)
- [Appendix A — re-deriving the tables](#appendix-a--re-deriving-the-tables)
- [Appendix B — glossary](#appendix-b--glossary)

---

## 1. What this document is

The work recorded here answers one question — *how do we make `simulate` and
thickness refinement faster without breaking the results?* — but it was done
as seven overlapping efforts:

1. **Rebench (2026-12-13, morning).** A claim in the release plan said
   0.10 → 0.11 cost ~5 % on `simulate`. Someone had to find out whether that
   was true. It was not (§5.1).
2. **Forensics (2026-12-13, ~10:15).** A read-only code reading of the hot
   paths that produced nine proposals, P1–P9, with forecast gains (§5.2).
3. **Pass 1 / "item 5" (`db7c08a`).** P1–P4 implemented in five cumulative
   snapshot builds. −16 % at one thread, ~−1 % at 32 threads: under the
   forecast (§5.3).
4. **Pass 2 (`opticsWolf/perf-pass2`, rebased into `dev_0_12`).** Five
   bit-exact commits, a new measurement idea in gestation, and the birth of
   the two result-changing proposals B1 and B2 (§5.4).
5. **Pass 3 (`opticsWolf/perf-pass3`).** The 17-case matrix, five more
   bit-exact commits, B1/B2 re-measured on realistic conditions (§5.5).
6. **0.12.1 (`dev_0_12_1`).** B1 and B2 shipped together with an AVX2 serial
   cut-off and re-recorded pins, then a pre-release accuracy review found four
   defects in B2, fixed before the tag (§5.6, §5.7, §8).
7. **Around them:** the earlier optimisation eras (0.6.13–0.6.15, the 0.10
   LM-pool work, backside speed, the Basin backend comparison, §5.10), and a
   small pile of measurement artefacts that turned out to be noise (§9).

The through-line: **the engine is dominated by two different costs.** On a
small fixture (122 points, 14 layers) it is dominated by Rayon dispatch and
synchronisation — 68–88 % of wall time at 16–32 threads, per the forensics
report's arithmetic. On a realistic design (1 505 points, 50 layers) it is
dominated by real arithmetic, and by the LM solver's serial QR and Jacobian
assembly. Most of the confusion in this history comes from measuring the
first fixture and concluding something about the second; most of the progress
after pass 2 comes from finally measuring the second.

---

## 2. The machine, the fixtures, the rules

### 2.1 Host, toolchain, profile

| Item | Value | Source |
|---|---|---|
| CPU | AMD Ryzen 9 5950X, 16 physical cores / 32 logical (Zen 3, 2 CCDs) | `2026-12-pass3.md`, `2026-12-rebench-0.10-vs-0.11.md` §2 |
| RAM | 34.3 GB | rebench §2 |
| OS | Windows 11 Pro 10.0.26300 (`Windows-11-10.0.26300-SP0`) | rebench §2 |
| Python | 3.13.14, numpy 2.5.3–2.5.5, scipy 1.18.1 | rebench §2, pass2 |
| Rust | rustc/cargo 1.100.0 | rebench §2 |
| Profile | `opt-level = 3`, `lto = true`, `codegen-units = 1`, `mimalloc 0.1` | rebench §2 |
| Binding | `navette-py` cdylib, pyo3 `abi3-py312`, renamed `_navette.pyd` | rebench §2 |
| Out-of-repo build roots | `D:\navette_rebench\target-*`, `D:\navette_perf_forensics\*\{snaps,target-*}` | reports |

Two host facts matter for every table:

* **32 threads are slower than 16 on small fixtures.** Two SMT siblings share
  one floating-point pipeline, so 32 threads add no throughput past 16 and
  double the Rayon wake/steal/latch traffic (forensics §1.1.3; pass2 §1.3).
  On *large* grids the extra parallelism still wins: at `ext_large`,
  `wl_1001` and `ang_29` under pass 2, 32 threads beat 16 by 13–17 %
  (`history-data/pass3__matrix_baseline.jsonl`, recomputed).
* **Host load is a measurement hazard.** One rebench sample ran at 91–100 %
  external load (other agent processes) and produced the only "~5 %" in the
  whole investigation; the quiet rerun produced +1.9 % (§5.1). The pass-1
  preview samples were taken under load and mispredicted both the direction
  and the size of P2 (§5.3).

### 2.2 The fixtures

| Fixture | Size | What it is good for | What it hides |
|---|---|---|---|
| `bench_eval.py` (`bench_eval`) | 12 films / 14 layers, 61 λ (400–700 nm), 2 angles (0°, 30°), 4 demands, 244 residuals, 2 pool materials | reproducibility (carries the merit fingerprint), cheap interleaving, the dispatch-bound regime | oblique-only behaviour, thick stacks, graded layers, absorption, LM cost |
| `bench_refold.py` | 3 λ, `[0]°`, 2 macro-cycles, refold on/off | needle re-fold overhead (9.1 %) | everything else |
| `bench_needle_insertion.py` | AR coating, 61 λ, 4 → 26 films | where a design run's time actually goes (scan 2.2–2.6 ms vs LM 19–66 ms) | — |
| `bench_conditions.py` (`the matrix`) | 17 cases, one factor changed at a time from a realistic baseline | the realistic regime: 24 films, 301 λ (350–1100 nm), 5 angles, distinct s/p R&T targets, dispersive weakly absorbing materials | very large grids above 3 003 points are only represented by `ext_large` |
| `lm_check.py`, `q3_mpmath_matrix.py` (review) | analytic/reference parity, 60-digit `mpmath` Redheffer reference | absolute accuracy, not timing | speed |

The matrix cases (from `bench_conditions.py` and pass3 §1): `base`;
spectral `wl_61`, `wl_1001`; angles `ang_0`, `ang_0_30`, `ang_oblique`
(`[20,40,60]`, zero normal incidence), `ang_29` (0–70° in 2.5° steps);
targets `tgt_unpol`; materials `mat_metal` (15 nm Ag-like); features
`feat_rough4` (Gaussian), `feat_rough5` (Névot-Croce), `feat_interface`
(2 nm slices), `feat_inhomogen` (graded, `inh_delta = 0.05`); film counts
`films_8`, `films_48`; extremes `ext_small` (8 films, 61 λ, `[0]°`) and
`ext_large` (48 films, 1 001 λ, `[20,40,60]°` = 3 003 points × 50 layers,
12 012 residuals).

### 2.3 Measurement rules the reports converged on

By the end of pass 2 these were not negotiable, and every pass-3 number obeys
them:

1. **Interleave the builds.** Round *r* runs every stage once, in rotated
   order, so machine drift hits all stages equally. Round counts per
   campaign: pass 1 → 6; pass 2 → 8; pass 3 → 2 (final) or 3 (incremental);
   rebench → 24 (quiet default), 16 (loaded), 9–12 (pinned).
2. **Force alignment when the effect is small.** `RUSTFLAGS="-C
   llvm-args=-align-all-functions=6 -C llvm-args=-align-all-nofallthru-blocks=5"`.
   Without it, differences under 2–3 % are code layout, not work
   (`docs/perf/README.md`, "Noise").
3. **Pin and raise priority for controlled samples.** `RAYON_NUM_THREADS = N`,
   process affinity to CPUs 0…N−1, `HIGH_PRIORITY_CLASS`
   (rebench §4.2; `history-data/rebench-harness__rebench_simulate.py`).
4. **Keep the hash in every record.** Each process re-checks the merit and its
   bit pattern, the residual SHA-256, the refine merit and thickness hash, or
   the per-case digests. A record without a matching fingerprint was treated
   as invalid — which is how the B2 changes were discovered to be real rather
   than noise.
5. **Say which profile.** A `maturin develop` (debug) build computes correctly
   but runs several times slower; a whole round of committed benchmark results
   was discarded for exactly this reason (`README.md`, "Always pass
   `--release`"). Every harness here exits instead of timing a debug build
   (`_bench_common.require_release`).
6. **Cross-machine comparison is meaningless.** The only committed pre-0.12
   `simulate` artefact says so in its own note
   (`history-data/benches__eval_baseline.json`); the Basin backend data was
   taken on a 2-core Linux box and cannot be compared with any Windows number
   here.

### 2.4 Stage labels used in the data files

| Label | Build | Where it appears |
|---|---|---|
| `07ca063` | `dev_0_12` before any 0.12 speed-up (docs pass and rebench result) | matrix, pass-2/3 reports |
| `db7c08a` | pass 1 / item 5, one squashed commit over `07ca063` | matrix, pass2/pass3 |
| `base_al` | `db7c08a` rebuilt with forced alignment | pass 2 |
| `c1_al` … `c5_al` | the five pass-2 commits on `opticsWolf/perf-pass2` (`01d3b62`, `305860b`, `409df1e`, `2e30148`, `6b35bdf`); rebased into `dev_0_12` as `dc25ec6`, `356c437`, `46853e2`, `af583c4`, `944bed1` | pass 2 |
| `p1`, `p2`, `p3`, `p4` | pass-1 cumulative snapshots (P1, P1+P2, P1–P3, P1–P4) | item5 |
| `c586130` | `dev_0_12` with pass 2 merged, CIE catalog, MPL-2.0 and the LM-cache guard | matrix |
| `p3_c1`, `p3_c2` | pass-3 snapshots after `19266d5` (QR) and `56d6902` (zero-copy deposits) | pass 3 |
| `p3_c3` | the **rejected** coarser-task experiment | pass 3 |
| `p3_c3_opt` | the LM optics-cache snapshot (`235664d`) — see §9.2 for why the name is misleading | pass 3 |
| `p3_c4` | after `0000f70` (shared admittances / roughness factors) | pass 3 |
| `p3_c5` | pass-3 HEAD `e32579d` (1-step alternating-layer reuse) | pass 3, B1/B2 |
| `p3_b1`, `p3_b2` | `e32579d` + B1 (`s_left` reuse), + B2 (AVX2) | B1/B2 campaign |
| `b1_al`, `b2_al` | the pass-2 versions of B1 (with P7) and B2 (no guards) | pass 2 |
| `6ea46f5` | 0.12.1 with B1+B2 as measured, before the guard fix | `opticsWolf/review-0121` |
| `eec2453` | 0.12.1 with the four numerical guards restored | `dev_0_12_1`, tag `v0.12.1` |

### 2.5 The bit-exactness contract

Speed work was allowed to change *nothing* unless the change was recorded as a
decision. The artefacts that enforced that, and what each became in 0.12.1:

| Artefact | Value through 0.12.0 | Value in 0.12.1 | Changed by |
|---|---|---|---|
| `bench_eval` merit | `62003.290659837934` → fingerprint `46dc154d6946ee40` | `62003.29065983721` → `e2db154d6946ee40` | B2 only |
| `bench_eval` residual SHA-256 | `0698c6f02f57ce89649c9ab5ba03deb0056108d30bd727f1684a935be69672d5` | not published; must differ, since B2 moves merit by 1.17e-14 relative | B2 |
| 2-iteration refine merit fingerprint | `9b4d984c083fe340` | not published; must differ, since B1 moves the LM trajectory by ~1e-13 nm | B1 |
| refine final-thickness SHA-256 | `35d2a1c38695e60f8b5ab2731843bfbbd404112b15ef44c7f010009a9e9e8bac` | not published; must differ for the same reason | B1 |
| needle pin, Windows | `81d1b4a9f9e7cdbff68ed01347a53013aa3440de5a4bd88b176bcd66d4e42301` | `49fe548b10b9c842ab55b8d954ba81032d7312a0a940204397f85550e8dc2e8b` | B2 |
| needle pin, Linux | `3a28c21671108846213083f5c66ad5fb5bfe3b75c989bfd0d8c4133f36b719bd` | `5d363788a0cd6046191b3b32bd864f7c31eaa5bb799ec1710561b846ef813cba` | B2 |
| `oblique_0_35_60` (recorded from `db7c08a`) | `eeaaa965cec539f035e4cb2753081f49c49947f0ec35042d722a824dc8abd8ac` | `b589328459175f0cfb0c24e18f95a88aaa3ae2e6e0c4e8000c379bb6fb4f9301` | B2, then again by the guard fix (`c4f0147c…` at `6ea46f5`) |
| `oblique_rough_metal` | `51e8880ba5a5346bc8d9d2c3dda46bd7cd68a00ed2477458fefc9e22603dbe3c` | unchanged | — (rough stacks stay scalar) |
| `normal_rough_absorbing` | `4da71a03f63bafa3395495214c8f35ed4aeb664f1da15ada345d18d29a8665cf` | `ffb327ccbe07e30ae941009b2d43d228911c31a35413f3f1c886efeb14d7a84f` | B2 at `6ea46f5`; the guard fix left it alone |

Sources: `validation/regression/synthesis/test_needle_pin.py` and
`test_oblique_and_normal_pin.py` at `67d4037` (0.12.0), `6ea46f5` and
`eec2453`; `docs/perf/README.md`; `CHANGELOG.md` 0.12.1.

Two further guarantees the campaigns leaned on:

* **The matrix itself was bit-identical across four builds.** In
  `history-data/pass3__matrix_final_4way.jsonl` all 17 cases carry exactly one
  `(merit_hex, resid_sha256, an_d_sha256, fd_d_sha256)` tuple across
  `07ca063`, `db7c08a`, `c586130` and `p3_c5`, four thread counts and two
  rounds — 544 records, one identity. Verified for this document.
* **B1 alone is bit-exact; B2 alone is not.** In
  `history-data/pass3__matrix_b1_b2.jsonl`, `p3_b1` reproduces every one of the
  12 cases' identity tuples bit for bit; `p3_b2` changes all of them except
  `feat_rough5`, whose rough interfaces keep the scalar kernel. Verified for
  this document.

---

## 3. Timeline

All dates are 2026. "Campaign" rows are the worker runs that produced the
data folders; "commit" rows are in `main` unless a branch is named.

| Date | Branch / tree | Commit or event | What it is |
|---|---|---|---|
| 09-11 | `dev` | `c111192` | R5.3: `core_engine` was paying for `Solver::new` (0.6.14); flat index cache, 2 allocations instead of ~40 000 |
| 09-11 | `dev` | `aed1f53` | R5.2: the derive pass splits across the rayon pool (0.6.15) |
| 09-11 | `dev` | `e030d9c` | R5.1: what the batch unweave was spending |
| 09-13 | `dev_feature` | `823b7ab` | C-series review (0.6.44): "a twin written by the same hand as the fix is evidence, not proof" (§12.13) |
| 09-15 | `dev_multi` | `98ae05e` … `e9484ca` | multi-environment series 0.7.1–0.7.5; its review measures the ×K environment cost for the first time — K = 2 is 1.99/2.14 × K = 1, and the unpinned 11 × reading is an iteration count (§12.12) |
| 10-18 | `feat/basin-backends` → `review/basin-followups` | `2ee3ed5`, `603c699`, `ac4663d` | Basin backends: feature, termination reasons, timing summary record |
| 10-28 | `dev` | `605606e` | merit sum in its own never-inlined function |
| 10-29 | `dev` | `f8c55ef` | two-slope thickness Jacobian, shared s/p field build |
| 10-29 | `dev` | `d011ab3` | `bench_lm_breakdown.py`: LM cost breakdown (0.8.1) |
| 10-29 | `dev` | `3f50bcf` | each LM gets a small cached pool; remember a decline |
| 10-29 | `dev` | `f72f8d1` | analytic phase gradient; size the LM pool by work |
| 11-13 | `dev` | `f76b7ab` | re-record the eval baseline at 0.8.1 (the only committed `simulate` artefact) |
| 11-14 | `dev_fit` | `4cfe3ff` | release 0.10.0 (tag `v0.10.0`) |
| 11-16 | `dev_ga` | `937316e` | native A4 material bounds |
| 11-16 | `dev_ga` | `2d748b0` | 0.11.0 fixes for material bounds |
| 11-17 | `dev_ga` | `7abe705` | material thickness bounds on `run_needle` (bisect: **faster** than 0.10 at N = 8) |
| 11-18 | `dev_gradlayer` | `300c170` | gradient interlayers between two films (bisect: first commit in the 0.11 band) |
| 12-12 | `dev_gradlayer` → `main` | `3b27941` | merge 0.10.0 → 0.11.0 (tag `v0.11.0`) |
| 12-13 04:16–04:54 | `dev_0_12` | `39cd87c`, `5a26d2b`, `fea47db`, `83a400a`, `a8aedce` | issue #5 phase 2, needle pin from CI, incidence cosine, color targets |
| 12-13 ~08:52–10:32 | `D:\navette_rebench\` | rebench campaign | 308 harness runs + 18 `bench_eval` runs (326 processes), 8 builds: the ~5 % question (§5.1) |
| 12-13 10:09 | `dev_0_12` | `07ca063` | docs pass and rebench result merged; the matrix baseline |
| 12-13 ~10:15–10:19 | `D:\navette_perf_forensics\` | forensics report | P1–P9 with forecasts (§5.2) |
| 12-13 ~10:49–11:18 | `dev_0_12` worktree | item5 campaign | pass 1: 5 snapshots, 120 runs, 6 rounds (§5.3) |
| 12-13 11:18 | `dev_0_12` | `db7c08a` | pass 1 committed: "bit-exact simulate speed-ups" |
| 12-13 11:28–11:36 | `dev_0_12` | `3aa7d0c`, `b80cfc2`, `33f939c`, `bc74d23`, `ff23181`, `1c55868` | CIE catalog embedded, SPDX/MPL-2.0 relicense |
| 12-13 11:34–12:18 | `opticsWolf/perf-pass2` | pass-2 campaign | 5 commits + rejected pool prototype + B1/B2 patches (§5.4) |
| 12-13 11:41–12:18 | `dev_0_12` (rebased) | `dc25ec6`, `356c437`, `46853e2`, `af583c4`, `944bed1`, `1003929` | the same five pass-2 commits as merged, plus rustfmt |
| 12-13 15:13 | `dev_0_12` | `c586130` | LM solver-cache guard against non-thickness parameters |
| 12-13 15:17–16:35 | `opticsWolf/perf-pass3` | pass-3 campaign | 17-case matrix, 5 commits, 1 rejected prototype, B1/B2 (§5.5) |
| 12-13 15:40–16:12 | `dev_0_12` | `30eeaa9`, `19266d5`, `56d6902`, `235664d`, `0000f70`, `e32579d` | matrix + pins, QR, zero-copy deposits, LM optics cache, shared admittances, alternating reuse |
| 12-13 16:45 | `dev_0_12` | `e6c176a` | keep the six performance reports and the two patches in `docs/perf/` |
| 12-13 17:23–17:45 | `dev_0_12` → `main` | `1c0d148`, `67d4037`, `8ceea66` | version 0.12.0, release notes/README, merge (tag `v0.12.0`) |
| 12-13 18:31 | `opticsWolf/review-0121` | `6ea46f5` | B2 AVX2 kernel + B1 `s_left` reuse, 0.12.0 → 0.12.1 |
| 12-13 19:15 | `dev_0_12_1` | `eec2453` | restore the four scalar numerical guards in the AVX2 kernel; adds the accuracy review |
| 12-13 20:25 | `main` | `67d5094` | merge `dev_0_12_1` (tag `v0.12.1`) |

Campaign start times are file timestamps in the data folders; the ordering
above is the order the workers ran in.

---

## 4. Campaign results

Medians, recomputed from the records in `history-data/`. "Threads" is
`RAYON_NUM_THREADS`; `default` is 32. All costs are wall-clock per call.
Unless a row says otherwise, every stage in a table produced identical
fingerprints for the whole campaign.

| Release | Measurement | Report |
|---|---|---|
| 0.12.3 | Fit request and reply costs, with the 0.12.2 release baseline | [Fit marshaling](2026-12-fit-marshaling.md) |

### 4.1 Pass 1 / item 5 (`db7c08a`) — 5 cumulative snapshots

Source: `history-data/item5__item5_trials.jsonl` (120 processes, 6 interleaved
rounds, rotating stage and thread order), reported in `2026-12-pass1-item5.md`
and summarised in the release plan §5. `simulate` in µs, 2-iteration
`refine_thicknesses` in µs.

| Threads | baseline | P1 | P1+P2 | P1–P3 | P1–P4 | total |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 155.755 | 147.832 | 135.487 | 129.836 | **130.483** | −16.2 % |
| 8 | 48.211 | 46.063 | 45.615 | 45.850 | **45.912** | −4.8 % |
| 16 | 37.666 | 36.914 | 36.166 | 33.927 | **33.894** | −10.0 % |
| 32 (default) | 41.630 | 41.420 | 42.055 | 40.759 | **41.276** | −0.9 % |

Stage-to-stage `simulate`: 1 T −5.1 / −8.4 / −4.2 / +0.5 %;
8 T −4.5 / −1.0 / +0.5 / +0.1 %; 16 T −2.0 / −2.0 / −6.2 / −0.1 %;
32 T −0.5 / +1.5 / −3.1 / +1.3 %.

| Threads | baseline | P1 | P1+P2 | P1–P3 | P1–P4 | total |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2427.1 | 2359.7 | 2381.6 | 2281.1 | **2287.7** | −5.7 % |
| 8 | 594.7 | 599.0 | 635.8 | 577.4 | **593.6** | −0.2 % |
| 16 | 659.2 | 630.1 | 643.2 | 609.0 | **635.1** | −3.7 % |
| 32 (default) | 740.3 | 738.1 | 781.9 | 731.5 | **758.2** | +2.4 % |

As recorded: P1's allocation removal is worth ~5 % at one thread and 2–4 %
in parallel; P2's Rayon rule fixes the *serial* overhead (it produces the
−8.4 % step at 1 T) and does nothing at 32 threads; P3's math fast paths are
worth 4–6 % at 1–16 threads and ~3 % at 32; P4 is inside noise on `simulate`
and moves refinement setup only. The default-thread number never improved and
the report said so.

### 4.2 Pass 2 (`opticsWolf/perf-pass2`) — 5 commits, aligned builds

Source: `history-data/pass2__final_aligned.jsonl` (192 processes, 8
interleaved rounds, forced alignment, `bench_eval`). `simulate` in µs,
2-iteration `refine_thicknesses` in µs.

| Threads | `base_al` | `c1_al` | `c2_compact_al` | `c3_dep_al` | `c4_norm_al` | `c5_al` | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 130.90 | 120.22 | 119.10 | 118.89 | 92.31 | **92.09** | −29.65 % |
| 8 | 45.73 | 43.51 | 40.20 | 40.14 | 37.48 | **36.62** | −19.92 % |
| 16 | 34.17 | 33.34 | 31.12 | 30.79 | 28.67 | **28.46** | −16.73 % |
| 32 (default) | 40.74 | 39.85 | 37.48 | 37.87 | 35.90 | **35.69** | −12.39 % |

| Threads | `base_al` | `c1_al` | `c2_compact_al` | `c3_dep_al` | `c4_norm_al` | `c5_al` | total |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2278.3 | 2174.2 | 2161.0 | 2060.1 | 1644.4 | **1589.5** | −30.24 % |
| 8 | 576.4 | 561.6 | 531.8 | 515.9 | **513.4** | 486.2 | −15.64 % |
| 16 | 672.1 | 597.9 | 615.7 | 515.9 | 518.7 | **497.4** | −26.00 % |
| 32 (default) | 737.4 | 722.5 | 699.1 | 578.6 | 564.2 | **519.4** | −29.56 % |

Stage-to-stage `simulate`: 1 T −8.2 / −0.9 / −0.2 / −22.4 / −0.3 %;
8 T −4.9 / −7.6 / −0.2 / −6.6 / −2.3 %; 16 T −2.4 / −6.7 / −1.1 / −6.9 /
−0.7 %; 32 T −2.2 / −6.0 / +1.0 / −5.2 / −0.6 %. Stage-to-stage refinement:
1 T −4.6 / −0.6 / −4.7 / −20.2 / −3.3 %; 32 T −2.0 / −3.2 / −17.2 / −2.5 /
−7.9 %.

So: the normal-incidence symmetry path (`c4`) is the single largest pass-2
win on 1 T; the compact sweep (`c2_compact`) is the only thing that helps
8–32 T; the LM solver-base share (`c5`) is what saves refinement at 32 T; and
the deposit scratch work (`c3`) is invisible on `simulate` because it is a
Jacobian change, but large on refinement at 32 T.

Report-only numbers from the same campaign (no JSONL survives): `bench_refold`
1.807 → 1.163 ms (−35.7 %) with refold on, 1.811 → 1.098 ms (−39.4 %) with
refold off; 10-film 60-iteration LM 3.521 → 2.221 ms analytic (−36.9 %) and
9.898 → 4.744 ms finite differences (−52.1 %). Those are in
`2026-12-pass2.md` §2 and nowhere else.

### 4.3 Pass 3 (`e32579d`) — the 17-case matrix, four builds

Source: `history-data/pass3__matrix_final_4way.jsonl` (544 records: 17 cases
× 4 thread counts × 2 rounds × 4 builds), reported as Tables A–C of
`2026-12-pass3.md`. `simulate` in µs for the baseline case, all four builds:

| Threads | `07ca063` | `db7c08a` | `c586130` | `p3_c5` |
|---|---:|---:|---:|---:|
| 1 | 4055.82 | 3917.58 | 3363.65 | **1974.78** |
| 8 | 633.13 | 618.89 | 523.82 | **337.93** |
| 16 | 427.41 | 402.63 | 357.35 | **249.10** |
| 32 (default) | 429.06 | 400.98 | 356.18 | **298.23** |

The same baseline case for the two refinements:

| Threads | analytic `07ca063` | analytic `p3_c5` | FD `07ca063` | FD `p3_c5` |
|---|---:|---:|---:|---:|
| 1 | 71.58 ms | **44.19 ms** | 607.72 ms | **260.74 ms** |
| 8 | 19.00 | **10.20** | 90.58 | **38.62** |
| 16 | 16.12 | **9.54** | 56.31 | **26.10** |
| 32 (default) | 16.14 | **10.73** | 49.26 | **27.67** |

Pass 3 versus the pre-0.12 engine, `simulate` (%). Complete matrix; the
pass-3 report's Table A is the same numbers for the subset it printed.

| Case | 1 T | 8 T | 16 T | 32 T |
|---|---:|---:|---:|---:|
| `base` | −51.3 | −46.6 | −41.7 | −30.5 |
| `wl_61` | −51.4 | −40.3 | −38.1 | −30.3 |
| `wl_1001` | −52.4 | −50.3 | −47.6 | −34.3 |
| `ang_0` | −64.6 | −42.5 | −26.5 | −27.3 |
| `ang_0_30` | −56.0 | −42.3 | −32.6 | −27.1 |
| `ang_oblique` | −48.6 | −41.0 | −34.2 | −24.6 |
| `ang_29` | −48.8 | −50.1 | −47.4 | −40.9 |
| `tgt_unpol` | −51.9 | −48.5 | −42.7 | −33.6 |
| `mat_metal` | −48.6 | −44.3 | −38.4 | −30.2 |
| `feat_rough4` | −39.3 | −37.1 | −31.7 | −26.1 |
| `feat_rough5` | −41.4 | −38.2 | −34.3 | −27.3 |
| `feat_interface` | −38.7 | −36.0 | −29.3 | −23.8 |
| `feat_inhomogen` | −22.3 | −20.1 | −17.8 | −14.8 |
| `films_8` | −46.6 | −43.8 | −36.9 | −55.2 |
| `films_48` | −51.9 | −48.2 | −40.0 | −32.8 |
| `ext_small` | −62.8 | −39.5 | −15.2 | −23.5 |
| `ext_large` | −50.6 | −46.4 | −34.5 | −31.2 |

Pass 3 versus pass 2 (`c586130`) on the same matrix, `simulate` (%) — this is
the column that shows where pass 3 was *not* the story:

| Case | 1 T | 8 T | 16 T | 32 T |
|---|---:|---:|---:|---:|
| `base` | −41.3 | −35.5 | −30.3 | −16.3 |
| `wl_61` | −41.4 | −32.6 | −27.1 | −18.0 |
| `wl_1001` | −42.7 | −37.8 | −32.5 | −21.0 |
| `ang_0` | −22.6 | −12.2 | −0.5 | −0.7 |
| `ang_0_30` | −37.3 | −25.1 | −14.0 | −10.3 |
| `ang_oblique` | −43.0 | −35.9 | −26.1 | −14.5 |
| `ang_29` | −43.3 | −41.3 | −36.0 | −30.5 |
| `tgt_unpol` | −41.5 | −36.0 | −27.4 | −16.1 |
| `mat_metal` | −38.0 | −32.7 | −25.2 | −16.7 |
| `feat_rough4` | −27.9 | −24.7 | −19.2 | −10.9 |
| `feat_rough5` | −32.2 | −28.5 | −22.2 | −14.0 |
| `feat_interface` | −26.8 | −24.2 | −16.6 | −9.1 |
| `feat_inhomogen` | −6.8 | −7.3 | **+1.8** | −0.8 |
| `films_8` | −33.0 | −25.6 | −14.2 | −15.2 |
| `films_48` | −43.5 | −39.2 | −28.9 | −21.5 |
| `ext_small` | −12.6 | **+15.9** | −1.6 | −0.3 |
| `ext_large` | −47.1 | −42.3 | −30.1 | −24.1 |

Pass 3 versus the pre-0.12 engine, analytic refinement (%):

| Case | 1 T | 8 T | 16 T | 32 T |
|---|---:|---:|---:|---:|
| `base` | −38.3 | −46.3 | −40.8 | −33.5 |
| `wl_61` | −39.6 | −37.8 | −37.2 | −35.9 |
| `wl_1001` | −44.2 | −54.6 | −45.2 | −45.9 |
| `ang_0` | −57.1 | −49.1 | −48.9 | −44.3 |
| `ang_0_30` | −45.7 | −51.4 | −31.6 | −34.0 |
| `ang_oblique` | −36.1 | −45.4 | −33.4 | −29.2 |
| `ang_29` | −36.9 | −51.7 | −43.4 | −40.2 |
| `tgt_unpol` | −43.7 | −48.3 | −32.6 | −34.2 |
| `mat_metal` | −39.1 | −47.9 | −36.6 | −32.7 |
| `feat_rough4` | −37.5 | −47.1 | −36.2 | −34.3 |
| `feat_rough5` | −37.0 | −48.0 | −34.7 | −33.3 |
| `feat_interface` | −38.6 | −43.1 | −34.6 | −32.1 |
| `feat_inhomogen` | −35.5 | −36.7 | −28.4 | −21.9 |
| `films_8` | −45.4 | −35.7 | −11.6 | −20.7 |
| `films_48` | −42.5 | −61.3 | −56.0 | −53.4 |
| `ext_small` | −56.0 | −38.0 | −32.6 | −42.1 |
| `ext_large` | −37.5 | −62.6 | −56.6 | −52.2 |

Pass 3 versus the pre-0.12 engine, finite-difference refinement (%):

| Case | 1 T | 8 T | 16 T | 32 T |
|---|---:|---:|---:|---:|
| `base` | −57.1 | −57.4 | −53.7 | −43.8 |
| `wl_61` | −57.0 | −55.5 | −51.0 | −38.7 |
| `wl_1001` | −58.8 | −60.4 | −61.8 | −54.5 |
| `ang_0` | −65.3 | −62.4 | −56.3 | −51.5 |
| `ang_0_30` | −59.7 | −59.5 | −53.4 | −48.8 |
| `ang_oblique` | −55.3 | −55.7 | −50.9 | −43.3 |
| `ang_29` | −55.5 | −57.0 | −56.0 | −54.2 |
| `tgt_unpol` | −57.5 | −57.7 | −53.7 | −47.0 |
| `mat_metal` | −57.7 | −57.6 | −53.9 | −45.5 |
| `feat_rough4` | −45.5 | −46.2 | −42.0 | −33.4 |
| `feat_rough5` | −47.5 | −48.0 | −43.5 | −35.3 |
| `feat_interface` | −58.3 | −57.9 | −53.2 | −46.8 |
| `feat_inhomogen` | −60.5 | −60.1 | −54.4 | −49.6 |
| `films_8` | −58.3 | −54.2 | −42.1 | −41.2 |
| `films_48` | −57.0 | −58.9 | −57.2 | −52.1 |
| `ext_small` | −66.1 | −50.3 | −50.0 | −55.5 |
| `ext_large` | −56.9 | −59.0 | −57.9 | −53.9 |

Three things to read out of these tables, because they shape everything
after:

* **`feat_inhomogen` is the outlier** at −22.3 % on `simulate` versus about
  −50 % elsewhere. It has no alternating H/L stack, so the 0.12.0
  alternating-layer reuse never fires (pass2 §1, pass3 §2). It is the case
  that later benefits most from B2 (−75.6 %, §4.4).
* **`ang_0` saturated in pass 3**: after the normal-incidence path of pass 2
  it had already gained −54 % at 1 T, so pass 3 added only −22.6 % there and
  almost nothing at 16/32 T (−0.5 / −0.7 %).
* **Small grids go backwards in pass 3**: `ext_small` at 8 T +15.9 % versus
  pass 2, `feat_inhomogen` +1.8 % at 16 T. The new parallel QR and Jacobian
  assembly cost more than they save when there is little work; both are
  inside the pass-3 caveat "gains are smallest … on very small problems at
  many threads".

### 4.4 B1 and B2 on the matrix

Source: `history-data/pass3__matrix_b1_b2.jsonl` (12 cases × 4 thread counts
× 2 rounds; the rough and interface cases other than `feat_rough5` were not
measured in this campaign). Reported in `2026-12-pass3.md` §5.

**B1 — `s_left` reuse in `simulate_with_deposits`, no P7.** Bit-exact for
`simulate` and for FD refinement on every measured case (verified: identical
identity tuples to `p3_c5`), and moves analytic LM by ~1e-13 nm because it
derives the point result from `nsin / n` instead of `nsin * (1/n)`.

| Case | `simulate` Δ 1 T | analytic LM Δ 1 T | analytic LM Δ 32 T |
|---|---:|---:|---:|
| `base` | −0.5 % | −11.8 % | −6.9 % |
| `ang_oblique` | −0.3 % | −11.1 % | −5.6 % |
| `ang_29` | −0.6 % | −12.3 % | −3.0 % |
| `feat_rough5` | +0.3 % | −13.9 % | −4.9 % |
| `ext_large` | −0.1 % | −10.7 % | −5.3 % |
| `films_48` | −0.3 % | −8.6 % | −3.2 % |
| range over 12 cases | −0.6 … +1.3 % | −8.6 … −16.1 % | −1.4 … −9.0 % |

Two cells regressed in that campaign and the report did not mention them:
`ang_0` +4.8 % and `ang_29` +4.2 % at **16 T** on analytic LM. They are the
only positive analytic cells. *(inference: 16 T is the noisiest thread count
on this host because the process competes with its own SMT siblings; a 4 %
wobble has been seen repeatedly — see §9.6 and §9.2.)*

**B2 — 4-wide AVX2+FMA kernel over four wavelengths**, as measured, i.e.
without the four numerical guards the pre-release review later added.

| Case | `sim` 1 T | `sim` 8 T | `sim` 16 T | `sim` 32 T | `an` 1 T | `fd` 1 T | `fd` 32 T |
|---|---:|---:|---:|---:|---:|---:|---:|
| `base` | −57.9 | −41.3 | −31.2 | −19.9 | −10.5 | −48.9 | −32.8 |
| `wl_1001` | −59.4 | −45.6 | −37.2 | −28.3 | −13.9 | −49.4 | −36.2 |
| `ang_oblique` | −57.6 | −38.2 | −24.2 | −14.0 | −6.1 | −48.2 | −31.1 |
| `ang_29` | −58.1 | −51.4 | −42.1 | −40.5 | −10.2 | −48.4 | −38.9 |
| `mat_metal` | −59.6 | −42.0 | −21.0 | −18.1 | −10.7 | −48.8 | −30.2 |
| `feat_inhomogen` | **−75.6** | **−64.9** | **−59.3** | **−51.1** | −12.4 | −51.7 | −50.3 |
| `films_48` | −55.8 | −42.6 | −31.6 | −25.4 | −12.9 | −48.9 | −40.1 |
| `ext_small` | −57.2 | **+5.2** | −10.1 | **+61.1** | −19.1 | −49.8 | −20.8 |
| `ext_large` | −56.5 | −40.2 | −33.1 | −30.6 | −8.4 | −48.8 | −43.7 |
| `feat_rough5` | +0.6 | −0.1 | +2.2 | −0.2 | +2.2 | +0.3 | −0.7 |
| `wl_61` | −56.5 | −26.5 | **+20.6** | +0.7 | −11.5 | −48.2 | −20.3 |

`ext_small` at 32 T is the regression the reports discuss (24.250 → 39.075 µs,
+61.1 %). `wl_61` at 16 T (+20.6 %) is a second one that the report's table
did not show; it is the same breakdown — a small grid where the AVX2 kernel
finishes so fast that handing the work to 16 threads costs more than the
arithmetic. The published remedy was a serial cut-off of **2048
point-layers** on the AVX2 path (`AVX2_SERIAL_WORK` in
`rust/navette/src/smatrix/synthesis/evaluator.rs` at `eec2453`), which turns
`ext_small` from +61 % into −59 % at 32 T according to `docs/perf/README.md`.

B2's gains track *smoothness*, not stack size: rough stacks (`feat_rough5`)
show no change at all, while fully smooth graded stacks (`feat_inhomogen`)
gain the most — 4.1× at one thread — precisely because the alternating-layer
reuse they cannot use is replaced by vectorised arithmetic.

### 4.5 The 0.12.1 release numbers — documented, not raw

> **Update, 2026-12-23:** measured again with raw data in
> [2026-12-rebench-0.12.1.md](2026-12-rebench-0.12.1.md). This section describes the state before that.

`CHANGELOG.md` (0.12.1) and `docs/perf/README.md` state, for the realistic
case versus 0.12.0 at 1 / 16 / 32 threads:

| | 1 T | 16 T | 32 T |
|---|---|---|---|
| `simulate` | −51 % | −26 % | −21 % |
| refine, analytic | −20 % | −8 % | −6 % |
| refine, FD | −44 % | −34 % | −28 % |

and versus before 0.12 (`07ca063`): −76 / −54 / −44 % on `simulate`,
−52 / −43 / −39 % analytic, −76 / −70 / −60 % FD. Graded layers are called
out at −71 % on `simulate` at one thread.

**There is no raw file for the guarded build.** `history-data/` contains the
unguarded B2 matrix (§4.4) and the B2 `bench_eval` numbers (§5.4), but no
JSONL named after `eec2453`. The only direct measurement of the guard cost in
any source is in the accuracy review: `bench_eval` `simulate` 28.37 → 30.16 µs
on one thread (+6.3 % of wall time, ~2 % of B2's gain on that fixture). §9.5
checks the release table against what *is* measured and finds the 1-thread
rows consistent with a ~12 % loss of the unguarded gain, which is what "costs
about 15 % of B2's gain" is describing.

### 4.6 Earlier eras (before the 0.12 campaign)

Kept because later decisions lean on them, not because they are part of the
0.12 story.

| Effort | Where | Measured | Source |
|---|---|---|---|
| R5.3: `Solver::new` was 2.2–2.5 ms of a 4.3–4.8 ms `core_engine` call; the index cache became one flat wav-major buffer (2 allocations instead of ~40 000) | 0.6.14, `c111192` | led to the `core_engine` scaling table | `CHANGELOG.md` §0.6.14 |
| R5.2: the per-point derive pass splits across the pool | 0.6.15, `aed1f53` | rigorous 12-channel request at 20 000 points 2.387 → 1.684 ms (1.42×), at 60 000 points 6.977 → 4.022 ms (1.73×); photometry 1.03–1.14× | `CHANGELOG.md` §0.6.15 |
| R5.1: batch unweave | 0.6.13, `e030d9c` | "what the batch unweave was actually spending" — no table kept | `CHANGELOG.md` §0.6.13 |
| LM cost breakdown | 0.8.1, `d011ab3` | analytic LM: `eval_share` 16.3–58.3 % of wall time across 11 cases (one phase case is all evaluation), the rest QR/assembly | `history-data/benches__lm_breakdown.json` |
| LM pool sized by work, cached per LM | 0.10, `3f50bcf`, `f72f8d1` | no standalone numbers; the `in_lm_pool` mechanism later shows up in pass 2 (`c3_dep_al`) | commit messages, `lsq/pool.rs` |
| two-slope thickness Jacobian, shared s/p field build | 0.10, `f8c55ef` | no numbers kept | commit message |
| Backside speed | pre-0.10 | legacy 0.549 → 0.504 ms; backside-only 0.311 ms; full 0.587 ms (60 reps) | `history-data/benches__backside_speed_*.json` |
| Basin vs LM vs scipy backends | 0.7.27, `603c699`, recorded `ac4663d` | 10 cases × 7 backends × 2 Jacobian modes, 21 reps each; **2-core Linux box**, so timings are not comparable with any Windows number here | `history-data/benches__basin_backends.json` |

---

## 5. Solution paths, problem by problem

Each subsection is: the question, the hypothesis, what was tried, what came
out, the decision, and what came next (including the dead ends).

### 5.1 The eval-slowdown investigation: was 0.11 slower than 0.10? (rebench, 326 runs)

**Question.** `docs/plans/release_0_12_plan.md` §4 carried a line, added with
the plan in `45c1a3e`, that `simulate` had regressed about 5 % from 0.10 to
0.11, and asked for a rebench and a bisect if it persisted.

**Hypothesis.** The report's first job was to find the claim's origin. It did:
exactly one place in the repository, `docs/plans/release_0_12_plan.md:93`, and
**no recorded benchmark behind it**. The only committed `simulate` artefact is
`history-data/benches__eval_baseline.json` — 0.8.1 / `366b75bc`, 2026-11-13,
39.508 µs, best-of 5 × inner 50, no warm-up — whose own note says cross-machine
comparison is meaningless.

**Experiment.** Eight release builds with the same toolchain (3 targets + 5
bisect commits), all profile-identical, driven by
`history-data/rebench-harness__rebench_simulate.py`: warm-up blocks, then 15–31
blocks of `inner` calls, best block mean, every run printing merit and bit
pattern. Campaigns: 24 interleaved quiet default rounds, 16 loaded default
rounds, 9–12 pinned rounds at N = 1/2/4/8/16/32, 8-round focus samples, an
18-run sample of the unmodified `bench_eval.py`, and the bisect. 326 process
runs, all exit 0; 308 harness records and 18 `bench_eval` records, every one
with merit `62003.290659837934` / `46dc154d6946ee40`.

**Result.** The 5 % does not reproduce:

| Sample | 0.11 / 0.10 |
|---|---:|
| 24 quiet default rounds (31 blocks × 50) | +1.98 % floor, +1.92 % paired median |
| 16 loaded default rounds | +1.38 % floor, +1.55 % paired median |
| unmodified `bench_eval`, 6 runs/ref | +1.31, +9.16, +2.11, +2.65, +2.24, +5.96 % (median +2.44 %) |
| pinned N = 1 | **+0.16 %** |
| pinned N = 2 / 4 / 8 / 16 / 32 | +2.60 / +1.03 / +2.33 / +2.75 / +2.45 % |

A single `bench_eval` run can show 5 %; the same binaries show 1.3 % on the
next. The reproducible part is a **~2 % parallel-only gap**: zero on one
thread, ~2–2.8 % at 8/16/32.

**Bisect.** At N = 8: `7abe705` −0.41 % (faster than 0.10.0), `d9faa79`
+0.17 %, `c9e964d` +0.27 %, `2d748b0` +1.27 %, **`300c170` +1.99 %**, 0.11.0
+2.4…2.7 %. Non-monotonic, and `300c170` introduces no `simulate` source
change — the rebench report verified `SmatrixContext::simulate`,
`simulate_env`, `simulate_inner`, `DesignStack::solver_arrays`, the PyO3
binding and the whole `smatrix/solver.rs` are byte-identical between 0.10 and
0.11 (excerpts saved as `rebench__eval_010/011.txt`,
`rebench__sa_010/011.txt`, `rebench__sim_*.txt`, `rebench__pysim_*.txt`,
`rebench__simulate_inner_both.txt`).

**What changed at `300c170`.** PE/PDB inspection of all eight DLLs: `.text`
`0x703949` → `0x726A79` (+69 KB), `.rdata` +12 KB, and `.data` `0x11860` →
`0x118E0` (+128 B, PyO3 metadata for the new interlayer types), which shifts
every mimalloc global by `+0x80`
(`history-data/forensics__inspect_pdb.py`). The signed step is confined to the
parallel path.

**Decision / follow-up.** The plan's line was rewritten to the measured
+0.16 % at one thread / ~+2 % parallel-only, and the attribution to `300c170`
is explicitly recorded as a hypothesis, not proven. The forensics report
ranked code layout first (LTO single-CGU re-alignment of rayon and mimalloc
hot paths) and `.data` set-conflicts second.

**The ranked hypotheses, and where each stands now.** The forensics report
(`2026-12-forensics.md` §1.2) ranked three causes for the residual and named a
cheap test for each. This is the only place in the 0.12 record where a
performance question was answered with binary inspection rather than timing.

| Rank | Hypothesis | Cheap test proposed | Status after the rebench data |
|---|---|---|---|
| 1 | Code-layout shift in the parallel runtime paths (rayon `WorkerThread`/`Sleep::tickle`/`crossbeam-deque` steal, mimalloc cross-thread free) under `lto = true, codegen-units = 1`; +69 KB of `.text` at `300c170` moves 64-byte fetch windows on a Zen 3 4K-entry op cache | rebuild `7abe705` and `300c170` with `-C llvm-args=-align-all-functions=5 -C llvm-args=-align-all-blocks=5` | **strongly supported**, though the documented run used a plain forced-alignment rebuild rather than that exact flag pair: the gap collapses to 0.0 % at N = 8 and 2.8 % → 1.0 % at N = 16 (`rebench__align_8.jsonl`, `rebench__align_16.jsonl`) |
| 2 | `.data` shift (`0x11860` → `0x118E0`) changing L1D-set / 4 KB aliasing between mimalloc and rayon globals | add a 128-byte `#[used]` pad to `7abe705` and re-measure | **still open**. PDB inspection weakened it (`0x80` is line-aligned, so the 64-byte-relative offsets did not change) and it cannot explain `2d748b0` (+1.27 % with `.data` unchanged); the pad experiment was never run |
| 3 | Whole-program LTO inlining drift in rayon's `bridge_producer_consumer` / `collect` glue | compare symbol sizes and instruction counts for the `simulate_inner` instantiation | **untested, and narrowed**: N = 1 parity (155.47 / 154.96 / 155.38 µs) rules out any change to the per-point body or `solver_arrays`; only multi-thread split/join glue could be affected |

Ruled out on code evidence, not timing: struct growth or extra clones in
`DesignStack` / `SpanRecipe` / `LayerSpec` / `SmatrixContext` / `SimCurves`
(zero new fields; `material_bounds` landed in `937316e`, *before* the fastest
ref), the ndarray bump, a serial prologue/epilogue regression, and a mimalloc
version change.

**Relation to the 0.12 performance passes.** This investigation is the
prelude to them, and it set three things the later work inherited. First, it
established the measurement discipline the passes then used: interleaved
rounds, best-block means, `RAYON_NUM_THREADS` pinned for every claim about
scaling, and the merit fingerprint checked on every run so a timing comparison
could not silently become a different-problem comparison (§2.3). Second, it
turned "~5 % regression" into "~2 % parallel-only, first visible at a commit
with no `simulate` change", which is why the passes never tried to recover it
by editing the solver and instead attacked the parallel granularity itself —
the forensics report's own bottom line was that fixing per-point allocation
churn and granularity would dwarf a 2 % layout sensitivity, and B1/P7 (reuse
`s_left`, fewer per-point allocations) is that prediction being cashed in
(§5.4, §5.5). Third, it is the origin of the "aligned builds" convention. Because a
build-level knob moved a 2.8 % gap, pass 2 put forced code alignment into its
methodology line — `-C llvm-args=-align-all-functions=6
-C llvm-args=-align-all-nofallthru-blocks=5`, not the exact `=5` pair §1.2 of
the forensics report had proposed — and every pass-2 stage is an aligned build
(`base_al`, `c1_al` …), with *"eliminating the ~2–3 % code-layout artifact
identified in `D:
avette_rebench\REPORT.md`"* as the stated reason
(`2026-12-pass2.md`). That is why §4.2 and the pass-2 report quote only
aligned numbers and why the aligned/un-aligned distinction had to be recorded
in §2.3 and §9.6 instead of being left implicit.

**Dead ends and near-misses.**

* The 12-round high-load sample is the only one that reached "~5 %"
  (+2.93 % floor, +5.06 % paired median, range −0.03…+12.38 %); it was
  overwritten by the 16-round sample. Do not resurrect it.
* The ndarray 0.15 → 0.16.1 bump was a plausible culprit (`c9e964d`) and is
  ruled out directly: it measures like 0.10 (+0.27 %), and `simulate_inner`
  does not use ndarray.
* The forced-alignment rebuilds exist in the data
  (`rebench__align_8.jsonl`, `rebench__align_16.jsonl`): at N = 8, `7abe705`
  43.39 µs and `300c170` 44.39 µs, but the *aligned* rebuilds are 43.72 and
  43.73 µs — the gap collapses to 0.0 %. At 16 T it shrinks from 2.8 % to
  1.0 %. That is the strongest single piece of evidence that the step is
  layout, not work. *(The rebench report text does not discuss this
  experiment; only the raw files and the `docs/perf/README.md` "Noise"
  paragraph do.)*
* Structural hypotheses were all refuted on evidence: no struct grew a field
  in `SmatrixContext`/`SimCurves`/`LayerSpec`, `material_bounds` landed
  *before* the fast commit, `mimalloc` did not change version, and N = 1 shows
  no step (`2026-12-forensics.md` §1.2).

### 5.2 Forensics: nine proposals, one too-optimistic forecast

**Question.** Where does `simulate` actually spend its time, and what would a
fast implementation look like?

**Hypothesis / experiment.** A read-only code review plus the rebench data
produced nine proposals with expected gains (`2026-12-forensics.md` §2):

| # | Idea | Forecast | Bit-exact risk |
|---|---|---|---|
| P1 | Kill per-point `n_slice`/`inv_n_slice` `Vec`s, hoist `1/n`, `n_par == 0` path, `Arc` axes on the context | 20–35 % parallel, 10–15 % at 1 T | zero |
| P2 | Adaptive thread count / task granularity in `simulate_inner` and `Solver::solve` | 20–30 % at 32 T (41.6 → ≤30 µs) | zero |
| P3 | Inner-loop math fast paths: `norm_sqr` guard, `csqrt_fast` real path, `cexp_fast` lossless path, drop `(1,0)` multiplies | 15–30 % | zero |
| P4 | Cache `n`/`1/n` across LM iterations, drop the per-eval `DesignStack::clone()` | 15–30 % on LM | zero |
| P5 | Thread-local scratch in `deposit_row` / field build / needle operator | 15–25 % on Jacobian and needle | zero |
| P6 | Merit/misc: stop materialising `solver_arrays` for `n_layers`, pre-index targets | 5–15 % on `merit_only` | zero |
| P7 | Pass `cos_theta` into the dual solver, reuse `ys_next` for `beta` | 4–8 % | medium (1 ULP) |
| P8 | PyO3 boundary: skip `py.detach` on tiny serial calls | 1–3 % | zero |
| P9 | 4-wide AVX2 SIMD across wavelengths | 2–3.5× on inner compute | high |

The closing recommendation was P1, P2 and P3 first, expecting **−45…−60 %** on
`bench_eval` at 32 threads (38–42 µs → 16–22 µs).

**Result.** The forecast was wrong by about 3× at the default thread count.
Two reasons, both documented after the fact:

1. Most of the wall time at 16–32 threads is not arithmetic. The report's own
   numbers say 68 % (N = 16) to 88 % (N = 32) of wall time is rayon wake,
   steal, latch and cross-thread `mimalloc` traffic. An allocation removal
   inside the point loop therefore cannot recover it.
2. `mimalloc` already made the per-point `Vec`s cheap (`2026-12-pass2.md` §1):
   ~5 % at 1 T for P1, not 10–15 %.

**Decision / follow-up.** All of P1–P4 were implemented as pass 1. P5, P7, P8
and P9 were carried forward; P5 became pass-2 `c3_dep_al` and pass-3
`0000f70`, P7 was measured and rejected (§5.4), P8 was never measured, P9
became B2. The forecast is kept in the repository deliberately
(`docs/perf/README.md`: "its 45 to 60 % forecast was too high") as a
calibration point.

### 5.3 Pass 1 / item 5 (`db7c08a`): what the first four proposals bought

**Hypothesis.** P1 + P2 + P3 + P4, all bit-exact, should cut `bench_eval`
`simulate` by roughly half.

**Experiment.** Five cumulative release builds (baseline, P1, P1+P2, P1–P3,
P1–P4), six interleaved rounds, four thread counts, 11 blocks × 120 calls per
process, plus a 2-iteration `refine_thicknesses`. Every process also recorded
merit, merit fingerprint, residual SHA-256, refine merit fingerprint and
refine thickness SHA-256.

**What each piece did** (details from `2026-12-pass1-item5.md`):

* **P1** materialises complex wavelength-major indices and reciprocals once
  per sweep, keeps the public flat `f64` layout, collects merit-only points
  directly, and unzips derivative rows by index. It deliberately did **not**
  add a persistent axis cache on the context: the context's axes are mutable,
  including in staged synthesis, so a cache would need an API or invalidation
  change. (Design decision, still open — §10.)
* **P2** is the Rayon rule that survived all three passes: below 512
  point-layers, or for one point or one rayon thread, sweep serially;
  otherwise stay in the caller's pool with a minimum split of
  `ceil(96 / layers)`, capped so a wide pool gets about two batches per
  worker. A fixed minimum split and a separate capped-pool prototype both
  regressed the default case and were dropped (§5.3 dead ends).
* **P3** implemented two of the four bit-exact math paths: a real `sqrt` for
  positive real arguments up to `f64::MAX / 2` with the signed-zero sign
  preserved, and the lossless `cexp` path returning `sin_cos` directly. It
  **kept** the p-admittance `hypot` (a squared comparison can round
  differently near the cutoff) and **kept** the `(1, +0)` complex products
  (multiplying can flip a negative imaginary zero and can propagate NaN when a
  component is infinite). Both were revisited later: the `hypot` was replaced
  in pass 2 `c1_al` by an `\|re\|,\|im\| < EPS_COS` short-circuit, and the `(1,0)`
  products were removed by the `rtype == 0` fast path in the same commit.
* **P4** sizes LM from the stack's layer count instead of materialising
  solver arrays; it also stopped one throwaway `solver_arrays()` per
  refinement.

**Result.** −16.2 / −4.8 / −10.0 / −0.9 % on `simulate` and −5.7 / −0.2 /
−3.7 / +2.4 % on the short refinement (§4.1). All 120 processes matched the
same five fingerprints, the needle digest, and the three differential tests on
each of the five snapshots.

**Dead ends.**

* **Previews were misleading.** Three preview runs under high host load are
  preserved. `history-data/item5__preview-adaptive.txt` shows the first
  adaptive-P2 prototype at 1 T as 164.271 → 177.993 µs (a *9 % regression* in
  the preview) and at 32 T 49.456 → 47.886 µs; the final six-round campaign
  showed −16.2 % at 1 T. Nothing about the code changed between them except
  the P2 rule.
* **The fixed-minimum-split P2 really did regress the default case, twice.**
  `history-data/item5__preview-revised-p2.txt`: 1 T 156.595 → 137.287 µs
  (good) but default 41.938 → **82.125 µs (+96 %)**.
  `history-data/item5__preview-workspace.txt` with the whole workspace:
  default 44.698 → **86.361 µs (+93 %)**. That is why the final rule caps the
  split by `points / threads / 2` instead of using a fixed minimum. The lesson
  recorded in the plan: "a fixed minimum split size regressed the default
  32-thread run".
* **P4's +0.5 % at 1 T** is not a regression: P4 changes setup for
  refinement, and the `simulate` differences at that stage are run-to-run.

**Follow-up.** The report's own next step: "profile derivative row allocation
before considering scratch reuse within a refinement call" — which is what
pass 2 `c3_dep_al` did.

### 5.4 Pass 2 (`opticsWolf/perf-pass2`): profiling, five commits, B1/B2

**Question.** Pass 1 gained 10 % at 1 T and nothing at 32 T. Why, and what is
left?

**Hypothesis / profiling.** A small instrumented LTO crate
(`history-data/pass2__prof_main.rs`) timed the sub-phases at `db7c08a` (1 T):
`solver_arrays` 0.66 µs, `inv_n_cache` 0.89 µs, `stack.clone` 0.29 µs,
`spec.residuals`/`spec.merit` 1.15/1.38 µs, **pure serial dual solve
~123–179 µs (≈95 %)**, prologue+epilogue ~5.8 µs (≈4.5 %), and
`simulate_with_deposits` ≈ 3× `simulate`. Conclusions:

* P1 was small because mimalloc already made those allocations cheap.
* P2 did not fix the 32-thread cliff on `bench_eval`: for `points = 122`,
  `layers = 14`, `threads = 32` the rule evaluates to
  `96.div_ceil(14).min((122/32/2).max(1)) = 7.min(1) = 1`, i.e. it degenerates
  to the naive split. (Verified in the code at `eec2453`; the formula is
  unchanged from pass 1.)
* The remaining cost is inside the coherent-block solve and inside the LM
  path, not in allocation.

**Five bit-exact commits** (all with the merit, residual, refine-merit,
refine-thickness, needle and differential fingerprints unchanged):

| Commit | Change |
|---|---|
| `01d3b62` (`c1_al`) | p-pol admittance short-circuit (`\|re\| < EPS_COS && \|im\| < EPS_COS` before `hypot`) + smooth-interface (`rtype == 0`) fast path that removes eight `(1, 0)` complex multiplies per interface |
| `305860b` (`c2_compact_al`) | intensity-only compact sweep: `[f64; 4]` (32 B/point) instead of the 192 B `Pt` (2 × `BlockResult`), 6× less MESI traffic; a static `OnceLock` `ONE_F64` `Arc`; in-place roughness application |
| `409df1e` (`c3_dep_al`) | per-thread `FieldsScratch` + `FieldsView` via `map_init` in `deposit_row_into`; flat deposit buffer via `par_chunks_mut` + `from_flat_rows`; trailing `evaluate_merit` moved inside `in_lm_pool` |
| `2e30148` (`c4_norm_al`) | bit-exact normal-incidence symmetry: at `sin θ == 0` with passive media, `cos == (1, +0)`, `y_s == y_p == n`, so s and p are one solve |
| `6b35bdf` (`c5_al`) | shared `Arc<CachedSolverBase>` (`n_stack_cache`, `inv_n_cache`, metadata) across LM residuals and `ThicknessJacobian`, removing `DesignStack::clone()` and `1/n` rebuilds; precomputed `flat_rows`; normal-incidence slope mirroring in deposits |

**Result.** §4.2: −29.7 / −19.9 / −16.7 / −12.4 % on `simulate` and −30.2 /
−15.6 / −26.0 / −29.6 % on refinement, *aligned builds*, all fingerprints
identical. The normal-incidence path is the biggest single win of the pass on
1 T (−22.4 % of the −29.7 %); the compact sweep is the only thing that helps
8–32 T.

**Dead ends.**

* **A per-call capped 16-thread pool inside `with_solve_grid`.** Measured as
  `c2_al` and reverted before committing: 32 T `simulate` 39.360 → 39.621 µs
  (+0.7 %, no win) even though `RAYON_NUM_THREADS = 16` gives 32.84 µs on the
  same fixture. Two pools (32 global + 16 new = 48 OS threads) plus
  `pool.install`'s extra latch wakeup ate the benefit on a 30 µs call. It did
  cut refinement at 32 T by 6.3 % (707.70 → 662.85 µs), which is why the
  *good* part of the idea — keeping the trailing merit evaluation inside
  `in_lm_pool` — was captured separately in `c3_dep_al`.
* **B1 with P7.** The first B1 patch
  (`history-data/pass2__proposal_b1_p7_and_sleft.patch`) bundled the `s_left`
  reuse with P7 (precomputed `cos_theta`, `ys_next` reuse for `beta`).
  Measured on `bench_eval` against `c5_al`: `simulate` −0.89 / +2.83 / −1.77 /
  +0.63 % at 1/8/16/32 T — i.e. **P7 is noise on `simulate`** — while
  refinement gained −11.7 / −7.2 / −6.1 / −9.7 %. But the bundle moved merit
  to `62003.29065983791 / 43dc154d6946ee40`. The P7 part was dropped: gain not
  worth breaking bit-exactness. What remained is the pass-3 B1.

**Follow-up / birth of B2.** The same campaign prototyped a 4-wide AVX2+FMA
SoA kernel (`history-data/pass2__proposal_b2_avx2_simd.patch`):
`bench_eval` `simulate` 92.37 → 29.04 µs at 1 T (**3.18×**), −19.4 % at 8 T,
−12.9 % at 16 T, −15.3 % at 32 T; refinement −31.0 / −16.3 / −18.1 / −16.9 %.
Merit `62003.29065983721 / e2db154d6946ee40` (abs 7.28e-10, rel 1.17e-14),
residual max abs 1.02e-12, thicknesses max abs 1.08e-12 nm. The
recommendation was to take it either as an opt-in SIMD mode or with a
deliberate re-pin. The observation that mattered for 0.12.1: at 1 T the AVX2
kernel is **faster than 32 threads without it** (29.0 vs 35.7 µs), so a higher
serial cut-off would remove the 32-thread cliff on small fixtures altogether.

**Deferred.** Both B1 and B2 shipped in 0.12.0 as *patches in the tree*, not
as code: 0.12.0 had a bit-exactness promise it was not willing to break, and
the notes say so (`docs/perf/README.md`, "B1 and B2: applied in 0.12.1").

### 5.5 Pass 3 (`e32579d`): the matrix, and where pass 2's gains lived

**Question.** Pass 2 was measured on `bench_eval` (61 λ, 0°/30°, lossless) and
`bench_refold` (3 λ, 0°). What happens on realistic work?

**Experiment.** Two new harness pieces, both in the repository at `30eeaa9`:

* `validation/benches/synthesis/bench_conditions.py`, the 17-case fractional
  matrix of §2.2, measuring `simulate`, `simulate+merit`, analytic
  `refine_thicknesses_report` (3 iterations) and FD refinement.
* `validation/regression/synthesis/test_oblique_and_normal_pin.py`, three
  digests recorded from `db7c08a` *before* any pass-3 edit:
  `oblique_0_35_60` `eeaaa965…`, `oblique_rough_metal` `51e8880b…`,
  `normal_rough_absorbing` `4da71a03…`.

Then a 4-way baseline comparison (`07ca063`, `db7c08a`, `c586130`, and the
in-progress pass-3 build) over the whole matrix.

**Result 1 — where pass 2's gains held.** Recomputed from
`history-data/pass3__matrix_baseline.jsonl` (matching pass3 §2 exactly):

| Case | pass-2 `simulate` Δ (1 T) | pass-2 analytic Δ |
|---|---:|---:|
| `ang_0` (100 % normal incidence) | −52.5 % | −46.8 % |
| `base` (20 % normal) | −16.2 % | −15.5 % (1 T), −5.1 % (16 T), −5.5 % (32 T) |
| `ang_oblique` (0 % normal) | −8.1 % | −8.0 % (1 T), **+0.9 %** (16 T) |
| `ext_large` (0 % normal, 48 films) | −6.6 % | −5.8 % (1 T), **+4.1 %** (32 T) |

So pass 2 was, to a first approximation, a normal-incidence story plus a
modest constant. On oblique-only work it was close to nothing, and on the
largest case it *regressed* analytic refinement in parallel because the
zero-copy deposit copy/transpose was a serial bottleneck at 32 T (pass3 §2).

**Result 2 — where the time actually goes on a big case.** Serial strided
Householder QR: on `ext_large` (`m = 12 012`, `n = 48`) about 50 ms of 88 ms at
16/32 T (>55 % of analytic LM wall time) walking a row-major Jacobian
column-by-column with stride `8n` bytes. `CurveDeposits::from_flat_rows` plus
serial `assemble_jacobian` copied 4.6 MB back to thread 0. And with realistic
dispersive weakly absorbing indices, the per-layer `csqrt_fast` misses its
real-positive fast path and calls `libm::hypot` on every layer, while
alternating H/L stacks recompute the same `cos θ`, admittances and reversed
Fresnel amplitudes 22–46 times per point.

**Five commits, all bit-exact over the whole matrix, all four thread counts,
all pins:**

| Commit | Change | Measured effect (aligned, vs previous commit) |
|---|---|---|
| `19266d5` | column-major + parallel Householder QR: transpose `J` into a reusable column-major `qrj`, reflect disjoint trailing columns in parallel with the exact ascending `i in k..rows` summation order | analytic LM at 8/16/32 T: `base` −30.6 / −33.0 / −28.4 %, `ang_29` −34.0 / −36.6 / −36.3 %, `films_48` −47.6 / −52.0 / −48.8 %, `ext_large` −53.0 / −53.3 / −51.9 %. At 1 T only −4.2 % median (a parallel-only win) |
| `56d6902` | zero-copy flat `CurveDeposits` (no transpose alloc/copy) + parallel `assemble_jacobian` | analytic LM at 8/16/32 T: `ang_29` −6.6 / −6.4 / −11.9 %, `wl_1001` −5.8 / −3.9 / −3.8 %, `films_48` −5.0 / −4.0 / −0.5 % |
| `235664d` | per-(angle, λ) `LmOpticsCache` in `CachedSolverBase`: thickness-invariant `cos θ`, flux ratios and smooth Fresnel `(r12, t12, t21)` computed once per LM solve, capped at 500 k point-layers | FD LM at 1/8/16/32 T: `base` −48.8 / −44.2 / −40.7 / −26.1 %, `ang_oblique` −51.3 / −47.9 / −41.6 / −26.1 %, `films_48` −48.7 / −46.3 / −41.5 / −30.9 %; analytic LM −16…−21 % at 1 T |
| `0000f70` | shared admittances and roughness factors in `FieldsScratch::with_dual_fields`: carry `y_curr` across interfaces (halving p-pol `n / cos`), one roughness computation for s and p, no redundant `S4` clears | analytic LM: `feat_rough4` −5.1 % (1 T), −2.5 % (16 T), −2.8 % (32 T); `feat_rough5` −3.2 % (1 T), −3.7 % (16 T); `base` −2.6 % (1 T), −3.3 % (16 T) |
| `e32579d` | 1-step alternating-layer `cos`/admittance/Fresnel reuse: a zero-alloc register cache for reversed interfaces `H→L→H`, skipping `csqrt_fast`/`hypot`, `n/cos` and `den.recip()` when `n_next == n_prev` | `simulate` at 1/8/16/32 T: `base` −41.2 / −35.7 / −26.4 / −17.5 %, `ang_oblique` −43.9 / −36.7 / −23.3 / −15.7 %, `ang_29` −43.6 / −41.3 / −38.0 / −29.6 %, `ext_large` −46.7 / −42.8 / −32.5 / −14.4 %; analytic LM a further −5…−9 % |

**Verified per-commit attribution.** The incremental campaign files
(`history-data/pass3__p3_c1.jsonl` … `pass3__p3_c5.jsonl`) reproduce those
effects and expose two things the report's table does not spell out:

* The `simulate` deltas for `19266d5` and `56d6902` are noise (median +0.13 %
  and +0.09 % over all cases and thread counts). The QR work is an LM change,
  not a `simulate` change, as expected.
* The largest `simulate` step before the alternating reuse is zero: `p3_c4`
  (`0000f70`) moves `simulate` by a median of +0.16 %, with individual cells
  from −9.5 % to +5.2 %. It is an LM change too.

**Result 3 — the new matrix numbers** (§4.3): −51.3 / −46.6 / −41.7 / −30.5 %
on `simulate` for the baseline case versus pre-0.12, −38.3 / −46.3 / −40.8 /
−33.5 % analytic, −57.1 / −57.4 / −53.7 / −43.8 % FD.

**Rejected experiment.** Coarser Rayon tasks (`WORK_PER_TASK = 384`) plus a
parallel `inv_n_cache`: median `simulate` **+7.6 %**, up to **+120 %**
(`wl_61`, 32 T), +31 % median at 32 T, and analytic +1.7 % median with
`ext_small` at 8 T **+113 %**. Cause: load imbalance between fast
normal-incidence and slow oblique points, plus an extra barrier for the
reciprocal cache. Reverted (`history-data/pass3__p3_c3.jsonl`).

**Dead end worth naming.** The recommendation after pass 3 repeats the pass-2
observation: at 1 T the AVX2 kernel (29.0 µs) is *faster* than 32 threads
without it (35.7 µs). Any fix that only improves threading is racing a serial
kernel that is already better.

### 5.6 Ship or defer: 0.12.0 → 0.12.1

**Decision at the end of 0.12.0.** Take the five bit-exact commits (they
shipped in 0.12.0), keep B1 and B2 as patches, decide later. The reason is in
the 0.12.1 CHANGELOG: both change results in the last bits, and 0.12.0 was a
feature release with a bit-exactness promise.

**What changed the decision.** Two things, both in the data:

1. B2 is 3.2× at one thread and still 13–19 % in parallel on `bench_eval`, and
   −30…−51 % on large realistic grids — by far the largest remaining win.
2. Raising the AVX2 serial cut-off to ~2 000 point-layers removes the only
   regression (tiny grids at many threads) without giving up the 1 T win,
   because at that point serial AVX2 is already the fastest configuration.

**What shipped (`6ea46f5`).** B2 with runtime AVX2+FMA detection
(`partition.is_none() && is_x86_feature_detected!("avx2") && …("fma")`),
scalar fallback for rough and partitioned stacks, serial below
`AVX2_SERIAL_WORK = 2048` point-layers; B1 as `s_left` reuse only (no P7);
re-recorded pins and bench fingerprint; `CHANGELOG`, `README`,
`docs/perf/README.md` updated. The commit touched `coherent_block.rs`
(422 changed lines), `evaluator.rs` (231), the two pin files, and the version
sites.

**Then this happened.** The pre-release accuracy review (§5.7) rejected the
release as-is, a guard patch was applied (`eec2453`), pins were re-recorded
again, and `v0.12.1` is tagged at the merge `67d5094`.

### 5.7 The pre-release accuracy review: four defects, one wrong attribution

**Question.** Does B2 actually compute the same physics as B1 and 0.12.0, or
only the same bits on the fixtures we happen to test?

**Method.** A 60-digit `mpmath` Redheffer S-matrix reference, an independent
IEEE-754 + `math.fma` emulator that reproduces the compiled AVX2 binary to
0.000e+00 (0 ULPs), and 25 conditions across Brewster/pseudo-Brewster,
grazing, TIR, frustrated TIR, SPR, thick absorbers, AR coatings, Bragg
mirrors and Fabry-Perot filters, on non-multiple-of-4 wavelength grids (5, 13,
21 wavelengths).

**Findings** (worst measured effect, unpatched `6ea46f5`):

| # | Severity | Defect | Worst measured | After the patch |
|---|---|---|---|---|
| 1 | High | catastrophic cancellation in AVX2 `csqrt_forward` (`sqrt((mag ± vr)/2)` with `\|vi\| << \|vr\|`, unscaled `vr² + vi²`) | 1.14e-6 absolute error in T on a 10 µm `k = 1e-8` film at 60°; **Rs = 1.00000000012 > 1 and Ts = −1.2e-10** under TIR into a `k = 1e-10` substrate (173 % relative); 4.39e-13 on the 3-layer test; 5.4e-13 on SPR Ag; 1e-6 AVX2-vs-tail discontinuity; LM gain ratio ρ = 39.86 | 3.33e-16, 2.67e-15, 2.63e-14; ρ = 1.105 |
| 2 | High | missing `EPS_COS = 1e-12` clamp on `cos` in the p-polarisation admittance `n / cos` | `Rp`/`Tp` = **NaN** on AVX2 lanes at an exact critical angle (`n0=1.5`, `n=1.0`, `θ = arcsin(1/1.5)`) and at `sin θ = 1` | finite, matches 0.12.0's regularisation |
| 3 | Medium | missing `1e-15` flux-factor floor in finalize | negative `Ts` leaks to the output (`−1.2e-10` under TIR); `Inf`/`NaN` if `Re(y_first) ≤ 1e-15` | matches the scalar `finalize` bit for bit |
| 4 | Low-Med | missing `LOG_MIN_SQ = 1e-200` denominator floor in `crecip` | `0/0 = NaN` on an exact lossless resonance pole or degenerate admittance | guarded like the scalar path |

**The attribution correction.** The 4.386e-13 drift in
`the_deposits_do_not_disturb_the_simulated_curves` had been attributed in the
commit message and a test comment to FMA contraction. The ablation shows FMA
alone contributes 9.99e-16 and *improves* accuracy against mpmath; toggling
the naive `csqrt` alone reproduces 4.379e-13 of the 4.386e-13. The commit that
introduced B2 therefore carried a wrong explanation, and the review says so.

**The patch.** ~60 net lines in `coherent_block.rs`: a scaled,
cancellation-free `csqrt_forward` (larger component first, smaller by
division), a `yp_admittance` with the `EPS_COS` clamp, `flux_fwd_x4` with the
1e-15 floor, and a `LOG_MIN_SQ` floor in `crecip`. That is exactly what
shipped in `eec2453` (verified against the diff).

**Cost and consequence.** `bench_eval` `simulate` 28.37 → 30.16 µs (+6.3 % wall
time on that fixture), `the_deposits…` worst |dR|,|dT| 4.386e-13 → 2.665e-15,
`stack3` 4.386e-13 → 2.665e-15 (165× better), SPR Ag 5.43e-13 → 2.63e-14
(slightly better than 0.12.0). Only `oblique_0_35_60` had to be re-pinned
again (`c4f0147c…` → `b5893284…`), because that digest had absorbed the
cancellation error; the bench fingerprint and the other two oblique digests
did not move.

### 5.8 The `lm_check.py` Basin parity failure

**Symptom.** `validation/review/lm_check.py` part F failed thickness parity
(`≤ 1e-4 nm`) on 0.12.1: Linux `basin_trf/analytic` 1.182e-4 nm, Windows
1.038e-4 nm, with scipy's answer moving from 6.2e-5 to 1.25e-4 nm on film 2.

**Investigation.** The Rust solvers did not move: `trf/analytic` and `trf/fd`
differ from 0.12.0 by 2.5e-8 and 7.5e-8 nm, and `basin_trf` agrees with `trf`.
What moved was **scipy**. The valley along film 2 is strictly quadratic at the
bound (`Δcost/c0 = 4.37e-5 · d2²`), so the `ftol = 1e-12` indistinguishability
radius is `d2 ≤ 1.51e-4 nm`. scipy's default 2-point forward differences on
`cost ≈ 9097` have gradient noise ~1.3e-4, which equals the true gradient at
`d2 ≈ 1.6e-4 nm`; a 4e-14 residual shift anywhere in the engine moves where
scipy stops inside that interval. With `jac="3-point"`, scipy lands at
9.98e-7 nm and agrees with `basin_trf` to 2.6e-5 nm.

**Decision.** Test artefact, not an engine defect. `lm_check.py` now uses
central differences for its scipy reference (shipped in `eec2453`), and the
CHANGELOG records why.

**Why it belongs in a performance history.** Because it is the clearest
example of the general hazard this cycle kept hitting: a 1e-14 numerical
change, from a *faster* code path, moved an oracle that was never sensitive
enough to be an oracle. The B2 defects (§5.7) are the same hazard with real
consequences.

### 5.9 The `eval`-phase / evaluation-cost thread

There is no artefact in this repository or in the two data folders titled
"eval slowdown". What exists is three separate things that the name could
mean, and they point in different directions:

1. **The `bench_eval.py` `eval` phase.** `bench_eval` times four phases
   separately and states in its own docstring that `eval` is *not* the sum of
   `assemble + simulate + merit_only` (allocate/solve/free in a tight loop
   measures ~1.7× the separately-measured phases). On the rebench sample
   (`history-data/rebench__bench_eval_defaults.jsonl`, medians of 6 runs
   each): `assemble` 75.12 / 76.50 / 77.48 µs, `simulate` 37.87 / 39.33 /
   38.12 µs, `eval` 245.21 / 242.30 / 242.48 µs for 0.10.0 / 0.11.0 / head.
   **`eval` is flat while `simulate` is +3.9 %** — a whole-call metric cannot
   see a 1 µs solve change, which is why the rebench had to time `simulate`
   directly.
2. **The evaluation share inside LM.** `bench_lm_breakdown.py` (0.8.1,
   `d011ab3`) measured, per LM iteration, how much of the wall time is
   evaluation versus the solver's own work: `eval_share` ranges 16.3–58.3 %
   across 11 of its 12 cases, i.e. **42–84 % of analytic LM time was not
   evaluation**. The twelfth case (`phase_PDts`, a phase-demand case with no
   analytic Jacobian) reports 2.19, which says its LM loop is entirely
   evaluation; the per-call timing over-counts relative to loop wall time, so
   read it as "no solver work left to save"
   (`history-data/benches__lm_breakdown.json`). That is the finding that
   justified pass 3's QR and Jacobian-assembly work, and it is confirmed
   there: parallel QR alone took 28–53 % off analytic LM.
3. **A trailing `evaluate_merit` outside the LM pool.** Pass 2 found that
   `refine_thicknesses_report`'s final merit ran outside `in_lm_pool`, waking
   the global 32-thread pool at the end of every refinement. `c3_dep_al` moved
   it inside; the 32 T refinement effect of that commit is −17.2 % (from
   `history-data/pass2__final_aligned.jsonl` medians). This is the closest
   thing to a real "eval slowdown": an evaluation call whose *placement* cost
   more than its work.

**Conclusion.** If the intended investigation was "is the eval path slower
than it used to be", the answer in the data is no: the `eval` phase is flat
between 0.10, 0.11 and 0.12-head, and what did move (~+2 % parallel-only on
`simulate`) is invisible there. If it was "does evaluation dominate LM", the
answer is no on realistic work (42–84 % is solver-side), which is exactly why
pass 3 attacked QR and assembly rather than the physics.

### 5.10 Earlier eras, as paths

* **0.6.13–0.6.15 (R5.1–R5.3): profitable, with one wrong first guess.** The
  engine was slower than the numba kernel it replaced (0.5–0.65×) and the
  first hypothesis blamed the emit path. Profiling put 2.2–2.5 ms of a
  4.3–4.8 ms call in `Solver::new`, 1.77–2.24 ms of that in ~40 000 heap
  allocations for the index cache. Fix: one flat wav-major `Vec<Complex64>`,
  a second constructor that takes the interleaved buffer, lazy `flat_cache`.
  Then R5.2 split the per-point derive pass across the pool (bit-identity
  structural: every output index written exactly once), which took the
  rigorous 60 000-point request from 6.977 to 4.022 ms. The leaf-size sweep
  (256/512/2048/8192) showed the knob is scheduling, not numerics — all within
  ~3 %, and a leaf above the grid means no split at all.
* **0.10 LM work (`f8c55ef`, `3f50bcf`, `f72f8d1`).** Two-slope thickness
  Jacobian, shared s/p field build, a small cached pool per LM, and pool
  sizing by work. No standalone timing table survives; what survives is the
  mechanism (`in_lm_pool`) that pass 2 and pass 3 reuse, and the breakdown data
  that motivated it.
* **Basin backends (`2ee3ed5`, `603c699`, `ac4663d`).** Added five optional
  backends, then re-recorded the comparison as timing summaries in
  `basin_backends.json`. Not a speed win — a solver-choice study. It is the
  only place where a scipy `trf`/`lm` reference appears, and §5.8 is its
  descendant.
* **Backside speed.** Legacy path 0.549 → 0.504 ms, backside-only 0.311 ms,
  full 0.587 ms (60 reps) — the numbers behind the README's backside row.

---

## 6. The idea ledger

Every idea this history can find, with its status and its measured effect.
"Applied" means it is in the 0.12.1 tree; "rejected" means measured and
dropped; "deferred" means it lives in `docs/perf/patches/` or nowhere;
"open" means nobody measured it.

Columns: **effect** is the best measured effect on the fixture named in the
row; **threads** says which counts it holds at; **bit** says whether it
changed results.

| # | Idea | Status | Effect (fixture) | Threads | Bit | Evidence |
|---|---|---|---|---|---|---|
| P1 | Wavelength-major `n` and `1/n` caches, no per-point `Vec`s, direct row collection | applied (pass 1) | −5.1 % (`bench_eval`) | 1 T mostly; 2–4 % parallel | exact | §4.1; `db7c08a` |
| P2 | Serial below 512 point-layers; in-pool min split `ceil(96/layers)` capped by points/threads | applied (pass 1) | −8.4 % at 1 T; ±1.5 % at 32 T | 1 T mostly | exact | §4.1 |
| — | Fixed minimum split (no cap) | **rejected** (preview) | default 41.94 → 82.13 µs (+96 %) | 32 T | exact | `item5__preview-revised-p2.txt` |
| — | Capped 16-thread pool per call (`c2_al`) | **rejected** (pass 2) | 32 T +0.7 % (39.36 → 39.62 µs); refine −6.3 % | 32 T | exact | `pass2__c2_al.jsonl` |
| P3a | Real-`sqrt` path for positive real argument | applied (pass 1) | inside P3's −4.2 % | all | exact | §4.1, `2026-12-pass1-item5.md` |
| P3b | Lossless `cexp` path | applied (pass 1) | inside P3's −4.2 % | all | exact | same |
| P3c | `hypot` → `norm_sqr` guard in p-admittance | **rejected** in pass 1 (rounds differently), then **applied** in pass 2 as an `\|re\|,\|im\| < EPS_COS` short-circuit | part of `c1_al` −8.2 % | all | exact | pass1 §2, pass2 §2 |
| P3d | Skip `(1,+0)` multiplies when `rtype == 0` | **deferred** in pass 1 (NaN/zero-sign hazard), **applied** in pass 2 | part of `c1_al` −8.2 % | all | exact | pass1 §2, pass2 §2 |
| P4 | Size LM from layer count, not `solver_arrays` | applied (pass 1) | +0.5 % noise on `simulate`; one fewer materialisation per refine | all | exact | §4.1 |
| P5 | Thread-local scratch, flat deposit buffer | applied (pass 2 `c3_dep_al`, pass 3 `0000f70`) | refine 32 T −17.2 % (`c3`); analytic −5.1 % rough 1 T (`0000f70`) | parallel; all | exact | §4.2, §5.5 |
| P6 | `n_layers` without materialising solver arrays; target pre-indexing | partly applied (inside P4 / pass 1); the rest never measured | — | — | exact | §5.2 |
| P7 | Precomputed `cos_theta`, `ys_next` reuse for `beta` | **rejected** for `simulate` (noise, changes bits); shipped only inside B1's optional bundle, then dropped | `simulate` −0.89 / +2.83 / −1.77 / +0.63 % | all | 1 ULP | `pass2__b1_al.jsonl` |
| P8 | Skip `py.detach` on tiny calls | **open** — never measured | — | — | exact | §5.2 |
| P9 | 4-wide AVX2+FMA kernel | applied as **B2** (0.12.1) | `bench_eval` 3.18× at 1 T; matrix −57.9 % base 1 T, −75.6 % graded | all | **changed** | §4.4, §5.4 |
| c1 | p-admittance short-circuit + smooth-interface fast path | applied (pass 2) | −8.2 / −4.9 / −2.4 / −2.2 % | all | exact | §4.2 |
| c2c | Compact intensity sweep (32 B/pt), `ONE_F64`, in-place roughness | applied (pass 2) | −0.9 / −7.6 / −6.7 / −6.0 % stage-to-stage | all, best 8 T | exact | §4.2 |
| c3d | Per-thread `FieldsScratch`, flat deposits, merit inside LM pool | applied (pass 2) | refine 32 T −17.2 %; `simulate` ±0.2 % | parallel | exact | §4.2 |
| c4n | Normal-incidence s = p symmetry | applied (pass 2) | −22.4 % at 1 T, −6.9 % at 16 T | all | exact | §4.2 |
| c5s | Shared `CachedSolverBase` across LM evaluations | applied (pass 2) | refine 1 T −3.3 %, 32 T −7.9 % | all | exact | §4.2 |
| QR | Column-major, parallel Householder QR | applied (pass 3, `19266d5`) | analytic LM 8/16/32 T: −30.6 / −33.0 / −28.4 % (base), −53 % (`ext_large`) | parallel | exact | §5.5 |
| ZC | Zero-copy `CurveDeposits` + parallel Jacobian assembly | applied (pass 3, `56d6902`) | analytic −5…−12 % parallel | parallel | exact | §5.5 |
| LMc | `LmOpticsCache` (cos, flux, Fresnel per angle/λ, 500 k cap) | applied (pass 3, `235664d`) | FD LM −48.8 / −44.2 / −40.7 / −26.1 %; analytic −16…−21 % at 1 T | all | exact | §5.5 |
| FS | Shared admittances and roughness factors in `FieldsScratch` | applied (pass 3, `0000f70`) | analytic −5.1 % rough 1 T; −2.6 % base 1 T | all | exact | §5.5 |
| ALT | 1-step alternating-layer reuse | applied (pass 3, `e32579d`) | `simulate` −41.2 / −35.7 / −26.4 / −17.5 % (base); **0 % on graded/non-alternating** | all | exact | §5.5 |
| W384 | `WORK_PER_TASK = 384` + parallel `inv_n_cache` | **rejected** (pass 3) | median +7.6 %, worst +120 % | parallel | exact | `pass3__p3_c3.jsonl` |
| B1 | `s_left` reuse in `simulate_with_deposits` | applied (0.12.1) | analytic −8.6…−16.1 % at 1 T, −1.4…−9.0 % at 32 T; `simulate` exact | all | **LM path** moves ~1e-13 nm | §4.4 |
| B2 | AVX2+FMA 4-wide kernel | applied (0.12.1) with guards | see above | all | **changed** | §4.4, §8 |
| B2s | Serial cut-off 2048 point-layers on the AVX2 path | applied (0.12.1) | `ext_small` 32 T +61.1 % → −59 % (documented; no raw file) | 8/16/32 T, small grids | exact | §4.4, `docs/perf/README.md` |
| G1 | AVX2 `csqrt_forward` without cancellation handling | **rejected** by the accuracy review (was in `6ea46f5`) | up to 1.14e-6 in T | AVX2 lanes | **wrong** | §8 |
| G2 | AVX2 p-admittance without `EPS_COS` | **rejected** by the review | NaN `Rp`/`Tp` at a critical angle | AVX2 lanes | **wrong** | §8 |
| G3 | AVX2 finalize without the 1e-15 flux floor | **rejected** by the review | negative `Ts` | AVX2 lanes | **wrong** | §8 |
| G4 | AVX2 `crecip` without `LOG_MIN_SQ` | **rejected** by the review | `0/0 = NaN` on poles | AVX2 lanes | **wrong** | §8 |
| AX | Persistent axis `Arc`s on `SmatrixContext` | **open** — would need an API or invalidation change | — | — | exact | §5.3, §10 |

Earlier eras, same columns. These predate the 0.12 campaign and are recorded so
the ledger is not silently 0.12-only; "applied" here means *in the 0.12.1 tree*,
which several of them are, because the code they fixed is still the code under
the 0.12 passes.

| # | Idea | Status | Effect (fixture) | Threads | Bit | Evidence |
|---|---|---|---|---|---|---|
| smx | Dual-polarization solver, inner/wrapper split, `csqrt_fast`/`cexp_fast`, reciprocal precompute, `codegen-units = 1` | applied (smatrix era) | 1.26–1.30× vs Numba dual-pol; s-only 0.88 → 0.93–0.94× | all | ~1e-13 vs Numba | §12.2 |
| FMA0 | Unconditional `f64::mul_add` contraction | **rejected** (smatrix era) | 0.71× on portable builds (software `fma()`) | 1 T | ~1 ULP | §12.2 |
| TCN | `target-cpu=native` | **rejected** (smatrix era) | slower on the shared VM; breaks portability | all | — | §12.2 |
| SER2048 | `SOLVE_PAR_THRESHOLD = 2048`, serial small grids | **rejected** (R5.3) | 2 000 pts 5× slower, 500 pts 1.9× slower | serial | exact | §12.3 |
| R53a | Flat wav-major `n`/`1/n` caches, `from_wav_major_flat`, lazy `flat_cache` | applied (R5.3, 0.6.14) | 1.4–3.0× (constructor was 1.77–2.24 ms of 2.2–2.5 ms) | all | exact | §12.3 |
| R53e | Emit into destination buffers inside the parallel map | **rejected** (R5.3) | would save ~0.02 ms (~0.5 %) | parallel | exact | §12.3 |
| PAUSE | Pause between engines / `NUMBA_THREADING_LAYER=workqueue` | applied as a measurement rule | 1.52 vs 2.00 ms for the same call | 1 T | — | §12.3 |
| KPIN | Pin the LM iteration count when measuring ×K environments | applied as a measurement rule | 1.99–2.14× (pinned) vs 11× (unpinned) | 1 T | — | §12.12 |
| SPECT | `xxh3` keys, `DashMap` intern, `Arc<[f64]>` zero-copy frames, LRU/key-map caches | **open** — no measurement anywhere | — | — | — | §12.9 |
| FITJ | Analytic fit-Jacobian columns (thickness analytic, index left undone) | applied (fit plan) | `coat20` 53 → 18 ms (2.9×), 9.9 evaluations instead of 44 | 32 T and 1 T | exact | §12.15 |
| EXP | Memoize layer expansion | **rejected** (structure/rust-first plans) | declined as unmeasurable against µs–ms solves | — | exact | §12.15 |

---

## 7. What impacted what

A causal map, change → metric, with the interaction that makes each row
non-obvious.

**Which change moved which metric.**

| Change | `simulate` 1 T | `simulate` parallel | analytic LM | FD LM | Why |
|---|---|---|---|---|---|
| Pass-1 P1+P2 | −8.4 % (mostly P2) | ~0 | small | small | P2 removes Rayon overhead that only exists in the serial path; P1 removes allocations that mimalloc already made cheap |
| Pass-2 normal-incidence path | **−22.4 %** | −2…−7 % | — | — | halves work on 0°/normal-heavy fixtures (`bench_eval` 50 % of points, `bench_refold` 100 %) |
| Pass-2 compact sweep | −0.9 % | **−6…−8 %** | — | — | 192 B → 32 B per point cuts cross-core cache-line traffic, which is a parallel-only cost |
| Pass-3 QR | ~−4 % | 0 | **−28…−53 %** | 0 | serial strided QR was >55 % of analytic LM wall time on large cases |
| Pass-3 `LmOpticsCache` | 0 | 0 | −16…−21 % (1 T) | **−26…−49 %** | FD LM recomputes the whole optics per step; analytic LM recomputes only on the Jacobian |
| Pass-3 alternating reuse | **−41.2 %** | −17…−36 % | −5…−9 % | — | only for reversed interfaces in alternating stacks (§7, interaction 2) |
| B2 AVX2 | **−57.9 %** (base) | −19.9…−41.3 % | −10.5 % | −32.8…−48.9 % | vectorises four wavelengths; scalar fallback for rough/partitioned |

**Interaction 1 — a change that only helps single-threaded.** The
normal-incidence symmetry path (`c4_norm_al`) gives −22.4 % at 1 T and −6.9 %
at 16 T on `bench_eval`, because at 1 T it removes half the arithmetic and in
parallel it only shortens each task while the sync overhead stays. The
alternating-layer reuse is the inverse: −41.2 % at 1 T but only −17.5 % at
32 T on `base`, and at 32 T on `ext_large` just −14.4 %. **Reading pass-3
numbers as "the code got 40 % faster" is only true on one thread.**

**Interaction 2 — stack structure decides which change applies.** Three
changes fire only on specific stacks: normal-incidence (only `sin θ == 0`),
alternating reuse (only `n_next == n_prev`, i.e. `H→L→H`), and B2 (only
smooth coherent stacks — rough and partitioned fall back). That is why the
matrix is not redundant with `bench_eval`:

* `feat_inhomogen` gets −22.3 % from everything up to pass 3, then −75.6 %
  from B2. Without B2 it is the worst case in the engine.
* `ang_oblique` gets −8.1 % from pass 2 (no normal incidence) and −43.0 % from
  pass 3 (alternating reuse fires on its H/L stack).
* `feat_rough5` gets nothing from B2 (scalar fallback), so its pass-3 number
  is its final number.

**Interaction 3 — the AVX2 cut-off interacts with the threading rule.** The
pass-1 rule makes grids under 512 point-layers serial; B2 needs a *higher*
cut-off (2048) because its serial kernel is so fast that the 512 rule leaves
parallel overhead dominating tiny grids. Two cut-offs with different thresholds
now exist (`SERIAL_WORK = 512` in `solve_grid_min_len`, `AVX2_SERIAL_WORK =
2048` in the evaluator). The `ext_small` +61 % at 32 T is what happens when the
AVX2 path does *not* get the higher cut-off; the docs claim the fix turns it
into −59 %.

**Interaction 4 — bit-exactness and speed traded places.** Every pass-1/2/3
change is bit-exact by construction; B1 is bit-exact for `simulate` but not for
the LM trajectory; B2 is not bit-exact at all. So the 0.12.1 release is the
first point where the engine's answer depends on the CPU (AVX2 present or
not) and on the platform (Windows vs Linux digests). The `simulate` and
`simulate_with_deposits` paths no longer agree bit for bit either — only to
1e-13 (measured 2.7e-15) — because only `simulate` takes the vector kernel.

**Interaction 5 — the LM cache changed what "caching" had to guard.** `235664d`
caches cosines and Fresnel amplitudes per (angle, λ). `c586130` (before pass 3
was merged) is the guard that the cache is only used when every LM parameter is
a thickness, and that debug builds re-check it after every step. Without that
guard a group factor or an interlayer would silently use stale optics.

**Interaction 6 — the guard fix cost part of the win.** Restoring the four
scalar guards (cancellation-free `csqrt`, `EPS_COS`, flux floor, `LOG_MIN_SQ`)
costs 1.8 µs on a 28.4 µs `bench_eval` run and roughly 12 % of B2's gain on the
realistic case (measured unguarded −57.9 %, documented 0.12.1 −51 % at 1 T).
The guards are not optional: without them the kernel returns R > 1 under TIR
(§8).

**Interaction 7 — a fix in one place moved a test in another.** B2 moved merit
by 1.17e-14 relative, which was enough to move scipy's stopping point in
`lm_check.py` past a 1e-4 nm parity bound even though the Rust solvers did not
move by more than 2.5e-8 nm (§5.8). Any future result-changing change should
expect the same class of test failure, and the right response is to make the
oracle's finite differences match the engine's, not to loosen the bound.

**Chains inherited from the earlier eras.** Four of the 0.12 outcomes are the
end of a chain that started before the campaign, and reading them without the
start makes them look arbitrary:

| Earlier decision | What it forced in 0.12 | Evidence |
|---|---|---|
| `f64::mul_add` regressed to 0.71× without a hardware-FMA target (§12.2) | B2 is compiled under `#[target_feature(enable = "fma")]` with runtime detection and ships numerical guards, instead of contracting unconditionally | §4.4, §8 |
| `target-cpu=native` rejected on portability and noise (§12.2) | every gain had to come from code; the one build-level knob that survived was forced *alignment*, and only as a measurement control | §2.3, §4.2 |
| A serial small-grid threshold made 2 000 points 5× slower (§12.3) | `SERIAL_WORK`/`WORK_PER_TASK` were tuned, never set high enough to bypass the pool; the fixed-minimum-split prototype was rejected for the same reason | §5.3, §5.4 |
| roughness factors are per interface and Névot-Croce on a graded span is outside the model (§12.4, §12.10) | no pass traded interface count or sublayer rows for speed; `feat_rough5` keeps the scalar kernel by design | §4.4, §8.4 |

---

## 8. The accuracy side: 0.12.1

The full review is `2026-12-review-0.12.1-accuracy.md`; this section keeps the
parts a performance reader needs, because they are the price of the fastest
change in the cycle.

### 8.1 What the review compared, and how

* **0.12.0**: the scalar engine (`p3_c5` snapshot, reached through `v0.12.0`).
* **0.12.1 as-is**: `6ea46f5`, AVX2 lanes over wavelengths `0 … nw - nw % 4`.
* **0.12.1 patched**: `6ea46f5` + the guard patch (§5.7).
* **Reference**: a 60-digit `mpmath` Redheffer S-matrix using `mp.sin`/`mp.cos`
  of the nominal angle in degrees.

Relative errors were computed only where `|ref| ≥ 1e-12`, so exact zeros
(lossless TIR, Brewster `Rp ≈ 1e-35`) do not divide by zero; those are
reported separately. The scalar tail (`nw % 4` wavelengths) matched 0.12.0 to
`0.00e+00` in every case, which is what made the lane-vs-tail discontinuity a
discovery rather than a suspicion.

### 8.2 The ablation that found the real cause

An emulator reproducing the compiled AVX2 binary to 0 ULPs let the review
toggle one arithmetic difference at a time:

| Variant | `stack3` vs 0.12.0 | `stack3` vs mpmath | `bench_eval` vs 0.12.0 | `stack3_weak` (`k=1e-6`) vs mpmath |
|---|---:|---:|---:|---:|
| real 0.12.0 scalar | 0.000e+00 | 1.110e-15 | 0.000e+00 | 7.772e-16 |
| real 0.12.1 AVX2 | **4.386e-13** | **4.382e-13** | **8.660e-15** | **1.319e-09** |
| `+fma` only | 9.992e-16 | 8.882e-16 | 2.220e-15 | 1.110e-15 |
| `+avx_crecip` only | 9.992e-16 | 1.110e-15 | **1.099e-14** | 1.443e-15 |
| `+avx_cdiv` only | 1.110e-15 | 8.882e-16 | 2.665e-15 | 1.110e-15 |
| `+avx_beta_assoc` only | 8.882e-16 | 1.443e-15 | 2.776e-15 | 1.998e-15 |
| `+avx_cos0` only | 6.661e-16 | 8.882e-16 | 2.554e-15 | 1.110e-15 |
| **`+naive_csqrt` only** | **4.379e-13** | **4.374e-13** | 2.554e-15 | **1.319e-09** |
| all except `naive_csqrt` | 1.443e-15 | 1.554e-15 | 8.660e-15 | 1.110e-15 |
| all (full emulation) | 4.386e-13 | 4.382e-13 | 8.660e-15 | 1.319e-09 |

Reading: the lossless `bench_eval` drift of `8.66e-15` is `crecip`'s
`1/ns · ar` instead of `ar/ns` — benign round-off. The absorbing-stack drift
is entirely the naive complex square root; FMA *improves* accuracy. That made
the fix small and targeted rather than a retreat from the kernel.

### 8.3 The selected accuracy table

Max over `Rs, Rp, Ts, Tp` and all AVX2 lanes. Only the physically meaningful
rows are reproduced; the other 18 conditions (Brewster at BK7/TiO₂/Si/Au/Ag/Cr,
grazing air and glass, lossless TIR, frustrated TIR, thick metal, AR coatings,
Bragg mirrors) are in the review, with 0.12.0 and patched 0.12.1 agreeing to
round-off.

| Condition | 0.12.0 max abs | 0.12.1 as-is max abs | 0.12.1 patched max abs |
|---|---:|---:|---:|
| `3b` exact critical angle (`n0=1.5`, `n=1.0`, `θ_c`) | 7.74e-01* | **NaN** | 7.74e-01* |
| `3c` TIR weak absorber `k=1e-6`, 45/60° | 8.88e-16 | **2.28e-11** (rel 8.40e-06) | 7.77e-16 |
| `3d` TIR weak absorber `k=1e-10`, 45/60° | 6.66e-16 | **1.47e-09** (rel 1.73) | 3.33e-16 |
| `5b` 10 µm film, `k=1e-6`, 60° | 1.33e-15 | **1.71e-08** | 5.55e-16 |
| `5c` 10 µm film, `k=1e-8`, 60° | 6.66e-16 | **1.14e-06** | 3.33e-16 |
| `4a` SPR Kretschmann Ag | 3.05e-14 | 5.43e-13 | 2.63e-14 |
| `1c` pseudo-Brewster Si | 7.77e-16 | 1.44e-15 (rel 1.03e-12) | 9.99e-16 |
| `7b` 41-layer Fabry-Perot | 1.18e-11 | 2.68e-11 | 2.68e-11 |
| `8b` 61-layer Bragg | 1.17e-13 | 2.59e-13 | 2.59e-13 |
| `2a` grazing 89.99°, air | 5.54e-12 | 5.54e-12 | 5.54e-12 |

\* At the f64-rounded critical angle, `1 - (1.5 sin θ)²` is exactly 0, so both
0.12.0 and the patched kernel take the `EPS_COS` regularisation and return a
finite but deceptively large value. The `NaN` in the as-is column is the
defect, not the reference.

### 8.4 API reachability: where the kernel is not

The review is also the most careful statement of *what B2 does not touch*:

* `ScatterMatrix`, `Solver` and `core_engine` (the entry points that expose
  `Psi_R`, `Delta_R`, `S`, `Delta`) **never call the AVX2 kernel**. Only
  `SmatrixContext::simulate_with_arrays` does.
* Inside synthesis, any target that reads phase, retardance or Stokes `S2`/`S3`
  sets `uses_phase()` and bypasses the kernel (`evaluator.rs`), so only
  intensity targets see it.
* `core_engine(..., cos_theta=…)` and `Solver::new_with_cos` do not reach it
  either; §8.3's grazing row is exactly the pre-existing `SmatrixContext`
  `cos θ = sqrt(1 - sin²θ)` limit, unchanged by 0.12.1 (1.57e-9 relative at
  89.99°), and `cos_theta=` improves it to 7.84e-16 in `core_engine` only.
* On machines without AVX2 (Apple silicon, older x86) the kernel is skipped and
  the 0.12.0 numbers apply: `simulate` −51 / −42 / −31 % versus pre-0.12 at
  1/16/32 threads (`README.md`).

### 8.5 What the review changed in the tree

* `eec2453` restores the four guards in `coherent_block.rs` (+102 lines) and
  the corresponding dispatch/tests in `evaluator.rs` (+89).
* Three regression tests were recommended, and the tree carries the family
  (`the_vector_kernel_*` per the CHANGELOG, plus
  `smatrix::coherent_block::tests::lm_optics_cache_is_bit_identical_to_dual_solver`
  from pass 3): weak-absorber/TIR equivalence, exact-critical-angle finiteness,
  and a tightened `the_deposits…` bound.
* `normal_rough_absorbing` and `oblique_rough_metal` digests did not move under
  the guard patch; `oblique_0_35_60` did (§2.5).
* `CHANGELOG.md` and `README.md` were rewritten to say what moved
  (`~1e-14` relative on smooth stacks; 2× round-off on deep lossless
  multilayers, 1e-10 relative and 3e-8 nm peak shift on a 41-layer filter).

---

## 9. Where sources disagree, or are missing

### 9.1 The pass-2 verification log contradicts the pass-2 report

`2026-12-pass2.md` §5 states `cargo fmt --check` exit 0 ("Clean (after
`48f0cbf`)") and "Check tools (7 scripts) — All 7 passed". The log it cites,
`history-data/pass2__battery.txt`, records:

```
=== fmt
--- exit=1
…
=== tool check_exposure.py
--- exit=1
…
FAILED STEPS: fmt, tool check_exposure.py
```

The log's last write is 12:18 and the report's is 12:19, so the log is the
closer-in-time artefact. The `fmt` disagreement is explainable: `48f0cbf` is
literally the rustfmt commit, so the report describes a state the log predates.
The `check_exposure` failure has no matching fix anywhere in the branch log,
and no second log exists. **What I trust:** the five commit-level benchmark
numbers (they carry fingerprints and reproduce), and the pytest/`cargo test`
lines in the same log (exit 0, 1 449 passed). **What I do not trust:** the
"all 7 check tools passed" sentence — there is no evidence of a re-run. This
matters only for the verification claim, not for any timing.

### 9.2 `p3_c3` and `p3_c3_opt` do not mean what their names suggest

The pass-3 report lists five code commits in order: QR (`19266d5`), zero-copy
deposits (`56d6902`), LM optics cache (`235664d`), shared admittances
(`0000f70`), alternating reuse (`e32579d`). The campaign files are named
`p3_c1` … `p3_c5`, but:

* `p3_c3` is the **rejected** coarser-task experiment (median `simulate`
  +7.6 %, worst +120 %) — not a commit.
* `p3_c3_opt` is the **LM optics cache**: its FD-refinement signature on
  `base` is −48.8 / −44.2 / −40.7 / −26.1 % at 1/8/16/32 T, which is exactly
  the effect the report attributes to `235664d`.
* `p3_c4` is therefore `0000f70`, and `p3_c5` is `e32579d`.

This is *(inference)* from the measured signatures and the case sets, not from
a label in the files. A reader who assumes `c3_opt` follows `c3` chronologically
will attribute the LM-cache win to the wrong commit. Fixing the file names at
the source is impossible (the data folder is read-only and the names are the
originals); this note is the record.

### 9.3 The 0.12.1 release table has no raw data, and its composites do not all multiply out

> **Settled, 2026-12-23:** one run now covers all three builds
> ([2026-12-rebench-0.12.1.md](2026-12-rebench-0.12.1.md)), and the README row comes from it:
> −77 / −58 / −42 %.

Two separate problems.

**(a) No raw file.** §4.5's table is documented (`CHANGELOG.md`,
`docs/perf/README.md`) but there is no JSONL for `eec2453` in either data
folder. What exists is the *unguarded* B2 matrix (§4.4). So the release table
cannot be recomputed.

**(b) The root README's composite row does not reproduce from the parts.**
`README.md` says "44-76 % faster than before the 0.12 speed-up passes (1 / 16 /
32 threads: −76 / −54 / −44 %)". Multiplying the two documented camps
(`docs/perf/README.md`: 0.12.0 vs pre-0.12 = −51 / −42 / −31 %; 0.12.1 vs
0.12.0 = −51 / −26 / −21 %):

| Threads | 0.12.0 vs pre-0.12 | 0.12.1 vs 0.12.0 | product | root README |
|---|---:|---:|---:|---:|
| 1 | 0.49 | 0.49 | −76.0 % | −76 % ✓ |
| 16 | 0.58 | 0.74 | −57.1 % | −54 % ✗ |
| 32 | 0.69 | 0.79 | −45.5 % | −44 % ✗ |

The 1 T row matches; the parallel rows are 2–3 points off. Using unrounded
pass-3 values (0.6935 at 32 T) changes the last row to −45.2 %, still not
−44 %. **What I trust:** the per-campaign numbers with raw data behind them
(§4.1–§4.4). The composite row is marked unverified here and should either be
re-measured or derived from one measurement rather than two rounded ones.

### 9.4 The review says two pins were untouched; the committed pins say one moved earlier

The review states that after its patch "`test_needle_pin.py` (Windows and
Linux), `normal_rough_absorbing`, and `oblique_rough_metal` remain
bit-identical; only `oblique_0_35_60` needs re-pinning". The committed pin
files tell a slightly different story:

* `normal_rough_absorbing` at `db7c08a`/0.12.0: `4da71a03…`; at `6ea46f5`:
  `ffb327cc…`; at `eec2453`: `ffb327cc…`.
* `oblique_0_35_60`: `eeaaa965…` → (`6ea46f5`) `c4f0147c…` → (`eec2453`)
  `b5893284…`.
* The needle pin did change in 0.12.1 (`81d1b4a9…` → `49fe548b…`).

**Reconciliation (inference, but forced by the files):** the review's sentence
is about *its patch*, i.e. `6ea46f5` → `eec2453`, not about 0.12.0 → 0.12.1.
Under that reading it is exactly right: the guard patch left
`normal_rough_absorbing` and `oblique_rough_metal` alone and moved only
`oblique_0_35_60`; the move of `normal_rough_absorbing` and the needle digest
happened earlier, at `6ea46f5`, when B2 was introduced. The CHANGELOG's
"needle digests … are re-recorded" is consistent with that.

### 9.5 "Costs about 15 % of B2's gain" is a realistic-case statement, not a `bench_eval` one

`docs/perf/README.md` says the restored guards cost "about 15 % of B2's gain on
one thread". The two measurements that can check it:

* `bench_eval`, 1 T: unguarded 92.37 → 29.04 µs (68.6 % faster); guarded
  28.37 → 30.16 µs per the review is 92.37 → 30.16 = **67.3 % faster**. Loss of
  gain: 1.9 %.
* Realistic `base`, 1 T: unguarded −57.9 % (measured, §4.4); 0.12.1 documented
  −51 %. Loss of gain: **11.9 %**.

So the 15 % figure is closest to the realistic case, and is definitely not the
`bench_eval` figure. *(inference)* Both numbers are reported in §4.5 and §5.7
rather than reconciled into one.

### 9.6 Same build, different medians: round counts matter at the 1 % level

The same `07ca063` build has two medians for `base` at 1 T: 4055.82 µs in
`pass3__matrix_final_4way.jsonl` (2 rounds) and 4023.30 µs in
`pass3__matrix_baseline.jsonl` (3 rounds). At 8 T: 633.13 vs 628.92. The
difference (0.8 %) is round-count noise, not a build difference.

**Rule used in this document:** each table quotes one file and says which; a
number is never mixed across files in the same row. When a report's percentage
is quoted, it is checked against the file it came from, and disagreements of
this size are noted rather than averaged.

### 9.7 Report copies are byte-identical — verified, not assumed

`D:\navette_perf_forensics\REPORT.md`, `item5\REPORT.md`, `pass2\REPORT.md`,
`pass3\REPORT.md` and `D:\navette_rebench\REPORT.md` were compared with the six
`docs/perf/2026-12-*.md` files (after stripping CRLF): identical in every case.
The two patch files in `docs/perf/patches/` are identical to the pass-3
originals except for a UTF-8 BOM. So there is exactly one version of each
report, and no risk of citing a stale copy.

### 9.8 Where a report's prose is ahead of its data

* `2026-12-pass2.md`'s `bench_refold` and 10-film LM numbers (§4.2) have no
  JSONL; only `bench_refold_cmp.py` survives as the harness.
* `2026-12-pass3.md` §3's per-commit percentages are all reproducible from the
  incremental files **except** its statement about `c1`'s serial effect, which
  the files put at −4.2 % rather than "no 1 T gain". Both are small.
* `2026-12-review-0.12.1-accuracy.md`'s timing sentence (28.37 → 30.16 µs) is
  the only measurement of the guarded kernel and is stated, not recorded.
* The release plan §4's "~5 %" is the original claim and remains wrong; the
  plan text now records the measurement that replaced it.

---

## 10. Open items

1. *(Settled 2026-12-23, [2026-12-rebench-0.12.1.md](2026-12-rebench-0.12.1.md).)*
   **Re-measure the guarded 0.12.1 build on the matrix.** Everything in §4.5
   is documentary. A single `bench_conditions.py` run at `eec2453` versus
   `8ceea66` would turn the release table into data and settle §9.3(b).
2. **The `eval`-phase metric is useless for solve work.** If the rebench is
   re-run, time `simulate` directly; `eval` is dominated by assembly and
   cannot see a 1 µs change (§5.9).
3. *(Measured 2026-12-23: `ext_small` is fixed; `wl_61` is 27 % slower than
   0.12.0 at 16 T in 0.12.1, fixed for 0.13.0.)*
   **`ext_small` and `wl_61` at 16/32 T.** The 2048 cut-off is documented to
   fix `ext_small`; nothing in the data shows its effect on `wl_61`, whose
   16 T cell regressed by 20.6 % under unguarded B2. Worth one measurement.
4. **P8 (PyO3 boundary)** was never measured. On tiny batches it could matter
   more than the 1–3 % forecast.
5. **Persistent axis caches on `SmatrixContext`.** Pass 1 deliberately skipped
   them because the context's axes are mutable, including staged synthesis. An
   API/invalidation design is the prerequisite, and it is the last allocation
   item on the original P1 list.
6. **Graded layers without AVX2.** `feat_inhomogen` gets −22 % from all three
   bit-exact passes combined; the AVX2 kernel is what makes it −75 %. On
   non-AVX2 platforms that case stays slow, and the alternating-layer reuse
   cannot help by construction. A non-SIMD idea for reversed-interface reuse
   on graded stacks does not exist yet.
7. **Deep lossless multilayers round ~2× more under B2** (41-layer filter:
   1.18e-11 → 2.68e-11 absolute, 3e-8 nm peak shift). Accepted in the
   CHANGELOG; a compensated `crecip` (Smith's algorithm) would remove part of
   it at some cost, and nobody measured that trade.
8. *(Measured 2026-12-23: not present in the released build, both −13 %.)*
   **The 16 T regressions** in B1 (ang_0 +4.8 %, ang_29 +4.2 %) are unexplained
   and probably noise, but they have not been re-measured.
9. **AVX-512 / ARM.** The kernel is AVX2+FMA only; Apple silicon falls back to
   scalar and keeps 0.12.0 numbers. There is no NEON path and no plan for one.
10. **The `~2 %` layout sensitivity is unfixed.** It is benign, it is real, and
    it will reappear whenever a feature adds code to the LTO unit.
11. **No bench for ×K environments.** The only measurement of what an extra
    environment costs is a pinned-LM session measurement from the 0.7.x review
    (§12.12), not a test. A real gate wants a bench, and a bench wants
    `simulate_all` / `merit_multi` exposed on the Python surface (neither is)
    or a Rust-side harness.

---

## 11. Source index

Everything cited above, with what it backs. `§` refers to this document.

### 11.1 In-repository files (at `main` / `67d5094` unless a commit is named)

| Path | What it backs |
|---|---|
| `docs/perf/README.md` | the published summary of 0.12/0.12.1: gains, B1/B2, rejected ideas, noise rule, fingerprint values (§2.5, §4.5, §9.5) |
| `docs/perf/2026-12-rebench-0.10-vs-0.11.md` | §5.1, §2.3, timeline entry |
| `docs/perf/2026-12-forensics.md` | §5.2, §7 (proposals, PE/PDB table, ranked hypotheses) |
| `docs/perf/2026-12-pass1-item5.md` | §4.1, §5.3 |
| `docs/perf/2026-12-pass2.md` | §4.2, §5.4, §9.8 |
| `docs/perf/2026-12-pass3.md` | §4.3, §4.4, §5.5, §5.6 |
| `docs/perf/2026-12-review-0.12.1-accuracy.md` | §5.7, §5.8, §8, §9.4, §9.5 |
| `docs/perf/patches/proposal_b1_sleft_reuse.patch` | B1 as measured (§5.5, §5.6) |
| `docs/perf/patches/proposal_b2_avx2_simd.patch` | B2 as measured (§5.4, §5.5) |
| `docs/plans/smatrix/REVIEW.md` | the smatrix era's ratios, parity bound, rejected FMA and `target-cpu=native` builds (§12.2) |
| `docs/remediation_plan.md` (R5.1–R5.3) | the 0.6.x performance items, their corrections, and the rule that kept performance out of parity ports (§12.3) |
| `docs/code_review.md` (§2.1, §3.2) | the complexity hotspots and the confirmed Névot-Croce transmission bug (§12.4) |
| `docs/forward-golden.md` | 34 cases, tolerances, "a performance change must pass against the baseline unchanged" (§12.5) |
| `docs/implementation_review_pd.md` (§1.3, §1.6) | bit-exactness by an alternative route, and the independent-oracle precedent (§12.6) |
| `docs/implementation_review_pb.md` (§3 M5, §5) | the ×K environment cost, and the 11× unpinned reading (§12.12) |
| `docs/implementation_review_c.md` | "a twin written by the same hand as the fix is evidence, not proof" (§12.13) |
| `docs/implementation_status.md` | local battery green vs red CI on the needle pin (§12.7) |
| `docs/basin-backends.md` | the measured backend comparison (§12.8) |
| `docs/plans/spectralweave-optimization-notes.md` | an optimisation plan with no measurements (§12.9) |
| `docs/plans/synthesis_open_items.md` | the deferred W3/W5/W6/W7/W8 work that would add per-evaluation cost (§12.14) |
| `docs/graded-media.md` | Névot-Croce on graded spans, the thin-gradient floor (§12.10) |
| `docs/physics_review_coherence.md`, `_r2.md` | C1–C7, the accuracy context for the oracle gap (§12.11) |
| `docs/plans/general_fit_plan.md` | analytic-vs-FD fit Jacobian: 2.9× / 2.2× / 1.9×, same iterations and χ²; DE evaluation counts (§12.15) |
| `docs/plans/structure_plan.md`, `docs/plans/rust_first_plan.md` | layer-expansion memoization declined as unmeasurable against µs–ms solves (§12.15) |
| `docs/plans/release_0_12_plan.md` (§4, §5) | the original ~5 % claim, the pass-1 table, the pass-2/3 summary (§5.1, §4.1) |
| `CHANGELOG.md` (§0.6.13–0.6.15, 0.10.0, 0.11.0, 0.12.0, 0.12.1) | earlier eras (§4.6), the 0.12.x performance sections (§4.5, §8.5) |
| `README.md` (performance table and `--release` warning) | §2.3, §4.5, §9.3(b) |
| `validation/benches/synthesis/bench_eval.py` | fixture definition and the `eval ≠ sum of phases` statement (§2.2, §5.9) |
| `validation/benches/synthesis/bench_conditions.py` | the 17-case matrix (§2.2, §5.5) |
| `validation/benches/synthesis/bench_refold.py`, `bench_lm_breakdown.py`, `bench_needle_insertion.py`, `bench_optimizer_backends.py` | the other fixtures (§2.2) |
| `validation/benches/synthesis/results/eval_baseline.json`, `lm_breakdown.json`, `basin_backends.json` | §4.6, §5.9 (copied to `history-data/`) |
| `validation/benches/smatrix/results/backside_speed_{before,after}.json` | §4.6 |
| `validation/benches/_bench_common.py` | the release-profile gate (§2.3) |
| `validation/regression/synthesis/test_needle_pin.py` | needle pins (§2.5) |
| `validation/regression/synthesis/test_oblique_and_normal_pin.py` | oblique/normal pins and their recording comments (§2.5, §9.4) |
| `validation/review/lm_check.py` | the Basin parity oracle and its `jac="3-point"` fix (§5.8) |
| `rust/navette/src/smatrix/solver.rs` | `solve_grid_min_len`: `SERIAL_WORK = 512`, `WORK_PER_TASK = 96` (§5.3, §5.4) |
| `rust/navette/src/smatrix/synthesis/evaluator.rs` (at `eec2453`) | AVX2 dispatch and `AVX2_SERIAL_WORK = 2048` (§4.4, §5.6) |
| `rust/navette/src/smatrix/coherent_block.rs` (at `eec2453`) | the four guards (§5.7, §8.5) |

### 11.2 Commits (all reachable from `main` unless stated)

`c111192`, `aed1f53`, `e030d9c` (R5.1–R5.3) · `2ee3ed5`, `603c699`, `ac4663d`
(Basin; `ac4663d` only on `review/basin-followups`) · `605606e`, `f8c55ef`,
`d011ab3`, `3f50bcf`, `f72f8d1` (0.10-era LM) · `f76b7ab` (eval baseline
re-record) · `4cfe3ff` (0.10.0) · `937316e`, `2d748b0`, `7abe705` (material
bounds; `7abe705` is the rebench bisect commit) · `300c170` (interlayers;
bisect commit) · `3b27941` (0.11.0) · `45c1a3e` (the ~5 % claim) ·
`39cd87c`, `5a26d2b`, `fea47db`, `83a400a`, `a8aedce` (0.12 features) ·
`07ca063` (baseline) · `db7c08a` (pass 1) · `3aa7d0c`, `b80cfc2`, `33f939c`,
`bc74d23`, `ff23181`, `1c55868` (CIE/MPL) · `dc25ec6`, `356c437`, `46853e2`,
`af583c4`, `944bed1`, `1003929` (pass 2, as merged) · `c586130` (cache guard) ·
`30eeaa9`, `19266d5`, `56d6902`, `235664d`, `0000f70`, `e32579d` (pass 3) ·
`e6c176a` (docs/perf) · `1c0d148`, `67d4037`, `8ceea66` (0.12.0) · `6ea46f5`
(0.12.1 B1+B2, branch `opticsWolf/review-0121`) · `eec2453` (guards) ·
`67d5094` (0.12.1 merge).

Tags: `v0.10.0` = `4cfe3ff` (annotated tag `0f2dd13`), `v0.11.0` = `3b27941`
(tag `7afca7c`), `v0.12.0` = `8ceea66` (tag `186bfb7`), `v0.12.1` = `67d5094`
(tag `7eec493`).

### 11.3 Branches examined

| Branch | Perf / bench / accuracy content? |
|---|---|
| `dev_0_12` | **Yes.** Pass 1 (`db7c08a`), pass 2 rebased (`dc25ec6…1003929`), pass 3 (`30eeaa9…e32579d`), `docs/perf/` at `e6c176a` |
| `dev_0_12_1` | **Yes.** `eec2453` (guards), the accuracy review, pin updates |
| `opticsWolf/perf-pass2` | **Yes.** Six commits (`01d3b62…48f0cbf`) not merged as such; content rebased into `dev_0_12`. Its B1/B2 patches are the pass-2 versions |
| `opticsWolf/perf-pass3` | **Yes**, but fully merged: `e32579d` is the tip and also `dev_0_12`'s parent state |
| `opticsWolf/review-0121` | **Yes.** `6ea46f5` (merged into `main` through the 0.12.1 line) |
| `review/basin-followups` | **Yes, narrowly.** `ac4663d` (Basin comparison as timing summaries) is **not** in `main`; the rest of the branch is |
| `dev_gradlayer` | **Indirectly.** Contains `300c170`, the interlayer commit that is the rebench bisect step — not perf work itself |
| `dev_ga` | **Indirectly.** `7abe705` is a rebench bisect commit; no perf work |
| `dev_fit` | **No** perf/bench commits; carries the 0.10.0 release |
| `opticsWolf/cie-tables` | **No.** Color tables only; its `bc74d23` is a test fix inside the 0.12 line |
| `opticsWolf/relicense-mpl` | **No.** `ff23181`/`1c55868` touch headers, and the sweep tool happens to mention benchmark files |
| `opticsWolf/angelshark` | **No.** 0.10.0 merge point |
| `dev`, `dev_feature`, `dev_multi`, `dev_remedy`, `dev_phase_physics`, `needle-material-pool`, `w8-stokes`, `w8-psi`, `w8-intensity-ratios`, `w8-dispersion` | **No.** Feature work; their commits appear in the timeline only where they produced the fixtures later measured (targets, error model, plates). Checked with `git log <base>..<branch> -- 'validation/benches/*' 'docs/perf/*' '*bench*'`: no hits |
| `chore/*`, `origin/config_branch` | **No.** Layout/branch hygiene, before the period |

### 11.4 Out-of-repository origins

| Origin | What it is | State |
|---|---|---|
| `D:\navette_perf_forensics\` | Pass-1/2/3 working roots: reports, JSONL results, harnesses, patches, built snapshots (`snaps/`, `target-*`), the PDB inspector, the `item5/tree` checkout (~1.9 GB total) | read-only, not modified; 11 `item5__*`, 19 `pass2__*`, 16 `pass3__*` and 1 forensics script copied to `history-data/`; the five `item5` build snapshots and `item5/tree` inspected and **not** copied (no result files in them; §12.1 covers the four `item5/tree` documents that differ) |
| `D:\navette_rebench\` | The 0.10→0.11 rebench: 8 built trees, 326 process runs, the harness, source excerpts, build logs | read-only, not modified; `logs\` copied as 39 `rebench__*` files (20 JSONL, 9 TXT, and its 10 `build_*.log` stored as `rebench__buildlog_*.txt` because `.gitignore` ignores `*.log`; bytes unchanged), plus 13 harness/script files as `rebench-harness__*` |
| `D:\User\Documents\Python\Navette` | The main checkout named in the forensics report and the item5 report | referenced, not read (its git state is the `dev_0_12` worktree) |

Nothing under `D:` was written by this document. The only writes are
`docs/perf/HISTORY.md`, `docs/perf/history-data/*`, and the commit that adds
them.

---

## 12. The design, review and planning record

Not every performance finding in this repository is a benchmark report.
Seventeen tracked files outside `docs/perf/` carry measurements, rejected
experiments, or rules that decided what a performance pass was allowed to do,
and for the eras before the 0.12 campaign they are the *only* evidence. They
are cited here, not copied into `history-data/`: they are versioned files in
the same repository, so their bytes are recoverable from git, and the analysis
below names the snapshot it quotes whenever the text has moved.

This section exists because the 0.12 campaign did not invent its method. The
bit-exactness contract (§2.5), the golden baseline, the "performance change is
its own commit, not part of a parity port" rule and the habit of checking a
claim against an independent oracle all predate pass 1, and each of them is
documented below with the failure that motivated it.

### 12.1 Which version of each document is quoted

The pass-1 working root holds `item5\tree`, a checkout of this repository
without `.git`, taken during pass 1 and therefore **before** `docs/perf/`
existed. Its `docs/` tree is byte-identical to the current worktree for every
document cited in this section except four:

| File | Difference from the current tree | Bearing on performance |
|---|---|---|
| `docs/plans/release_0_12_plan.md` | 81 changed lines. The snapshot has items 1–4 and the release ritual pending; the worktree adds items 5–7 (simulate/refinement throughput, public CIE tables, MPL-2.0), a new "§5 Simulate performance" section with the pass-1 table and the pass-2/3 summary, and rewrites the status line | **direct** — this is where the ~5 % claim and the pass-1 numbers live (§5.1, §4.1). Quotes of §5 below come from the worktree version |
| `docs/plans/color_targets_optionB_plan.md` | 9 lines: `src/navette/data/CIE/…` → `rust/navette/data/CIE/…` path moves | none |
| `docs/plans/color_targets_proposal.md` | 2 lines: the same path move | none |
| `docs/spectralweave-target-kinds.md` | 13 lines: the same path move, plus the illuminant/observer list expanded from "defaults D65 + 1931 2°" to the named set (`A`, `C`, `D55`, `D65`, `D75`, ID/FL/HP/LED/L41; `1931_2deg`, `1964_10deg`, `2006_2deg`, `2006_10deg`) | indirect — it is the colour work that motivated the CIE embedding, which the 0.12 timeline records as a non-performance change (§3) |

Everything else — including `docs/code_review.md`, `docs/remediation_plan.md`,
`docs/forward-golden.md`, `docs/implementation_review_pd.md`,
`docs/implementation_status.md`, `docs/basin-backends.md`,
`docs/physics_review_coherence*.md`, `docs/plans/smatrix/REVIEW.md` and
`docs/graded-media.md` — is identical in both, so a quote from either resolves
to the same text. `docs/perf/` appears only in the worktree, which is the
reason the pass-1 report could not cite it.

The pass-1 report itself is not a separate source either: `item5\REPORT.md` in
the working root is byte-identical to `docs/perf/2026-12-pass1-item5.md`
(§9.7), so its numbers are cited from the repository copy, and the eleven files
that surrounded it — the two campaigns, the previews, the timing tables, the
battery log and the three harness scripts — are the `item5__*` rows in
[`history-data/README.md`](history-data/README.md). The five stage snapshots
and `item5\workspace` next to them hold no result files at all.

### 12.2 `docs/plans/smatrix/REVIEW.md` — the smatrix era: 1.27× dual-pol, and two rejected builds

The Python-to-Rust `smatrix` port is the first place in this repository where a
speed claim was made against a reference implementation and defended with a
parity bound. Its numbers: **1.26–1.29×** on the ellipsometry path,
**1.28–1.30×** on unpolarized photometry, and **0.93–0.94×** on the
single-polarization path (brought up from ~0.88× by the kernel rewrite alone),
against Numba, with a parity residual of **~1e-13** and a worst observed
`Delta_R ≈ 4.6e-13`. That residual is attributed to Numba's `fastmath`
reorderings against Rust's strict IEEE arithmetic, not to an algorithmic
difference — the same distinction the 0.12.1 review later had to make again
(§8.1).

Why the first Rust version was *slower* than the Python it replaced, and what
fixed it, is the earliest instance of a pattern that recurs in §5: per-block
NumPy allocation plus a Python-boundary crossing per block. The fixes were an
inner/wrapper split, a dual-polarization solver, a monomorphized
`solve_pol_specialized`, `csqrt_fast`/`cexp_fast` (a direct algebraic
principal root instead of `atan2` + `sin`/`cos`; one `sin_cos` for the phase,
~1 ULP difference), a per-wavelength reciprocal precompute (`1/n_l` reused
across angles, turning a complex division into a multiply), rayon over points
inside `py.detach(|| …)` collecting into a struct-of-arrays, and
`codegen-units = 1` so LTO can inline the inner functions.

Two build-level ideas were **tried and rejected**, and both matter later:

* **FMA.** Contracting the complex products with `f64::mul_add` *regressed* the
  single-pol path to **~0.71×** on a portable build: without a hardware-FMA
  target feature, `mul_add` falls back to the correctly-rounded software
  `fma()`. Numba's `fastmath` uses FMA *contraction* (hardware if present,
  plain multiply-add otherwise) and never pays that cost, so it is not
  portably matchable. This is the direct ancestor of B2's design: instead of
  an unconditional `mul_add`, the 0.12.1 kernel compiles a FMA-enabled variant
  under `#[target_feature]` and detects at runtime, and it carries explicit
  numerical guards because the FMA path is *not* bit-identical (§4.4, §8.3).
  Read together, the two documents say the same thing: the instruction is
  fine, the unconditional build flag is not.
* **`target-cpu=native`.** Tested and rejected — slower on the noisy VM and
  it hurts binary portability. The 0.12 campaign kept the same posture: every
  gain had to come from code, not from a build flag that cannot be shipped.

One methodological caveat from the same report, worth recording because it
explains a gap in the numbers: the development sandbox had **one CPU**, so the
parallel claims in that era were measured on the shared VM, and the report says
so rather than quoting a speed-up it could not separate from noise.

### 12.3 `docs/remediation_plan.md` — R5.1–R5.3, and the rule that kept them separate

Three performance items in the 0.6.x line were closed with measurements, and
they are the clearest pre-0.12 precedent for how the later passes were run.

| Item | Version | Measured | What the plan got wrong, and recorded |
|---|---|---|---|
| R5.1 `unweave_collection` batch path | 0.6.13 | **1.15–2.29×** where the cost is per-fragment; the rest is DRAM bandwidth | the reference wins by aliasing the caller's buffer — a structural advantage, not a kernel one |
| R5.2 parallelize the serial derive loop | 0.6.15 | **1.42×** at 20 k and **1.73×** at 60 k on a twelve-channel request; **~1.03×** on a four-channel one | the ratio is a property of the request shape, and the plan's "only if the scaling bench shows the serial loop dominates" gate was met by R5.3's bench, not by argument |
| R5.3 `core_engine` emit path | 0.6.14 | **1.4–3.0×** across the grid; now ~0.8–1.2× numba at 20 k–60 k, still ~0.3–0.5× at 500 | *it was not the emit path*: the cost was `Solver::new` |

R5.3 is the one to read before trusting a profile-free hypothesis. The named
target was the emit path; the measurement showed **40 000 heap allocations per
call** — `n_cache` and `inv_n_cache` were `Vec<Vec<Complex64>>`, one inner
`Vec` per wavelength twice, and building them was **1.77–2.24 ms of the
2.2–2.5 ms constructor**. They became two flat wav-major `Vec<Complex64>`s of
stride `n_layers` with `layer_n(w)`/`layer_inv_n(w)` accessors, plus
`Solver::from_wav_major_flat` so the caller's layout is used directly instead
of being built and immediately re-transposed, a `OnceLock` for the eager
`flat_cache` that only `needle_gradient` reads, and `solution_to_dict` taking
the `Solution` by value to remove one copy (0.01–0.25 ms — the item's entire
named target). Bit-identity held; the fingerprint did not move.

Three further records in that item are dead ends the 0.12 passes would
otherwise have re-explored:

* **The 0.5–0.65× ratio was an artefact of numba's spinning thread pool.** The
  same Rust call at 20 000 points takes **1.52 ms alone, 2.00 ms immediately
  after a block of numba calls, 1.58 ms after a one-second pause**. Both parity
  scripts now pause between engines. `NUMBA_THREADING_LAYER=workqueue` removes
  the effect but makes numba itself ~70 % slower (1.004 → 1.721 ms), so it is
  not a fair comparison either. This is the same failure mode as §9.1 and §9.6
  — a ratio measured through someone else's runtime — found three releases
  earlier.
* **The fix sketch was refused on risk grounds.** Emitting into destination
  buffers inside the parallel map would remove ~0.02 ms of packing at the cost
  of a channel-dependent write pattern; the profile said the target was ~0.5 %
  of the call, so the `Vec<OpticalState>` stayed. A speed-up that trades a
  determinism invariant for 0.5 % is declined here in writing, which is the
  posture the 0.12 passes followed when they kept the kernel at AVX2+FMA and
  left AVX-512 and NEON out (§10 item 9).
* **A serial small-grid threshold was tried and made things worse.**
  `SOLVE_PAR_THRESHOLD = 2048` made 2 000 points **5× slower** (0.35 → 1.75 ms)
  and 500 points 1.9× slower (0.192 → 0.358 ms), because serial costs ~875
  ns/point against ~80 ns/point effective under rayon. Not taken. The 0.12
  campaign hit the identical wall from the other side: pass 1's
  fixed-minimum-split dead end and `WORK_PER_TASK`/`SERIAL_WORK` tuning exist
  because the pool wins even where its start-up looks dominant (§5.3, §5.4).

The governance line that shaped the whole sequence is in the same document:
**"Mixing a performance change into a parity port would violate §0.1 rule 3, so
it is its own item."** Performance work was separate from correctness work
before the 0.12 plan existed, and the 0.12.1 release kept the same split: the
four AVX2 defects were fixed and reviewed under the accuracy contract (§8),
not folded into a speed commit.

### 12.4 `docs/code_review.md` — the complexity map, and the bug that had to be fixed first

The review that produced the remediation plan also produced the hotspot list
the later passes worked from: `needle_gradient` at **cyclomatic complexity 96
with 31 parameters**, the Levenberg–Marquardt driver at **34**, and their
neighbours. *(Inference, not a recorded claim)* the 0.12 passes land where that
list points — the LM solver-base share in `c5`, the needle path in B1/P7 —
which is consistent with the list having been read as a map rather than a
critique.

Its §3.2 is the reason this belongs in a performance history at all: a
**confirmed Névot-Croce (rtype 5) transmission bug**, where the same factor was
applied to `t` as to `r`, so `R + T = 0.9247` instead of 1 at σ = 10 nm on a
near-matched interface. It was fixed in `52e9b2d` (R1.1) and completed in
`343c7bc`; the current code computes `nevot_croce_factors` with separate
factors for the two directions. The relevance is sequencing: roughness factors
are evaluated per interface, so a graded span multiplies the interface count,
and any speed-up of the interface loop would have preserved a defect whose
symptom (energy not conserved) only appears on rough interfaces. Fixing the
physics first is what made the later interface-count arithmetic (§12.10)
meaningful.

### 12.5 `docs/forward-golden.md` — the baseline a speed-up must not move

34 cases across UV, VIS and NIR grids, with tolerances of 1e-12 on
intensities, 1e-9 on phases and 1e-8 relative on GD/GDD/TOD/FOD, and a
**bit-for-bit** baseline for the engine itself. The document states the rule
the whole 0.12 campaign ran on: **"A performance change must pass against the
baseline unchanged."** It also states the baseline's philosophy, which is
uncomfortable and deliberate:

> The baseline pins today's numbers, defects included: its job is to catch
> drift. Each defect is a strict xfail in `test_forward_physics.py`, so a fix
> flips it. Drop the mark and regenerate in the same change.

Three of those pinned defects were found while building it, and all three are
the kind a speed-up can silently lock in: multi-angle synthesis scored keys
against the last angle's curves (sin θ axis vs degrees — fixed by making both
`Radians`), synthesis `T` into an absorbing substrate took the backward channel
and divided by a near-zero `Re(y_exit)` (fixed to the forward
`|t_fwd|²·Re(y_exit)/Re(y_0)`), and transmitted Stokes `S2_T`/`S3_T` lacked the
exit-medium factor, so `DOP_T` of a coherent stack fell below 1 whenever the
exit index differed from the ambient (0.658 for a film on glass). The second
fix moved every `sim_T*` by up to 1.1e-14 on transparent substrates and the
baseline was regenerated — which is exactly the "regenerate in the same
change" clause in use, and the reason §2.5 distinguishes a *bit-exact* pass
from a *defect-fixing* one.

### 12.6 `docs/implementation_review_pd.md` — the oracle precedent

Two sections of this review are the methodological ancestor of §8. Its §1.3
proves bit-exactness **by an alternative route**: evaluating a length-1 row and
a full-length row through different code paths and showing them bitwise
identical across four grids. Its §1.6 checks the phase against an independent
oracle — max error **1.8e-15** over all angles, **8.9e-16** at a single angle —
and shows what the frozen index would have given instead: **off by 0.226 rad**.
That gap between the two candidate references (a few ULP vs a quarter radian)
is the argument the 0.12.1 review reused when it had to decide whether an
AVX2 result was "different" or "wrong" (§8.1, §8.2): the reference has to be
independent, or the comparison cannot tell a reassociation from a defect.

### 12.7 `docs/implementation_status.md` — a green battery is not a portable change

The status snapshot records `pytest validation -q` at **763 passed, 1 skipped**
(the skip needs the `opt-minpack-lm` feature) locally, against a **red CI**:
the needle pin recorded `cf753a91…` and the CI machine got `5c309813…`. That
is the same lesson §5.8 records for `lm_check.py` and §9.4 for the oblique
pins, three releases earlier: a fingerprint that matches on one machine is not
a claim about the arithmetic, and a performance change that shifts the last
bits must be verified on more than the machine that produced it.

### 12.8 `docs/basin-backends.md` — what the solver choice costs

Basin 1.15.0, Rust 1.97.0, one thread, 21 timed runs per row on a shared cloud
VM ("compare backends within a row, not against other machines"). Median wall
time in ms / residual calls, analytic Jacobian:

| Case | Built-in TRF | Basin full TRF | Basin QR LM |
|---|---:|---:|---:|
| Two films, near optimum | 2.02 [2.00–2.04] / 25 | 2.67 [2.57–2.75] / 28 | 3.79 [3.38–3.99] / 38 |
| Three films, near optimum | 2.92 [2.85–3.02] / 32 | 3.06 [3.02–3.13] / 33 | 1.72 [1.64–1.80] / 18 |
| Upper thickness bound | 0.516 [0.509–0.559] / 7 | 0.581 [0.563–0.602] / 7 | 0.239 [0.231–0.256] / 3 |
| One-film interior control | 1.54 [1.42–1.68] / 21 | 1.23 [1.17–1.27] / 21 | 0.997 [0.953–1.02] / 17 |

The recorded file behind that table is `history-data/benches__basin_backends.json`
(140 results, provenance `0.7.27` / `603c699`, `RAYON_NUM_THREADS = 1`, 2
logical CPUs, 21 repetitions), and it shows why the document's column headers
have to be read carefully: the "Built-in TRF" column is the `trf` backend
(2.019 ms median on the two-film case), **not** the `builtin` one, which the
same file records at 1.833 ms and which the document leaves out. It also
carries `minpack_lm` (1.727 ms on the same case) and the two `argmin`
backends, whose medians on the three-film case are 21.45 ms (Gauss–Newton) and
45.89 ms (trust region) against 1.719 ms for Basin QR LM — an order of
magnitude, from the same physics and the same build.

Two behavioural findings sit beside the table: from a distant 10 nm start on the
one-film interior problem, **Basin QR LM saturates at the 1000 nm bound** with
cost 249.17 — moving inward lowers the cost, so it is not a constrained
optimum, and the run is reported as `StuckAtBound` at the price of one extra
residual evaluation; and a Basin 1.15 `NumericalNoProgress` surfaces as
`Stalled`. For a performance history the reading is narrow but firm: backend
choice moves end-to-end optimization by tens of percent to an order of
magnitude while doing the same work, so a solver speed-up has to be quoted
**within** a backend. That is why the 0.12 numbers separate `simulate` from
2-iteration refinement, and never quote an end-to-end gain against a different
optimizer.

### 12.9 `docs/plans/spectralweave-optimization-notes.md` — a plan with no measurements

A consolidated implementation plan for the spectral data path: `xxh3`-keyed
wavelength signatures, a string intern table behind `LazyLock` + `DashMap`,
`Arc<[f64]>` frame buffers and `Arc<SpectralDataFrame>` handles for true
zero-copy, an `RwLock` frame/key-map cache, partial target matching, and the
`mimalloc` global allocator. It is mostly Rust code blocks with **no timings,
no profile and no benchmark** anywhere in the file, so nothing in it can be
counted as a result. It stays in the idea ledger (§6) as an idea; the 0.12
record cites none of its items. The reason to list it here is that it is the
one place where "we could make this faster" was written down at length without
a number, and the ledger marks it accordingly — the discipline the rest of this
history depends on.

### 12.10 `docs/graded-media.md` — where a speed-up would change the model

Two rules in this document bound any optimisation of the interface loop.

**Névot-Croce belongs on the spans you meant, not on the expansion.** rtype 5
applies a factor at *every* boundary it is set on, and a graded span's sublayer
boundaries are boundaries: switching rtype 5 on across a 504-span rugate means
**1511 interface factors**, not the handful the author had in mind. That is not
merely expensive, it is outside the model — Névot-Croce is a small-perturbation
result valid for σ ≪ λ **and** σ ≪ the layer thickness, and a sublayer is thin
by construction, so the second condition fails first (a 37 nm span at 3
sublayers gives 12 nm rows; σ = 3 nm is already a quarter of a row).

**The thin-gradient floor.** Sublayer thickness is the span thickness divided
by the sublayer count, so at default settings a **3 nm gradient is three 1 nm
rows**, below the usual `clamp_min_nm` of 2 nm. Those rows are **not deleted**:
the thin-layer sweep filters on `optimize`, and a sublayer is not an
independent parameter — the span is.

Both rules exist because the cheap version of each change is wrong in a way
that would look like a speed-up. Dropping sub-`clamp_min_nm` rows, or
collapsing the per-boundary factor to one factor per span, would reduce work
and change the answer; the documents forbid it in advance, which is why no 0.12
pass proposed collapsing factors or dropping rows, and why the accuracy
review's standard was an ablation against an oracle rather than a comparison
against the previous build (§8.2).

### 12.11 The physics reviews — accuracy context, no timings

`docs/physics_review_coherence.md` and its `_r2` draft verify seven coherence
and incoherence findings line by line (C1 the synthesis pipeline ignoring
`coherent: false`, C2 Mode A's Stokes vector, C3 missing thickness sanity, C4
gain media mangled per path, C5 half-space flags ignored, C6 the front-block
caveat on the wrong docstrings, C7 no independent incoherent validation), all
**CONFIRMED**, each with the code path named. They contain no performance
measurement at all, and are cited here only because C7 — the absence of an
independent incoherent oracle — is the gap that the forward-golden suite
(§12.5) and the 0.12.1 ablation matrix (§8.1) were built to close.

### 12.12 `docs/implementation_review_pb.md` — the only measurement of what a ×K environment costs

The Phase-B review covers the multi-environment series (0.7.1–0.7.7, `98ae05e`
… `05370e1`, fork point `2bb57e2`). Its finding **M5** is the one performance
measurement in that whole line of work, and it exists because a plan gate asked
for something nobody had measured: gate (c) required "K=2 wall time ≈ 2 ×
single-solve ± concatenation noise", and round 1 found the second half pinned
nowhere — not in the DONE section, not in the CHANGELOG, not in a test; the
bench measures K = 1 only, and the plan's §6 limitation 6 asserts the ×K cost
as inherent without measuring it.

Measured on 12 films, 61 wavelengths, 2 angles, identical surroundings, **LM
pinned to one iteration**, best of 9 whole runs, two sessions:

| K | best run | vs K = 1 |
|---|---|---|
| 1 (flat path) | 1.748 / 1.713 ms | 1.00 |
| 2 | 3.484 / 3.661 ms | **1.99 / 2.14** |
| 3 | 4.918 ms | 2.81 |
| 4 | 6.104 ms | 3.49 |
| 6 | 8.712 ms | 4.99 |

So K = 2 is 2 × K = 1 within the noise; beyond that each further environment
costs 1.31–1.35 ms against 1.71–1.75 ms for the first, about **0.74 × a full
environment**, because the per-run fixed cost (request JSON, compile, spec)
amortizes. Nothing superlinear.

The part worth keeping is why the LM has to be pinned. A run left to converge
answers a different question: the K = 2 residual vector is twice as long, so
the LM takes a different number of iterations, and K = 1 additionally takes the
flat path (`envs: if k == 1 { None }`). Measured that way the *same problem*
reads **11 × K = 1** (42.7 ms → 477.0 ms) — "an iteration count wearing a wall
clock" — and that number says nothing about the branch. The review records the
wrong measurement next to the right one because the wrong one is easy to take
and looks alarming. This is the same class as §5.8 and §12.3's spinning numba
pool: a ratio that measures the harness, not the change.

Two further numbers from the same series belong in the record because they are
the bench's own reference band: at 0.7.5 the phases are assemble 131.5 µs,
simulate 37.5, merit-only 3.3, simulate+merit 40.8, eval 299.8 (against a
126.2 / 38.9 / 3.6 / 42.5 / 292.0 baseline, +4.2 % on assemble and +2.7 % on
eval attributed to machine state), and re-measured after the review's edits
assemble 143.3 µs / simulate 38.8 / merit-only 5.0 / simulate+merit 43.8 / eval
302.0 — which the review calls *"the same machine-state band"* it recorded
before the edits. The merit bits are the half that cannot drift for machine
reasons, and both fingerprints held.

### 12.13 `docs/implementation_review_c.md` — "a twin is evidence, not proof"

The C-series review (0.6.44, `823b7ab`, 2026-09-13) contains no timings at all.
It is cited here for one methodological sentence, because it is the earliest
statement of the rule the 0.12.1 accuracy review later applied to the AVX2
kernel:

> … settled the two behaviour claims with independent probes rather than by
> reading the twins that ship with the fix (a twin written by the same hand as
> the fix is evidence, not proof).

Applied to performance, that is why B1 and B2 were compared against the previous
build *and* against an mpmath/oracle matrix rather than against the tests that
shipped with them (§8.1), and why the 0.12.1 review's ablations were run as
separate builds rather than read off the patch (§8.2).

### 12.14 `docs/plans/synthesis_open_items.md` — the work that would have added cost

This plan records what synthesis deferred: **W3** (capability check), **W5**
(transforms in the needle), **W6** (incoherent synthesis, first cut in that
change), **W7** (material identity), **W8** (new target types, including
GDR/T, GDDR/T, TODR/T and FODR/T × s/p), plus D10 (pinned films untouched by
inflate and the clamp sweep) and the two-notions-of-"total-thickness" debt in
§1.3. None of it is a speed-up, and that is the point for this history: every
deferred item on the list *adds* per-evaluation work, and the order-of-work
section puts correctness ahead of throughput. The one performance-relevant
follow-up in the same line of work is recorded in §12.12: a real gate for the
×K cost needs a bench, and a bench wants `simulate_all` / `merit_multi` on the
Python surface (neither is exposed) or a Rust-side harness. That gap is in §10
as an open item.

### 12.15 `docs/plans/general_fit_plan.md` — the one plan with an explicit analytic-vs-FD benchmark

This plan replaces finite-difference columns in the fitting Jacobian with analytic
ones, and unlike almost every other plan in the tree it ships the before/after
numbers in the same document (`examples/fit_perf.rs`, best of three, 32 threads,
same iterations and χ² in each row):

| Case | FD | analytic | Speed-up |
|---|---:|---:|---:|
| `coat20` (22 free parameters, 453 residuals) | 53 ms | **18 ms** | 2.9× |
| `coat20` with witness samples | 54 ms | **25 ms** | 2.2× |
| `coat20` with an nk table | 37 ms | **20 ms** | 1.9× |

Single-threaded, a `coat20` Jacobian costs **9.9 evaluations instead of 44**;
fits on nk data alone (0.2 ms) are unchanged within 10 %. The document is also
honest about what the change *cannot* fix: the Sellmeier nk case still hits the
iteration cap with exact derivatives, because it is ill-conditioned (a B/C
trade-off), not because the differences were noisy.

Two decisions in it belong in this history because they are performance
judgements recorded at the time rather than discovered later:

* **Index perturbation columns were left undone, with the cost named.** In
  `coat20` the two Cauchy `A` columns take four of the Jacobian's ~8
  evaluations, so they are the largest remaining cost; the plan puts the depth
  integral over a layer out of scope for that phase instead of pretending the
  remaining 2.9× is exhausted.
* **A global stage is judged on evaluations and hit rate, not on wall time.**
  Native DE (seeded, generated in parallel and collected in order — "same bits
  on any thread count") is compared against `basin_de` at 16 seeds each: on the
  phase-4 coating both solve 16/16 and the median evaluations to reach
  10 × χ²(truth) is 2305 for native DE against basin's 3000; on the rugged case
  (4× thicker, one curve, budget 4000) native DE solves 11/16 and basin 10/16,
  with a median best χ² of 35.5× against 46.7× χ²(truth). Reporting
  deterministic evaluation counts is the same discipline `KPIN` applies in
  §12.12, applied to a stochastic optimizer.

Two neighbouring plans in the same folder record the opposite outcome — a
performance idea **declined with a measurement-free but decisive reason**:
`docs/plans/structure_plan.md` and `docs/plans/rust_first_plan.md` both dismiss
memoizing layer expansion because it costs "per expansion — unmeasurable against
µs–ms workloads, no memoization". That is an optimisation rejected *before*
being built, on the grounds that the work is three orders of magnitude below the
thing being timed — the earliest appearance of the "size the target first" rule
that §5.2's forecasts later failed.

### 12.16 What the earlier record adds to the 0.12 story

* **Three dead ends recur, and are recognisable.** A serial threshold for small
  grids (R5.3, 5× slower), a fixed split that ignores the pool (pass 1), and an
  unconditional `f64::mul_add` on a target without hardware FMA (smatrix era,
  0.71×). Each was measured, rejected, and written down; none had to be
  rediscovered in 0.12 because the record said so.
* **The posture predates the campaign.** Bit-exactness as the default, a
  golden baseline that pins known defects, performance work kept out of parity
  ports, and a reference that must be independent — four rules that the 0.12
  and 0.12.1 work followed without re-deriving them.
* **The method predates it too.** The rebench investigation (§5.1) contributed
  interleaving, pinned thread counts and fingerprint checks; the smatrix and
  R5.x items contributed the same-build, same-input comparison and the
  pause-between-engines correction that §5.8 later needed again.

---

## Appendix A — re-deriving the tables

The medians in §4 are medians over `round` within each
`(stage, case, threads)` group. In Python, with any of the files in
`history-data/`:

```python
import json, statistics as st, collections

def medians(path, metric):
    g = collections.defaultdict(list)
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            g[(r["stage"], r.get("case"), str(r["threads"]))].append(r)
    return {k: st.median([r[metric] for r in v if r.get(metric) is not None])
            for k, v in g.items()}

m = medians("docs/perf/history-data/pass3__matrix_final_4way.jsonl", "sim_us")
print(m[("p3_c5", "base", "1")], m[("07ca063", "base", "1")])
```

* Pass 1: `item5__item5_trials.jsonl`, metrics `simulate_us`, `refine_us`.
* Pass 2: `pass2__final_aligned.jsonl`, same metrics; B1/B2 in
  `pass2__b1_al.jsonl`, `pass2__b2_al.jsonl`.
* Pass 3: `pass3__matrix_*.jsonl` and `pass3__p3_c*.jsonl`, metrics `sim_us`,
  `an_ms`, `fd_ms`; B1/B2 in `pass3__matrix_b1_b2.jsonl`.
* Rebench: `rebench__*.jsonl`, metric `timing.simulate_best_s` (seconds;
  multiply by 1e6), grouped by `label` and `rayon_num_threads`.
* `bench_eval` phases: `rebench__bench_eval_defaults.jsonl`,
  `phases.simulate` and `phases.eval` (seconds).
* UTF-16 files: `iconv -f UTF-16LE -t UTF-8 file` before reading
  (`item5__battery.txt`, `item5__timings.txt`, `item5__preview-*.txt`,
  `pass2__battery.txt`, `pass3__battery.txt`, `pass3__summary_4way.txt`).

Percentage change = `(new / ref - 1) * 100`, computed from the medians, never
from a rounded percentage.

## Appendix B — glossary

| Term | Meaning here |
|---|---|
| `simulate` | `SmatrixContext.simulate(stack)` — one solve of the (wavelength × angle) grid |
| `simulate_with_deposits` | the same solve while accumulating per-layer field deposits; the Jacobian path |
| analytic / FD refinement | `refine_thicknesses_report` with an analytic Jacobian or with finite differences |
| `an_ms`, `fd_ms`, `sim_us` | the metric names in the matrix JSONL (ms, ms, µs) |
| point | one (angle, wavelength) pair |
| point-layer | point × layer, the work unit the Rayon rules use (`512`, `2048` cut-offs) |
| `c1_al` … `c5_al` | pass-2 aligned stage builds; `c2_al` is the rejected pool prototype, `c2_compact_al` the committed sweep |
| `p3_c1` … `p3_c5` | pass-3 snapshots; `p3_c3` rejected, `p3_c3_opt` = LM cache (§9.2) |
| B1 | `s_left` reuse in `simulate_with_deposits` |
| B2 | 4-wide AVX2+FMA kernel over four wavelengths |
| fingerprint | the little-endian hex of the merit's f64 bits (e.g. `46dc154d6946ee40`) |
| pin | a recorded SHA-256 of a design/curves digest that a regression test compares against |
| `eval` | in `bench_eval.py`, a whole call including assembly; *not* the sum of the phases (§5.9) |
