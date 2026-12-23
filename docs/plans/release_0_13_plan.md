# Release 0.13 plan

D1 to D5 and D7 are done and part of 0.13.0. D6, the removal of the
Kramers-Kronig converter, is planned for 0.15.0. This file keeps the items
deferred into 0.13.0 and the work that went into it outside the plan.

## Work added to 0.13.0 outside the plan

- Corrected Kramers-Kronig transform (issue #8, PR #9): `TaucLorentz`,
  `CodyLorentz` and `BSplineEps` keep the FFT with the read-back, E = 0
  extension and band-limited kernel fixes; `UBF` uses its own quadrature below.
- Converter for old Kramers-Kronig parameters (issue #8, PR #10):
  `convert_kk` and `convert_kk_document`, planned for removal in 0.15.0 (D6).
- Small-grid `simulate` fix (PR #11): the calling thread computes while the
  thread pool wakes up, between 2 048 and 32 768 point-layers; see
  `docs/perf/2026-12-rebench-0.12.1.md`.
- Exact UBF transform (PR #12): ε₁ by a converged quadrature at the wanted
  energies instead of the FFT; `Eg >= 0` and `gamma` in 0 to 3.9.
- One-sided slopes at refused values (PR #13): when one probe is refused, the
  slope comes from the allowed side.

## Deferred into 0.13.0 planning

### D1. Re-run the 0.12.1 performance comparison and keep the raw data

**Done for 0.13.0:** `docs/perf/2026-12-rebench-0.12.1.md`. The published numbers held
and were updated. The run found `simulate` on `wl_61` at 16 threads 27 %
slower than in 0.12.0, which is fixed for 0.13.0 as well.

The 0.12.1 performance claims have no raw results behind them:

- The CHANGELOG `[0.12.1]` table (simulate −51 / −26 / −21 % vs 0.12.0, FD
  refine −44 / −34 / −28 %, analytic refine −20 / −8 / −6 %, graded layers
  −71 %) was measured during development, but the run that matches the
  released, guarded kernel (`eec2453`) was not stored.
- The README and CHANGELOG composite against `07ca063` (simulate −76 / −54 /
  −44 %) does not reproduce from the two documented benchmark sets
  (`docs/perf/HISTORY.md` §9.3(b)).

Work:

1. Build snapshots of `8ceea66` (0.12.0), `eec2453` (0.12.1) and `07ca063`
   (before the 0.12 work), each with `maturin develop --release` from the repo
   root.
2. Run `validation/benches/synthesis/bench_conditions.py` on all three with the
   realistic case set at 1 / 16 / 32 threads, `--rounds 2` or more.
3. Store the JSONL under `docs/perf/history-data/` and add a short report in
   `docs/perf/`.
4. If the numbers differ from the published ones, correct the CHANGELOG
   `[0.12.1]` table and the README performance rows, and note the correction in
   the 0.13.0 CHANGELOG entry.

While the snapshots are built, the same run can settle open items 3
(`ext_small` / `wl_61` at 16 / 32 threads under the 2048 cut-off) and 8 (the
B1 16-thread regressions) in `docs/perf/HISTORY.md` §10.

Source: `docs/perf/HISTORY.md` §10 item 1.

### D2. Write the hoisted wavelength grid in saved fit files

**Done for 0.13.0.** `shared_grid=` defaults to `False`, so default files still
load in 0.12.2. Only the document writer hoists; the per-dataset `to_json()` and
`FitProblem.to_json()` do not.

0.12.3 teaches the reader a section-level `fit.wavelengths` that `data[]` and
`nk_data[]` entries may omit, but writes nothing new
(`docs/plans/release_0_12_3_plan.md` §3). Writing it is a file-format change,
so it waits for 0.13:

1. Add `shared_grid=` to `FitProblem.to_document` and `FitProblem.save`, and
   emit the hoisted form when every dataset shares one grid.
2. Decide whether the default flips to `True`. Files written that way do not
   load in 0.12.2 or earlier; 0.12.3 and later read them.
3. Decide whether `Dataset.to_json()` / `NkDataset.to_json()` gain the flag,
   or whether only the section writer hoists. 0.12.3 chose to keep both
   per-dataset.
4. Update `docs/fitting.md` §6 from "read since 0.12.3" to "written from 0.13".

### D3. A `curves=` option on `fit()` and `evaluate()`

**Done for 0.13.0**, as described here.

After every fit, `curves_json` (`rust/navette/src/fit/request.rs:624`) runs one
more `simulate` to build the curves. A caller who only wants parameters pays
for it anyway. A `curves="full" | "none"` keyword, defaulting to `"full"`,
would let them skip it. It is new public surface, so it is out of 0.12.3. The
0.12.3 array door already stops sending the measured data back, so a
`"simulated"` middle option is no longer needed.

### D4. The array pool for the other JSON doors

**Done for 0.13.0** for `tournament`, `benchmark` and `draw_truth`. The rest
stay on JSON: at 2 001 wavelengths each takes less than 4 ms in total
(`validation/benches/fit/bench_other_doors.py`).

0.12.3 moves only `fit_program` / `evaluate_program` to the array door. The
other doors still carry arrays as decimal JSON: `generate_json`,
`tournament_json`, `benchmark_json`, `truth_json`, `to_solver_json`,
`fit_dispersion_json` and `table_to_model_json`. Measure them with the 0.12.3
bench first, and move only the ones where marshaling shows up.

### D5. `orjson` as a declared dependency

**Done for 0.13.0:** an extra, `navette[fast]`, not a dependency.

0.12.3 uses `orjson` in `FitProblem.to_json` only when it is installed. Decide
whether to declare it, as a dependency or an extra, based on the 0.12.3 bench
numbers with and without it.

### D6. Remove the Kramers-Kronig converter (planned for 0.15.0)

`convert_kk`, `convert_kk_document` and `legacy_kk_nk` only exist to carry
parameters fitted with 0.12.3 or earlier over to the transform corrected in
0.13.0 (issue #8, PR #9 and #10). They are not meant to stay. When preparing
0.15.0, remove:

1. `src/navette/fit/kk_convert.py`, and its import, `__all__` entries and
   docstring lines in `src/navette/fit/__init__.py`.
2. `validation/regression/fit/test_kk_convert.py`, `gen_kk_legacy.py` and
   `golden/kk_0_12_3.json` beside it.
3. The converter section in `docs/fitting.md` §5 and the pointer to it in
   `docs/materials-dispersion-usage.md`.
4. The advice to convert in `warn_kk_unmarked` (`src/navette/config/program.py`)
   and in the gate's message; point to 0.14 there. The `kk_transform` mark and the
   warning itself stay (D7).

Name the removal in the 0.15.0 changelog, and point to 0.14 as the last
version that converts. The code carries a matching `TODO(0.15.0)`.

### D7. Warn when an old file holds a Kramers-Kronig model?

**Done for 0.13.0:** documents with such a material are saved with a top-level
`kk_transform: 2`, and loading one without it warns. The schema version stays 4,
so files without these models still load in 0.12.3; marked ones are refused there.
The mark is meant to outlive the converter.

The question was, from issue #8: Loading a program saved by 0.12.3 or earlier with
a `TaucLorentz`, `CodyLorentz`, `UBF` or `BSplineEps` material gives no
warning, although its parameters may need converting. The file records neither
the navette version nor whether it was converted, so a precise warning needs a
file-format change.
