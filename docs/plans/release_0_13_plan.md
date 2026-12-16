# Release 0.13 plan

Planning for 0.13.0 has not started. This file collects the items deferred into
it so they are not lost; scope and order are decided when planning begins.

## Deferred into 0.13.0 planning

### D1. Re-run the 0.12.1 performance comparison and keep the raw data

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

### D2. Write the hoisted grid

0.12.3 gives the saved-fit reader a section default: `sections.fit.wavelengths`
supplies the grid for `data` and `nk_data` entries that omit their own
(`docs/fitting.md` §6; `fill_section_wavelengths` in
`rust/navette/src/fit/request.rs`). Nothing writes it yet, on purpose — the
reader ships one release ahead of the writer, so a 0.13 file loads in 0.12.3.

Work:

1. Add `shared_grid=` to `FitProblem.to_document` and `save`, off by default,
   so a caller opts into one grid for the whole `fit` section.
2. Write a per-entry grid where it is needed: an entry whose wavelengths differ
   from the shared grid keeps its own, which the reader already prefers.
3. Whatever the default becomes, a saved file must still load in 0.12.3. That
   is what the reader-first order bought, and it is the constraint the change
   has to respect.

Source: `docs/plans/release_0_12_3_plan.md`, "Out of scope (deferred to the 0.13
plan)", D2. The same list holds D3-D5 (a `curves=` option on `fit()` /
`evaluate()`, the pool for the other JSON doors, `orjson` as a declared
dependency); they are not detailed here.
