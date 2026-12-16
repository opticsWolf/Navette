# Release 0.12.3 plan

Status: planning. No code changed yet.
Base: `main` at `e842024` (0.12.2). Work on `dev_0_12_3`, branched from `main`.

0.12.3 is a patch on the 0.12 line. Two rules:

- **Nothing a user can observe moves except time.** Every fit and evaluation
  returns the same numbers to the last bit; no pin is re-recorded
  (`test_needle_pin.py` digests, the bench fingerprint
  `62003.29065983721 / e2db154d6946ee40`); the solver is not touched.
- **Nothing breaking, and no new public surface.** No new parameter on a
  public function, no new saved-file shape written, no changed default. Work
  that needs any of those is deferred to `docs/plans/release_0_13_plan.md`
  (D2–D5). The one allowed addition is that the reader of saved files learns
  a shape nothing writes yet (§3), so 0.13 can start writing it.

Scope: the fit request/response path. Measured data crosses the Python/Rust
boundary as decimal JSON text, and crosses it more than once.

1. `fit_program_json` spends substantial time in JSON marshaling on large
   grids: a private NumPy array door replaces JSON for the arrays.
2. Shared wavelength grids are repeated per band: the reply stops carrying
   them at all (§2); the saved file learns to read a hoisted grid (§3).
3. `.tolist()` / `orjson` in `navette/fit/__init__.py`: the Python-side writer
   builds lists one `float()` at a time.

## The cost, and where it is

For the 16-band, 2001-point case of the source note (16 `(channel, angle)`
datasets sharing one grid, 32 016 points), one `fit()` call moves the arrays
across the boundary twice, out and back, and each crossing costs a decimal
formatting and a parse:

| | Path | Code |
|---|---|---|
| out | Python list building, `float()` per element | `_floats`, `src/navette/fit/__init__.py:91` |
| out | `json.dumps` of the whole program document | `FitProblem.to_json`, `src/navette/fit/__init__.py:436` |
| out | `serde_json` parse with `float_roundtrip`, twice (`from_str`, then `load_program_json` re-parses the same text) | `request_from_json`, `rust/navette/src/fit/request.rs:249-257`; feature at `rust/navette/Cargo.toml:55-57` |
| back | `serde_json` serialize of `curves` | `curves_json`, `rust/navette/src/fit/request.rs:624` |
| back | `json.loads` plus one `np.asarray` per curve | `src/navette/fit/__init__.py:645`, `Curve.from_json` `:514` |

The reply is the heavier half. `curves_json` echoes `wavelengths`, `measured`,
`sigma` and `simulated` for every band, so 16 × 4 × 2001 floats come back, and
three of those four arrays are data Python sent in the first place. Nothing in
the code trims this today: `fit_program` and `evaluate_program`
(`request.rs:714-731`) always call `curves_json` in full, and `plot_fit`
(`src/navette/fit/__init__.py:876-879`) reads all four arrays.

The note's numbers (~150–250 ms of marshaling on 32k points, >50 % of the JSON
size lost to repeated grids, 3–5× on Python-side serialization) come from an
ad-hoc run whose raw data was not kept. That is the failure mode
`docs/perf/HISTORY.md` §9.3 records for the 0.12.1 table; §0 exists so this
release does not repeat it.

## 0. Baseline first, on `e842024`

Nothing is measured after the fact.

1. Build 0.12.2 with `maturin develop --release` **from the repo root** (run
   from `rust/navette-py` it installs a stray top-level `_navette` that
   `navette` never imports, and the bench times the wrong build). Confirm a
   release build; `validation/benches/_bench_common.py` `require_release()`
   refuses a debug one.
2. Add `validation/benches/fit/bench_request_cost.py`, the case set reused by
   every later item: the 16-band / 2001-point problem, plus 1 band × 2001 and
   16 bands × 51 for shape contrast. It times, separately, with medians of
   ≥ 5 rounds: `problem.to_json()`, `json.dumps` alone, `evaluate()` end to
   end, `fit()` end to end, `json.loads` of the reply, and the reply byte size.
   Store the JSONL under `validation/benches/fit/results/`.
3. Save a reference report from this build for a one-off local comparison
   (§Verification, "Against 0.12.2"). It is not a CI golden: fit results go
   through the platform maths library, and the needle pins already need one
   digest per OS.
4. Write `docs/perf/2026-12-fit-marshaling.md` with the baseline table, and add
   the row to `docs/perf/README.md` and `docs/perf/HISTORY.md` §4.

## 1. Item 3: `.tolist()` and `orjson` in the writer

`_floats` (`src/navette/fit/__init__.py:91`) is
`[float(v) for v in np.asarray(x, dtype=np.float64).ravel()]`, one Python
`float()` call per point, on every writer path: `Dataset.to_json` (`:233`),
`NkDataset.to_json` (`:282`), `to_solver_json_text` (`:820-822`) and the
material tables.

- Replace the body with `np.asarray(x, dtype=np.float64).ravel().tolist()`. The
  dtype cast **stays**: `.tolist()` alone turns an integer array into Python
  `int`s, which writes `1` where the schema says `1.0` and breaks `f64`
  deserialization on a `sigma` slot. The floats are the same objects either
  way, so the text is unchanged.
- Use `orjson` in `FitProblem.to_json` (`:436`) only, behind
  `try: import orjson` with a `json.dumps` fallback. `orjson.dumps` returns
  `bytes`; decode to `str`, because `fit_program_json` takes `&str`. Not in
  `save()` (`:439`): it writes `indent=1`, and orjson has only `OPT_INDENT_2`,
  so the saved file would change. `orjson` stays optional, with no new entry
  in `pyproject.toml`; the bench reports both.
- Both writers emit shortest round-trip decimals, so values stay bit-exact.
  orjson may spell an exponent differently (`1e-7` vs `1e-07`), which
  `serde_json` reads either way. One difference: a non-finite value is written
  as `null` by orjson and as `NaN` by `json`. Rust rejects both, so a NaN in
  the data still fails, only with a different message. Keep the existing
  rejection tests passing on both paths.

Risk: none to results. Tests: round-trip an integer-typed
`Dataset.wavelengths` and a `sigma` given as a list, asserting the parsed
document holds floats; run the writer tests with and without orjson.

## 2. Item 1: a private NumPy door for the arrays

Today `fit()` (`src/navette/fit/__init__.py:630`) is
`_native().fit_program_json(problem.to_json(strategy), progress)`, and the
reply is `json.loads`-ed (`:645`). Every `Dataset` and every material table
(`TableMaterial`'s `n_data` / `k_data`, in the document's `materials` section,
not in `fit`) crosses as decimal text, and every curve comes back the same way.

**Request.** Add `_fit.fit_program_arrays(program_json, arrays, callback)` and
`_fit.evaluate_program_arrays(program_json, arrays)`. These are private
(`_fit`), not public API.

- The document keeps its shape, but every numeric array is replaced by
  `{"$pool": i}`, and `arrays` is a `Vec<PyReadonlyArray1<f64>>`. Python builds
  the pool with `np.ascontiguousarray(x, dtype=np.float64)`, so lists and any
  dtype still work. One pool entry per array, with no content deduplication:
  copying 16 × 2001 floats is ~256 KB, and one entry per slot cannot alias two
  datasets by mistake.
- The pool arrays are copied into owned `Vec<f64>` before `py.detach`, because
  the fit releases the GIL and a borrowed view cannot cross it. That copy stays.
  What goes is the decimal formatting, the text transfer, and the
  `float_roundtrip` parse. The plan claims exactly that, and nothing about
  zero-copy.
- Rust parses the text once, then resolves the markers in one recursive walk
  over the `Value` before anything reads it. That covers `fit.data[]`,
  `fit.nk_data[]` and `sections.materials[].n_data` / `.k_data` in one place,
  with no per-struct change. It must refuse an out-of-range index, a pool entry
  used twice or never, and a marker in a scalar slot. `config.rs` already has
  the `Value`-level seam (`load_program_parts`,
  `rust/navette/src/config.rs:730`): it gains `load_program_value(raw: Value,
  grid)`, and `load_program_json_prefixed` (`:719`) becomes a wrapper over it.
  `request.rs` gains `request_from_value(raw: Value)`, and `request_from_json`
  becomes `from_str` plus `request_from_value`, which also removes today's
  second parse of the same text. `data_grid` (`request.rs:260`) runs on the
  resolved `Value`, so it sees real numbers.

**Reply.** Do not send back what Python sent. For each curve, the array door
returns, in the pool:

- `simulated`, as today;
- `kept`, the indices of the points inside the window (`Dataset::kept`,
  `rust/navette/src/fit/data.rs:272`), as `u64`.

The JSON part keeps `id`, `kind`, `env`, `channel` and `angle_deg`. `angle_deg`
stays Rust's value (`angle.get().to_degrees()`), because it can differ in the
last bit from the `angle_deg` Python sent. Python then builds each `Curve`
from its own `Dataset` by `id`: `wavelengths[kept]`, `values[kept]`, `sigma`
broadcast and indexed the same way as `sigma_at` (`data.rs:263`), plus
`simulated`. These are the same floats Rust would have echoed, so `Curve`
keeps its four `np.ndarray` attributes bit-for-bit, and `plot_fit` and user
code do not move. This also removes the repeated-grid half of the reply
completely: no wavelength array crosses back at all.

- `fit_program_json` and `evaluate_program_json` stay unchanged, with their full
  `curves`. They are the JSON contract of `docs/fitting.md` §6 and of
  `navette::fit::fit_program`, and the comparison in §Verification needs them.
  `Curve.from_json` keeps reading the full form, which the other doors
  (`doors.rs:222`) still return.
- Register both functions in `rust/navette-py/src/fit.rs`'s `#[pymodule]` and in
  `src/navette/_fit.pyi`, so `tools/check_pyi_sync.py` stays green.

Risk: rebuilding a curve from the wrong dataset, or with the wrong indices.
Guards: §Verification's two-door comparison, and a test whose datasets have
different windows, grids and scalar-versus-array `sigma`.

## 3. Item 2, file half: read a hoisted grid

Today every `data[]` and `nk_data[]` entry repeats `wavelengths`. Teach the
reader a section default `fit.wavelengths` that entries may omit; write nothing
new.

- `FitSection` (`rust/navette/src/fit/request.rs:72`) gains
  `wavelengths: Option<Vec<f64>>`. Fill it in at the `Value` level, in the same
  pass that resolves pool markers: an entry with no `wavelengths` inherits the
  section's. Doing it before anything reads the document matters, because
  `data_grid` (`request.rs:260`) collects the loader's grid from
  `data[]`/`nk_data[]` `wavelengths` only. Without the fill, a hoisted file
  would reduce it to `[550]`, and the material-table checks would run against a
  one-point grid.
- `FitProblem.from_document` fills each `Dataset` the same way, so the Python
  object is identical whichever shape was read.
- Refuse a document that has neither a section grid nor a per-entry grid, and
  one whose entry grid and section grid disagree in length with its `values`.
- Nothing writes the hoisted shape in 0.12.3. The writer (`shared_grid=`) and
  any default change are D2 in the 0.13 plan. Reader first, one release ahead,
  so that 0.13 files load in 0.12.3.
- Document the shape in `docs/fitting.md` §6 as "read since 0.12.3, written
  from 0.13".

## Order

1. Branch `dev_0_12_3` from `main` (`e842024`).
2. §0 baseline, bench and reference report on that build.
3. Item 3: smallest, no API, and it also speeds up `to_solver_json_text`.
4. Item 1: request and reply door in one pass.
5. §3 reader.
6. Docs, CHANGELOG, version bump, wheels, verification battery.

## Verification

- **Two doors, one answer (the main check, in CI).** In one process, on one
  machine, run every case through the JSON door (`fit_program_json` /
  `evaluate_program_json`, then `Curve.from_json`) and through the array door,
  and compare parameters, χ², covariance, correlation, and every curve's four
  arrays with `==` on the bits (`np.array_equal` on `.view(np.uint64)`, NaN
  included). This is platform-independent, because both doors run the same
  solver on the same machine. Cases: the 16-band problem, windows that keep
  different points per dataset, scalar and array `sigma`, a table material,
  an `nk_data` set, a strategy run, and a curve with a non-finite simulated
  point (the JSON door turns it into `null`, which `Curve.from_json` must
  read back as NaN, the same as the array door). One Rust test in
  `request.rs`'s test module compares `request_from_json` with
  `request_from_value` on the resolved document; one pytest
  (`validation/regression/fit/test_fit_doors.py`) does the end-to-end
  comparison.
- **Hoisted-grid reader.** The same problem saved per-entry and hand-hoisted
  loads to equal `FitProblem`s and gives bit-equal reports.
- **Against 0.12.2 (local, once, reported).** The §0 reference report against
  the 0.12.3 build on the same machine, bit-for-bit, with the result recorded
  in the `docs/perf/` report. Not a CI test.
- **Pins unchanged.** `test_needle_pin.py` (both OS digests) and the bench
  fingerprint pass without re-recording.
- **Gates.** `cargo test --workspace`, `cargo clippy --workspace --all-targets
  -- -D warnings`, `cargo fmt --all --check`, `python -m pytest validation`, and
  the seven `tools/check_*.py` gates CI runs (`check_exposure`,
  `check_cie_sync`, `check_pyi_sync`, `check_message_whitespace`,
  `check_review_docs`, `check_target_matrix`, `relicense_headers --check`).
- **Bench.** §0's script, before and after, raw JSONL stored. The targets
  are reported, not asserted: most of the ~150–250 ms marshaling share of one
  `evaluate()` on the 32k-point case gone, the reply text down to scalars and
  ids, the writer 3–5× faster. There should be no regression above noise on
  the `simulate` / refine matrix.

## Release hygiene

- Version sites: `pyproject.toml:14`, `Cargo.toml:9,33`, `Cargo.lock`,
  `src/navette/__about__.py:12`, `README.md:404`, `site/index.html:58,369`.
- CHANGELOG `## [0.12.3] - the fit marshaling pass`, with `### Performance`, and
  `### Changed` for the hoisted-grid reader. State in the entry that no pin
  moved and no public signature changed, so both claims are checkable.
- Docs: `docs/fitting.md` §6 (the hoisted grid, read-only); the `docs/perf/`
  report; `docs/perf/README.md` and `HISTORY.md` rows.
- Release order, as for 0.12.2: merge `dev_0_12_3` into `main` with
  `--no-ff`, push, wait for CI, check that PyPI and crates.io lack 0.12.3, then
  tag the merge commit `v0.12.3` ("navette 0.12.3") and push the tag. Then
  merge `main` into `dev_0_13`, as `15aaea0` did for 0.12.2.

## Out of scope (deferred to the 0.13 plan)

- D2: writing the hoisted grid (`shared_grid=` on `to_document` / `save`, then
  the default).
- D3: a `curves=` option on `fit()` / `evaluate()`, which would let a caller
  skip the post-fit `simulate` that `curves_json` runs.
- D4: the pool for the other JSON doors (`generate_json`, `tournament_json`,
  `benchmark_json`, `truth_json`, `to_solver_json`, `fit_dispersion_json`,
  `table_to_model_json`). Item 3 already speeds up their writers.
- D5: `orjson` as a declared dependency.
- Any solver change.

## Decisions taken

1. **No `curves=` parameter in 0.12.3, and the reply default does not
   change.** The draft gave as a reason that "the internal request path
   already stops echoing what nothing reads". That is not true: both
   `fit_program` and `evaluate_program` always build the full `curves`, and
   `plot_fit` reads all four arrays. The array door makes the question moot
   instead. By returning only `simulated` and `kept`, and rebuilding the rest
   from Python's own datasets, it removes the echo with no API change. Skipping
   the curves entirely is a new option, so it is D3.
2. **No content-keyed pool.** One pool entry per array slot. Deduplication saves
   ~256 KB of copying on the largest case, and it would let one wrong index
   alias two datasets silently.
3. **`Dataset.to_json()` / `NkDataset.to_json()` stay per-dataset.** Whether
   they ever gain a hoisted form is part of D2.
