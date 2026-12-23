# Fitting

`navette.fit` fits any scalar of a model to measured data: film
thicknesses, group factors (index, extinction, thickness), and the numbers
of any dispersion model. A spectrum fit and a dispersion fit use one engine,
and both can run in a single residual vector. The engine is Rust
(`navette::fit`). The Python module builds the request and reads the reply.

Two runnable examples:

- `examples/fit_coating.py` reverse-engineers a 6-layer coating. It uses a
  staged strategy, a tournament, a benchmark and progress, and shows how to
  stop a fit.
- `examples/fit_optical_constants.py` covers a dispersion model for a
  measured n table, and a film's thickness and Cauchy index taken from an
  instrument file in percent.

## 1. A problem

```python
from navette.fit import Dataset, Environment, FitProblem, Parameter, fit

problem = FitProblem(
    model=sections,       # a program's sections: materials, groups, structures, ...
    environments=[Environment("sample", ambient="air", substrate="glass",
                              stack=[{"structure": "ar"}])],
    data=[Dataset("R", "R_avg", wl, measured, sigma=0.002, angle_deg=8.0)],
    parameters=[Parameter(select="kind=thickness"),
                Parameter("group[H].n_factor", lb=0.95, ub=1.05)],
)
report = fit(problem, progress=print)
print(report.summary())
```

| Piece | Meaning |
|---|---|
| `model` | A program's `sections`. The model is the program's architect, or its single structure, plus its material library and groups. With no structures it is a dispersion-only fit. |
| `Environment` | A measured sample: a chain of `stack` items between an optional `ambient` and `substrate` half-space. A stack item is `{"structure": s, "inverted": False, "repeat": 1}` or `{"layer": material, "thickness": d}`. Program structures are films only, so a sample is normally declared here. |
| `Dataset` | A spectrum in solver convention: `channel`, `wavelengths` in nm, `values`, and `sigma` (one number or one per point). Optional keys are `angle_deg`, `env`, `weight` and `window=(lo, hi)`. `env` defaults to the first declared environment. |
| `NkDataset` | Optical constants of one `material`. `columns` maps `n`, `k`, `eps1` or `eps2` to `(values, sigma)`. |
| `Parameter` | One scalar (`addr`) or a selector (`select`). Optional keys are `value`, `lb`, `ub`, `scale`, `log`, `fixed`, `tags` and `prior=(p0, sigma)`. |
| `Tie` | A follower that moves with its driver: `target = factor * driver + offset`. A follower is never a parameter itself. |
| `sets` | Named unions of selectors, the units a strategy orders. |
| `lsq` | Solver settings: `backend` (`"builtin"`, the default, or `"trf"`; `navette._smatrix.available_lsq_backends()` lists what the build carries, and the optional cargo features add `minpack_lm`, `argmin_*`, `basin_*`), `max_iterations`, `max_evals`, `ftol`, `xtol`, `gtol`, `jacobian` (`"analytic"`, the default, or `"fd"`; see below). |

Channels are the synthesis channel names:

- reflection and transmission: `Rs`, `Rp`, `Ts`, `Tp`, `R_avg`, `T_avg`
- absorption: `A_s`, `A_p`, `A_avg`
- ellipsometry: `Psi_R`, `Psi_T`, `Delta_R`, `Delta_T`
- polarization: `DOP_R`, `DOP_T`, `Diattenuation_R`, `Diattenuation_T`, `Retardance_R`, `Retardance_T`
- phase: `phi_rs` and the rest of the `phi_*` channels, and `PDts`/`PDtp`

An unknown name lists the known ones.

### The Jacobian

By default (`"jacobian": "analytic"`) the fit builds its own Jacobian:

- **Thickness columns are exact.** A parameter that only moves layer thicknesses (a film's thickness, a group's `thick_factor` or `thick_summand`, graded and sliced layers included) is differentiated through the stack. This applies to coherent stacks read through `R`, `T` or `A` channels. All such columns together cost about three evaluations, instead of two evaluations each.
- **Dispersion columns on nk data are closed form** for `Konstant` (`n`, `k`), `Cauchy` (`A`, `B`, `C`), `Sellmeier` (`B1`..`C3`) and `Drude` (`omega_p`, `gamma`, `epsilon_inf`).
- **Everything else is differenced, but only where the parameter can act.** A parameter's column is recomputed only on the samples and nk datasets it can change, and is exactly zero elsewhere. Differenced entries are bit for bit those of `"fd"`.

`"fd"` differences every column over every residual: it is the cross-check, and the escape hatch if a result is ever in doubt. The two agree to about 1e-6 relative. Exact columns are also free of the rounding noise central differences pick up when a parameter's step is tiny (a summand starting at 0, say).

When one of a parameter's two difference probes is refused — a `bandwidth` below 0, an angle above 90°, UBF `Eg` below 0 or `gamma` outside 0 to 3.9, for example — the slope comes from the allowed side. A fit can therefore start at the limit itself (`bandwidth` 0, 90°, `Eg` 0, or `gamma` 0 or 3.9) and standard errors exist there. Both `jacobian` modes do this, except the optional `basin_trf` backend with `jacobian="fd"`, which uses its own differences. The start value itself must still be one the model accepts.

### Addresses and selectors

An address names one scalar:

| Address | Scalar |
|---|---|
| `layer[S:i].thickness` | the thickness of film row `i` (from 0) of structure `S`. A shared or repeated structure is one parameter. |
| `group[G].n_factor`, `k_factor`, `thick_factor`, `thick_summand` | a group's factors |
| `material[M].A` | a top-level number of material `M`'s model |

A selector picks several:

| Selector | Picks |
|---|---|
| `*` | everything |
| `kind=thickness` | by kind: `thickness`, `grading`, `roughness`, `interface`, `gradient`, `group`, `material` |
| `tag=H` | parameters carrying the tag |
| `set:name` | the members of a set |
| anything else | a glob on the address: `material[TiO2].*`, `group[*].n_factor` |

A `select` declaration expands over every address the model has. It skips
addresses that are declared explicitly elsewhere in the list, so an
explicit declaration overrides what a selector would give.

The built-in sets need no declaration:

- one per kind: `thicknesses`, `grading`, `roughness`, `interfaces`,
  `gradients`, `groups`, `materials`;
- `material[X]` and `group[G]` for every material and group a parameter
  names.

## 2. The report

`fit` and `evaluate` return a `FitReport` with these fields:

- the fit quality: `chi2`, `chi2_reduced`, `aic`, `bic`;
- the size of the problem: `n_residuals`, `n_free`;
- one `FittedParameter` per parameter (`start`, `value`, `std_error`,
  bounds, `at_bound`);
- `covariance` and `correlation`;
- how the solve ended: `termination`, `iterations`, `evals`, `backend`;
- the `curves`: measured, simulated and sigma per spectrum and per nk
  column.

Use `report.parameter(addr)` for one parameter, `report.values()` for all
values, and `report.summary()` for a printable table. `plot_fit(report)`
draws the curves (it needs matplotlib).

`evaluate(problem)` returns the same report at the start values without
moving anything. It is the model's prediction for your data.

Both take `curves="full"` (the default) or `curves="none"`; any other
value is refused. With `"none"` you only get the numbers: `report.curves`
is then empty and the simulation that fills it does not run. Everything
else in the report is the same.

Strongly correlated parameters show up as large error bars and
off-diagonal correlations near ±1. The fitted curve can still be right
when the individual numbers are not; the Sellmeier part of
`fit_optical_constants.py` shows this.

## 3. Strategies

A fit runs in one stage named `fit` with everything free, or by a
`Strategy`. A strategy is a list of `Stage`s, and each stage frees the
selectors in `free` and holds everything else at its current value:

```python
from navette.fit import Stage, Strategy

strategy = Strategy("thick first", [
    Stage("thicknesses", free=["kind=thickness"], window=(500, 900)),
    Stage("all", free=["*"], accept="if_better"),
])
report = fit(problem, strategy)
```

| Stage key | Meaning |
|---|---|
| `datasets`, `weights`, `window` | Restrict or reweight the data for this stage. |
| `kind` | `"lsq"` (the default). `{"scan": {"param": sel, "points": n}}` tries `n` values of one parameter across its bounds, then runs LSQ. `{"multi_start": {"starts": n, "sampler": "lhs", "seed": 0}}` runs LSQ from `n` sampled points and keeps the best. `{"global": {"method": "de", "budget": n, "seed": 0}}` searches the same box with at most `n` chi2 evaluations, then runs LSQ from the best point found. `method` is `"de"` (native differential evolution, DE/rand/1/bin, the default) or `"de_best"` (DE/best/1/bin, greedier), both in every build; `"basin_de"`, `"de_inject"` (DE with a Nelder-Mead polish of its best member) and `"cma_es"` are basin's and need a build with the `opt-basin` feature (without it the stage refuses). `population` overrides the method's population size. |
| `lsq` | Solver settings for this stage. |
| `repeat` | `"once"`, or `{"until_no_gain": {"rel": 1e-3, "max": 5}}`. |
| `accept` | `"always"` or `"if_better"`. |

`report.stages` holds each stage's χ², runs, evals and whether it was
accepted.

### Progress and stopping

`fit(problem, progress=cb)` calls `cb(event)` with one of four events:

- `{"event": "stage_start", "stage", "name", "free"}` when a stage begins;
- `{"event": "improved", "stage", "evals", "chi2"}` each time χ² drops
  within a stage;
- `{"event": "searched", "stage", "evals", "chi2"}` each time a global
  stage's search finds a lower χ², before its LSQ polish;
- `{"event": "stage_end", "stage", "name", "chi2", "accepted"}` when a
  stage ends.

The callback may be called from several threads during a multi-start
stage. If it raises, the fit stops and comes back as a `ValueError` that
names the exception. This is how a GUI cancels a fit.

### Comparing strategies

Generators describe families of strategies:

- `orderings(sets)`: one stage per set, in every order, then a polish stage.
- `groupings(variants)`: each variant is a list of blocks freed together.
- `cumulative(sets)`: free the first set, then the first two, and so on.

`generate([...])` expands them and returns `(strategies, notes)`. A family
with more orders than `cap` (default 24) is sampled with a seed, and the
notes say so. Pass `sample=(count, seed)` to choose the sample yourself.

- `tournament(problem, strategies)` runs every strategy on the problem's
  data and ranks them by χ². It returns `(entries, notes)`.
- `benchmark(problem, strategies, seeds)` checks whether strategies find
  the right answer. For each seed it calls `draw_truth`, which draws a
  "true" model from the program's error laws (group `error_mask`, std
  devs), simulates its data, fits from the nominal start, and scores how
  well the truth is recovered. Its `summary()` ranks the strategies.

## 4. Instrument data

Instruments write data in their own conventions: units, percent, Δ range
and sign, and tan Ψ/cos Δ forms. `to_solver(raw, convention)` converts one
instrument record into `Dataset`s. `from_solver(id, data, convention)`
converts them back, so the round trip gives the same file.

A convention is a preset name from `conventions()`, such as `"nm_deg"`,
`"nm_deg_percent"`, `"ev_deg"` or `"nm_deg_tan_cos"`. It can also be a
dict, typically a preset with σ set:

```python
conv = {**conventions()["nm_deg_percent"], "sigma": {"constant": 0.2}}
data = to_solver({"id": "R", "quantity": {"spectrum": "R_avg"}, "angle": 8.0,
                  "abscissa": wl, "columns": [r_percent]}, conv)
```

σ is given in the instrument's units and is converted with the values. It
defaults to unit weight.

### The instrument as fit parameters

A real instrument also departs from its nominal settings. A `Dataset`'s
`instrument` holds those departures, and each is a fit parameter
`data[<id>].<field>`:

| Field | Meaning | Default bounds |
|---|---|---|
| `angle_offset` | added to the angle of incidence, rad | ±0.0524 (3°) |
| `wavelength_shift` | the point read at λ was taken at λ + shift, nm | ±5 |
| `scale`, `offset` | the model reads `scale·v + offset` | [0.8, 1.2], ±0.1 |
| `bandwidth` | Gaussian slit FWHM, nm; intensity channels only | [0, 20] |

```python
Dataset("T", "T_avg", wl, t, sigma=0.002, instrument={"bandwidth": 2.0})
Parameter("data[T].bandwidth"), Parameter("data[T].wavelength_shift")
```

The selector kind is `instrument`, and the sets `instruments` and
`data[<id>]` are built in. Bandwidth's slope is zero at zero, so a
bandwidth fit should start from a positive value. A dataset whose
angle or wavelengths move is solved on its own, which costs one more
solve per evaluation.

## 5. Dispersion models

- `fit_dispersion(spec, nk_data, parameters=None, lsq=None)` fits one
  material spec to `NkDataset`s. It returns `(fitted_spec, report)`.
  Without `parameters`, every number of the spec is free, except a
  `Table`'s data and a mixer's constituents.
- `table_to_model(table, candidates)` fits each candidate model to a
  `Table` spec and ranks them by BIC, best first. BIC here uses the
  Gaussian form that estimates the noise scale, so the ranking does not
  depend on an assumed σ.

To fit a film's dispersion together with its thickness, put the model's
numbers (`material[M].*`) and the thickness in one `FitProblem`.
`NkDataset`s and spectra can share that problem.

`UBF` refuses `Eg` below 0 and `gamma` outside 0 to 3.9 (ε₁ diverges at
4); its default fit bounds are `gamma` in [0, 3.9] and `Eg` >= 0. Do not
start `gamma` close to 3.9: n changes so steeply there that a fit can end
in a poor solution.

### Converting Kramers-Kronig models fitted with 0.12.3 or earlier

Up to 0.12.3, `TaucLorentz`, `CodyLorentz`, `UBF` and `BSplineEps` returned
a slightly wrong n (issue #8). Parameters fitted with those versions
absorbed the error. For `UBF` that includes the part of ε₂ above 80 eV,
which the old transform dropped. `convert_kk` converts one spec and
`convert_kk_document` a saved program or materials file. You choose the
mode, because the parameters do not show where they came from:

| Mode | Parameters came from | What happens |
|---|---|---|
| `keep` | the literature, other software | unchanged; the report shows how far n moves |
| `refit_data` | a navette fit, measured n, k at hand | refitted to the data; the best option |
| `refit_curve` | a navette fit, measurement gone | recovered from the old fit's optimum, or refitted to the curve the old version returned |

```python
from navette.fit import convert_kk, convert_kk_document

result = convert_kk(spec, "refit_curve", wavelengths=wl)
print(result.summary())
new_spec = result.spec

doc, reports = convert_kk_document(json.loads(text), {
    "TiO2": "refit_data",                 # uses the file's own fit.nk_data
    "aSi": {"mode": "refit_curve", "wavelengths": wl, "hold": ["osc[*][2]"]},
    "Ta2O5": "keep",
}, window=(300, 1200))
```

- For `refit_curve`, pass the exact `wavelengths` of the original
  measurement, the `sigma` of n and k if they were weighted differently, and
  in `hold` the parameters the old fit kept fixed. A converged least-squares
  fit meets one equation per free parameter, and that is enough to work out
  the corrected parameters without the measurement: in the test cases they
  are as good as a refit to it. The report then says `method: optimum`.
- If the old fit had not converged, or a parameter sat at its bound, those
  equations have no solution. The converter falls back to a plain refit to the
  old curve (`method: curve`) and adds a note. That is common for `UBF` with
  two or more oscillators; errors of 1e-3 to 2e-2 are typical, so use
  `refit_data` there if you can.
- A `window` alone samples evenly in wavelength. If the measurement had other
  points the error can be ten times larger or more, up to 2e-2 for `UBF`.
- The converted curve does not match the old one exactly, and should not:
  the old fit missed the measurement where the transform was wrong.
- Never use `refit_curve` on literature parameters. It would build the old
  error into them.
- Single parameters can move a lot, above all in `UBF`, while the curve
  barely changes. `hold` keeps the ones you name.
- `convert_kk_document` updates start values and bounds in the `fit` section
  but leaves every `prior` as it is. The report names those on converted
  parameters: one centred on an old fitted value would pull the next fit back.
- Convert a file once. `convert_kk_document` marks its result (below) and
  refuses a file that has the mark.
- Film thicknesses and other scalars fitted together with such a material
  also absorbed part of the error. Rerun those fits.

`legacy_kk_nk(spec, wavelengths)` returns what 0.12.3 did.

The converter is temporary and planned for removal in 0.15.0. Convert old
files before then.

**The `kk_transform` mark.** A document saved with one of these four models
carries `"kk_transform": 2` at its top level: its parameters belong to the
corrected transform. Loading one without the mark warns and names the
materials (`FitProblem.load`, `FitProblem.from_document`, `load_program`,
`load_document`). Convert the document, or add the key by hand if the
parameters are right as they are. Saving a problem that was loaded without the
mark does not add it. navette 0.12.3 and earlier refuse a marked file as having
an unknown key; they would compute a different n from it. Documents without
such a material are written as before.

### Free-form optical constants

For a material no formula describes, three models make the optical
constants themselves the parameters:

| Model | Params | Between knots |
|---|---|---|
| `PointWise` | `wavelengths`, `n`, `k` | linear, held at the ends |
| `Spline` | `wavelengths`, `n`, `k`, `method` | `pchip` (default), `makima`, `linear`; held at the ends |
| `BSplineEps` | `energies` (eV, ≥ 4), `eps2`, `epsilon_inf` | ε₂ a cubic B-spline (zero outside), ε₁ by Kramers-Kronig |

Each knot value is a parameter, `material[X].n[3]`, and a declaration
`Parameter(select="material[X].*")` expands to every knot. Bounds are per knot:
n > 0, k ≥ 0, ε₂ ≥ 0. k and ε₂ are read as max(value, 0). `PointWise`
with one point per wavelength needs several independent measurements
per wavelength (R and T, several angles) and a smoothness prior:

```python
FitProblem(..., smoothness=[("X", "n", 0.01), ("X", "k", 0.005)])
```

Each `(material, param, sigma)` adds one residual
`(v[i-1] - 2 v[i] + v[i+1]) / sigma` per inner knot, fixed knots
included. The report lists them as the dataset `smoothness`.
`examples/fit_freeform.py` fits a spline film and a wavelength shift.

## 6. Saved fits: the program `fit` section

A `FitProblem` is a program document (schema version 4) with a `fit`
section. `problem.save(path)` and `FitProblem.load(path)` write and read
it, and `problem.to_document()` gives the dict. A program loader also
accepts the section, and `LoadedProgram.fit` holds it as a dict. The
section's keys mirror the dataclasses:

```json
{"schema_version": 4, "kind": "program", "sections": {
  "materials": [...], "groups": [...], "structures": [...],
  "fit": {
    "environments": [{"name": "sample", "ambient": "air", "substrate": "glass",
                      "stack": [{"structure": "ar"}]}],
    "data": [{"id": "R", "channel": "R_avg", "angle_deg": 8,
              "wavelengths": [...], "values": [...], "sigma": 0.002}],
    "nk_data": [{"id": "e", "material": "TiO2", "wavelengths": [...],
                 "columns": [{"quantity": "n", "values": [...], "sigma": 0.01}]}],
    "parameters": [{"select": "kind=thickness"},
                   {"addr": "group[H].n_factor", "lb": 0.95, "ub": 1.05}],
    "ties": [{"driver": "layer[a:1].thickness",
              "targets": [{"target": "layer[b:1].thickness", "factor": 1, "offset": 0}]}],
    "sets": [{"name": "H", "members": ["tag=H"]}],
    "strategy": {"name": "thick first", "stages": [...]},
    "coherence_mode": 0,
    "lsq": {"backend": "trf"}
  }}}
```

Floats are written and read back bit-exactly, so a saved fit reproduces
its χ².

**Shared wavelength grid (read since 0.12.3, written from 0.13).** In a
saved document, `sections.fit.wavelengths` supplies the grid for entries
in `data` and `nk_data` that omit their own `wavelengths`. An entry's
explicit grid takes precedence. The chosen grid must have one wavelength
per measured value in the spectrum or in each `nk_data` column.
`problem.to_document(shared_grid=True)` and `problem.save(path, shared_grid=True)`
write the grid once at `sections.fit.wavelengths` when every `data` and
`nk_data` entry shares the same grid (same length, bit-identical float64
values), and leave `wavelengths` out of the entries; with differing grids,
or no datasets, they write the ordinary per-entry form. The default
`shared_grid=False` keeps each entry's wavelengths. Hoisted files need
navette 0.12.3 or later to load.

This is the shape a file holds. At run time `fit()` and `evaluate()` send
the same document with each numeric array replaced by a `{"$pool": i}`
marker and the arrays themselves as a pool of NumPy arrays (§7); `save()`
writes the inline shape above, unchanged.

## 7. From Rust

The engine has these entry points:

- `navette::fit::fit`, `run_strategy` and `fit_program`, which take a
  program JSON with a `fit` section;
- the explorers in `navette::fit::explore`;
- the JSON doors in `navette::fit::doors` (the strategy tools, `truth`,
  `to_solver`, `from_solver`, `conventions`, `fit_dispersion`,
  `table_to_model`), which take JSON text and return JSON;
- the request doors `navette::fit::request::fit_program` and
  `evaluate_program`, which take the document with its numbers inline and
  return the full `curves`; the binding names them `fit_program_json` and
  `evaluate_program_json`;
- the array doors `fit_program_arrays` and `evaluate_program_arrays` in the
  same module, which take the document with each numeric array replaced by
  a `{"$pool": i}` marker plus the pool of arrays, and return the report
  with one `(simulated, kept)` pair per curve. They are private to the
  bindings, and `navette.fit.fit()` and `evaluate()` are what call them;
- `tournament_arrays`, `benchmark_arrays` and `truth_arrays` in
  `navette::fit::doors`, which take the same markers and pool. They are what
  `tournament()`, `benchmark()` and `draw_truth()` call.

`fit_watched` and `run_strategy_watched` take a `Watcher`, a progress
callback that can stop the fit.
