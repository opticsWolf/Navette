# Release 0.12 plan

Status: release in progress. Items 1–7 are implemented on `dev_0_12`,
including color additions 1–4, the rebench and docs pass, three bit-exact
speed-up passes, the public CIE tables and the MPL-2.0 relicense. The
version sites are bumped to 0.12.0 and the release notes and README are
written; the tag, the wheels, the crates.io publish and the verification
battery are still pending.
Base: `main` at 0.11.0 (`3b27941`).

Scope:

1. Issue #5 Phase 2: absolute normalization for bounded intensities. **Breaking.**
2. Issue #4: accept cos θ near grazing incidence. Additive.
3. New color targets: distances that ignore lightness, and a white-point reference. Additive.
4. Before the release: rebench and a docs pass.
5. Improve simulate and refinement throughput while preserving bit-exact results.
6. Public CIE tables: one embedded copy in the crate, typed accessors, named illuminants and observers.
7. Relicense to MPL-2.0, mechanically: SPDX headers, manifests, docs, `LICENSE`.

## 1. Issue #5 Phase 2: normalization (breaking)

Today in `linear` mode a tolerance is a fraction of the curve mean (`nf = 1 / |mean|`).
A reflectance target near zero therefore gets a window thousands of times too tight.
PR 1 (shipped in 0.11.0) added `normalization_mode="absolute"`, a warning, and the
`resolve_norm(raw, mode, spectral)` entry point. Phase 2 is a change inside `resolve_norm`
(`rust/navette/src/spectralweave/targetweaver.rs`).

- **`auto` resolves to `absolute` for R/T/A/RB/TB/AB.** The `log` branch stays first
  (`t_min > 0` and max/min >= 100x), so high-dynamic-range targets (stopbands at 1e-4)
  still use log. Only the current `linear` fallback changes. Log, phase, complex and
  unbounded labels are unchanged.
- **Explicit `linear` refuses a near-zero curve** (`scale < norm_floor`) at intake, and
  the error names `"absolute"`. Use a refusal, not a threshold or clamp: a threshold only
  moves the discontinuity, and a clamp gives an all-zero curve `nf = 1 / floor`.
- **The linear scale becomes `mean(|t|)`.** For non-negative curves this equals
  `|mean|`. It removes the zero-mean cliff for signed labels (S1-S3, Diatt), whose
  results change.
- **Release hygiene:** re-record `test_differential.py`, `test_needle_pin.py` (Windows
  and Linux digests) and the bench fingerprint once. List all three changes as breaking
  in the changelog. Users who relied on the old weighting set `normalization_mode="linear"`.

## 2. Issue #4: cos θ input

The solver takes `sin_theta` only and recovers `cos θ = sqrt(1 - sin²θ)`, which loses
precision below cos θ ≈ 1.5e-8 (about 1e-5° from grazing).

- Add `Solver::new_with_cos(wavelengths, sin_theta, cos_theta, ...)`. The incidence
  medium `n0 cos θ0` uses `cos_theta` directly; layer cosines still come from `sin_theta`.
  Python gets an optional `cos_theta=` argument.
- Internal callers that hold the angle as `Radians` compute `cos(θ)` from the angle.
- Tests: compare against the closed-form characteristic-matrix reference from the issue
  (stacks A, B, C) at cos θ = 1e-7 ... 1e-12.
- Document the limit on `Solver::new`.

## 3. Color targets

The color-demand implementation lives in
`rust/navette/src/smatrix/synthesis/color_merit.rs`.

### Distance without lightness

| Distance | Ignores lightness | Notes |
|---|---|---|
| **Δu′v′** (CIE 1976 UCS) | Exactly | Standard for light sources and LED binning (ANSI C78.377). Much more perceptually even than xy. Recommended. |
| Δxy | Exactly | Uneven: just-noticeable regions vary about 20:1. Fine for reporting, poor as a merit. |
| Δa\*b\* = √(ΔC\*² + ΔH\*²) | Partly | a\*, b\* shrink with lightness: the same chromaticity gives smaller a\*b\* at L\* = 10 than at L\* = 60. A ~0.5 % AR reflection sits at L\* ≈ 4-5. Still the usual way AR reflected color is specified. Hue angle h is nearly lightness-invariant; chroma C\* is not. |
| ΔE2000 with large kL | Downweights the ΔL term | kL, kC and kH default to 1. Same darkness caveat as a\*b\*. |

### Additions

1. **Done — channel tolerances.** `tolerances` broadcasts a scalar or
   takes one value per channel. `None` in a sequence ignores that
   coordinate. Named distances use the scalar divisor `tolerance`.
2. **Done — quantities and distances.** `uv76` names the CIE 1976 u′v′
   pair and is the only quantity for `DeltaUV`. `DeltaAB` takes Lab or
   LCh, converting LCh references to Lab. `DeltaE2000` accepts kL/kC/kH.
3. **Done — white references.** `reference="white"` resolves at compile
   time and retains a flag alongside the resolved numeric coordinates.
   The full-range white is independent of the sample's wavelength
   window. Lab/LCh store `[100, 0, 0]` and use `DeltaAB` or Channels with
   L* ignored. LCh Channels also requires hue ignored. `uv76` uses the
   white's chromaticity pair. `XyY` requires Y ignored. Only `uv76`
   and `XyY` white references allow `reference_illuminant` as a named
   CIE source or explicit spectrum, using the demand observer. Other
   quantities use explicit numeric references.
4. **Done — distance radius.** A named distance accepts finite
   `within >= 0` and penalizes the squared exceedance beyond that
   radius. Omitted and zero radii use the exact-distance calculation.
   Inside and at a positive radius the gradient is zero. Outside, a
   finite-difference probe can cross the edge. Channels uses its
   coordinate-wise tolerances.
5. **Later (not 0.12):** Duv and CCT against the Planckian locus.

Color demands do not pass through `TargetWeaver` normalization, so this work does not
interact with item 1.

## 4. Before the release

- **Done — rebench.** Measured in `D:\navette_rebench\REPORT.md`. The ~5 % had
  no committed benchmark behind it and does not reproduce: 0.11 vs 0.10 is
  +1.92 % paired median in the default-thread sample and +0.16 % at one
  thread, and even that paired ratio ranges −2.51 % to +6.37 % over the 24
  quiet-host rounds (`REPORT.md` §4.1). Current `dev_0_12` is +0.67 %
  paired vs 0.10 and −1 % vs 0.11, so the 0.12 work added no step. The bench
  fingerprint `46dc154d6946ee40` and all 244 residuals are identical at
  0.10, 0.11 and head. The reproducible part is a ~2 % parallel-path gap;
  its attribution to `300c170` (gradient interlayers) is a hypothesis, not
  proven — that commit changes no simulate source and the step is absent at
  one thread.
- **Done — docs pass.** README (normalization and its migration, color
  targets, the incidence cosine, the embedded CIE catalog and the
  `cie-data` feature), `docs/spectralweave-target-kinds.md`
  (normalization floor/refusal and the 0.11 migration),
  `docs/materials-dispersion-usage.md` rewritten against
  `navette.materials` with runnable examples, and a historical banner on
  `docs/materials-architecture.md`. The target matrix and the site snippet
  were re-checked against the built extension.
- **Pending — usual release ritual:** the version sites are bumped; what
  is left is the verification battery, a check of PyPI and crates.io for
  the number, then the tag `v0.12.0` and the publish.

## 5. Simulate performance

Synthesis materializes wavelength-major indices and reciprocals once per
sweep. The simulator and standalone solver size Rayon tasks by points ×
layers and use the enclosing pool when called from a worker. Lossless
square root and exponential paths preserve signed zeros. LM reads the
layer count directly when sizing its pool.

The table gives median `simulate` latencies in µs across six interleaved
Windows `bench_eval` rounds against `07ca063`.

| Rayon threads | Before | After | Change |
| ---: | ---: | ---: | ---: |
| 1 | 155.76 | 130.48 | −16.2% |
| 8 | 48.21 | 45.91 | −4.8% |
| 16 | 37.67 | 33.89 | −10.0% |
| 32 (default) | 41.63 | 41.28 | −0.9% |

The default-pool medians were within the timing spread, and sixteen
threads still gave the lowest latency on this fixture. A two-iteration
thickness refinement ranged from 5.7% faster at one thread to 2.4% slower
at the default count. All 120 timing processes matched the merit
fingerprint `46dc154d6946ee40`. The Windows needle pin, differential
tests, and full verification battery passed.

### Passes 2 and 3

The numbers above came from a small fixture (61 wavelengths, 0° and 30°,
lossless materials). Two further passes measured and optimized a 17-case
matrix of realistic conditions (`validation/benches/synthesis/bench_conditions.py`).
The baseline case is 24 films, 301 wavelengths, 5 angles, different s and p
targets, and dispersive materials. The other cases vary spectral range,
angle count (including oblique-only and 29 angles), targets, absorbing
layers, roughness, interfaces, graded layers and film count.

- **Pass 2:** one s/p solve at normal incidence, compact intensity sweeps,
  reused per-thread scratch, and an LM cache of everything that is not a
  thickness.
- **Pass 3:** a parallel column-major QR, parallel Jacobian assembly, an LM
  cache of cosines and Fresnel amplitudes, and reuse of reversed interfaces
  in alternating stacks.
- **Cache guard:** the LM cache is used only when every parameter is a
  thickness. Debug builds re-check it after every step.

Against `07ca063`, the baseline case is:

| | 1 thread | 16 threads | 32 threads |
|---|---|---|---|
| `simulate` | −51 % | −42 % | −31 % |
| refine, analytic | −38 % | −41 % | −34 % |
| refine, finite differences | −57 % | −54 % | −44 % |

Every case gave bit-identical results across all four builds. New pins in
`test_oblique_and_normal_pin.py` cover oblique angles with different s and
p targets. Reports, rejected ideas, and the two open patches that change
results are in `docs/perf/`:

- **B1:** `s_left` reuse.
- **B2:** an AVX2 kernel.

## 6. Public CIE tables

The 97 original DataCite JSON files live in `rust/navette/data/CIE/`.
The default Cargo feature `cie-data` embeds them for Rust and Python.
Disabling the feature leaves the compact D65 and 1931 2° kernel tables
available. CI compares the compact defaults with their canonical sources.

Rust exposes keys, raw JSON, parsed tables, and typed illuminant and
observer accessors through `navette::color::cie`. Python exposes
`navette.data.cie_names()` and `load_cie_table(*parts)`. The loader accepts
the original `"CIE"` prefix. `data_path` is removed. The target compiler
uses the same case-sensitive catalog names for sample and reference
illuminants and observers. A named illuminant selects the 1 nm variant
where available.

## Order

1. #5 Phase 2 (breaking, needs the longest soak).
2. #4.
3. Color items 1-4.
4. Rebench and docs.
5. Simulate speed-ups.
6. Public CIE tables.
7. Relicense to MPL-2.0, then the 0.12.0 release.

## Open decisions

- Color API: named distances (`DeltaUV`, `DeltaAB`) are the current preference over
  channel masks alone.
- `within` radius: proposed for 0.12.
