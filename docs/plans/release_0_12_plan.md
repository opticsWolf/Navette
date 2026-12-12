# Release 0.12 plan

Status: planned, nothing implemented yet. Base: `main` at 0.11.0 (`3b27941`).
Work happens on a new branch off `main`.

Scope:

1. Issue #5 Phase 2: absolute normalization for bounded intensities. **Breaking.**
2. Issue #4: accept cos θ near grazing incidence. Additive.
3. New color targets: distances that ignore lightness, and a white-point reference. Additive.
4. Before the release: rebench and a docs pass.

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

Current state (`rust/navette/src/smatrix/synthesis/color_merit.rs`): 15 quantities
(Lab, xyY, LCh, Oklab, Y, DomWl, sRGB, Luv, XYZ, DIN99, White, Yellow, ...) with
`DeltaE2000 | DeltaE76 | Channels`. Gaps:

- Channel tolerances are fixed at 1, so lightness cannot be dropped.
- The reference is always an explicit coordinate.
- Every demand is an exact match; there is no "within this distance".

### Distance without lightness

| Distance | Ignores lightness | Notes |
|---|---|---|
| **Δu′v′** (CIE 1976 UCS) | Exactly | Standard for light sources and LED binning (ANSI C78.377). Much more perceptually even than xy. Recommended. |
| Δxy | Exactly | Uneven: just-noticeable regions vary about 20:1. Fine for reporting, poor as a merit. |
| Δa\*b\* = √(ΔC\*² + ΔH\*²) | Partly | a\*, b\* shrink with lightness: the same chromaticity gives smaller a\*b\* at L\* = 10 than at L\* = 60. A ~0.5 % AR reflection sits at L\* ≈ 4-5. Still the usual way AR reflected color is specified. Hue angle h is nearly lightness-invariant; chroma C\* is not. |
| ΔE2000 with large kL | Drops the ΔL term | `delta_e_2000_single` already takes kL, kC, kH (currently fixed at 1). Same darkness caveat as a\*b\*. |

### Additions

1. **Per-channel tolerances**, with a way to ignore a channel (e.g. xyY with Y ignored
   is a pure xy target). Removes the "unit tolerances only" limitation in
   `docs/spectralweave-target-kinds.md`.
2. **A u′v′ quantity** (pair reference) and named lightness-free distances:
   `DeltaUV`, `DeltaAB`, plus kL/kC/kH exposed on `DeltaE2000`.
3. **References:**
   - any explicit coordinate (triple, or a pair for u′v′ / a\*b\*), as today;
   - `reference="white"`: the demand illuminant's own white point (Lab a\* = b\* = 0,
     or the source's u′v′). Measures how much the coating tints the light (neutral
     coating target);
   - optional separate reference source, e.g. lit by an LED, measured from D65.
   Several color demands per design, each with its own reference, angle and environment.
4. **`within=r` radius:** zero cost inside the radius (e.g. Δu′v′ ≤ 0.004), smooth
   penalty outside, same semantics as the pointwise `r` range kind (`kind_residual`).
5. **Later (not 0.12):** Duv and CCT against the Planckian locus.

Color demands do not pass through `TargetWeaver` normalization, so this work does not
interact with item 1.

## 4. Before the release

- Rebench the open ~5 % simulate slowdown from 0.10 to 0.11; bisect if it persists.
- Docs pass: quick reference, architecture, synthesis pipeline guide, replace the stale
  `docs/materials-dispersion-usage.md`.
- Usual release ritual: seven version sites, verification battery, fingerprints,
  check PyPI and crates.io for the number before tagging.

## Order

1. #5 Phase 2 (breaking, needs the longest soak).
2. #4.
3. Color items 1-4.
4. Rebench, docs, 0.12.0 release.

## Open decisions

- Color API: named distances (`DeltaUV`, `DeltaAB`) are the current preference over
  channel masks alone.
- `within` radius: proposed for 0.12.
