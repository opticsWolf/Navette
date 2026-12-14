# SpectralWeave target kinds and the needle fold

Target semantics live in two Rust mirrors that must stay in lockstep:

- `rust/navette/src/spectralweave/targetweaver.rs` — ingestion
  (`TargetKind`, `TargetEntry`, `register_metadata`) and
- `rust/navette-py/src/spectralweave_target.rs` — `calculate_merit`.
- `rust/navette/src/smatrix/synthesis/merit.rs` — `ConstraintKind`,
  `MeritTarget`, `MeritSpec`: a verbatim lift of the merit kernel into
  residual space for the thickness optimizer and the needle pass.
- `rust/navette/src/smatrix/synthesis/needle_pass.rs` —
  `build_needle_targets`: folds a `MeritSpec` into flat
  `(targets_r, weights_r)` quadratics for the analytic needle operator.

Python surface: `src/navette/spectralweave/target.py`
(`SpectralTarget`, `AngularTarget`, `TargetCollection`).

## What synthesis can target

The needle run (`run_needle`, `run_design`) compiles a `TargetCollection`
through `build_merit_spec`; a label outside this table raises
`ValueError` there, and a demand the evaluator cannot produce is refused
before any solve (`SmatrixContext::check_spec`), naming it. The table
is measured, not written: `tools/check_target_matrix.py` scores every
label on a coherent stack, a stack with a plate and an absorbing exit,
and CI fails when the table and the code disagree (`--write`
regenerates it).

<!-- target-matrix:begin -->
| demand | labels (`spectral`, pol.) | coherent stack | stack with a plate |
|---|---|---|---|
| intensity, front | `R`, `T` × s/p/u | yes | yes |
| intensity, back (light from the exit side) | `RB`, `TB` × s/p/u | yes¹ | yes¹ |
| absorptance, front | `A` × s/p/u | yes | yes |
| absorptance, back | `AB` × s/p/u | yes¹ | yes¹ |
| phase of one element, front | `R`, `T` × s/p, `phase=True` | yes | no² |
| phase of one element, back | `RB`, `TB` × s/p, `phase=True` | yes¹ | no² |
| retardance | `RetR`, `RetT`, `DeltaR`, `DeltaT`, u, `phase=True` | yes | no² |
| intensity ratio | `RatioR`, `RatioT`, `ExtR`, `ExtT`, `DiattR`, `DiattT`, u | yes | yes |
| ellipsometric Ψ | `PsiR`, `PsiT`, u | yes | yes |
| differential phase | `PDts`, `PDtp`, `phase=True` | yes | no² |
| phase dispersion | `GDR`, `GDT`, `GDDR`, `GDDT`, `TODR`, `TODT`, `FODR`, `FODT` × s/p, `phase=True` | yes | no² |
| Stokes intensity / DOP | `S0R`, `S1R`, `DOPR`, `S0T`, `S1T`, `DOPT`, u, `stokes_input` | yes | yes |
| Stokes S2/S3 | `S2R`, `S3R`, `S2T`, `S3T`, u, `stokes_input` | yes | no² |
| colour (`ColorTarget`) | front `R` / `T` | yes | yes |
<!-- target-matrix:end -->

Every row but colour accepts every kind (`e`/`a`/`b`/`r`/`c`), `band`,
point weights and `integral`; intensity rows take linear, log or
`absolute` normalization, phase rows linear or phase. Colour is `Exact`
and linear only (*Color demands*). Not available in synthesis (the engine
computes them, the merit does not): differential phase in reflection
(`PDrs`, `PDrp`), dispersion of the back elements, Stokes parameters of
the back elements, and the `complex` transform.

1. Not computable when the exit medium absorbs over the demand's
   wavelengths: light coming from inside an absorbing half-space has no
   defined incident flux. A run drops the demand (from each environment
   whose exit absorbs) with one `UserWarning` at setup; a bare
   `SmatrixContext` raises a `ValueError` instead.
2. Phase is not defined across an incoherent layer. A run drops the
   demand from each environment whose stack holds a plate, with one
   `UserWarning` at setup naming them, and keeps it in the coherent
   ones. Phases that live inside one coherent block (front `r` of the
   front coating) are dropped too, for now.

Targets belong to the whole design. Both checks run once per run, before
the pipeline starts, against each environment's complete stack; nothing
inside the optimization loops checks or warns. A run refuses only when
the drops leave no demand at all.

### A coating on a plate

A plate is a film with `coherent=False`, `optimize=False` and
`needle=False` (construction refuses an incoherent film that is free or
a needle host). Films before it coat the front face, films after it the
back face, and the run's substrate is the medium behind the plate.

- **Seed each face you want coated.** The plate never hosts a needle and
  a site with no coherent film above it gets no gradient, so a face that
  starts bare stays bare. Whether a seeded face keeps its films is the
  optimizer's call: it may drive them to zero if that lowers the merit.
- **Thickness is the coating's.** `max_total_thickness_nm` and the run
  results' `final_coating_thickness_nm` / per-phase
  `coating_thickness_nm` count coherent films only;
  `DesignStack.coating_thickness()` reads the same sum and
  `total_thickness()` adds the plate.
- **Phase alongside a plate** takes two environments: the same design
  segment once in coherent surroundings (on a semi-infinite substrate),
  carrying the phase demands, and once on the plate, carrying the
  intensity demands (see *Environments*).

## Normalization strategy (verified)

Each target curve resolves its normalization at ingestion. The target and
simulation use the same transform and factor, and the residual is divided
by the supplied tolerance.

| mode | norm_factor | scaled values | tolerance means |
|---|---|---|---|
| `linear` | $1/\operatorname{mean}(\lvert t\rvert)$ | raw·nf | **fraction of the mean target magnitude** |
| `log` | $1/mean(\|log_{10}\|)$ | log₁₀·nf | fraction of the mean log magnitude |
| `phase` | $1$ | raw (radians) | absolute radians |
| `complex` | $1$ | raw (no normalization) | raw units |
| `absolute` | $1$ | raw (resolves as `linear`) | **raw units** of the quantity |
| `auto` | log if all-positive and max/min ≥ 100×; otherwise absolute for R/T/A/RB/TB/AB, linear for other labels | — | — |

With the default `auto`, `tolerances=0.005` gives a raw window of ±0.005
at R = 0, 1e-15, 0.0045 or 0.5, and at every point of
`[0, 0, 0.0045, 0.0045, 0.0045]`. Strictly positive high-dynamic-range
curves still use log. Set `normalization_mode="linear"` to retain relative
weighting for a non-negative curve above the `1e-12` floor. At R = 0.0045
this gives a raw window of ±2.25e-5.

Relative linear normalization refuses a mean magnitude below `1e-12`,
whether it was requested explicitly or selected by `auto` for a label
outside R/T/A/RB/TB/AB, and the error names `"absolute"`. The floor
rejects numerical noise while allowing optical levels such as `1e-4`
stopbands; all-zero Stokes and diattenuation curves sit below it and must
use `absolute`. Above the floor, explicit `linear` on R/T/A/RB/TB/AB
issues a `UserWarning` on both build paths when the factor exceeds 20
(mean magnitude below 0.05). `build_merit_spec()` skips this warning for
`phase=True` demands because compilation drops their factor. Both paths
reject unknown modes.

Migrating from 0.11: `auto`'s linear fallback for R/T/A/RB/TB/AB used to
be relative, so a target that relied on that weighting must now name
`normalization_mode="linear"`. Targets that already asked for `absolute`
are unchanged, because raw scaling is now `auto`'s answer for those
labels. Relative linear also scales by the mean **absolute** value, so a
signed curve (S1–S3, diattenuation) whose branches cancelled now gets a
larger scale.

The same triple
(normalized, nf, floored tolerances) feeds `calculate_merit`, `MeritSpec`
and the fold, so all three agree by construction.

Resolution scope and guards:

- Normalization is **per curve**: one `(mode, nf)` for a whole spectral
  curve, and — since the angular fix — one shared pair for a whole
  angular curve (previously each angle normalized itself, weighting equal
  absolute deviations differently per point).
- **Mean magnitude** (linear): a signed curve such as
  S1R = [-1, -1, 1, 1.001] has mean magnitude 1.00025 and
  nf ≈ 0.99975.
- **~= 1 guard** (log): all-$|log| \approx 0$ data (values ~= 1) falls
  back to raw log scale for the same reason.
- Tolerance floor (`tolerance_floor`, default 1e-12) clamps near-zero
  tolerances so the merit can never divide by zero.
- `complex` is currently **raw-scale linear** (real f64 data, nf = 1) —
  an opt-out of normalization, not complex-number support. `absolute` is
  the same arithmetic under a name that says what it means; it exports as
  `mode == "linear"` with `norm_factor == 1`, so every converter and the
  fold read it unchanged. Stokes labels, forced `linear` otherwise (they are
  signed, never log), keep `absolute` when asked for it.

## Weights, count normalization, integral targets

Merit is a sum over points — a 200-point target outweighs a 10-point one
20:1 at equal residuals (measured), and a single angular point drowns next
to dense spectral curves. Two per-target knobs control this (all engines —
weaver, spec/LM, fold/needle — apply them identically):

- `weight` (default 1): multiplies the frame's merit sum (residuals scale
  by √weight, so LM Jacobians stay consistent). Relative importance across
  targets; finite and ≥ 0 (rejected otherwise, at every trust boundary).
- `normalize_count` (default off): divides the frame's sum by the
  target-level point count (spectral grid size, angular angle count —
  resolved at ingestion, since angular targets span many single-point
  entries). Turns the sum into a mean: equal say regardless of sampling.
  `tol·√N` per frame is exactly equivalent (pinned by test).
- `integral` (default off): constrains the MEAN of the scaled diffs —
  single residual `R = mean(d)/mean(tol)` with kinds applied once to the
  mean (integral-`a` = lower bound on the average). Rejects
  `normalize_count` (the mean already is one — the combo would
double-dilute). Regular and integral targets mix freely in one run.

Frame contribution = `weight × (Σr² / count)` pointwise,
`weight × kind(R)` integral. Missing-data penalties are unaffected by
weights (drop a target to silence those — weight 0 only mutes present
data). The CenterBand `+1` accounting becomes
$M_{true} = M_{folded} + \Sigma\, weight/count$ over violated `c` points.

The integral fold matches the mean-form merit's UNIFORM gradient exactly
at the operating point (`w_i = W/N²`, `t_i = s_i − N·G` per point) —
values differ by dropped constants (same loss class as the `+1`/overlap
terms), gradients superpose exactly across overlapping integral frames,
and the PD gain-shift formula needs no changes (it lands on
$−2W(\bar m−T)\overline{k_z}$ automatically).

### Point weights (`weights`, `weight_profile`)

`weight` is one number per target. Point weights put emphasis *along*
the target, one weight $w_i \ge 0$ per point, multiplying `weight`:

- pointwise: residual $r_i \cdot \sqrt{w_i}$, so the frame contributes
  `weight × Σ w_i r_i² / count`;
- integral: the weighted mean, $R = \frac{\Sigma w_i d_i/\Sigma w_i}
  {\Sigma w_i tol_i/\Sigma w_i}$;
- the needle fold multiplies each emitted pair's weight by $w_i$
  (integral: $W w_j/(\Sigma w \cdot N)$ with the gap $N G$ unchanged), so
  it stays the merit's slope (pinned by the needle oracle).

Give them as an array (`weights=`, one per point), as a
`WeightProfile` (`constant`, `ramp`, `gaussian`, `bands`, `table`
(pchip | linear, held flat past the ends), `product` of those), or as the
name of a profile in `TargetCollection.weight_profiles` — at most one of
the two keywords. A profile is evaluated on the target's own axis:
**wavelength in nm** for `SpectralTarget`, **angle in degrees** for
`AngularTarget`. Everything resolves to point weights when the merit spec
compiles; validation is native (finite, ≥ 0, right length, not all zero —
mute a target with `weight=0` instead). All ones is bit-identical to no
weights.

Tolerance and weight now say different things. The tolerance is the
**scale** of a point (and the band's companion); the weight is how much
that point **matters**. For an Exact pointwise point the two are
interchangeable — $w_i$ is exactly $tol_i \to tol_i/\sqrt{w_i}$ (pinned
by test) — which is the old way to emphasise a region (shrink the
tolerance there by $\sqrt{w}$). That trick is superseded: it also moves
the band of `r`/`c` kinds and the scale of an integral's mean tolerance,
where a weight leaves both alone.

Limits: weights on an **integral angular** target are refused (each
angle is its own single-point frame, so they would do nothing); colour
demands take none (a weight inside the colour integral would change the
colour); and the `TargetWeaver` path (`build_weaver` /
`calculate_merit`) refuses targets that carry them — they are read by
`build_merit_spec` only.

## Kinds (per point, merit space)

Scaled residual `d = sim_scaled − target_scaled`, floored tolerance `tol`,
scaled band half-width `bw`. `d` is phase-wrapped to $[-\pi,\pi]$ in phase
mode; in log mode both `d` and `bw` live in log-normalized space.

| kind | code | merit contribution |
|---|---|---|
| Exact | `e` | $(d/tol)^2$ |
| Above (lower bound) | `a` | $d<0 \Rightarrow (d/tol)^2$, else $0$ |
| Below (upper bound) | `b` | $d>0 \Rightarrow (d/tol)^2$, else $0$ |
| Range (hard box) | `r` | $\|d\|\le bw \Rightarrow 0$, else $((\|d\|-bw)/tol)^2$ |
| CenterBand (soft box) | `c` | $\|d\|\le bw \Rightarrow (d/bw)^2$, else $((\|d\|-bw)/tol)^2 + 1$ |

`r` is exactly the combination of paired `a`/`b` targets at centre∓band.
`c` keeps an `e`-style centre with proportionally reduced weight inside:
$(d/bw)^2 = (d/tol)^2\cdot(tol/bw)^2$. A band of $1\%$ with tolerance
$0.1\%$ pulls 100× softer inside than `e`, reaches $1.0$ at the band edge
from both sides (continuous by construction), then grows with the outer
$0.1\%$ scale outside.

## The `band` parameter

Per-point half-width in **raw units** (same units as `values`); a Python
scalar broadcasts. Scaled at ingestion by the same `norm_factor` as the
targets — exact for linear/phase/complex, per-point exact on the upward
side for log (symmetric approximation otherwise; avoid huge relative
bands on log targets). Negative bands are rejected in Python and floored
in Rust. Omitting `band`:

- `r` falls back to `tol` as the half-width (dead-band of ±tolerance).
  The tolerance lives in the scaled space, so in `linear` that box is
  ±tol × mean target magnitude in raw units. An explicit `band`
  is always in raw units. Under `absolute` (nf = 1) they coincide;
- `c` degrades gracefully to `e`.

`MeritSpec` accepts an empty `band` array meaning all-zero (unused).

## The needle fold

The analytic needle operator understands one merit shape per spectral
point — a homogeneous quadratic $f_k = w_k\cdot(R_k - t_k)^2$ — fed via
`targets_r`/`weights_r`. `build_needle_targets` converts each `MeritSpec`
entry at the current operating point (active-set linearization,
recomputed every iteration):

| kind | condition | folded $(t_k, w_k)$ |
|---|---|---|
| `e` | always | centre, $nf^2/tol^2$ |
| `a` / `b` | violated (at current sim) | centre, $nf^2/tol^2$; satisfied → skipped |
| `r` | violated | nearest band edge, $nf^2/tol^2$; in-band → skipped |
| `c` | inside | centre, **reduced** $nf^2/bw^2$ |
| `c` | outside | nearest band edge, $nf^2/tol^2$ |
| `r` / `c` | no sim yet (first iteration) | centre, $nf^2/tol^2$ (conservative) |
| any | multi-environment (K > 1) | folded **per environment**, against that environment's own simulation; K folds, one per roster entry |

Folding is per quantity: front R/T/A demands → `(targets_r, weights_r)` /
`(targets_t, weights_t)` / `(targets_a, weights_a)`; back demands → the
`rb`/`tb`/`ab` siblings; absorption (`As`/`Ap`/`Au`, `ABs`/`ABp`/`ABu`)
derives $A = 1 − R − T$ from the companion pairs — the kind table above
applies identically in every bucket. Missing companions/rows fold
conservatively (exact at centre).

Phase demands fold to one `(targets, weights)` pair per S-matrix channel
(`phi[0..=3]` → one `P_PHI` call each). Intensity/absorption demands
accept linear or log normalization; phase demands accept linear or phase
(wrapped residuals mirror the evaluator); anything else (`complex`) is an
`Err`.

**Log demands** fold the tangent of their residual. In log mode
$d = \log_{10}(s)\cdot nf - t$; the kind table runs on that $d$ and gives
a centre or edge $c$ (in $\log_{10}$ units) and a weight $w$. With
$q = 1/(s_{op}\ln 10)$, the slope of $\log_{10}$ at the operating point,
the demand emits the linear pair

$$t_k = s_{op} - (\log_{10} s_{op} - c)/q, \qquad w_k = w\,q^2,$$

which has the log residual's value and slope at $s_{op}$, so the needle
gradient is the merit's (pinned by the oracle for every kind, U, A, the
back side and the integral). An integral Log demand does the same per
point: its centre gap is the mean residual $\bar d/nf$ and point $j$
takes $q_j$ (gap $\div q_j$, weight $\times q_j^2$). Two differences from
a linear demand: before the first simulation there is no operating point,
so a Log demand **folds nothing** (no conservative centre form), and at
or below the merit's $10^{-12}$ clamp it folds nothing either (the merit
is flat there). `"auto"` resolves to log for any curve spanning 100× or
more, so this is what makes such targets usable in needle runs at all.
Phase demands must carry raw values with `norm_factor == 1` (the phase
arm scales nothing — the converter unscales the resolved triple).

**Intensity-ratio demands** (`RatioR/T` = s/p, `ExtR/T` = p/s,
`DiattR/T` = $(p-s)/(p+s)$, `PsiR/T` = $\arctan\sqrt{p/s}$) read both
front intensities $X_s, X_p$ of one quantity and score $f(X_s, X_p)$;
each ratio's denominator carries the engine's $10^{-20}$ guard, so
`DiattR` equals the engine's `Diattenuation_R` to rounding. Ψ is the
engine's `Psi_R`/`Psi_T` (radians, not wrapped): it depends on the
intensities only, so it needs no complex rows and scores through a
plate. Below the engine's floor on $X_s$ ($10^{-12}$ for R,
$10^{-20}$ for T) Ψ is $\pi/2$ and flat, and at $X_p = 0$ its
partials are taken as 0. The merit Jacobian takes the partials
$a_s = \partial f/\partial X_s$, $a_p = \partial f/\partial X_p$ per
point. The needle fold is the log fold applied to each branch: with the
kind table's centre or edge $c$ (in $f$ units, after $nf$) and weight
$w$, branch $b \in \{s, p\}$ emits

$$t_{b,k} = X_{b,op} - (f_{op} - c)/a_b, \qquad w_{b,k} = 2\,w\,a_b^2,$$

into the s and p buckets of the same quantity. The two pairs together
have the ratio residual's value and gradient at the operating point
(pinned by the oracle for every kind, log, the integral and through a
plate). With no operating point a ratio folds nothing, and a branch with
$a_b = 0$ emits nothing. At normal incidence $X_s = X_p$ for every
stack, the value is fixed and a demand there only compiles with a
warning.

**Dispersion demands** (`GDR/T`, `GDDR/T`, `TODR/T`, `FODR/T` × s/p)
score $G = D^n \varphi$: the unwrapped $\arg$ of the s or p element of
r_f / t_f on the *simulated* grid, differentiated $n = 1..4$ times in
$\omega = 2\pi c/\lambda$ (rad/fs) with the engine's own stencil
(`grad_nonuniform`, three points, one-sided at the ends), so $G$ is the
engine's `GD_R_s`…`FOD_T_p` bit for bit, in fs$^n$. The target points
then sample $G$ like an intensity row: linear, $nf = 1$, no wrap. A
dispersion demand therefore depends on the simulated grid's spacing, as
the engine's maps do, and a one-wavelength grid gives 0. With $s_i$ the
sampling weights of point $i$, the merit row reads the phase with
$(D^n)^\mathsf{T} s_i$, and each simulated point enters through
$\partial\arg z/\partial(\operatorname{Re} z, \operatorname{Im} z)$: the
LM Jacobian is analytic. The needle fold collects the slopes
$c_j = \sum_i 2\,w_i\,(G_{i,op} - t_i)\,s_{ij}$ of the demand's points
on the simulated grid, pulls them back to $g = (D^n)^\mathsf{T} c$, and
emits at each simulated point the phase pair

$$t_{j} = \varphi_{j,op} - \operatorname{sign}(g_j)\cdot 0.5, \qquad w_j = |g_j|,$$

whose kernel slope $2\,w_j\,(\varphi_j - t_j)\,\partial\varphi_j$ is
$g_j\,\partial\varphi_j$: gradient form in a pair, inside the kernel's
wrap (pinned by the oracle for every order, both sides, a back element,
the kinds that activate, the integral and point weights). With no
operating point a dispersion demand folds nothing. Like every phase
demand it is dropped across an incoherent plate.

**Stokes demands** (`S0R`…`S3R`, `DOPR`, `S0T`…`S3T`, `DOPT`, pol. u)
score the output Stokes vector of r_f / t_f for the input state
`stokes_input` $= (q_1, q_2, q_3)$, a normalized Stokes vector with
$S_0 = 1$ and $|q| \le 1$ (partial polarization allowed; required for
these labels, refused for every other). The axes are the engine's:
$(1,0,0)$ is p, $(-1,0,0)$ s, $(0,1,0)$ the engine's own $E_s = E_p$
input. With $A = (1+q_1)/2$, $B = (1-q_1)/2$, $m = \sqrt{X_s X_p}$,
$\Delta = \arg(z_p \bar z_s)$ and $\sigma = -1$ for R, $+1$ for T (the
engine's handedness),

$$S_0 = A X_p + B X_s,\quad S_1 = A X_p - B X_s,\quad
S_2 = \sigma m\,(q_2\cos\Delta - q_3\sin\Delta),\quad
S_3 = \sigma m\,(q_2\sin\Delta + q_3\cos\Delta),$$

and DOP $= \min(1, \sqrt{S_1^2+S_2^2+S_3^2}/(S_0 + 10^{-20}))$. For
$(0,1,0)$ these are half the engine's `S0_R`…`S3_T` (its input carries
$S_0 = 2$) and the DOP is its `DOP_R`/`DOP_T` (pinned against the
engine and against the coherency matrix at 45° and 70°). Since
$S_2^2 + S_3^2 = X_s X_p (q_2^2 + q_3^2)$, DOP does not depend on
$\Delta$: `S0`, `S1` and DOP read the two intensities only and score
through a plate; `S2`/`S3` read the retardance, so they are phase
demands for footnote 2. A fully polarized input stays fully polarized
through a coherent stack, so DOP is 1 and flat there — its partials on
the clamp are 0, and DOP only means something for $|q| < 1$. Linear
normalization only (S1–S3 are signed). The LM Jacobian is analytic. The
needle fold emits the ratio pairs on the intensities (the log fold per
branch, as above) and, for `S2`/`S3`, with
$g = 2\,w\,(f_{op} - c)\,\partial f/\partial\Delta$, the phase pairs
$(\varphi_p - \operatorname{sign}(g)\cdot 0.5, |g|)$ and
$(\varphi_s + \operatorname{sign}(g)\cdot 0.5, |g|)$ — gradient form, as
for dispersion (pinned by the oracle at 45° and 70° and, for the
intensity quantities, through a plate).

Spectral-label mapping for the converter (`TargetCollection` → `MeritSpec`):
`R/T/A` × s/p/u → front demands, `RB/TB/AB` × s/p/u → back demands;
`phase=True` targets become phase demands on the mapped curve's element
(R → r_front, T → t_fwd, RB → r_back, TB → t_back). Anything else raises
`ValueError`. Angular targets expand to one single-point demand per angle.

## Environments (multi-environment designs)

One coating, several surroundings. The same films sit under a bare
surface, under a laminate, behind a cover glass; each of those is an
**environment**, and the demands that describe it are tagged with its
name:

```python
tc.add(SpectralTarget(wl, R_bare, tol, "s", "R", angle_deg=0.0, environment="bare"))
tc.add(SpectralTarget(wl, R_lam,  tol, "s", "R", angle_deg=0.0, environment="laminated"))
spec = build_merit_spec(tc, environments=["bare", "laminated"])
```

**The tag is a name, resolved once.** `environment=` takes a name from
the roster passed to `build_merit_spec`, and the resolution happens there
— the one place a demand and the roster are both in scope. An unknown
name refuses, quoting the demand and the known environments, because a
typo has no shape error of its own: it would silently resolve to some
other environment and the run would report a merit for a coating nobody
described.

**ORDER is the binding, and since 0.7.7 the run door checks it.**
Resolution turns a name into an index, so a demand's environment is a
*position* in the roster. A compiled spec used to keep only `n_envs`,
which let the run door check the environment *count* and nothing more —
and a roster written in a different order in the two places passed that
check and scored every demand against the wrong surroundings:

```python
spec = build_merit_spec(tc, environments=["laminated", "bare"])   # order A
run_needle(design=..., environments=[bare_env, lam_env], targets=spec)
#                                    ^ order B — refuses since 0.7.7
```

A *typo* always refused, and refused early, at `build_merit_spec`,
because the tag is not in the roster it was handed. A *permutation* has
no such shape error — both names exist, just at swapped indices — so it
needed the names themselves: a spec compiled from a roster the caller
wrote now carries it, and the run door compares it to the design's
position by position, refusing with both lists.

The check is deliberately narrow. A spec whose target set named no
environments records nothing and keeps the count check alone, because
the synthetic one-entry roster is called `"default"` while the design's
single environment is called whatever the request called it — recording
that would refuse most untagged single-environment runs for no reason.
So the guarantee is: **name your environments in both places and a
mismatch refuses; name them in neither and nothing changes.**

The safe spelling is still to hand `run_needle` the `TargetCollection`
itself and let it build the spec — it passes the request's own roster, so
the two cannot disagree and there is nothing to keep in step. Reusing a
pre-built spec is now a supported thing to do rather than a thing to be
careful about.

**Absent means the first environment.** Every target set written before
environments existed is therefore still meaningful and its JSON is
unchanged — the key is emitted only when the tag is set. On a
single-environment run the roster is still a roster and its one entry is
called `"default"`, so a tagged demand on a flat run gets a refusal that
can say what the name *could* have been.

**The merit is one number over all environments.** Residuals are ordered
environment-major: every demand of environment 0, then every demand of
environment 1. There is no per-environment merit to trade off — a joint
design is one optimization whose residual vector happens to span several
coatings, and weights are the only instrument for saying one surface
matters more than another.

**Parameter identity is the film NAME, not the position.** A design
segment shared by K environments is one set of thicknesses, and what ties
a row in one assembly to the same parameter in another is the film's name.
Two films of the same physical material are therefore two names carrying
identical tables — a repeated name is one parameter spelled twice and is
refused. This is also why a `material_code` in a program document's
`design:` section is both the material and the identity: a `LayerRow` has
no second field for a name.

**The needle sees all K at once.** Each environment scans its own
assembly with its own fold (the coverage row above); a site that lands in
the shared design is routed by design parameter into a shared bucket and
summed. The candidate the sweep inserts is the one that helps the joint
merit, not the one that helps environment 0 — and the insertion edits the
shared design and every environment's template at the same time, at each
environment's own row.

**Cost is ×K, in solves and in folds.** One evaluation assembles K stacks
and solves K of them; the needle sweep folds K times per cycle. The
scaling is linear in the number of environments and it is *not* amortized
— there is no shared factorization between environments, because a
different surrounding is a different stack, not a perturbation of one.
Two environments cost about twice one; six cost about six times one.

The cost is worse when a surrounding is *graded*, because a gradient span
expands to many rows and those rows are solved in every environment that
carries them. A 64-sublayer cover on three environments is 192 extra rows
per evaluation. Where the surroundings are thick and passive, an S-matrix
embedding (solve the surroundings once, reuse the result) would remove
most of that — it is a known follow-up, not part of v1.

**Surroundings are fixed, by two refusals.** A `layers` segment's
rows carry `optimize` and `needle` forced false, and an explicit `true`
refuses at compile. A `per_film_flags` override is keyed by material
code and applied *after* the row, so it could undo that forced false;
since 0.7.6 the assembler refuses it there instead, naming the
surrounding row it reached (`{env}.fixed[{seg}][{i}]`) rather than only
the material code the caller wrote. The refusal is worth its own
message because the failure it replaces was quiet: under K > 1 the LM
moved environment 0's copy of the surrounding against
environment-0-only residuals while every other environment kept the
compiled thickness — "one design, several surroundings" broken with no
error (review PB, M1; measured at 500.0 -> 534.0298 nm, with the shared
design film driven to its clamp floor).

`film_flags`, the global map, was never part of this and is untouched:
it is applied *before* the row, so the forced false wins on its own.
`film_flags={"optimize": True}` remains the ordinary way to say
"optimize the design" on a segmented run. If you meant to free a layer
that a surrounding currently holds, move it into a design segment —
then every environment shares it, which is what a design variable is.

**What a joint run gives up.** While K > 1 the thin-layer floor is a hard
bound on the optimizer rather than a post-hoc sweep, and the sweep clamps
up instead of removing. The reason is structural: eliminating a sub-floor
span would leave the compile carrying a parameter the design no longer
has. The visible consequence is that a rejected needle seed parks at the
floor instead of disappearing, so `thin_layer_policy="remove"` is refused
at the door on a multi-environment run rather than silently reinterpreted.

## Differential phase (`PDts`/`PDtp`)

`PDts`/`PDtp` demand the coating-induced transmitted phase: the design's
`arg(t)` minus the equivalent incidence-medium layer,

$$\Delta\varphi(\lambda) = \arg t(\lambda) - passes\cdot\frac{2\pi\,n_{inc}\,D\cos\theta_{inc}}{\lambda},$$

with `passes = 1` (single traversal; `passes = 2` covers a reflection
round trip if reflection labels are ever added), `D` the total coating
thickness and `n_inc` the real incidence index. GD/GDD (and TOD/FOD)
over $\Delta\varphi$ carry the reference's dispersion (PD3, decision:
option 1) — with $n_{inc}(\omega)$ dispersive, $\mathrm{GD}_{ref} =
(n_{inc} + \omega\,dn_{inc}/d\omega)\,D\cos\theta_{inc}/c$ is $\lambda$-dependent
and the reference's GDD contribution $2\,dn/d\omega + \omega\,d^2n/d\omega^2$
is non-zero, so finite differences of the corrected $\Delta\varphi$ (or
GD/GDD of the reference-only stack subtracted from the absolute keys)
are the right recipe. Before 0.6.45 a frozen scalar index contributed a
constant GD and exactly zero GDD, which is what made the old "finite
differences kill the reference anyway" remark true. The differential
form matters for absolute-phase targets and for correct needle-gain
bookkeeping; the absolute GD/GDD keys (`GD_T_s`, …) stay reference-free
— pinned by the PD3 parity twin.

Evaluation points (all in solver convention — see the sign note below):

- Ingestion forces phase normalization (raw radians, `nf = 1`); the
  converter maps `PDts` → (`Ts`, phase, passes 1), `PDtp` → (`Tp`, …).
  `phase=False` or a polarization mismatch raises `ValueError`.
- `SimCurves` carries `total_d`/`n_front_re`/`n_back_re` (defaults 0/1/1
  zero the reference); the thickness-optimizer evaluator fills them from
  the stack (the incidence/exit indices as per-λ columns — PD1; a
  dispersive medium now carries its real index at every λ, where the
  pre-0.6.45 scalar froze the centre λ and erred by
  `2π·D·cosθ·[n(λ) − n(λ_c)]/λ`) — but only when the spec asks
  (`uses_phase()` gates complex-row assembly, `uses_differential()` the
  metadata; intensity-only LM loops pay zero extra allocations).
  `total_d = 0` reproduces absolute phase bit-for-bit.
- The merit Phase arm subtracts the reference before wrapping. The needle
  kernel scores the absolute phase, so the fold hands it the target plus
  the reference, `rt + ref(λ)` (same channel as the absolute element),
  and additionally accumulates the exact `dM/dD` correction
  `phi_gain_shift[ch] = Σ −2·kz·w·wrap(s−rt)` (`kz =
  passes·reference_wavenumber`) on the demand's branch. Add it to the
  assembled `P_PHI` (`needle_gradient(…, gain_shift_phi=…)` spreads it
  over the points, so their sum carries it once); it is uniform in z, so
  the needle site (`argmax`) never moves — only predicted-gain
  bookkeeping.
- Manual-sim recipe (zero core involvement, doubles as test oracle):
  `apply_reference_rotation` multiplies complex rows by `e^{−i·ref}`;
  an absolute-phase demand on rotated rows is exactly a differential
  demand on raw rows.

Sign convention: the reference is `+kD`, matching this crate's
forward-propagation phase (an all-matched slab simulated by the solver
has `arg(tf) = +kD` — pinned by test). That is the conjugate of
Macleod/`e^{+iωt}` textbooks; the crate is self-consistent (absolute
phase demands, `P_PHI`, GD/GDD share it), so only textbook-imported
target numbers need conjugating — never solver-produced ones.

### The dropped `+1` level

Outside the band, `calculate_merit` contributes
$((|d|-bw)/tol)^2 + 1$ while the fold carries only
$w\cdot(R-t_{edge})^2 = ((|d|-bw)/tol)^2$. The $+1$ is a pure number:
independent of $R$, thicknesses, and everything the needle can perturb.
Hence needle gradients, the $P(z)$ profile, site ranking and the best-site
pick are **exact**; only the scalar merit value reads lower by exactly
$N_{outside}$ (the count of currently-violated `c` points):

$$M_{true} = M_{folded} + N_{outside}$$

Carrying the constant would need a third per-point array through the
`needle_gradient` FFI and every call site, for a term that cannot change
any decision — so the fold drops it by design. If a future consumer needs
true values from the folded path (e.g. a trust-region acceptance test),
return the outside-count alongside `(targets, weights)`; the fold already
knows it.

### Overlap constant (same class of loss)

When several demands fold onto one solver point, completing the square
$\sum w_i(s-t_i)^2 = W(s-\bar t)^2 + [\sum w_i t_i^2 - W\bar t^2]$ keeps
$(\bar t, W)$ and drops the bracket. Gradients stay exact; folded merit
*values* under-read by that constant. Exact value identity holds only for
non-overlapping demands (at most one demand per solver point per bucket).
Like the $+1$, this never affects needle gradients, site ranking, or
insertion decisions — only human-readable merit comparisons.

### Multiblock (incoherent) needle

`Pmb` differentiates the cascade totals through the adjoint weights
($g[p][e] = \partial v[e]/\partial param$): R via $v[0]$, T via $v[2]$,
A via $1 − v[0] − v[2]$ with negated summed weights. Request with
`P_MB`/`P_MB_T`/`P_MB_A` (reusing the R/T/A target arrays); phase has no
multiblock path (phases only live inside coherent blocks).

### Kinks

Value-continuity holds at every band edge (both sides read $1.0$ for `c`,
$0.0$ for `r`), but the *slope* has a kink there. A needle step that
crosses an edge is evaluated with the pre-step linearization and
self-corrects on the next re-fold; persistent oscillation around an edge
means the step size is too large — damp it.

## Color demands (`ColorTarget`)

One demand = front R/T intensity curve × angle × illuminant × observer ×
quantity × distance × weight. The defaults are `"D65"` and `"1931_2deg"`.

- **Illuminants:** `A`, `C`, `D55`, `D65`, `D75`, `ID50`, `ID65`,
  `FL1`–`FL12`, `FL3.1`–`FL3.15`, `HP1`–`HP5`, `LED-B1`–`LED-B5`,
  `LED-BH1`, `LED-RGB1`, `LED-V1`, `LED-V2`, and `L41`.
  Short names use the 1 nm grid where available. Pass a table with
  `wavelengths` and `values` for another spectrum or grid.
- **Observers:** `1931_2deg`, `1964_10deg`, `2006_2deg`, and `2006_10deg`.
  Pass a table with `wavelengths` and `xyz` for another observer or grid.

- **Quantities and distances:** `Channels` works with every quantity.
  `DeltaE2000`, `DeltaE76` and `DeltaAB` require `Lab` or `LCh`
  and measure distance in Lab. `DeltaUV` requires `uv76`. `DeltaXY`
  requires `XyY` and ignores Y.
  `Y` and `Yellow` take a scalar reference. `DomWl`, `White`
  and `uv76` take pairs. The other quantities take triples. Lab uses
  the demand illuminant's own white, computed from the native tables.
- **Kinds/transforms:** `Exact` + `linear` only. No `integral` /
  `count_norm` / `phase` / `band` — a color demand already is integral
  (one residual per demand, not per wavelength).
- **Channel tolerances.** `tolerances` can be a scalar broadcast to every
  channel, or one value per channel. Each active tolerance must be
  finite and positive. Omit a channel with `None` (`null` in JSON)
  inside the sequence and keep at least one channel active. The default
  is unit tolerance in the quantity's own units. For example,
  `tolerances=(0.005, 0.005, None)` on `XyY` scores only x and y.
  A `DomWl` demand can use different scales for wavelength in nm and
  purity, or ignore either coordinate.
- **Named distances.** Use a single positive finite `tolerance` as the
  distance divisor (default 1). The merit is
  `weight * (distance / tolerance)^2`. Non-unit `tolerances` require
  `Channels`. `DeltaE2000` also accepts positive finite `kL`, `kC`
  and `kH`, each defaulting to 1.
- **Wavelength window:** optional `wavelength_range: [lo, hi]` nm per
  demand restricts the *sample* integral only — the white stays the
  full-illuminant white and the DomWl locus stays full-CMF, so windowed
  numbers stay comparable to full-range numbers (`None` = full overlap).
  `lo < hi` + finiteness refused natively; a window missing the grids
  errors naming the range. The needle fold inherits it (covered points
  deposit, the rest keep zero buckets) with zero fold changes.
- **Merit path:** missing curve fails the whole key group (standard
  missing-penalty path, parity with pointwise); empty table/sim overlap
  errors instead of skipping (a demand that sees nothing is a spec bug).
  Coverage note: the integral runs over the OVERLAP SUBSET of sim grid
  and demand tables — partial overlap narrows the integral silently
  (deliberate: narrow-window twins use this on purpose). A typo'd table
  range therefore yields a finite, plausible, wrong merit; when a demand
  looks dead, check table-vs-sim coverage first.
  **This is the opposite of the pointwise rule, and the asymmetry is the
  porter trap.** A pointwise `SpectralTarget` whose grid does not line up
  with the sim grid is *interpolated* onto it (aligned fast path, else a
  two-pointer linear interpolation), so every target point still scores; a
  colour demand whose tables do not line up is *narrowed*, so the points
  outside the overlap silently score nothing. Same mismatch, two different
  answers. Both are right for their own maths — an interpolated illuminant
  or CMF table would quietly change the colorimetry, which is why the
  colour path refuses to guess — but code ported from the pointwise side on
  the assumption that "the grids get sorted out" gets a narrower integral
  and no warning. Empty overlap is the one case that errors.
- **Needle fold (Option B):** each demand deposits its analytic gradient
  g(point) = dF/dcurve (weight, residual, and the U-curve half included)
  into the `grad_r`/`grad_t` buckets — not a (target, weight) pair. `Ru`
  / `Tu` split half per polarization branch (Ru is the Rs/Rp mean); s/p
  demands ride the shared bucket under the same convention as pointwise
  targets. Zero points are skipped in the hot pass, so color-free sets
  are bitwise unaffected.

### Distances and lightness

`uv76` gives the CIE 1976 u′, v′ chromaticity coordinates
$u′ = 4X/(X+15Y+3Z)$ and $v′ = 9Y/(X+15Y+3Z)$. It requires a finite
denominator greater than `1e-12`. `DeltaUV` measures Euclidean distance
from the target pair. `DeltaXY` measures $\sqrt{(x - x_t)^2 + (y - y_t)^2}$
on `XyY`. The reference's Y is ignored, and a sample with
$X + Y + Z \le 10^{-12}$ is refused because black has no chromaticity.
`DeltaAB` measures $\sqrt{(a^* - a_t^*)^2 +
(b^* - b_t^*)^2}$ in Lab, converting LCh references to Lab first.

| Distance | Lightness dependence | Notes |
|---|---|---|
| `uv76` with `DeltaUV` | Invariant to brightness scaling | CIE 1976 u′v′ is more perceptually even than xy. |
| `XyY` with `DeltaXY` | Invariant to brightness scaling | A single xy radius, for specs written in x, y. Euclidean Δxy weights visibly different errors unevenly across the diagram. |
| `XyY` with equal x/y tolerances and Y ignored | Invariant to brightness scaling | Scores x and y as separate channels: a box, not a circle, and no `within`. |
| `Lab` or `LCh` with `DeltaAB` | Omits the L* difference | a* and b* shrink at low lightness even at fixed chromaticity. An AR reflection near 0.5% has L* around 4–5. |
| `DeltaE2000` with large `kL` | Downweights the ΔL* term | The chroma and hue terms still depend on the Lab coordinates. |

### White references and distance radii

`reference="white"` resolves once at compile time from the full
illuminant and observer overlap. A `wavelength_range` restricts the sample
integral only. The demand stores the numeric reference and records that
it came from a white point.

| Quantity | White reference |
|---|---|
| `Lab` | Neutral Lab with a* = b* = 0. Use `DeltaAB` or `Channels` with L* ignored. |
| `LCh` | Neutral LCh with C* = 0. Use `DeltaAB` or `Channels` with both lightness and hue ignored. Hue is undefined at zero chroma. |
| `uv76` | The white's u′, v′ chromaticity pair. |
| `XyY` | The white's x, y chromaticity. Use `DeltaXY`, or `Channels` with Y ignored. |

Other quantities require numeric references. Lab and LCh store a white
lightness of 100 for reporting, and the supported distances and masks
exclude it. For `uv76` and `XyY` white references, optional
`reference_illuminant` accepts the same CIE names and explicit tables as
`illuminant`. The same observer computes both whites. It changes
the chromaticity reference while the sample continues to use the demand
illuminant. Lab and LCh use the demand white for their coordinates.

`within=r` accepts a finite nonnegative radius for `DeltaUV`, `DeltaXY`, `DeltaAB`,
`DeltaE76` and `DeltaE2000`. The cost is
`weight * (max(0, distance - r) / tolerance)^2`. Inside the radius and
at its edge, both cost and gradient are zero. Slightly outside, a
central difference can sample both sides of the edge. Use `tolerance`
to set how strongly the cost grows outside the radius. `Channels` uses
one scale per coordinate and has no shared radius. Omitting `within` or
setting it to zero gives the ordinary squared-distance objective.

For an AR coating, keep reflected color within two Lab a*b* units of
neutral under D65. For a filter in front of an LED, keep transmitted
chromaticity within 0.004 of the LED's own white. Here
`led_wavelengths` is the LED spectrum's wavelength grid in nm and
`led_spd` holds its spectral power values.

```python
from navette.spectralweave import ColorTarget

ar_color = ColorTarget(curve="Ru", illuminant="D65", quantity="Lab",
                       reference="white", distance="DeltaAB", within=2.0)
led_color = ColorTarget(curve="Tu", quantity="uv76", reference="white",
                        distance="DeltaUV", within=0.004,
                        illuminant={"wavelengths": led_wavelengths, "values": led_spd})
```

Set `reference_illuminant="D65"` on the LED demand to compare its filtered
chromaticity with D65 instead.

### Extended quantities (P2: LCh | Oklab | Y)

- **LCh:** references convert LCh→Lab once per eval; DeltaE is measured
  in Lab. Channels compare (L, C, h) with the hue difference wrapped to
  [−180, 180] *before* scaling (179 vs −179 is 2 deg, not 358).
  Near-neutral colors (C≈0) have ill-defined hue — the kernel gradient
  stays finite (FD class) but directionally unstable; weight hue
  tolerance generously near the achromatic axis.
- **Oklab:** D65-defined. Non-D65 demands Bradford-adapt XYZ→D65 first
  (same `adapt` the bindings use, unclipped so the FD gradient stays
  smooth). DeltaE on Oklab is refused — equal-tol Channels *is*
  unweighted Euclidean. Note: the in-tree D65 white constant and the
  Oklab matrix disagree ~1e-4 in b (pre-existing); systematic, negligible.
- **Y:** scalar reference and a single luminance residual.

### Dominant wavelength + purity (P3: `DomWl`)

- **Reference** is a `[wavelength_nm, purity]` pair. The two Channels
  tolerances are in nm and purity units respectively.
- **Geometry:** forward ray (own-white → sample) vs the demand-locus
  polyline (monochromatic chromaticities of the demand CMF): a hit past
  the sample is spectral (`purity = 1/t`). A miss means a purple-direction
  ray; the backward extension hits the locus (complementary branch,
  purity **negative** — explicit in the value, never a hidden mode).
- **Achromatic samples** (|d| < 1e-9 in xy) return (0, 0): hue carries no
  information at white, purity does the work. Any rule kinks here
  (lambda is undefined at white) — same family as band-edge kinks; pair
  hue demands with a purity/Y floor, or use Lab near neutrals.
- Mixed-branch refs (spectral op vs complementary ref) stay continuous
  in purity but kink in lambda at white — pick refs in the right family.

### Coordinate quantities (P3: `sRGB` | `Luv` | `XYZ`)

- All three take Channels only (DeltaE76/2000 are Lab-space; Luv's own
  dE_uv is out of scope — Channels on (L,u,v) covers the need).
- **`sRGB`:** D65-adapted, gamma-encoded, UNCLIPPED. In-gamut values are
  exact standard sRGB; out-of-gamut extends linearly (the transfer's
  linear branch below 0.0031308 keeps it smooth and monotone). Display
  clipping is presentation — demands compare unclipped, so gradients
  never vanish outside the gamut.
- **`Luv`:** under the demand illuminant's own white (like Lab).
- **`XYZ`:** raw tristimulus, linear sensor-space matching.

### Index quantities (P3: `Din99` | `White` | `Yellow`)

- **`Din99`:** graphics DIN99 coordinates (ke = kch = 1) of Lab under the
  demand white; Channels compare. DIN99 is already euclidean — DeltaE
  refused (equal-tol Channels *is* unweighted Euclidean).
- **`White`:** CIE whiteness `[W, Tw]` pair ref (W on 0-100; Y here is
  0-1, hence x100). The formula needs only XYZ + demand white —
  illuminant-agnostic by construction. Perfect diffuser hits exactly
  (100, 0). No CIE validity-box enforcement (documented scope).
- **`Yellow`:** ASTM E313 scalar `100*(Cx*X - Cz*Z)/Y` with a
  single tolerance.
  Coefficients ride the demand (`yi_cx`/`yi_cz`, defaulting to the E313
  D65/10-deg table 1.3013/1.1498) — other geometries pass their own
  table values explicitly, never silently reuse D65/10-deg.
