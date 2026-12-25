# Dispersion models — usage

Rewritten for 0.12. This page used to document a separate
`cauchy_sellmeier` module (`Cauchy(A=..., B=...)`,
`mat.complex_refractive_index(wl)`, `set_param`); that Python kernel tree no
longer exists. Every model is native and is reached through one pair of
names, `navette.materials.MaterialSpec` and `navette.materials.evaluate`.
Nothing on this page imports a module outside the package.

## One door: `MaterialSpec` and `evaluate`

A material is a model name plus plain params; `evaluate` returns complex
`n + ik` on a 1-D wavelength grid in nanometres:

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

wl = np.linspace(400.0, 700.0, 5)
sio2 = MaterialSpec("Sellmeier", dict(
    B1=0.6961663, C1=0.0684043 ** 2,
    B2=0.4079426, C2=0.1162414 ** 2,
    B3=0.8974794, C3=9.896161 ** 2,
))
nk = evaluate(sio2, wl)
assert nk.shape == wl.shape and nk.dtype == np.complex128
print(nk.real)                                # n, one value per wavelength
print(nk.imag)                                # k, zero for this model
print(evaluate(sio2, np.array([587.5618])))   # the helium d-line
```

```
[1.47011612 1.46381918 1.45991089 1.457248   1.45529247]
[0. 0. 0. 0. 0.]
[1.45846369+0.j]
```

What holds for every model:

- Wavelengths are **nm**. `evaluate` always returns `n + ik`, never a bare
  `n`, and never mutates the spec.
- A plain mapping is accepted where a spec is: the two calls below agree.
  ```python
  import numpy as np
  from navette.materials import MaterialSpec, evaluate

  wl = np.linspace(400.0, 700.0, 3)
  a = evaluate(MaterialSpec("Konstant", dict(n=1.52)), wl)
  b = evaluate({"model": "Konstant", "params": {"n": 1.52}}, wl)
  np.testing.assert_array_equal(a, b)
  print(a)                                    # [1.52+0.j 1.52+0.j 1.52+0.j]
  ```
- `navette.materials.MODELS` is the accepted set. It holds 26 names: 16
  dispersion models, six EMA mixers, `Roughness`, and the three free-form
  models. An unknown name raises `ValueError` **listing them**, so a typo
  is reported rather than evaluated.
- `evaluate` does not police gain: a negative `k` evaluates. The **solver**
  refuses it when the stack is built (`Im(n) < 0 is optical gain`), because
  the two propagation paths fabricate different answers from it. If the sign
  is a provider convention, negate the imaginary part before the solve.
- Specs are values: they can be nested (`host`/`inclusion`, `bottom`/`top`)
  and reused on any grid.

## Model reference

| Model | Params | Notes |
|---|---|---|
| `Konstant` | `n`, optional `k` (default 0) | Flat index; a stand-in ambient or substrate. |
| `Table` | `n_data` = `(wavelengths, values)`, optional `k_data`, `n_factor`, `k_factor` | Measured nk. Interpolation is **linear only**; `k_data` must use **the same wavelengths as `n_data`**; anything else raises `ValueError`. |
| `Cauchy` | `A`, `B`, `C` | `n = A + B/λ² + C/λ⁴` with λ in µm. k = 0. |
| `CauchyUrbach` | `A`, `B`, `C`, `alpha0` (1/cm), `Eu` (eV), `lambda_g` (nm) | Cauchy `n` with an Urbach tail for energies below the gap (λ > `lambda_g`). |
| `Sellmeier` | `B1`…`B3`, `C1`…`C3` | Up to three terms, but all six values are required: set unused ones to 0. `C` in µm², λ in µm. k = 0. |
| `SellmeierUrbach` | same six, plus the three Urbach params | Sellmeier `n` with the same tail. |
| `Lorentz` | `osc` = `[(E0, Γ, f)]` in eV, `epsilon_inf` | Bound transitions; ε is the analytic oscillator sum. |
| `Drude` | `omega_p`, `gamma`, `epsilon_inf` (eV) | Free carriers; one term, no interband structure. |
| `DrudeLorentz` | `omega_p` (alias `wp`), `gamma` (alias `gamma_drude`), `epsilon_inf`, `osc` | Drude plus Lorentz terms, the usual metal form. |
| `CodyLorentz` | `Eg`, `Et`, `Eu`, `osc` = `[(E0, A, Γ, Ep)]`, `epsilon_inf` | Amorphous semiconductors over the Cody gap; ε₁ by FFT Kramers-Kronig. |
| `ForouhiBloomerSingle` / `ForouhiBloomerMulti` | `n_inf`, `ib` = `[(Eg, A, B, C)]` | Interband terms only. |
| `ForouhiBloomerMetal` / `ForouhiBloomerMetal2021` | `n_inf`, `ib`, `fe` = `(A, B, C)` or `A_fe`/`B_fe`/`C_fe` | Adds a free-electron term. |
| `TaucLorentz` | `Eg`, `osc` = `[(A, E0, C)]`, `epsilon_inf` | Amorphous semiconductors and a-Si; ε₂ analytic, ε₁ by FFT Kramers-Kronig. |
| `UBF` | `osc` = list of dicts `{Eg, Ec, Eu, A, Gamma, gamma}`, `epsilon_inf` | Unified bending model; ε₁ by an exact quadrature at the wavelengths asked for. `Eu > 0` (β = 1/Eu), `Eg >= 0`, `gamma` from 0 to 3.9. |
| `PointWise` | `wavelengths`, `n`, optional `k` | Free-form knots, linear between them, held flat at the ends. |
| `Spline` | `wavelengths`, `n`, optional `k`, `method` | `pchip` (default), `makima` or `linear`. |
| `BSplineEps` | `energies` (eV, at least four), `eps2`, `epsilon_inf` | Cubic B-spline in ε₂, zero outside; ε₁ by Kramers-Kronig. |
| `Bruggeman`, `MaxwellGarnett`, `Looyenga`, `Lichtenecker`, `MoriTanaka`, `PowerLaw` | `host`, `inclusion`, `fraction`, plus `L` (Mori-Tanaka) or `alpha` (power law) | Effective medium; `host`/`inclusion` are specs (nested freely). |
| `Roughness` | `bottom`, `top` | The interface layer as a 50/50 Looyenga mixture of the two surfaces. |

Oscillator rows are plain tuples in native order — `(E0, Γ, f)` for
`Lorentz`, `(E0, A, Γ, Ep)` for `CodyLorentz`, `(A, E0, C)` for
`TaucLorentz`, `(Eg, A, B, C)` for the Forouhi-Bloomer `ib` rows. `UBF`
takes dicts because its six fields have names. Energies are eV.

`CodyLorentz`, `TaucLorentz`, `UBF` and `BSplineEps` returned a slightly wrong
n up to 0.12.3 (typically 3e-3 to 1.3e-2 near the absorption edge, issue #8).
Parameters taken from the literature need no change. Parameters **fitted** with
0.12.3 or earlier absorbed the error; `navette.fit.convert_kk` converts them
([fitting.md](fitting.md), section 5).

## Transparent dispersion: Cauchy and Sellmeier

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

wl = np.array([550.0])
al2o3 = MaterialSpec("Cauchy", dict(A=1.615, B=0.0083, C=0.0))
print(evaluate(al2o3, wl))                    # [1.64243802+0.j]
print(evaluate(al2o3, np.array([400.0, 700.0])))

bk7 = MaterialSpec("Sellmeier", dict(
    B1=1.03961212, C1=0.00600069867,
    B2=0.231792344, C2=0.0200179144,
    B3=1.01046945, C3=103.560653,
))
print(evaluate(bk7, np.array([587.5618])))    # [1.51680003+0.j]
```

Both are lossless (`k = 0` by construction). Cauchy `B`, `C` and Sellmeier
`C` carry µm² and µm⁴ (Sellmeier: µm²), even though the grid is in nm — a
fit exported in nm² must be converted before it is written here.

## Band-edge absorption: the Urbach tails

`CauchyUrbach` and `SellmeierUrbach` add an absorption tail for photon
energies below the gap, i.e. wavelengths **above** `lambda_g`; at and below
`lambda_g` the tail is exactly zero. The absorption inverts to a small
positive `k` that decays away from the edge:

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

tl = MaterialSpec("CauchyUrbach", dict(
    A=2.5, B=0.02, C=0.0005,
    alpha0=1.0e4, Eu=0.05, lambda_g=400.0,
))
wl = np.array([380.0, 420.0, 550.0, 700.0])
nk = evaluate(tl, wl)
print(nk.real)
print(nk.imag)                        # 0 below the edge, then decaying tail
assert nk.imag[0] == 0.0              # 380 nm is above the gap energy
assert nk.imag[1] > nk.imag[2] > nk.imag[3] > 0.0
```

```
[2.66248341 2.62944709 2.57157981 2.54289879]
[0.00000000e+00 1.74582241e-05 1.98867470e-11 1.61262695e-15]
```

`alpha0` is the model's absorption scale (1/cm), `Eu` the Urbach energy in
eV and `lambda_g` the gap wavelength in nm, matching the tail's definition
in `navette::materials::common`.

## Oscillator models

Oscillator models evaluate ε(ω) and derive κ from it; the same spec serves
a fit (`material[TiO2].A`) and a solve.

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

wl = np.linspace(400.0, 700.0, 5)
lor = MaterialSpec("Lorentz", dict(osc=[(3.2, 0.1, 1.0)], epsilon_inf=1.0))
print(evaluate(lor, wl))

tau = MaterialSpec("TaucLorentz", dict(
    Eg=1.2, osc=[(122.0, 3.45, 2.54)], epsilon_inf=1.15,
))                                          # amorphous silicon
print(evaluate(tau, wl))

gold = MaterialSpec("DrudeLorentz", dict(
    omega_p=9.0, gamma=0.07, epsilon_inf=9.5, osc=[(2.5, 0.5, 1.0)],
))
print(evaluate(gold, wl))
```

A metal's `n` at visible wavelengths comes out below 1 and `k` grows — the
expected Drude behaviour, not a units error.

## Measured tables

`Table` takes measured data as two `(wavelengths, values)` pairs with at least
two points. Both must use the same wavelengths (equal to within 1e-6,
relative), so a `k` measurement taken on a different grid has to be resampled
onto the `n` grid first, for example with
`np.interp(wl_n, wl_k, k)`. Anything else raises `ValueError`. Up to 0.13.0
the `k_data` wavelengths were ignored: a `k` table on another grid with the
same number of points gave wrong k values without a message.
Interpolation is linear only; a
spline-fitted table is resampled offline, and a non-linear
`interpolation_type_n`/`interpolation_type_k` is refused rather than
silently reinterpreted.

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

si = MaterialSpec("Table", dict(
    n_data=(np.array([400.0, 550.0, 700.0]), np.array([5.57, 4.08, 3.78])),
    k_data=(np.array([400.0, 550.0, 700.0]), np.array([0.387, 0.041, 0.011])),
    n_factor=1.0, k_factor=1.0,
))
print(evaluate(si, np.array([400.0, 550.0, 700.0])))
```

`n_factor` / `k_factor` scale the table without editing it — the hooks a
material group or an uncertainty study uses.

## Free-form models

The three free-form models make their own data the parameters, which is
what a dispersion fit frees. `PointWise` interpolates linearly and holds
the ends; `Spline` offers `pchip`/`makima`/`linear`; `BSplineEps` fits ε₂
as a cubic B-spline and derives ε₁ by Kramers-Kronig.

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

wl = np.array([400.0, 475.0, 550.0, 625.0, 700.0])
pw = MaterialSpec("PointWise", dict(
    wavelengths=[400.0, 550.0, 700.0],
    n=[2.4, 2.3, 2.25],
    k=[0.0, 0.0, 0.001],
))
print(evaluate(pw, wl))

sp = MaterialSpec("Spline", dict(
    wavelengths=[400.0, 550.0, 700.0],
    n=[2.4, 2.3, 2.25],
    k=[0.0, 0.0, 0.001],
    method="pchip",
))
print(evaluate(sp, wl))

bs = MaterialSpec("BSplineEps", dict(
    energies=[1.0, 2.0, 3.0, 4.0],
    eps2=[0.0, 1.0, 0.5, 0.0],
    epsilon_inf=1.0,
))
print(evaluate(bs, wl))
```

A negative knot value is not an error case for `k` or `eps2`: both are read
as `max(value, 0)` inside the model, because a fit may explore a negative
coefficient and absorption cannot be negative.

## Effective media and roughness

The six mixing rules compose **specs**, so a mixed oxide on a graded host is
one spec rather than a preprocessing step. `fraction` is the inclusion
volume fraction; it is not clamped here, so keep it in 0–1. Mori-Tanaka
takes a depolarisation `L` (default 1/3) and the power law an exponent
`alpha` (default 0.5).

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate

wl = np.linspace(400.0, 700.0, 5)
sio2 = MaterialSpec("Sellmeier", dict(
    B1=0.6961663, C1=0.0684043 ** 2,
    B2=0.4079426, C2=0.1162414 ** 2,
    B3=0.8974794, C3=9.896161 ** 2,
))
tio2 = MaterialSpec("Cauchy", dict(A=2.35, B=0.016, C=0.0004))

mix = MaterialSpec("Bruggeman", dict(host=sio2, inclusion=tio2, fraction=0.35))
print(evaluate(mix, wl).real)                 # between 1.46 and 2.35

mix_mt = MaterialSpec("MoriTanaka", dict(
    host=sio2, inclusion=tio2, fraction=0.35, L=0.2,
))
print(evaluate(mix_mt, wl).real)

rough = MaterialSpec("Roughness", dict(bottom=sio2, top=tio2))
print(evaluate(rough, wl).real)               # the EMA interface layer
```

Nesting is recursive: `host` and `inclusion` are themselves specs (or
mappings), so a graded composite is built the same way as a plain one.

## Using a material in a solve

Evaluate the spec on the solve grid and stack the rows: ambient, films,
substrate — thickness 0 for the two half-spaces.

```python
import numpy as np
from navette.materials import MaterialSpec, evaluate
from navette.smatrix.smatrix import Request, ScatterMatrix

wl = np.linspace(400.0, 700.0, 61)
hfo2 = MaterialSpec("Cauchy", dict(A=1.95, B=0.016, C=0.0004))
sio2 = MaterialSpec("Konstant", dict(n=1.46))

n = np.vstack([
    np.ones_like(wl),
    evaluate(hfo2, wl),
    evaluate(sio2, wl),
    np.full_like(wl, 1.52, dtype=complex),
])
d = [0.0, 60.0, 120.0, 0.0]
sm = ScatterMatrix(n, d, wavelengths=wl, angles_deg=[0.0])
rs = np.asarray(sm.compute(Request.RS)["Rs"]).ravel()
print(rs.shape, rs.min(), rs.max())
```

The synthesis drivers take the specs directly — `stack_from_layers`,
`layer_from_material` and `run_needle` evaluate them internally with
`navette.materials.evaluate` (`examples/dual_band_ar.py` is a full run).

## Config libraries (YAML / JSON)

A config library is a list of named `MaterialDefinition` entries. That route
accepts **six** models only — `Konstant`, `TableMaterial`, `Cauchy`,
`CauchyUrbach`, `Sellmeier`, `SellmeierUrbach` — with `TableMaterial` (not
`Table`) and the tabulated data in the entry's `n_data`/`k_data` keys. Any
other model is refused at construction (`Unknown model: …`), and oscillator
models belong on the `MaterialSpec`/`evaluate` surface above, not in a
library file. The rules for `Table` apply here too: `n_data` and `k_data` need
the same wavelengths, and interpolation is linear.
`src/navette/config/excample_materials.yaml` is a small library to start from.

```python
import numpy as np
from navette.config import MaterialDefinition, material_provider_from_library

wl = np.linspace(400.0, 700.0, 5)
library = [
    MaterialDefinition(data={
        "name": "SiO2", "code": "L", "model": "TableMaterial",
        "n_data": {"wavelengths": [400.0, 550.0, 700.0],
                   "values": [1.4700, 1.4600, 1.4550]},
        "k_data": {"wavelengths": [400.0, 550.0, 700.0],
                   "values": [0.0, 0.0, 0.0]},
        "params": {"n_factor": 1.0, "k_factor": 1.0},
    }),
    MaterialDefinition(data={
        "name": "HfO2", "code": "H", "model": "Cauchy",
        "params": {"A": 1.95, "B": 0.016, "C": 0.0004},
    }),
]
provider = material_provider_from_library(library, wl)
print(provider.get_nk("L"))
print(provider.get_nk("H"))
```

The provider keys are the material **codes** (`use_code_map=True`), which is
what `layer_from_config`, `structure_from_config` and
`pipeline_from_config` look up. A material entry also takes
`thickness_bounds={"min_nm": ..., "max_nm": ...}`, the deposition interval
that replaces the run's global clamp for films of that material.

## Limits worth knowing

- `Table` interpolation is linear-only; `interpolation_type_n` /
  `interpolation_type_k` values other than `"linear"` are refused, and
  `k_data` must use the same wavelengths as `n_data`.
- Cauchy/Sellmeier polynomial coefficients carry µm, not nm.
- `CauchyUrbach`, `SellmeierUrbach` and `CodyLorentz` need `Eu >= 0`; 0 means
  no Urbach tail. Start a fit of `Eu` at a realistic value such as 0.05: at or
  very near 0 the tail has almost no slope, and a least-squares fit can stay
  there. Rust code that calls `cauchy_urbach_nk` or `sellmeier_urbach_nk`
  directly must run `materials::common::urbach_energy_check` itself.
- `BSplineEps` needs at least four energies; `UBF` needs `Eu > 0`, `Eg >= 0`
  and `0 <= gamma <= 3.9` (ε₁ does not exist from 4 on). Start a fit of
  `gamma` well below 3.9: n changes so steeply near it that the fit can end in
  a poor solution.
- A negative `k` evaluates here but is refused by every solve door as optical
  gain.
- Wavelength grids are per-evaluation: nothing memoizes across grids, so a
  spec evaluated on a new grid costs a new evaluation.
