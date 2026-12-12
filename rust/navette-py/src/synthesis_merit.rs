// SPDX-License-Identifier: LGPL-3.0-or-later
//! Python bindings for the synthesis merit bridge (`navette-smatrix`).
//!
//! Exposes `MeritSpec` (flat optimization targets + residual kernel),
//! `SimCurves` (simulated/derived rows on the solver grid) and the
//! `build_needle_targets` fold. The intended producer is the Python
//! converter (`TargetCollection.build_merit_spec`), which copies finished
//! ingestion products out of `TargetWeaver.export_entries`.

use std::sync::Arc;

use num_complex::Complex64;
use numpy::{PyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};

use crate::structure::WarnOnce;

use navette::smatrix::synthesis::merit::{
    ConstraintKind, CurveId, IntensityRatio, MeritKey, MeritSpec, MeritTarget, SimCurves,
    SimTransform, StokesDemand, StokesQuantity,
};
use navette::smatrix::synthesis::needle_pass::build_needle_targets as core_fold;

fn parse_curve(s: &str) -> PyResult<CurveId> {
    CurveId::from_str(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Invalid curve id '{s}' (use Rs/Rp/Ru/Ts/Tp/Tu, As/Ap/Au, \
             RBs/RBp/RBu/TBs/TBp/TBu, ABs/ABp/ABu)"
        ))
    })
}

fn parse_kind(s: &str) -> PyResult<ConstraintKind> {
    ConstraintKind::from_str(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Invalid kind '{s}' (use 'e', 'a', 'b', 'r' or 'c')"
        ))
    })
}

fn parse_transform(s: &str) -> PyResult<SimTransform> {
    SimTransform::from_str(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Invalid transform '{s}' (use 'linear', 'log', 'phase' or 'complex')"
        ))
    })
}

fn parse_ratio(s: &str) -> PyResult<IntensityRatio> {
    IntensityRatio::from_str(s).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Invalid ratio '{s}' (use 's/p', 'p/s', 'diattenuation', 'psi_r' or 'psi_t')"
        ))
    })
}

/// Extract the scalar-or-array reference index (PD2): a float becomes a
/// length-1 broadcast row, an array passes through for the native length
/// validation (length 1 or `wavelengths.len()`; anything else refuses via
/// `SimCurves::reference_length_issue`). `value` is the raw Python
/// argument (`None` when defaulted).
fn reference_row(value: Option<&Bound<'_, PyAny>>, default: f64) -> PyResult<Arc<[f64]>> {
    match value {
        None => Ok(Arc::from([default])),
        Some(v) => {
            if let Ok(f) = v.extract::<f64>() {
                return Ok(Arc::from([f]));
            }
            let arr: PyReadonlyArray1<f64> = v.extract().map_err(|_| {
                PyTypeError::new_err("reference indices accept a float or a 1-D float array")
            })?;
            Ok(Arc::from(Vec::from(arr.as_slice()?)))
        }
    }
}

/// The scalar-or-array differential index plus its SHAPE: `Some(len)` is 1
/// for a scalar/length-1 row (the warning case), `None` means the caller
/// supplied a full per-wavelength row (trusted - the engine's own shape).
fn reference_row_len(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    match value {
        None => Ok(Some(1)),
        Some(v) => {
            if v.extract::<f64>().is_ok() {
                return Ok(Some(1));
            }
            let arr: PyReadonlyArray1<f64> = v.extract().map_err(|_| {
                PyTypeError::new_err("reference indices accept a float or a 1-D float array")
            })?;
            Ok(Some(arr.as_slice()?.len()))
        }
    }
}

#[pyclass(name = "SimCurves")]
/// Simulated rows on the solver grid (see `SimCurves` in the core).
pub struct PySimCurves {
    inner: SimCurves,
}

impl PySimCurves {
    pub(crate) fn wrap(inner: SimCurves) -> Self {
        PySimCurves { inner }
    }
}

#[pymethods]
impl PySimCurves {
    #[new]
    #[pyo3(signature = (wavelengths, total_d=0.0, n_front=None, n_back=None, *, angles_deg=None, angles_rad=None))]
    /// Empty rows on the given axes; fill with `set_curve`/`set_complex`.
    /// The rows are labelled by `angles_deg=` or `angles_rad=` (exactly
    /// one), held in radians.
    /// `total_d`/`n_front`/`n_back` are the stack metadata for
    /// differential-phase (`PDts`/`PDtp`) demands (defaults zero the
    /// reference, i.e. differential ≡ absolute). `n_front`/`n_back` take a
    /// float (length-1 broadcast row) or a per-wavelength float array
    /// (PD2) - length 1 or `len(wavelengths)`, anything else refuses.
    fn new(
        wavelengths: PyReadonlyArray1<'_, f64>,
        total_d: f64,
        n_front: Option<&Bound<'_, PyAny>>,
        n_back: Option<&Bound<'_, PyAny>>,
        angles_deg: Option<PyReadonlyArray1<'_, f64>>,
        angles_rad: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
        let w = wavelengths.as_slice()?;
        let nf = reference_row(n_front, 1.0)?;
        let nb = reference_row(n_back, 1.0)?;
        let sim = SimCurves {
            angles: Arc::from(a),
            wavelengths: Arc::from(w),
            total_d,
            n_front_re: nf,
            n_back_re: nb,
            curves: Default::default(),
            back: Default::default(),
            cplx: Default::default(),
            cplx_back: Default::default(),
        };
        if let Some(msg) = sim.reference_length_issue() {
            return Err(PyValueError::new_err(msg));
        }
        Ok(PySimCurves { inner: sim })
    }

    /// Store one intensity row (`Rs/…/ABu`; absorption ids rejected —
    /// absorptance derives from companions).
    fn set_curve(&mut self, curve_id: String, values: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        // Thin over the core setter (key rules + lengths validated there).
        let id = parse_curve(&curve_id)?;
        let arc: Arc<[f64]> = Arc::from(values.as_slice()?);
        self.inner.set_curve(id, arc).map_err(PyValueError::new_err)
    }

    /// Store one complex-amplitude row for phase demands (`Rs/Rp/Ts/Tp`,
    /// `RBs/RBp/TBs/TBp`; absorption/unpolarized rejected).
    fn set_complex(
        &mut self,
        curve_id: String,
        values: PyReadonlyArray1<'_, Complex64>,
    ) -> PyResult<()> {
        // Thin over the core setter (key rules + lengths validated there).
        let id = parse_curve(&curve_id)?;
        let arc: Arc<[Complex64]> = Arc::from(values.as_slice()?);
        self.inner
            .set_complex(id, arc)
            .map_err(PyValueError::new_err)
    }
}

#[pyclass(name = "MeritSpec")]
/// Flat optimization targets (see `MeritSpec` in the core).
pub struct PyMeritSpec {
    inner: MeritSpec,
    /// The scalar-reference warning, once per distinct message.
    warned: WarnOnce,
}

impl PyMeritSpec {
    pub(crate) fn inner(&self) -> &MeritSpec {
        &self.inner
    }

    pub(crate) fn from_inner(inner: MeritSpec) -> Self {
        PyMeritSpec {
            inner,
            warned: WarnOnce::default(),
        }
    }
}

/// Compile a target set (JSON) into a native `MeritSpec` (thin over
/// `targets::compile_merit_spec`): the `build_merit_spec` path.
#[pyfunction]
pub(crate) fn compile_merit_spec(py: Python<'_>, request_json: &str) -> PyResult<PyMeritSpec> {
    let set = navette::smatrix::synthesis::targets::TargetSet::from_json(request_json)
        .map_err(|e| PyValueError::new_err(format!("compile_merit_spec: invalid request: {e}")))?;
    let spec = navette::smatrix::synthesis::targets::compile_merit_spec(&set)
        .map(PyMeritSpec::from_inner)
        .map_err(PyValueError::new_err)?;
    // Warned, not refused (W8a): a retardance demand at 0 deg only is
    // unreachable, not malformed.
    // Likewise an R/T/A demand whose linear normalization tightens its
    // tolerances past 20x: legal, but rarely what the numbers meant.
    let user_warning = py.get_type::<pyo3::exceptions::PyUserWarning>();
    use navette::smatrix::synthesis::targets::{norm_warnings, sp_contrast_warnings};
    for msg in sp_contrast_warnings(&set)
        .into_iter()
        .chain(norm_warnings(&set))
    {
        PyErr::warn(
            py,
            &user_warning,
            std::ffi::CString::new(msg)?.as_c_str(),
            1,
        )?;
    }
    Ok(spec)
}

#[pymethods]
impl PyMeritSpec {
    #[new]
    fn new() -> Self {
        PyMeritSpec::from_inner(MeritSpec::new())
    }

    /// Register a `(angle, curve)` demand group; returns its key index.
    /// The angle is `angle_deg=` or `angle_rad=` (exactly one).
    #[pyo3(signature = (curve_id, *, angle_deg=None, angle_rad=None))]
    fn add_key(
        &mut self,
        curve_id: String,
        angle_deg: Option<f64>,
        angle_rad: Option<f64>,
    ) -> PyResult<usize> {
        let id = parse_curve(&curve_id)?;
        let angle = crate::angles::pick_one("angle", angle_deg, angle_rad)?;
        Ok(self.inner.add_key(MeritKey { angle, curve: id }))
    }

    #[pyo3(signature = (key_idx, wavelengths, normalized, tolerances, kind, transform,
                        norm_factor, band=None, phase=false, differential_passes=None,
                        weight=1.0, count_norm=None, integral=false, retardance=false,
                        ratio=None, dispersion=None, stokes=None, stokes_input=None,
                        point_weights=None))]
    /// Append one target frame. Arrays are per-point values on `wavelengths`.
    /// `differential_passes` (None = absolute phase; 1.0 = `PDts`/`PDtp`
    /// transmitted) subtracts the equivalent-medium reference (see
    /// `SimCurves` metadata); requires `phase=true`. `retardance` samples
    /// `arg(z_p · conj(z_s))` on a p key (`Rp`/`Tp`/`RBp`/`TBp`); requires
    /// `phase=true` and no `differential_passes`. `ratio` (`"s/p"`,
    /// `"p/s"`, `"diattenuation"`, `"psi_r"` or `"psi_t"`) samples that
    /// ratio of the p key's intensity and its s partner instead; it
    /// excludes `phase`. `dispersion` (1..=4: GD, GDD, TOD, FOD, in fs^n)
    /// samples that ω derivative of the key's unwrapped phase over the
    /// simulated grid; it requires `phase=true` and `transform="linear"`.
    /// `stokes` (`"s0"`..`"s3"`, `"dop"`) samples that Stokes quantity of
    /// the light a front p key's element (`Rp`/`Tp`) returns for
    /// `stokes_input`, the input as a normalized Stokes vector
    /// `(q1, q2, q3)`, `|q| <= 1`; the two come together, exclude `phase`
    /// and need `transform="linear"`.
    /// `weight` scales the frame's merit sum; `count_norm` (target-level
    /// point count, resolved by the converter) divides it. `integral`
    /// constrains the mean of the scaled diffs (single residual).
    /// `point_weights` (one per point, None = all ones) multiply `weight`
    /// point by point; an integral target takes their weighted mean.
    #[allow(clippy::too_many_arguments)]
    fn add_target(
        &mut self,
        key_idx: u32,
        wavelengths: PyReadonlyArray1<'_, f64>,
        normalized: PyReadonlyArray1<'_, f64>,
        tolerances: PyReadonlyArray1<'_, f64>,
        kind: String,
        transform: String,
        norm_factor: f64,
        band: Option<PyReadonlyArray1<'_, f64>>,
        phase: bool,
        differential_passes: Option<f64>,
        weight: f64,
        count_norm: Option<f64>,
        integral: bool,
        retardance: bool,
        ratio: Option<String>,
        dispersion: Option<u8>,
        stokes: Option<String>,
        stokes_input: Option<[f64; 3]>,
        point_weights: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let stokes = match (stokes.as_deref(), stokes_input) {
            (None, None) => None,
            (Some(q), Some(input)) => Some(StokesDemand {
                quantity: StokesQuantity::from_str(q).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "stokes must be one of 's0', 's1', 's2', 's3', 'dop' (got {q:?})"
                    ))
                })?,
                input,
            }),
            _ => {
                return Err(PyValueError::new_err(
                    "stokes and stokes_input come together",
                ));
            }
        };
        let pw: Vec<f64> = match point_weights {
            Some(a) => a.as_slice()?.to_vec(),
            None => Vec::new(),
        };
        let wl = wavelengths.as_slice()?;
        let nt = normalized.as_slice()?;
        let tol = tolerances.as_slice()?;
        let b: Vec<f64> = match band {
            Some(a) => a.as_slice()?.to_vec(),
            None => Vec::new(),
        };
        self.inner
            .add_target(MeritTarget {
                key_idx,
                // F2.1: the Python door is single-environment until
                // F2.4 opens `environments=`. Stated, not defaulted -
                // the field has no `Default`, so a later widening of
                // this door cannot forget to route.
                env_idx: 0,
                wavelengths: Arc::from(wl),
                kind: parse_kind(&kind)?,
                transform: parse_transform(&transform)?,
                norm_factor,
                normalized_targets: Arc::from(nt),
                tolerances: Arc::from(tol),
                band: Arc::from(b.as_slice()),
                phase,
                differential_passes,
                retardance,
                ratio: ratio.as_deref().map(parse_ratio).transpose()?,
                dispersion,
                stokes,
                weight,
                count_norm,
                integral,
                point_weights: Arc::from(pw),
            })
            .map_err(PyValueError::new_err)
    }

    /// Scalar merit: Σ residual² + `missing_penalty` per missing key group.
    fn merit(&self, py: Python<'_>, sim: &PySimCurves, missing_penalty: f64) -> PyResult<f64> {
        warn_scalar_reference(py, self, &sim.inner)?;
        let inner = &self.inner;
        let sim_inner = &sim.inner;
        Ok(py.detach(move || inner.merit(sim_inner, missing_penalty)))
    }

    /// Fixed-length residual vector (zeros where inactive).
    fn residuals(
        &self,
        py: Python<'_>,
        sim: &PySimCurves,
    ) -> PyResult<Py<PyArray<f64, numpy::Ix1>>> {
        warn_scalar_reference(py, self, &sim.inner)?;
        let mut out = Vec::new();
        self.inner
            .residuals(&sim.inner, &mut out)
            .map_err(|id| PyValueError::new_err(format!("missing curve for demand {id:?}")))?;
        Ok(PyArray::from_vec(py, out).unbind())
    }

    /// Total residual components (active or not).
    fn n_residuals(&self) -> usize {
        self.inner.n_residuals()
    }
}

/// Reference-rotation factors for differential-phase demands (thin over
/// the core kernel): `exp(-i·ref)` per wavelength. `n_inc` takes a float
/// (length-1 broadcast) or a per-wavelength float array (PD2); a scalar
/// index on a differential rotation warns (ground rule 6 - announced,
/// never silent; the engine cannot know the medium it was not given),
/// once per call site via Python's warning dedup. The angle is
/// `angle_deg=` or `angle_rad=` (exactly one).
#[pyfunction]
#[pyo3(signature = (wavelengths, n_inc=None, total_d=0.0, passes=1.0, *, angle_deg=None, angle_rad=None))]
pub fn reference_rotation(
    py: Python<'_>,
    wavelengths: PyReadonlyArray1<'_, f64>,
    n_inc: Option<&Bound<'_, PyAny>>,
    total_d: f64,
    passes: f64,
    angle_deg: Option<f64>,
    angle_rad: Option<f64>,
) -> PyResult<Py<PyArray1<Complex64>>> {
    use navette::smatrix::synthesis::merit::reference_rotation as core_rot;
    let angle = crate::angles::pick_one("angle", angle_deg, angle_rad)?;
    let row = reference_row(n_inc, 1.0)?;
    let n_wl = wavelengths.as_slice()?.len();
    if passes != 0.0 {
        if let Some(row_len) = reference_row_len(n_inc)? {
            if row_len == 1 && row_len != n_wl {
                let n_val = match n_inc {
                    Some(v) if v.extract::<f64>().is_ok() => {
                        format!("{}", v.extract::<f64>().unwrap())
                    }
                    _ => format!("{}", row.as_ref()[0]),
                };
                let msg = format!(
                    "reference_rotation: scalar reference index n_inc={} for a \
differential rotation (passes={}) - if the incidence medium is \
dispersive, pass the per-wavelength array (length {})",
                    n_val, passes, n_wl
                );
                let user_warning = py.get_type::<pyo3::exceptions::PyUserWarning>();
                PyErr::warn(
                    py,
                    &user_warning,
                    std::ffi::CString::new(msg.clone())?.as_c_str(),
                    1,
                )?;
            }
        }
    }
    let rot = core_rot(wavelengths.as_slice()?, angle, &row, total_d, passes)
        .map_err(PyValueError::new_err)?;
    Ok(PyArray::from_vec(py, rot).into())
}

/// Apply per-wavelength rotation factors to flat rows (thin over the
/// core kernel): returns the rotated rows.
#[pyfunction]
pub(crate) fn rotate_rows(rows: Vec<Complex64>, rot: Vec<Complex64>) -> PyResult<Vec<Complex64>> {
    use navette::smatrix::synthesis::merit::rotate_rows as core_rotate;
    let mut out = rows;
    core_rotate(&mut out, &rot).map_err(PyValueError::new_err)?;
    Ok(out)
}

/// The permanent guard (PD2, the part that outlives PD1): a scalar
/// (length-1) reference row on a spec with a differential demand warns.
/// After PD1 the native path is correct by construction (it reads the
/// stack); the remaining way to hand a frozen index to a dispersive
/// medium is a hand-built `SimCurves` with a scalar row. The door cannot
/// know the stack it was not given - whether a constant medium is really
/// air - so this is a warning, never silent and never a refusal (ground
/// rule 6; air stays a legitimate scalar). The spec remembers what it
/// said ([`WarnOnce`]), so an LM loop hears it once even under an
/// "always" filter.
fn warn_scalar_reference(py: Python<'_>, owner: &PyMeritSpec, sim: &SimCurves) -> PyResult<()> {
    let spec = &owner.inner;
    if !spec.uses_differential() {
        return Ok(());
    }
    let (front_demanded, back_demanded) = spec.demanded_reference_sides();
    let nf = sim.n_front_re.as_ref();
    let nb = sim.n_back_re.as_ref();
    // Report only the sides a demand can actually read (review PD G1):
    // no label maps to the back yet, so a default scalar `n_back` on a
    // front-only spec is correct, not a hazard - warning about it would
    // cry wolf at callers who did exactly what the guard asked.
    if !(front_demanded && nf.len() == 1) && !(back_demanded && nb.len() == 1) {
        return Ok(());
    }
    let sides = [
        ("n_front", front_demanded, nf),
        ("n_back", back_demanded, nb),
    ]
    .into_iter()
    .filter(|(_, demanded, row)| *demanded && row.len() == 1)
    .map(|(name, _, row)| format!("{}={}", name, row[0]))
    .collect::<Vec<_>>()
    .join(", ");
    let msg = format!(
        "differential-phase demand with a scalar reference index ({}) - \
if the incidence or exit medium is dispersive, supply the \
per-wavelength array (SimCurves n_front/n_back or \
apply_reference_rotation)",
        sides
    );
    if !owner.warned.fresh(std::slice::from_ref(&msg)) {
        return Ok(());
    }
    let user_warning = py.get_type::<pyo3::exceptions::PyUserWarning>();
    PyErr::warn(
        py,
        &user_warning,
        std::ffi::CString::new(msg)?.as_c_str(),
        1,
    )
}

/// Fold a spec into per-quantity `(targets, weights)` pairs (angle-major),
/// one set per polarization branch. Returns `{"s": {...}, "p": {...}}`;
/// each branch dict has `r/t/a/rb/tb/ab` pairs plus `phi0..phi3` (one pair
/// per S-matrix channel — emit one `P_PHI` call per used channel), plus
/// `grads_r`/`grads_t`: the Option-B color buckets (`dF/dcurve` per
/// angle-major point, weight/residual already folded in). They are NOT a
/// target/weight pair — pass them straight to `needle_gradient`'s
/// `grads_r`/`grads_t`, which deposits them into the `P` / `P_T` channels.
/// All-zero when the spec has no color demands. Omitting them is what made
/// the documented Python fold → `needle_gradient` flow return a
/// silent-zero color gradient (R4.2). Feed branch `"s"` to
/// `needle_gradient(pol="s")` and `"p"` to `pol="p"`: the two results sum
/// to the merit's slope. The grid is `angles_deg=` or `angles_rad=`
/// (exactly one); it is matched against the spec's keys in radians.
#[pyfunction]
#[pyo3(signature = (spec, wavelengths, sim=None, *, angles_deg=None, angles_rad=None))]
pub fn build_needle_targets(
    py: Python<'_>,
    spec: &PyMeritSpec,
    wavelengths: PyReadonlyArray1<'_, f64>,
    sim: Option<&PySimCurves>,
    angles_deg: Option<PyReadonlyArray1<'_, f64>>,
    angles_rad: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
    let w = wavelengths.as_slice()?.to_vec();
    if let Some(s) = sim {
        warn_scalar_reference(py, spec, &s.inner)?;
    }
    let nt = py
        .detach({
            let spec_inner = &spec.inner;
            let sim_inner = sim.map(|s| &s.inner);
            move || core_fold(spec_inner, &a, &w, sim_inner)
        })
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("s", branch_dict(py, nt.s)?)?;
    d.set_item("p", branch_dict(py, nt.p)?)?;
    Ok(d.unbind())
}

/// One polarization branch of a fold as the dict `build_needle_targets`
/// documents.
fn branch_dict(
    py: Python<'_>,
    f: navette::smatrix::synthesis::needle_pass::PolFold,
) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    let pair = |name: &str, p: (Vec<f64>, Vec<f64>)| -> PyResult<()> {
        let inner = PyDict::new(py);
        inner.set_item("targets", PyArray::from_vec(py, p.0))?;
        inner.set_item("weights", PyArray::from_vec(py, p.1))?;
        d.set_item(name, inner)?;
        Ok(())
    };
    pair("r", f.r)?;
    pair("t", f.t)?;
    pair("a", f.a)?;
    pair("rb", f.rb)?;
    pair("tb", f.tb)?;
    pair("ab", f.ab)?;
    d.set_item("grads_r", PyArray::from_vec(py, f.grad_r))?;
    d.set_item("grads_t", PyArray::from_vec(py, f.grad_t))?;
    for (i, p) in f.phi.into_iter().enumerate() {
        // Exact dM/dD correction for differential demands (0.0 otherwise):
        // subtract from the assembled P_PHI gradient (see `needle_gradient`
        // `gain_shift_phi`). Uniform in z — the needle site never moves.
        let inner = PyDict::new(py);
        inner.set_item("targets", PyArray::from_vec(py, p.0))?;
        inner.set_item("weights", PyArray::from_vec(py, p.1))?;
        inner.set_item("gain_shift", f.phi_gain_shift[i])?;
        d.set_item(format!("phi{i}"), inner)?;
    }
    Ok(d)
}
