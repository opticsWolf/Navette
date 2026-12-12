// SPDX-License-Identifier: LGPL-3.0-or-later
//! Python bindings for the needle synthesis pipeline (`navette-smatrix`).
//!
//! Exposes the optimizer loop as data-in/data-out classes; target definition
//! stays on the spectralweave surface (`TargetCollection` → `build_merit_spec`
//! → `MeritSpec`). The pipeline constructor takes that `MeritSpec` plus the
//! grid and folds it internally (`SpectralInputs::from_spec`, conservative
//! form), so no target-level option is re-declared here:
//!
//! ```python
//! spec = build_merit_spec(collection)          # full target options
//! stack = DesignStack(ambient, substrate, films)
//! pipe = NeedlePipeline(stack, spec, angles, wavls)  # pool: the layers' own
//! result = pipe.run()                          # dict + final "stack"
//! ```

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use num_complex::Complex64;
use numpy::{PyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyAny, PyDict};

use navette::lsq::backends::LsqBackend;
use navette::lsq::lm::{JacobianMode, LmConfig, LmDamping};
use navette::smatrix::synthesis::config::PipelineConfig;
use navette::smatrix::synthesis::context::DesignContext;
use navette::smatrix::synthesis::cycle::{
    label_pool, pool_entry, pool_from_layers, InsertRules, Insertion, NeedleCycleConfig,
    NeedleRules,
};
use navette::smatrix::synthesis::design_config::{build_design, DesignRequest};
use navette::smatrix::synthesis::evaluator::SmatrixContext;
use navette::smatrix::synthesis::pipeline::{NeedlePipeline, PipelinePhaseResult, SpectralInputs};
use navette::smatrix::synthesis::structure::{
    ClampReport, DesignStack, LayerSpec, ThicknessBounds,
};

use crate::synthesis_merit::{PyMeritSpec, PySimCurves};

// ---------------------------------------------------------------------------
// LayerSpec / DesignStack
// ---------------------------------------------------------------------------

// `from_py_object`: see the note in config.rs -- explicit opt-in to the
// derive pyo3 0.28 still generates implicitly for Clone pyclasses.
#[pyclass(name = "LayerSpec", from_py_object)]
/// One design-stack layer: material name + nk evaluated on the simulation
/// grid (see `LayerSpec` in the core). Evaluate materials in Python
/// (`navette.materials.evaluate`) and pass the array — this class is data.
#[derive(Clone)]
pub struct PyLayerSpec {
    inner: LayerSpec,
}

impl PyLayerSpec {
    pub(crate) fn from_inner(inner: LayerSpec) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl PyLayerSpec {
    #[new]
    #[pyo3(signature = (material, nk, thickness, coherent=true, rough_type=0, rough_val=0.0, optimize=true, needle=true, label=None))]
    /// `nk`: complex array, one entry per simulation wavelength.
    /// Ambient/substrate entries are fixed by construction (never
    /// optimized, removed, or hosting — pass `optimize=False,
    /// needle=False` for them). `label`: the pool material this film is
    /// made of (a pool label); without one the film is matched to the
    /// pool by its index.
    #[allow(clippy::too_many_arguments)]
    fn new(
        material: String,
        nk: PyReadonlyArray1<'_, Complex64>,
        thickness: f64,
        coherent: bool,
        rough_type: i32,
        rough_val: f64,
        optimize: bool,
        needle: bool,
        label: Option<String>,
    ) -> PyResult<Self> {
        let n = nk.as_slice()?;
        if n.is_empty() {
            return Err(PyValueError::new_err("nk must be non-empty"));
        }
        if !thickness.is_finite() || thickness < 0.0 {
            return Err(PyValueError::new_err(format!(
                "thickness must be finite and >= 0 (got {thickness})"
            )));
        }
        Ok(PyLayerSpec {
            inner: LayerSpec {
                material: Arc::from(material),
                nk: Arc::from(n),
                d_nm: thickness,
                coherent,
                rough_type,
                rough_val,
                optimize,
                needle,
                label: label.map(Arc::from),
            },
        })
    }

    #[getter]
    fn material(&self) -> String {
        self.inner.material.to_string()
    }

    #[getter]
    fn thickness(&self) -> f64 {
        self.inner.d_nm
    }

    #[getter]
    fn nk<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray<Complex64, numpy::Ix1>> {
        PyArray::from_slice(py, &self.inner.nk)
    }

    #[getter]
    fn coherent(&self) -> bool {
        self.inner.coherent
    }

    #[getter]
    fn rough_type(&self) -> i32 {
        self.inner.rough_type
    }

    #[getter]
    fn rough_val(&self) -> f64 {
        self.inner.rough_val
    }

    #[getter]
    fn optimize(&self) -> bool {
        self.inner.optimize
    }

    #[getter]
    fn needle(&self) -> bool {
        self.inner.needle
    }

    /// The pool material this film is made of, or `None`.
    #[getter]
    fn label(&self) -> Option<String> {
        self.inner.label.as_deref().map(str::to_string)
    }

    fn __repr__(&self) -> String {
        format!(
            "LayerSpec(material={:?}, d={:.3}nm, optimize={}, needle={})",
            self.inner.material.as_ref(),
            self.inner.d_nm,
            self.inner.optimize,
            self.inner.needle,
        )
    }
}

fn layer_dict<'a>(py: Python<'a>, l: &'a LayerSpec) -> PyResult<Bound<'a, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("material", l.material.as_ref())?;
    d.set_item("thickness", l.d_nm)?;
    d.set_item("nk", PyArray::from_slice(py, &l.nk))?;
    d.set_item("coherent", l.coherent)?;
    d.set_item("rough_type", l.rough_type)?;
    d.set_item("rough_val", l.rough_val)?;
    d.set_item("optimize", l.optimize)?;
    d.set_item("needle", l.needle)?;
    d.set_item("label", l.label.as_deref())?;
    Ok(d)
}

#[pyclass(name = "DesignStack")]
/// Thin-film stack: fixed ambient + films + fixed substrate (see
/// `DesignStack` in the core). Mutated in place by the pipeline; read back
/// with `films()` / `to_dict()`.
pub struct PyDesignStack {
    inner: DesignStack,
}

/// One film for `run_design`: evaluated nk + authoring flags.
///
/// `pub(crate)` to match `assemble_design`/`run_design`, which take it by
/// value: a private type in a crate-visible signature is a private-interface
/// warning, not an encapsulation win.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
pub(crate) struct PyFilmInput<'a> {
    name: String,
    nk: numpy::PyReadonlyArray1<'a, Complex64>,
    d_nm: f64,
    coherent: bool,
    roughness: f64,
    rough_type: i32,
    inhomogen: bool,
    inh_delta: f64,
    interface: bool,
    interface_thickness: f64,
    optimize: bool,
    needle: bool,
    /// Absent (or `None`) = plain film. F1.1/A5: the design path's
    /// gradient transport; `nk_b` rides the dict, Python-evaluated.
    #[pyo3(default)]
    gradient: Option<PyGradientInput>,
    /// Absent (or `None`) = not an interlayer. Present: the film is a
    /// gradient interlayer whose profile is this template (no materials:
    /// they are its neighbours), and its `nk` is ignored.
    #[pyo3(default)]
    interlayer: Option<PyInterlayerInput>,
}

/// The interlayer film-dict fields: a gradient profile without endpoints.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
#[derive(Clone)]
pub(crate) struct PyInterlayerInput {
    mode: PyGradMode,
    #[pyo3(default)]
    sublayers: Option<u32>,
    ema: PyEma,
}

/// The interlayer template the core reads (endpoint names left empty).
fn interlayer_spec(g: PyInterlayerInput) -> navette::structure::GradientSpec {
    navette::structure::GradientSpec {
        material_a: String::new(),
        material_b: String::new(),
        ema: g.ema.0,
        mode: g.mode.0,
        shape: navette::structure::ProfileShape::Linear,
        sublayers: g.sublayers,
    }
}

/// The gradient film-dict fields (A5). `material_a` must name the film
/// itself (its nk is the registered host spectrum); `nk_b` is the
/// inclusion spectrum on the grid as `(re, im)` pairs.
#[derive(FromPyObject)]
#[pyo3(from_item_all)]
#[derive(Clone)]
pub(crate) struct PyGradientInput {
    material_a: String,
    material_b: String,
    nk_b: Vec<(f64, f64)>,
    /// The profile mode, tagged (F1.2: FixedSpan or RateCapped).
    mode: PyGradMode,
    /// `#[pyo3(default)]` because `None` may ride as an explicit null or
    /// (from older callers) as an absent key.
    #[pyo3(default)]
    sublayers: Option<u32>,
    ema: PyEma,
}

/// The mixing-rule surface of a gradient film dict (A6): a bare name
/// (defaults per variant, same ones `MaterialSpec`'s dispatcher uses) or
/// the serde-tagged one-key map `{name: {param: value}}`.
#[derive(Clone)]
pub(crate) struct PyEma(pub navette::materials::MixRule);

impl FromPyObject<'_, '_> for PyEma {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, PyErr> {
        use navette::materials::MixRule;
        if let Ok(name) = obj.extract::<String>() {
            return MixRule::from_name(&name)
                .map(PyEma)
                .map_err(PyValueError::new_err);
        }
        let dict = obj.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err(
                "ema must be a mixing-rule name (e.g. 'Bruggeman') or a one-key \
                 {name: params} map",
            )
        })?;
        let mut it = dict.iter();
        let (name, params) = it
            .next()
            .ok_or_else(|| PyValueError::new_err("empty ema map"))?;
        if it.next().is_some() {
            return Err(PyValueError::new_err(
                "ema map must have exactly one key (the rule name)",
            ));
        }
        let name: String = name.extract()?;
        let mut p: BTreeMap<String, f64> = if params.is_none() {
            BTreeMap::new()
        } else {
            params.extract()?
        };
        let rule = match name.as_str() {
            "Bruggeman" => MixRule::Bruggeman {
                max_iter: p.remove("max_iter").map(|v| v as usize).unwrap_or(100),
                tol: p.remove("tol").unwrap_or(1e-9),
            },
            "MaxwellGarnett" => MixRule::MaxwellGarnett,
            "Looyenga" => MixRule::Looyenga,
            "Lichtenecker" => MixRule::Lichtenecker,
            "MoriTanaka" => MixRule::MoriTanaka {
                l: p.remove("l").unwrap_or(1.0 / 3.0),
            },
            "PowerLaw" => MixRule::PowerLaw {
                alpha: p.remove("alpha").unwrap_or(0.5),
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown mixing rule '{other}' (one of Bruggeman, \
                     MaxwellGarnett, Looyenga, Lichtenecker, MoriTanaka, PowerLaw)"
                )));
            }
        };
        if !p.is_empty() {
            return Err(PyValueError::new_err(format!(
                "unknown ema parameters {p:?} for '{name}'"
            )));
        }
        Ok(PyEma(rule))
    }
}

/// The profile mode of a gradient film dict (F1.2): the serde-tagged
/// one-key form `{"FixedSpan": {"f_start":.., "f_end":..}}` or
/// `{"RateCapped": {"f_start":.., "rate":.., "ref_thickness":..,
/// "f_min":.., "f_max":..}}` - the same shape the core's serde derives,
/// built here because the PyO3 door is not serde-bound.
#[derive(Clone)]
pub(crate) struct PyGradMode(pub navette::structure::gradient::GradientMode);

impl FromPyObject<'_, '_> for PyGradMode {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> Result<Self, PyErr> {
        use navette::structure::gradient::GradientMode;
        let dict = obj.cast::<PyDict>().map_err(|_| {
            PyValueError::new_err(
                "gradient mode must be a one-key {mode: params} map \
                 ('FixedSpan' or 'RateCapped')",
            )
        })?;
        let mut it = dict.iter();
        let (name, params) = it
            .next()
            .ok_or_else(|| PyValueError::new_err("empty gradient mode map"))?;
        if it.next().is_some() {
            return Err(PyValueError::new_err(
                "gradient mode map must have exactly one key (the mode name)",
            ));
        }
        let name: String = name.extract()?;
        let g = |params: &Bound<'_, PyAny>, key: &str| -> PyResult<Option<f64>> {
            match params.get_item(key) {
                Ok(v) if !v.is_none() => Ok(Some(v.extract()?)),
                Ok(_) => Ok(None),
                Err(_) => Ok(None),
            }
        };
        let req = |params: &Bound<'_, PyAny>, key: &str| -> PyResult<f64> {
            g(params, key)?.ok_or_else(|| {
                PyValueError::new_err(format!("gradient mode '{name}' requires '{key}'."))
            })
        };
        let mode = match name.as_str() {
            "FixedSpan" => {
                let f_start = req(&params, "f_start")?;
                let f_end = req(&params, "f_end")?;
                GradientMode::FixedSpan { f_start, f_end }
            }
            "RateCapped" => {
                let f_start = g(&params, "f_start")?.unwrap_or(0.0);
                let rate = req(&params, "rate")?;
                let ref_thickness = g(&params, "ref_thickness")?.unwrap_or(100.0);
                let f_min = g(&params, "f_min")?.unwrap_or(0.0);
                let f_max = g(&params, "f_max")?.unwrap_or(1.0);
                GradientMode::RateCapped {
                    f_start,
                    rate,
                    ref_thickness,
                    f_min,
                    f_max,
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown gradient mode '{other}' (one of FixedSpan, RateCapped)"
                )));
            }
        };
        Ok(PyGradMode(mode))
    }
}

/// The transport into the core (GradientJson, A5).
fn gradient_json(g: PyGradientInput) -> navette::structure::gradient::GradientJson {
    navette::structure::gradient::GradientJson {
        material_a: g.material_a,
        material_b: g.material_b,
        nk_b: g
            .nk_b
            .into_iter()
            .map(|(re, im)| Complex64::new(re, im))
            .collect(),
        ema: g.ema.0,
        mode: g.mode.0,
        sublayers: g.sublayers,
    }
}

/// Assemble evaluated arrays into an expanded stack (thin over
/// `driver::assemble_stack`): the `stack_from_layers` path without the run.
/// Returns `(stack, pool)`: the needle material pool as `LayerSpec`s,
/// `materials` (label, nk) deduplicated by index, or the layers' own
/// materials when `None`. Warnings re-emit as Python warnings.
#[pyfunction]
#[pyo3(signature = (ambient_nk, ambient_name, substrate_nk, substrate_name, films, groups, materials, wavelengths))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_design(
    py: Python<'_>,
    ambient_nk: Vec<Complex64>,
    ambient_name: String,
    substrate_nk: Vec<Complex64>,
    substrate_name: String,
    films: Vec<PyFilmInput<'_>>,
    groups: std::collections::HashMap<String, Py<crate::structure::PyGroup>>,
    materials: Option<Vec<(String, Vec<Complex64>)>>,
    wavelengths: PyReadonlyArray1<'_, f64>,
) -> PyResult<(Py<PyDesignStack>, Vec<PyLayerSpec>)> {
    use navette::smatrix::synthesis::driver::{assemble_stack, ArrayFilm};
    let w = wavelengths.as_slice()?;
    let af: Vec<ArrayFilm> = films
        .iter()
        .map(|f| ArrayFilm {
            name: f.name.clone(),
            nk: f.nk.as_slice().unwrap_or(&[]).to_vec(),
            d_nm: f.d_nm,
            coherent: f.coherent,
            roughness: f.roughness,
            rough_type: f.rough_type,
            inhomogen: f.inhomogen,
            inh_delta: f.inh_delta,
            interface: f.interface,
            interface_thickness: f.interface_thickness,
            optimize: f.optimize,
            needle: f.needle,
            gradient: f.gradient.clone().map(gradient_json),
            interlayer: f.interlayer.clone().map(interlayer_spec),
        })
        .collect();
    let gm: std::collections::HashMap<String, navette::structure::Group> = groups
        .iter()
        .map(|(k, g)| (k.clone(), g.bind(py).borrow().inner_clone()))
        .collect();
    if let Some(ms) = &materials {
        for (name, nk) in ms {
            if nk.len() != w.len() {
                return Err(PyValueError::new_err(format!(
                    "needle material '{}': nk length {} != {} wavelengths",
                    name,
                    nk.len(),
                    w.len()
                )));
            }
        }
    }
    let (stack, warnings) = assemble_stack(
        &ambient_name,
        ambient_nk,
        &substrate_name,
        substrate_nk,
        &af,
        &gm,
        w,
    )
    .map_err(PyValueError::new_err)?;
    crate::structure::emit_warnings(py, "assemble_design", &warnings)?;
    let pool = match materials {
        None => pool_from_layers(&stack, |_| true),
        Some(ms) => label_pool(
            ms.into_iter()
                .map(|(name, nk)| pool_entry(&name, std::sync::Arc::from(nk))),
        ),
    }
    .map_err(PyValueError::new_err)?;
    let pool = pool.iter().cloned().map(PyLayerSpec::from_inner).collect();
    Ok((Py::new(py, PyDesignStack::from_inner(stack))?, pool))
}

/// End-to-end design run over evaluated arrays (thin over
/// `driver::run_design`): assemble once, fold demands, macro-loop.
/// `callback(macro_cycle, phase_dict)` aborts on raise (`USER_ABORT`).
/// `materials` is the needle pool as (label, nk); `None` takes the layers'
/// own materials. `insert_rules` ({host label: [needle labels]}), `outer`
/// and `inner` (allowed edge materials) are the `NeedleRules`, in pool
/// labels; `seed_edges` (nm) seeds an edge off its list.
/// `thickness_bounds` ({label: (min_nm, max_nm)}) gives a film name or a
/// pool label its own deposition interval (it replaces the run's clamp for
/// those films and seeds needles inside it); an unknown label is refused.
/// Returns the
/// full report dict including the final
/// `stack`; assembly warnings (dropped ambient absorption, homogenized
/// graded film) re-emit as Python warnings.
#[pyfunction]
#[pyo3(signature = (ambient_nk, ambient_name, substrate_nk, substrate_name, films, groups, materials, wavelengths, spec, pipeline_config=None, needle_config=None, lm=None, callback=None, insert_rules=None, outer=None, inner=None, seed_edges=None, *, angles_deg=None, angles_rad=None, thickness_bounds=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_design(
    py: Python<'_>,
    ambient_nk: Vec<Complex64>,
    ambient_name: String,
    substrate_nk: Vec<Complex64>,
    substrate_name: String,
    films: Vec<PyFilmInput<'_>>,
    groups: std::collections::HashMap<String, Py<crate::structure::PyGroup>>,
    materials: Option<Vec<(String, Vec<Complex64>)>>,
    wavelengths: PyReadonlyArray1<'_, f64>,
    spec: &crate::synthesis_merit::PyMeritSpec,
    pipeline_config: Option<Py<PyPipelineConfig>>,
    needle_config: Option<Py<PyNeedleCycleConfig>>,
    lm: Option<Py<PyLmConfig>>,
    callback: Option<Py<PyAny>>,
    insert_rules: Option<InsertRules>,
    outer: Option<Vec<String>>,
    inner: Option<Vec<String>>,
    seed_edges: Option<f64>,
    angles_deg: Option<PyReadonlyArray1<'_, f64>>,
    angles_rad: Option<PyReadonlyArray1<'_, f64>>,
    thickness_bounds: Option<std::collections::HashMap<String, (f64, f64)>>,
) -> PyResult<Py<PyDict>> {
    use navette::smatrix::synthesis::driver::{
        run_design_with_bounds as core_run, ArrayFilm, ArrayMaterial,
    };
    let mut bounds = std::collections::BTreeMap::new();
    for (label, (lo, hi)) in thickness_bounds.unwrap_or_default() {
        let b = ThicknessBounds::new(lo, hi)
            .map_err(|e| PyValueError::new_err(format!("thickness_bounds[{label:?}]: {e}")))?;
        bounds.insert(std::sync::Arc::<str>::from(label), b);
    }
    let rules = NeedleRules {
        insert: insert_rules,
        outer,
        inner,
        seed_edges,
    };
    let w = wavelengths.as_slice()?.to_vec();
    let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
    let cfg = pipeline_config
        .map(|c| c.bind(py).borrow().inner.clone())
        .unwrap_or_default();
    let needle_cfg = needle_config
        .map(|c| c.bind(py).borrow().inner.clone())
        .unwrap_or_default();
    let lm_cfg = lm
        .map(|l| l.bind(py).borrow().inner.clone())
        .unwrap_or_default();
    let af: Vec<ArrayFilm> = films
        .iter()
        .map(|f| ArrayFilm {
            name: f.name.clone(),
            nk: f.nk.as_slice().unwrap_or(&[]).to_vec(),
            d_nm: f.d_nm,
            coherent: f.coherent,
            roughness: f.roughness,
            rough_type: f.rough_type,
            inhomogen: f.inhomogen,
            inh_delta: f.inh_delta,
            interface: f.interface,
            interface_thickness: f.interface_thickness,
            optimize: f.optimize,
            needle: f.needle,
            gradient: f.gradient.clone().map(gradient_json),
            interlayer: f.interlayer.clone().map(interlayer_spec),
        })
        .collect();
    let gm: std::collections::HashMap<String, navette::structure::Group> = groups
        .iter()
        .map(|(k, g)| (k.clone(), g.bind(py).borrow().inner_clone()))
        .collect();
    let pool: Option<Vec<ArrayMaterial>> = materials.map(|ms| {
        ms.into_iter()
            .map(|(name, nk)| ArrayMaterial {
                name,
                nk,
                thickness_bounds: None,
            })
            .collect()
    });
    let (res, stack, warnings) = py
        .detach({
            let spec_inner = spec.inner().clone();
            move || {
                core_run(
                    &ambient_name,
                    ambient_nk,
                    &substrate_name,
                    substrate_nk,
                    &af,
                    &gm,
                    pool.as_deref(),
                    &bounds,
                    &rules,
                    &w,
                    &a,
                    &spec_inner,
                    cfg,
                    needle_cfg,
                    lm_cfg,
                    |cycle, phase| match &callback {
                        None => Ok(()),
                        Some(cb) => Python::attach(|py| {
                            let d = phase_dict(py, phase).map_err(|e| e.to_string())?;
                            cb.call1(py, (cycle, d))
                                .map(|_| ())
                                .map_err(|e| format!("needle callback failed: {e}"))
                        }),
                    },
                )
            }
        })
        .map_err(PyValueError::new_err)?;
    crate::structure::emit_warnings(py, "run_design", &warnings)?;
    result_to_dict(py, &res, PyDesignStack::from_inner(stack))
}

/// End-to-end design run from a typed request (JSON) — the
/// multi-environment door (F2.4).
///
/// `request_json` is a serialized `DesignRequest`: the same document
/// `design_from_config` takes, plus its `design` segments and
/// `environments` roster. The compile (`build_environments`), the K
/// assemblies and the joint macro-loop all run in the core;
/// `run_needle(design=..., environments=[...])` is the thin Python
/// wrapper that shapes this document.
///
/// A request with no `environments` compiles to ONE environment named
/// `"default"` through the ordinary flat door — same stack, same run, and
/// the reason the flat surface keeps its bitwise path without a second
/// code path to drift from.
///
/// `spec` must carry the same number of environments as the request
/// compiles to, or the core refuses naming both counts: a demand scored
/// against the wrong surroundings is exactly the silent-wrong-answer this
/// whole phase exists to prevent.
///
/// Returns the full report dict including the final `stack` (environment
/// 0's assembly, which IS the shared design object); assembly warnings
/// re-emit as Python warnings.
#[pyfunction]
#[pyo3(signature = (request_json, wavelengths, spec, pipeline_config=None, needle_config=None, lm=None, callback=None, *, angles_deg=None, angles_rad=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_design_environments(
    py: Python<'_>,
    request_json: &str,
    wavelengths: PyReadonlyArray1<'_, f64>,
    spec: &crate::synthesis_merit::PyMeritSpec,
    pipeline_config: Option<Py<PyPipelineConfig>>,
    needle_config: Option<Py<PyNeedleCycleConfig>>,
    lm: Option<Py<PyLmConfig>>,
    callback: Option<Py<PyAny>>,
    angles_deg: Option<PyReadonlyArray1<'_, f64>>,
    angles_rad: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<Py<PyDict>> {
    use navette::smatrix::synthesis::driver::run_environments as core_run;
    use navette::smatrix::synthesis::environments::build_environments;

    let req: DesignRequest = serde_json::from_str(request_json).map_err(|e| {
        PyValueError::new_err(format!("run_design_environments: invalid request: {e}"))
    })?;
    let w = wavelengths.as_slice()?.to_vec();
    let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
    let cfg = pipeline_config
        .map(|c| c.bind(py).borrow().inner.clone())
        .unwrap_or_default();
    let needle_cfg = needle_config
        .map(|c| c.bind(py).borrow().inner.clone())
        .unwrap_or_default();
    let lm_cfg = lm
        .map(|l| l.bind(py).borrow().inner.clone())
        .unwrap_or_default();

    let (envs, pool, build_warnings) =
        build_environments(&req, &w).map_err(PyValueError::new_err)?;
    crate::structure::emit_warnings(py, "run_design_environments", &build_warnings)?;

    let (res, stack, warnings) = py
        .detach({
            let spec_inner = spec.inner().clone();
            move || {
                core_run(
                    envs,
                    pool,
                    &w,
                    &a,
                    &spec_inner,
                    cfg,
                    needle_cfg,
                    lm_cfg,
                    |cycle, phase| match &callback {
                        None => Ok(()),
                        Some(cb) => Python::attach(|py| {
                            let d = phase_dict(py, phase).map_err(|e| e.to_string())?;
                            cb.call1(py, (cycle, d))
                                .map(|_| ())
                                .map_err(|e| format!("needle callback failed: {e}"))
                        }),
                    },
                )
            }
        })
        .map_err(PyValueError::new_err)?;
    crate::structure::emit_warnings(py, "run_design_environments", &warnings)?;
    result_to_dict(py, &res, PyDesignStack::from_inner(stack))
}

/// Shared run-result assembly (used by `PyNeedlePipeline.run` + `run_design`).
fn result_to_dict(
    py: Python<'_>,
    res: &navette::smatrix::synthesis::pipeline::PipelineResult,
    stack: PyDesignStack,
) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("termination", res.termination.name())?;
    d.set_item("final_mf", res.final_mf)?;
    d.set_item("final_layer_count", res.final_layer_count)?;
    d.set_item("final_coating_thickness_nm", res.final_coating_thickness_nm)?;
    d.set_item("stagnation_detail", res.stagnation_detail.clone())?;
    d.set_item("best_cycle", res.best_cycle)?;
    d.set_item("returned_cycle", res.returned_cycle)?;
    match &res.alternate {
        None => d.set_item("alternate", py.None())?,
        Some(alt) => {
            let a = PyDict::new(py);
            a.set_item("cycle", alt.cycle)?;
            a.set_item("final_mf", alt.final_mf)?;
            a.set_item("final_layer_count", alt.final_layer_count)?;
            a.set_item("final_coating_thickness_nm", alt.final_coating_thickness_nm)?;
            if let Some(rep) = &alt.final_clamp_report {
                a.set_item("clamp_report", clamp_report_dict(py, rep)?)?;
            }
            a.set_item(
                "stack",
                Py::new(py, PyDesignStack::from_inner(alt.stack.clone()))?,
            )?;
            d.set_item("alternate", a)?;
        }
    }
    let mut phases = Vec::with_capacity(res.phases.len());
    for p in &res.phases {
        phases.push(phase_dict(py, p)?.unbind());
    }
    d.set_item("phases", phases)?;
    // F0.2 (B4): the final sweep's report, only when it did something.
    if let Some(rep) = &res.final_clamp_report {
        d.set_item("clamp_report", clamp_report_dict(py, rep)?)?;
    }
    d.set_item("stack", Py::new(py, stack)?)?;
    Ok(d.unbind())
}

impl PyDesignStack {
    pub(crate) fn from_inner(inner: DesignStack) -> Self {
        PyDesignStack { inner }
    }
}

#[pymethods]
impl PyDesignStack {
    #[new]
    /// `films` excludes ambient/substrate (films only — the mutable part).
    ///
    /// An absorbing ambient is dropped with a warning here, as everywhere
    /// else on the Python surface (R3.4). This door reaches `with_films`
    /// rather than `from_design`, so it needs the gate applied explicitly —
    /// the rule itself is still the engine's single
    /// `optics_core::sanitize_incident_index`.
    fn new(
        py: Python<'_>,
        ambient: Py<PyLayerSpec>,
        substrate: Py<PyLayerSpec>,
        films: Vec<Py<PyLayerSpec>>,
    ) -> PyResult<Self> {
        let mut a = ambient.bind(py).borrow().inner.clone();
        let s = substrate.bind(py).borrow().inner.clone();
        let f: Vec<LayerSpec> = films
            .iter()
            .map(|l| l.bind(py).borrow().inner.clone())
            .collect();
        if let Some((fixed, msg)) = navette::smatrix::optics_core::sanitize_incident_index(&a.nk) {
            a.nk = fixed.into();
            crate::structure::emit_warnings(py, "DesignStack", &[msg])?;
        }
        DesignStack::with_films(a, s, f)
            .map(PyDesignStack::from_inner)
            .map_err(PyValueError::new_err)
    }

    /// Expanded construction from design layers (first-class model path).
    ///
    /// `films` are design `Layer`s (material names); `nk` maps film name →
    /// evaluated nk on `wavelengths`; `groups` maps material → policy.
    /// Groups, nk scaling, roughness and interface slices expand here, so
    /// the silent-drop limitation is gone; graded profiles homogenize
    /// with a Python warning per film (never silent, never refused).
    #[staticmethod]
    #[pyo3(signature = (ambient, substrate, films, nk, groups, wavelengths, background=None))]
    fn from_design(
        py: Python<'_>,
        ambient: Py<PyLayerSpec>,
        substrate: Py<PyLayerSpec>,
        films: Vec<crate::structure::PyLayer>,
        nk: HashMap<String, PyReadonlyArray1<Complex64>>,
        groups: HashMap<String, crate::structure::PyGroup>,
        wavelengths: PyReadonlyArray1<f64>,
        background: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let a = ambient.bind(py).borrow().inner.clone();
        let s = substrate.bind(py).borrow().inner.clone();
        let design: Vec<navette::structure::Layer> =
            films.iter().map(|l| l.inner_clone()).collect();
        let nk_map: HashMap<std::sync::Arc<str>, Vec<Complex64>> = nk
            .iter()
            .map(|(k, v)| {
                v.as_slice()
                    .map(|sl| (std::sync::Arc::from(k.as_str()), sl.to_vec()))
            })
            .collect::<Result<_, _>>()?;
        let gm: HashMap<String, navette::structure::Group> = groups
            .iter()
            .map(|(k, g)| (k.clone(), g.inner_clone()))
            .collect();
        let bg: std::collections::HashSet<String> =
            background.unwrap_or_default().into_iter().collect();
        let (mut stack, warnings) =
            DesignStack::from_design(a, s, &design, &nk_map, &gm, wavelengths.as_slice()?, &bg)
                .map_err(PyValueError::new_err)?;
        // W7: film names here are free, not material labels.
        stack.clear_labels();
        if !warnings.is_empty() {
            let mod_warn = py.import("warnings")?;
            for w in &warnings {
                mod_warn.call_method("warn", (w,), Some(&[("stacklevel", 3)].into_py_dict(py)?))?;
            }
        }
        Ok(PyDesignStack::from_inner(stack))
    }

    /// Rust-first assembly from a typed design request (JSON).
    ///
    /// `request_json` is a serialized `DesignRequest` (structure +
    /// material library + needle materials + flags); assembly — material
    /// evaluation, film/group construction, one `from_design` — runs
    /// entirely in the core. Returns `(stack, pool)`, the needle material
    /// pool as `LayerSpec`s; core warnings re-emit as Python warnings.
    #[staticmethod]
    #[pyo3(signature = (request_json, wavelengths))]
    fn design_from_config(
        py: Python<'_>,
        request_json: &str,
        wavelengths: PyReadonlyArray1<f64>,
    ) -> PyResult<(Py<PyDesignStack>, Vec<PyLayerSpec>)> {
        let req: DesignRequest = serde_json::from_str(request_json).map_err(|e| {
            PyValueError::new_err(format!("design_from_config: invalid request: {e}"))
        })?;
        let (stack, pool, warnings) =
            build_design(&req, wavelengths.as_slice()?).map_err(PyValueError::new_err)?;
        crate::structure::emit_warnings(py, "design_from_config", &warnings)?;
        let pool = pool.iter().cloned().map(PyLayerSpec::from_inner).collect();
        Ok((Py::new(py, PyDesignStack::from_inner(stack))?, pool))
    }

    /// Number of films (excludes ambient + substrate).
    fn film_count(&self) -> usize {
        self.inner.films().len()
    }

    /// Total film thickness (nm, excludes ambient + substrate), incoherent
    /// plates included.
    fn total_thickness(&self) -> f64 {
        self.inner.total_thickness_nm()
    }

    /// Coating thickness (nm): the coherent films only, which is what the
    /// thickness budget and the run report count. Equal to
    /// `total_thickness()` on a stack with no incoherent film.
    fn coating_thickness(&self) -> f64 {
        self.inner.coating_thickness_nm()
    }

    /// Films as a list of dicts (ambient/substrate excluded); round-trips
    /// through `LayerSpec(**{material, nk, thickness, ...})`.
    fn films(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.inner
            .films()
            .iter()
            .map(|l| layer_dict(py, l).map(|d| d.unbind()))
            .collect()
    }

    /// The gradient interlayers, one dict each: its name and rows
    /// (`rows`, `upper_row`, `lower_row`, the neighbours' materials), the
    /// emitted thicknesses (`width_nm`, `upper_nm`, `lower_nm`: what the
    /// solver sees) and the stored values they stand for (`stored_nm`,
    /// `stored_upper_nm`, `stored_lower_nm`: the interlayer and its
    /// neighbours as a design names them, before the cut).
    fn interlayers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyDict>>> {
        self.inner
            .interlayers()
            .into_iter()
            .map(|r| {
                let d = PyDict::new(py);
                d.set_item("name", r.name)?;
                d.set_item("rows", r.rows)?;
                d.set_item("upper_row", r.upper_row)?;
                d.set_item("lower_row", r.lower_row)?;
                d.set_item("upper_material", r.upper_material)?;
                d.set_item("lower_material", r.lower_material)?;
                d.set_item("width_nm", r.width_nm)?;
                d.set_item("upper_nm", r.upper_nm)?;
                d.set_item("lower_nm", r.lower_nm)?;
                d.set_item("stored_nm", r.stored_nm)?;
                d.set_item("stored_upper_nm", r.stored_upper_nm)?;
                d.set_item("stored_lower_nm", r.stored_lower_nm)?;
                Ok(d.unbind())
            })
            .collect()
    }

    /// Full stack incl. ambient/substrate (+ grid size).
    fn to_dict(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let d = PyDict::new(py);
        d.set_item("ambient", layer_dict(py, self.inner.ambient())?)?;
        d.set_item("substrate", layer_dict(py, self.inner.substrate())?)?;
        d.set_item("films", self.films(py)?)?;
        d.set_item("num_wavs", self.inner.num_wavs())?;
        Ok(d.unbind())
    }

    /// Set film thickness (films indexing; ambient/substrate excluded).
    fn set_thickness(&mut self, film_idx: usize, thickness: f64) -> PyResult<()> {
        self.inner
            .set_thickness(film_idx, thickness)
            .map_err(PyValueError::new_err)
    }

    /// Split film `film_idx` and insert `seed` (host portions keep flags).
    fn insert_needle_seed(
        &mut self,
        py: Python<'_>,
        film_idx: usize,
        depth_into_layer_nm: f64,
        seed: Py<PyLayerSpec>,
    ) -> PyResult<()> {
        let s = seed.bind(py).borrow().inner.clone();
        self.inner
            .insert_needle_seed(film_idx, depth_into_layer_nm, s)
            .map_err(PyValueError::new_err)
    }

    /// Insert `film` as a new layer on the span boundary above row `row`
    /// (`row == len(films)`: on the substrate); nothing is split.
    fn insert_film_at_boundary(
        &mut self,
        py: Python<'_>,
        row: usize,
        film: Py<PyLayerSpec>,
    ) -> PyResult<()> {
        let f = film.bind(py).borrow().inner.clone();
        self.inner
            .insert_film_at_boundary(row, f)
            .map_err(PyValueError::new_err)
    }

    /// Ratio of the roughness cap: each interface is solved with
    /// `min(sigma, d / ratio)` over the films touching it; 0 is off.
    #[getter]
    fn roughness_cap(&self) -> f64 {
        self.inner.roughness_cap()
    }

    #[setter]
    fn set_roughness_cap(&mut self, ratio: f64) -> PyResult<()> {
        self.inner
            .set_roughness_cap(ratio)
            .map_err(PyValueError::new_err)
    }

    /// Merge consecutive same-material films; returns merge count.
    fn merge_adjacent(&mut self) -> usize {
        self.inner.merge_adjacent()
    }

    /// Remove film `film_idx`; returns it as a `LayerSpec`.
    fn remove_film(&mut self, film_idx: usize) -> PyResult<PyLayerSpec> {
        self.inner
            .remove_film(film_idx)
            .map(wrap_layer)
            .map_err(PyValueError::new_err)
    }

    /// Enforce `[min_nm, max_nm]` (F0.2: span quantities - a sub-floor
    /// span goes whole, a multi-row span above the ceiling refuses);
    /// returns `(n_removed, n_capped)` = the report's `(rows_removed,
    /// spans_capped)`, preserving the historical tuple contract.
    fn clamp_all(&mut self, min_nm: f64, max_nm: f64) -> PyResult<(usize, usize)> {
        if !(min_nm >= 0.0) || !(max_nm > min_nm) {
            return Err(PyValueError::new_err("need 0 <= min_nm < max_nm"));
        }
        let rep = self
            .inner
            .clamp_all(min_nm, max_nm, false)
            .map_err(PyValueError::new_err)?;
        Ok((rep.rows_removed, rep.spans_capped))
    }

    fn __repr__(&self) -> String {
        format!(
            "DesignStack(films={}, total={:.2}nm)",
            self.inner.films().len(),
            self.inner.total_thickness_nm(),
        )
    }
}

fn wrap_layer(l: LayerSpec) -> PyLayerSpec {
    PyLayerSpec { inner: l }
}

// ---------------------------------------------------------------------------
// Configs
// ---------------------------------------------------------------------------

/// Names ``LmConfig(backend=...)`` accepts in *this* build.
///
/// The optional backends are cargo features, so what a wheel can run is a
/// property of how it was built. Ask rather than guess: naming a backend this
/// build lacks raises ``ValueError`` with the rebuild command.
#[pyfunction]
pub fn available_lsq_backends() -> Vec<&'static str> {
    navette::lsq::backends::available_backends()
}

#[pyclass(name = "LmConfig", from_py_object)]
/// Bounded Levenberg-Marquardt knobs (see `LmConfig` in the core).
///
/// ``damping`` selects how the damping parameter moves between trial steps:
///
/// * ``"gain_ratio"`` (default) -- Nielsen/MINPACK, lambda scaled by how well
///   the linear model predicted the reduction the step actually delivered;
/// * ``"fixed"`` -- the x``lambda_up`` / /``lambda_down`` ladder used before
///   0.6.7, kept so the two can be compared on the same problem.
///
/// ``lambda_up`` still governs both modes' error ladder (a failed step solve
/// or a failed residual evaluation); ``lambda_down`` applies to ``"fixed"``.
///
/// ``backend`` selects the solver itself:
///
/// * ``"builtin"`` (default) -- this crate's bounded LM. A thickness may end
///   up exactly on a bound, which is how the synthesis loop learns a film
///   wants removing.
/// * ``"minpack_lm"`` -- the ``levenberg-marquardt`` crate (MINPACK
///   ``lmdif``-derived), available only if the wheel was built with the
///   ``opt-minpack-lm`` cargo feature. Unbounded, so it runs on an interior
///   reparametrization and its optima are *strictly inside* the box. A
///   reference to compare against, not a replacement.
/// * ``"trf"`` -- trust-region reflective (Branch-Coleman-Li), the reference
///   method for *bounded* least squares and the one this module's docs have
///   been naming since the rewrite. Hand-rolled, so always available. Bounds
///   enter the subproblem instead of clipping its answer, which is where the
///   built-in's veto+clamp is weakest; it is the same algorithm as
///   ``scipy.optimize.least_squares(method="trf")`` and is checked against
///   it. Its iterates stay *strictly* interior, so a thickness lands one ULP
///   off a bound rather than on it -- the removal sweep compares against
///   ``clamp_min``, so a film still gets removed, but ``x == 0.0`` will not
///   hold. ``lambda_*`` and ``damping`` do nothing on this backend.
/// * ``"argmin_gauss_newton"`` -- argmin's textbook Gauss-Newton, behind the
///   ``opt-argmin`` cargo feature. Unbounded. Present as a *baseline*: it
///   takes the full ``(JᵀJ)⁻¹Jᵀr`` step with no damping, so it raises
///   ``ValueError`` the moment ``JᵀJ`` is singular -- which a layer with no
///   effect on the merit, or a thickness pressed against a bound, is enough
///   to cause. Do not reach for it on a real refold.
/// * ``"argmin_trust_region"`` -- argmin's general-purpose trust region
///   (Steihaug subproblem) driven on the Gauss-Newton model, behind
///   ``opt-argmin``. Unbounded. It has **no convergence test of its own**, so
///   it always runs the full ``max_iterations`` and always reports
///   ``MaxIterations``; budget accordingly and read the cost, not the
///   termination reason.
///
/// * ``"basin_lm_qr"`` -- Basin's pivoted-QR LM, behind ``opt-basin``.
///   Unbounded, on the same interior reparametrization as MINPACK, so from a
///   far start it can end saturated at a bound (reported as
///   ``"StuckAtBound"``, below). ``lambda_init`` is Basin's initial relative
///   damping; ``damping``, ``lambda_up`` and ``lambda_down`` do not apply.
/// * ``"basin_trf"`` -- Basin's full trust-region reflective solver, behind
///   ``opt-basin``. Native bounds, like ``"trf"``; damping settings and
///   ``gtol_scale_invariant`` do not apply.
///
///   Both Basin backends check ``max_evals`` only between iterations, so a
///   run can overshoot it by one iteration. Tolerance mappings:
///   ``docs/basin-backends.md``.
///
/// The report's ``termination`` is one of:
///
/// * converged -- ``"Gradient"``, ``"Step"``, ``"Cost"``, ``"Converged"``
///   (the backend did not say which test passed), ``"NoFreeParameters"``
///   (every thickness fixed by ``lb == ub``);
/// * budget -- ``"MaxIterations"``, ``"MaxEvaluations"``;
/// * no progress -- ``"Stalled"`` (no acceptable step; the result is still
///   the best point found), ``"StuckAtBound"`` (an unbounded backend
///   saturated at a bound that moving back inside would improve: a false
///   convergence of the reparametrization, caught by one probe per
///   saturated thickness). Restart from inside, or use ``"trf"``.
///
/// Costs are always sum(r**2).
///
/// Naming a backend the wheel was not built with raises ``ValueError`` with
/// the rebuild command -- never a silent fall back to a different solver.
#[derive(Clone)]
pub struct PyLmConfig {
    inner: LmConfig,
}

#[pymethods]
impl PyLmConfig {
    #[new]
    #[pyo3(signature = (max_iterations=200, max_evals=100_000, ftol=1e-12, xtol=1e-12,
                        gtol=1e-10, lambda_init=1e-3, lambda_up=5.0, lambda_down=3.0,
                        damping="gain_ratio", gtol_scale_invariant=true,
                        jacobian="analytic", backend="builtin"))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_iterations: usize,
        max_evals: usize,
        ftol: f64,
        xtol: f64,
        gtol: f64,
        lambda_init: f64,
        lambda_up: f64,
        lambda_down: f64,
        damping: &str,
        gtol_scale_invariant: bool,
        jacobian: &str,
        backend: &str,
    ) -> PyResult<Self> {
        for (name, v) in [
            ("ftol", ftol),
            ("xtol", xtol),
            ("gtol", gtol),
            ("lambda_init", lambda_init),
            ("lambda_up", lambda_up),
            ("lambda_down", lambda_down),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite and > 0"
                )));
            }
        }
        if max_iterations == 0 || max_evals == 0 {
            return Err(PyValueError::new_err(
                "max_iterations/max_evals must be > 0",
            ));
        }
        let damping = match damping {
            "gain_ratio" => LmDamping::GainRatio,
            "fixed" => LmDamping::Fixed,
            other => {
                return Err(PyValueError::new_err(format!(
                    "damping must be 'gain_ratio' or 'fixed', got {other:?}"
                )))
            }
        };
        let jacobian = match jacobian {
            "analytic" => JacobianMode::Analytic,
            "fd" => JacobianMode::Fd,
            other => {
                return Err(PyValueError::new_err(format!(
                    "jacobian must be 'analytic' or 'fd', got {other:?}"
                )))
            }
        };
        let name = backend;
        let backend = LsqBackend::parse(name).map_err(PyValueError::new_err)?;
        if !backend.is_available() {
            return Err(PyValueError::new_err(format!(
                concat!(
                    "backend {:?} is not available in this build — the wheel ",
                    "was compiled without its cargo feature; rebuild with ",
                    "`maturin develop --release --features {}`"
                ),
                name,
                backend.feature().unwrap_or("")
            )));
        }
        Ok(PyLmConfig {
            inner: LmConfig {
                max_iterations,
                max_evals,
                ftol,
                xtol,
                gtol,
                lambda_init,
                lambda_up,
                lambda_down,
                damping,
                gtol_scale_invariant,
                jacobian,
                backend,
            },
        })
    }

    fn __repr__(&self) -> String {
        format!(
            concat!(
                "LmConfig(max_iterations={}, ftol={:.1e}, damping={:?}, ",
                "jacobian={:?}, backend={:?})"
            ),
            self.inner.max_iterations,
            self.inner.ftol,
            self.inner.damping,
            self.inner.jacobian,
            self.inner.backend.as_str()
        )
    }
}

#[pyclass(name = "PipelineConfig", from_py_object)]
/// Loop-control parameters (see `PipelineConfig` in the core; validated on
/// pipeline construction — `cleanup_min_nm=None` falls back to `clamp_min_nm`).
///
/// `inflate_rollback=True` discards an inflate step whose post-reoptimization
/// merit exceeds the pre-inflate baseline (`mf_after_cleanup` or
/// `mf_after_needle` when cleanup is off), so the next cycle starts from
/// the pre-inflate stack.
///
/// `keep_best=True` (default) returns the design of the cycle with the
/// lowest `mf_end`; `keep_best=False` returns the last cycle's design. The
/// search is the same either way; `best_cycle` is reported in both, and
/// `returned_cycle` says which cycle's design came back.
///
/// `return_both=True` also returns the other design, fully polished, under
/// the result's `alternate` key (`None` when the best cycle is the last).
#[derive(Clone)]
pub struct PyPipelineConfig {
    inner: PipelineConfig,
}

#[pymethods]
impl PyPipelineConfig {
    #[new]
    #[pyo3(signature = (max_film_layers=40, max_total_thickness_nm=5000.0, max_macro_cycles=50,
                        merit_target=0.0, clamp_min_nm=2.0, clamp_max_nm=1000.0,
                        needles_per_cycle=3, enable_cleanup=true, cleanup_min_nm=None,
                        cleanup_max_removals=None, enable_inflate=false, inflate_addon_qwot=2.0,
                        inflate_reference_wl=550.0, inflate_max_layers=None,
                        stagnation_window=5, stagnation_gradient_tol=1e-4,
                        stagnation_oscillation_ratio=0.75, stagnation_divergence_count=3,
                        thin_layer_policy="remove", inflate_rollback=false, keep_best=true,
                        return_both=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_film_layers: usize,
        max_total_thickness_nm: f64,
        max_macro_cycles: usize,
        merit_target: f64,
        clamp_min_nm: f64,
        clamp_max_nm: f64,
        needles_per_cycle: usize,
        enable_cleanup: bool,
        cleanup_min_nm: Option<f64>,
        cleanup_max_removals: Option<usize>,
        enable_inflate: bool,
        inflate_addon_qwot: f64,
        inflate_reference_wl: f64,
        inflate_max_layers: Option<usize>,
        stagnation_window: usize,
        stagnation_gradient_tol: f64,
        stagnation_oscillation_ratio: f64,
        stagnation_divergence_count: usize,
        thin_layer_policy: &str,
        inflate_rollback: bool,
        keep_best: bool,
        return_both: bool,
    ) -> PyResult<Self> {
        let policy = navette::smatrix::synthesis::config::ThinLayerPolicy::parse(thin_layer_policy)
            .map_err(PyValueError::new_err)?;
        Ok(PyPipelineConfig {
            inner: PipelineConfig {
                thin_layer_policy: policy,
                max_film_layers,
                max_total_thickness_nm,
                max_macro_cycles,
                merit_target,
                clamp_min_nm,
                clamp_max_nm,
                needles_per_cycle,
                enable_cleanup,
                cleanup_min_nm,
                cleanup_max_removals,
                enable_inflate,
                inflate_addon_qwot,
                inflate_reference_wl,
                inflate_max_layers,
                inflate_rollback,
                keep_best,
                return_both,
                stagnation_window,
                stagnation_gradient_tol,
                stagnation_oscillation_ratio,
                stagnation_divergence_count,
            },
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "PipelineConfig(cycles={}, needles_per_cycle={}, cleanup={}, inflate={}, rollback={}, keep_best={}, return_both={}, policy={:?})",
            self.inner.max_macro_cycles,
            self.inner.needles_per_cycle,
            self.inner.enable_cleanup,
            self.inner.enable_inflate,
            self.inner.inflate_rollback,
            self.inner.keep_best,
            self.inner.return_both,
            self.inner.thin_layer_policy,
        )
    }
}

#[pyclass(name = "NeedleCycleConfig", from_py_object)]
/// Inner insertion-loop knobs (see `NeedleCycleConfig` in the core).
/// NOTE: the pipeline overwrites `max_needles` with
/// `PipelineConfig.needles_per_cycle` every macro-cycle — it only takes
/// effect for direct (non-pipeline) cycle use.
#[derive(Clone)]
pub struct PyNeedleCycleConfig {
    inner: NeedleCycleConfig,
}

#[pymethods]
impl PyNeedleCycleConfig {
    #[new]
    #[pyo3(signature = (max_needles=10, convergence_threshold=1e-4,
                        needle_seed_thickness_nm=5.0, scan_step_nm=2.0,
                        refold_per_cycle=true, record_timing=false,
                        boundary_needles=false))]
    fn new(
        max_needles: usize,
        convergence_threshold: f64,
        needle_seed_thickness_nm: f64,
        scan_step_nm: f64,
        refold_per_cycle: bool,
        record_timing: bool,
        boundary_needles: bool,
    ) -> PyResult<Self> {
        if scan_step_nm <= 0.0 || !scan_step_nm.is_finite() {
            return Err(PyValueError::new_err("scan_step_nm must be finite and > 0"));
        }
        if needle_seed_thickness_nm <= 0.0 || !needle_seed_thickness_nm.is_finite() {
            return Err(PyValueError::new_err(
                "needle_seed_thickness_nm must be finite and > 0",
            ));
        }
        Ok(PyNeedleCycleConfig {
            inner: NeedleCycleConfig {
                max_needles,
                convergence_threshold,
                needle_seed_thickness_nm,
                scan_step_nm,
                refold_per_cycle,
                record_timing,
                boundary_needles,
            },
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "NeedleCycleConfig(max_needles={}, seed={}nm, step={}nm, refold={}, timing={}, \
             boundary={})",
            self.inner.max_needles,
            self.inner.needle_seed_thickness_nm,
            self.inner.scan_step_nm,
            self.inner.refold_per_cycle,
            self.inner.record_timing,
            self.inner.boundary_needles,
        )
    }
}

// ---------------------------------------------------------------------------
// Solver context (real DesignContext)
// ---------------------------------------------------------------------------

#[pyclass(name = "SmatrixContext")]
/// Solver + merit context: the pipeline's numeric machinery (see
/// `SmatrixContext` in the core). Usable standalone — `simulate` /
/// `evaluate_merit` / `refine_thicknesses` on any `DesignStack`.
pub struct PySmatrixContext {
    inner: SmatrixContext,
}

#[pymethods]
impl PySmatrixContext {
    #[new]
    #[pyo3(signature = (spec, wavelengths, clamp_min=2.0, clamp_max=1000.0,
                        lm=None, thin_layer_policy="remove", *, angles_deg=None, angles_rad=None))]
    /// The grid is `angles_deg=` or `angles_rad=` (exactly one).
    /// `thin_layer_policy`: 'remove' (default), 'clamp_up_final' or
    /// 'clamp_up_always' (F0.3; the last one moves the LM lower bound).
    fn new(
        spec: &PyMeritSpec,
        wavelengths: PyReadonlyArray1<'_, f64>,
        clamp_min: f64,
        clamp_max: f64,
        lm: Option<Py<PyLmConfig>>,
        thin_layer_policy: &str,
        angles_deg: Option<PyReadonlyArray1<'_, f64>>,
        angles_rad: Option<PyReadonlyArray1<'_, f64>>,
        py: Python<'_>,
    ) -> PyResult<Self> {
        let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
        let w = wavelengths.as_slice()?;
        if a.is_empty() || w.is_empty() {
            return Err(PyValueError::new_err(
                "angles/wavelengths must be non-empty",
            ));
        }
        if !(clamp_min >= 0.0) || !(clamp_max > clamp_min) {
            return Err(PyValueError::new_err("need 0 <= clamp_min < clamp_max"));
        }
        SmatrixContext::check_spec(spec.inner()).map_err(PyValueError::new_err)?;
        Ok(PySmatrixContext {
            inner: SmatrixContext {
                wavls: w.to_vec(),
                sin_theta: navette::smatrix::angle::sines(&a),
                spec: spec.inner().clone(),
                clamp_min_nm: clamp_min,
                clamp_max_nm: clamp_max,
                lm: lm
                    .map(|l| l.bind(py).borrow().inner.clone())
                    .unwrap_or_default(),
                clamp_accumulator: ClampReport::default(),
                envs: None,
                thin_layer_policy: navette::smatrix::synthesis::config::ThinLayerPolicy::parse(
                    thin_layer_policy,
                )
                .map_err(PyValueError::new_err)?,
            },
        })
    }

    /// Simulate the stack on the fixed grid (see `SimCurves`).
    fn simulate(&self, py: Python<'_>, stack: &PyDesignStack) -> PyResult<Py<PySimCurves>> {
        let sim = py
            .detach({
                let inner = &self.inner;
                let st = &stack.inner;
                move || inner.simulate(st)
            })
            .map_err(PyValueError::new_err)?;
        Py::new(py, PySimCurves::wrap(sim))
    }

    /// Merit of the stack (missing-curve penalty 1e6).
    fn evaluate_merit(&self, py: Python<'_>, stack: &PyDesignStack) -> PyResult<f64> {
        py.detach({
            let inner = &self.inner;
            let st = &stack.inner;
            move || inner.evaluate_merit(st)
        })
        .map_err(PyValueError::new_err)
    }

    /// Bounded LM over optimize-flagged films, in place; sub-min films
    /// removed, above-max capped. Returns the post-optimization merit.
    fn refine_thicknesses(&mut self, py: Python<'_>, stack: &mut PyDesignStack) -> PyResult<f64> {
        py.detach({
            let inner = &mut self.inner;
            let st = &mut stack.inner;
            move || inner.refine_thicknesses(st)
        })
        .map_err(PyValueError::new_err)
    }

    /// `refine_thicknesses`, plus the solver's own account of the run.
    ///
    /// Returns `(merit, report)`. `report` is `None` when the stack had no
    /// optimize-flagged films (nothing was solved). Otherwise a dict:
    /// `iterations`, `evals` (residual evaluations, Jacobian probes
    /// included), `cost` (Σr² at the optimum), `termination`, `gain_ratio`
    /// (ρ of the last accepted step, NaN if none was), and
    /// `analytic_jacobians` — how many of the run's Jacobians came from the
    /// analytic chain rather than central differences. Zero means the run was
    /// differenced throughout, whether by configuration (`jacobian="fd"`) or
    /// because the spec has rows the analytic chain cannot express.
    fn refine_thicknesses_report(
        &mut self,
        py: Python<'_>,
        stack: &mut PyDesignStack,
    ) -> PyResult<(f64, Option<Py<PyDict>>)> {
        let (mf, rep) = py
            .detach({
                let inner = &mut self.inner;
                let st = &mut stack.inner;
                move || inner.refine_thicknesses_report(st)
            })
            .map_err(PyValueError::new_err)?;
        let Some(r) = rep else {
            return Ok((mf, None));
        };
        let d = PyDict::new(py);
        d.set_item("iterations", r.iterations)?;
        d.set_item("evals", r.evals)?;
        d.set_item("cost", r.cost)?;
        d.set_item("termination", format!("{:?}", r.termination))?;
        d.set_item("gain_ratio", r.gain_ratio)?;
        d.set_item("analytic_jacobians", r.analytic_jacobians)?;
        d.set_item("backend", r.backend.as_str())?;
        Ok((mf, Some(d.unbind())))
    }
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

fn insertion_dict(py: Python<'_>, ins: &Insertion) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("film_idx", ins.film_idx)?;
    d.set_item("depth_into_layer_nm", ins.depth_into_layer_nm)?;
    d.set_item("material", ins.material.as_ref())?;
    d.set_item("boundary", ins.boundary)?;
    d.set_item("seed_nm", ins.seed_nm)?;
    Ok(d.unbind())
}

fn clamp_report_dict<'a>(py: Python<'a>, rep: &'a ClampReport) -> PyResult<Bound<'a, PyDict>> {
    let d = PyDict::new(py);
    let spans: Vec<&str> = rep.spans_removed.iter().map(|s| s.as_str()).collect();
    d.set_item("spans_removed", spans)?;
    d.set_item("spans_capped", rep.spans_capped)?;
    d.set_item("rows_removed", rep.rows_removed)?;
    let held: Vec<&str> = rep.edges_held.iter().map(|s| s.as_str()).collect();
    d.set_item("edges_held", held)?;
    Ok(d)
}

fn phase_dict<'a>(py: Python<'a>, phase: &'a PipelinePhaseResult) -> PyResult<Bound<'a, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("macro_cycle", phase.macro_cycle)?;
    d.set_item("mf_after_needle", phase.mf_after_needle)?;
    d.set_item("mf_after_cleanup", phase.mf_after_cleanup)?;
    d.set_item("mf_after_inflate", phase.mf_after_inflate)?;
    d.set_item("inflate_rolled_back", phase.inflate_rolled_back)?;
    d.set_item("mf_end", phase.mf_end)?;
    d.set_item("layer_count", phase.layer_count)?;
    d.set_item("coating_thickness_nm", phase.coating_thickness_nm)?;
    let mut cycles = Vec::with_capacity(phase.needle_results.len());
    for r in &phase.needle_results {
        let rd = PyDict::new(py);
        rd.set_item("cycle", r.cycle)?;
        rd.set_item("merit_before", r.merit_before)?;
        rd.set_item("merit_after", r.merit_after)?;
        rd.set_item("best_p", r.best_p)?;
        rd.set_item("predicted_improvement", r.predicted_improvement)?;
        rd.set_item("layer_count", r.layer_count)?;
        match &r.insertion {
            Some(ins) => rd.set_item("insertion", insertion_dict(py, ins)?)?,
            None => rd.set_item("insertion", py.None())?,
        }
        // Only a `record_timing` run has the key: an untimed record is
        // exactly what it was before the timers existed.
        if let Some(t) = &r.timing {
            let td = PyDict::new(py);
            td.set_item("refold", t.refold_s)?;
            td.set_item("scan", t.scan_s)?;
            td.set_item("merit", t.merit_s)?;
            td.set_item("lm", t.lm_s)?;
            td.set_item("initial_lm", t.initial_lm_s)?;
            rd.set_item("timing", td)?;
        }
        cycles.push(rd.unbind());
    }
    d.set_item("needle_results", cycles)?;
    match &phase.cleanup_result {
        Some(c) => {
            let cd = PyDict::new(py);
            cd.set_item("merit_before", c.merit_before)?;
            cd.set_item("merit_after", c.merit_after)?;
            cd.set_item("layers_before", c.layers_before)?;
            cd.set_item("layers_after", c.layers_after)?;
            cd.set_item("layers_removed_thin", c.layers_removed_thin)?;
            cd.set_item("layers_merged", c.layers_merged)?;
            d.set_item("cleanup", cd)?;
        }
        None => d.set_item("cleanup", py.None())?,
    }
    match &phase.inflate_result {
        Some(r) => {
            let id = PyDict::new(py);
            id.set_item("merit_before", r.merit_before)?;
            id.set_item("merit_after", r.merit_after)?;
            id.set_item("coating_thickness_before", r.coating_thickness_before)?;
            id.set_item("coating_thickness_after", r.coating_thickness_after)?;
            id.set_item("layer_count", r.layer_count)?;
            id.set_item("addon_qwot", r.addon_qwot)?;
            id.set_item("reference_wavelength", r.reference_wavelength)?;
            d.set_item("inflate", id)?;
        }
        None => d.set_item("inflate", py.None())?,
    }
    // F0.2 (B4): the clamp report is present only when something was
    // removed or capped - a no-span run's phase dict is byte-identical.
    if let Some(rep) = &phase.clamp_report {
        d.set_item("clamp_report", clamp_report_dict(py, rep)?)?;
    }
    Ok(d)
}

#[pyclass(name = "NeedlePipeline")]
/// Continuous iterative needle synthesis (see `NeedlePipeline` in the
/// core). Construct from a `DesignStack` + `MeritSpec` + grid; the needle
/// demands fold internally (`SpectralInputs::from_spec`, conservative
/// form — all quantities: R/T/A, back siblings, per-channel phase).
/// `materials` is the needle material pool as `LayerSpec`s (label = its
/// `material`, nk on the grid; thickness/flags ignored — each needle is
/// built fresh). `None` takes the stack's layers' own materials.
/// `insert_rules` ({host label: [needle labels]}), `outer` and `inner`
/// (allowed edge materials) are the `NeedleRules`, in pool labels; the
/// stack's current edges must comply, or `seed_edges` (nm) seeds them.
pub struct PyNeedlePipeline {
    inner: NeedlePipeline,
    spec: navette::smatrix::synthesis::merit::MeritSpec,
    sin_theta: Vec<f64>,
    wavls: Vec<f64>,
    clamp_min: f64,
    clamp_max: f64,
    lm: LmConfig,
}

#[pymethods]
impl PyNeedlePipeline {
    #[new]
    #[pyo3(signature = (stack, spec, wavelengths, materials=None,
                        pipeline_config=None, needle_config=None, lm=None,
                        insert_rules=None, outer=None, inner=None, seed_edges=None,
                        *, angles_deg=None, angles_rad=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        stack: &PyDesignStack,
        spec: &PyMeritSpec,
        wavelengths: PyReadonlyArray1<'_, f64>,
        materials: Option<Vec<Py<PyLayerSpec>>>,
        pipeline_config: Option<Py<PyPipelineConfig>>,
        needle_config: Option<Py<PyNeedleCycleConfig>>,
        lm: Option<Py<PyLmConfig>>,
        insert_rules: Option<InsertRules>,
        outer: Option<Vec<String>>,
        inner: Option<Vec<String>>,
        seed_edges: Option<f64>,
        angles_deg: Option<PyReadonlyArray1<'_, f64>>,
        angles_rad: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Self> {
        let a = crate::angles::pick_grid("angles", angles_deg, angles_rad)?;
        let w = wavelengths.as_slice()?;
        if a.is_empty() || w.is_empty() {
            return Err(PyValueError::new_err(
                "angles/wavelengths must be non-empty",
            ));
        }
        let nw = w.len();
        if stack.inner.num_wavs() != nw {
            return Err(PyValueError::new_err(format!(
                "stack grid {} != {} wavelengths",
                stack.inner.num_wavs(),
                nw
            )));
        }
        let cfg = pipeline_config
            .map(|c| c.bind(py).borrow().inner.clone())
            .unwrap_or_default();
        let needle_cfg = needle_config
            .map(|c| c.bind(py).borrow().inner.clone())
            .unwrap_or_default();
        let lm_cfg = lm
            .map(|l| l.bind(py).borrow().inner.clone())
            .unwrap_or_default();
        let pool = match materials {
            None => pool_from_layers(&stack.inner, |_| true).map_err(PyValueError::new_err)?,
            Some(ms) => {
                let mut entries = Vec::with_capacity(ms.len());
                for m in &ms {
                    let t = m.bind(py).borrow().inner.clone();
                    if t.nk.len() != nw {
                        return Err(PyValueError::new_err(format!(
                            "needle material '{}': nk length {} != {} wavelengths",
                            t.material,
                            t.nk.len(),
                            nw
                        )));
                    }
                    entries.push(pool_entry(&t.material, t.nk));
                }
                label_pool(entries).map_err(PyValueError::new_err)?
            }
        };
        let mut design = stack.inner.clone();
        let pool = NeedleRules {
            insert: insert_rules,
            outer,
            inner,
            seed_edges,
        }
        .apply(&mut design, pool)
        .map_err(PyValueError::new_err)?;
        SmatrixContext::check_spec(spec.inner()).map_err(PyValueError::new_err)?;
        let spectral =
            SpectralInputs::from_spec(spec.inner(), &a, w).map_err(PyValueError::new_err)?;
        let spectral_sines = spectral.sin_theta.clone();
        let inner = NeedlePipeline::new(
            design,
            spectral,
            cfg.clone().validated().map_err(PyValueError::new_err)?,
            needle_cfg,
            pool,
        )
        .map_err(PyValueError::new_err)?;
        Ok(PyNeedlePipeline {
            inner,
            spec: spec.inner().clone(),
            sin_theta: spectral_sines,
            wavls: w.to_vec(),
            clamp_min: cfg.clamp_min_nm,
            clamp_max: cfg.clamp_max_nm,
            lm: lm_cfg,
        })
    }

    /// Execute the macro-loop. `callback(macro_cycle, phase_dict)` runs
    /// after each cycle; raising inside it aborts as `USER_ABORT`.
    /// Returns a dict: `termination`, `final_mf`, `final_layer_count`,
    /// `final_coating_thickness_nm`, `stagnation_detail`, `best_cycle`,
    /// `returned_cycle`, `alternate` (the other polished design under
    /// `return_both`, else `None`), `phases`, and the final `stack`
    /// (`DesignStack`).
    #[pyo3(signature = (callback=None))]
    fn run(&mut self, py: Python<'_>, callback: Option<Py<PyAny>>) -> PyResult<Py<PyDict>> {
        let mut ctx = SmatrixContext {
            wavls: self.wavls.clone(),
            sin_theta: self.sin_theta.clone(),
            spec: self.spec.clone(),
            clamp_min_nm: self.clamp_min,
            clamp_max_nm: self.clamp_max,
            lm: self.lm.clone(),
            clamp_accumulator: ClampReport::default(),
            envs: None,
            thin_layer_policy: navette::smatrix::synthesis::config::ThinLayerPolicy::Remove,
        };
        let res = py
            .detach({
                let inner = &mut self.inner;
                move || {
                    inner.run(&mut ctx, |cycle, phase, _det| match &callback {
                        None => Ok(()),
                        Some(cb) => Python::attach(|py| {
                            let d = phase_dict(py, phase).map_err(|e| e.to_string())?;
                            cb.call1(py, (cycle, d))
                                .map(|_| ())
                                .map_err(|e| format!("needle callback failed: {e}"))
                        }),
                    })
                }
            })
            .map_err(PyValueError::new_err)?;
        result_to_dict(
            py,
            &res,
            PyDesignStack::from_inner(self.inner.stack.clone()),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "NeedlePipeline({})",
            PyDesignStack::from_inner(self.inner.stack.clone()).__repr__()
        )
    }
}
