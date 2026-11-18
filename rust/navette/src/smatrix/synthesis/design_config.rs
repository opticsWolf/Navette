// SPDX-License-Identifier: LGPL-3.0-or-later
//! synthesis::design_config — typed config → native `(DesignStack, MaterialPool)`.
//!
//! Rust-first assembly for synthesis designs: a [`DesignRequest`] (the
//! JSON mirror of the Python pydantic configs) evaluates materials on
//! the grid, builds authoring films + groups, and calls
//! [`DesignStack::from_design`] exactly once. Python's
//! `pipeline_from_config` is a thin wrapper (validate → dump JSON →
//! call [`build_design`]); Rust consumers run standalone with no Python.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use num_complex::Complex64;
use serde::Deserialize;
use serde_json::Value;

use super::cycle::{
    InsertRules, MaterialPool, NeedleRules, label_pool_with_bounds, pool_entry, pool_from_layers,
};
use super::structure::{DesignStack, LayerSpec, ThicknessBounds};
use crate::structure::{
    ErrorParams, ErrorType, Group, Layer, LayerType, MaterialSpec, RoughnessType,
};

// ---------------------------------------------------------------------------
// Request schema (JSON mirror of the pydantic configs)
// ---------------------------------------------------------------------------

pub(crate) fn d_true() -> bool {
    true
}
pub(crate) fn d_inh_delta() -> f64 {
    0.1
}
fn d_one() -> f64 {
    1.0
}
pub(crate) fn d_layer_type() -> i32 {
    1
}
fn d_air() -> String {
    "air".to_string()
}
fn d_sub() -> String {
    "sub".to_string()
}

/// `{wavelengths: [...], values: [...]}` table grid.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TabData {
    #[serde(default)]
    pub wavelengths: Vec<f64>,
    #[serde(default)]
    pub values: Vec<f64>,
}

/// One material library entry.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialDef {
    pub name: String,
    pub code: Option<String>,
    pub model: String,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    #[serde(default)]
    pub n_data: Option<TabData>,
    #[serde(default)]
    pub k_data: Option<TabData>,
    /// A4: the material's closed thickness interval. Absent keeps the
    /// historical global clamp fallback.
    #[serde(default)]
    pub thickness_bounds: Option<ThicknessBounds>,
}

/// One stack row: film (`layer_type` 1), ambient (0), substrate (2).
///
/// N9 (F1.5): `deny_unknown_fields` is deliberate here, and it is the
/// OPPOSITE of the state path's contract. A config document names its
/// schema at the door and is re-validated on every load, so an unknown
/// key is a typo, not a forward-compat hazard - refuse it. A state
/// file, by contrast, is written once and read years later, so ITS
/// readers ignore unknown keys and gate by version range instead. A v2
/// request (with `gradient`) meeting a v1 binary refuses loudly on
/// this struct - no range gate is needed on this path and none should
/// be added.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct LayerRow {
    pub material_code: String,
    pub thickness_nm: f64,
    #[serde(default = "d_true")]
    pub coherent: bool,
    #[serde(default)]
    pub roughness_nm: f64,
    #[serde(default)]
    pub rough_type: i32,
    #[serde(default)]
    pub inhomogen: bool,
    #[serde(default = "d_inh_delta")]
    pub inh_delta: f64,
    #[serde(default)]
    pub interface: bool,
    #[serde(default)]
    pub interface_thickness_nm: f64,
    #[serde(default = "d_true")]
    pub optimize: bool,
    #[serde(default = "d_true")]
    pub needle: bool,
    #[serde(default = "d_layer_type")]
    pub layer_type: i32,
    /// Mixture-gradient profile (F1.5). The row carries the SPEC -
    /// named endpoints, kernel, mode - and both native paths resolve
    /// the endpoint spectra themselves (the config path through the
    /// provider at expansion, the design path through the library's
    /// nk table). The `nk_b`-carrying `GradientJson` shape stays the
    /// PYTHON film-dict door's transport (A5), where no library exists;
    /// a config document holding evaluated spectra would freeze a
    /// library snapshot into a hand-edited file.
    #[serde(default)]
    pub gradient: Option<crate::structure::gradient::GradientSpec>,
}

/// One fabrication-error channel (mirrors the Python `ErrorParams` model).
///
/// Deliberately **not** `Deserialize`: a document reaches this type only
/// through [`ErrorParamsPatch`], which resolves the fields it did not name
/// against that channel's own engine defaults. Deriving `Deserialize` here
/// again would reintroduce the per-field defaults that caused the 0.7.23
/// defect -- one shared fallback standing in for six channels.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ErrorParamsCfg {
    pub abs_mean_delta_g: f64,
    pub abs_std_dev: f64,
    pub rel_mean_delta_g: f64,
    pub rel_std_dev: f64,
    pub abs_mean_delta_h: f64,
    pub abs_variance: f64,
    pub rel_mean_delta_h: f64,
    pub rel_variance: f64,
}

/// Only the fields a document actually named.
///
/// Every field is `Option`, so "absent" is distinguishable from "set to the
/// default", and [`Self::onto`] fills the absent ones from the *channel's*
/// base rather than from one value shared by all six. The container-level
/// `d_ep_*` defaults handle the key being omitted entirely; this handles the
/// key being present and incomplete, which they could not.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ErrorParamsPatch {
    abs_mean_delta_g: Option<f64>,
    abs_std_dev: Option<f64>,
    rel_mean_delta_g: Option<f64>,
    rel_std_dev: Option<f64>,
    abs_mean_delta_h: Option<f64>,
    abs_variance: Option<f64>,
    rel_mean_delta_h: Option<f64>,
    rel_variance: Option<f64>,
}

impl ErrorParamsPatch {
    fn onto(self, base: &ErrorParams) -> ErrorParamsCfg {
        ErrorParamsCfg {
            abs_mean_delta_g: self.abs_mean_delta_g.unwrap_or(base.abs_mean_delta_g),
            abs_std_dev: self.abs_std_dev.unwrap_or(base.abs_std_dev),
            rel_mean_delta_g: self.rel_mean_delta_g.unwrap_or(base.rel_mean_delta_g),
            rel_std_dev: self.rel_std_dev.unwrap_or(base.rel_std_dev),
            abs_mean_delta_h: self.abs_mean_delta_h.unwrap_or(base.abs_mean_delta_h),
            abs_variance: self.abs_variance.unwrap_or(base.abs_variance),
            rel_mean_delta_h: self.rel_mean_delta_h.unwrap_or(base.rel_mean_delta_h),
            rel_variance: self.rel_variance.unwrap_or(base.rel_variance),
        }
    }
}

/// Deserialize one channel's block against that channel's engine defaults.
fn de_ep<'de, D>(d: D, base: &ErrorParams) -> Result<ErrorParamsCfg, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(ErrorParamsPatch::deserialize(d)?.onto(base))
}

/// One shim per channel, because `deserialize_with` takes no extra argument.
/// Each pairs with the `d_ep_*` default of the same channel on the same
/// field, and both resolve from the same `ErrorParams` constructor, so the
/// omitted and partial cases cannot disagree.
macro_rules! de_ep_channel {
    ($name:ident, $ctor:ident) => {
        fn $name<'de, D>(d: D) -> Result<ErrorParamsCfg, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            de_ep(d, &ErrorParams::$ctor())
        }
    };
}

de_ep_channel!(de_ep_thickness, thickness);
de_ep_channel!(de_ep_inh_delta, inh_delta);
de_ep_channel!(de_ep_roughness, roughness);
de_ep_channel!(de_ep_interface, interface);
de_ep_channel!(de_ep_index, index);
de_ep_channel!(de_ep_extinction, extinction);

// No `Default for ErrorParamsCfg`. It mirrored `ErrorParams::standard()`,
// which is the documented *base* the six channel constructors derive from and
// not a value any channel should receive: it was serving as all six, and five
// of them wanted something else. Every route into this type now names its
// channel -- `d_ep_*` when the key is absent, `de_ep_*` when it is present --
// so the shared value has nowhere left to leak in from. Reach for
// `ErrorParamsCfg::from_params(&ErrorParams::<channel>())` instead.

/// The roughness channel's defaults, mirroring `ErrorParams::roughness()`.
///
/// Every channel used to deserialize through one shared default mirroring
/// `standard()` alone -- so a config document that omitted
/// `roughness_error_params` got `abs_std_dev = 0.01` where `Group::new()`
/// gives 0.001, and one that omitted `k_error_params` got 0.01 where the
/// engine gives 0.0001. Same defect as the `rel_variance` drift fixed at
/// 0.7.15: the config surface has to mirror the engine per channel, not once.
///
/// This function covers the key being *absent*. `de_ep_roughness` covers it
/// being present and incomplete, which 0.7.18-0.7.21 missed: the default sat
/// on the container, so opening the block to set one field handed the other
/// seven back to the shared value these functions exist to displace.
fn d_ep_roughness() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::roughness())
}

/// The extinction channel's defaults, mirroring `ErrorParams::extinction()`.
fn d_ep_extinction() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::extinction())
}

/// The index channel's defaults, mirroring `ErrorParams::index()`.
fn d_ep_index() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::index())
}

/// The thickness channel's defaults, mirroring `ErrorParams::thickness()`.
fn d_ep_thickness() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::thickness())
}

/// The interface channel's defaults, mirroring `ErrorParams::interface()`.
fn d_ep_interface() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::interface())
}

/// The grading-amplitude channel's defaults, mirroring
/// `ErrorParams::inh_delta()`.
fn d_ep_inh_delta() -> ErrorParamsCfg {
    ErrorParamsCfg::from_params(&ErrorParams::inh_delta())
}

impl ErrorParamsCfg {
    /// Build the config mirror of an engine `ErrorParams`, so the per-channel
    /// defaults above cannot drift from the values they claim to mirror.
    fn from_params(p: &ErrorParams) -> Self {
        Self {
            abs_mean_delta_g: p.abs_mean_delta_g,
            abs_std_dev: p.abs_std_dev,
            rel_mean_delta_g: p.rel_mean_delta_g,
            rel_std_dev: p.rel_std_dev,
            abs_mean_delta_h: p.abs_mean_delta_h,
            abs_variance: p.abs_variance,
            rel_mean_delta_h: p.rel_mean_delta_h,
            rel_variance: p.rel_variance,
        }
    }

    fn build(&self) -> ErrorParams {
        ErrorParams {
            abs_mean_delta_g: self.abs_mean_delta_g,
            abs_std_dev: self.abs_std_dev,
            rel_mean_delta_g: self.rel_mean_delta_g,
            rel_std_dev: self.rel_std_dev,
            abs_mean_delta_h: self.abs_mean_delta_h,
            abs_variance: self.abs_variance,
            rel_mean_delta_h: self.rel_mean_delta_h,
            rel_variance: self.rel_variance,
        }
    }
}

/// One group entry (mirrors the Python `GroupConfig` model).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct GroupRow {
    pub name: String,
    #[serde(default = "d_one")]
    pub thick_factor: f64,
    #[serde(default)]
    pub thick_summand: f64,
    #[serde(default = "d_one")]
    pub n_factor: f64,
    #[serde(default = "d_one")]
    pub k_factor: f64,
    #[serde(default)]
    pub inh_delta_summand: f64,
    #[serde(default)]
    pub roughness_summand: f64,
    #[serde(default)]
    pub interface_summand: f64,
    #[serde(default = "d_mask6")]
    pub error_mask: Vec<i32>,
    #[serde(default = "d_mask7")]
    pub optimization_mask: Vec<i32>,
    #[serde(default)]
    pub thickness_error_type: i32,
    #[serde(default)]
    pub n_error_type: i32,
    #[serde(default)]
    pub k_error_type: i32,
    #[serde(default)]
    pub inh_delta_error_type: i32,
    #[serde(default)]
    pub roughness_error_type: i32,
    #[serde(default)]
    pub interface_error_type: i32,
    // Each channel pairs a `d_ep_*` (key absent) with a `de_ep_*` (key
    // present, possibly incomplete). Both resolve from the same
    // `ErrorParams` constructor, so a named block and an omitted one agree.
    #[serde(default = "d_ep_thickness", deserialize_with = "de_ep_thickness")]
    pub thickness_error_params: ErrorParamsCfg,
    #[serde(default = "d_ep_inh_delta", deserialize_with = "de_ep_inh_delta")]
    pub inh_delta_error_params: ErrorParamsCfg,
    #[serde(default = "d_ep_roughness", deserialize_with = "de_ep_roughness")]
    pub roughness_error_params: ErrorParamsCfg,
    #[serde(default = "d_ep_interface", deserialize_with = "de_ep_interface")]
    pub interface_error_params: ErrorParamsCfg,
    #[serde(default = "d_ep_index", deserialize_with = "de_ep_index")]
    pub n_error_params: ErrorParamsCfg,
    #[serde(default = "d_ep_extinction", deserialize_with = "de_ep_extinction")]
    pub k_error_params: ErrorParamsCfg,
}

fn d_mask6() -> Vec<i32> {
    vec![0; 6]
}
fn d_mask7() -> Vec<i32> {
    vec![1; 7]
}

/// Named authoring structure: layers + own groups.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct StructureCfg {
    pub label: String,
    pub layers: Vec<LayerRow>,
    #[serde(default)]
    pub groups: Vec<GroupRow>,
}

/// Full design request: structure + material library + options.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct DesignRequest {
    pub structure: StructureCfg,
    pub library: Vec<MaterialDef>,
    /// The needle material pool, as library codes. Absent: one entry per
    /// distinct index among the design's layers.
    #[serde(default)]
    pub materials: Option<Vec<String>>,
    /// Which needles go into which materials: host label -> needle labels
    /// (pool labels, see [`InsertRules`]). Absent: every pair of
    /// different index.
    #[serde(default)]
    pub insert_rules: Option<InsertRules>,
    /// Allowed materials (pool labels) of the layer facing the ambient.
    #[serde(default)]
    pub outer: Option<Vec<String>>,
    /// Allowed materials (pool labels) of the layer on the substrate.
    #[serde(default)]
    pub inner: Option<Vec<String>>,
    /// Seed an edge off its list with a film this thick (nm) of the
    /// list's first material (see [`NeedleRules::seed_edges`]). Flat
    /// designs only.
    #[serde(default)]
    pub seed_edges: Option<f64>,
    #[serde(default)]
    pub film_flags: BTreeMap<String, Value>,
    #[serde(default)]
    pub per_film_flags: BTreeMap<String, BTreeMap<String, Value>>,
    #[serde(default = "d_air")]
    pub ambient_name: String,
    #[serde(default = "d_sub")]
    pub substrate_name: String,
    /// F2.1: named design segments, each defined exactly once and shared
    /// by every environment. Absent = the flat `structure.layers` path,
    /// unchanged and bit-identical.
    #[serde(default)]
    pub design: BTreeMap<String, super::environments::DesignSegmentCfg>,
    /// F2.1: ordered environment list. Absent = one implicit environment
    /// named `"default"` holding the flat films.
    #[serde(default)]
    pub environments: Vec<super::environments::EnvironmentCfg>,
}

impl DesignRequest {
    /// The request's insertion rules and edge materials.
    pub fn needle_rules(&self) -> NeedleRules {
        NeedleRules {
            insert: self.insert_rules.clone(),
            outer: self.outer.clone(),
            inner: self.inner.clone(),
            seed_edges: self.seed_edges,
        }
    }
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

fn as_bool(v: &Value, key: &str) -> Result<bool, String> {
    v.as_bool()
        .ok_or_else(|| format!("flag {key:?} must be a boolean"))
}

fn as_f64(v: &Value, key: &str) -> Result<f64, String> {
    v.as_f64()
        .ok_or_else(|| format!("flag {key:?} must be a number"))
}

fn as_i32(v: &Value, key: &str) -> Result<i32, String> {
    v.as_i64()
        .and_then(|n| i32::try_from(n).ok())
        .ok_or_else(|| format!("flag {key:?} must be an integer"))
}

/// Apply a driver-key flag map onto an authoring film. Keys mirror the
/// Python driver split (`rough_val` aliases `roughness`); unknown keys
/// are errors, never ignored.
pub(crate) fn apply_flag_map(
    layer: &mut Layer,
    map: &BTreeMap<String, Value>,
) -> Result<(), String> {
    for (k, v) in map {
        match k.as_str() {
            "coherent" => layer.coherent = as_bool(v, k)?,
            "roughness" | "rough_val" => layer.roughness = as_f64(v, k)?,
            "rough_type" => {
                layer.rough_type = RoughnessType::try_from_i32(as_i32(v, k)?)
                    .map_err(|e| format!("flag {k:?}: {e}"))?
            }
            "inhomogen" => layer.inhomogen = as_bool(v, k)?,
            "inh_delta" => layer.inh_delta = as_f64(v, k)?,
            "interface" => layer.interface = as_bool(v, k)?,
            "interface_thickness" => layer.interface_thickness = as_f64(v, k)?,
            "optimize" => layer.optimize = as_bool(v, k)?,
            "needle" => layer.needle = as_bool(v, k)?,
            _ => return Err(format!("unknown film flag {k:?}")),
        }
    }
    Ok(())
}

pub(crate) fn apply_row(layer: &mut Layer, row: &LayerRow) -> Result<(), String> {
    layer.coherent = row.coherent;
    layer.roughness = row.roughness_nm;
    layer.rough_type =
        RoughnessType::try_from_i32(row.rough_type).map_err(|e| format!("rough_type: {e}"))?;
    layer.inhomogen = row.inhomogen;
    layer.inh_delta = row.inh_delta;
    layer.interface = row.interface;
    layer.interface_thickness = row.interface_thickness_nm;
    layer.optimize = row.optimize;
    layer.needle = row.needle;
    layer.gradient = row.gradient.clone();
    Ok(())
}

pub(crate) fn build_group(row: &GroupRow) -> Result<Group, String> {
    let mut g = Group::new(&row.name);
    g.thick_factor = row.thick_factor;
    g.thick_summand = row.thick_summand;
    g.n_factor = row.n_factor;
    g.k_factor = row.k_factor;
    g.inh_delta_summand = row.inh_delta_summand;
    g.roughness_summand = row.roughness_summand;
    g.interface_summand = row.interface_summand;
    if row.error_mask.len() != 6 {
        return Err(format!("group {:?}: error_mask needs 6 entries", row.name));
    }
    if row.optimization_mask.len() != 7 {
        return Err(format!(
            "group {:?}: optimization_mask needs 7 binary entries",
            row.name
        ));
    }
    for (i, v) in row.error_mask.iter().enumerate() {
        g.error_mask[i] = *v;
    }
    for (i, v) in row.optimization_mask.iter().enumerate() {
        if *v != 0 && *v != 1 {
            return Err(format!(
                "group {:?}: optimization_mask must be binary",
                row.name
            ));
        }
        g.optimization_mask[i] = *v;
    }
    g.thickness_error_type = ErrorType::try_from_i32(row.thickness_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.n_error_type = ErrorType::try_from_i32(row.n_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.k_error_type = ErrorType::try_from_i32(row.k_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.inh_delta_error_type = ErrorType::try_from_i32(row.inh_delta_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.roughness_error_type = ErrorType::try_from_i32(row.roughness_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.interface_error_type = ErrorType::try_from_i32(row.interface_error_type)
        .map_err(|e| format!("group {:?}: {e}", row.name))?;
    g.thickness_error_params = row.thickness_error_params.build();
    g.inh_delta_error_params = row.inh_delta_error_params.build();
    g.roughness_error_params = row.roughness_error_params.build();
    g.interface_error_params = row.interface_error_params.build();
    g.n_error_params = row.n_error_params.build();
    g.k_error_params = row.k_error_params.build();
    Ok(g)
}

/// Evaluate one library entry on the grid.
pub(crate) fn eval_material(
    def: &MaterialDef,
    wavelengths: &[f64],
) -> Result<Vec<Complex64>, String> {
    let model = if def.model == "TableMaterial" {
        "Table"
    } else {
        def.model.as_str()
    };
    let mut params = def.params.clone();
    if model == "Table" {
        let n = def
            .n_data
            .as_ref()
            .ok_or_else(|| "TableMaterial requires n_data".to_string())?;
        params.insert(
            "n_data".to_string(),
            Value::Array(vec![
                Value::Array(n.wavelengths.iter().map(|x| Value::from(*x)).collect()),
                Value::Array(n.values.iter().map(|x| Value::from(*x)).collect()),
            ]),
        );
        if let Some(k) = def.k_data.as_ref() {
            params.insert(
                "k_data".to_string(),
                Value::Array(vec![
                    Value::Array(k.wavelengths.iter().map(|x| Value::from(*x)).collect()),
                    Value::Array(k.values.iter().map(|x| Value::from(*x)).collect()),
                ]),
            );
        }
    }
    spec_from_def(def)?.evaluate(wavelengths)
}

/// Build the evaluatable spec without evaluating (lazy shelves).
pub(crate) fn spec_from_def(def: &MaterialDef) -> Result<MaterialSpec, String> {
    let model = if def.model == "TableMaterial" {
        "Table"
    } else {
        def.model.as_str()
    };
    let mut params = def.params.clone();
    if model == "Table" {
        let n = def
            .n_data
            .as_ref()
            .ok_or_else(|| "TableMaterial requires n_data".to_string())?;
        params.insert(
            "n_data".to_string(),
            Value::Array(vec![
                Value::Array(n.wavelengths.iter().map(|x| Value::from(*x)).collect()),
                Value::Array(n.values.iter().map(|x| Value::from(*x)).collect()),
            ]),
        );
        if let Some(k) = def.k_data.as_ref() {
            params.insert(
                "k_data".to_string(),
                Value::Array(vec![
                    Value::Array(k.wavelengths.iter().map(|x| Value::from(*x)).collect()),
                    Value::Array(k.values.iter().map(|x| Value::from(*x)).collect()),
                ]),
            );
        }
    }
    Ok(MaterialSpec::new(model, params))
}

fn fixed_spec(name: &str, nk: Vec<Complex64>) -> LayerSpec {
    LayerSpec {
        material: Arc::from(name),
        nk: Arc::from(nk),
        d_nm: 0.0,
        coherent: true,
        rough_type: 0,
        rough_val: 0.0,
        optimize: false,
        needle: false,
        label: None,
    }
}

/// A4: the library's label -> interval map, validated. A material is
/// keyed by its code, or by its name when it has no code.
pub(crate) fn library_thickness_bounds(
    library: &[MaterialDef],
) -> Result<BTreeMap<Arc<str>, ThicknessBounds>, String> {
    let mut bounds = BTreeMap::new();
    for def in library {
        let label = def.code.as_deref().unwrap_or(&def.name);
        if label.is_empty() {
            return Err("material library: a material has an empty code and name".to_string());
        }
        if let Some(b) = def.thickness_bounds {
            b.validate()
                .map_err(|e| format!("material {label:?}: {e}"))?;
            bounds.insert(Arc::from(label), b);
        }
    }
    Ok(bounds)
}

/// Build the needle material pool from `materials` (library codes), each
/// entry labelled by its code; a repeated code is one entry. `None` (no
/// list given) answers `None`: the caller takes the default pool of its
/// own layers.
///
/// W7: an entry's index is its code's library index under the code's
/// group n/k factors, the index a film of that code is expanded with, so
/// this pool and the default one agree. (A needle's thickness takes no
/// group factor: it is grown, not specified.)
///
/// Shared by both doors so the pool cannot drift between them.
pub(crate) fn build_pool(
    materials: Option<&[String]>,
    nk: &HashMap<Arc<str>, Vec<Complex64>>,
    groups: &HashMap<String, Group>,
    bounds: &BTreeMap<Arc<str>, ThicknessBounds>,
) -> Result<Option<MaterialPool>, String> {
    let Some(codes) = materials else {
        return Ok(None);
    };
    let mut entries = Vec::with_capacity(codes.len());
    for code in codes {
        let mut spectrum = nk
            .get(code.as_str())
            .cloned()
            .ok_or_else(|| format!("needle material code {code:?} not found in library"))?;
        if let Some(g) = groups.get(code.as_str())
            && (g.n_factor != 1.0 || g.k_factor != 1.0)
        {
            for z in &mut spectrum {
                *z = Complex64::new(z.re * g.n_factor, z.im * g.k_factor);
            }
        }
        entries.push((
            pool_entry(code, Arc::from(spectrum)),
            bounds.get(code.as_str()).copied(),
        ));
    }
    label_pool_with_bounds(entries).map(Some)
}

/// Everything [`split_and_build_films`] needs besides the rows themselves.
///
/// A struct rather than eight positional arguments: clippy's
/// `too_many_arguments` is a `-D warnings` error here, and the fields
/// read better at the two call sites than a positional tail would.
pub(crate) struct RowAssembly<'a> {
    /// nk on the simulation grid, keyed by FILM NAME. The flat door
    /// keys by material code (name == code); the segmented door adds
    /// one alias entry per auto-named surrounding film.
    pub nk: &'a HashMap<Arc<str>, Vec<Complex64>>,
    pub film_flags: &'a BTreeMap<String, Value>,
    /// Per-film overrides stay keyed by MATERIAL CODE, not by name: the
    /// caller addresses a material, and an auto-generated surrounding
    /// name is not something a request can have written down.
    ///
    /// Which is exactly why `fixed_films` below exists (M1): a material
    /// code names a surrounding row just as well as a design one.
    pub per_film_flags: &'a BTreeMap<String, BTreeMap<String, Value>>,
    /// FILM NAMES that came from a fixed environment segment — the rows
    /// whose `optimize`/`needle` the schema forced false.
    ///
    /// Empty on the flat door, which has no surroundings to protect:
    /// there every row is a `LayerRow` and both flags default true, so
    /// there is no invariant for an override to re-open. The segmented
    /// door fills it from the compile, where the distinction is known
    /// for certain rather than inferred from a name.
    pub fixed_films: &'a HashSet<String>,
    pub ambient_name: &'a str,
    pub substrate_name: &'a str,
    pub wavelengths: &'a [f64],
    /// Names the door in gradient-validation refusals.
    pub gate_label: &'a str,
    /// A film name may appear more than once: the segmented door's copies
    /// of a repeated design segment share their films' names, because a
    /// name is a design parameter and the copies are one design. The flat
    /// door refuses a repeat, where it can only be a mistake.
    pub copies: bool,
}

/// Split `(name, row)` pairs by layer type and build the film layers.
///
/// Shared by the flat door ([`build_design`]) and the segmented door
/// ([`super::environments::build_environments`]). Films are named by the
/// pair's first element; the nk table is keyed by that same name, which
/// is why the segmented door aliases its auto-named surroundings in
/// before calling. Everything else - the half-space defaults, the flag
/// precedence (global -> row -> per-film), the duplicate refusal, the
/// F1.5 gradient gate - is the flat door's behaviour, unmoved.
pub(crate) fn split_and_build_films(
    rows: &[(String, &LayerRow)],
    ctx: &RowAssembly,
) -> Result<(LayerSpec, LayerSpec, Vec<Layer>), String> {
    let resolve = |code: &str| -> Result<Vec<Complex64>, String> {
        ctx.nk
            .get(code)
            .cloned()
            .ok_or_else(|| format!("material code {code:?} not found in library"))
    };

    // Split rows by layer type.
    let mut ambient_rows = vec![];
    let mut substrate_rows = vec![];
    let mut film_rows = vec![];
    for (name, row) in rows {
        match row.layer_type {
            0 => ambient_rows.push(*row),
            2 => substrate_rows.push(*row),
            1 | 3 => film_rows.push((name, *row)),
            t => return Err(format!("layer_type must be 0, 1, 2 or 3 (got {t})")),
        }
    }
    if ambient_rows.len() > 1 {
        return Err("at most one ambient (layer_type=0) row".to_string());
    }
    if substrate_rows.len() > 1 {
        return Err("at most one substrate (layer_type=2) row".to_string());
    }
    let half_space = |rows: &[&LayerRow], name: &str, n: f64| -> Result<LayerSpec, String> {
        match rows.first() {
            Some(row) => Ok(fixed_spec(name, resolve(&row.material_code)?)),
            None => Ok(fixed_spec(
                name,
                vec![Complex64::new(n, 0.0); ctx.wavelengths.len()],
            )),
        }
    };
    let amb = half_space(&ambient_rows, ctx.ambient_name, 1.0)?;
    let sub = half_space(&substrate_rows, ctx.substrate_name, 1.52)?;

    // Films: global flags -> row -> per-film override. Names key the table.
    let mut films: Vec<Layer> = Vec::with_capacity(film_rows.len());
    let mut seen: HashSet<&str> = HashSet::new();
    for (name, row) in film_rows {
        if !seen.insert(name.as_str()) && !ctx.copies {
            return Err(format!(
                "duplicate film material code {name:?} (film names key the nk table)"
            ));
        }
        // An interlayer (layer_type 3) names no material: its code is its
        // name, and its gradient runs between the films around it.
        let interlayer = row.layer_type == 3;
        if !interlayer {
            resolve(name)?; // fail fast with the code in the message
        }
        let mut layer = Layer::film(row.thickness_nm, name);
        layer.layer_type = if interlayer {
            LayerType::Interlayer
        } else {
            LayerType::Film
        };
        apply_flag_map(&mut layer, ctx.film_flags)?;
        apply_row(&mut layer, row)?;
        if let Some(over) = ctx.per_film_flags.get(&row.material_code) {
            // M1 (review PB): this override lands AFTER `apply_row`, so
            // on a fixed surrounding it would undo the forced false that
            // `FixedLayerRow::to_row` just applied — and under K > 1 the
            // LM would then move environment 0's copy of that
            // surrounding against environment-0-only residuals while
            // every other environment kept the compiled thickness. Same
            // refusal as `to_row`'s, one stage later, because this is
            // the stage that can see the override. (`ctx.film_flags`
            // needs no such guard: it is applied BEFORE the row, so the
            // row wins there.)
            if ctx.fixed_films.contains(name.as_str()) {
                for flag in ["optimize", "needle"] {
                    if let Some(v) = over.get(flag)
                        && as_bool(v, flag)?
                    {
                        return Err(format!(
                            "per_film_flags[{:?}][{flag:?}] = true would make \
                             {name:?} a free variable, and it is a FIXED \
                             surrounding row - surroundings are not design \
                             variables, and an override cannot undo the row \
                             schema that forced both flags false. Put the \
                             flag on the design film you meant, or move this \
                             film into a design segment so every environment \
                             shares it.",
                            row.material_code
                        ));
                    }
                }
            }
            apply_flag_map(&mut layer, over)?;
        }
        // F1.5: a gradient row's spec is gated here (the same rule
        // surface the ArrayFilm driver runs at assemble_stack) - the
        // expand-time checks still fire, but a bad kernel parameter is
        // easier to act on before a stack exists.
        if row.gradient.is_some() || interlayer {
            let issues = layer.property_issues(&format!("film {:?}", row.material_code));
            crate::structure::validation::ValidationIssue::gate(&issues, ctx.gate_label)?;
        }
        films.push(layer);
    }
    Ok((amb, sub, films))
}

/// Evaluate a material library onto the grid, keyed by code (else name).
pub(crate) fn eval_library(
    library: &[MaterialDef],
    wavelengths: &[f64],
) -> Result<HashMap<Arc<str>, Vec<Complex64>>, String> {
    let mut nk_table: HashMap<Arc<str>, Vec<Complex64>> = HashMap::new();
    for def in library {
        let key = def.code.as_deref().unwrap_or(&def.name);
        nk_table.insert(Arc::from(key), eval_material(def, wavelengths)?);
    }
    Ok(nk_table)
}

/// Evaluate one material-library entry on the simulation grid.
///
/// Public counterpart of the internal library evaluator, for consumers that
/// own their own material pool (for example a GA decoder that needs the
/// complex index on the same wavelength grid as the design stack). The
/// returned `nk` values are in the same order as `wavelengths`.
pub fn evaluate_material(def: &MaterialDef, wavelengths: &[f64]) -> Result<Vec<Complex64>, String> {
    def.validate()?;
    eval_material(def, wavelengths)
}

/// One evaluated material entry, preserving its label and A4 bounds.
#[derive(Clone, Debug)]
pub struct EvaluatedMaterial {
    pub label: String,
    pub nk: Vec<Complex64>,
    pub bounds: Option<ThicknessBounds>,
}

/// Evaluate an ordered material library, keeping each entry's A4 bounds.
///
/// The returned order is the request order. A caller can therefore build a
/// decoder pool, a material-bound table and a matching stack template from
/// one evaluation without re-deriving labels.
pub fn evaluate_library_with_bounds(
    library: &[MaterialDef],
    wavelengths: &[f64],
) -> Result<Vec<EvaluatedMaterial>, String> {
    let mut evaluated = Vec::with_capacity(library.len());
    let mut seen = std::collections::HashSet::new();
    for def in library {
        let label = def.code.as_deref().unwrap_or(&def.name).to_string();
        if label.is_empty() {
            return Err("material library: a material has an empty code and name".to_string());
        }
        if !seen.insert(label.clone()) {
            return Err(format!(
                "material library: duplicate material label {label:?}"
            ));
        }
        evaluated.push(EvaluatedMaterial {
            label,
            nk: evaluate_material(def, wavelengths)?,
            bounds: def.thickness_bounds,
        });
    }
    Ok(evaluated)
}

/// Evaluate an ordered material library, keyed by code (else name).
///
/// Compatibility wrapper around [`evaluate_library_with_bounds`]; consumers
/// that need A4 bounds use that function instead.
pub fn evaluate_library(
    library: &[MaterialDef],
    wavelengths: &[f64],
) -> Result<Vec<(String, Vec<Complex64>)>, String> {
    Ok(evaluate_library_with_bounds(library, wavelengths)?
        .into_iter()
        .map(|m| (m.label, m.nk))
        .collect())
}

/// Assemble a design: evaluate the library, build films + groups, expand
/// once via [`DesignStack::from_design`]. Returns `(stack, needle pool,
/// warnings)` — warnings (homogenized graded films) are for the caller
/// to re-emit; nothing is ever refused or silent.
pub fn build_design(
    req: &DesignRequest,
    wavelengths: &[f64],
) -> Result<(DesignStack, MaterialPool, Vec<String>), String> {
    // Library → nk on the grid, keyed by code (else name), plus A4 bounds.
    let nk_table = eval_library(&req.library, wavelengths)?;
    let material_bounds = library_thickness_bounds(&req.library)?;
    // Split + build through the shared assembler. The flat door names
    // every film by its material code - which is what has keyed the nk
    // table since F1.5 - so `named` is the identity mapping here and
    // this path is operation-for-operation what it was. F2.1 lifted the
    // body out so the segmented door can pass its OWN names
    // (auto-named surroundings, §4.1) through the same code instead of
    // growing a second assembler that would drift.
    let named: Vec<(String, &LayerRow)> = req
        .structure
        .layers
        .iter()
        .map(|row| (row.material_code.clone(), row))
        .collect();
    let (amb, sub, films) = split_and_build_films(
        &named,
        &RowAssembly {
            // The flat door has no fixed segments: every row is a
            // `LayerRow` whose flags default true, so there is no
            // forced-false invariant here for M1 to protect.
            fixed_films: &HashSet::new(),
            copies: false,
            nk: &nk_table,
            film_flags: &req.film_flags,
            per_film_flags: &req.per_film_flags,
            ambient_name: &req.ambient_name,
            substrate_name: &req.substrate_name,
            wavelengths,
            gate_label: "build_design",
        },
    )?;

    let mut groups = HashMap::new();
    for row in &req.structure.groups {
        groups.insert(row.name.clone(), build_group(row)?);
    }

    let pool = build_pool(
        req.materials.as_deref(),
        &nk_table,
        &groups,
        &material_bounds,
    )?;

    // Background is implied, not declared (mirrors the Python driver).
    // A4: a gradient carrier is a profiled film for this rule too.
    let background: HashSet<String> = films
        .iter()
        .filter(|l| (l.inhomogen || l.gradient.is_some()) && !l.optimize && !l.needle)
        .map(|l| l.material.clone())
        .collect();

    let (mut stack, warnings) = DesignStack::from_design(
        amb,
        sub,
        &films,
        &nk_table,
        &groups,
        wavelengths,
        &background,
    )?;
    stack.set_material_bounds(material_bounds)?;
    let pool = match pool {
        Some(p) => p,
        None => pool_from_layers(&stack, |_| true)?,
    };
    let rules = req.needle_rules();
    let pool = rules.apply(&mut stack, pool)?;
    pool.validate_grammar(&stack, Some(&rules))?;
    Ok((stack, pool, warnings))
}

// ---------------------------------------------------------------------------
// Tests (standalone: no Python)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Naming a block must not reset the fields it does not name.
    ///
    /// The per-channel defaults of 0.7.18-0.7.21 sat on the *container*, so
    /// they fired only when the key was absent. A document that opened the
    /// block to set one field got `ErrorParamsCfg`'s own field defaults --
    /// the shared 0.01 -- for the other seven, which is the arrangement
    /// those four releases existed to remove. For `k` it restored
    /// `abs_std_dev = 0.01` against a `k` of ~1e-3: the case where roughly
    /// half of all draws land negative and the run aborts on the gain door.
    #[test]
    fn partial_error_params_inherit_their_own_channel() {
        for (key, want) in [
            ("thickness_error_params", ErrorParams::thickness()),
            ("inh_delta_error_params", ErrorParams::inh_delta()),
            ("roughness_error_params", ErrorParams::roughness()),
            ("interface_error_params", ErrorParams::interface()),
            ("n_error_params", ErrorParams::index()),
            ("k_error_params", ErrorParams::extinction()),
        ] {
            // One field named, the other seven silent.
            let doc = format!(r#"{{"name": "g", "{key}": {{"rel_mean_delta_g": 0.25}}}}"#);
            let row: GroupRow =
                serde_json::from_str(&doc).expect("a partial block must deserialize");
            let cfg = match key {
                "thickness_error_params" => &row.thickness_error_params,
                "inh_delta_error_params" => &row.inh_delta_error_params,
                "roughness_error_params" => &row.roughness_error_params,
                "interface_error_params" => &row.interface_error_params,
                "n_error_params" => &row.n_error_params,
                _ => &row.k_error_params,
            };
            let got = cfg.build();
            // The named field took.
            assert_eq!(got.rel_mean_delta_g, 0.25, "{key} rel_mean_delta_g");
            // The seven unnamed ones kept THIS channel's defaults.
            for (field, g, w) in [
                ("abs_std_dev", got.abs_std_dev, want.abs_std_dev),
                ("abs_variance", got.abs_variance, want.abs_variance),
                ("rel_std_dev", got.rel_std_dev, want.rel_std_dev),
                ("rel_variance", got.rel_variance, want.rel_variance),
                (
                    "abs_mean_delta_g",
                    got.abs_mean_delta_g,
                    want.abs_mean_delta_g,
                ),
                (
                    "abs_mean_delta_h",
                    got.abs_mean_delta_h,
                    want.abs_mean_delta_h,
                ),
                (
                    "rel_mean_delta_h",
                    got.rel_mean_delta_h,
                    want.rel_mean_delta_h,
                ),
            ] {
                assert_eq!(g, w, "{key} {field}");
            }
        }
    }

    /// A partial block still refuses a misspelled field, rather than
    /// silently treating it as unnamed and inheriting the default.
    #[test]
    fn a_partial_error_params_block_still_refuses_unknown_fields() {
        let doc = r#"{"name": "g", "k_error_params": {"abs_std_dv": 0.5}}"#;
        let err = serde_json::from_str::<GroupRow>(doc).unwrap_err();
        assert!(err.to_string().contains("abs_std_dv"), "{err}");
    }

    /// A config document that names no error params at all must produce the
    /// same `Group` as `Group::new()`. All six channels used to deserialize
    /// through one shared default, so roughness and k silently disagreed with
    /// the engine; this is the guard that would have caught both, and the
    /// `rel_variance` drift fixed at 0.7.15 before them. Its twin above
    /// covers the case it does not: a block that is present but incomplete.
    #[test]
    fn omitted_error_params_match_the_engine_channel_for_channel() {
        let row: GroupRow = serde_json::from_str(r#"{"name": "g"}"#)
            .expect("a group with only a name must deserialize");
        let engine = Group::new("g");
        for (channel, cfg, want) in [
            (
                "thickness",
                &row.thickness_error_params,
                &engine.thickness_error_params,
            ),
            (
                "inh_delta",
                &row.inh_delta_error_params,
                &engine.inh_delta_error_params,
            ),
            (
                "roughness",
                &row.roughness_error_params,
                &engine.roughness_error_params,
            ),
            (
                "interface",
                &row.interface_error_params,
                &engine.interface_error_params,
            ),
            ("n", &row.n_error_params, &engine.n_error_params),
            ("k", &row.k_error_params, &engine.k_error_params),
        ] {
            let got = cfg.build();
            assert_eq!(got.abs_std_dev, want.abs_std_dev, "{channel} abs_std_dev");
            assert_eq!(
                got.abs_variance, want.abs_variance,
                "{channel} abs_variance"
            );
            assert_eq!(got.rel_std_dev, want.rel_std_dev, "{channel} rel_std_dev");
            assert_eq!(
                got.rel_variance, want.rel_variance,
                "{channel} rel_variance"
            );
            assert_eq!(
                got.abs_mean_delta_g, want.abs_mean_delta_g,
                "{channel} abs_mean_delta_g"
            );
            assert_eq!(
                got.rel_mean_delta_g, want.rel_mean_delta_g,
                "{channel} rel_mean_delta_g"
            );
            assert_eq!(
                got.abs_mean_delta_h, want.abs_mean_delta_h,
                "{channel} abs_mean_delta_h"
            );
            assert_eq!(
                got.rel_mean_delta_h, want.rel_mean_delta_h,
                "{channel} rel_mean_delta_h"
            );
        }
    }

    fn lib() -> Vec<MaterialDef> {
        vec![
            MaterialDef {
                name: "L".to_string(),
                code: None,
                model: "Konstant".to_string(),
                params: [("n".to_string(), Value::from(1.45))].into_iter().collect(),
                n_data: None,
                k_data: None,
                thickness_bounds: None,
            },
            MaterialDef {
                name: "H".to_string(),
                code: None,
                model: "Konstant".to_string(),
                params: [("n".to_string(), Value::from(2.1))].into_iter().collect(),
                n_data: None,
                k_data: None,
                thickness_bounds: None,
            },
        ]
    }

    #[test]
    fn public_material_eval_preserves_library_order_and_labels() {
        let evaluated = evaluate_library(&lib(), &[500.0, 600.0]).unwrap();
        assert_eq!(evaluated.len(), 2);
        assert_eq!(evaluated[0].0, "L");
        assert_eq!(evaluated[1].0, "H");
        assert_eq!(evaluated[0].1.len(), 2);
        assert_eq!(evaluated[0].1[0].re, 1.45);
        assert_eq!(evaluated[1].1[1].re, 2.1);

        let one = evaluate_material(&lib()[1], &[550.0]).unwrap();
        assert_eq!(one.len(), 1);
        assert_eq!(one[0].re, 2.1);
    }

    #[test]
    fn public_material_eval_refuses_duplicate_labels() {
        let mut library = lib();
        library[1].code = Some("L".to_string());
        let err = evaluate_library(&library, &[550.0]).unwrap_err();
        assert!(err.contains("duplicate material label"), "{err}");
    }

    fn film(code: &str, d: f64) -> LayerRow {
        LayerRow {
            material_code: code.to_string(),
            thickness_nm: d,
            coherent: true,
            roughness_nm: 0.0,
            rough_type: 0,
            inhomogen: false,
            inh_delta: 0.1,
            interface: false,
            interface_thickness_nm: 0.0,
            optimize: true,
            needle: true,
            layer_type: 1,
            gradient: None,
        }
    }

    fn req(films: Vec<LayerRow>) -> DesignRequest {
        DesignRequest {
            design: BTreeMap::new(),
            environments: vec![],
            structure: StructureCfg {
                label: "t".to_string(),
                layers: films,
                groups: vec![],
            },
            library: lib(),
            materials: None,
            insert_rules: None,
            outer: None,
            inner: None,
            seed_edges: None,
            film_flags: BTreeMap::new(),
            per_film_flags: BTreeMap::new(),
            ambient_name: "air".to_string(),
            substrate_name: "sub".to_string(),
        }
    }

    /// A4: library bounds survive evaluation, reach the stack and the
    /// needle pool, and a film outside them is refused at construction.
    #[test]
    fn material_bounds_reach_the_stack_and_are_enforced_at_construction() {
        let wl = vec![500.0, 600.0];
        let mut r = req(vec![film("L", 60.0), film("H", 60.0)]);
        r.library[0].thickness_bounds = Some(ThicknessBounds::new(20.0, 80.0).unwrap());
        r.library[1].thickness_bounds = Some(ThicknessBounds::new(10.0, 70.0).unwrap());
        r.materials = Some(vec!["L".into(), "H".into()]);

        let evaluated = evaluate_library_with_bounds(&r.library, &wl).unwrap();
        assert_eq!(evaluated[0].bounds.unwrap().max_nm, 80.0);

        let (stack, pool, _) = build_design(&r, &wl).unwrap();
        assert_eq!(stack.bounds_for_film(0).unwrap().max_nm, 80.0);
        assert_eq!(pool.thickness_bounds_for(0).unwrap().min_nm, 20.0);
        assert_eq!(pool.clamp_seed_thickness(1, 1.0), 10.0);

        let mut bad = req(vec![film("L", 5.0)]);
        bad.library[0].thickness_bounds = Some(ThicknessBounds::new(20.0, 80.0).unwrap());
        let err = build_design(&bad, &wl).unwrap_err();
        assert!(err.contains("outside its"), "{err}");
    }

    #[test]
    fn builds_flat_stack_standalone() {
        let wl = vec![500.0, 600.0];
        let (stack, pool, warnings) =
            build_design(&req(vec![film("L", 100.0), film("H", 60.0)]), &wl).unwrap();
        assert!(warnings.is_empty());
        // The default pool: the layers' own materials, in stack order.
        let labels: Vec<&str> = pool.iter().map(|m| m.material.as_ref()).collect();
        assert_eq!(labels, ["L", "H"]);
        // 2 flat films (half-spaces are not films).
        assert_eq!(stack.films().len(), 2);
    }

    /// A given pool may hold materials no layer is made of; a code the
    /// library lacks is refused, and a repeated code is swept once.
    #[test]
    fn a_given_pool_overrides_the_layers() {
        let wl = vec![500.0, 600.0];
        let mut r = req(vec![film("L", 100.0)]);
        r.materials = Some(vec!["L".into(), "H".into(), "H".into()]);
        let (_, pool, _) = build_design(&r, &wl).unwrap();
        let labels: Vec<&str> = pool.iter().map(|m| m.material.as_ref()).collect();
        assert_eq!(labels, ["L", "H"]);
        r.materials = Some(vec!["Q".into()]);
        let err = build_design(&r, &wl).unwrap_err();
        assert!(err.contains("\"Q\""), "{err}");
    }

    /// W7: a given pool takes the group n/k factors a film of its code is
    /// expanded with, so it agrees with the default pool; two codes of one
    /// library index are two entries, apart once a group scales one.
    #[test]
    fn given_and_default_pools_agree_under_groups() {
        let wl = vec![500.0, 600.0];
        let mut r = req(vec![film("L", 60.0), film("H", 60.0)]);
        r.structure.groups =
            vec![serde_json::from_str(r#"{"name": "H", "n_factor": 1.1}"#).unwrap()];
        let (stack, default, _) = build_design(&r, &wl).unwrap();
        r.materials = Some(vec!["L".into(), "H".into()]);
        let (_, given, _) = build_design(&r, &wl).unwrap();
        assert_eq!(default.len(), 2);
        for (d, g) in default.iter().zip(given.iter()) {
            assert_eq!(d.material, g.material);
            assert_eq!(d.nk, g.nk);
        }
        assert!((given[1].nk[0].re - 2.1 * 1.1).abs() < 1e-12);
        assert_eq!(stack.films()[1].nk, given[1].nk);

        let mut hb = r.library[1].clone();
        hb.name = "Hb".to_string();
        r.library.push(hb);
        r.structure.groups = vec![];
        r.materials = Some(vec!["H".into(), "Hb".into()]);
        let (_, same, _) = build_design(&r, &wl).unwrap();
        assert_eq!(same.len(), 2);
        assert_eq!(same[0].nk, same[1].nk);
        r.structure.groups =
            vec![serde_json::from_str(r#"{"name": "Hb", "n_factor": 1.1}"#).unwrap()];
        let (_, apart, _) = build_design(&r, &wl).unwrap();
        assert_ne!(apart[0].nk, apart[1].nk);
    }

    /// The request's rules reach the pool (an empty list closes L) and the
    /// stack (the edges are set and checked against the design).
    #[test]
    fn request_rules_reach_pool_and_stack() {
        let wl = vec![500.0, 600.0];
        let mut r = req(vec![film("L", 100.0), film("H", 50.0)]);
        r.insert_rules = Some([("L".to_string(), vec![])].into_iter().collect());
        r.outer = Some(vec!["L".into()]);
        r.inner = Some(vec!["H".into(), "L".into()]);
        let (stack, _, _) = build_design(&r, &wl).unwrap();
        let edges = stack.edge_materials();
        assert_eq!(edges.outer.as_ref().unwrap().len(), 1);
        assert_eq!(edges.inner.as_ref().unwrap().len(), 2);

        r.outer = Some(vec!["H".into()]);
        let err = build_design(&r, &wl).unwrap_err();
        assert!(err.contains("outer") && err.contains("\"L\""), "{err}");
        r.outer = None;
        r.insert_rules = Some([("Q".to_string(), vec![])].into_iter().collect());
        let err = build_design(&r, &wl).unwrap_err();
        assert!(err.contains("\"Q\" is not a pool material"), "{err}");
    }

    #[test]
    fn duplicate_film_code_refused() {
        let wl = vec![500.0];
        let err = build_design(&req(vec![film("L", 100.0), film("L", 50.0)]), &wl).unwrap_err();
        assert!(err.contains("duplicate film"), "got: {err}");
    }

    #[test]
    fn unknown_code_refused() {
        let wl = vec![500.0];
        let err = build_design(&req(vec![film("X", 100.0)]), &wl).unwrap_err();
        assert!(err.contains("\"X\""), "got: {err}");
    }

    #[test]
    fn unknown_flag_refused() {
        let wl = vec![500.0];
        let mut r = req(vec![film("L", 100.0)]);
        r.film_flags.insert("bogus".to_string(), Value::from(true));
        let err = build_design(&r, &wl).unwrap_err();
        assert!(err.contains("unknown film flag"), "got: {err}");
    }

    #[test]
    fn graded_pinned_expands_background() {
        let wl = vec![500.0, 600.0];
        let mut g = film("H", 100.0);
        g.inhomogen = true;
        g.optimize = false;
        g.needle = false;
        let (stack, _, warnings) = build_design(&req(vec![film("L", 50.0), g]), &wl).unwrap();
        assert!(warnings.is_empty()); // pinned: silent
        let n = stack.films().len();
        assert!(n > 2, "graded film must expand into slices, got {n}");
    }

    // ------------------------------------------------------------------
    // F1.5 - the gradient rides the config rows
    // ------------------------------------------------------------------

    /// A gradient row flows row -> apply_row -> from_design: the carrier
    /// keeps its profile as ONE span (F1.7 posture), the endpoint
    /// spectra resolve through the library's nk table, and the expansion
    /// is bitwise the direct gradient oracle (same count rule, same EMA
    /// kernel) - the design request is a THIRD door into the same
    /// expansion code, not a fourth expansion.
    #[test]
    fn gradient_row_expands_through_the_design_request() {
        use crate::structure::gradient::{GradientMode, GradientSpec};
        let wl = vec![500.0, 600.0];
        let mut g = film("H", 100.0);
        g.gradient = Some(GradientSpec {
            material_a: "H".to_string(),
            material_b: "L".to_string(),
            ema: crate::materials::MixRule::Bruggeman {
                max_iter: 100,
                tol: 1e-9,
            },
            mode: GradientMode::FixedSpan {
                f_start: 0.0,
                f_end: 1.0,
            },
            shape: crate::structure::gradient::ProfileShape::Linear,
            sublayers: None,
        });
        let (stack, _, warnings) = build_design(&req(vec![film("L", 50.0), g]), &wl).unwrap();
        assert!(
            warnings.is_empty(),
            "optimize keeps the profile: {warnings:?}"
        );
        let spans = stack.spans();
        // The gradient carrier is ONE span of ONE parameter.
        assert_eq!(spans.len(), 2, "L plain + H gradient span");
        let films = stack.films();
        let h_first = spans[1].start; // films[0..1] = L; the H span follows
        assert_eq!(films[h_first].material.as_ref(), "H");
        assert_eq!(
            spans[1].end - spans[1].start,
            5,
            "count(100, [500,600]): max_step = min(20, 500/21) = 20"
        );
        // The span's rows are the EMA oracle (same kernel, same count).
        let nk_a = [Complex64::new(2.1, 0.0), Complex64::new(2.1, 0.0)];
        let nk_b = [Complex64::new(1.45, 0.0), Complex64::new(1.45, 0.0)];
        for (i, row) in films[h_first..spans[1].end].iter().enumerate() {
            let f_i = f64::from(i as u32) / 4.0;
            let expect = crate::structure::gradient::mix_row(
                crate::materials::MixRule::Bruggeman {
                    max_iter: 100,
                    tol: 1e-9,
                },
                &nk_b,
                &nk_a,
                f_i,
            );
            assert_eq!(row.nk[0], expect[0], "row {i} f={f_i}");
        }
    }

    /// The row's own rule surface (N5, one source) fires at the config
    /// door: the same checks the Layer constructor's gate runs.
    #[test]
    fn layer_row_validate_refuses_bad_gradient() {
        use crate::structure::gradient::{GradientMode, GradientSpec};
        let mut g = film("H", 100.0);
        g.gradient = Some(GradientSpec {
            material_a: "H".to_string(),
            material_b: "H".to_string(),
            ema: crate::materials::MixRule::Bruggeman {
                max_iter: 100,
                tol: 1e-9,
            },
            mode: GradientMode::FixedSpan {
                f_start: 0.0,
                f_end: 1.0,
            },
            shape: crate::structure::gradient::ProfileShape::Linear,
            sublayers: None,
        });
        let err = g.validate().unwrap_err();
        assert!(err.contains("identical"), "got: {err}");
    }

    /// N9: `deny_unknown_fields` refuses a typo'd gradient key loudly
    /// (the config path's contract, opposite of the state path's).
    #[test]
    fn unknown_gradient_key_refused_loudly() {
        use crate::structure::gradient::{GradientMode, GradientSpec};
        let g = film("H", 100.0);
        let spec = GradientSpec {
            material_a: "H".to_string(),
            material_b: "L".to_string(),
            ema: crate::materials::MixRule::Bruggeman {
                max_iter: 100,
                tol: 1e-9,
            },
            mode: GradientMode::FixedSpan {
                f_start: 0.0,
                f_end: 1.0,
            },
            shape: crate::structure::gradient::ProfileShape::Linear,
            sublayers: None,
        };
        let mut v = serde_json::to_value(&g).unwrap();
        let mut grad = serde_json::to_value(&spec).unwrap();
        grad.as_object_mut()
            .unwrap()
            .insert("bogus".to_string(), Value::from(1));
        v.as_object_mut()
            .unwrap()
            .insert("gradient".to_string(), grad);
        let err = serde_json::from_value::<LayerRow>(v).unwrap_err();
        assert!(err.to_string().contains("unknown field"), "got: {err}");
    }

    /// A layer_type 3 row is an interlayer: it names no library
    /// material, takes a gradient template without endpoint names, is
    /// cut down at construction, and stays out of the default pool.
    #[test]
    fn an_interlayer_row_builds_between_its_neighbours() {
        use crate::structure::gradient::GradientSpec;
        let wl = vec![500.0, 600.0];
        let mut g = film("G", 300.0);
        g.layer_type = 3;
        g.gradient = Some(GradientSpec::fixed_span("", "", 0.0, 1.0));
        let r = req(vec![film("L", 60.0), g, film("H", 40.0)]);
        let (stack, pool, warnings) = build_design(&r, &wl).unwrap();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("cut down"), "{}", warnings[0]);
        let total: f64 = stack.films().iter().map(|f| f.d_nm).sum();
        assert!((total - 100.0).abs() < 1e-9);
        let rep = stack.interlayers();
        assert_eq!(rep.len(), 1);
        assert_eq!(rep[0].upper_material, "L");
        assert_eq!(rep[0].lower_material, "H");
        let labels: Vec<&str> = pool.iter().map(|m| m.material.as_ref()).collect();
        assert_eq!(labels, ["L", "H"]);

        // Without neighbours on both sides it is refused.
        let mut edge = film("G", 10.0);
        edge.layer_type = 3;
        let err = build_design(&req(vec![edge, film("H", 40.0)]), &wl).unwrap_err();
        assert!(err.contains("interlayer"), "{err}");

        // A plain gradient row still needs its endpoint names.
        let mut plain = film("L", 50.0);
        plain.gradient = Some(GradientSpec::fixed_span("", "", 0.0, 1.0));
        let err = build_design(&req(vec![plain]), &wl).unwrap_err();
        assert!(err.contains("interlayer"), "{err}");
    }
}
