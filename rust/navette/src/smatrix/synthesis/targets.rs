// SPDX-License-Identifier: LGPL-3.0-or-later
//! synthesis::targets — typed target sets → native `MeritSpec`.
//!
//! Rust-first port of the Python `build_merit_spec` converter: typed
//! [`TargetSet`] ingestion into a native `TargetWeaver`, grid-content
//! join of exported entries with their targets, curve-id mapping, and
//! `MeritSpec` assembly. Python's converter thins onto
//! [`compile_merit_spec`]; Rust consumers run standalone with no Python.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Deserialize;

use super::color_merit::{
    ColorDemand, ColorDistance, ColorQuantity, ColorReference, ColorReferenceInput, ColorTolerances,
};
use super::merit::{
    ConstraintKind, CurveId, IntensityRatio, MeritKey, MeritSpec, MeritTarget, Radians,
    SimTransform, StokesDemand, StokesQuantity,
};
use super::weights::{ProfileRef, WeightProfile, check_point_weights};
use crate::color::tables::default_tables;
use crate::spectralweave::opticalweaver::{OpticalKey, SpectralData};
use crate::spectralweave::targetweaver::{TargetKind, TargetWeaver, check_norm_mode};

// ---------------------------------------------------------------------------
// Request schema (JSON mirror of the target dataclasses)
// ---------------------------------------------------------------------------

fn d_weight() -> f64 {
    1.0
}

/// One spectral constraint curve (value vs wavelength at fixed angle).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct SpectralTarget {
    pub wavelengths: Vec<f64>,
    pub values: Vec<f64>,
    pub tolerances: Vec<f64>,
    /// JSON `"angle_deg"` or `"angle_rad"` (see [`TargetSet::from_value`]),
    /// held in radians.
    #[serde(rename = "angle_rad", with = "crate::smatrix::angle::serde_radians")]
    pub angle: Radians,
    pub polarization: String,
    pub spectral: String,
    #[serde(default = "d_kind")]
    pub kind: String,
    #[serde(default = "d_norm")]
    pub normalization_mode: String,
    #[serde(default)]
    pub band: Option<Band>,
    #[serde(default)]
    pub phase: bool,
    #[serde(default = "d_weight")]
    pub weight: f64,
    #[serde(default)]
    pub normalize_count: bool,
    #[serde(default)]
    pub integral: bool,
    /// F2.1: which environment this demand is evaluated against, by
    /// name. `None` = the first environment, which is what keeps every
    /// pre-F2.1 target set meaningful without an edit. An unknown name
    /// refuses at compile naming the demand and the known environments -
    /// a typo here would silently score against the wrong surroundings
    /// and look like a physics result.
    #[serde(default)]
    pub environment: Option<String>,
    /// W4: one weight per wavelength, multiplying `weight` point by point
    /// (see [`super::weights`]). Exclusive with `weight_profile`.
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    /// W4: a weight profile over wavelength (nm), inline or by name from
    /// the set's `weight_profiles`. Exclusive with `weights`.
    #[serde(default)]
    pub weight_profile: Option<ProfileRef>,
    /// W8: the input polarization of a Stokes label (`S0R`…`DOPT`), as a
    /// normalized Stokes vector `(q1, q2, q3)` with `|q| <= 1` (see
    /// [`StokesDemand`]). Required for those labels, refused for any other.
    #[serde(default)]
    pub stokes_input: Option<[f64; 3]>,
}

/// One angular constraint curve (value vs angle at fixed wavelength).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct AngularTarget {
    pub wavelength: f64,
    /// JSON `"angles_deg"` or `"angles_rad"` (see [`TargetSet::from_value`]),
    /// held in radians.
    #[serde(
        rename = "angles_rad",
        with = "crate::smatrix::angle::serde_radians_vec"
    )]
    pub angles: Vec<Radians>,
    pub values: Vec<f64>,
    pub tolerances: Vec<f64>,
    pub polarization: String,
    pub spectral: String,
    #[serde(default = "d_kind")]
    pub kind: String,
    #[serde(default = "d_norm")]
    pub normalization_mode: String,
    #[serde(default)]
    pub band: Option<Band>,
    #[serde(default)]
    pub phase: bool,
    #[serde(default = "d_weight")]
    pub weight: f64,
    #[serde(default)]
    pub normalize_count: bool,
    #[serde(default)]
    pub integral: bool,
    /// F2.1: which environment this demand is evaluated against, by
    /// name. `None` = the first environment, which is what keeps every
    /// pre-F2.1 target set meaningful without an edit. An unknown name
    /// refuses at compile naming the demand and the known environments -
    /// a typo here would silently score against the wrong surroundings
    /// and look like a physics result.
    #[serde(default)]
    pub environment: Option<String>,
    /// W4: one weight per angle, multiplying `weight` point by point (see
    /// [`super::weights`]). Exclusive with `weight_profile`.
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    /// W4: a weight profile over the angle **in degrees**, inline or by
    /// name from the set's `weight_profiles`. Exclusive with `weights`.
    #[serde(default)]
    pub weight_profile: Option<ProfileRef>,
    /// W8: the input polarization of a Stokes label, as on
    /// [`SpectralTarget::stokes_input`].
    #[serde(default)]
    pub stokes_input: Option<[f64; 3]>,
}

/// Scalar (broadcast) or per-point band half-widths.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum Band {
    Scalar(f64),
    Points(Vec<f64>),
}

fn d_kind() -> String {
    "e".to_string()
}

fn d_norm() -> String {
    "auto".to_string()
}

/// Explicit illuminant table (wavelengths + values).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct IllumTable {
    pub wavelengths: Vec<f64>,
    pub values: Vec<f64>,
}

/// Illuminant: "D65" (embedded default) or an explicit table. Anything
/// else is refused (no registry to drift — the explicit-grid rule).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum IllumJson {
    Name(String),
    Table(IllumTable),
}

/// Explicit CMF table (wavelengths + xyz triplets).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct CmfTable {
    pub wavelengths: Vec<f64>,
    pub xyz: Vec<[f64; 3]>,
}

/// Observer: "1931_2deg" (embedded default) or an explicit table.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum CmfJson {
    Name(String),
    Table(CmfTable),
}

/// A numeric reference, or a raw value for a named reference or shape error.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(untagged)]
pub enum ReferenceJson {
    Valid(ColorReference),
    Other(serde_json::Value),
}

/// One colorimetric demand (front R/T curve x angle x illuminant x
/// observer x quantity x distance x weight).
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ColorTargetJson {
    pub curve: String,
    /// JSON `"angle_deg"` or `"angle_rad"` (see [`TargetSet::from_value`]),
    /// held in radians.
    #[serde(rename = "angle_rad", with = "crate::smatrix::angle::serde_radians")]
    pub angle: Radians,
    pub illuminant: IllumJson,
    pub observer: CmfJson,
    pub quantity: String,
    pub reference: ReferenceJson,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_illuminant: Option<IllumJson>,
    pub distance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub within: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerances: Option<ColorTolerances>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f64>,
    #[serde(default = "d_weight", rename = "kL", skip_serializing_if = "is_unit")]
    pub k_l: f64,
    #[serde(default = "d_weight", rename = "kC", skip_serializing_if = "is_unit")]
    pub k_c: f64,
    #[serde(default = "d_weight", rename = "kH", skip_serializing_if = "is_unit")]
    pub k_h: f64,
    /// Optional sample-integration window `[lo, hi]` nm (`None` = full
    /// overlap). Restricts the sample integral only — white stays the
    /// full-illuminant white, DomWl locus stays full-CMF. Wrong-length
    /// arrays fail deserialization loud (generic serde length error —
    /// typed-field precedent); `lo < hi` + finiteness enforced in
    /// `ColorDemand::new`.
    #[serde(default)]
    pub wavelength_range: Option<[f64; 2]>,
    #[serde(default = "d_weight")]
    pub weight: f64,
    /// E313 yellowness coefficients (Yellow only; defaults: D65/10 deg
    /// table — pass explicitly for other geometries, never reuse silently).
    #[serde(default)]
    pub yi_cx: Option<f64>,
    #[serde(default)]
    pub yi_cz: Option<f64>,
    /// v1: Exact only (other kinds refused at compile).
    #[serde(default = "d_color_kind")]
    pub kind: String,
    /// v1: linear only (color IS integral; no transform layer).
    #[serde(default = "d_color_transform")]
    pub transform: String,
    /// All refused when set (color is integral; no double counting).
    #[serde(default)]
    pub integral: bool,
    #[serde(default)]
    pub count_norm: Option<f64>,
    #[serde(default)]
    pub phase: bool,
    #[serde(default)]
    pub band: Option<Band>,
    /// F2.1: which environment this demand is evaluated against, by
    /// name. `None` = the first environment, which is what keeps every
    /// pre-F2.1 target set meaningful without an edit. An unknown name
    /// refuses at compile naming the demand and the known environments -
    /// a typo here would silently score against the wrong surroundings
    /// and look like a physics result.
    #[serde(default)]
    pub environment: Option<String>,
}

fn is_unit(value: &f64) -> bool {
    *value == 1.0
}

fn d_color_kind() -> String {
    "Exact".to_string()
}

fn d_color_transform() -> String {
    "linear".to_string()
}

/// Full target set: spectral + angular curves and weaver tuning.
#[derive(Clone, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct TargetSet {
    #[serde(default)]
    pub spectral: Vec<SpectralTarget>,
    #[serde(default)]
    pub angular: Vec<AngularTarget>,
    #[serde(default)]
    pub color: Vec<ColorTargetJson>,
    #[serde(default = "d_cache")]
    pub cache_size: usize,
    #[serde(default = "d_floor")]
    pub tolerance_floor: f64,
    /// F2.1: the environment names a demand's `environment` tag may
    /// name, in evaluation order. Empty = single-environment, and then
    /// only an absent tag or `"default"` resolves.
    ///
    /// The roster lives here as well as on the design request (§8
    /// question 2, answered: both) because this compiler never sees the
    /// design request - and a tag that cannot be checked where it is
    /// read is a tag that is not checked at all.
    #[serde(default)]
    pub environments: Vec<String>,
    /// W4: named weight profiles a target's `weight_profile` may name, so
    /// one emphasis is defined once and shared.
    #[serde(default)]
    pub weight_profiles: BTreeMap<String, WeightProfile>,
}

impl TargetSet {
    /// Parse a target-set document (JSON text). See [`TargetSet::from_value`].
    pub fn from_json(text: &str) -> Result<Self, String> {
        let doc: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        Self::from_value(doc)
    }

    /// Parse a target-set document. Every spectral and color target names
    /// its angle in exactly one unit, `"angle_deg"` or `"angle_rad"`, and
    /// every angular target its grid, `"angles_deg"` or `"angles_rad"`.
    /// Both, neither, or the old unit-less `"angle"` / `"angles"` key is an
    /// error naming the two keys. Degrees convert here, through
    /// `Radians::from_degrees`, the one degree formula in the crate.
    pub fn from_value(mut doc: serde_json::Value) -> Result<Self, String> {
        resolve_angle_keys(&mut doc)?;
        let set: Self = serde_json::from_value(doc).map_err(|e| e.to_string())?;
        // A misspelt mode would otherwise resolve as "auto" without a word.
        for (i, t) in set.spectral.iter().enumerate() {
            check_norm_mode(&t.normalization_mode).map_err(|e| format!("spectral[{i}]: {e}"))?;
        }
        for (i, t) in set.angular.iter().enumerate() {
            check_norm_mode(&t.normalization_mode).map_err(|e| format!("angular[{i}]: {e}"))?;
        }
        Ok(set)
    }
}

/// Rewrite each target's `*_deg` / `*_rad` angle key to the `*_rad` key
/// the structs read. Radians pass through; the struct's adapter checks
/// their range.
fn resolve_angle_keys(doc: &mut serde_json::Value) -> Result<(), String> {
    use crate::smatrix::angle::{Radians, degrees_slice};
    use serde_json::Value;
    for (section, stem) in [
        ("spectral", "angle"),
        ("color", "angle"),
        ("angular", "angles"),
    ] {
        let Some(items) = doc.get_mut(section).and_then(Value::as_array_mut) else {
            continue;
        };
        for (i, item) in items.iter_mut().enumerate() {
            let Some(obj) = item.as_object_mut() else {
                continue;
            };
            let (deg_key, rad_key) = (format!("{stem}_deg"), format!("{stem}_rad"));
            let pair = format!("\"{deg_key}\" or \"{rad_key}\"");
            if obj.contains_key(stem) {
                return Err(format!(
                    "{section}[{i}]: the key \"{stem}\" is no longer read; give {pair}"
                ));
            }
            match (obj.remove(&deg_key), obj.contains_key(&rad_key)) {
                (Some(_), true) => {
                    return Err(format!(
                        "{section}[{i}]: give exactly one of {pair}, not both"
                    ));
                }
                (None, false) => return Err(format!("{section}[{i}]: give exactly one of {pair}")),
                (None, true) => {}
                (Some(deg), false) => {
                    let bad = || format!("{section}[{i}].{deg_key}: expected a number");
                    let rad = if stem == "angle" {
                        let d = deg.as_f64().ok_or_else(bad)?;
                        Value::from(Radians::from_degrees(d)?.get())
                    } else {
                        let d: Vec<f64> = serde_json::from_value(deg).map_err(|_| bad())?;
                        degrees_slice(&d)?.iter().map(|a| a.get()).collect()
                    };
                    obj.insert(rad_key, rad);
                }
            }
        }
    }
    Ok(())
}

fn d_cache() -> usize {
    128
}

fn d_floor() -> f64 {
    1e-12
}

// ---------------------------------------------------------------------------
// Validation (mirrors the dataclass guards)
// ---------------------------------------------------------------------------

fn check_weight(weight: f64, label: &str) -> Result<(), String> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(format!(
            "{label}: weight must be finite and >= 0 (got {weight})."
        ));
    }
    Ok(())
}

fn check_integral(integral: bool, normalize_count: bool, label: &str) -> Result<(), String> {
    if integral && normalize_count {
        return Err(format!(
            "{label}: integral targets reject normalize_count (the mean already is one)."
        ));
    }
    Ok(())
}

/// W4: a target's point weights on its own axis `x` (nm, or degrees for an
/// angular target); empty when it gives neither `weights` nor
/// `weight_profile`, which is the all-ones path, bit for bit. `profiles` is
/// the set's named registry; `None` (the per-target validation hook, which
/// has no registry) leaves a named reference for the compile to resolve.
pub fn resolve_point_weights(
    weights: &Option<Vec<f64>>,
    profile: &Option<ProfileRef>,
    x: &[f64],
    profiles: Option<&BTreeMap<String, WeightProfile>>,
    label: &str,
) -> Result<Vec<f64>, String> {
    let w = match (weights, profile) {
        (Some(_), Some(_)) => {
            return Err(format!(
                "{label}: give weights or weight_profile, not both."
            ));
        }
        (None, None) => return Ok(Vec::new()),
        (Some(w), None) => w.clone(),
        (None, Some(ProfileRef::Inline(p))) => p
            .evaluate(x)
            .map_err(|e| format!("{label}: weight_profile: {e}"))?,
        (None, Some(ProfileRef::Name(name))) => {
            let Some(registry) = profiles else {
                return Ok(Vec::new());
            };
            let p = registry.get(name).ok_or_else(|| {
                format!(
                    "{label}: weight_profile {name:?} is not in weight_profiles (known: {:?})",
                    registry.keys().collect::<Vec<_>>()
                )
            })?;
            p.evaluate(x)
                .map_err(|e| format!("{label}: weight_profile {name:?}: {e}"))?
        }
    };
    check_point_weights(&w, x.len(), label)?;
    Ok(w)
}

fn resolve_band(band: &Option<Band>, n: usize, label: &str) -> Result<Vec<f64>, String> {
    match band {
        None => Ok(Vec::new()),
        Some(Band::Scalar(b)) => {
            if *b < 0.0 {
                return Err(format!("{label}: band must be >= 0."));
            }
            Ok(vec![*b; n])
        }
        Some(Band::Points(v)) => {
            if v.len() != n {
                return Err(format!("{label} band shape mismatch: {} != {n}.", v.len()));
            }
            if v.iter().any(|x| *x < 0.0) {
                return Err(format!("{label}: band must be >= 0."));
            }
            Ok(v.clone())
        }
    }
}

// ---------------------------------------------------------------------------
// Curve-id vocabulary (mirrors SPECTRAL_MAP + _DIFFERENTIAL)
// ---------------------------------------------------------------------------

fn curve_id(spectral: &str, polarization: &str) -> Result<String, String> {
    if let Some((curve, pol, _)) = differential(spectral) {
        if polarization != pol {
            return Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}: \
         {spectral:?} is {pol}-polarized (label encodes polarization)."
            ));
        }
        return Ok(curve.to_string());
    }
    if let Some((curve, _)) = retardance(spectral) {
        if polarization != "u" {
            return Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}: \
         {spectral:?} is a p-minus-s phase difference; pass polarization=\"u\"."
            ));
        }
        return Ok(curve.to_string());
    }
    if let Some((curve, _)) = ratio(spectral) {
        if polarization != "u" {
            return Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}: \
         {spectral:?} is a ratio of the s and p intensities; pass polarization=\"u\"."
            ));
        }
        return Ok(curve.to_string());
    }
    if let Some((curve, _)) = stokes(spectral) {
        if polarization != "u" {
            return Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}: \
         {spectral:?} reads both polarizations for its input state; pass polarization=\"u\"."
            ));
        }
        return Ok(curve.to_string());
    }
    if let Some((side, _)) = dispersion(spectral) {
        return match (side, polarization) {
            ("R", "s") => Ok("Rs".to_string()),
            ("R", "p") => Ok("Rp".to_string()),
            ("T", "s") => Ok("Ts".to_string()),
            ("T", "p") => Ok("Tp".to_string()),
            _ => Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}: \
         {spectral:?} is the dispersion of one amplitude; pass polarization=\"s\" or \"p\"."
            )),
        };
    }
    let curve = match (spectral, polarization) {
        ("R", "s") => "Rs",
        ("R", "p") => "Rp",
        ("R", "u") => "Ru",
        ("T", "s") => "Ts",
        ("T", "p") => "Tp",
        ("T", "u") => "Tu",
        ("A", "s") => "As",
        ("A", "p") => "Ap",
        ("A", "u") => "Au",
        ("RB", "s") => "RBs",
        ("RB", "p") => "RBp",
        ("RB", "u") => "RBu",
        ("TB", "s") => "TBs",
        ("TB", "p") => "TBp",
        ("TB", "u") => "TBu",
        ("AB", "s") => "ABs",
        ("AB", "p") => "ABp",
        ("AB", "u") => "ABu",
        _ => {
            return Err(format!(
                "Cannot convert spectral={spectral:?}, polarization={polarization:?}."
            ));
        }
    };
    Ok(curve.to_string())
}

/// Differential-phase labels: spectral → (host CurveId, polarization, passes).
fn differential(spectral: &str) -> Option<(&'static str, &'static str, f64)> {
    match spectral {
        "PDts" => Some(("Ts", "s", 1.0)),
        "PDtp" => Some(("Tp", "p", 1.0)),
        _ => None,
    }
}

/// Retardance labels: spectral → (host p CurveId, offset added to the
/// targets). `RetR`/`RetT` are `arg(z_p · conj(z_s))` of r_f / t_f, the
/// engine's `Retardance_R`/`Retardance_T`. `DeltaR = RetR − π` and
/// `DeltaT = RetT` (the engine's `Delta_R`/`Delta_T`), so a Delta target
/// `t` is the retardance target `t + offset`, wrapped: one forward and one
/// fold serve all four labels.
fn retardance(spectral: &str) -> Option<(&'static str, f64)> {
    match spectral {
        "RetR" => Some(("Rp", 0.0)),
        "RetT" => Some(("Tp", 0.0)),
        "DeltaR" => Some(("Rp", std::f64::consts::PI)),
        "DeltaT" => Some(("Tp", 0.0)),
        _ => None,
    }
}

/// Intensity-ratio labels (W8): spectral → (host p CurveId, ratio). Each
/// reads the p intensity and its s partner of one element: `Ratio*` is
/// `X_s / X_p`, `Ext*` the extinction ratio `X_p / X_s`, `Diatt*` the
/// engine's `Diattenuation_R`/`_T`, `(X_p − X_s) / (X_p + X_s)`.
fn ratio(spectral: &str) -> Option<(&'static str, IntensityRatio)> {
    match spectral {
        "RatioR" => Some(("Rp", IntensityRatio::SOverP)),
        "RatioT" => Some(("Tp", IntensityRatio::SOverP)),
        "ExtR" => Some(("Rp", IntensityRatio::POverS)),
        "ExtT" => Some(("Tp", IntensityRatio::POverS)),
        "DiattR" => Some(("Rp", IntensityRatio::Diattenuation)),
        "DiattT" => Some(("Tp", IntensityRatio::Diattenuation)),
        "PsiR" => Some(("Rp", IntensityRatio::PsiR)),
        "PsiT" => Some(("Tp", IntensityRatio::PsiT)),
        _ => None,
    }
}

/// Phase-dispersion labels (W8): spectral → (front side "R"/"T", ω
/// derivative order). `GD*` is the group delay in fs, `GDD*` fs², `TOD*`
/// fs³, `FOD*` fs⁴: the engine's `GD_R_s`…`FOD_T_p` of the s or p
/// amplitude the polarization picks.
fn dispersion(spectral: &str) -> Option<(&'static str, u8)> {
    match spectral {
        "GDR" => Some(("R", 1)),
        "GDT" => Some(("T", 1)),
        "GDDR" => Some(("R", 2)),
        "GDDT" => Some(("T", 2)),
        "TODR" => Some(("R", 3)),
        "TODT" => Some(("T", 3)),
        "FODR" => Some(("R", 4)),
        "FODT" => Some(("T", 4)),
        _ => None,
    }
}

/// Stokes labels (W8): spectral → (host p CurveId, quantity). Each reads
/// the s and p intensities of one front element, and `S2`/`S3` also its
/// retardance, for the target's `stokes_input`: the engine's
/// `S0_R`…`DOP_T` generalized to any input state.
fn stokes(spectral: &str) -> Option<(&'static str, StokesQuantity)> {
    let (q, side) = match spectral {
        "S0R" => (StokesQuantity::S0, "Rp"),
        "S1R" => (StokesQuantity::S1, "Rp"),
        "S2R" => (StokesQuantity::S2, "Rp"),
        "S3R" => (StokesQuantity::S3, "Rp"),
        "DOPR" => (StokesQuantity::Dop, "Rp"),
        "S0T" => (StokesQuantity::S0, "Tp"),
        "S1T" => (StokesQuantity::S1, "Tp"),
        "S2T" => (StokesQuantity::S2, "Tp"),
        "S3T" => (StokesQuantity::S3, "Tp"),
        "DOPT" => (StokesQuantity::Dop, "Tp"),
        _ => return None,
    };
    Some((side, q))
}

/// The Stokes demand of a target: `None` for any other label, an error for
/// a Stokes label without its input state or an input on any other label.
fn stokes_demand(
    spectral: &str,
    input: Option<[f64; 3]>,
    phase: bool,
) -> Result<Option<StokesDemand>, String> {
    match (stokes(spectral), input) {
        (None, None) => Ok(None),
        (None, Some(_)) => Err(format!(
            "spectral={spectral:?} takes no stokes_input: only the Stokes labels \
             (S0R..DOPR, S0T..DOPT) read an input polarization."
        )),
        (Some(_), None) => Err(format!(
            "spectral={spectral:?} needs stokes_input, the input polarization as a \
             normalized Stokes vector (q1, q2, q3)."
        )),
        (Some(_), Some(_)) if phase => Err(format!(
            "spectral={spectral:?} is a Stokes quantity: it is not a phase; drop phase=True."
        )),
        (Some((_, quantity)), Some(input)) => Ok(Some(StokesDemand { quantity, input })),
    }
}

/// Labels that are phase quantities by definition: ingestion forces phase
/// normalization (raw values, nf = 1) and compilation requires
/// `phase=True`.
fn phase_only(spectral: &str) -> bool {
    differential(spectral).is_some()
        || retardance(spectral).is_some()
        || dispersion(spectral).is_some()
}

fn allclose(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| (x - y).abs() <= 1e-08 + 1e-05 * y.abs())
}

// ---------------------------------------------------------------------------
// Compilation
// ---------------------------------------------------------------------------

/// Ingested entry with its grid (native mirror of one export dict).
struct Exported {
    uid: usize,
    angle: Radians,
    polarization: String,
    spectral: String,
    wavelengths: Vec<f64>,
    targets: Vec<f64>,
    tolerances: Vec<f64>,
    band: Vec<f64>,
    kind: String,
    mode: String,
    norm_factor: f64,
    count_norm: Option<f64>,
    integral: bool,
}

/// Phase labels ingest raw. The shared resolver handles other labels.
fn ingest_mode<'a>(spectral: &str, normalization_mode: &'a str) -> &'a str {
    if phase_only(spectral) {
        "phase"
    } else {
        normalization_mode
    }
}

fn ingest_spectral(weaver: &TargetWeaver, t: &SpectralTarget) -> Result<(), String> {
    check_weight(t.weight, "SpectralTarget")?;
    check_integral(t.integral, t.normalize_count, "SpectralTarget")?;
    let n = t.values.len();
    if t.wavelengths.len() != n || t.tolerances.len() != n {
        return Err("SpectralTarget shape mismatch".to_string());
    }
    let band = resolve_band(&t.band, n, "SpectralTarget")?;
    let kind = TargetKind::from_str(&t.kind)
        .ok_or_else(|| "Invalid kind (use 'e', 'a', 'b', 'r', or 'c')".to_string())?;
    check_norm_mode(&t.normalization_mode)?;
    let mode = ingest_mode(&t.spectral, &t.normalization_mode);
    let res = TargetWeaver::resolve_norm(&t.values, mode, &t.spectral)?;
    let key = OpticalKey::from((t.angle.get(), t.polarization.clone(), t.spectral.clone()));
    let frame = weaver.create_dedicated_frame(&t.wavelengths)?;
    frame.set_data(
        key.clone(),
        SpectralData::from_arc(Arc::from(t.values.as_slice())),
        Some(&t.wavelengths),
    )?;
    weaver.inner.inner.map_frame_to_key(&key, &frame);
    let count_norm = t.normalize_count.then_some(n as f64);
    weaver.register_metadata_resolved(
        frame.uid,
        key,
        &t.values,
        &t.tolerances,
        kind,
        res.mode,
        res.norm_factor,
        &band,
        t.weight,
        count_norm,
        t.integral,
    );
    Ok(())
}

fn ingest_angular(weaver: &TargetWeaver, t: &AngularTarget) -> Result<(), String> {
    check_weight(t.weight, "AngularTarget")?;
    check_integral(t.integral, t.normalize_count, "AngularTarget")?;
    let n = t.values.len();
    if t.angles.len() != n || t.tolerances.len() != n {
        return Err("AngularTarget shape mismatch".to_string());
    }
    let band = resolve_band(&t.band, n, "AngularTarget")?;
    let kind = TargetKind::from_str(&t.kind)
        .ok_or_else(|| "Invalid kind (use 'e', 'a', 'b', 'r', or 'c')".to_string())?;
    check_norm_mode(&t.normalization_mode)?;
    let mode = ingest_mode(&t.spectral, &t.normalization_mode);
    // Resolve normalization ONCE over the full curve and share it.
    let shared = TargetWeaver::resolve_norm(&t.values, mode, &t.spectral)?;
    let (shared_mode, shared_nf) = (shared.mode, shared.norm_factor);
    let wl_point = vec![t.wavelength];
    let frame = weaver.create_dedicated_frame(&wl_point)?;
    for i in 0..n {
        let key = OpticalKey::from((
            t.angles[i].get(),
            t.polarization.clone(),
            t.spectral.clone(),
        ));
        frame.set_data(
            key.clone(),
            SpectralData::from_arc(Arc::from([t.values[i]].as_slice())),
            Some(&wl_point),
        )?;
        weaver.inner.inner.map_frame_to_key(&key, &frame);
        let count_norm = t.normalize_count.then_some(n as f64);
        let band_one = if band.is_empty() {
            vec![]
        } else {
            vec![band[i]]
        };
        weaver.register_metadata_resolved(
            frame.uid,
            key,
            &[t.values[i]],
            &[t.tolerances[i]],
            kind,
            shared_mode,
            shared_nf,
            &band_one,
            t.weight,
            count_norm,
            t.integral,
        );
    }
    Ok(())
}

fn export_all(weaver: &TargetWeaver) -> Vec<Exported> {
    let meta = weaver.target_metadata.read();
    let mut out = Vec::new();
    for frame in weaver.inner.inner.frames_snapshot() {
        let wl = frame.wavelength().to_vec();
        let entries = match meta.get(&frame.uid) {
            Some(m) => m,
            None => continue,
        };
        for key in frame.keys() {
            let entry = match entries.entries.get(&key) {
                Some(e) => e,
                None => continue,
            };
            let (angle, polarization, spectral) = key.as_tuple();
            out.push(Exported {
                uid: frame.uid,
                angle: Radians::new(angle).expect("weaver key written from a checked angle"),
                polarization,
                spectral,
                wavelengths: wl.clone(),
                targets: entry.normalized_targets.to_vec(),
                tolerances: entry.tolerances.to_vec(),
                band: entry.band.to_vec(),
                kind: entry.kind.as_str().to_string(),
                mode: entry.resolved_mode.as_str().to_string(),
                norm_factor: entry.norm_factor,
                count_norm: entry.count_norm,
                integral: entry.integral,
            });
        }
    }
    out
}

/// Validate + resolve one color demand (shared by `compile_merit_spec`
/// and the fail-fast `validate_targets` hook — single validator, no
/// duplication). `key_idx` is a placeholder (`u32::MAX`); the compile arm
/// stamps the real key after validation (range-checked at intake).
/// `pub` for the `validate_targets` binding only (same crate would be
/// `pub(crate)`); allowlisted, entry point `validate_targets`.
pub fn check_color_demand(t: &ColorTargetJson) -> Result<ColorDemand, String> {
    match CurveId::from_str(&t.curve) {
        Some(id) if id.is_back() => {
            return Err(format!(
                "color: back-incidence color is not supported yet (got {:?}).",
                t.curve
            ));
        }
        Some(id) if !id.is_absorption() => {}
        _ => {
            return Err(format!(
                "color: color needs a front R/T intensity curve, got {:?}.",
                t.curve
            ));
        }
    };
    if t.kind != "Exact" {
        return Err(format!("color: only kind 'Exact' in v1, got {:?}.", t.kind));
    }
    if t.transform != "linear" {
        return Err(format!(
            "color: only transform 'linear' in v1, got {:?}.",
            t.transform
        ));
    }
    if t.integral {
        return Err(
            "color: 'integral' is refused (a color demand already is integral).".to_string(),
        );
    }
    if t.count_norm.is_some() {
        return Err("color: 'count_norm' is refused (no double counting).".to_string());
    }
    if t.phase {
        return Err("color: 'phase' is refused (intensity curves only).".to_string());
    }
    if t.band.is_some() {
        return Err("color: 'band' is refused (no sub-range in a demand).".to_string());
    }
    check_weight(t.weight, "ColorTarget")?;
    let quantity = match t.quantity.as_str() {
        "Lab" => ColorQuantity::Lab,
        "XyY" => ColorQuantity::XyY,
        "LCh" => ColorQuantity::LCh,
        "Oklab" => ColorQuantity::Oklab,
        "Y" => ColorQuantity::Y,
        "DomWl" => ColorQuantity::DomWl,
        "sRGB" => ColorQuantity::Srgb,
        "Luv" => ColorQuantity::Luv,
        "XYZ" => ColorQuantity::Xyz,
        "Din99" => ColorQuantity::Din99,
        "White" => ColorQuantity::White,
        "Yellow" => ColorQuantity::Yellow,
        "uv76" => ColorQuantity::Uv76,
        q => {
            return Err(format!(
                "color: unknown quantity {q:?} (one of 'Lab'|'XyY'|'LCh'|'Oklab'|'Y'|'DomWl'|'sRGB'|'Luv'|'XYZ'|'Din99'|'White'|'Yellow'|'uv76')."
            ));
        }
    };
    let distance = match t.distance.as_str() {
        "DeltaE2000" => ColorDistance::DeltaE2000,
        "DeltaE76" => ColorDistance::DeltaE76,
        "Channels" => ColorDistance::Channels,
        "DeltaUV" => ColorDistance::DeltaUV,
        "DeltaAB" => ColorDistance::DeltaAB,
        d => {
            return Err(format!(
                "color: unknown distance {d:?} (one of 'DeltaE2000'|'DeltaE76'|'Channels'|'DeltaUV'|'DeltaAB')."
            ));
        }
    };
    let reference = match (&t.reference, &t.reference_illuminant) {
        (ReferenceJson::Other(v), source) if v.as_str() == Some("white") => {
            ColorReferenceInput::White(
                source
                    .as_ref()
                    .map(|s| color_illuminant(s, "reference_illuminant"))
                    .transpose()?,
            )
        }
        (_, Some(_)) => {
            return Err("color: reference_illuminant requires reference=\"white\".".to_string());
        }
        (ReferenceJson::Valid(r), None) => r.clone().into(),
        (ReferenceJson::Other(v), None) => {
            return Err(format!(
                "color: reference must be \"white\" or a [3] triple (scalar for 'Y'|'Yellow', [2] pair for 'DomWl'|'White'|'uv76'), got {v}."
            ));
        }
    };
    let (illum_wl, illum) = color_illuminant(&t.illuminant, "illuminant")?;
    let (cmf_wl, cmf) = match &t.observer {
        CmfJson::Name(n) if n == "1931_2deg" => {
            let d = default_tables();
            (d.cmf_wl.clone(), d.cmf_xyz.clone())
        }
        CmfJson::Name(n) => {
            return Err(format!(
                "color: unknown observer {n:?} (supported names: '1931_2deg'; or pass an explicit table)."
            ));
        }
        CmfJson::Table(tab) => (tab.wavelengths.clone(), tab.xyz.clone()),
    };
    ColorDemand::new(
        u32::MAX,
        cmf,
        cmf_wl,
        illum,
        illum_wl,
        quantity,
        reference,
        distance,
        t.weight,
        t.yi_cx
            .unwrap_or(crate::smatrix::synthesis::color_merit::E313_CX_D65_10),
        t.yi_cz
            .unwrap_or(crate::smatrix::synthesis::color_merit::E313_CZ_D65_10),
        t.wavelength_range,
    )?
    .with_metric_options(t.tolerances.as_ref(), t.tolerance, [t.k_l, t.k_c, t.k_h])?
    .with_radius(t.within)
}

fn color_illuminant(source: &IllumJson, field: &str) -> Result<(Vec<f64>, Vec<f64>), String> {
    match source {
        IllumJson::Name(n) if n == "D65" => {
            let d = default_tables();
            Ok((d.illum_wl.clone(), d.illum.clone()))
        }
        IllumJson::Name(n) => Err(format!(
            "color: unknown {field} {n:?} (supported names: 'D65'; or pass an explicit table)."
        )),
        IllumJson::Table(tab) => Ok((tab.wavelengths.clone(), tab.values.clone())),
    }
}

/// One line per s-against-p demand (retardance, intensity ratio) whose
/// every angle is normal incidence, where s and p coincide: a retardance
/// is identically 0, a ratio 1, a diattenuation 0 and Ψ π/4. The demand compiles
/// (it is not wrong, only unreachable) and the caller warns.
pub fn sp_contrast_warnings(set: &TargetSet) -> Vec<String> {
    let flat = |spectral: &str, angles: &[Radians]| {
        (retardance(spectral).is_some() || ratio(spectral).is_some())
            && angles.iter().all(|a| a.get() == 0.0)
    };
    let mut out = Vec::new();
    let line = |what: String, spectral: &str| {
        let fixed = if ratio(spectral).is_some() {
            "the s and p intensities are equal"
        } else {
            "the retardance is identically 0"
        };
        format!(
            "{what}: {spectral} at normal incidence only - s and p coincide there, \
             so {fixed} and the demand cannot move"
        )
    };
    for (i, t) in set.spectral.iter().enumerate() {
        if flat(&t.spectral, &[t.angle]) {
            out.push(line(format!("spectral[{i}]"), &t.spectral));
        }
    }
    for (i, t) in set.angular.iter().enumerate() {
        if flat(&t.spectral, &t.angles) {
            out.push(line(format!("angular[{i}]"), &t.spectral));
        }
    }
    out
}

/// One line per explicitly linear R/T/A demand whose normalization
/// tightens its tolerances past `TIGHT_NF` (mean magnitude below 0.05).
/// Successful resolutions can warn. Compilation reports invalid resolutions.
/// A `phase=True` demand is skipped because compilation drops its factor.
pub fn norm_warnings(set: &TargetSet) -> Vec<String> {
    let mut out = Vec::new();
    for (i, t) in set.spectral.iter().enumerate() {
        if t.phase || t.normalization_mode != "linear" {
            continue;
        }
        let mode = ingest_mode(&t.spectral, &t.normalization_mode);
        out.extend(
            TargetWeaver::resolve_norm(&t.values, mode, &t.spectral)
                .ok()
                .and_then(|res| res.warning(&format!("spectral[{i}]"), &t.spectral)),
        );
    }
    for (i, t) in set.angular.iter().enumerate() {
        if t.phase || t.normalization_mode != "linear" {
            continue;
        }
        let mode = ingest_mode(&t.spectral, &t.normalization_mode);
        out.extend(
            TargetWeaver::resolve_norm(&t.values, mode, &t.spectral)
                .ok()
                .and_then(|res| res.warning(&format!("angular[{i}]"), &t.spectral)),
        );
    }
    out
}

/// Compile a [`TargetSet`] into a native `MeritSpec`.
pub fn compile_merit_spec(set: &TargetSet) -> Result<MeritSpec, String> {
    // F2.1: the roster first, so every demand's tag resolves against a
    // known list and `add_target`'s guard has something to check.
    // Duplicates would make `resolve_env` pick the first silently, which
    // is exactly the class of quiet wrong-surroundings result the tag
    // refusal exists to prevent.
    let mut seen_env: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for name in &set.environments {
        if name.is_empty() {
            return Err("environments: names must be non-empty".to_string());
        }
        if !seen_env.insert(name.as_str()) {
            return Err(format!("environments: duplicate name {name:?}"));
        }
    }
    let roster: Vec<String> = if set.environments.is_empty() {
        vec![super::environments::DEFAULT_ENV.to_string()]
    } else {
        set.environments.clone()
    };
    for (name, p) in &set.weight_profiles {
        p.validate()
            .map_err(|e| format!("weight_profiles[{name:?}]: {e}"))?;
    }
    // W4: point weights per target, in the target's own point order.
    let spectral_pw: Vec<Vec<f64>> = set
        .spectral
        .iter()
        .enumerate()
        .map(|(i, t)| {
            resolve_point_weights(
                &t.weights,
                &t.weight_profile,
                &t.wavelengths,
                Some(&set.weight_profiles),
                &format!("spectral[{i}]"),
            )
        })
        .collect::<Result<_, _>>()?;
    let angular_pw: Vec<Vec<f64>> = set
        .angular
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let label = format!("angular[{i}]");
            // An angular target compiles to one single-point frame per
            // angle, so an integral one has no mean across angles for a
            // weight to act on.
            if t.integral && (t.weights.is_some() || t.weight_profile.is_some()) {
                return Err(format!(
                    "{label}: point weights on an integral angular target have no \
                     effect (each angle is its own frame); drop them or integral."
                ));
            }
            resolve_point_weights(
                &t.weights,
                &t.weight_profile,
                &crate::smatrix::angle::to_degrees_vec(&t.angles),
                Some(&set.weight_profiles),
                &label,
            )
        })
        .collect::<Result<_, _>>()?;
    let weaver = TargetWeaver::new(set.cache_size, set.tolerance_floor);
    for t in &set.spectral {
        ingest_spectral(&weaver, t)?;
    }
    for t in &set.angular {
        ingest_angular(&weaver, t)?;
    }
    let entries = export_all(&weaver);
    let env_of = |tag: Option<&String>, demand: &str| -> Result<u32, String> {
        super::environments::resolve_env(tag.map(String::as_str), &roster, demand)
    };
    let mut by_uid: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        by_uid.entry(e.uid).or_default().push(i);
    }
    let mut used: std::collections::HashSet<usize> = std::collections::HashSet::new();

    // Join each exported entry with its target by grid content.
    let mut spectral_pairs: Vec<(usize, usize)> = Vec::new();
    for (ti, t) in set.spectral.iter().enumerate() {
        let mut found = None;
        for (uid, idxs) in &by_uid {
            if used.contains(uid) {
                continue;
            }
            if idxs.len() != 1 {
                continue;
            }
            let e = &entries[idxs[0]];
            if e.spectral == t.spectral
                && e.polarization == t.polarization
                && e.angle == t.angle
                && allclose(&e.wavelengths, &t.wavelengths)
            {
                found = Some((idxs[0], ti));
                used.insert(*uid);
                break;
            }
        }
        spectral_pairs.push(found.ok_or_else(|| {
            format!(
                "compile_merit_spec: no exported entry matches a spectral target \
         (spectral={:?}, polarization={:?}, angle={:?}).",
                t.spectral, t.polarization, t.angle
            )
        })?);
    }
    let mut angular_groups: Vec<(Vec<usize>, usize)> = Vec::new();
    for (ti, t) in set.angular.iter().enumerate() {
        let mut found = None;
        for (uid, idxs) in &by_uid {
            if used.contains(uid) {
                continue;
            }
            if idxs.len() != t.angles.len() {
                continue;
            }
            let mut got: Vec<f64> = idxs.iter().map(|i| entries[*i].angle.get()).collect();
            got.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut want: Vec<f64> = t.angles.iter().map(|a| a.get()).collect();
            want.sort_by(|a, b| a.partial_cmp(b).unwrap());
            if !allclose(&got, &want) {
                continue;
            }
            let ok = idxs.iter().all(|i| {
                let e = &entries[*i];
                e.spectral == t.spectral
                    && e.polarization == t.polarization
                    && e.wavelengths.len() == 1
                    && (e.wavelengths[0] - t.wavelength).abs() <= 1e-08 + 1e-05 * t.wavelength.abs()
            });
            if !ok {
                continue;
            }
            let mut sorted = idxs.clone();
            sorted.sort_by(|a, b| entries[*a].angle.partial_cmp(&entries[*b].angle).unwrap());
            found = Some((sorted, ti));
            used.insert(*uid);
            break;
        }
        angular_groups.push(found.ok_or_else(|| {
            format!(
                "compile_merit_spec: no exported entries match an angular target \
         (spectral={:?}, polarization={:?}, wavelength={:?}).",
                t.spectral, t.polarization, t.wavelength
            )
        })?);
    }

    let mut spec = MeritSpec::new();
    // M7 (review PB): record the NAMES when the request named them, so
    // the run door can compare the binding it depends on instead of
    // comparing a count. When it named none the roster here is the
    // synthetic `[DEFAULT_ENV]` -- recording that would newly refuse
    // every untagged K=1 request whose design environment is called
    // something else, so only a caller-written roster is recorded.
    if set.environments.is_empty() {
        spec.set_n_envs(roster.len())?;
    } else {
        spec.set_env_roster(&roster)?;
    }
    let mut keys: BTreeMap<(u64, String), u32> = BTreeMap::new();
    let mut get_key = |spec: &mut MeritSpec, angle: Radians, curve: &str| -> u32 {
        let k = (angle.get().to_bits(), curve.to_string());
        if let Some(idx) = keys.get(&k) {
            return *idx;
        }
        let idx = spec.add_key(MeritKey {
            angle,
            curve: CurveId::from_str(curve).expect("curve id from fixed vocabulary"),
        });
        keys.insert(k, idx as u32);
        idx as u32
    };

    // Spectral pairs then angular groups (mirrors the Python order).
    let mut jobs: Vec<(usize, usize)> = spectral_pairs;
    for (idxs, ti) in &angular_groups {
        for i in idxs {
            jobs.push((*i, 0x8000_0000 | ti));
        }
    }
    for (ei, ti) in jobs {
        let e = &entries[ei];
        let (t, env_idx) = if ti & 0x8000_0000 == 0 {
            (
                (
                    &set.spectral[ti].spectral,
                    &set.spectral[ti].polarization,
                    set.spectral[ti].phase,
                    set.spectral[ti].weight,
                    set.spectral[ti].stokes_input,
                ),
                env_of(
                    set.spectral[ti].environment.as_ref(),
                    &format!("spectral[{ti}]"),
                )?,
            )
        } else {
            let ai = ti & 0x7fff_ffff;
            let a = &set.angular[ai];
            (
                (
                    &a.spectral,
                    &a.polarization,
                    a.phase,
                    a.weight,
                    a.stokes_input,
                ),
                env_of(a.environment.as_ref(), &format!("angular[{ai}]"))?,
            )
        };
        let curve = curve_id(t.0, t.1)?;
        let ki = get_key(&mut spec, e.angle, &curve);
        let mut nf = e.norm_factor;
        let diff = differential(t.0);
        let ret = retardance(t.0);
        let rat = ratio(t.0).map(|(_, f)| f);
        if t.2 && rat.is_some() {
            return Err(format!(
                "spectral={:?} is an intensity ratio: it has no phase; drop phase=True.",
                t.0
            ));
        }
        let disp = dispersion(t.0).map(|(_, n)| n);
        let sto = stokes_demand(t.0, t.4, t.2)?;
        if !t.2 && phase_only(t.0) {
            let what = if diff.is_some() {
                "differential-phase"
            } else if disp.is_some() {
                "a phase dispersion"
            } else {
                "a retardance"
            };
            return Err(format!("spectral={:?} is {what}: pass phase=True.", t.0));
        }
        // Delta labels are a constant offset of retardance, folded into the
        // targets and wrapped back to [-pi, pi] (the residual's own wrap).
        let offset = ret.map_or(0.0, |(_, o)| o);
        let shift = |x: f64| {
            if offset == 0.0 {
                return x;
            }
            let y = x + offset;
            y - std::f64::consts::TAU * (y / std::f64::consts::TAU).round()
        };
        let (norm, band, mode, out_nf) = if t.2 {
            nf = nf.max(1e-300);
            // Dispersion is a derivative in fs^n, not an angle: linear, no wrap.
            let mode = if disp.is_some() { "linear" } else { "phase" };
            (
                e.targets.iter().map(|x| shift(x / nf)).collect(),
                e.band.iter().map(|x| x / nf).collect(),
                mode.to_string(),
                1.0,
            )
        } else {
            (e.targets.clone(), e.band.clone(), e.mode.clone(), nf)
        };
        let kind = ConstraintKind::from_str(&e.kind)
            .ok_or_else(|| format!("Invalid kind {:?}", e.kind))?;
        let transform =
            SimTransform::from_str(&mode).ok_or_else(|| format!("Invalid transform {mode:?}"))?;
        // W4: the entry's point weights. A spectral entry has the target's
        // grid in the target's order (the join above checked it point by
        // point); an angular entry is one angle of its target.
        let point_weights: Vec<f64> = if ti & 0x8000_0000 == 0 {
            spectral_pw[ti].clone()
        } else {
            let ai = ti & 0x7fff_ffff;
            let pw = &angular_pw[ai];
            if pw.is_empty() {
                Vec::new()
            } else {
                let j = set.angular[ai]
                    .angles
                    .iter()
                    .position(|a| *a == e.angle)
                    .expect("an angular entry is keyed by one of its target's angles");
                vec![pw[j]]
            }
        };
        spec.add_target(MeritTarget {
            key_idx: ki,
            env_idx,
            wavelengths: Arc::from(e.wavelengths.as_slice()),
            kind,
            transform,
            norm_factor: out_nf,
            normalized_targets: Arc::from(norm),
            tolerances: Arc::from(e.tolerances.as_slice()),
            band: Arc::from(band),
            phase: t.2,
            differential_passes: diff.map(|(_, _, p)| p),
            retardance: ret.is_some(),
            ratio: rat,
            dispersion: disp,
            stokes: sto,
            point_weights: Arc::from(point_weights),
            weight: t.3,
            count_norm: e.count_norm,
            integral: e.integral,
        })
        .map_err(|e| format!("compile_merit_spec: {e}"))?;
    }
    // Color demands (after spectral/angular — same key registry, so a color
    // demand on a shared (angle, curve) group dedupes by content).
    // Full validation first (curve vocabulary included): the get_key expect
    // below is provably safe afterwards.
    for (ci, t) in set.color.iter().enumerate() {
        let mut demand = check_color_demand(t)?;
        let ki = get_key(&mut spec, t.angle, &t.curve);
        demand.key_idx = ki;
        demand.env_idx = env_of(t.environment.as_ref(), &format!("color[{ci}]"))?;
        spec.add_color_demand(demand)
            .map_err(|e| format!("compile_merit_spec: {e}"))?;
    }
    Ok(spec)
}

// ---------------------------------------------------------------------------
// Tests (standalone: no Python)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::smatrix::angle::{Radians, deg, degs};

    /// Empty target set - the tests above spread it and state only the
    /// fields they actually vary.
    fn base_set() -> TargetSet {
        TargetSet {
            environments: vec![],
            spectral: vec![],
            angular: vec![],
            color: vec![],
            cache_size: 128,
            tolerance_floor: 1e-12,
            weight_profiles: BTreeMap::new(),
        }
    }

    fn spec_target() -> SpectralTarget {
        SpectralTarget {
            environment: None,
            wavelengths: vec![500.0, 600.0],
            values: vec![0.05, 0.05],
            tolerances: vec![0.01, 0.01],
            angle: Radians::ZERO,
            polarization: "s".to_string(),
            spectral: "R".to_string(),
            kind: "e".to_string(),
            normalization_mode: "auto".to_string(),
            band: None,
            phase: false,
            weight: 1.0,
            normalize_count: false,
            weights: None,
            weight_profile: None,
            integral: false,
            stokes_input: None,
        }
    }

    /// F2.1: an untagged demand is environment 0, a tagged one is the
    /// environment it names, and a typo refuses instead of scoring
    /// against the wrong surroundings.
    #[test]
    fn demand_environment_tags_resolve_and_refuse() {
        let tagged = |env: Option<&str>, angle: f64| SpectralTarget {
            environment: env.map(str::to_string),
            angle: deg(angle),
            ..spec_target()
        };

        // No roster: untagged and "default" both land on 0; anything
        // else refuses naming the demand and what does exist.
        let set = TargetSet {
            spectral: vec![tagged(None, 0.0), tagged(Some("default"), 10.0)],
            ..base_set()
        };
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.n_envs(), 1);
        assert!(spec.targets().iter().all(|t| t.env_idx == 0));

        let set = TargetSet {
            spectral: vec![tagged(Some("bare"), 0.0)],
            ..base_set()
        };
        let e = compile_merit_spec(&set).unwrap_err();
        assert!(e.contains("spectral[0]"), "{e}");
        assert!(e.contains("\"bare\""), "{e}");
        assert!(e.contains("\"default\""), "{e}");

        // With a roster the tag routes, and the untagged demand still
        // means the first environment - which is what keeps every
        // pre-F2.1 target set meaningful without an edit.
        let set = TargetSet {
            environments: vec!["bare".to_string(), "laminated".to_string()],
            spectral: vec![
                tagged(Some("laminated"), 0.0),
                tagged(None, 10.0),
                tagged(Some("bare"), 20.0),
            ],
            ..base_set()
        };
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.n_envs(), 2);
        let by_angle: Vec<(f64, u32)> = spec
            .targets()
            .iter()
            .map(|t| {
                (
                    spec.keys()[t.key_idx as usize].angle.to_degrees(),
                    t.env_idx,
                )
            })
            .collect();
        assert!(by_angle.contains(&(0.0, 1)), "{by_angle:?}");
        assert!(by_angle.contains(&(10.0, 0)), "{by_angle:?}");
        assert!(by_angle.contains(&(20.0, 0)), "{by_angle:?}");

        let set = TargetSet {
            environments: vec!["bare".to_string(), "laminated".to_string()],
            spectral: vec![tagged(Some("laminate"), 0.0)],
            ..base_set()
        };
        let e = compile_merit_spec(&set).unwrap_err();
        assert!(e.contains("\"laminate\""), "{e}");
        assert!(e.contains("\"bare\", \"laminated\""), "{e}");
    }

    /// A duplicate roster entry would make `resolve_env` silently pick
    /// the first - the same quiet wrong-surroundings result the unknown
    /// tag refusal exists to prevent.
    #[test]
    fn roster_refuses_duplicate_and_empty_names() {
        let dup = TargetSet {
            environments: vec!["a".to_string(), "a".to_string()],
            spectral: vec![spec_target()],
            ..base_set()
        };
        let e = compile_merit_spec(&dup).unwrap_err();
        assert!(e.contains("duplicate name") && e.contains("\"a\""), "{e}");

        let empty = TargetSet {
            environments: vec![String::new()],
            spectral: vec![spec_target()],
            ..base_set()
        };
        let e = compile_merit_spec(&empty).unwrap_err();
        assert!(e.contains("non-empty"), "{e}");
    }

    /// The bookkeeping is made unrepresentable rather than merely
    /// correct: a demand cannot name an environment the spec does not
    /// have, in either order of operations.
    #[test]
    fn a_demand_cannot_outlive_its_environment() {
        let mut spec = MeritSpec::new();
        let ki = spec.add_key(MeritKey {
            angle: Radians::ZERO,
            curve: CurveId::Rs,
        }) as u32;
        let mut t = MeritTarget {
            key_idx: ki,
            env_idx: 1,
            wavelengths: Arc::from([500.0].as_slice()),
            kind: ConstraintKind::Exact,
            transform: SimTransform::Linear,
            norm_factor: 1.0,
            normalized_targets: Arc::from([0.0].as_slice()),
            tolerances: Arc::from([0.01].as_slice()),
            band: Arc::from([].as_slice()),
            phase: false,
            differential_passes: None,
            retardance: false,
            ratio: None,
            dispersion: None,
            stokes: None,
            point_weights: Vec::new().into(),
            weight: 1.0,
            count_norm: None,
            integral: false,
        };
        let e = spec.add_target(t.clone()).unwrap_err();
        assert!(
            e.contains("env_idx=1") && e.contains("1 environment"),
            "{e}"
        );

        spec.set_n_envs(2).unwrap();
        spec.add_target(t.clone()).unwrap();
        let e = spec.set_n_envs(1).unwrap_err();
        assert!(e.contains("orphan"), "{e}");

        // M7: a recorded roster IS the count, so the two cannot be made
        // to disagree from either side.
        spec.set_env_roster(&["bare".to_string(), "lam".to_string()])
            .unwrap();
        assert_eq!(spec.env_names(), ["bare", "lam"]);
        let e = spec.set_n_envs(3).unwrap_err();
        assert!(e.contains("contradicts") && e.contains("bare, lam"), "{e}");
        // Still 2: a refused declaration changed nothing.
        assert_eq!(spec.n_envs(), 2);
        assert!(spec.set_n_envs(0).unwrap_err().contains(">= 1"));

        t.env_idx = 0;
        spec.add_target(t).unwrap();
        assert_eq!(spec.n_envs(), 2);
    }

    /// M7: `compile_merit_spec` records the roster it resolved against —
    /// and records nothing when the caller named nothing.
    ///
    /// The second half is what makes the run door's name check additive.
    /// A `TargetSet` with no roster compiles against the synthetic
    /// `[DEFAULT_ENV]`; recording that would newly refuse every untagged
    /// single-environment request whose design environment is called
    /// something else, which is most of them.
    #[test]
    fn the_compile_records_a_written_roster_and_only_a_written_one() {
        let set = TargetSet {
            environments: vec!["bare".to_string(), "laminated".to_string()],
            spectral: vec![SpectralTarget {
                environment: Some("laminated".to_string()),
                ..spec_target()
            }],
            ..base_set()
        };
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.env_names(), ["bare", "laminated"]);
        assert_eq!(spec.n_envs(), 2);

        let spec = compile_merit_spec(&base_set_with_one_target()).unwrap();
        assert!(spec.env_names().is_empty(), "{:?}", spec.env_names());
        assert_eq!(spec.n_envs(), 1);

        // And the accessor refuses by hand what the compile refuses
        // upstream: an empty roster, an empty name, a duplicate.
        let mut spec = MeritSpec::new();
        assert!(spec.set_env_roster(&[]).unwrap_err().contains("non-empty"));
        assert!(
            spec.set_env_roster(&["".to_string()])
                .unwrap_err()
                .contains("roster[0]")
        );
        let e = spec
            .set_env_roster(&["a".to_string(), "a".to_string()])
            .unwrap_err();
        assert!(e.contains("duplicate") && e.contains("\"a\""), "{e}");
        assert!(spec.env_names().is_empty(), "a refusal recorded a roster");
    }

    /// One demand, no roster: the shortest set that compiles.
    fn base_set_with_one_target() -> TargetSet {
        TargetSet {
            spectral: vec![spec_target()],
            ..base_set()
        }
    }

    #[test]
    fn compiles_flat_spec() {
        let set = TargetSet {
            environments: vec![],
            spectral: vec![spec_target()],
            angular: vec![],
            color: vec![],
            cache_size: 128,
            tolerance_floor: 1e-12,
            weight_profiles: BTreeMap::new(),
        };
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.key_count(), 1);
        assert_eq!(spec.target_count(), 1);
    }

    /// `absolute` compiles to the linear transform with nf = 1 (raw
    /// tolerances), a misspelt mode refuses at parse, and `norm_warnings`
    /// flags exactly the R/T/A curves whose linear nf passes 20.
    #[test]
    fn absolute_mode_and_tightening_warnings() {
        use crate::smatrix::synthesis::merit::SimTransform;
        let low = |mode: &str| SpectralTarget {
            values: vec![0.0045, 0.0045],
            tolerances: vec![0.005, 0.005],
            normalization_mode: mode.to_string(),
            ..spec_target()
        };
        let set = |t: SpectralTarget| TargetSet {
            spectral: vec![t],
            ..base_set()
        };
        let spec = compile_merit_spec(&set(low("absolute"))).unwrap();
        let t = &spec.targets()[0];
        assert_eq!((t.transform, t.norm_factor), (SimTransform::Linear, 1.0));
        assert_eq!(&t.tolerances[..], &[0.005, 0.005]);
        let spec = compile_merit_spec(&set(low("auto"))).unwrap();
        assert_eq!(spec.targets()[0].norm_factor, 1.0);
        let spec = compile_merit_spec(&set(low("linear"))).unwrap();
        assert!((spec.targets()[0].norm_factor - 1.0 / 0.0045).abs() < 1e-9);

        assert!(norm_warnings(&set(low("absolute"))).is_empty());
        assert!(norm_warnings(&set(low("auto"))).is_empty());
        let w = norm_warnings(&set(low("linear")));
        assert_eq!(w.len(), 1);
        assert!(
            w[0].starts_with("spectral[0]: R ") && w[0].contains("222x"),
            "{w:?}"
        );
        // Phase demands drop their factor at compile: nothing to warn about.
        assert!(
            norm_warnings(&set(SpectralTarget {
                phase: true,
                ..low("linear")
            }))
            .is_empty()
        );
        assert!(norm_warnings(&set(spec_target())).is_empty());
        // Angular curves warn on their shared resolution.
        let ang = AngularTarget {
            wavelength: 550.0,
            angles: vec![Radians::ZERO, deg(30.0)],
            values: vec![0.002, 0.004],
            tolerances: vec![0.005, 0.005],
            polarization: "s".to_string(),
            spectral: "T".to_string(),
            kind: "b".to_string(),
            normalization_mode: "linear".to_string(),
            band: None,
            phase: false,
            weight: 1.0,
            normalize_count: false,
            integral: false,
            environment: None,
            weights: None,
            weight_profile: None,
            stokes_input: None,
        };
        let w = norm_warnings(&TargetSet {
            angular: vec![ang.clone()],
            ..base_set()
        });
        assert!(w.len() == 1 && w[0].starts_with("angular[0]: T "), "{w:?}");
        assert!(
            norm_warnings(&TargetSet {
                angular: vec![AngularTarget {
                    normalization_mode: "absolute".to_string(),
                    ..ang
                }],
                ..base_set()
            })
            .is_empty()
        );

        // A misspelt mode used to resolve as "auto"; it now refuses.
        let doc = serde_json::json!({"spectral": [{
            "wavelengths": [500.0], "values": [0.1], "tolerances": [0.01],
            "angle_deg": 0.0, "polarization": "s", "spectral": "R",
            "normalization_mode": "absolut"}]});
        let e = TargetSet::from_value(doc).unwrap_err();
        assert!(
            e.starts_with("spectral[0]: ") && e.contains("\"absolut\""),
            "{e}"
        );
        let mut bad = set(low("auto"));
        bad.spectral[0].normalization_mode = "relative".to_string();
        assert!(
            compile_merit_spec(&bad)
                .unwrap_err()
                .contains("\"relative\"")
        );
    }

    /// Stokes labels are forced linear (signed: never log), but `absolute`
    /// passes through.
    #[test]
    fn stokes_keeps_absolute() {
        let t = |mode: &str| SpectralTarget {
            spectral: "S1R".to_string(),
            polarization: "u".to_string(),
            stokes_input: Some([1.0, 0.0, 0.0]),
            values: vec![-1.0, 1.001],
            normalization_mode: mode.to_string(),
            ..spec_target()
        };
        let nf = |mode: &str| {
            compile_merit_spec(&TargetSet {
                spectral: vec![t(mode)],
                ..base_set()
            })
            .unwrap()
            .targets()[0]
                .norm_factor
        };
        assert_eq!(nf("absolute"), 1.0);
        assert_eq!(nf("auto"), 1.0 / 1.0005);
        assert_eq!(
            nf("log"),
            nf("auto"),
            "log on a Stokes label still reads linear"
        );
    }

    #[test]
    fn refuses_bad_targets() {
        let mut set = TargetSet {
            environments: vec![],
            spectral: vec![spec_target()],
            angular: vec![],
            color: vec![],
            cache_size: 128,
            tolerance_floor: 1e-12,
            weight_profiles: BTreeMap::new(),
        };
        set.spectral[0].weight = -1.0;
        assert!(compile_merit_spec(&set).is_err());
        set.spectral[0].weight = 1.0;
        set.spectral[0].integral = true;
        set.spectral[0].normalize_count = true;
        assert!(compile_merit_spec(&set).is_err());
        set.spectral[0].integral = false;
        set.spectral[0].normalize_count = false;
        set.spectral[0].spectral = "Nope".to_string();
        assert!(compile_merit_spec(&set).is_err());
    }

    #[test]
    fn curve_vocabulary_matches() {
        assert_eq!(curve_id("R", "s").unwrap(), "Rs");
        assert_eq!(curve_id("PDts", "s").unwrap(), "Ts");
        assert!(curve_id("PDts", "p").is_err());
        assert!(curve_id("Nope", "s").is_err());
        for (label, host) in [
            ("RetR", "Rp"),
            ("DeltaR", "Rp"),
            ("RetT", "Tp"),
            ("DeltaT", "Tp"),
        ] {
            assert_eq!(curve_id(label, "u").unwrap(), host);
            assert!(
                curve_id(label, "p")
                    .unwrap_err()
                    .contains("polarization=\"u\"")
            );
        }
    }

    /// W8a: the four retardance labels compile onto their p host with the
    /// retardance flag, raw radians, and the Delta offset folded into the
    /// targets (DeltaR = RetR - pi, wrapped; DeltaT = RetT). Without
    /// `phase=True` they refuse.
    /// W4: explicit weights, an inline profile and a named one all land as
    /// the same point weights; angular profiles read degrees; bad
    /// combinations refuse naming the target.
    #[test]
    fn point_weights_compile_from_every_source() {
        use serde_json::json;
        let wl = vec![400.0, 500.0, 600.0];
        let spectral = |extra: serde_json::Value| {
            let mut t = json!({
                "wavelengths": wl, "values": [0.1, 0.1, 0.1],
                "tolerances": [0.01, 0.01, 0.01], "angle_deg": 0.0,
                "polarization": "s", "spectral": "R",
            });
            t.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            t
        };
        let ramp = json!({"kind": "ramp", "lo": 400, "hi": 600, "w_lo": 1, "w_hi": 3});
        let compile =
            |doc: serde_json::Value| compile_merit_spec(&TargetSet::from_value(doc).unwrap());
        let pw = |doc| compile(doc).unwrap().targets()[0].point_weights.to_vec();
        let want = vec![1.0, 2.0, 3.0];
        assert_eq!(
            pw(json!({"spectral": [spectral(json!({"weights": want}))]})),
            want
        );
        assert_eq!(
            pw(json!({"spectral": [spectral(json!({"weight_profile": ramp}))]})),
            want
        );
        assert_eq!(
            pw(json!({
                "weight_profiles": {"emph": ramp},
                "spectral": [spectral(json!({"weight_profile": "emph"}))],
            })),
            want
        );
        assert!(pw(json!({"spectral": [spectral(json!({}))]})).is_empty());

        // An angular target evaluates its profile in degrees, one point
        // weight per single-angle frame.
        let angular = json!({"angular": [{
            "wavelength": 550.0, "angles_deg": [0.0, 30.0, 60.0],
            "values": [0.1, 0.1, 0.1], "tolerances": [0.01, 0.01, 0.01],
            "polarization": "s", "spectral": "R",
            "weight_profile": {"kind": "ramp", "lo": 0, "hi": 60, "w_lo": 1, "w_hi": 3},
        }]});
        let spec = compile(angular.clone()).unwrap();
        let mut got: Vec<(f64, f64)> = spec
            .targets()
            .iter()
            .map(|t| {
                (
                    spec.keys()[t.key_idx as usize].angle.to_degrees(),
                    t.point_weights[0],
                )
            })
            .collect();
        got.sort_by(|a, b| a.0.total_cmp(&b.0));
        for ((a, w), (wa, ww)) in got.iter().zip([(0.0, 1.0), (30.0, 2.0), (60.0, 3.0)]) {
            assert!((a - wa).abs() < 1e-9 && (w - ww).abs() < 1e-12, "{got:?}");
        }
        let mut integral = angular;
        integral["angular"][0]["integral"] = json!(true);
        assert!(compile(integral).unwrap_err().contains("integral angular"));

        for (doc, want) in [
            (
                json!({"spectral": [spectral(json!({"weights": want, "weight_profile": ramp}))]}),
                "not both",
            ),
            (
                json!({"spectral": [spectral(json!({"weight_profile": "nope"}))]}),
                "\"nope\" is not in weight_profiles",
            ),
            (
                json!({"spectral": [spectral(json!({"weights": [1.0, 2.0]}))]}),
                "shape",
            ),
            (
                json!({"spectral": [spectral(json!({"weights": [0.0, 0.0, 0.0]}))]}),
                "all zero",
            ),
            (
                json!({"weight_profiles": {"bad": {"kind": "constant", "value": -1}},
                       "spectral": []}),
                "weight_profiles[\"bad\"]",
            ),
        ] {
            let e = compile(doc).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
    }

    #[test]
    fn retardance_labels_compile() {
        use std::f64::consts::PI;
        let target = |label: &str, value: f64| SpectralTarget {
            spectral: label.to_string(),
            polarization: "u".to_string(),
            values: vec![value, value],
            phase: true,
            angle: deg(45.0),
            ..spec_target()
        };
        let cases = [
            ("RetR", 0.5, CurveId::Rp, 0.5),
            ("RetT", -1.0, CurveId::Tp, -1.0),
            ("DeltaT", 2.0, CurveId::Tp, 2.0),
            ("DeltaR", 0.5, CurveId::Rp, 0.5 - PI),
            ("DeltaR", -0.5, CurveId::Rp, PI - 0.5),
        ];
        for (label, value, host, want) in cases {
            let spec = compile_merit_spec(&TargetSet {
                spectral: vec![target(label, value)],
                ..base_set()
            })
            .unwrap();
            let t = &spec.targets()[0];
            assert_eq!(spec.keys()[t.key_idx as usize].curve, host, "{label}");
            assert!(t.retardance && t.phase && t.differential_passes.is_none());
            assert_eq!(t.transform, SimTransform::Phase);
            assert_eq!(t.norm_factor, 1.0);
            for &got in t.normalized_targets.iter() {
                assert!(
                    (got - want).abs() < 1e-12,
                    "{label} {value}: {got} vs {want}"
                );
            }
        }
        let err = compile_merit_spec(&TargetSet {
            spectral: vec![SpectralTarget {
                phase: false,
                ..target("RetT", 0.1)
            }],
            ..base_set()
        })
        .unwrap_err();
        assert!(
            err.contains("retardance") && err.contains("phase=True"),
            "{err}"
        );
    }

    #[test]
    fn intensity_ratio_labels_compile() {
        use crate::smatrix::synthesis::merit::IntensityRatio;
        let target = |label: &str, pol: &str| SpectralTarget {
            spectral: label.to_string(),
            polarization: pol.to_string(),
            angle: deg(45.0),
            ..spec_target()
        };
        let cases = [
            ("RatioR", CurveId::Rp, IntensityRatio::SOverP),
            ("RatioT", CurveId::Tp, IntensityRatio::SOverP),
            ("ExtR", CurveId::Rp, IntensityRatio::POverS),
            ("ExtT", CurveId::Tp, IntensityRatio::POverS),
            ("DiattR", CurveId::Rp, IntensityRatio::Diattenuation),
            ("DiattT", CurveId::Tp, IntensityRatio::Diattenuation),
            ("PsiR", CurveId::Rp, IntensityRatio::PsiR),
            ("PsiT", CurveId::Tp, IntensityRatio::PsiT),
        ];
        for (label, host, f) in cases {
            let spec = compile_merit_spec(&TargetSet {
                spectral: vec![target(label, "u")],
                ..base_set()
            })
            .unwrap();
            let t = &spec.targets()[0];
            assert_eq!(spec.keys()[t.key_idx as usize].curve, host, "{label}");
            assert_eq!(t.ratio, Some(f), "{label}");
            assert!(!t.phase && !t.retardance, "{label}");
            for pol in ["s", "p"] {
                let err = compile_merit_spec(&TargetSet {
                    spectral: vec![target(label, pol)],
                    ..base_set()
                })
                .unwrap_err();
                assert!(err.contains("\"u\""), "{label}/{pol}: {err}");
            }
        }
        let err = compile_merit_spec(&TargetSet {
            spectral: vec![SpectralTarget {
                phase: true,
                ..target("ExtR", "u")
            }],
            ..base_set()
        })
        .unwrap_err();
        assert!(
            err.contains("intensity ratio") && err.contains("phase"),
            "{err}"
        );
    }

    #[test]
    fn dispersion_labels_compile() {
        use crate::smatrix::synthesis::merit::SimTransform;
        let target = |label: &str, pol: &str, phase: bool| SpectralTarget {
            spectral: label.to_string(),
            polarization: pol.to_string(),
            angle: deg(45.0),
            phase,
            // fs^n values far from the phase range: no normalization, no wrap.
            values: vec![250.0; spec_target().values.len()],
            ..spec_target()
        };
        let cases = [
            ("GDR", "Rs", "Rp", 1),
            ("GDT", "Ts", "Tp", 1),
            ("GDDR", "Rs", "Rp", 2),
            ("GDDT", "Ts", "Tp", 2),
            ("TODR", "Rs", "Rp", 3),
            ("TODT", "Ts", "Tp", 3),
            ("FODR", "Rs", "Rp", 4),
            ("FODT", "Ts", "Tp", 4),
        ];
        for (label, host_s, host_p, order) in cases {
            for (pol, host) in [("s", host_s), ("p", host_p)] {
                let spec = compile_merit_spec(&TargetSet {
                    spectral: vec![target(label, pol, true)],
                    ..base_set()
                })
                .unwrap();
                let t = &spec.targets()[0];
                assert_eq!(
                    format!("{:?}", spec.keys()[t.key_idx as usize].curve),
                    host,
                    "{label}/{pol}"
                );
                assert_eq!(t.dispersion, Some(order), "{label}");
                assert!(t.phase && !t.retardance && t.ratio.is_none(), "{label}");
                assert_eq!(t.transform, SimTransform::Linear, "{label}");
                assert_eq!(t.norm_factor, 1.0, "{label}");
                assert!(t.normalized_targets.iter().all(|&x| x == 250.0), "{label}");
            }
            let err = compile_merit_spec(&TargetSet {
                spectral: vec![target(label, "u", true)],
                ..base_set()
            })
            .unwrap_err();
            assert!(err.contains("\"s\" or \"p\""), "{label}/u: {err}");
            let err = compile_merit_spec(&TargetSet {
                spectral: vec![target(label, "s", false)],
                ..base_set()
            })
            .unwrap_err();
            assert!(
                err.contains("dispersion") && err.contains("phase=True"),
                "{err}"
            );
        }
    }

    /// W8: the ten Stokes labels compile to a Stokes demand on the front p
    /// key with the target's input state, linear even when the values
    /// would pick log; they need polarization "u" and a `stokes_input`,
    /// refuse phase=True, and no other label takes an input.
    #[test]
    fn stokes_labels_compile() {
        use crate::smatrix::synthesis::merit::{SimTransform, StokesQuantity};
        use crate::spectralweave::targetweaver::is_stokes_label;
        let input = [0.3, -0.5, 0.6];
        let target = |label: &str, pol: &str, phase: bool, si: Option<[f64; 3]>| SpectralTarget {
            spectral: label.to_string(),
            polarization: pol.to_string(),
            angle: deg(45.0),
            phase,
            stokes_input: si,
            // A 1000x span: "auto" would resolve it to log.
            values: vec![0.001, 1.0],
            ..spec_target()
        };
        let compile = |t: SpectralTarget| {
            compile_merit_spec(&TargetSet {
                spectral: vec![t],
                ..base_set()
            })
        };
        for (label, host, q) in [
            ("S0R", "Rp", StokesQuantity::S0),
            ("S1R", "Rp", StokesQuantity::S1),
            ("S2R", "Rp", StokesQuantity::S2),
            ("S3R", "Rp", StokesQuantity::S3),
            ("DOPR", "Rp", StokesQuantity::Dop),
            ("S0T", "Tp", StokesQuantity::S0),
            ("S1T", "Tp", StokesQuantity::S1),
            ("S2T", "Tp", StokesQuantity::S2),
            ("S3T", "Tp", StokesQuantity::S3),
            ("DOPT", "Tp", StokesQuantity::Dop),
        ] {
            assert_eq!(stokes(label).is_some(), is_stokes_label(label), "{label}");
            let spec = compile(target(label, "u", false, Some(input))).unwrap();
            let t = &spec.targets()[0];
            assert_eq!(
                format!("{:?}", spec.keys()[t.key_idx as usize].curve),
                host,
                "{label}"
            );
            let sd = t.stokes.expect(label);
            assert_eq!((sd.quantity, sd.input), (q, input), "{label}");
            assert!(
                !t.phase && t.ratio.is_none() && t.dispersion.is_none(),
                "{label}"
            );
            assert_eq!(t.transform, SimTransform::Linear, "{label}");
            for (pol, phase, si, want) in [
                ("s", false, Some(input), "polarization=\"u\""),
                ("u", false, None, "needs stokes_input"),
                ("u", true, Some(input), "drop phase=True"),
                ("u", false, Some([1.0, 1.0, 0.0]), "|q| <= 1"),
            ] {
                let err = compile(target(label, pol, phase, si)).unwrap_err();
                assert!(err.contains(want), "{label}/{pol}: {err}");
            }
        }
        for label in ["R", "DiattR", "RetT", "S4R", "S1RB", "DOP"] {
            assert_eq!(stokes(label).is_some(), is_stokes_label(label), "{label}");
        }
        let err = compile(target("R", "s", false, Some(input))).unwrap_err();
        assert!(err.contains("takes no stokes_input"), "{err}");
    }

    fn color_target() -> ColorTargetJson {
        ColorTargetJson {
            environment: None,
            curve: "Ru".to_string(),
            angle: Radians::ZERO,
            illuminant: IllumJson::Table(IllumTable {
                wavelengths: vec![500.0, 600.0],
                values: vec![1.0, 1.0],
            }),
            observer: CmfJson::Table(CmfTable {
                wavelengths: vec![500.0, 600.0],
                xyz: vec![[0.10, 0.20, 0.05], [0.11, 0.21, 0.055]],
            }),
            quantity: "Lab".to_string(),
            reference: ReferenceJson::Valid(ColorReference::Triple([60.0, 10.0, -20.0])),
            reference_illuminant: None,
            distance: "DeltaE2000".to_string(),
            within: None,
            tolerances: None,
            tolerance: None,
            k_l: 1.0,
            k_c: 1.0,
            k_h: 1.0,
            weight: 1.0,
            wavelength_range: None,
            yi_cx: None,
            yi_cz: None,
            kind: "Exact".to_string(),
            transform: "linear".to_string(),
            integral: false,
            count_norm: None,
            phase: false,
            band: None,
        }
    }

    fn color_set() -> TargetSet {
        TargetSet {
            environments: vec![],
            spectral: vec![],
            angular: vec![],
            color: vec![color_target()],
            cache_size: 128,
            tolerance_floor: 1e-12,
            weight_profiles: BTreeMap::new(),
        }
    }

    #[test]
    fn resolves_and_records_the_white_reference_at_compile() {
        let mut set = color_set();
        let t = &mut set.color[0];
        t.quantity = "uv76".to_string();
        t.distance = "DeltaUV".to_string();
        t.reference = ReferenceJson::Other(serde_json::json!("white"));
        t.illuminant = IllumJson::Name("D65".to_string());
        t.observer = CmfJson::Name("1931_2deg".to_string());
        t.wavelength_range = Some([500.0, 520.0]);
        let spec = compile_merit_spec(&set).unwrap();
        let d = &spec.color_demands()[0];
        assert!(d.reference_is_white);
        let ColorReference::Pair([u, v]) = d.reference else {
            panic!("expected numeric chromaticity pair");
        };
        assert!((u - 0.1978).abs() < 1e-4);
        assert!((v - 0.4683).abs() < 1e-4);
        set.color[0].wavelength_range = None;
        assert_eq!(
            d.reference,
            check_color_demand(&set.color[0]).unwrap().reference
        );
    }

    #[test]
    fn a_reference_illuminant_does_not_change_the_sample_white() {
        let mut t = color_target();
        t.quantity = "uv76".to_string();
        t.distance = "DeltaUV".to_string();
        t.reference = ReferenceJson::Other(serde_json::json!("white"));
        let original = check_color_demand(&t).unwrap();
        t.reference_illuminant = Some(IllumJson::Table(IllumTable {
            wavelengths: vec![500.0, 600.0],
            values: vec![1.0, 3.0],
        }));
        let d = check_color_demand(&t).unwrap();
        assert_eq!(d.white, original.white);
        assert_eq!(d.illuminant, original.illuminant);
        assert_ne!(d.reference, original.reference);
        let x = 0.10 + 3.0 * 0.11;
        let y = 0.20 + 3.0 * 0.21;
        let z = 0.05 + 3.0 * 0.055;
        let denom = x + 15.0 * y + 3.0 * z;
        let ColorReference::Pair([u, v]) = d.reference else {
            panic!("expected numeric chromaticity pair");
        };
        assert!((u - 4.0 * x / denom).abs() < 1e-15);
        assert!((v - 9.0 * y / denom).abs() < 1e-15);
    }

    #[test]
    fn compiles_color_demand_and_dedupes_keys() {
        let mut set = color_set();
        // Same (angle, curve) group as the color demand (R/u -> Ru): one key.
        let mut st = spec_target();
        st.polarization = "u".to_string();
        set.spectral.push(st);
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.key_count(), 1);
        assert_eq!(spec.target_count(), 1);
        assert_eq!(spec.color_demands().len(), 1);
        assert_eq!(spec.n_residuals(), 2 + 1);
    }

    #[test]
    fn color_refusals_name_both_sides() {
        let bad = |f: &dyn Fn(&mut ColorTargetJson)| {
            let mut set = color_set();
            f(&mut set.color[0]);
            compile_merit_spec(&set).unwrap_err()
        };
        assert!(bad(&|t| t.curve = "Nope".to_string()).contains("front R/T"));
        assert!(bad(&|t| t.curve = "As".to_string()).contains("front R/T"));
        assert!(bad(&|t| t.curve = "RBs".to_string()).contains("back-incidence"));
        assert!(bad(&|t| t.kind = "e".to_string()).contains("Exact"));
        assert!(bad(&|t| t.transform = "log".to_string()).contains("linear"));
        assert!(bad(&|t| t.integral = true).contains("integral"));
        assert!(bad(&|t| t.count_norm = Some(2.0)).contains("count_norm"));
        assert!(bad(&|t| t.phase = true).contains("phase"));
        assert!(bad(&|t| t.band = Some(Band::Scalar(0.1))).contains("band"));
        assert!(bad(&|t| t.quantity = "Nope".to_string()).contains("unknown quantity"));
        assert!(bad(&|t| t.distance = "DIN99".to_string()).contains("unknown distance"));
        assert!(bad(&|t| t.quantity = "XyY".to_string()).contains("XyY"));
        assert!(
            bad(&|t| t.illuminant = IllumJson::Name("F2".to_string()))
                .contains("unknown illuminant")
        );
        assert!(
            bad(&|t| t.observer = CmfJson::Name("1964_10deg".to_string()))
                .contains("unknown observer")
        );
        assert!(
            bad(&|t| t.reference = ReferenceJson::Valid(ColorReference::Scalar(1.0)))
                .contains("scalar reference")
        );
        assert!(bad(&|t| t.weight = -1.0).contains("weight"));
    }

    #[test]
    fn p2_quantities_compile_and_gate_pairs() {
        // LCh x DeltaE (ref converts to Lab), Oklab/Y x Channels compile;
        // Oklab x DeltaE and Y x DeltaE refuse; Y x triple refuses (shape).
        let ok = |q: &str, r: ReferenceJson, d: &str| {
            let mut set = color_set();
            set.color[0].quantity = q.to_string();
            set.color[0].reference = r;
            set.color[0].distance = d.to_string();
            compile_merit_spec(&set)
        };
        assert!(
            ok(
                "LCh",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Triple([
                        60.0, 20.0, 100.0
                    ])
                ),
                "DeltaE2000"
            )
            .is_ok()
        );
        assert!(
            ok(
                "LCh",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Triple([
                        60.0, 20.0, 100.0
                    ])
                ),
                "Channels"
            )
            .is_ok()
        );
        assert!(
            ok(
                "Oklab",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Triple([
                        0.5, 0.01, 0.02
                    ])
                ),
                "Channels"
            )
            .is_ok()
        );
        assert!(
            ok(
                "Y",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Scalar(0.5)
                ),
                "Channels"
            )
            .is_ok()
        );
        assert!(
            ok(
                "Oklab",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Triple([0.5, 0.0, 0.0])
                ),
                "DeltaE76"
            )
            .unwrap_err()
            .contains("Oklab")
        );
        assert!(
            ok(
                "Y",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Scalar(0.5)
                ),
                "DeltaE76"
            )
            .unwrap_err()
            .contains("'Y'")
        );
        assert!(
            ok(
                "Y",
                ReferenceJson::Valid(
                    crate::smatrix::synthesis::color_merit::ColorReference::Triple([0.5, 0.0, 0.0])
                ),
                "Channels"
            )
            .unwrap_err()
            .contains("scalar")
        );
    }

    #[test]
    fn coordinate_quantities_compile_channels_only() {
        for q in ["sRGB", "Luv", "XYZ"] {
            let mut set = color_set();
            set.color[0].quantity = q.to_string();
            set.color[0].distance = "Channels".to_string();
            assert!(compile_merit_spec(&set).is_ok(), "{q}");
            set.color[0].distance = "DeltaE76".to_string();
            assert!(
                compile_merit_spec(&set)
                    .unwrap_err()
                    .contains("take Channels"),
                "{q}"
            );
        }
    }

    #[test]
    fn wavelength_range_forwards_and_misshaped_is_loud() {
        // Forwards onto the demand (bitwise ride-through).
        let mut set = color_set();
        set.color[0].wavelength_range = Some([520.0, 550.0]);
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.color_demands()[0].wr, Some([520.0, 550.0]));
        // White stays full-range even when windowed (sample-only semantics).
        let full = compile_merit_spec(&color_set()).unwrap();
        assert_eq!(spec.color_demands()[0].white, full.color_demands()[0].white);
        // Reversed range refuses with a named message.
        let mut set = color_set();
        set.color[0].wavelength_range = Some([550.0, 520.0]);
        assert!(compile_merit_spec(&set).unwrap_err().contains("lo < hi"));
        // Wrong-length array fails deserialization LOUD (hard compile error —
        // generic serde length message, same precedent as every other typed
        // field; domain refusals like lo<hi above carry the names).
        let mut v = serde_json::to_value(color_set()).unwrap();
        v["color"][0]["wavelength_range"] = serde_json::json!([500.0, 520.0, 540.0]);
        assert!(TargetSet::from_value(v).unwrap_err().contains("length"));
    }

    #[test]
    fn index_quantities_compile_channels_only() {
        use crate::smatrix::synthesis::color_merit::ColorReference as CR;
        let ok = |q: &str, r: ReferenceJson| {
            let mut set = color_set();
            set.color[0].quantity = q.to_string();
            set.color[0].reference = r;
            set.color[0].distance = "Channels".to_string();
            compile_merit_spec(&set)
        };
        let t3 = ReferenceJson::Valid(CR::Triple([50.0, 5.0, 5.0]));
        assert!(ok("Din99", t3.clone()).is_ok());
        assert!(ok("White", ReferenceJson::Valid(CR::Pair([90.0, 2.0]))).is_ok());
        assert!(ok("Yellow", ReferenceJson::Valid(CR::Scalar(5.0))).is_ok());
        // Compat fires ahead of evaluation: shape-matched refs, DeltaE refused.
        let triple = ReferenceJson::Valid(CR::Triple([50.0, 5.0, 5.0]));
        let pair = ReferenceJson::Valid(CR::Pair([90.0, 2.0]));
        let scalar = ReferenceJson::Valid(CR::Scalar(5.0));
        for (q, r) in [("Din99", triple), ("White", pair), ("Yellow", scalar)] {
            let mut set = color_set();
            set.color[0].quantity = q.to_string();
            set.color[0].reference = r;
            set.color[0].distance = "DeltaE76".to_string();
            assert!(
                compile_merit_spec(&set).unwrap_err().contains("Channels"),
                "{q}"
            );
        }
        // Explicit E313 coefficients ride through the schema.
        let mut set = color_set();
        set.color[0].quantity = "Yellow".to_string();
        set.color[0].reference = ReferenceJson::Valid(CR::Scalar(5.0));
        set.color[0].distance = "Channels".to_string();
        set.color[0].yi_cx = Some(1.2769);
        set.color[0].yi_cz = Some(1.0592);
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(
            (spec.color_demands()[0].yi_cx, spec.color_demands()[0].yi_cz),
            (1.2769, 1.0592)
        );
    }

    #[test]
    fn domwl_pair_compiles_from_json() {
        // 2-array reference routes to Pair (untagged) and compiles; 3-array
        // and scalar refs refuse with the shape gate.
        let doc = serde_json::json!({
          "spectral": [], "angular": [],
          "color": [{
            "curve": "Rs", "angle_deg": 0.0,
            "illuminant": "D65", "observer": "1931_2deg",
            "quantity": "DomWl", "reference": [550.0, 0.9],
            "distance": "Channels",
          }],
        });
        let set = TargetSet::from_value(doc).unwrap();
        let spec = compile_merit_spec(&set).unwrap();
        assert_eq!(spec.color_demands().len(), 1);
        assert_eq!(spec.n_residuals(), 1);
    }

    #[test]
    fn color_json_shapes_refuse_loud() {
        // A non-3 reference array parses (Other catch-all) and refuses at
        // compile with the specified message — never a serde riddle.
        let doc = serde_json::json!({
          "spectral": [], "angular": [],
          "color": [{
            "curve": "Ru", "angle_deg": 0.0,
            "illuminant": "D65", "observer": "1931_2deg",
            "quantity": "Lab", "reference": [1.0, 2.0],
            "distance": "DeltaE2000",
          }],
        });
        let set = TargetSet::from_value(doc).unwrap();
        // A 2-array is a Pair (DomWl shape) — refused here by the shape gate.
        assert!(
            compile_merit_spec(&set)
                .unwrap_err()
                .contains("pair reference")
        );
        // A 4-array matches no shape: the Other catch-all names the triple.
        let doc4 = serde_json::json!({
          "spectral": [], "angular": [],
          "color": [{
            "curve": "Ru", "angle_deg": 0.0,
            "illuminant": "D65", "observer": "1931_2deg",
            "quantity": "Lab", "reference": [1.0, 2.0, 3.0, 4.0],
            "distance": "DeltaE2000",
          }],
        });
        let set4 = TargetSet::from_value(doc4).unwrap();
        assert!(
            compile_merit_spec(&set4)
                .unwrap_err()
                .contains("[3] triple")
        );
        // Unknown top-level keys still denied.
        assert!(TargetSet::from_value(serde_json::json!({"color": [], "bogus": 1})).is_err());
    }

    #[test]
    fn embedded_names_resolve_and_white_is_own() {
        use crate::smatrix::synthesis::color_merit::xyz_of_spectrum;
        let mut t = color_target();
        t.illuminant = IllumJson::Name("D65".to_string());
        t.observer = CmfJson::Name("1931_2deg".to_string());
        let set = TargetSet {
            environments: vec![],
            spectral: vec![],
            angular: vec![],
            color: vec![t],
            cache_size: 128,
            tolerance_floor: 1e-12,
            weight_profiles: BTreeMap::new(),
        };
        let spec = compile_merit_spec(&set).unwrap();
        let d = &spec.color_demands()[0];
        // Own-white rule: demand white == direct integration of the
        // illuminant on its native grid (bitwise — same inputs, same order).
        let dt = default_tables();
        let ones = vec![1.0; dt.illum_wl.len()];
        let white = xyz_of_spectrum(
            &ones,
            &dt.illum_wl,
            &dt.cmf_xyz,
            &dt.cmf_wl,
            &dt.illum,
            &dt.illum_wl,
            None,
        )
        .unwrap();
        assert_eq!(d.white, white);
    }

    #[test]
    fn target_json_names_the_angle_unit() {
        let spectral = |angle: serde_json::Value| {
            let mut t = serde_json::json!({
                "wavelengths": [500.0], "values": [0.5], "tolerances": [0.1],
                "polarization": "s", "spectral": "R",
            });
            for (k, v) in angle.as_object().unwrap() {
                t[k] = v.clone();
            }
            TargetSet::from_value(serde_json::json!({"spectral": [t]}))
        };
        let d = spectral(serde_json::json!({"angle_deg": 37.3})).unwrap();
        let r = spectral(serde_json::json!({"angle_rad": 37.3f64.to_radians()})).unwrap();
        assert_eq!(d.spectral[0].angle, Radians::from_degrees(37.3).unwrap());
        assert_eq!(d.spectral[0].angle, r.spectral[0].angle);
        for (doc, needle) in [
            (serde_json::json!({"angle": 30.0}), "no longer read"),
            (
                serde_json::json!({"angle_deg": 30.0, "angle_rad": 0.5}),
                "not both",
            ),
            (
                serde_json::json!({}),
                "exactly one of \"angle_deg\" or \"angle_rad\"",
            ),
            (serde_json::json!({"angle_rad": 30.0}), "30 rad"),
            (serde_json::json!({"angle_deg": 91.0}), "91 deg"),
        ] {
            let err = spectral(doc).unwrap_err();
            assert!(err.contains(needle), "{err}");
        }
        let ang = |grid: serde_json::Value| {
            let mut t = serde_json::json!({
                "wavelength": 500.0, "values": [0.5, 0.5], "tolerances": [0.1, 0.1],
                "polarization": "s", "spectral": "R",
            });
            for (k, v) in grid.as_object().unwrap() {
                t[k] = v.clone();
            }
            TargetSet::from_value(serde_json::json!({"angular": [t]}))
        };
        let a = ang(serde_json::json!({"angles_deg": [0.0, 45.0]})).unwrap();
        assert_eq!(a.angular[0].angles[1], Radians::from_degrees(45.0).unwrap());
        assert!(
            ang(serde_json::json!({"angles": [0.0]}))
                .unwrap_err()
                .contains("no longer read")
        );
        // Serialized sets carry radians and parse back unchanged.
        let text = serde_json::to_string(&d).unwrap();
        assert!(text.contains("\"angle_rad\""), "{text}");
        assert_eq!(
            TargetSet::from_json(&text).unwrap().spectral[0].angle,
            d.spectral[0].angle
        );
    }

    #[test]
    fn color_target_set_json_roundtrips() {
        // Serialize -> parse -> compile: same demands, same white (schema v1
        // carries color demands without loss).
        let set = color_set();
        let text = serde_json::to_string(&set).unwrap();
        let back = TargetSet::from_json(&text).unwrap();
        assert_eq!(back.color.len(), 1);
        let a = compile_merit_spec(&set).unwrap();
        let b = compile_merit_spec(&back).unwrap();
        assert_eq!(a.color_demands().len(), b.color_demands().len());
        assert_eq!(a.color_demands()[0].white, b.color_demands()[0].white);
        assert_eq!(a.n_residuals(), b.n_residuals());
    }
}
