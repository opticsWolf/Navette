// SPDX-License-Identifier: LGPL-3.0-or-later
//! One design layer: material name + geometry + flags.
//!
//! Mirrors `navette.structure.models.Layer` exactly (field names, defaults,
//! refinement rule, state keys). Differences are deliberate and tested:
//! - `sub_layer_count` is derived ([`Layer::sub_layer_count`]), never stored.
//! - `set_properties` returns its warnings instead of emitting them (the
//!   Python boundary re-emits via `warnings.warn`).
//! - Enum fields are typed; raw-int coercion is fail-closed
//!   (`try_from_i32`, never a default).
//!
//! All lengths in nanometres.

use std::collections::BTreeMap;
use std::fmt;

use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::structure::enums::{LayerType, RoughnessType};
use crate::structure::gradient::{GradientSpec, InhMode};
use crate::structure::validation::ValidationIssue;
use crate::structure::version::{
    SCHEMA_VERSION, check_schema_version, flip_grading, legacy_grading_sign,
};

/// Serialize a fieldless enum as its wire int (solver contract, not name).
pub(crate) fn ser_int<T: Copy + Into<i32>, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_i32((*v).into())
}

macro_rules! impl_serde_int {
    ($t:ty) => {
        impl From<$t> for i32 {
            fn from(v: $t) -> i32 {
                v as i32
            }
        }
        impl Serialize for $t {
            fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                crate::structure::layer::ser_int(self, s)
            }
        }
        impl<'de> Deserialize<'de> for $t {
            fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let v = i32::deserialize(d)?;
                Self::try_from_i32(v).map_err(serde::de::Error::custom)
            }
        }
    };
}

impl_serde_int!(crate::structure::enums::ErrorType);
impl_serde_int!(crate::structure::enums::RoughnessType);
impl_serde_int!(crate::structure::enums::ErrorMask);
impl_serde_int!(crate::structure::enums::LayerMask);
impl_serde_int!(crate::structure::enums::OptMask);
impl_serde_int!(crate::structure::enums::LayerType);
impl_serde_int!(crate::structure::enums::BlockKind);

/// One physical film: material (unresolved name), thickness [nm],
/// coherence/roughness/grading/interface flags, optimizer flags.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    /// Governing material name (resolved via provider at expansion).
    pub material: String,
    /// Film thickness [nm].
    pub thickness: f64,
    /// Coherent (`false` = incoherent intensity treatment).
    pub coherent: bool,
    /// Graded film (split into sub-layers for the solver).
    pub inhomogen: bool,
    /// Roughness form factor (solver contract).
    pub rough_type: RoughnessType,
    /// Grading strength: the signed peak-to-peak fractional swing of the
    /// complex index across the film, window (-2, 2). Rows run from the
    /// incidence side, so the first sub-layer carries `1 + d/2` and the
    /// last `1 - d/2`: positive `d` raises the index toward the outer
    /// surface (it rises as the film grows), negative `d` toward the
    /// substrate. This is the literature's sign, `d = (n_outer -
    /// n_substrate) / n_mean`; up to 0.8.1 it was the opposite, and states
    /// written before schema v3 are negated on read. The sub-layer
    /// refinement reads `|d|`.
    pub inh_delta: f64,
    /// Roughness rms sigma [nm].
    pub roughness: f64,
    /// Header interface slice emitted.
    pub interface: bool,
    /// Interface slice width [nm].
    pub interface_thickness: f64,
    /// Thickness optimizable.
    pub optimize: bool,
    /// Needle-insertion site.
    pub needle: bool,
    /// Design role (ambient/film/substrate markers delimit stacks).
    pub layer_type: LayerType,
    /// Mixture-gradient profile (F1.1). `None` = plain layer; when set,
    /// mutually exclusive with `inhomogen` (two profile engines, refused
    /// by validation). NOT yet part of the serialized state map: the
    /// state schema gains the key at F1.4's version bump, and no user
    /// can hold a gradient layer before F1.5's Python surface, so the
    /// temporary omission cannot lose user data.
    pub gradient: Option<GradientSpec>,
    /// Application mode of the legacy scaling drift (F1.3). `Fixed` is
    /// the default and byte-identical to every pre-F1.3 build.
    /// Serialized ADDITIVELY (only when `RateCapped`) - the PyO3
    /// constructor makes the mode user-reachable at this version, and
    /// the repo's own additive-key policy (types.py / test_roundtrip.py)
    /// covers old readers; F1.4's version bump then covers the
    /// newer-writer hazard for this key and `gradient` together.
    pub inh_mode: InhMode,
}

impl Default for Layer {
    /// Python `Layer()` defaults: 1 nm unnamed film, coherent, optimizable.
    fn default() -> Self {
        Self {
            material: String::new(),
            thickness: 1.0,
            coherent: true,
            inhomogen: false,
            rough_type: RoughnessType::None,
            inh_delta: 0.1,
            roughness: 0.0,
            interface: false,
            interface_thickness: 0.0,
            optimize: true,
            needle: true,
            layer_type: LayerType::Film,
            gradient: None,
            inh_mode: InhMode::Fixed,
        }
    }
}

impl Layer {
    /// Design film: `Layer::default()` with material + thickness set.
    pub fn film(thickness: f64, material: impl Into<String>) -> Self {
        Self {
            thickness,
            material: material.into(),
            ..Self::default()
        }
    }

    /// Solver sub-layer count (Python `_refine_layer_count`, transliterated
    /// exactly: `int(ceil(t^0.4) * factor) + 1`).
    ///
    /// Gradient exception (C3, review finding 6): a gradient-only layer
    /// reports 1 here even though it expands to 3+ rows — the gradient
    /// count rule needs the wavelength grid and both endpoint spectra,
    /// which a bare `Layer` does not have. The EMITTED count is the
    /// expansion's `gradient_sub_layer_count`; treat this getter's
    /// answer as the legacy (inhomogen) rule only. Whether it should
    /// return an honest sentinel instead is queued for F3.1's exposure
    /// re-audit (amendment 3, section 6).
    ///
    /// NOTE: `powf` may differ from NumPy's power by 1 ulp; `ceil` at exact
    /// integer boundaries would then disagree. The differential suite pins
    /// counts over randomized thicknesses — any boundary divergence fails
    /// loudly there, not silently here.
    pub fn sub_layer_count(&self) -> u32 {
        if self.inhomogen && self.thickness > 0.0 {
            // The magnitude: a reversed ramp needs as many rows as its twin.
            let factor = 1.0 + (self.delta_layer().abs() / 0.1) * 0.5;
            (self.thickness.powf(0.4).ceil() * factor) as u32 + 1
        } else {
            1
        }
    }

    /// The grading strength as a pure function of the layer thickness
    /// (F1.3/B6: the ONE source every reader consumes - emission, both
    /// row-count predictions, the advisory, the PyO3 getter - so a
    /// predicted count and an emitted count cannot diverge between
    /// modes). `Fixed` reads the authored `inh_delta`;
    /// `RateCapped` computes D2's `rate * t / ref`, bounded to
    /// `[-cap, cap]` so a negative rate saturates at the same strength as
    /// its positive twin. (`min` then `max` rather than `clamp`: a cap the
    /// gate has not seen yet must not panic.)
    pub fn delta_layer(&self) -> f64 {
        match self.inh_mode {
            InhMode::Fixed => self.inh_delta,
            InhMode::RateCapped {
                rate,
                ref_thickness,
                cap,
            } => (rate * self.thickness / ref_thickness).min(cap).max(-cap),
        }
    }

    /// Numeric sanity of the authored properties, as findings rather than a
    /// refusal — the caller decides what to do with them.
    ///
    /// This is the SINGLE SOURCE OF TRUTH for what a layer's numbers may be.
    /// Three doors use it: the PyO3 constructor and setters raise on any
    /// `Error` (so a bad value fails where it was written, not three calls
    /// later), [`crate::structure::structure::Structure::validate`] collects
    /// them, and the synthesis assembler checks each film it is handed. The
    /// flat-array solver surface is deliberately *not* a door — `ScatterMatrix`
    /// and the native `Solver` take raw arrays and stay permissive, as R3.1
    /// promised.
    ///
    /// `label` prefixes every message so each door can name itself:
    /// `Structure::validate` passes `"Layer 3 (TiO2)"` and keeps the exact
    /// wording it has always had (pinned by `validate_collects_like_python`);
    /// the constructor passes `"Layer"`.
    ///
    /// Non-finite values are refused rather than corrected throughout. There is
    /// no value a NaN was meant to be, and a NaN anywhere in the geometry turns
    /// every output NaN with nothing to point at.
    pub fn property_issues(&self, label: &str) -> Vec<ValidationIssue> {
        let mut issues = Vec::new();
        let bad = |m: String| ValidationIssue::error(format!("{label}: {m}"));
        let note = |m: String| ValidationIssue::warning(format!("{label}: {m}"));

        if !self.thickness.is_finite() {
            issues.push(bad(format!("Non-finite thickness {} nm.", self.thickness)));
        } else if self.thickness < 0.0 {
            issues.push(bad(format!("Negative thickness {} nm.", self.thickness)));
        }

        if !self.roughness.is_finite() {
            issues.push(bad(format!("Non-finite roughness {} nm.", self.roughness)));
        } else if self.roughness < 0.0 {
            // Not corrected to |sigma|: every roughness form factor squares it, so
            // a negative sigma is byte-identical to its positive twin and a sign
            // slip would never surface. Refusing is the only way the caller hears
            // about it. `Structure::validate` has refused this since it existed;
            // this moves the refusal to where the value is written.
            issues.push(bad(format!("Negative roughness {} nm.", self.roughness)));
        }

        if !self.interface_thickness.is_finite() {
            issues.push(bad(format!(
                "Non-finite interface thickness {} nm.",
                self.interface_thickness
            )));
        } else if self.interface_thickness < 0.0 {
            issues.push(bad(format!(
                "Negative interface thickness {} nm.",
                self.interface_thickness
            )));
        }
        // Overhang is LEGAL but suspicious: advisory, never blocking.
        if self.interface && self.interface_thickness >= self.thickness {
            issues.push(note(format!(
                "Interface thickness ({}) >= layer thickness ({}); clamped at expansion.",
                self.interface_thickness, self.thickness
            )));
        }

        // Grading strength. Expansion ramps the whole complex index by factors
        // `1 + d/2 ..= 1 - d/2`, so the physical window is (-2, 2). The sign is
        // the ramp's direction, `+d` rising toward the surface: real films grade
        // both ways (porous columnar growth lowers the index toward the top,
        // densification raises it).
        // Up to 0.8.1 a negative value was refused, because the refinement
        // read the signed delta and collapsed to one row; it now reads |d|.
        if !self.inh_delta.is_finite() {
            issues.push(bad(format!("Non-finite inh_delta {}.", self.inh_delta)));
        } else if self.inh_delta.abs() >= 2.0 {
            // Measured before this gate: inh_delta = 2.5 on a 2.35 + 0.05i film
            // put rows of n = -0.59, k = -0.0125 into the solver. Negative k is
            // gain — the layer amplifies. There is no correction worth making;
            // clamping to 1.99 only buys an index that grazes zero instead.
            // d <= -2 does the same at the other face.
            issues.push(bad(format!(
                "inh_delta {} is outside (-2, 2). The profile scales the complex index \
         by 1 + d/2 ..= 1 - d/2, so |d| >= 2 drives Re(n) through zero at one \
         face and flips the sign of k -- which is optical gain, not a graded film.",
                self.inh_delta
            )));
        } else if self.inhomogen && self.delta_layer() == 0.0 {
            // B6: the interpolated count is the mode-aware one, so the
            // message can never contradict the solver.
            issues.push(note(format!(
                "Graded layer with inh_delta 0 expands to {} identical sub-layers; \
         set inhomogen = false instead.",
                self.sub_layer_count()
            )));
        }

        // F1.3: the drift mode's own numbers, then the inert-mode note.
        for issue in self.inh_mode.issues() {
            let is_err = issue.is_error();
            let m = issue.message;
            issues.push(if is_err { bad(m) } else { note(m) });
        }
        if !self.inhomogen && matches!(self.inh_mode, InhMode::RateCapped { .. }) {
            issues.push(note(
                "inh_mode RateCapped has no effect while inhomogen is false; \
         set inhomogen = true (or drop the mode)."
                    .to_string(),
            ));
        }

        // Gradient profile (F1.1): the self-contained checks come from
        // the spec itself (one rule surface, N5); the provider-existence
        // check needs the provider and lives at the two provider doors.
        // An interlayer names no material: its template is checked with
        // stand-in endpoints (the neighbours fill them at expansion, where
        // the shape checks that need the neighbours run).
        let interlayer_template;
        let gradient = if self.layer_type == crate::structure::enums::LayerType::Interlayer {
            if self.inhomogen || self.interface || !self.coherent {
                issues.push(bad(
                    "An interlayer must be coherent, without inhomogen and without an \
                     interface slice."
                        .to_string(),
                ));
            }
            let mut g = self
                .gradient
                .clone()
                .unwrap_or_else(crate::structure::interlayer::default_interlayer_gradient);
            if g.material_a.is_empty() {
                g.material_a = "<upper neighbour>".to_string();
            }
            if g.material_b.is_empty() {
                g.material_b = "<lower neighbour>".to_string();
            }
            interlayer_template = Some(g);
            interlayer_template.as_ref()
        } else {
            self.gradient.as_ref()
        };
        if let Some(g) = gradient {
            for issue in g.issues() {
                let is_err = issue.is_error();
                let m = issue.message;
                issues.push(if is_err { bad(m) } else { note(m) });
            }
            // The two-profile-engines conflict needs the LAYER's own
            // inhomogen flag, so it runs here (F1.5: it is part of the
            // rule surface the Python constructor's gate runs, not
            // something first seen at expansion).
            if self.inhomogen
                && let Some(msg) = g.expansion_error(true)
            {
                issues.push(bad(msg));
            }
        }

        issues
    }

    /// Per-layer status vector indexed by `LayerMask` (ACTIVE always 1).
    pub fn mask(&self) -> [i32; 4] {
        [
            1,
            i32::from(self.coherent),
            i32::from(self.inhomogen),
            i32::from(self.rough_type != RoughnessType::None),
        ]
    }

    /// `(material, thickness)` pair (Python `__call__`).
    pub fn as_pair(&self) -> (&str, f64) {
        (self.material.as_str(), self.thickness)
    }

    /// Bulk-set known properties; unknown/read-only/bad-enum keys become
    /// returned warnings (Python emits them via `warnings.warn`).
    /// `sub_layer_count` is derived and read-only here.
    pub fn set_properties(&mut self, props: &BTreeMap<String, Value>) -> Vec<ValidationIssue> {
        let mut warnings = Vec::new();
        for (key, value) in props {
            let bad =
                |msg: String| ValidationIssue::warning(format!("Layer.set_properties: {msg}"));
            match key.as_str() {
                "material" => match value.as_str() {
                    Some(s) => self.material = s.to_string(),
                    None => warnings.push(bad("ignoring non-string 'material'.".to_string())),
                },
                "thickness" => match value.as_f64() {
                    Some(v) => self.thickness = v,
                    None => warnings.push(bad("ignoring non-numeric 'thickness'.".to_string())),
                },
                "coherent" => match value.as_bool() {
                    Some(v) => self.coherent = v,
                    None => warnings.push(bad("ignoring non-bool 'coherent'.".to_string())),
                },
                "inhomogen" => match value.as_bool() {
                    Some(v) => self.inhomogen = v,
                    None => warnings.push(bad("ignoring non-bool 'inhomogen'.".to_string())),
                },
                "inh_delta" => match value.as_f64() {
                    Some(v) => self.inh_delta = v,
                    None => warnings.push(bad("ignoring non-numeric 'inh_delta'.".to_string())),
                },
                "roughness" => match value.as_f64() {
                    Some(v) => self.roughness = v,
                    None => warnings.push(bad("ignoring non-numeric 'roughness'.".to_string())),
                },
                "interface" => match value.as_bool() {
                    Some(v) => self.interface = v,
                    None => warnings.push(bad("ignoring non-bool 'interface'.".to_string())),
                },
                "interface_thickness" => match value.as_f64() {
                    Some(v) => self.interface_thickness = v,
                    None => warnings.push(bad(
                        "ignoring non-numeric 'interface_thickness'.".to_string()
                    )),
                },
                "optimize" => match value.as_bool() {
                    Some(v) => self.optimize = v,
                    None => warnings.push(bad("ignoring non-bool 'optimize'.".to_string())),
                },
                "needle" => match value.as_bool() {
                    Some(v) => self.needle = v,
                    None => warnings.push(bad("ignoring non-bool 'needle'.".to_string())),
                },
                "rough_type" => match value.as_i64().map(|v| v as i32) {
                    Some(v) => match RoughnessType::try_from_i32(v) {
                        Ok(e) => self.rough_type = e,
                        Err(_) => warnings.push(bad(format!("unknown rough_type {v}; ignoring."))),
                    },
                    None => warnings.push(bad("ignoring non-integer 'rough_type'.".to_string())),
                },
                "layer_type" => match value.as_i64().map(|v| v as i32) {
                    Some(v) => match LayerType::try_from_i32(v) {
                        Ok(e) => self.layer_type = e,
                        Err(_) => warnings.push(bad(format!("unknown layer_type {v}; ignoring."))),
                    },
                    None => warnings.push(bad("ignoring non-integer 'layer_type'.".to_string())),
                },
                other => warnings.push(bad(format!("ignoring unknown attribute '{other}'."))),
            }
        }
        warnings
    }
}

impl fmt::Display for Layer {
    /// Python `__repr__` format, verbatim.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Layer(mat='{}', d={:.2}nm, rough={:.2}nm, opt={})",
            self.material,
            self.thickness,
            self.roughness,
            if self.optimize { "True" } else { "False" }
        )
    }
}

impl Serialize for Layer {
    /// Python `get_state` key-for-key (`material_name`, int enums, version).
    /// F1.3: `inh_mode` rides ADDITIVELY, only when `RateCapped` - the
    /// absence of the key means `Fixed` on read, so a layer without the
    /// mode serializes byte-identically to every pre-F1.3 build (the
    /// same only-when-present ethic F1.4 applies to `gradient`).
    /// F1.4: `gradient` rides the same way, only when `Some` - a stack
    /// with no gradient serializes byte-identically at v1 and v2 apart
    /// from the version tag (the plan's only-when-Some decision).
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let rate_capped = !matches!(self.inh_mode, InhMode::Fixed);
        let has_gradient = self.gradient.is_some();
        let mut m = s.serialize_map(Some(
            13 + usize::from(rate_capped) + usize::from(has_gradient),
        ))?;
        m.serialize_entry("schema_version", &SCHEMA_VERSION)?;
        m.serialize_entry("thickness", &self.thickness)?;
        m.serialize_entry("material_name", &self.material)?;
        m.serialize_entry("coherent", &self.coherent)?;
        m.serialize_entry("inhomogen", &self.inhomogen)?;
        m.serialize_entry("inh_delta", &self.inh_delta)?;
        m.serialize_entry("rough_type", &self.rough_type)?;
        m.serialize_entry("roughness", &self.roughness)?;
        m.serialize_entry("interface", &self.interface)?;
        m.serialize_entry("interface_thickness", &self.interface_thickness)?;
        m.serialize_entry("optimize", &self.optimize)?;
        m.serialize_entry("needle", &self.needle)?;
        m.serialize_entry("layer_type", &self.layer_type)?;
        if let Some(g) = &self.gradient {
            m.serialize_entry("gradient", g)?;
        }
        if rate_capped {
            m.serialize_entry("inh_mode", &self.inh_mode)?;
        }
        m.end()
    }
}

impl<'de> Deserialize<'de> for Layer {
    /// Python `from_state`: version-checked, unknown keys ignored.
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let map: BTreeMap<String, Value> = BTreeMap::deserialize(d)?;
        let found = map
            .get("schema_version")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        check_schema_version(found, "Layer").map_err(serde::de::Error::custom)?;
        // v3 flipped the grading sign; an older state is negated on read so
        // it keeps the profile it described.
        let legacy = legacy_grading_sign(found);
        let sign = |x: f64| if legacy { flip_grading(x) } else { x };
        let get = |k: &str| map.get(k).cloned().unwrap_or(Value::Null);
        let req_f = |k: &str| {
            get(k).as_f64().ok_or_else(|| {
                serde::de::Error::custom(format!("Layer: '{k}' missing/non-numeric"))
            })
        };
        let req_b = |k: &str| {
            get(k)
                .as_bool()
                .ok_or_else(|| serde::de::Error::custom(format!("Layer: '{k}' missing/non-bool")))
        };
        Ok(Self {
            material: map
                .get("material_name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    serde::de::Error::custom("Layer: 'material_name' missing/non-string")
                })?
                .to_string(),
            thickness: req_f("thickness")?,
            coherent: req_b("coherent")?,
            inhomogen: req_b("inhomogen")?,
            rough_type: match get("rough_type").as_i64().map(|v| v as i32) {
                Some(v) => RoughnessType::try_from_i32(v).map_err(serde::de::Error::custom)?,
                None => {
                    return Err(serde::de::Error::custom(
                        "Layer: 'rough_type' missing/non-integer",
                    ));
                }
            },
            inh_delta: sign(req_f("inh_delta")?),
            roughness: req_f("roughness")?,
            interface: req_b("interface")?,
            interface_thickness: req_f("interface_thickness")?,
            optimize: req_b("optimize")?,
            needle: req_b("needle")?,
            layer_type: match get("layer_type").as_i64().map(|v| v as i32) {
                Some(v) => LayerType::try_from_i32(v).map_err(serde::de::Error::custom)?,
                None => {
                    return Err(serde::de::Error::custom(
                        "Layer: 'layer_type' missing/non-integer",
                    ));
                }
            },
            // F1.4 (schema v2): the state carries `gradient` only when
            // the layer has one; absence means a plain layer. A v1 state
            // (no key at all) reads identically - the range gate lets it
            // through and the field reconstructs empty.
            gradient: match get("gradient") {
                Value::Null => None,
                v => Some(serde_json::from_value(v).map_err(|e| {
                    serde::de::Error::custom(format!("Layer: bad 'gradient': {e}"))
                })?),
            },
            // F1.3, additive: absent key = `Fixed` (every pre-F1.3
            // state reads unchanged); present = the tagged mode.
            inh_mode: match get("inh_mode") {
                Value::Null => InhMode::Fixed,
                v => match serde_json::from_value(v).map_err(serde::de::Error::custom)? {
                    InhMode::RateCapped {
                        rate,
                        ref_thickness,
                        cap,
                    } => InhMode::RateCapped {
                        rate: sign(rate),
                        ref_thickness,
                        cap,
                    },
                    mode => mode,
                },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Oracle twins (values captured from Python `Layer` live).
    #[test]
    fn refinement_counts_match_python() {
        let graded = |t: f64, d: f64| Layer {
            thickness: t,
            inh_delta: d,
            inhomogen: true,
            ..Layer::default()
        };
        assert_eq!(graded(50.0, 0.2).sub_layer_count(), 11);
        assert_eq!(graded(100.0, 0.1).sub_layer_count(), 11);
        assert_eq!(graded(57.0, 0.3).sub_layer_count(), 16);
        assert_eq!(graded(0.0, 0.1).sub_layer_count(), 1);
        assert_eq!(graded(1.0, 0.1).sub_layer_count(), 2);
        assert_eq!(graded(1000.0, 0.5).sub_layer_count(), 57);
        assert_eq!(graded(8.0, 0.0).sub_layer_count(), 4);
        assert_eq!(Layer::film(50.0, "TiO2").sub_layer_count(), 1);
    }

    #[test]
    fn mask_repr_pair_match_python() {
        let mut l = Layer::film(50.0, "TiO2");
        l.rough_type = RoughnessType::Step;
        l.roughness = 1.5;
        l.inhomogen = true;
        l.interface = true;
        assert_eq!(l.mask(), [1, 1, 1, 1]);
        assert_eq!(l.as_pair(), ("TiO2", 50.0));
        assert_eq!(
            l.to_string(),
            "Layer(mat='TiO2', d=50.00nm, rough=1.50nm, opt=True)"
        );
        let flat = Layer::film(50.0, "TiO2");
        assert_eq!(flat.mask(), [1, 1, 0, 0]);
    }

    #[test]
    fn state_round_trip_key_for_key() {
        let mut l = Layer::film(50.0, "TiO2");
        l.rough_type = RoughnessType::Step;
        l.roughness = 1.5;
        l.inhomogen = true;
        l.interface = true;
        let v = serde_json::to_value(&l).unwrap();
        let mut keys: Vec<_> = v.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            [
                "coherent",
                "inh_delta",
                "inhomogen",
                "interface",
                "interface_thickness",
                "layer_type",
                "material_name",
                "needle",
                "optimize",
                "rough_type",
                "roughness",
                "schema_version",
                "thickness"
            ]
        );
        assert_eq!(v["rough_type"], json!(2));
        assert_eq!(v["layer_type"], json!(1));
        // F1.4: the writer tags at the current version; a plain layer's
        // key set is UNCHANGED from the v1 list (only-when-Some).
        assert_eq!(v["schema_version"], json!(3));
        // Unknown keys ignored; version enforced.
        let mut with_bogus = v.clone();
        with_bogus["bogus"] = json!(1);
        let back: Layer = serde_json::from_value(with_bogus).unwrap();
        assert_eq!(back, l);
        let mut nover = v.clone();
        nover.as_object_mut().unwrap().remove("schema_version");
        assert!(serde_json::from_value::<Layer>(nover).is_err());
        let mut future = v.clone();
        future["schema_version"] = json!(999);
        assert!(serde_json::from_value::<Layer>(future).is_err());
        let mut bad_enum = v.clone();
        bad_enum["rough_type"] = json!(9);
        assert!(serde_json::from_value::<Layer>(bad_enum).is_err());
    }

    #[test]
    fn set_properties_warns_like_python() {
        let mut l = Layer::default();
        let mut props = BTreeMap::new();
        props.insert("thickness".to_string(), json!(25.0));
        props.insert("bogus".to_string(), json!(1));
        props.insert("rough_type".to_string(), json!(9));
        props.insert("sub_layer_count".to_string(), json!(99));
        let ws = l.set_properties(&props);
        assert_eq!(l.thickness, 25.0);
        assert_eq!(ws.len(), 3);
        assert!(ws.iter().all(|w| !w.is_error()));
    }

    #[test]
    fn property_issues_flags_each_bad_number_once() {
        let probe = |f: &dyn Fn(&mut Layer)| {
            let mut l = Layer::film(100.0, "TiO2");
            f(&mut l);
            l.property_issues("Layer")
        };
        let errs = |v: &[ValidationIssue]| -> Vec<String> {
            v.iter()
                .filter(|i| i.is_error())
                .map(|i| i.message.clone())
                .collect()
        };

        assert!(errs(&probe(&|l| l.thickness = -5.0))[0].contains("Negative thickness"));
        assert!(errs(&probe(&|l| l.thickness = f64::NAN))[0].contains("Non-finite thickness"));
        assert!(errs(&probe(&|l| l.roughness = -20.0))[0].contains("Negative roughness"));
        assert!(errs(&probe(&|l| l.interface_thickness = -2.0))[0].contains("Negative interface"));
        assert!(errs(&probe(&|l| l.inh_delta = 2.5))[0].contains("outside (-2, 2)"));
        assert!(errs(&probe(&|l| l.inh_delta = -2.5))[0].contains("outside (-2, 2)"));
        assert!(errs(&probe(&|l| l.inh_delta = f64::INFINITY))[0].contains("Non-finite inh_delta"));

        // +-2.0 are out, +-1.999 are in: the window is open on purpose (|d| = 2
        // drives Re(n) to zero at one face). A negative delta is a direction.
        assert_eq!(errs(&probe(&|l| l.inh_delta = 2.0)).len(), 1);
        assert_eq!(errs(&probe(&|l| l.inh_delta = -2.0)).len(), 1);
        assert!(errs(&probe(&|l| l.inh_delta = 1.999)).is_empty());
        assert!(errs(&probe(&|l| l.inh_delta = -1.999)).is_empty());
        assert!(errs(&probe(&|l| l.inh_delta = -0.2)).is_empty());

        // Advisory, never blocking.
        let overhang = probe(&|l| {
            l.interface = true;
            l.interface_thickness = 200.0;
        });
        assert!(errs(&overhang).is_empty());
        assert_eq!(overhang.len(), 1);
        let flat_grade = probe(&|l| {
            l.inhomogen = true;
            l.inh_delta = 0.0;
        });
        assert!(errs(&flat_grade).is_empty());
        assert_eq!(flat_grade.len(), 1);

        // Ordinary layers, and the zero-thickness half-spaces, say nothing.
        assert!(probe(&|_| {}).is_empty());
        assert!(probe(&|l| l.thickness = 0.0).is_empty());
        assert!(
            probe(&|l| {
                l.inhomogen = true;
                l.inh_delta = 0.2;
            })
            .is_empty()
        );
    }

    /// These messages cross into Python and land on a cp1252 console. An em
    /// dash there raises `UnicodeEncodeError` on a bare Windows terminal, so
    /// the rule is pinned here rather than left to review.
    #[test]
    fn every_issue_message_is_ascii() {
        let mut l = Layer::film(f64::NAN, "TiO2");
        l.roughness = f64::NAN;
        l.interface_thickness = -1.0;
        l.interface = true;
        l.inh_delta = -3.0;
        let mut all: Vec<ValidationIssue> = l.property_issues("Layer");
        for d in [2.5, 0.0, f64::NAN] {
            let mut g = Layer::film(100.0, "TiO2");
            g.inhomogen = true;
            g.inh_delta = d;
            all.extend(g.property_issues("Layer"));
        }
        assert!(
            all.len() >= 6,
            "the probe stopped covering the messages: {}",
            all.len()
        );
        for i in &all {
            assert!(i.message.is_ascii(), "non-ASCII in {:?}", i.message);
        }
    }

    /// B6 reader 4: the advisory's interpolated count agrees with the
    /// emitted rows (message-equality, not a row-count check). The
    /// advisory fires for a graded layer whose effective delta is 0 -
    /// the Fixed face of the condition, byte-identical to pre-F1.3.
    #[test]
    fn rate_capped_advisory_message_agrees_with_emission() {
        use crate::structure::expansion::{ExpandOptions, expand};
        use crate::structure::providers::{DictProvider, Entry};
        use num_complex::Complex64;
        use std::collections::HashMap;
        let mut l = Layer::film(50.0, "TiO2");
        l.inhomogen = true;
        l.inh_delta = 0.0; // the advisory condition
        let issues = l.property_issues("Layer");
        let note = issues
            .iter()
            .map(|i| i.message.as_str())
            .find(|m| m.contains("identical sub-layers"))
            .expect("the advisory must fire")
            .to_string();
        // The emitted count for the same layer.
        let mut entries = HashMap::new();
        entries.insert(
            "TiO2".to_string(),
            Entry::Array(vec![Complex64::new(2.35, 0.0), Complex64::new(2.33, 0.0)]),
        );
        let p = DictProvider::with_grid(entries, vec![1000.0, 1500.0]).unwrap();
        let (sa, spans) = expand(
            &[(l.clone(), false)],
            &p,
            &[1000.0, 1500.0],
            &HashMap::new(),
            ExpandOptions::deterministic(),
        )
        .unwrap();
        let emitted = spans[0].end - spans[0].start;
        // Parse the count out of the message and compare BOTH ways.
        let digits: String = note.chars().filter(|c| c.is_ascii_digit()).collect();
        let said: usize = digits.parse().unwrap();
        assert_eq!(said, l.sub_layer_count() as usize, "message == prediction");
        assert_eq!(said, emitted, "message == emission ({})", sa.n_rows());
    }

    #[test]
    fn defaults_match_python_ctor() {
        let l = Layer::default();
        assert_eq!(l.thickness, 1.0);
        assert_eq!(l.material, "");
        assert!(l.coherent && l.optimize && l.needle);
        assert!(!l.inhomogen && !l.interface);
        assert_eq!(l.inh_delta, 0.1);
        assert_eq!(l.layer_type, LayerType::Film);
        assert_eq!(l.sub_layer_count(), 1);
        assert_eq!(l.inh_mode, InhMode::Fixed);
    }

    // ------------------------------------------------------------------
    // F1.3 - InhMode::RateCapped
    // ------------------------------------------------------------------

    /// The delta formula against the hand-computed `min(rate*t/ref, cap)`
    /// over a thickness sweep, with the saturation knee exact, and the
    /// double-thickness-doubles-the-delta property below the cap.
    #[test]
    fn rate_capped_delta_layer_matches_hand_computed() {
        let mk = |t: f64| Layer {
            thickness: t,
            inhomogen: true,
            inh_mode: InhMode::RateCapped {
                rate: 0.05,
                ref_thickness: 100.0,
                cap: 0.3,
            },
            ..Layer::default()
        };
        // The knee sits at t = cap * ref / rate = 600 nm.
        let oracle = |t: f64| (0.05 * t / 100.0).min(0.3);
        for t in [10.0, 25.0, 50.0, 100.0, 300.0, 599.0, 600.0, 900.0] {
            assert_eq!(mk(t).delta_layer(), oracle(t), "t = {t}");
        }
        // Double the thickness below the cap: double the delta.
        assert_eq!(mk(100.0).delta_layer() * 2.0, mk(200.0).delta_layer());
        // The knee is exact: at t = 600 the delta IS the cap.
        assert_eq!(mk(600.0).delta_layer(), 0.3);
        assert_eq!(mk(1200.0).delta_layer(), 0.3, "saturated");
        // A negative rate inverts the direction and mirrors the positive
        // side exactly: same magnitude below the knee, the same cap past it.
        let neg = |t: f64| Layer {
            thickness: t,
            inhomogen: true,
            inh_mode: InhMode::RateCapped {
                rate: -0.05,
                ref_thickness: 100.0,
                cap: 0.3,
            },
            ..Layer::default()
        };
        for t in [10.0, 100.0, 400.0, 600.0, 1200.0] {
            assert_eq!(neg(t).delta_layer(), -oracle(t), "t = {t}");
        }
    }

    /// The refinement reads the magnitude: a reversed ramp gets exactly the
    /// rows of its positive twin, in both modes. Up to 0.8.1 the signed
    /// delta drove the factor to zero and the film solved flat (-0.05/100 nm
    /// at 400 nm: one row against 23).
    #[test]
    fn a_reversed_ramp_is_refined_like_its_twin() {
        for t in [50.0, 200.0, 400.0, 1000.0] {
            for d in [0.05, 0.2, 1.5] {
                let mk = |d: f64| Layer {
                    thickness: t,
                    inhomogen: true,
                    inh_delta: d,
                    ..Layer::default()
                };
                assert_eq!(
                    mk(-d).sub_layer_count(),
                    mk(d).sub_layer_count(),
                    "t {t} d {d}"
                );
                assert!(mk(-d).sub_layer_count() > 1);
            }
            let rc = |rate: f64| Layer {
                thickness: t,
                inhomogen: true,
                inh_mode: InhMode::RateCapped {
                    rate,
                    ref_thickness: 100.0,
                    cap: 0.3,
                },
                ..Layer::default()
            };
            assert_eq!(
                rc(-0.05).sub_layer_count(),
                rc(0.05).sub_layer_count(),
                "t {t}"
            );
        }
    }

    /// The mode's refusals surface in `property_issues` (the one rule
    /// surface), and the inert-mode note fires while inhomogen is off.
    #[test]
    fn rate_capped_validation_findings() {
        let probe = |l: Layer| l.property_issues("Layer");
        let errs = |v: &[ValidationIssue]| -> Vec<String> {
            v.iter()
                .filter(|i| i.is_error())
                .map(|i| i.message.clone())
                .collect()
        };
        let mut l = Layer::film(100.0, "TiO2");
        l.inh_mode = InhMode::RateCapped {
            rate: f64::NAN,
            ref_thickness: 100.0,
            cap: 0.3,
        };
        assert!(errs(&probe(l)).iter().any(|m| m.contains("rate")));
        let mut l = Layer::film(100.0, "TiO2");
        l.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 0.0,
            cap: 0.3,
        };
        assert!(errs(&probe(l)).iter().any(|m| m.contains("ref_thickness")));
        let mut l = Layer::film(100.0, "TiO2");
        l.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 100.0,
            cap: 1.5,
        };
        assert!(errs(&probe(l)).iter().any(|m| m.contains("cap")));
        // Inert-mode note (warning, not error).
        let mut l = Layer::film(100.0, "TiO2");
        l.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 100.0,
            cap: 0.3,
        };
        let iss = probe(l);
        assert!(errs(&iss).is_empty());
        assert_eq!(iss.len(), 1);
        assert!(iss[0].message.contains("no effect"));
        // Fixed + inhomogen: silent, exactly as before.
        let mut l = Layer::film(100.0, "TiO2");
        l.inhomogen = true;
        assert!(probe(l).is_empty());
    }

    /// The serialized state carries `inh_mode` only when `RateCapped`
    /// (the additive-key policy): a Fixed layer's key set is the 13-key
    /// pre-F1.3 set, byte-identical; a RateCapped layer gains the key
    /// and round-trips it.
    #[test]
    fn inh_mode_state_is_additive_and_only_when_rate_capped() {
        let fixed = Layer::film(50.0, "TiO2");
        let v = serde_json::to_value(&fixed).unwrap();
        assert!(!v.as_object().unwrap().contains_key("inh_mode"));
        let back: Layer = serde_json::from_value(v).unwrap();
        assert_eq!(back, fixed);

        let mut capped = Layer::film(50.0, "TiO2");
        capped.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 100.0,
            cap: 0.3,
        };
        let v = serde_json::to_value(&capped).unwrap();
        assert!(v["inh_mode"]["RateCapped"]["rate"] == serde_json::json!(0.05));
        let back: Layer = serde_json::from_value(v).unwrap();
        assert_eq!(back, capped);
    }

    /// v3 flipped the grading sign: a v1/v2 state's `inh_delta` and
    /// `RateCapped` rate are negated on read (same film, new sign), a v3
    /// state reads as written, and an ungraded legacy state stays `+0.0`.
    #[test]
    fn a_pre_v3_state_keeps_its_grading_direction() {
        let mut l = Layer::film(50.0, "TiO2");
        l.inhomogen = true;
        l.inh_delta = 0.2;
        l.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 100.0,
            cap: 0.3,
        };
        let v3 = serde_json::to_value(&l).unwrap();
        assert_eq!(serde_json::from_value::<Layer>(v3.clone()).unwrap(), l);
        for old in [1, 2] {
            let mut v = v3.clone();
            v["schema_version"] = json!(old);
            let back: Layer = serde_json::from_value(v).unwrap();
            assert_eq!(back.inh_delta, -0.2, "v{old}");
            assert_eq!(
                back.inh_mode,
                InhMode::RateCapped {
                    rate: -0.05,
                    ref_thickness: 100.0,
                    cap: 0.3,
                },
                "v{old}"
            );
        }
        let mut flat = Layer::film(50.0, "TiO2");
        flat.inh_delta = 0.0;
        let mut plain = serde_json::to_value(&flat).unwrap();
        plain["schema_version"] = json!(2);
        let back: Layer = serde_json::from_value(plain).unwrap();
        assert!(back.inh_delta == 0.0 && back.inh_delta.is_sign_positive());
    }

    /// F1.4: the state carries `gradient` only when the layer has one
    /// (the same additive-key policy as `inh_mode`), a v1-shaped state
    /// (no key at all, version tag 1) reads as a plain layer under the
    /// range gate, and the nested `GradientSpec` key set is pinned -
    /// a nested object would otherwise have weaker protection than
    /// every top-level key.
    #[test]
    fn gradient_state_is_additive_v1_states_still_read() {
        use crate::structure::gradient::GradientSpec;

        // A plain layer: no gradient key, byte-identical to the v1 set.
        let plain = Layer::film(50.0, "TiO2");
        let v = serde_json::to_value(&plain).unwrap();
        assert!(!v.as_object().unwrap().contains_key("gradient"));

        // A v1-shaped state (tag 1, no gradient key) still reads, with its
        // (default, ungraded) inh_delta negated like any pre-v3 grading.
        let mut v1 = v.clone();
        v1["schema_version"] = json!(1);
        let back: Layer = serde_json::from_value(v1).unwrap();
        assert_eq!(
            back,
            Layer {
                inh_delta: -plain.inh_delta,
                ..plain.clone()
            }
        );
        assert!(back.gradient.is_none());

        // A gradient layer: gains exactly the one key and round-trips.
        let mut graded = Layer::film(50.0, "TiO2");
        graded.gradient = Some(GradientSpec::fixed_span("TiO2", "glass", 0.0, 1.0));
        let v = serde_json::to_value(&graded).unwrap();
        let mut keys: Vec<_> = v.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys.iter().filter(|k| k.as_str() != "gradient").count(),
            13,
            "the v1 base set rides unchanged"
        );
        let back: Layer = serde_json::from_value(v).unwrap();
        assert_eq!(back, graded);

        // Both additive keys together: base + gradient + inh_mode.
        graded.inh_mode = InhMode::RateCapped {
            rate: 0.05,
            ref_thickness: 100.0,
            cap: 0.3,
        };
        let v = serde_json::to_value(&graded).unwrap();
        assert_eq!(v.as_object().unwrap().len(), 15);
        let back: Layer = serde_json::from_value(v).unwrap();
        assert_eq!(back, graded);

        // The nested key set (the derive's field names, pinned).
        let gs = serde_json::to_value(GradientSpec::fixed_span("TiO2", "glass", 0.0, 1.0)).unwrap();
        let mut gk: Vec<_> = gs.as_object().unwrap().keys().cloned().collect();
        gk.sort();
        assert_eq!(
            gk,
            [
                "ema",
                "material_a",
                "material_b",
                "mode",
                "shape",
                "sublayers"
            ]
        );
    }
}
