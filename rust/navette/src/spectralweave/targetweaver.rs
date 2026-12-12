// SPDX-License-Identifier: LGPL-3.0-or-later
//! Optimization targets and merit evaluation over woven simulation curves.
//!
//! A [`TargetWeaver`] owns dedicated frames holding target curves plus
//! precomputed normalization metadata ([`TargetMetadata`]); the merit
//! function compares simulated weaves against them with Exact/Above/Below
//! activation and linear/log/phase/complex normalisation modes.

use crate::spectralweave::opticalweaver::{OpticalKey, OpticalWeaver, SpectralDataFrame};
use ahash::AHashMap;
use parking_lot::RwLock;
use std::sync::Arc;

/// How a target activates the residual: exact, one-sided, or banded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TargetKind {
    /// Penalise any deviation (residual = sim minus target).
    Exact,
    /// Penalise only shortfall (residual = max(0, target minus sim)).
    Above,
    /// Penalise only excess (residual = max(0, sim minus target)).
    Below,
    /// Hard box of half-width `band`: zero inside, quadratic exceedance
    /// outside (equivalent to paired `a`/`b` targets at centre∓band).
    Range,
    /// Soft box of half-width `band`: reduced quadratic `(d/band)^2`
    /// inside (i.e. exact penalisation scaled by `(tol/band)^2`), quadratic
    /// exceedance plus continuity offset outside.
    CenterBand,
}

impl TargetKind {
    /// Parse "e"/"a"/"b"/"r"/"c"; None for anything else.
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "e" => Some(TargetKind::Exact),
            "a" => Some(TargetKind::Above),
            "b" => Some(TargetKind::Below),
            "r" => Some(TargetKind::Range),
            "c" => Some(TargetKind::CenterBand),
            _ => None,
        }
    }

    /// Canonical code for export (converters, round-trips).
    pub fn as_str(self) -> &'static str {
        match self {
            TargetKind::Exact => "e",
            TargetKind::Above => "a",
            TargetKind::Below => "b",
            TargetKind::Range => "r",
            TargetKind::CenterBand => "c",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
/// Normalisation applied before the residual: raw linear values, log10
/// magnitudes (wide-dynamic-range spectra), unwrapped phase, or complex
/// (real/imag jointly).
pub enum ResolvedNormMode {
    Linear,
    Log,
    Phase,
    Complex,
}

impl ResolvedNormMode {
    /// Canonical name for export (converters, round-trips).
    pub fn as_str(self) -> &'static str {
        match self {
            ResolvedNormMode::Linear => "linear",
            ResolvedNormMode::Log => "log",
            ResolvedNormMode::Phase => "phase",
            ResolvedNormMode::Complex => "complex",
        }
    }
}

/// The normalization modes a target may name. `auto` resolves to `log` or
/// `linear`; `absolute` resolves to `linear` with `nf = 1`, so tolerances
/// and band are raw units of the quantity.
pub const NORM_MODES: [&str; 6] = ["auto", "linear", "log", "phase", "complex", "absolute"];

/// Refuse a normalization mode outside [`NORM_MODES`]. `resolve_norm`
/// reads any other string as `auto`, so a misspelt mode would otherwise
/// pass without a word.
pub fn check_norm_mode(mode: &str) -> Result<(), String> {
    if NORM_MODES.contains(&mode) {
        Ok(())
    } else {
        Err(format!(
            "normalization_mode {mode:?} is not one of \"auto\", \"linear\", \"log\", \
             \"phase\", \"complex\", \"absolute\""
        ))
    }
}

/// The front and back R/T/A labels: intensities bounded in [0, 1], where a
/// tolerance reads naturally as an absolute error bar.
pub(crate) fn is_bounded_intensity(spectral: &str) -> bool {
    matches!(spectral, "R" | "T" | "A" | "RB" | "TB" | "AB")
}

/// The linear `nf` above which a bounded intensity warns: its curve mean is
/// below 0.05, so every tolerance is more than 20x tighter in raw units
/// than the number written.
pub const TIGHT_NF: f64 = 20.0;

/// One curve's resolved normalization: the mode and factor every point
/// shares, and whether linear scaling tightened a bounded intensity's
/// tolerances past [`TIGHT_NF`].
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct NormResolution {
    pub mode: ResolvedNormMode,
    pub norm_factor: f64,
    pub tightened: bool,
}

impl NormResolution {
    /// The tightening warning for the demand `what` (e.g. `spectral[2]`)
    /// on label `spectral`, or `None`. ASCII only: it reaches Python.
    pub fn warning(&self, what: &str, spectral: &str) -> Option<String> {
        self.tightened.then(|| {
            format!(
                "{what}: {spectral} is normalized linearly by its curve mean ({:.3e}), so its \
                 tolerances are fractions of that mean, {:.0}x tighter in raw {spectral} than \
                 the numbers written. Pass normalization_mode=\"absolute\" to read them as raw \
                 {spectral}.",
                1.0 / self.norm_factor,
                self.norm_factor
            )
        })
    }
}

#[derive(Clone)]
/// One ingested target curve: activation kind, normalisation, the
/// pre-normalized values plus per-point tolerances, and the scaled band
/// half-widths for the `r`/`c` kinds (zeros when unused).
pub struct TargetEntry {
    pub kind: TargetKind,
    pub resolved_mode: ResolvedNormMode,
    pub norm_factor: f64,
    pub normalized_targets: Arc<[f64]>,
    pub tolerances: Arc<[f64]>,
    pub band: Arc<[f64]>,
    /// User weight (default 1): multiplies the frame's merit sum.
    /// Validated at the bindings (finite, >= 0).
    pub weight: f64,
    /// Count normalization divisor (default None = off): the frame's sum
    /// is divided by this (target-level point count — the bindings resolve
    /// it, since angular targets span many single-point entries). None
    /// keeps the legacy pure sum.
    pub count_norm: Option<f64>,
    /// Integral target: merit constrains the MEAN of the scaled diffs
    /// (single residual `R = mean(d)/mean(tol)`), not each point. Kinds
    /// apply once to the mean (integral-`a` = lower bound on the average).
    /// Rejected in combination with `count_norm` (the mean already is one).
    pub integral: bool,
}

#[derive(Default, Clone)]
/// All target entries keyed by [`OpticalKey`], stored per frame UID.
pub struct TargetMetadata {
    pub entries: AHashMap<OpticalKey, TargetEntry>,
}

/// Target store for optimization: dedicated frames plus ingestion-time
/// normalization metadata. `tolerance_floor` clamps near-zero tolerances so
/// the merit can never divide by zero.
pub struct TargetWeaver {
    pub inner: Arc<OpticalWeaver>,
    pub target_metadata: RwLock<AHashMap<usize, TargetMetadata>>, // Keyed by Frame UID
    pub tolerance_floor: f64,
}

impl TargetWeaver {
    /// Create a weaver with an LRU plan cache of `cache_size` grids and a
    /// tolerance floor for merit denominators.
    pub fn new(cache_size: usize, tolerance_floor: f64) -> Self {
        TargetWeaver {
            inner: Arc::new(OpticalWeaver::new(cache_size)),
            target_metadata: RwLock::new(AHashMap::new()),
            tolerance_floor,
        }
    }

    /// Allocate a fresh frame for one target curve (targets never share
    /// frames with simulation data) and bump the generation.
    pub fn create_dedicated_frame(&self, wl: &[f64]) -> Result<Arc<SpectralDataFrame>, String> {
        let new_frame = Arc::new(SpectralDataFrame::new(wl)?);
        self.inner.inner.frames.write().push(new_frame.clone());
        self.inner.bump_generation();
        Ok(new_frame)
    }

    /// Resolve the normalization for one curve: mode + factor, shared by
    /// every point of the curve. Spectral curves resolve per call (one
    /// curve per call); angular targets MUST resolve once over the full
    /// angle curve and share the result across points — per-point
    /// resolution would weight each angle by its own magnitude.
    ///
    /// `absolute` is `linear` with `nf = 1`. `spectral` is the curve's
    /// label; a bounded intensity (R, T, A, RB, TB, AB) that resolves
    /// linear with `nf >` [`TIGHT_NF`] comes back `tightened`. Any string
    /// outside [`NORM_MODES`] reads as `auto`; intake refuses those first
    /// ([`check_norm_mode`]).
    pub fn resolve_norm(raw_targets: &[f64], mode_str: &str, spectral: &str) -> NormResolution {
        let mut t_min = f64::MAX;
        let mut t_max = f64::MIN;
        let mut t_sum = 0.0;

        for &v in raw_targets {
            if v < t_min {
                t_min = v;
            }
            if v > t_max {
                t_max = v;
            }
            t_sum += v;
        }

        let resolved_mode = match mode_str {
            "phase" => ResolvedNormMode::Phase,
            "complex" => ResolvedNormMode::Complex,
            "log" => ResolvedNormMode::Log,
            "linear" | "absolute" => ResolvedNormMode::Linear,
            _ => {
                // "auto" default: require strictly positive data for log, and >= 100x dynamic range
                if t_min > 0.0 && (t_max / t_min) >= 100.0 {
                    ResolvedNormMode::Log
                } else {
                    ResolvedNormMode::Linear
                }
            }
        };

        let norm_factor = if mode_str == "absolute" {
            1.0
        } else {
            Self::norm_factor_for(&resolved_mode, raw_targets, t_min, t_max, t_sum)
        };
        let tightened = resolved_mode == ResolvedNormMode::Linear
            && is_bounded_intensity(spectral)
            && norm_factor > TIGHT_NF;
        NormResolution {
            mode: resolved_mode,
            norm_factor,
            tightened,
        }
    }

    /// Normalization factor for a resolved mode (see `resolve_norm`).
    /// Linear falls back to half-range scaling on zero-mean/cancelling
    /// data and to raw scale on constant data; log falls back to raw log
    /// scale on ~= 1 data. Everywhere else this is the legacy formula.
    fn norm_factor_for(
        resolved_mode: &ResolvedNormMode,
        raw_targets: &[f64],
        t_min: f64,
        t_max: f64,
        t_sum: f64,
    ) -> f64 {
        match resolved_mode {
            ResolvedNormMode::Phase | ResolvedNormMode::Complex => 1.0,
            ResolvedNormMode::Log => {
                let n = raw_targets.len() as f64;
                let mut log_min = f64::MAX;
                let mut log_max = f64::MIN;
                let mut log_sum = 0.0;
                for &v in raw_targets {
                    let lv = v.max(1e-12).log10().abs();
                    if lv < log_min {
                        log_min = lv;
                    }
                    if lv > log_max {
                        log_max = lv;
                    }
                    log_sum += lv;
                }
                let log_avg = log_sum / n;
                let log_scale = if log_avg <= 1e-9 * (log_max - log_min).max(1e-300) {
                    1.0
                } else {
                    log_avg
                };
                1.0 / log_scale.max(1e-300)
            }
            ResolvedNormMode::Linear => {
                let t_avg = (t_sum / raw_targets.len() as f64).abs();
                let spread = t_max - t_min;
                let scale = if t_avg <= 1e-9 * spread {
                    spread / 2.0
                } else {
                    t_avg
                };
                if scale > 0.0 { 1.0 / scale } else { 1.0 }
            }
        }
    }

    /// Pre-calculates normalizations and transforms targets upon ingestion.
    /// `band` holds raw-unit half-widths for the `r`/`c` kinds (empty or
    /// all-zero when unused); it is scaled by the same `norm_factor` as the
    /// targets (per-point exact mapping in log mode, first-order otherwise).
    /// Returns the curve's [`NormResolution`] so the caller can warn.
    pub fn register_metadata(
        &self,
        uid: usize,
        key: OpticalKey,
        raw_targets: &[f64],
        tolerances: &[f64],
        kind: TargetKind,
        mode_str: &str,
        band: &[f64],
        weight: f64,
        count_norm: Option<f64>,
        integral: bool,
    ) -> NormResolution {
        // Keys are built from `(angle, polarization, spectral)`, so the
        // label sits in the field named `polarisation`.
        let res = Self::resolve_norm(raw_targets, mode_str, &key.polarisation);
        self.register_metadata_resolved(
            uid,
            key,
            raw_targets,
            tolerances,
            kind,
            res.mode,
            res.norm_factor,
            band,
            weight,
            count_norm,
            integral,
        );
        res
    }

    /// `register_metadata` with a pre-resolved `(mode, factor)` — the
    /// angular path resolves once over the full curve and shares it.
    pub fn register_metadata_resolved(
        &self,
        uid: usize,
        key: OpticalKey,
        raw_targets: &[f64],
        tolerances: &[f64],
        kind: TargetKind,
        resolved_mode: ResolvedNormMode,
        norm_factor: f64,
        band: &[f64],
        weight: f64,
        count_norm: Option<f64>,
        integral: bool,
    ) {
        // Normalization itself lives in `norm_factor_for` (shared); here we
        // only apply it. Phase/Complex resolve to nf == 1 by construction.
        let mut normalized_targets = Vec::with_capacity(raw_targets.len());
        match resolved_mode {
            ResolvedNormMode::Phase | ResolvedNormMode::Complex => {
                normalized_targets.extend_from_slice(raw_targets);
            }
            ResolvedNormMode::Log => {
                for &v in raw_targets {
                    normalized_targets.push(v.max(1e-12).log10() * norm_factor);
                }
            }
            ResolvedNormMode::Linear => {
                for &v in raw_targets {
                    normalized_targets.push(v * norm_factor);
                }
            }
        }

        let floored_tols: Vec<f64> = tolerances
            .iter()
            .map(|&t| t.max(self.tolerance_floor))
            .collect();

        // Scale the raw band half-widths into the normalized residual space.
        let band_scaled: Vec<f64> = match resolved_mode {
            ResolvedNormMode::Linear | ResolvedNormMode::Phase | ResolvedNormMode::Complex => {
                raw_targets
                    .iter()
                    .enumerate()
                    .map(|(i, _)| band.get(i).copied().unwrap_or(0.0).max(0.0) * norm_factor)
                    .collect()
            }
            ResolvedNormMode::Log => raw_targets
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    let b = band.get(i).copied().unwrap_or(0.0).max(0.0);
                    if b <= 0.0 {
                        return 0.0;
                    }
                    let t_pos = t.max(1e-12);
                    ((t_pos + b).max(1e-12).log10() - t_pos.log10()).abs() * norm_factor
                })
                .collect(),
        };

        let entry = TargetEntry {
            kind,
            resolved_mode,
            norm_factor,
            normalized_targets: Arc::from(normalized_targets),
            tolerances: Arc::from(floored_tols),
            band: Arc::from(band_scaled),
            weight,
            count_norm,
            integral,
        };

        let mut meta_guard = self.target_metadata.write();
        meta_guard
            .entry(uid)
            .or_default()
            .entries
            .insert(key, entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn absolute_is_linear_with_unit_factor() {
        for vals in [[0.0, 0.0], [0.0045, 0.0045], [0.5, 0.9], [1e-15, 1e-15]] {
            let r = TargetWeaver::resolve_norm(&vals, "absolute", "R");
            assert_eq!(r.mode, ResolvedNormMode::Linear);
            assert_eq!(r.norm_factor, 1.0);
            assert!(!r.tightened, "{vals:?}");
        }
    }

    #[test]
    fn existing_modes_keep_their_factor() {
        // The label only adds the flag: mode and factor are unchanged.
        let r = TargetWeaver::resolve_norm(&[0.5, 0.5], "auto", "R");
        assert_eq!((r.mode, r.norm_factor), (ResolvedNormMode::Linear, 2.0));
        let r = TargetWeaver::resolve_norm(&[0.0, 0.0], "linear", "R");
        assert_eq!((r.mode, r.norm_factor), (ResolvedNormMode::Linear, 1.0));
        let r = TargetWeaver::resolve_norm(&[1e-4, 0.99], "auto", "T");
        assert_eq!(r.mode, ResolvedNormMode::Log);
        assert!(!r.tightened);
    }

    #[test]
    fn tightened_only_for_bounded_intensities_past_the_threshold() {
        let low = [0.0045, 0.0045];
        for label in ["R", "T", "A", "RB", "TB", "AB"] {
            for mode in ["auto", "linear"] {
                let r = TargetWeaver::resolve_norm(&low, mode, label);
                assert!(r.tightened, "{label} {mode}");
                let w = r.warning("spectral[0]", label).unwrap();
                assert!(w.contains("absolute") && w.contains("222x"), "{w}");
                assert!(w.is_ascii());
            }
        }
        // Unbounded or signed labels, and levels at or above 0.05, stay quiet.
        assert!(!TargetWeaver::resolve_norm(&low, "auto", "S1R").tightened);
        assert!(!TargetWeaver::resolve_norm(&low, "auto", "RatioR").tightened);
        assert!(!TargetWeaver::resolve_norm(&[0.05, 0.05], "auto", "R").tightened);
        assert!(TargetWeaver::resolve_norm(&[0.049, 0.049], "auto", "R").tightened);
        // The all-zero curve resolves nf = 1 and is not tightened.
        assert!(!TargetWeaver::resolve_norm(&[0.0, 0.0], "auto", "R").tightened);
        assert!(
            TargetWeaver::resolve_norm(&low, "auto", "R")
                .warning("x", "R")
                .is_some()
        );
        assert!(
            TargetWeaver::resolve_norm(&[0.5], "auto", "R")
                .warning("x", "R")
                .is_none()
        );
    }

    #[test]
    fn unknown_modes_are_refused() {
        for m in NORM_MODES {
            assert!(check_norm_mode(m).is_ok(), "{m}");
        }
        for m in ["absolut", "Linear", "", "relative"] {
            assert!(check_norm_mode(m).unwrap_err().contains("absolute"), "{m}");
        }
    }

    #[test]
    fn absolute_reads_tolerance_and_band_in_raw_units() {
        let tw = TargetWeaver::new(4, 1e-12);
        let key = OpticalKey::from((0.0, "u".to_string(), "R".to_string()));
        let res = tw.register_metadata(
            7,
            key.clone(),
            &[0.0045, 0.0045],
            &[0.005, 0.005],
            TargetKind::Range,
            "absolute",
            &[0.002, 0.002],
            1.0,
            None,
            false,
        );
        assert!(!res.tightened);
        let meta = tw.target_metadata.read();
        let e = &meta[&7].entries[&key];
        assert_eq!(e.norm_factor, 1.0);
        assert_eq!(&e.normalized_targets[..], &[0.0045, 0.0045]);
        assert_eq!(&e.tolerances[..], &[0.005, 0.005]);
        assert_eq!(&e.band[..], &[0.002, 0.002]);
    }
}
