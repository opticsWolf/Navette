// SPDX-License-Identifier: MPL-2.0
//! synthesis::thickness_refine — the thickness parameters of the LM
//! refinement inside needle synthesis, and their analytic Jacobian.
//!
//! The specific path: one parameter per optimize-flagged film, or one
//! total per scalable span. The solvers it hands them to live in
//! [`crate::lsq`] and know nothing about thicknesses.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::lsq::lm::JacobianSource;
use crate::smatrix::synthesis::evaluator::SmatrixContext;
use crate::smatrix::synthesis::structure::{CachedSolverBase, DesignStack};
use crate::smatrix::synthesis::thickness_jacobian::assemble_jacobian_mapped;

/// F1.6 (U2/B5): one LM parameter.
///
/// - `Row(i)` is film i's own thickness — today's parameter, and the only
///   kind a stack with no scalable span produces, in the same order.
/// - `Span` is one profiled carrier's TOTAL thickness `D`, distributed over
///   the span's bulk rows by fractions frozen at build time
///   (`phi_r = d_r / D0`). The interface slice is not in `rows` and is not
///   scaled: it is an interface property, not part of the layer's
///   thickness. Scalable = the span has at least two bulk rows and every
///   one of them is optimize-flagged — the shape `from_design` gives a
///   profiled (`inhomogen` or `gradient`) carrier with `optimize = true`
///   whose mode scales exactly (`InhMode::Fixed`, `GradientMode::FixedSpan`).
///   The RATE modes read absolute depth, so scaling one thickness moves
///   every row's `f` — those spans are scalable too since F1.7, and
///   `refresh_profiles` (at the construction points) rebuilds the profile
///   at the new depth before anything reads it: the rebuild is what makes
///   "one thickness per span" sound for every mode, not just the
///   scale-exact ones.
#[derive(Clone, Debug)]
pub(crate) enum ThicknessParam {
    Row(usize),
    Span {
        rows: Vec<usize>,
        fractions: Vec<f64>,
    },
}

impl ThicknessParam {
    /// Does applying this parameter write film thicknesses and nothing else?
    ///
    /// The LM's solver cache ([`CachedSolverBase`]) is built once per
    /// refinement and holds everything that is NOT a thickness: the
    /// per-wavelength indices and their reciprocals, the coherence flags,
    /// the roughness models and raw amplitudes, the roughness cap and the
    /// layer count. It is sound only while every parameter is geometric.
    /// A parameter that moves an index (a dispersion coefficient, a
    /// gradient's endpoint, a mixing fraction), a roughness amplitude or
    /// the layer count must answer `false`; the refinement then falls back
    /// to rebuilding the stack on every evaluation. The match is exhaustive
    /// on purpose: a new variant does not compile until it decides.
    pub(crate) fn writes_only_thickness(&self) -> bool {
        match self {
            ThicknessParam::Row(_) | ThicknessParam::Span { .. } => true,
        }
    }

    /// The parameter's starting value: the row's thickness, or the span
    /// total D0 the fractions were frozen at.
    pub(crate) fn value0(&self, stack: &DesignStack) -> f64 {
        match self {
            ThicknessParam::Row(i) => stack.films()[*i].d_nm,
            ThicknessParam::Span { rows, .. } => rows.iter().map(|&r| stack.films()[r].d_nm).sum(),
        }
    }

    /// Is this a gradient interlayer's width or one of its neighbours'
    /// rows? Their floor is zero under every thin-layer policy: the
    /// interlayer may consume its neighbours, and an interlayer squeezed to
    /// nothing is still there to grow back. With the three rows each `>= 0`
    /// the search covers exactly the stored designs whose interlayer is not
    /// cut (`d_g <= d_a + d_b`), the bound refreshed at every step.
    pub(crate) fn in_interlayer(&self, stack: &DesignStack) -> bool {
        match self {
            ThicknessParam::Row(i) => stack.row_in_interlayer(*i),
            ThicknessParam::Span { rows, .. } => {
                rows.first().is_some_and(|&r| stack.row_in_interlayer(r))
            }
        }
    }

    /// A4: the parameter's closed interval, when every contributing row has
    /// a material interval.
    ///
    /// A span's rows share one total `D` with frozen fractions
    /// `phi_r = d_r / D0`; each row's interval `[lo_r, hi_r]` therefore
    /// gives `D >= lo_r / phi_r` and `D <= hi_r / phi_r`. The span's
    /// interval is the intersection. An empty or degenerate intersection
    /// is refused by the caller, never silently clamped away.
    pub(crate) fn bounds(&self, stack: &DesignStack) -> Option<(f64, f64)> {
        match self {
            ThicknessParam::Row(i) => stack.bounds_for_film(*i).map(|b| (b.min_nm, b.max_nm)),
            ThicknessParam::Span { rows, fractions } => {
                let mut lo = f64::NEG_INFINITY;
                let mut hi = f64::INFINITY;
                for (&r, &phi) in rows.iter().zip(fractions.iter()) {
                    if !(phi.is_finite() && phi > 0.0) {
                        return None;
                    }
                    let b = stack.bounds_for_film(r)?;
                    lo = lo.max(b.min_nm / phi);
                    hi = hi.min(b.max_nm / phi);
                }
                (lo <= hi).then_some((lo, hi))
            }
        }
    }
}

/// The parameter list for one `refine_thicknesses` call.
///
/// Span parameters first-class: each scalable span contributes ONE
/// parameter (its bulk rows in row order, fractions frozen from the
/// current row thicknesses). Every other optimize-flagged row is a `Row`
/// parameter. A stack with no scalable span produces exactly today's
/// `opt_indices` list, as `Row` params.
pub(crate) fn thickness_params(stack: &DesignStack) -> Vec<ThicknessParam> {
    let films = stack.films();
    let mut params = Vec::new();
    for sp in stack.spans() {
        if stack.span_is_scalable(sp) {
            let rows: Vec<usize> = (sp.bulk_start..sp.end).collect();
            let d0: f64 = rows.iter().map(|&r| films[r].d_nm).sum();
            // A span of empty rows (a gradient interlayer its neighbours
            // squeezed to nothing) has no fractions to freeze; its rows are
            // equal steps of the profile, so it grows back evenly.
            let fractions: Vec<f64> = if d0 > 0.0 {
                rows.iter().map(|&r| films[r].d_nm / d0).collect()
            } else {
                vec![1.0 / rows.len() as f64; rows.len()]
            };
            params.push(ThicknessParam::Span { rows, fractions });
        } else {
            for r in sp.bulk_start..sp.end {
                if films[r].optimize {
                    params.push(ThicknessParam::Row(r));
                }
            }
        }
    }
    params
}

/// Write one parameter vector into a stack. `Row` writes its row; a span
/// writes `phi_r * D` per bulk row (frozen fractions, moving total). At
/// `x[j] == D0` the rebuild agrees with the original stack to the
/// multiply-divide rounding (~1 ulp per row) — the one place this path is
/// not bitwise, and no fingerprint touches a span stack.
pub(crate) fn apply_thickness_params(
    stack: &mut DesignStack,
    params: &[ThicknessParam],
    x: &[f64],
) -> Result<(), String> {
    for (j, p) in params.iter().enumerate() {
        match p {
            ThicknessParam::Row(i) => stack.set_thickness(*i, x[j])?,
            ThicknessParam::Span { rows, fractions } => {
                for (&r, &f) in rows.iter().zip(fractions.iter()) {
                    stack.set_thickness(r, f * x[j])?;
                }
            }
        }
    }
    Ok(())
}

/// Write one parameter vector into a flat solver thickness slice (film `i`
/// lives at solver slot `i + 1`). Matches [`apply_thickness_params`] op for op.
pub(crate) fn apply_thickness_params_slice(
    thicknesses: &mut [f64],
    params: &[ThicknessParam],
    x: &[f64],
) -> Result<(), String> {
    let n_films = thicknesses.len().saturating_sub(2);
    for (j, p) in params.iter().enumerate() {
        match p {
            ThicknessParam::Row(i) => {
                if *i >= n_films {
                    return Err(format!("film_idx {} out of range", i));
                }
                thicknesses[*i + 1] = x[j];
            }
            ThicknessParam::Span { rows, fractions } => {
                for (&r, &f) in rows.iter().zip(fractions.iter()) {
                    if r >= n_films {
                        return Err(format!("film_idx {} out of range", r));
                    }
                    thicknesses[r + 1] = f * x[j];
                }
            }
        }
    }
    Ok(())
}

/// The analytic Jacobian of one `refine_thicknesses` problem: rebuild the
/// stack at `x`, take one sweep with deposits, and multiply the two halves.
///
/// Declines (`Ok(None)`) when the merit spec has rows whose dependence the
/// sensitivity pass does not carry — color demands. That is
/// a property of the spec, not of `x`, so a declining source declines every
/// iteration and the run is simply the finite-difference run. The first
/// decline is remembered, so the later calls skip the deposits sweep whose
/// answer they already know.
pub(crate) struct ThicknessJacobian {
    pub(crate) ctx: SmatrixContext,
    cached: Arc<CachedSolverBase>,
    params: Vec<ThicknessParam>,
    flat_rows: Vec<usize>,
    n_wav: usize,
    pub(crate) declined: AtomicBool,
}

impl ThicknessJacobian {
    pub(crate) fn new(
        ctx: SmatrixContext,
        base_stack: DesignStack,
        params: Vec<ThicknessParam>,
        n_wav: usize,
    ) -> Self {
        let cached = Arc::new(base_stack.cached_solver_base());
        Self::with_cached_base(ctx, cached, params, n_wav)
    }

    pub(crate) fn with_cached_base(
        ctx: SmatrixContext,
        cached: Arc<CachedSolverBase>,
        params: Vec<ThicknessParam>,
        n_wav: usize,
    ) -> Self {
        // The deposits are thickness slopes; a parameter that is not a
        // thickness has no column here, and the shared cache would be stale.
        assert!(
            params.iter().all(ThicknessParam::writes_only_thickness),
            "ThicknessJacobian: every parameter must be a thickness"
        );
        let mut flat_rows = Vec::new();
        for p in &params {
            match p {
                ThicknessParam::Row(i) => flat_rows.push(*i),
                ThicknessParam::Span { rows, .. } => flat_rows.extend_from_slice(rows),
            }
        }
        Self {
            ctx,
            cached,
            params,
            flat_rows,
            n_wav,
            declined: AtomicBool::new(false),
        }
    }
}

impl JacobianSource for ThicknessJacobian {
    fn fill(&self, x: &[f64], jac: &mut Vec<f64>) -> Result<Option<usize>, String> {
        // F2.2: a multi-environment spec is an uncovered spec for now.
        // `curve_sensitivity` walks the targets of ONE simulation and
        // knows nothing about `env_idx`; routing the deposits by design
        // -film name and summing them across environments is F2.3. Until
        // then the joint run is a finite-difference run, which is the
        // documented decline, not a silent single-environment Jacobian.
        // A stack with an incoherent film is covered: its deposits go
        // through the cascade's adjoint weights (W6).
        if self.ctx.envs.is_some() || self.declined.load(Ordering::Relaxed) {
            return Ok(None);
        }
        let mut thicknesses = self.cached.base_thicknesses.clone();
        apply_thickness_params_slice(&mut thicknesses, &self.params, x)?;
        let (sim, dep) =
            self.ctx
                .simulate_with_deposits_cached(&self.cached, &thicknesses, &self.flat_rows)?;
        let sens = self
            .ctx
            .spec
            .curve_sensitivity(&sim)
            .map_err(|c| format!("missing curve {c:?}"))?;
        // Uncovered rows (colour), or rows whose curves the sweep has no
        // deposits for: difference instead.
        if !sens.is_complete() || !dep.covers(&sens) {
            self.declined.store(true, Ordering::Relaxed);
            return Ok(None);
        }
        assemble_jacobian_mapped(&sens, &dep, self.n_wav, &self.params, jac)?;
        Ok(Some(sens.rows.len()))
    }
}
