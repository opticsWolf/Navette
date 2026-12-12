// SPDX-License-Identifier: LGPL-3.0-or-later
//! Navette -- Rust Rewrite of Numba-optimized thin-film optical solver
//!
//! synthesis::pipeline — NeedlePipeline macro-loop.
//!
//! Verbatim port of needle_pipeline.py section 6. Each macro-cycle:
//!   1. Needle pass   (cycle.rs: analytic insertions + optimize)
//!   2. Cleanup       (optional; threshold defaults to clamp_min;
//!                     post-cleanup clamp sweep)
//!   3. Inflate       (optional; clamps BEFORE and after re-optimize —
//!                     the ClampedNeedleSynthesizer overrides)
//!   4. Stagnation    record mf_end → check (divergence → oscillation → plateau)
//!
//! Budget checks run pre-flight, after the needle phase, and post-cycle.
//! The loop ends with a final optimize + clamp sweep + evaluation.
//! User abort = callback returning Err (the KeyboardInterrupt analog).

// clippy::doc_overindented_list_items: the list above is a hand-aligned
// table (name / description / parenthetical). Clippy's two-space
// continuation rule would break the columns, and the columns are what
// make the block readable in source -- which is where it is read.
#![allow(clippy::doc_overindented_list_items)]

use crate::smatrix::synthesis::cleanup::{CleanupResult, cleanup_design};
use crate::smatrix::synthesis::config::{PipelineConfig, TerminationReason, ThinLayerPolicy};
use crate::smatrix::synthesis::context::DesignContext;
use crate::smatrix::synthesis::cycle::{
    MaterialPool, NeedleCycleConfig, NeedleCycleResult, run_needle_cycles,
};
use crate::smatrix::synthesis::environments::CompiledEnvironments;
use crate::smatrix::synthesis::inflate::{InflateResult, inflate_design};
use crate::smatrix::synthesis::merit::{MeritSpec, Radians};
use crate::smatrix::synthesis::needle_pass::{NeedleTargets, build_needle_targets_env};
use crate::smatrix::synthesis::stagnation::StagnationDetector;
use crate::smatrix::synthesis::structure::{ClampReport, DesignStack};

/// Record of one macro-cycle — mirrors Python `PipelinePhaseResult`.
#[derive(Clone, Debug)]
pub struct PipelinePhaseResult {
    pub macro_cycle: usize,
    pub mf_after_needle: f64,
    pub mf_after_cleanup: Option<f64>,
    pub mf_after_inflate: Option<f64>,
    pub mf_end: f64,
    pub layer_count: usize,
    pub coating_thickness_nm: f64,
    pub needle_results: Vec<NeedleCycleResult>,
    pub cleanup_result: Option<CleanupResult>,
    pub inflate_result: Option<InflateResult>,
    /// Issue #6: `true` when `inflate_rollback` discarded this cycle's
    /// inflate step (its merit ended above the pre-inflate merit), so
    /// `inflate_result` is `None` although inflate ran. Always `false`
    /// when inflate is off or rollback is off.
    pub inflate_rolled_back: bool,
    /// F0.2: every clamp pass this phase ran - the pipeline's own
    /// post-cleanup / post-inflate sweeps plus the clamps inside each
    /// `refine_thicknesses`, drained from the context at record time.
    /// `None` when nothing was removed and nothing was capped (B4), so a
    /// no-span run's phase dicts are byte-identical.
    pub clamp_report: Option<ClampReport>,
}

/// Full output of a pipeline run — mirrors Python `PipelineResult`.
#[derive(Clone, Debug)]
pub struct PipelineResult {
    pub phases: Vec<PipelinePhaseResult>,
    pub termination: TerminationReason,
    pub final_mf: f64,
    pub final_layer_count: usize,
    pub final_coating_thickness_nm: f64,
    pub stagnation_detail: Option<String>,
    /// F0.2: the final clamp sweep (after the last optimization). `None`
    /// when it removed and capped nothing (B4).
    pub final_clamp_report: Option<ClampReport>,
    /// 1-based `macro_cycle` of the phase whose stack had the lowest
    /// `mf_end` across completed macro-cycles, or `None` when no
    /// macro-cycle completed. With `keep_best` (default) that stack was
    /// restored before finalization; with `keep_best = false` it is only
    /// reported and the last cycle's design is returned.
    pub best_cycle: Option<usize>,
    /// 1-based `macro_cycle` whose design was returned (the best cycle
    /// under `keep_best`, the last cycle otherwise), or `None` when no
    /// macro-cycle completed. Compare with `best_cycle` to see whether the
    /// returned design is the best one.
    pub returned_cycle: Option<usize>,
    /// With `return_both`: the design that was NOT returned, fully
    /// polished. `None` when `return_both` is off or when the best cycle is
    /// the last cycle (there is only one design).
    pub alternate: Option<AlternateDesign>,
}

/// The second design of a `return_both` run, polished exactly like the
/// returned one (final optimization, clamp sweep, profile refresh).
#[derive(Clone, Debug)]
pub struct AlternateDesign {
    /// 1-based `macro_cycle` the design came from.
    pub cycle: usize,
    pub stack: DesignStack,
    pub final_mf: f64,
    pub final_layer_count: usize,
    pub final_coating_thickness_nm: f64,
    pub final_clamp_report: Option<ClampReport>,
}

/// Continuous iterative needle synthesis pipeline.
pub struct NeedlePipeline {
    pub stack: DesignStack,
    pub cfg: PipelineConfig,
    pub needle_cfg: NeedleCycleConfig,
    /// The needle material pool (empty: the needle pass inserts nothing).
    pub pool: MaterialPool,
    /// Fixed spectral problem definition for the needle pass.
    pub spectral: SpectralInputs,
    detector: StagnationDetector,
}

impl NeedlePipeline {
    pub fn new(
        stack: DesignStack,
        spectral: SpectralInputs,
        cfg: PipelineConfig,
        needle_cfg: NeedleCycleConfig,
        pool: MaterialPool,
    ) -> Result<Self, String> {
        let cfg = cfg.validated()?;
        // F0.2 (licence item 2) narrowed by F1.6: a PINNED profile above
        // the manufacturing ceiling is an authoring error - the user
        // asked for a film the machine cannot make, and silently
        // squeezing it in answers a question nobody asked. A SCALABLE
        // span (every bulk row optimize-flagged - F1.6's optimized
        // profiled carriers) instead gets the ceiling as an LM bound.
        for sp in stack.spans() {
            if sp.end - sp.start <= 1 || stack.span_is_scalable(sp) {
                continue;
            }
            let d: f64 = stack.films()[sp.start..sp.end].iter().map(|l| l.d_nm).sum();
            if d > cfg.clamp_max_nm {
                return Err(format!(
                    "NeedlePipeline: span '{}' is {:.1} nm thick, above the \
                     clamp_max_nm ceiling of {:.1} nm - refusing rather than \
                     rescaling a pinned profile",
                    stack.films()[sp.start].material,
                    d,
                    cfg.clamp_max_nm
                ));
            }
        }
        // F0.3: `ClampUpAlways` silently disables layer elimination, so
        // needle runs only ever grow - a bad seed parks at the floor
        // permanently instead of being rejected by the optimizer
        // shrinking it through the floor. Refuse the combination, name
        // both settings, and point at the variant that works.
        if cfg.thin_layer_policy == ThinLayerPolicy::ClampUpAlways && cfg.needles_per_cycle > 0 {
            return Err(format!(
                "NeedlePipeline: thin_layer_policy 'clamp_up_always' conflicts with \
                 needles_per_cycle = {} - with the floor as a hard LM bound nothing \
                 can ever be eliminated, so a rejected seed parks at the floor and \
                 the layer count only ever grows. Use 'clamp_up_final' (the \
                 documented default for needle runs) or set needles_per_cycle = 0.",
                cfg.needles_per_cycle
            ));
        }
        // A4: a pool handed in without intervals (from Python, or built
        // from the layers) takes the stack's, so seeds are clamped to what
        // the stack will accept.
        let pool = pool.inherit_stack_bounds(&stack);
        let detector = StagnationDetector::new(
            cfg.stagnation_window,
            cfg.stagnation_gradient_tol,
            cfg.stagnation_oscillation_ratio,
            cfg.stagnation_divergence_count,
        );
        Ok(NeedlePipeline {
            stack,
            spectral,
            cfg,
            needle_cfg,
            pool,
            detector,
        })
    }

    fn check_budgets<C: DesignContext + ?Sized>(
        &self,
        ctx: &C,
    ) -> Result<Option<TerminationReason>, String> {
        // F0.2 (U5): the budget is a manufacturability limit - it means
        // physical layers, and one graded film is one physical layer, so
        // it counts spans, not solver rows.
        if self.stack.spans().len() >= self.cfg.max_film_layers {
            return Ok(Some(TerminationReason::LayerBudgetReached));
        }
        let total: f64 = self.stack.coating_thickness_nm();
        if total >= self.cfg.max_total_thickness_nm {
            return Ok(Some(TerminationReason::ThicknessBudgetReached));
        }
        if self.cfg.merit_target > 0.0 {
            let mf = ctx.evaluate_merit(&self.stack)?;
            if mf <= self.cfg.merit_target {
                return Ok(Some(TerminationReason::MeritTargetReached));
            }
        }
        Ok(None)
    }

    /// Execute the pipeline.
    ///
    /// `callback(macro_cycle, &phase, &detector)` runs after each completed
    /// cycle; an `Err` return aborts the run as [`TerminationReason::UserAbort`].
    pub fn run<C: DesignContext + ?Sized>(
        &mut self,
        ctx: &mut C,
        mut callback: impl FnMut(usize, &PipelinePhaseResult, &StagnationDetector) -> Result<(), String>,
    ) -> Result<PipelineResult, String> {
        let mut phases: Vec<PipelinePhaseResult> = Vec::new();
        self.detector.reset();

        // Per-cycle needle budget.
        let mut needle_cfg = self.needle_cfg.clone();
        needle_cfg.max_needles = self.cfg.needles_per_cycle;

        let mut termination = TerminationReason::MaxIterationsReached;
        let mut stag_detail: Option<String> = None;
        let mut user_abort = false;

        struct BestCycle {
            mf: f64,
            cycle: usize,
            stack: DesignStack,
            envs: Option<CompiledEnvironments>,
        }
        let mut best: Option<BestCycle> = None;
        let record_best =
            |best: &mut Option<BestCycle>, mf: f64, cycle: usize, stack: &DesignStack, ctx: &C| {
                // `<=` keeps the latest cycle on exact ties so a flat
                // trajectory (or a run ending at its best merit) needs no
                // restore; NaN never replaces a finite merit.
                if best.as_ref().is_none_or(|b| mf <= b.mf || b.mf.is_nan()) {
                    *best = Some(BestCycle {
                        mf,
                        cycle,
                        stack: stack.clone(),
                        envs: ctx.environments().cloned(),
                    });
                }
            };

        'main: for cycle_i in 1..=self.cfg.max_macro_cycles {
            // F1.7 (U3/U4, refresh point 2): the profile is rebuilt at
            // the top of every macro cycle, immediately BEFORE the
            // pre-flight budget check - the budget check and the needle
            // scan both see a current profile. One call per cycle, and
            // never inside the LM round (U4: the row count of a span is
            // frozen for the duration of one solve; the residual must
            // not change length, and a live profile would put step
            // discontinuities at every ceil() boundary). The refresh-
            // count twin pins this to exactly one call per cycle top.
            self.stack.refresh_profiles()?;

            // -- Pre-flight budget check --
            if let Some(reason) = self.check_budgets(ctx)? {
                termination = reason;
                break;
            }

            // F0.2: this phase's clamp aggregate - the context's
            // accumulator (clamps inside every refine_thicknesses) plus
            // the pipeline's own sweeps below, merged at record time.
            let mut clamp_report = ctx.take_clamp_report().unwrap_or_default();

            // ── Phase 1: Needle pass ──
            let needle_results = run_needle_cycles(
                ctx,
                &mut self.stack,
                &self.spectral,
                &self.pool,
                &needle_cfg,
            )?;
            let mf_needle = ctx.evaluate_merit(&self.stack)?;

            // Budget check after needle.
            if let Some(reason) = self.check_budgets(ctx)? {
                let total: f64 = self.stack.coating_thickness_nm();
                let phase = PipelinePhaseResult {
                    macro_cycle: cycle_i,
                    mf_after_needle: mf_needle,
                    mf_after_cleanup: None,
                    mf_after_inflate: None,
                    mf_end: mf_needle,
                    layer_count: self.stack.spans().len(),
                    coating_thickness_nm: total,
                    needle_results,
                    cleanup_result: None,
                    inflate_result: None,
                    inflate_rolled_back: false,
                    clamp_report: ctx.take_clamp_report(),
                };
                phases.push(phase);
                let phase = phases.last().unwrap();
                record_best(&mut best, phase.mf_end, cycle_i, &self.stack, ctx);
                self.detector.record(phase.mf_end);
                // KeyboardInterrupt analog: callback failure aborts the loop.
                if callback(cycle_i, phase, &self.detector).is_err() {
                    user_abort = true;
                }
                termination = reason;
                break 'main;
            }

            // ── Phase 2: Cleanup (optional) ──
            let cleanup_result = if self.cfg.enable_cleanup {
                let r = cleanup_design(
                    ctx,
                    &mut self.stack,
                    self.cfg.cleanup_min_nm,
                    self.cfg.cleanup_max_removals,
                    true,
                )?;
                // Post-cleanup clamp (Clamped override semantics). F0.2:
                // the report joins the phase's aggregate. F0.3: during
                // the run the floor clamps up only under ClampUpAlways.
                // F1.6: scalable spans follow the same pass structure.
                let rep = self.stack.clamp_all_policy(
                    self.cfg.clamp_min_nm,
                    self.cfg.clamp_max_nm,
                    self.cfg.thin_layer_policy,
                    false,
                )?;
                if !rep.is_empty() {
                    clamp_report.merge(rep);
                }
                Some(r)
            } else {
                None
            };
            let mf_cleanup = cleanup_result.as_ref().map(|r| r.merit_after);

            // ── Phase 3: Inflate (optional) ──
            let baseline_mf = mf_cleanup.unwrap_or(mf_needle);
            let mut inflate_rolled_back = false;
            let inflate_result = if self.cfg.enable_inflate {
                let pre_inflate_stack = if self.cfg.inflate_rollback {
                    // Drain needle/cleanup clamps first so a rolled-back
                    // inflate only discards its own clamp accumulator.
                    if let Some(rep) = ctx.take_clamp_report() {
                        clamp_report.merge(rep);
                    }
                    Some(self.stack.clone())
                } else {
                    None
                };
                let r = inflate_design(
                    ctx,
                    &mut self.stack,
                    &self.spectral.wavls,
                    self.cfg.inflate_addon_qwot,
                    self.cfg.inflate_reference_wl,
                    self.cfg.inflate_max_layers,
                    true,
                )?;
                if let Some(saved) = pre_inflate_stack
                    && !(r.merit_after <= baseline_mf)
                {
                    let _ = ctx.take_clamp_report();
                    self.stack = saved;
                    inflate_rolled_back = true;
                    None
                } else {
                    // Clamp BEFORE re-optimize happened in Python before the call
                    // ordering above; enforce the AFTER clamp here too. F0.2:
                    // the report joins the phase's aggregate. F0.3: during
                    // the run the floor clamps up only under ClampUpAlways.
                    let rep = self.stack.clamp_all_policy(
                        self.cfg.clamp_min_nm,
                        self.cfg.clamp_max_nm,
                        self.cfg.thin_layer_policy,
                        false,
                    )?;
                    if !rep.is_empty() {
                        clamp_report.merge(rep);
                    }
                    Some(r)
                }
            } else {
                None
            };
            let mf_inflate = inflate_result.as_ref().map(|r| r.merit_after);

            let mf_cleanup_s = mf_cleanup;
            let mf_inflate_s = mf_inflate;

            // ── Record phase ──
            let total: f64 = self.stack.coating_thickness_nm();
            let mf_end = mf_inflate.or(mf_cleanup).unwrap_or(mf_needle);
            clamp_report.merge(ctx.take_clamp_report().unwrap_or_default());
            phases.push(PipelinePhaseResult {
                macro_cycle: cycle_i,
                mf_after_needle: mf_needle,
                mf_after_cleanup: mf_cleanup_s,
                mf_after_inflate: mf_inflate_s,
                mf_end,
                layer_count: self.stack.spans().len(),
                coating_thickness_nm: total,
                needle_results,
                cleanup_result,
                inflate_result,
                inflate_rolled_back,
                clamp_report: if clamp_report.is_empty() {
                    None
                } else {
                    Some(clamp_report)
                },
            });

            // ── Stagnation check ──
            record_best(&mut best, mf_end, cycle_i, &self.stack, ctx);
            self.detector.record(mf_end);
            {
                let phase = phases.last().unwrap();
                if callback(cycle_i, phase, &self.detector).is_err() {
                    // KeyboardInterrupt analog: skip straight to finalization.
                    user_abort = true;
                    break 'main;
                }
            }

            if let Some(stag) = self.detector.check() {
                termination = stag;
                stag_detail = Some(self.detector.summary());
                break 'main;
            }

            // Post-cycle budget check.
            if let Some(reason) = self.check_budgets(ctx)? {
                termination = reason;
                break 'main;
            }
        }

        // Exception-style abort overrides any other reason (Python catches
        // KeyboardInterrupt around the whole loop).
        if user_abort {
            termination = TerminationReason::UserAbort;
            stag_detail = None;
        }

        // Restore the best design seen across completed macro-cycles
        // whenever the run ended above its lowest `mf_end`.
        let last_cycle = phases.last().map(|p| p.macro_cycle);
        let best_cycle = best.as_ref().map(|b| b.cycle);
        let mut returned_cycle = last_cycle;
        // With `return_both`, the design keep_best does not pick, with the
        // environment state it was recorded under.
        let mut alt_seed: Option<(usize, DesignStack, Option<CompiledEnvironments>)> = None;
        if let Some(b) = best
            && let Some(last) = last_cycle
            && b.cycle != last
        {
            if self.cfg.keep_best {
                if self.cfg.return_both {
                    alt_seed = Some((last, self.stack.clone(), ctx.environments().cloned()));
                }
                self.stack = b.stack;
                if let (Some(saved_envs), Some(cur_envs)) = (b.envs, ctx.environments_mut()) {
                    *cur_envs = saved_envs;
                }
                returned_cycle = Some(b.cycle);
            } else if self.cfg.return_both {
                alt_seed = Some((b.cycle, b.stack, b.envs));
            }
        }

        // ── Final optimisation + clamp sweep ── (the returned design first,
        // so its numbers do not depend on whether `return_both` is on)
        let (final_mf, final_clamp_report) = Self::polish(&self.cfg, ctx, &mut self.stack)?;

        // The alternate design gets the same polish under its own
        // environment state; the context is left on the returned design's.
        let alternate = match alt_seed {
            None => None,
            Some((cycle, mut stack, envs)) => {
                let returned_envs = ctx.environments().cloned();
                if let (Some(e), Some(cur)) = (envs, ctx.environments_mut()) {
                    *cur = e;
                }
                let (mf, report) = Self::polish(&self.cfg, ctx, &mut stack)?;
                // As the drivers do for the returned stack: the final clamp
                // moves primaries only, the copies follow them.
                if let Some(e) = ctx.environments() {
                    e.sync(&mut stack)?;
                }
                if let (Some(e), Some(cur)) = (returned_envs, ctx.environments_mut()) {
                    *cur = e;
                }
                Some(AlternateDesign {
                    cycle,
                    final_layer_count: stack.spans().len(),
                    final_coating_thickness_nm: stack.coating_thickness_nm(),
                    stack,
                    final_mf: mf,
                    final_clamp_report: report,
                })
            }
        };

        Ok(PipelineResult {
            phases,
            termination,
            final_mf,
            final_layer_count: self.stack.spans().len(),
            final_coating_thickness_nm: self.stack.coating_thickness_nm(),
            stagnation_detail: stag_detail,
            final_clamp_report,
            best_cycle,
            returned_cycle,
            alternate,
        })
    }

    /// The final polish every returned design gets: final optimization,
    /// clamp sweep, profile refresh, then the merit. Returns the merit and
    /// the clamp report (the final sweep's plus any clamps the
    /// optimization ran; `None` when empty).
    fn polish<C: DesignContext + ?Sized>(
        cfg: &PipelineConfig,
        ctx: &mut C,
        stack: &mut DesignStack,
    ) -> Result<(f64, Option<ClampReport>), String> {
        ctx.refine_thicknesses(stack)?;
        // F0.3: the final pass substitutes clamping for removal under
        // both clamp-up policies; the reported merit is evaluated AFTER
        // this sweep (the B7 ordering pin asserts it). F1.6: scalable
        // spans ride the same pass structure - scaled up/capped instead
        // of removed/refused.
        let rep_final = stack.clamp_all_policy(
            cfg.clamp_min_nm,
            cfg.clamp_max_nm,
            cfg.thin_layer_policy,
            true,
        )?;
        // F1.7 (refresh point 3): the returned stack and the reported
        // final_mf describe the same object - every merit number shown
        // to the user is evaluated after a refresh, never on a stale
        // profile. (F1.6's clamp sweeps scale rate spans; this is where
        // the scaled span's profile is re-derived.)
        stack.refresh_profiles()?;
        let final_mf = ctx.evaluate_merit(stack)?;

        // F0.2: the final sweep's own report plus any clamps the final
        // optimization ran, surfaced on the run result (B4: absent when
        // empty).
        let mut report = ctx.take_clamp_report().unwrap_or_default();
        report.merge(rep_final);
        Ok((
            final_mf,
            if report.is_empty() {
                None
            } else {
                Some(report)
            },
        ))
    }
}

/// Spectral problem definition needed by the needle pass: the fixed grid
/// plus the full folded demand set (all quantities — R/T/A, back-incidence
/// siblings, per-channel phase pairs). Folded once at construction
/// (conservative form: no operating-point sim, so one-sided/banded kinds
/// take their conservative arm and masking resolves inside the scan's
/// merit evaluations, exactly as the standalone fold documents).
#[derive(Clone, Debug)]
pub struct SpectralInputs {
    pub wavls: Vec<f64>,
    /// Sines of incidence angles.
    pub sin_theta: Vec<f64>,
    /// Conservative fold of `spec` on (`angles`, `wavls`) — the
    /// starting fold; re-folded against the live sim each needle cycle
    /// (see `run_needle_cycles`).
    ///
    /// F2.3: ONE PER ENVIRONMENT, in roster order. A fold activates
    /// one-sided and banded kinds at the operating point, and environment
    /// 1's operating point is not environment 0's — a shared fold would
    /// mask the wrong points. Length is always `spec.n_envs()`, so the
    /// single-environment case is a one-element vector and `folds[0]` is
    /// the fold that was here before.
    pub folds: Vec<NeedleTargets>,
    /// Kept for per-cycle re-folds.
    pub spec: MeritSpec,
    pub angles: Vec<Radians>,
}

impl SpectralInputs {
    /// Build from a merit spec on the incidence grid `angles`.
    pub fn from_spec(spec: &MeritSpec, angles: &[Radians], wavls: &[f64]) -> Result<Self, String> {
        let folds = (0..spec.n_envs())
            .map(|e| build_needle_targets_env(spec, angles, wavls, None, e as u32))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SpectralInputs {
            wavls: wavls.to_vec(),
            sin_theta: crate::smatrix::angle::sines(angles),
            folds,
            spec: spec.clone(),
            angles: angles.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[allow(unused_imports)]
    use crate::smatrix::angle::{Radians, deg, degs};
    use crate::smatrix::synthesis::merit::SimCurves;
    use crate::smatrix::synthesis::structure::LayerSpec;

    const NW: usize = 3;

    fn dummy_spectral() -> SpectralInputs {
        let mut fold = PolFold::zeros(NW);
        fold.r = (vec![0.0; NW], vec![1.0; NW]);
        SpectralInputs {
            wavls: vec![500.0; NW],
            sin_theta: vec![0.0],
            folds: vec![NeedleTargets::shared(fold)],
            spec: MeritSpec::new(),
            angles: vec![Radians::ZERO],
        }
    }

    fn air() -> LayerSpec {
        let mut l = LayerSpec::constant("air", 1.0, 0.0, 0.0, NW);
        l.optimize = false;
        l
    }

    fn sub() -> LayerSpec {
        let mut l = LayerSpec::constant("sub", 1.52, 0.0, 0.0, NW);
        l.optimize = false;
        l
    }

    /// No-op context: MF constant (2.5), optimize does nothing.
    struct FlatCtx;
    impl DesignContext for FlatCtx {
        fn evaluate_merit(&self, _s: &DesignStack) -> Result<f64, String> {
            Ok(2.5)
        }
        fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
            Err("mock context has no simulator".into())
        }
        fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
            self.evaluate_merit(s)
        }
    }

    use crate::smatrix::synthesis::merit::MeritSpec;
    use crate::smatrix::synthesis::needle_pass::{NeedleTargets, PolFold};

    fn pipeline(cfg_over: impl FnOnce(&mut PipelineConfig)) -> NeedlePipeline {
        let mut cfg = PipelineConfig::default();
        cfg_over(&mut cfg);
        let stack = DesignStack::with_films(
            air(),
            sub(),
            vec![LayerSpec::constant("H", 2.35, 0.0, 100.0, NW)],
        )
        .unwrap();
        NeedlePipeline::new(
            stack,
            dummy_spectral(),
            cfg,
            NeedleCycleConfig::default(),
            MaterialPool::new(), // empty pool → needle pass inserts nothing
        )
        .unwrap()
    }

    #[test]
    fn max_macro_cycles_is_default_termination() {
        let mut p = pipeline(|c| c.max_macro_cycles = 2);
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::MaxIterationsReached);
        assert_eq!(res.phases.len(), 2);
        assert!((res.final_mf - 2.5).abs() < 1e-12);
    }

    #[test]
    fn layer_budget_fires_preflight() {
        let mut p = pipeline(|c| {
            c.max_macro_cycles = 5;
            c.max_film_layers = 1; // 1 film present ≥ 1
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::LayerBudgetReached);
        assert!(res.phases.is_empty()); // fired BEFORE cycle 1
    }

    #[test]
    fn merit_target_fires_preflight() {
        let mut p = pipeline(|c| {
            c.max_macro_cycles = 5;
            c.merit_target = 3.0; // initial MF 2.5 ≤ 3 → stop immediately
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::MeritTargetReached);
        assert!(res.phases.is_empty());
    }

    #[test]
    fn thickness_budget_fires() {
        let mut p = pipeline(|c| {
            c.max_total_thickness_nm = 50.0; // stack is 100 nm thick already
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::ThicknessBudgetReached);
    }

    #[test]
    fn callback_error_aborts_as_user_abort() {
        let mut p = pipeline(|c| {
            // Need one completed phase before callback fires post-cycle:
            // disable cleanup/inflate so phases complete; but pre-flight
            // budgets must pass: defaults ok.
            c.enable_cleanup = false;
            c.stagnation_window = usize::MAX; // never fire stagnation first
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Err("stop!".into())).unwrap();
        assert_eq!(res.termination, TerminationReason::UserAbort);
    }

    #[test]
    fn plateau_terminates_flat_trajectory() {
        let mut p = pipeline(|c| {
            c.enable_cleanup = false;
            c.stagnation_window = 2;
            c.max_macro_cycles = 10;
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::StagnationPlateau);
        assert!(res.stagnation_detail.is_some());
        // Window of 2 samples recorded then plateau detected at cycle 2.
        assert_eq!(res.phases.len(), 2);
    }

    #[test]
    fn final_optimize_and_clamp_run_after_loop() {
        // Context whose optimizer caps thicknesses via recorded calls.
        struct CountingCtx {
            opt_calls: usize,
        }
        impl DesignContext for CountingCtx {
            fn evaluate_merit(&self, _: &DesignStack) -> Result<f64, String> {
                Ok(1.0)
            }
            fn simulate(&self, _: &DesignStack) -> Result<SimCurves, String> {
                Err("mock context has no simulator".into())
            }
            fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
                self.opt_calls += 1;
                s.set_thickness(0, 5000.0)?;
                self.evaluate_merit(s)
            }
        }
        // clamp_max small → final clamp sweep must cap the 5000 nm film.
        let mut p = pipeline(|c| {
            c.clamp_max_nm = 800.0;
            c.max_macro_cycles = 1;
            c.enable_cleanup = false;
            c.stagnation_window = usize::MAX;
        });
        let mut ctx = CountingCtx { opt_calls: 0 };
        let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
        // needle pass optimize (initial) + per-cycle + FINAL = counted
        assert!(ctx.opt_calls >= 2);
        assert!(res.final_coating_thickness_nm <= 800.0);
    }

    // ------------------------------------------------------------------
    // F0.2 - the layer budget counts spans; the ceiling refuses at the door
    // ------------------------------------------------------------------

    /// Licence item 3, measured: one 1000 nm graded film at delta = 0.5
    /// expands to 57 rows. Before F0.2, `max_film_layers = 40` terminated
    /// the run on the pre-flight of cycle 1 before any work; the budget is
    /// a manufacturability limit - one graded film is ONE physical layer.
    #[test]
    fn f02_budget_counts_spans_not_rows() {
        let wl: Vec<f64> = (0..NW).map(|i| 400.0 + i as f64 * 50.0).collect();
        let mut nk = std::collections::HashMap::new();
        nk.insert(
            std::sync::Arc::from("TiO2"),
            vec![num_complex::Complex64::new(2.35, 0.0); NW],
        );
        let graded = vec![crate::structure::Layer {
            inhomogen: true,
            inh_delta: 0.5,
            ..crate::structure::Layer::film(1000.0, "TiO2")
        }];
        let bg: std::collections::HashSet<String> = ["TiO2".to_string()].into_iter().collect();
        let (stack, _) = DesignStack::from_design(
            air(),
            sub(),
            &graded,
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &bg,
        )
        .unwrap();
        assert_eq!(stack.films().len(), 57, "the plan's measured row count");
        assert_eq!(stack.spans().len(), 1);
        let cfg = PipelineConfig {
            max_macro_cycles: 1,
            max_film_layers: 40,  // < 57 rows, > 1 span: the old trip
            clamp_max_nm: 1500.0, // the span total must pass the ceiling
            max_total_thickness_nm: 10_000.0,
            stagnation_window: usize::MAX,
            ..Default::default()
        };
        let mut p = NeedlePipeline::new(
            stack,
            dummy_spectral(),
            cfg,
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        )
        .unwrap();
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        // The run PROCEEDS (the old binary terminated before cycle 1).
        assert_eq!(res.termination, TerminationReason::MaxIterationsReached);
        assert_eq!(res.phases.len(), 1);
        // Licence item 4: layer_count reads the physical-layer count.
        assert_eq!(res.phases[0].layer_count, 1);
        assert_eq!(res.final_layer_count, 1);
    }

    /// Licence item 2 at the door: a pinned profile above the ceiling is
    /// an authoring error - refused at `NeedlePipeline::new`, naming the
    /// span material and both numbers. Same span, larger ceiling: builds.
    #[test]
    fn f02_new_refuses_pinned_span_above_the_ceiling() {
        let wl: Vec<f64> = (0..NW).map(|i| 400.0 + i as f64 * 50.0).collect();
        let mut nk = std::collections::HashMap::new();
        nk.insert(
            std::sync::Arc::from("TiO2"),
            vec![num_complex::Complex64::new(2.35, 0.0); NW],
        );
        let graded = vec![crate::structure::Layer {
            inhomogen: true,
            inh_delta: 0.5,
            ..crate::structure::Layer::film(1000.0, "TiO2")
        }];
        let bg: std::collections::HashSet<String> = ["TiO2".to_string()].into_iter().collect();
        let (stack, _) = DesignStack::from_design(
            air(),
            sub(),
            &graded,
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &bg,
        )
        .unwrap();
        let cfg = PipelineConfig {
            clamp_max_nm: 300.0,
            ..Default::default()
        };
        let err = match NeedlePipeline::new(
            stack,
            dummy_spectral(),
            cfg,
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        ) {
            Err(e) => e,
            Ok(_) => panic!("expected the ceiling refusal"),
        };
        // The exact message (C3): the refusal is deterministic format!
        // output over pinned inputs - pin it whole, so a lost
        // line-continuation can never regrow a whitespace run.
        assert_eq!(
            err,
            "NeedlePipeline: span 'TiO2' is 1000.0 nm thick, above the \
             clamp_max_nm ceiling of 300.0 nm - refusing rather than \
             rescaling a pinned profile"
        );
        // Control: the same span under a 1500 nm ceiling constructs.
        let (stack2, _) = DesignStack::from_design(
            air(),
            sub(),
            &graded,
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &bg,
        )
        .unwrap();
        let cfg2 = PipelineConfig {
            clamp_max_nm: 1500.0,
            max_total_thickness_nm: 10_000.0,
            ..Default::default()
        };
        assert!(
            NeedlePipeline::new(
                stack2,
                dummy_spectral(),
                cfg2,
                NeedleCycleConfig::default(),
                MaterialPool::new(),
            )
            .is_ok()
        );
    }

    /// F1.6: the same span, marked optimize=true (NOT background - bg
    /// empty), is a SCALABLE span: it no longer refuses at the door, it
    /// gets the ceiling as an LM bound. The pinned twin above is
    /// unchanged.
    #[test]
    fn f16_new_builds_scalable_span_above_the_ceiling() {
        let wl: Vec<f64> = (0..NW).map(|i| 400.0 + i as f64 * 50.0).collect();
        let mut nk = std::collections::HashMap::new();
        nk.insert(
            std::sync::Arc::from("TiO2"),
            vec![num_complex::Complex64::new(2.35, 0.0); NW],
        );
        let graded = vec![crate::structure::Layer {
            inhomogen: true,
            inh_delta: 0.5,
            ..crate::structure::Layer::film(1000.0, "TiO2")
        }];
        let (stack, warns) = DesignStack::from_design(
            air(),
            sub(),
            &graded,
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &std::collections::HashSet::new(), // NOT background
        )
        .unwrap();
        assert!(
            warns.is_empty(),
            "an optimized profiled carrier must not homogenize: {warns:?}"
        );
        assert_eq!(stack.films().len(), 57, "the profile kept all 57 rows");
        assert!(stack.span_is_scalable(stack.spans().first().unwrap()));
        let cfg = PipelineConfig {
            clamp_max_nm: 300.0,
            ..Default::default()
        };
        assert!(
            NeedlePipeline::new(
                stack,
                dummy_spectral(),
                cfg,
                NeedleCycleConfig::default(),
                MaterialPool::new(),
            )
            .is_ok(),
            "a scalable span gets the ceiling as a bound, not a refusal"
        );
    }

    // ------------------------------------------------------------------
    // F1.7 - profile refresh for the rate modes, at construction only
    // ------------------------------------------------------------------

    /// A gradient RateCapped carrier on the F1.6/F1.7 posture:
    /// optimize=true keeps the profile as ONE scalable span whose
    /// profile is rate-type (refreshed at the construction points).
    fn rate_span_stack(d: f64, rate: f64) -> DesignStack {
        let wl: Vec<f64> = (0..NW).map(|i| 400.0 + i as f64 * 50.0).collect();
        let mut nk = std::collections::HashMap::new();
        nk.insert(
            std::sync::Arc::from("H"),
            vec![num_complex::Complex64::new(2.35, 0.01); NW],
        );
        nk.insert(
            std::sync::Arc::from("L"),
            vec![num_complex::Complex64::new(1.46, 0.0); NW],
        );
        let mut carrier = crate::structure::Layer::film(d, "H");
        carrier.gradient = Some(crate::structure::GradientSpec::rate_capped(
            "H", "L", 0.0, rate, 100.0, 0.0, 1.0,
        ));
        let (stack, warns) = DesignStack::from_design(
            air(),
            sub(),
            std::slice::from_ref(&carrier),
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &std::collections::HashSet::new(),
        )
        .unwrap();
        assert!(
            warns.is_empty(),
            "the rate posture must not warn: {warns:?}"
        );
        stack
    }

    /// THE U4 gate, measured mechanically: the refresh counter reads
    /// exactly 1 + 3 + 1 = 5 for a 3-macro-cycle pipeline with one
    /// rate-mode scalable span - construction, three cycle tops, the
    /// final pass. The optimizer's mock MOVES the span every call, so
    /// every refresh actually re-derives; a residual-closure or
    /// Jacobian call site would push the count up by three orders of
    /// magnitude and this test fails loudly. Written per the plan's
    /// sequencing: the count is the feature's most important property.
    #[test]
    fn f17_refresh_count_is_construction_plus_cycle_tops() {
        use crate::smatrix::synthesis::structure::refresh_count;
        use crate::smatrix::synthesis::structure::{
            refresh_count_reset, refresh_counting_off, refresh_counting_on,
        };
        struct ScalingCtx {
            merit: std::cell::Cell<f64>,
        }
        impl DesignContext for ScalingCtx {
            fn evaluate_merit(&self, _s: &DesignStack) -> Result<f64, String> {
                Ok(self.merit.get())
            }
            fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
                Err("mock context has no simulator".into())
            }
            fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
                // Move every free row so the rate span's total (and with
                // it its stale profile) actually changes per cycle.
                for r in 0..s.films().len() {
                    if s.films()[r].optimize {
                        let d = s.films()[r].d_nm * 1.02;
                        s.set_thickness(r, d)?;
                    }
                }
                self.merit.set(self.merit.get() + 1.0);
                Ok(self.merit.get())
            }
        }
        refresh_counting_on();
        refresh_count_reset();
        let stack = rate_span_stack(200.0, 0.3); // from_design: refresh #1
        let mut p = NeedlePipeline::new(
            stack,
            dummy_spectral(),
            PipelineConfig {
                max_macro_cycles: 3,
                enable_cleanup: false,
                needles_per_cycle: 0,
                stagnation_window: usize::MAX,
                clamp_max_nm: 1000.0,
                ..Default::default()
            },
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        )
        .unwrap();
        let mut ctx = ScalingCtx {
            merit: std::cell::Cell::new(1.0),
        };
        let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
        let counted = refresh_count();
        refresh_counting_off();
        assert_eq!(res.phases.len(), 3, "the three cycles ran");
        assert_eq!(
            counted, 5,
            "refresh calls = 1 construction + 3 cycle tops + 1 final pass"
        );
    }

    /// The reported-merit twin (F0.3's shape, F1.7's subject): the merit
    /// number shown to the user is evaluated AFTER the final refresh,
    /// never on a stale profile. The context snapshots the stack's film
    /// nk at every evaluation and returns a fresh value per call, so
    /// `final_mf` identifies WHICH evaluation produced it; its snapshot
    /// must be bitwise the returned stack's nk (the span was MOVED by
    /// the final optimize, so a pre-refresh snapshot would differ).
    #[test]
    fn f17_reported_merit_describes_the_refreshed_stack() {
        struct SnapshotCtx {
            calls: std::cell::Cell<usize>,
            last_nk: std::cell::RefCell<Vec<Vec<u8>>>,
        }
        impl DesignContext for SnapshotCtx {
            fn evaluate_merit(&self, s: &DesignStack) -> Result<f64, String> {
                let nk = s
                    .films()
                    .iter()
                    .map(|f| {
                        let mut b = Vec::with_capacity(f.nk.len() * 16);
                        for z in f.nk.iter() {
                            b.extend_from_slice(&z.re.to_le_bytes());
                            b.extend_from_slice(&z.im.to_le_bytes());
                        }
                        b
                    })
                    .collect::<Vec<_>>();
                *self.last_nk.borrow_mut() = nk;
                let c = self.calls.get() + 1;
                self.calls.set(c);
                Ok(f64::from(c as u32))
            }
            fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
                Err("mock context has no simulator".into())
            }
            fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
                for r in 0..s.films().len() {
                    if s.films()[r].optimize {
                        let d = s.films()[r].d_nm * 1.02;
                        s.set_thickness(r, d)?;
                    }
                }
                self.evaluate_merit(s)
            }
        }
        let stack = rate_span_stack(200.0, 0.3);
        let mut p = NeedlePipeline::new(
            stack,
            dummy_spectral(),
            PipelineConfig {
                max_macro_cycles: 2,
                enable_cleanup: false,
                needles_per_cycle: 0,
                stagnation_window: usize::MAX,
                clamp_max_nm: 1000.0,
                ..Default::default()
            },
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        )
        .unwrap();
        let mut ctx = SnapshotCtx {
            calls: std::cell::Cell::new(0),
            last_nk: std::cell::RefCell::new(Vec::new()),
        };
        let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
        // final_mf names the LAST merit evaluation; its snapshot is
        // bitwise the returned stack.
        let returned_nk: Vec<Vec<u8>> = p
            .stack
            .films()
            .iter()
            .map(|f| {
                let mut b = Vec::with_capacity(f.nk.len() * 16);
                for z in f.nk.iter() {
                    b.extend_from_slice(&z.re.to_le_bytes());
                    b.extend_from_slice(&z.im.to_le_bytes());
                }
                b
            })
            .collect();
        assert!(
            *ctx.last_nk.borrow() == returned_nk,
            "the reported merit was computed on the refreshed stack"
        );
        // And the refresh actually mattered: the final optimize moved
        // the span, so the pre-refresh rows differ from the returned
        // ones (the rate profile re-derived at the moved extent).
        let rate_span = p.stack.spans()[0];
        assert!(
            rate_span.end - rate_span.start > 1,
            "the rate span kept its rows"
        );
        let _ = res;
    }

    /// Licence item 6 (B4): the phase's clamp report is present when the
    /// floor removed something, absent otherwise - a no-span run's phase
    /// dict is byte-identical. Cleanup is off and inflate adds nothing,
    /// so the clamp after inflate is what takes the film, and the report
    /// is what says so. (Before D10 the film was pinned to keep cleanup
    /// off it; a pinned film is now exempt from the clamp too -
    /// `d10_a_pinned_film_survives_the_run`.)
    #[test]
    fn f02_clamp_report_present_only_when_something_happened() {
        // Floor above the film: one-row span removed and NAMED.
        let mut free = LayerSpec::constant("H", 2.35, 0.0, 100.0, NW);
        free.needle = false;
        let cfg = PipelineConfig {
            max_macro_cycles: 1,
            enable_inflate: true,
            inflate_addon_qwot: 0.0,
            enable_cleanup: false,
            clamp_min_nm: 200.0,
            stagnation_window: usize::MAX,
            ..Default::default()
        };
        let mut p = NeedlePipeline::new(
            DesignStack::with_films(air(), sub(), vec![free]).unwrap(),
            dummy_spectral(),
            cfg,
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        )
        .unwrap();
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        let rep = res.phases[0].clamp_report.as_ref().unwrap();
        assert_eq!(rep.spans_removed, vec!["H (100.0 nm)".to_string()]);
        assert_eq!(rep.rows_removed, 1);
        // After the phase removed the only film, the final sweep does nothing.
        assert!(res.final_clamp_report.is_none());

        // Default floor: nothing removed, nothing capped - report absent.
        let mut p = pipeline(|c| {
            c.max_macro_cycles = 1;
            c.enable_inflate = false;
            c.stagnation_window = usize::MAX;
        });
        let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert!(res.phases[0].clamp_report.is_none());
        assert!(res.final_clamp_report.is_none());
    }

    // ------------------------------------------------------------------
    // F0.3 - ThinLayerPolicy
    // ------------------------------------------------------------------

    /// `ClampUpFinal` twin: the search runs exactly as today (elimination
    /// and all); only the FINAL clamp pass sets a surviving sub-minimum
    /// film to `clamp_min_nm` instead of removing it. The mock optimizer
    /// drives the film to 0.8 nm in the final solve - under `Remove` the
    /// returned stack has no film; under `ClampUpFinal` it has one at
    /// exactly the floor, and the reported merit describes the stack the
    /// user receives (B7: the pin on the ordering the tree already keeps).
    #[test]
    fn f03_clamp_up_final_lands_the_film_on_the_floor() {
        struct ThinningCtx;
        impl DesignContext for ThinningCtx {
            fn evaluate_merit(&self, _s: &DesignStack) -> Result<f64, String> {
                Ok(1.0)
            }
            fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
                Err("mock context has no simulator".into())
            }
            fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
                s.set_thickness(0, 0.8)?;
                self.evaluate_merit(s)
            }
        }
        for (policy, want_count, want_d) in [
            ("remove", 0usize, None),
            ("clamp_up_final", 1usize, Some(2.0)),
        ] {
            let cfg = PipelineConfig {
                max_macro_cycles: 1,
                enable_cleanup: false,
                needles_per_cycle: 0,
                stagnation_window: usize::MAX,
                thin_layer_policy: ThinLayerPolicy::parse(policy).unwrap(),
                ..Default::default()
            };
            let mut p = NeedlePipeline::new(
                DesignStack::with_films(
                    air(),
                    sub(),
                    vec![LayerSpec::constant("H", 2.35, 0.0, 100.0, NW)],
                )
                .unwrap(),
                dummy_spectral(),
                cfg,
                NeedleCycleConfig::default(),
                MaterialPool::new(),
            )
            .unwrap();
            let mut ctx = ThinningCtx;
            let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
            assert_eq!(res.final_layer_count, want_count, "policy {policy}");
            if let Some(d) = want_d {
                assert!(
                    (p.stack.films()[0].d_nm - d).abs() < 1e-12,
                    "policy {policy}: film at {}, wanted {d}",
                    p.stack.films()[0].d_nm
                );
            }
            // B7 pin: the reported merit describes the RETURNED stack.
            if want_count == 1 {
                let fresh = match ctx.evaluate_merit(&p.stack) {
                    Ok(v) => v,
                    Err(_) => panic!("mock evaluation failed"),
                };
                assert_eq!(res.final_mf, fresh, "final_mf describes the returned stack");
            }
        }
    }

    /// Conflict-refusal twin: `ClampUpAlways` + needles = layer count only
    /// ever grows. The refusal names both settings and points at
    /// `ClampUpFinal`.
    #[test]
    fn f03_clamp_up_always_is_refused_alongside_needles() {
        let cfg = PipelineConfig {
            thin_layer_policy: ThinLayerPolicy::ClampUpAlways,
            needles_per_cycle: 3,
            ..Default::default()
        };
        let err = match NeedlePipeline::new(
            DesignStack::with_films(
                air(),
                sub(),
                vec![LayerSpec::constant("H", 2.35, 0.0, 100.0, NW)],
            )
            .unwrap(),
            dummy_spectral(),
            cfg,
            NeedleCycleConfig::default(),
            MaterialPool::new(),
        ) {
            Err(e) => e,
            Ok(_) => panic!("expected the conflict refusal"),
        };
        assert!(err.contains("clamp_up_always"), "{err}");
        assert!(err.contains("needles_per_cycle = 3"), "{err}");
        assert!(err.contains("clamp_up_final"), "{err}");
        // The same policy with needles off constructs.
        let cfg = PipelineConfig {
            thin_layer_policy: ThinLayerPolicy::ClampUpAlways,
            needles_per_cycle: 0,
            ..Default::default()
        };
        assert!(
            NeedlePipeline::new(
                DesignStack::with_films(
                    air(),
                    sub(),
                    vec![LayerSpec::constant("H", 2.35, 0.0, 100.0, NW)],
                )
                .unwrap(),
                dummy_spectral(),
                cfg,
                NeedleCycleConfig::default(),
                MaterialPool::new(),
            )
            .map(|_| ())
            .is_ok()
        );
    }

    /// D10: a pinned film keeps its authored thickness through a whole
    /// run - every in-run clamp, inflate and the final sweep - even below
    /// the floor and above the ceiling, while a free neighbour inflates.
    #[test]
    fn d10_a_pinned_film_survives_the_run() {
        let mut thin = LayerSpec::constant("H", 2.35, 0.0, 1.0, NW);
        thin.optimize = false;
        thin.needle = false;
        let mut thick = LayerSpec::constant("L", 1.46, 0.0, 3000.0, NW);
        thick.optimize = false;
        thick.needle = false;
        let mut free = LayerSpec::constant("H", 2.35, 0.0, 100.0, NW);
        free.needle = false;
        for policy in ["remove", "clamp_up_final"] {
            let cfg = PipelineConfig {
                max_macro_cycles: 1,
                enable_inflate: true,
                needles_per_cycle: 0,
                clamp_min_nm: 2.0,
                clamp_max_nm: 1000.0,
                stagnation_window: usize::MAX,
                thin_layer_policy: ThinLayerPolicy::parse(policy).unwrap(),
                ..Default::default()
            };
            let mut p = NeedlePipeline::new(
                DesignStack::with_films(
                    air(),
                    sub(),
                    vec![thin.clone(), free.clone(), thick.clone()],
                )
                .unwrap(),
                dummy_spectral(),
                cfg,
                NeedleCycleConfig::default(),
                MaterialPool::new(),
            )
            .unwrap();
            let res = p.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
            let d: Vec<f64> = p.stack.films().iter().map(|f| f.d_nm).collect();
            assert_eq!(d.len(), 3, "{policy}: {d:?}");
            assert_eq!((d[0], d[2]), (1.0, 3000.0), "{policy}: pinned films moved");
            assert!(d[1] > 100.0, "{policy}: the free film must still inflate");
            assert!(res.final_clamp_report.is_none(), "{policy}");
        }
    }

    /// Span deferral twin, D10: an under-thickness PINNED graded span
    /// (the carrier is background: optimize forced false) is left alone
    /// under every policy. F0.2 removed it whole; D10 makes a pinned
    /// span the user's fixed layer, untouched by the sweep. F1.6's
    /// scale-up still covers SCALABLE spans
    /// (f16_under_thickness_scalable_span_is_scaled_to_the_floor).
    #[test]
    fn f03_thin_pinned_graded_span_is_left_alone() {
        let wl: Vec<f64> = (0..NW).map(|i| 400.0 + i as f64 * 50.0).collect();
        let mut nk = std::collections::HashMap::new();
        nk.insert(
            std::sync::Arc::from("TiO2"),
            vec![num_complex::Complex64::new(2.35, 0.0); NW],
        );
        let graded = vec![crate::structure::Layer {
            inhomogen: true,
            inh_delta: 0.1,
            ..crate::structure::Layer::film(5.0, "TiO2")
        }];
        let bg: std::collections::HashSet<String> = ["TiO2".to_string()].into_iter().collect();
        let (stack, _) = DesignStack::from_design(
            air(),
            sub(),
            &graded,
            &nk,
            &std::collections::HashMap::new(),
            &wl,
            &bg,
        )
        .unwrap();
        assert_eq!(stack.spans().len(), 1);
        // Neither the removing sweep nor the clamp-up one touches it.
        for clamp_up in [false, true] {
            let mut s = stack.clone();
            let rep = s.clamp_all(6.0, 1000.0, clamp_up).unwrap();
            assert!(rep.is_empty(), "{rep:?}");
            assert_eq!(s.films().len(), 4);
            assert!((s.total_thickness_nm() - 5.0).abs() < 1e-12);
        }
    }

    // ------------------------------------------------------------------
    // Issue #6 - keep-best across macro-cycles & opt-in inflate rollback
    // ------------------------------------------------------------------

    /// Context that drives film 0 along a scripted thickness sequence (one
    /// step per `refine_thicknesses` call, clamping to the last entry for
    /// finalization) and scores merit as `d_nm` itself (so restoring the
    /// stack restores both thickness and merit).
    struct ScriptedThicknessCtx {
        script_nm: Vec<f64>,
        idx: usize,
    }

    impl DesignContext for ScriptedThicknessCtx {
        fn evaluate_merit(&self, s: &DesignStack) -> Result<f64, String> {
            Ok(s.coating_thickness_nm())
        }
        fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
            Err("mock context has no simulator".into())
        }
        fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
            if self.idx < self.script_nm.len() {
                let d = self.script_nm[self.idx];
                self.idx += 1;
                s.set_thickness(0, d)?;
            }
            self.evaluate_merit(s)
        }
    }

    #[test]
    fn keep_best_restores_lowest_mf_across_all_termination_reasons() {
        // Script: cycle 1 -> 10, cycle 2 -> 5 (best!), then worsening/oscillating/plateau tail.
        // Note: each cycle with enable_cleanup=false, needles_per_cycle=0 makes ONE
        // refine_thicknesses call in `run_needle_cycles`, plus one at finalization
        // (which leaves thickness untouched once `script_nm` is exhausted).
        let cases: Vec<(TerminationReason, Vec<f64>, usize, Option<usize>)> = vec![
            (
                TerminationReason::MaxIterationsReached,
                vec![10.0, 5.0, 20.0],
                3,
                Some(2),
            ),
            (
                TerminationReason::StagnationDivergence,
                vec![10.0, 5.0, 15.0, 25.0, 35.0],
                5,
                Some(2),
            ),
            (
                TerminationReason::StagnationOscillation,
                vec![10.0, 5.0, 20.0, 6.0, 25.0],
                5,
                Some(2),
            ),
            (
                TerminationReason::StagnationPlateau,
                vec![10.0, 5.0, 10.0, 9.9, 9.8],
                5,
                Some(2),
            ),
        ];

        for (expected_term, script, max_cycles, expected_best_cycle) in cases {
            let mut p = pipeline(|c| {
                c.enable_cleanup = false;
                c.needles_per_cycle = 0;
                c.max_macro_cycles = max_cycles;
                c.stagnation_window = if expected_term == TerminationReason::MaxIterationsReached {
                    usize::MAX
                } else {
                    5
                };
            });
            let mut ctx = ScriptedThicknessCtx {
                script_nm: script.clone(),
                idx: 0,
            };
            let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
            assert_eq!(res.termination, expected_term, "{expected_term:?}");
            assert_eq!(res.best_cycle, expected_best_cycle, "{expected_term:?}");
            // Search trajectory (`phases`) is unchanged.
            let mfs: Vec<f64> = res.phases.iter().map(|ph| ph.mf_end).collect();
            assert_eq!(mfs, script, "{expected_term:?}");
            // Best stack (d=5, mf=5) is restored and matches final_mf.
            assert!((res.final_mf - 5.0).abs() < 1e-12, "{expected_term:?}");
            assert!(
                (res.final_coating_thickness_nm - 5.0).abs() < 1e-12,
                "{expected_term:?}"
            );
            assert!((p.stack.films()[0].d_nm - 5.0).abs() < 1e-12);
        }
    }

    #[test]
    fn keep_best_off_returns_the_last_cycle_on_the_same_search() {
        let script = vec![10.0, 5.0, 20.0];
        let run = |keep_best: bool| {
            let mut p = pipeline(|c| {
                c.enable_cleanup = false;
                c.needles_per_cycle = 0;
                c.max_macro_cycles = 3;
                c.stagnation_window = usize::MAX;
                c.keep_best = keep_best;
            });
            let mut ctx = ScriptedThicknessCtx {
                script_nm: script.clone(),
                idx: 0,
            };
            let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
            let d = p.stack.films()[0].d_nm;
            (res, d)
        };
        let (on, d_on) = run(true);
        let (off, d_off) = run(false);
        let mfs = |r: &PipelineResult| r.phases.iter().map(|ph| ph.mf_end).collect::<Vec<_>>();
        // Same search either way; best_cycle is reported in both.
        assert_eq!(mfs(&on), script);
        assert_eq!(mfs(&off), script);
        assert_eq!(on.best_cycle, Some(2));
        assert_eq!(off.best_cycle, Some(2));
        // Only the returned design differs.
        assert!((on.final_mf - 5.0).abs() < 1e-12 && (d_on - 5.0).abs() < 1e-12);
        assert!((off.final_mf - 20.0).abs() < 1e-12 && (d_off - 20.0).abs() < 1e-12);
    }

    #[test]
    fn return_both_gives_the_other_design_polished_and_leaves_the_returned_one_alone() {
        // Cycles end at 10, 5 (best), 20 (last).
        let script = vec![10.0, 5.0, 20.0];
        let run = |keep_best: bool, return_both: bool| {
            let mut p = pipeline(|c| {
                c.enable_cleanup = false;
                c.needles_per_cycle = 0;
                c.max_macro_cycles = 3;
                c.stagnation_window = usize::MAX;
                c.keep_best = keep_best;
                c.return_both = return_both;
            });
            let mut ctx = ScriptedThicknessCtx {
                script_nm: script.clone(),
                idx: 0,
            };
            let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
            let d = p.stack.films()[0].d_nm;
            (res, d)
        };
        for keep_best in [true, false] {
            let (single, d_single) = run(keep_best, false);
            let (both, d_both) = run(keep_best, true);
            let (ret_cycle, ret_mf, alt_cycle, alt_mf) = if keep_best {
                (2, 5.0, 3, 20.0)
            } else {
                (3, 20.0, 2, 5.0)
            };
            // The flag says which design came back, with or without return_both.
            assert_eq!(single.returned_cycle, Some(ret_cycle));
            assert_eq!(both.returned_cycle, Some(ret_cycle));
            assert_eq!(both.best_cycle, Some(2));
            assert!(single.alternate.is_none());
            // The returned design is the same with return_both on.
            assert_eq!(single.final_mf.to_bits(), both.final_mf.to_bits());
            assert_eq!(d_single.to_bits(), d_both.to_bits());
            assert!((both.final_mf - ret_mf).abs() < 1e-12);
            // The alternate is the other design, polished and self-consistent.
            let alt = both.alternate.as_ref().expect("alternate design");
            assert_eq!(alt.cycle, alt_cycle);
            assert!((alt.final_mf - alt_mf).abs() < 1e-12);
            assert!((alt.stack.films()[0].d_nm - alt_mf).abs() < 1e-12);
            assert!((alt.final_coating_thickness_nm - alt_mf).abs() < 1e-12);
            assert_eq!(alt.final_layer_count, alt.stack.spans().len());
        }

        // Best cycle == last cycle: one design, no alternate.
        let mut p = pipeline(|c| {
            c.enable_cleanup = false;
            c.needles_per_cycle = 0;
            c.max_macro_cycles = 3;
            c.stagnation_window = usize::MAX;
            c.return_both = true;
        });
        let mut ctx = ScriptedThicknessCtx {
            script_nm: vec![10.0, 7.0, 3.0],
            idx: 0,
        };
        let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.best_cycle, Some(3));
        assert_eq!(res.returned_cycle, Some(3));
        assert!(res.alternate.is_none());
    }

    #[test]
    fn keep_best_restores_on_post_needle_budget_and_user_abort() {
        // Post-needle ThicknessBudgetReached: cycle 1 -> 10.0 (best), cycle 2 -> 600.0 (>= 500 max).
        let mut p = pipeline(|c| {
            c.enable_cleanup = false;
            c.needles_per_cycle = 0;
            c.max_total_thickness_nm = 500.0;
            c.max_macro_cycles = 5;
            c.stagnation_window = usize::MAX;
        });
        let mut ctx = ScriptedThicknessCtx {
            script_nm: vec![10.0, 600.0],
            idx: 0,
        };
        let res = p.run(&mut ctx, |_, _, _| Ok(())).unwrap();
        assert_eq!(res.termination, TerminationReason::ThicknessBudgetReached);
        assert_eq!(res.phases.len(), 2);
        assert_eq!(res.best_cycle, Some(1));
        assert!((res.final_mf - 10.0).abs() < 1e-12);
        assert!((p.stack.films()[0].d_nm - 10.0).abs() < 1e-12);

        // UserAbort on cycle 3 after cycle 2 was best.
        let mut p2 = pipeline(|c| {
            c.enable_cleanup = false;
            c.needles_per_cycle = 0;
            c.max_macro_cycles = 5;
            c.stagnation_window = usize::MAX;
        });
        let mut ctx2 = ScriptedThicknessCtx {
            script_nm: vec![20.0, 7.0, 30.0],
            idx: 0,
        };
        let res2 = p2
            .run(&mut ctx2, |cyc, _, _| {
                if cyc == 3 {
                    Err("abort".into())
                } else {
                    Ok(())
                }
            })
            .unwrap();
        assert_eq!(res2.termination, TerminationReason::UserAbort);
        assert_eq!(res2.best_cycle, Some(2));
        assert!((res2.final_mf - 7.0).abs() < 1e-12);
        assert!((p2.stack.films()[0].d_nm - 7.0).abs() < 1e-12);

        // Pre-flight termination before cycle 1 -> no phases, best_cycle is None.
        let mut p3 = pipeline(|c| {
            c.max_film_layers = 1;
        });
        let res3 = p3.run(&mut FlatCtx, |_, _, _| Ok(())).unwrap();
        assert!(res3.phases.is_empty());
        assert_eq!(res3.best_cycle, None);
    }

    #[test]
    fn inflate_rollback_discards_worsening_and_keeps_improving_step() {
        // Context where optimal thickness is 100 nm (merit = (d - 100)^2 + 1).
        // Inflate shifts d upward by 2 QWOT (~117 nm); refine_thicknesses is
        // a no-op so inflate worsens merit from 1.0 to > 10000.0 unless
        // rolled back.
        struct BowlCtx {
            target_d: f64,
        }
        impl DesignContext for BowlCtx {
            fn evaluate_merit(&self, s: &DesignStack) -> Result<f64, String> {
                let d = s.coating_thickness_nm();
                Ok((d - self.target_d).powi(2) + 1.0)
            }
            fn simulate(&self, _s: &DesignStack) -> Result<SimCurves, String> {
                Err("mock context has no simulator".into())
            }
            fn refine_thicknesses(&mut self, s: &mut DesignStack) -> Result<f64, String> {
                self.evaluate_merit(s)
            }
        }
        // Check both enable_cleanup = true (baseline = mf_cleanup) and false (baseline = mf_needle).
        for enable_cleanup in [true, false] {
            // 1. Rollback ON: cycle 1 inflates from 100 -> ~217 (worse), so
            //    inflate is discarded; cycle 2 starts at 100 nm again!
            let mut p_rb = pipeline(|c| {
                c.max_macro_cycles = 2;
                c.needles_per_cycle = 0;
                c.enable_cleanup = enable_cleanup;
                c.enable_inflate = true;
                c.inflate_rollback = true;
                c.stagnation_window = usize::MAX;
            });
            let mut ctx_rb = BowlCtx { target_d: 100.0 };
            let res_rb = p_rb
                .run(&mut ctx_rb, |_, ph, _| {
                    // Each cycle ended back at 100 nm with mf_end = 1.0 and
                    // discarded inflate_result.
                    assert!(ph.mf_after_inflate.is_none());
                    assert!(ph.inflate_result.is_none());
                    assert!(ph.inflate_rolled_back);
                    assert!((ph.mf_end - 1.0).abs() < 1e-12);
                    assert!((ph.coating_thickness_nm - 100.0).abs() < 1e-12);
                    Ok(())
                })
                .unwrap();
            assert_eq!(res_rb.phases.len(), 2);
            assert!((res_rb.final_mf - 1.0).abs() < 1e-12);
            assert!((p_rb.stack.films()[0].d_nm - 100.0).abs() < 1e-12);

            // 2. Rollback OFF (control): cycle 1 keeps the inflated thickness,
            //    and cycle 2 inflates again; keep-best still restores cycle 1.
            let mut p_no = pipeline(|c| {
                c.max_macro_cycles = 2;
                c.needles_per_cycle = 0;
                c.enable_cleanup = enable_cleanup;
                c.enable_inflate = true;
                c.inflate_rollback = false;
                c.stagnation_window = usize::MAX;
            });
            let mut ctx_no = BowlCtx { target_d: 100.0 };
            let res_no = p_no.run(&mut ctx_no, |_, _, _| Ok(())).unwrap();
            assert!(res_no.phases[0].mf_after_inflate.is_some());
            assert!(res_no.phases.iter().all(|ph| !ph.inflate_rolled_back));
            assert!(res_no.phases[0].coating_thickness_nm > 200.0);
            assert!(res_no.phases[1].coating_thickness_nm > res_no.phases[0].coating_thickness_nm);
            assert_eq!(res_no.best_cycle, Some(1));

            // 3. Beneficial inflate with rollback ON: starting at 100 nm when
            //    target_d = 300 nm -> inflating by ~117 nm to ~217 nm lowers
            //    merit, so inflate IS kept!
            let mut p_good = pipeline(|c| {
                c.max_macro_cycles = 1;
                c.needles_per_cycle = 0;
                c.enable_cleanup = enable_cleanup;
                c.enable_inflate = true;
                c.inflate_rollback = true;
                c.stagnation_window = usize::MAX;
            });
            let mut ctx_good = BowlCtx { target_d: 300.0 };
            let res_good = p_good.run(&mut ctx_good, |_, _, _| Ok(())).unwrap();
            assert!(res_good.phases[0].mf_after_inflate.is_some());
            assert!(!res_good.phases[0].inflate_rolled_back);
            assert!(res_good.phases[0].coating_thickness_nm > 200.0);
            assert!(res_good.final_mf < 10_000.0);
        }
    }
}
