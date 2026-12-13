# SPDX-License-Identifier: LGPL-3.0-or-later
"""Exposure lint: every feature-level `pub fn` in the `navette` crate must be
reachable from the PyO3 bindings (directly or through a covered entry point).

Usage: python tools/check_exposure.py [--write-allowlist]
Exit 1 (with names) when a pub fn is neither referenced in `navette-py`
nor listed in the audited `ALLOWLIST` of internal kernels.

The allowlist is a deliberate catalog, not a rug: entries are internal
helpers (sub-kernel math, cross-module plumbing, test hooks) reachable
through a listed entry point. Promoting an entry to a user feature means
binding it AND removing it here.
"""
import re
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "rust" / "navette" / "src"
BIND = ROOT / "rust" / "navette-py" / "src"

# Audited internal kernels: reachable through the entry point in parens.
ALLOWLIST = {
    # needle_operator sub-kernels (via Solver::needle_gradient)
    "admittance", "block_flux_factors", "block_intensities",
    "build_stack_fields", "build_stack_fields_range", "cascade_step",
    "cos_from_nsin", "locate_depth", "locate_depth_in",
    "locate_hosts_multiblock", "needle_dr_ddz", "needle_slopes",
    "needle_slopes4_ddz", "p_coherent_a_from_fields",
    "p_coherent_ab_from_fields", "p_coherent_from_fields",
    "p_coherent_phi_from_fields", "p_coherent_rb_from_fields",
    # Option-B color gradient buckets (via run_needle_pass hot pass)
    "p_coherent_grad_r_from_fields", "p_coherent_grad_t_from_fields",
    # color demand validator (via validate_targets binding)
    "check_color_demand",
    "p_coherent_t_from_fields", "p_coherent_tb_from_fields",
    "p_function", "p_function_multiblock", "p_multiblock_point",
    "partition_blocks", "phase_dispersion_sensitivity", "spacer_tau",
    "spectral_gradient_step", "star_real",
    # optics fast-math (via solve paths)
    "cexp_fast", "csqrt_fast", "grad_nonuniform", "reference_phase",
    "reference_wavenumber",
    # forward branch of cos(theta): the single source of truth for the branch
    # cut, called from coherent_block (4 sites) and needle_operator (R3.4).
    # Deliberately not bound -- a caller who could pick the branch themselves
    # would be picking the physics, which is exactly what the wrapper refuses.
    "forward_branch",
    # Nevot-Croce interface factors: shared by all four rtype-5 branches,
    # reached through every solve/field/needle path (R1.1)
    "nevot_croce_factors",
    # roughness cap (via Solver / DesignStack.solver_arrays): Python sets the
    # ratio as `roughness_cap` on ScatterMatrix and DesignStack; the array
    # kernel and its finite-value check have nothing more for a caller.
    "effective_roughness", "check_roughness_cap",
    # gradient expansion internals (F1.1): `mix_row` is the EMA dispatch
    # the expansion branch and the design-path homogenize call; the count
    # rule is D3's resolved formula. Both are reached through
    # Structure.expand / DesignStack.from_design; the Python gradient
    # surface (F1.5) binds its own doors, not these kernels.
    "gradient_sub_layer_count", "mix_row",
    # F1.7's re-emission pair: `expand_with_recipe_inputs` is `expand` plus
    # the recipe capture (one emission body, B2), `emit_standalone` is the
    # refresh's single-span door into it. Both run only inside the design
    # path's construction points (`DesignStack::from_design` /
    # `refresh_profiles`); the plan forbids a fourth, user-called refresh
    # point, so these stay unbound on purpose.
    "expand_with_recipe_inputs", "emit_standalone",
    # F2.4: `build_environments` and `run_environments` carried the expiry
    # "remove when F2.4 binds them" across F2.1-F2.3, and they are gone --
    # `run_design_environments` names both. The two BELOW rode along on
    # that expiry and should not have: neither is a door. They are internal
    # kernels of the two that are now bound, so they get the rationale an
    # allowlist entry is supposed to carry instead of a lapsed date.
    #
    # demand-tag resolver (via build_environments): maps a target's
    # `environment=` name onto a roster index. The Python surface names
    # environments as STRINGS and resolves them exactly once, at compile;
    # a second, caller-driven resolve is how a demand ends up scored
    # against surroundings the design never had.
    "resolve_env",
    # per-environment needle fold (via run_environments' joint sweep):
    # `build_needle_targets` is the flat twin and is itself internal. The
    # fold is meaningless without the `CompiledEnvironments` the sweep
    # holds, so there is nothing for a caller to hand it.
    "build_needle_targets_env",
    # core solver plumbing (via Solver::solve)
    "solve_point", "solve_point_intensity", "resolve_plan",
    "dispersion_channel",
    # differential-phase row derivation (PD4, via Solver::solve): the
    # per-point arg-minus-reference kernel behind the REQ_PD_TS/REQ_PD_TP
    # keys; the Python surface is the `differential_phase` view and the
    # `PDts`/`PDtp` compute keys, not this helper.
    "differential_phase_rows",
    # NOTE: until 0.5.5 this one counted as "exposed" only because
    # navette-py/src/smatrix.rs carried an UNUSED `use` of it. Deleting the
    # dead import surfaced it. A bare `use` satisfies this lint, so an
    # unused-import cleanup can turn it red -- that is the lint working, not
    # breaking. (via Solver::solve, which reads the request bits)
    "max_disp_order",
    # optimizer internals (via scan/refine bindings)
    # n_eff_bound (R3.3) is the minimizer's box; solver::nelder_refine calls it.
    "char_func", "char_func_xy", "reflection_coefficient_helper", "n_eff_bound",
    # pipeline stages (via NeedlePipeline::run / run_design)
    "run_needle_cycles", "run_needle_pass", "needle_pass_scan",
    "build_scan_sites", "build_boundary_sites", "cleanup_design", "remove_thin_layers",
    "inflate_design", "qwot_nm", "qwot_to_thickness", "round_to_qwot",
    "thickness_to_qwot", "levenberg_marquardt",
    # analytic-Jacobian internals (R4.5): reachable from Python through the
    # `jacobian="analytic"` LM path and `refine_thicknesses_report`, never
    # as standalone entry points. `levenberg_marquardt_with` needs a
    # `JacobianSource`, which is a Rust trait; `assemble_jacobian` and
    # `deposit_channel` are the two halves' seam, exercised by the cargo
    # cross-check against finite differences.
    "levenberg_marquardt_with", "assemble_jacobian", "deposit_channel",
    # backend dispatch (R4.4c): Python selects a backend by name on
    # `LmConfig(backend=...)` and reads it back on the report; the dispatch
    # itself takes a residual closure and a `JacobianSource`, both Rust
    # traits, so there is nothing to bind. `available_lsq_backends` is the part
    # a caller actually needs and it is bound.
    "solve_least_squares",
    # Same story one level down: `trust_region_reflective` is the `Trf`
    # arm of that dispatch, reachable from Python as
    # `LmConfig(backend="trf")`. It takes the same two Rust traits.
    "trust_region_reflective",
    # Native differential evolution (fit plan phase 7): the `de` / `de_best`
    # global stage of a fit strategy, reachable from Python as
    # `Stage(kind={"global": {"method": "de"}})` through the fit doors. It takes a Rust
    # cost closure, so there is nothing to bind on its own.
    "minimize",
    # General fit engine: `navette.fit` reaches it through the JSON doors
    # of `navette::fit::doors` / `fit::request` (bound in `_fit`), so these
    # are the doors' plumbing, never called on their own. A dataset's
    # channel name reaches `channel_request`, a `select` declaration
    # `select`/`addresses`, a strategy `run_strategy[_watched]` and the
    # progress callback `fit_watched`; the rest parse the request and
    # write the report and curves JSON.
    "channel_request", "select", "run_strategy", "run_strategy_watched",
    "fit_watched", "request_from_json", "request_from_program",
    "strategies_from_json", "report_json", "strategy_report_json",
    "curves_json",
    # bound as `truth_json_text` (Python `navette.fit.draw_truth`)
    "draw_truth",
    # color batch helpers (via the per-model bindings)
    "broadcast_pair", "clip01", "gamma_srgb", "inverse_gamma_srgb",
    "lab_f", "lab_f_batch", "lab_f_inv", "lab_f_inv_batch",
    "luv_to_xyz_d65", "mat3_mul", "mat3_mul_vec", "signed_pow",
    "vec_mul_mat3", "xyz_to_luv_d65", "xyz_to_uv_prime",
    "xyz_to_uv_prime_batch", "delta_e_2000_single", "delta_e_76_single",
    "delta_e_94_single", "delta_e_cmc_single", "delta_e_din99_single",
    # DIN99 coordinates (via color demand kernel)
    "lab_to_din99",
    # Rust convenience accessors. Python parses the same catalog via
    # cie_table_text/parse_cie_tables and resolves typed names in ColorTarget.
    "table", "illuminant", "observer", "cmf_1931_2deg", "illuminant_d65",
    # materials unit/grid/kk helpers (via model kernels)
    "energy_ev", "energy_ev_arr", "energy_grid", "eps2_monolog",
    "eps2_multi", "generate_from_steps", "kk_fft", "wiener_bounds",
    "wl_m", "wl_um2", "wl_um2_arr", "wl_signature",
    # spectralweave plumbing (via weaver bindings)
    "convert_unit", "norm_prefix",
    # coherent-block dual path (via solve_coherent_block_fields)
    "solve_coherent_block_fields_dual",
    # structure plumbing (via expansion/snapshot paths)
    "next_table_name", "shared_group",
    # A4 Rust consumer API (navette-ga drives the synthesis core from
    # Rust): per-material evaluation with bounds, the bounded pool label,
    # the joint scan and the staged polish. Python reaches the same work
    # through the pipeline and design-config doors, so there is nothing
    # separate to bind.
    "evaluate_library", "evaluate_library_with_bounds", "evaluate_material",
    "label_pool_with_bounds", "joint_needle_scan", "polish",
}

# Feature-level entry points: bound under a different name or reached
# through a composite call (listed so the lint stays precise).
ALIASED = {
    "validate", "evaluate", "to_state", "set_data", "from_str",
    # cie::names and cie::text are bound as cie_table_names and cie_table_text.
    "as_i32", "try_from_i32", "new", "default", "names", "text", "grid",
    "contains", "nk", "clone", "fmt",
}


def main() -> int:
    fns: dict[str, list[str]] = {}
    for p in SRC.rglob("*.rs"):
        for m in re.finditer(r"^pub fn (\w+)", p.read_text(encoding="utf-8"), re.M):
            fns.setdefault(m.group(1), []).append(str(p.relative_to(ROOT)))
    bind = "".join(p.read_text(encoding="utf-8") for p in BIND.rglob("*.rs"))
    bad = sorted(
        f for f in fns
        if f not in bind and f not in ALLOWLIST and f not in ALIASED
    )
    if bad:
        print("unexposed pub fns (bind them or allowlist with rationale):")
        for f in bad:
            print(f"  {f}  <-  {', '.join(fns[f][:2])}")
        return 1
    print(f"exposure OK ({len(fns)} pub fns, {len(ALLOWLIST)} allowlisted internals).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
