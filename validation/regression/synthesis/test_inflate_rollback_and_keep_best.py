# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for issue #6: keep-best across cycles & inflate_rollback."""

import numpy as np
import pytest

from navette._smatrix import PipelineConfig, SmatrixContext
from navette.spectralweave.target import AngularTarget, SpectralTarget, TargetCollection
from navette.synthesis import build_merit_spec
from navette.synthesis.pipeline import run_needle


WL = np.linspace(450.0, 750.0, 31)
ANGS = np.array([0.0, 30.0])
_N_H = 2.35 + 0.01j
_N_L = 1.46 + 0.0j


def _layout(stack):
    """(material, thickness) per film - the comparable part of a stack."""
    return [(f["material"], f["thickness"]) for f in stack.films()]


def _problem():
    layers = [
        (np.full(WL.shape, _N_H), 100.0),
        (np.full(WL.shape, _N_L), 80.0),
        (np.full(WL.shape, _N_H), 150.0),
    ]
    materials = {
        "H": np.full(WL.shape, _N_H),
        "L": np.full(WL.shape, _N_L),
    }
    tc = TargetCollection()
    tc.add(SpectralTarget(WL, np.full(31, 0.15), np.full(31, 0.02),
                          "s", "R", kind="e", weight=2.0, angle_deg=0.0))
    tc.add(SpectralTarget(WL, np.full(31, 0.85), np.full(31, 0.10),
                          "s", "T", kind="a", integral=True,
                          weight=3.0, angle_deg=0.0))
    tc.add(AngularTarget(600.0, np.array([0.0]),
                         np.array([0.05]), "p", "R", kind="e",
                         normalize_count=True, angles_deg=np.array([0.0])))
    return layers, ["film0", "film1", "film2"], materials, tc


def test_keep_best_restores_lowest_mf_when_inflate_diverges():
    """Keep-best restores cycle 1 when later cycles diverge under inflate."""
    layers, names, materials, tc = _problem()
    cfg = PipelineConfig(
        max_macro_cycles=4,
        needles_per_cycle=2,
        enable_cleanup=True,
        enable_inflate=True,
        stagnation_window=5,
        stagnation_divergence_count=3,
    )
    res = run_needle(
        layers=layers,
        targets=tc,
        wavelengths=WL,
        materials=materials,
        pipeline_config=cfg,
        names=names,
        angles_deg=ANGS,
    )
    phases = res["phases"]
    assert len(phases) >= 3
    mfs = [p["mf_end"] for p in phases]
    best_idx = min(range(len(mfs)), key=lambda i: mfs[i])
    assert best_idx < len(mfs) - 1, f"expected divergence after best cycle: {mfs}"
    assert res["best_cycle"] == phases[best_idx]["macro_cycle"]
    assert res["final_mf"] <= mfs[best_idx] + 1e-9
    assert res["final_mf"] < mfs[-1]

    # Reported final_mf must match the returned stack.
    spec = build_merit_spec(tc)
    ctx = SmatrixContext(spec, WL, angles_deg=ANGS)
    assert ctx.evaluate_merit(res["stack"]) == pytest.approx(res["final_mf"], rel=1e-12)


def test_keep_best_false_returns_last_cycle_on_the_same_search():
    """keep_best=False returns the last design; the search is identical."""
    layers, names, materials, tc = _problem()

    def run(keep_best):
        cfg = PipelineConfig(
            max_macro_cycles=4,
            needles_per_cycle=2,
            enable_cleanup=True,
            enable_inflate=True,
            stagnation_window=5,
            stagnation_divergence_count=3,
            keep_best=keep_best,
        )
        assert f"keep_best={'true' if keep_best else 'false'}" in repr(cfg)
        return run_needle(layers=layers, targets=tc, wavelengths=WL,
                          materials=materials, pipeline_config=cfg,
                          names=names, angles_deg=ANGS)

    best, last = run(True), run(False)
    # Same search: every phase record is identical.
    assert best["phases"] == last["phases"]
    assert best["termination"] == last["termination"]
    # best_cycle is reported in both modes.
    assert best["best_cycle"] == last["best_cycle"]
    assert best["best_cycle"] < best["phases"][-1]["macro_cycle"]
    # Only the returned design differs.
    assert best["final_mf"] < last["final_mf"]
    spec = build_merit_spec(tc)
    ctx = SmatrixContext(spec, WL, angles_deg=ANGS)
    assert ctx.evaluate_merit(last["stack"]) == pytest.approx(last["final_mf"], rel=1e-12)


@pytest.mark.parametrize("enable_cleanup", [True, False])
def test_inflate_rollback_discards_worsening_inflate_step(enable_cleanup):
    """With inflate_rollback=True, worsening inflate steps are discarded."""
    layers, names, materials, tc = _problem()
    cfg_no_rb = PipelineConfig(
        max_macro_cycles=3,
        needles_per_cycle=2,
        enable_cleanup=enable_cleanup,
        enable_inflate=True,
        inflate_rollback=False,
        stagnation_window=100,
    )
    cfg_rb = PipelineConfig(
        max_macro_cycles=3,
        needles_per_cycle=2,
        enable_cleanup=enable_cleanup,
        enable_inflate=True,
        inflate_rollback=True,
        stagnation_window=100,
    )
    assert not cfg_no_rb.__repr__().count("rollback=true")
    assert "rollback=true" in repr(cfg_rb)

    res_no_rb = run_needle(
        layers=layers, targets=tc, wavelengths=WL, materials=materials,
        pipeline_config=cfg_no_rb, names=names, angles_deg=ANGS,
    )
    res_rb = run_needle(
        layers=layers, targets=tc, wavelengths=WL, materials=materials,
        pipeline_config=cfg_rb, names=names, angles_deg=ANGS,
    )

    for p in res_rb["phases"]:
        baseline = p["mf_after_cleanup"] if enable_cleanup else p["mf_after_needle"]
        if p["mf_after_inflate"] is None:
            assert p["inflate"] is None
            assert p["inflate_rolled_back"] is True
            assert p["mf_end"] == baseline
        else:
            assert p["inflate_rolled_back"] is False
            assert p["mf_after_inflate"] <= baseline
            assert p["mf_end"] == p["mf_after_inflate"]
    assert all(p["inflate_rolled_back"] is False for p in res_no_rb["phases"])

    # At least one cycle in this problem has inflate worsen merit and roll back,
    # keeping the search away from the diverged trajectory.
    assert any(p["inflate_rolled_back"] for p in res_rb["phases"])
    assert res_rb["final_mf"] < res_no_rb["final_mf"]

    spec = build_merit_spec(tc)
    ctx = SmatrixContext(spec, WL, angles_deg=ANGS)
    assert ctx.evaluate_merit(res_rb["stack"]) == pytest.approx(res_rb["final_mf"], rel=1e-12)


def test_keep_best_never_worsens_or_breaks_joint_multi_environment():
    """Keep-best works cleanly in joint multi-environment runs too."""
    wl = np.linspace(450.0, 650.0, 21)
    h = 2.35 + 0j
    lo = 1.46 + 0j
    glass = 1.52 + 0j
    seed = [(lo, 90.0, "a"), (h, 60.0, "b"), (lo, 120.0, "c"), (h, 40.0, "d")]
    envs = [
        {"name": "bare", "stack": [{"design": "coat"}]},
        {"name": "laminated", "stack": [{"layers": [(glass, 300.0, "lam")]}, {"design": "coat"}]},
    ]
    tc = TargetCollection()
    for name in ("bare", "laminated"):
        tc.add(SpectralTarget(wl, np.zeros_like(wl), np.full_like(wl, 0.002),
                              "s", "R", environment=name, angle_deg=0.0))
    cfg = PipelineConfig(
        max_macro_cycles=3,
        needles_per_cycle=1,
        enable_cleanup=False,
        enable_inflate=False,
        thin_layer_policy="clamp_up_final",
    )
    res = run_needle(
        targets=tc,
        angles_deg=[0.0],
        wavelengths=wl,
        materials={"L": lo, "H": h},
        design={"coat": seed},
        environments=envs,
        pipeline_config=cfg,
        substrate=(glass, "sub"),
    )
    mfs = [p["mf_end"] for p in res["phases"]]
    best_idx = min(range(len(mfs)), key=lambda i: mfs[i])
    assert res["best_cycle"] == res["phases"][best_idx]["macro_cycle"]
    assert res["final_layer_count"] == res["stack"].film_count()


@pytest.mark.parametrize("keep_best", [True, False])
def test_return_both_gives_both_designs_polished(keep_best):
    """return_both returns the other design too; the returned one is unchanged."""
    layers, names, materials, tc = _problem()

    def run(return_both):
        cfg = PipelineConfig(
            max_macro_cycles=4,
            needles_per_cycle=2,
            enable_cleanup=True,
            enable_inflate=True,
            stagnation_window=5,
            stagnation_divergence_count=3,
            keep_best=keep_best,
            return_both=return_both,
        )
        return run_needle(layers=layers, targets=tc, wavelengths=WL,
                          materials=materials, pipeline_config=cfg,
                          names=names, angles_deg=ANGS)

    single, both = run(False), run(True)
    last = both["phases"][-1]["macro_cycle"]
    best = both["best_cycle"]
    assert best < last
    assert single["alternate"] is None
    # The signal: which cycle's design came back, in both modes.
    assert single["returned_cycle"] == both["returned_cycle"] == (best if keep_best else last)
    # return_both leaves the returned design exactly as it was.
    assert both["final_mf"] == single["final_mf"]
    assert _layout(both["stack"]) == _layout(single["stack"])
    # The alternate is the other design, with the same final polish.
    alt = both["alternate"]
    assert alt["cycle"] == (last if keep_best else best)
    spec = build_merit_spec(tc)
    ctx = SmatrixContext(spec, WL, angles_deg=ANGS)
    assert ctx.evaluate_merit(alt["stack"]) == pytest.approx(alt["final_mf"], rel=1e-12)
    assert alt["final_layer_count"] == alt["stack"].film_count()
    # Best and last swap places between the two keep_best settings.
    best_mf = both["final_mf"] if keep_best else alt["final_mf"]
    last_mf = alt["final_mf"] if keep_best else both["final_mf"]
    assert best_mf < last_mf


def test_return_both_joint_multi_environment():
    """return_both on a joint run: alternate synced, returned design unchanged."""
    wl = np.linspace(450.0, 650.0, 21)
    h, lo, glass = 2.35 + 0j, 1.46 + 0j, 1.52 + 0j
    seed = [(lo, 90.0, "a"), (h, 60.0, "b"), (lo, 120.0, "c"), (h, 40.0, "d")]
    envs = [
        {"name": "bare", "stack": [{"design": "coat"}]},
        {"name": "laminated", "stack": [{"layers": [(glass, 300.0, "lam")]}, {"design": "coat"}]},
    ]
    tc = TargetCollection()
    for name in ("bare", "laminated"):
        tc.add(SpectralTarget(wl, np.zeros_like(wl), np.full_like(wl, 0.002),
                              "s", "R", environment=name, angle_deg=0.0))

    def run(cycles, needles, return_both):
        cfg = PipelineConfig(max_macro_cycles=cycles, needles_per_cycle=needles,
                             enable_cleanup=False, thin_layer_policy="clamp_up_final",
                             stagnation_window=100, return_both=return_both)
        return run_needle(targets=tc, angles_deg=[0.0], wavelengths=wl,
                          materials={"L": lo, "H": h}, design={"coat": seed},
                          environments=envs, pipeline_config=cfg, substrate=(glass, "sub"))

    # This joint problem improves almost every cycle, and whether a run's
    # last cycle lands above its best depends on floating-point detail that
    # differs between platforms (5 cycles x 3 needles does on Windows, not on
    # Linux). So the invariants are checked on both branches; the alternate
    # itself is pinned deterministically by the Rust unit test and the flat
    # test above.
    for cycles, needles in ((5, 3), (12, 1), (5, 2)):
        single, both = run(cycles, needles, False), run(cycles, needles, True)
        last = both["phases"][-1]["macro_cycle"]
        assert both["returned_cycle"] == both["best_cycle"]
        assert both["final_mf"] == single["final_mf"]
        assert _layout(both["stack"]) == _layout(single["stack"])
        alt = both["alternate"]
        if both["best_cycle"] < last:
            assert alt["cycle"] == last
            assert alt["final_mf"] > both["final_mf"]
            assert alt["final_layer_count"] == alt["stack"].film_count()
        else:
            assert alt is None
