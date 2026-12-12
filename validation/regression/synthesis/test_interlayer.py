# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Gradient interlayers between two films (layer_type 3).

An interlayer names no material: its gradient runs from the film above it
to the film below it. Its width is carved out of both neighbours in
proportion to their thickness, so the three together never exceed the
neighbours' sum. An interlayer thicker than that sum is cut down when the
stack is built. The stored values are unchanged, and the stack reports them.
"""
import warnings

import numpy as np
import pytest

from navette._smatrix import PipelineConfig
from navette.materials import MaterialSpec, evaluate
from navette.spectralweave.target import SpectralTarget, TargetCollection
from navette.synthesis.pipeline import run_needle, stack_from_layers

WL = np.linspace(450.0, 750.0, 7)
H = MaterialSpec("Konstant", dict(n=2.35))
L = MaterialSpec("Konstant", dict(n=1.46))
NAMES = ["H", "G", "L"]
FLAGS = {"G": {"interlayer": True}}


def _build(dh, dg, dl, flags=FLAGS):
    return stack_from_layers([(H, dh), (None, dg), (L, dl)], WL, {},
                             names=NAMES, per_film_flags=flags)


def test_carves_the_neighbours_in_proportion():
    stack, _ = _build(60.0, 20.0, 40.0)
    f = stack.films()
    d = [x["thickness"] for x in f]
    assert d[0] == pytest.approx(48.0)
    assert d[-1] == pytest.approx(32.0)
    assert sum(d) == pytest.approx(100.0)
    # The gradient runs from the upper to the lower material, endpoints included.
    np.testing.assert_allclose(f[1]["nk"], evaluate(H, WL))
    np.testing.assert_allclose(f[-2]["nk"], evaluate(L, WL))
    (rep,) = stack.interlayers()
    assert rep["upper_material"] == "H" and rep["lower_material"] == "L"
    assert rep["width_nm"] == pytest.approx(20.0)
    assert rep["stored_nm"] == pytest.approx(20.0)
    assert rep["stored_upper_nm"] == pytest.approx(60.0)
    assert rep["stored_lower_nm"] == pytest.approx(40.0)


def test_an_oversized_interlayer_is_cut_down_with_a_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        stack, _ = _build(30.0, 500.0, 70.0)
    msgs = [str(x.message) for x in w]
    assert any("cut down" in m and "'G'" in m for m in msgs), msgs
    d = [x["thickness"] for x in stack.films()]
    assert d[0] == 0.0 and d[-1] == 0.0
    assert sum(d) == pytest.approx(100.0)
    (rep,) = stack.interlayers()
    assert rep["width_nm"] == pytest.approx(100.0)


def test_profile_mapping_is_accepted():
    flags = {"G": {"interlayer": {"ema": "Looyenga", "f_start": 0.2, "f_end": 0.8}}}
    stack, _ = _build(60.0, 20.0, 40.0, flags)
    assert stack.interlayers()[0]["width_nm"] == pytest.approx(20.0)


@pytest.mark.parametrize("layers, flags, needle", [
    # An interlayer names no material.
    ([(H, 60.0), (L, 20.0), (L, 40.0)], FLAGS, "materials from its"),
    # Its profile cannot name endpoint materials.
    ([(H, 60.0), (None, 20.0), (L, 40.0)],
     {"G": {"interlayer": {"material_b": "L"}}}, "materials from its"),
])
def test_an_interlayer_with_materials_is_refused(layers, flags, needle):
    with pytest.raises(ValueError, match=needle):
        stack_from_layers(layers, WL, {}, names=NAMES, per_film_flags=flags)


def test_the_flag_is_per_film_only():
    with pytest.raises(TypeError, match="per-film flag"):
        stack_from_layers([(H, 60.0), (None, 20.0), (L, 40.0)], WL, {},
                          names=NAMES, film_flags={"interlayer": True})


def test_an_interlayer_needs_a_film_on_each_side():
    with pytest.raises(Exception, match="interlayer"):
        stack_from_layers([(None, 20.0), (L, 40.0)], WL, {},
                          names=["G", "L"], per_film_flags=FLAGS)


def test_a_needle_run_keeps_the_interlayer_and_its_bounds():
    tc = TargetCollection()
    tc.add(SpectralTarget(WL, np.zeros_like(WL), np.full(WL.size, 0.01),
                          "s", "R", kind="e", angle_deg=0.0))
    cfg = PipelineConfig(max_macro_cycles=3, needles_per_cycle=2,
                         enable_cleanup=True, enable_inflate=False,
                         stagnation_window=100)
    res = run_needle([(H, 60.0), (None, 20.0), (L, 40.0)], tc, WL,
                     {"H": H, "L": L}, pipeline_config=cfg, names=NAMES,
                     per_film_flags=FLAGS, angles_deg=[0.0])
    stack = res["stack"]
    films = stack.films()
    assert all(f["thickness"] >= 0.0 for f in films)
    (rep,) = stack.interlayers()
    lo, hi = rep["rows"]
    assert all(f["material"] == "G" for f in films[lo:hi])
    assert rep["upper_row"] == lo - 1 and rep["lower_row"] == hi
    assert rep["upper_material"] == "H" and rep["lower_material"] == "L"
    # Cut = bound: the stored values reproduce the rows, and the
    # interlayer never exceeds its neighbours' stored sum.
    assert rep["stored_nm"] <= rep["stored_upper_nm"] + rep["stored_lower_nm"] + 1e-9
    assert rep["stored_upper_nm"] + rep["stored_lower_nm"] == pytest.approx(
        rep["upper_nm"] + rep["width_nm"] + rep["lower_nm"])
