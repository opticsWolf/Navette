# SPDX-License-Identifier: MPL-2.0
"""Fits at a value the engine refuses to go beyond.

``UBF`` refuses ``Eg`` below 0 and ``gamma`` outside 0 to 3.9, and the models with
an Urbach tail refuse ``Eu`` below 0. At 90 degrees any positive ``angle_offset`` is refused while the curve has a
clear slope below, so the slope there must come from the allowed side.
"""
import numpy as np
import pytest

from navette import fit as fitting
from navette.materials import evaluate

GRID = np.linspace(400.0, 700.0, 61)
THICKNESS, OFFSET = "layer[main:0].thickness", "data[R].angle_offset"


def problem(thickness, offset, jacobian="analytic"):
    return fitting.FitProblem(
        model={
            "materials": [
                {"name": name, "model": "Konstant", "params": {"n": n}}
                for name, n in [("air", 1.0), ("glass", 1.52), ("film", 2.1)]
            ],
            "structures": [{"label": "main", "layers": [
                {"material_code": "film", "thickness_nm": thickness},
            ], "groups": []}],
        },
        environments=[fitting.Environment("s", "air", "glass", [{"structure": "main"}])],
        data=[
            fitting.Dataset("R", "Rs", GRID, np.full(61, 0.5), 0.001, angle_deg=90.0,
                            instrument={"angle_offset": offset}),
            fitting.Dataset("R0", "Rs", GRID, np.full(61, 0.5), 0.001, angle_deg=10.0),
        ],
        parameters=[fitting.Parameter(THICKNESS), fitting.Parameter(OFFSET)],
        lsq={"jacobian": jacobian},
    )


def measured(thickness, offset, start, jacobian):
    """The start with the curves of the truth as its data."""
    case = problem(*start, jacobian)
    for dataset, curve in zip(case.data, fitting.evaluate(problem(thickness, offset)).curves):
        dataset.values = np.asarray(curve.simulated)
    return case


def test_the_limit_is_one_sided():
    fitting.evaluate(problem(300.0, -1e-3))
    with pytest.raises(ValueError, match="outside"):
        fitting.evaluate(problem(300.0, 1e-3))


@pytest.mark.parametrize("jacobian", ["analytic", "fd"])
def test_a_fit_leaves_the_limit_it_starts_at(jacobian):
    report = fitting.fit(measured(300.0, -0.02, (296.0, 0.0), jacobian))
    values = {p.addr: p.value for p in report.parameters}
    assert values[THICKNESS] == pytest.approx(300.0, abs=1e-6)
    assert values[OFFSET] == pytest.approx(-0.02, abs=1e-8)


@pytest.mark.parametrize("jacobian", ["analytic", "fd"])
def test_the_errors_exist_at_the_limit(jacobian):
    """And they join up with the errors just inside it."""
    def errors(offset):
        report = fitting.evaluate(problem(300.0, offset, jacobian))
        assert report.covariance_note is None
        return [p.std_error / report.chi2_reduced**0.5 for p in report.parameters]

    assert errors(0.0) == pytest.approx(errors(-1e-6), rel=1e-4)


WL = np.linspace(250.0, 1500.0, 80)


def ubf(**osc):
    base = {"Eg": 2.0, "Ec": 4.0, "Eu": 0.15, "A": 10.0, "Gamma": 1.5, "gamma": 1.0}
    return {"model": "UBF", "params": {"osc": [{**base, **osc}], "epsilon_inf": 1.5}}


def fit_ubf(truth, start, jacobian):
    nk = evaluate(truth, WL)
    data = [fitting.NkDataset("m", "film", WL, {"n": (nk.real, 1e-3), "k": (nk.imag, 1e-3)})]
    spec, report = fitting.fit_dispersion(start, data, lsq={"jacobian": jacobian})
    return np.abs(evaluate(spec, WL) - nk).max(), spec["params"]["osc"][0], report


@pytest.mark.parametrize("jacobian", ["analytic", "fd"])
@pytest.mark.parametrize("key, value", [("Eg", 0.4), ("gamma", 0.5)])
def test_a_ubf_fit_leaves_the_zero_it_starts_at(key, value, jacobian):
    off, osc, _ = fit_ubf(ubf(**{key: value}), ubf(**{key: 0.0}), jacobian)
    assert off < 1e-9
    assert osc[key] == pytest.approx(value, rel=1e-6)


def test_the_default_bounds_of_ubf_are_the_limits_of_the_model():
    _, _, report = fit_ubf(ubf(), ubf(Eg=2.1), "analytic")
    bounds = {p.addr.split(".")[-1]: (p.lb, p.ub) for p in report.parameters}
    assert bounds["gamma"] == (0.0, 3.9)
    assert bounds["Eg"][0] == 0.0


@pytest.mark.parametrize("jacobian", ["analytic", "fd"])
@pytest.mark.parametrize("lb", [None, 0.0, -1.0], ids=["default", "zero", "negative"])
def test_a_cody_lorentz_fit_may_drive_eu_to_zero(lb, jacobian):
    """The slope probe below 0 made the tail infinite, and the fit ended in a
    PanicException, with the default bounds too."""
    def spec(eu, eg=1.64):
        return {"model": "CodyLorentz", "params": {
            "Eg": eg, "Et": 1.8, "Eu": eu, "osc": [[3.4, 60.0, 2.4, 1.0]]}}

    nk = evaluate(spec(0.0), WL)
    data = [fitting.NkDataset("m", "film", WL, {"n": (nk.real, 1e-3), "k": (nk.imag, 1e-3)})]
    free = [fitting.Parameter("material[film].Eu", lb=lb, ub=1.0),
            fitting.Parameter("material[film].Eg", lb=1.2, ub=2.2)]
    fitted, _ = fitting.fit_dispersion(spec(0.05, 1.67), data, free, lsq={"jacobian": jacobian})
    assert np.abs(evaluate(fitted, WL) - nk).max() < 1e-6
    assert 0.0 <= fitted["params"]["Eu"] < 1e-2
