# SPDX-License-Identifier: MPL-2.0
"""Fits at a value the engine refuses to go beyond.

At 90 degrees any positive ``angle_offset`` is refused while the curve has a
clear slope below, so the slope there must come from the allowed side.
"""
import numpy as np
import pytest

from navette import fit as fitting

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
