# SPDX-License-Identifier: MPL-2.0
"""``fit(..., curves=)`` and ``evaluate(..., curves=)``."""
import json

import pytest

from navette import _fit
from navette import fit as fitting
from validation.benches.fit.bench_request_cost import problem, report_bits


def staged():
    case = problem(3, 51)
    case.strategy = fitting.Strategy("two passes", [
        fitting.Stage("first", ["kind=thickness"], datasets=["band-0"]),
        fitting.Stage("all", ["kind=thickness"]),
    ])
    return case


@pytest.mark.parametrize("make_case", [lambda: problem(3, 51), staged], ids=["plain", "staged"])
@pytest.mark.parametrize("run", [fitting.fit, fitting.evaluate])
def test_only_the_curves_are_missing(make_case, run):
    full, none = run(make_case()), run(make_case(), curves="none")
    assert len(full.curves) == 3
    assert none.curves == []
    full.curves = []
    assert report_bits(none) == report_bits(full)


def test_full_is_the_default():
    assert report_bits(fitting.fit(problem(1, 7))) == report_bits(
        fitting.fit(problem(1, 7), curves="full"))


def test_the_engine_sends_no_curves():
    program, arrays, _ = fitting._program_arrays(problem(2, 7))
    text, pool = _fit.evaluate_program_arrays(program, arrays, False)
    assert json.loads(text)["curves"] == [] and pool == []


@pytest.mark.parametrize("bad", ["simulated", "", None, True, False])
def test_other_values_are_refused_before_the_fit(bad):
    started = []
    with pytest.raises(ValueError, match="'full' or 'none'"):
        fitting.fit(problem(1, 7), progress=started.append, curves=bad)
    with pytest.raises(ValueError, match="'full' or 'none'"):
        fitting.evaluate(problem(1, 7), curves=bad)
    assert not started


def test_plot_fit_names_the_missing_curves():
    with pytest.raises(ValueError, match="curves='none'"):
        fitting.plot_fit(fitting.evaluate(problem(1, 7), curves="none"))
