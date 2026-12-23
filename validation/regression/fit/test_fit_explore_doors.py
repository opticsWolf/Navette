# SPDX-License-Identifier: MPL-2.0
"""The array doors of tournament, benchmark and draw_truth against the JSON ones."""
import json

import numpy as np
import pytest

from navette import _fit
from navette import fit as fitting
from validation.benches.fit.bench_request_cost import problem, report_bits

STRATEGIES = [
    fitting.Strategy("one", [fitting.Stage("all", ["*"])]),
    fitting.Strategy("two", [fitting.Stage("a", ["kind=thickness"], datasets=["band-0"]),
                             fitting.Stage("b", ["kind=thickness"])]),
]


def case():
    """Every form sigma, windows, weights, environments and grids can take."""
    p = problem(4, 31)
    p.model["groups"] = [{
        "name": "film", "error_mask": [1, 0, 0, 0, 0, 0],
        "thickness_error_params": {"abs_std_dev": 0.0, "abs_variance": 0.0, "rel_std_dev": 0.02},
    }]
    a, b, c, d = p.data
    a.sigma, a.window = 0.01, (450.0, 700.0)
    b.sigma, b.weight, b.source = [0.02], 2.0, "lab"
    c.env = "sample"
    d.wavelengths = np.linspace(500.0, 600.0, 11, dtype=np.float32)
    d.values, d.sigma = np.full(11, 0.9), np.linspace(0.01, 0.02, 11)
    d.instrument = {"scale": 1.01}
    return p


def without_times(value):
    if isinstance(value, dict):
        return {k: without_times(v) for k, v in value.items() if k != "time_s"}
    if isinstance(value, list):
        return [without_times(v) for v in value]
    return value


def test_tournament_doors_match():
    p, s = case(), fitting._strategies_json(STRATEGIES)
    program, arrays, _ = fitting._program_arrays(p)
    pooled = json.loads(_fit.tournament_arrays(program, arrays, s))
    inline = json.loads(_fit.tournament_json_text(p.to_json(), s))
    assert report_bits(without_times(pooled)) == report_bits(without_times(inline))
    entries, _ = fitting.tournament(p, STRATEGIES)
    assert [e.name for e in entries] == [e["name"] for e in inline["entries"]]
    assert all(e.error is None for e in entries)


def test_benchmark_doors_match():
    p, s = case(), fitting._strategies_json(STRATEGIES)
    program, arrays, _ = fitting._program_arrays(p)
    pooled = json.loads(_fit.benchmark_arrays(program, arrays, s, [1, 2]))
    inline = json.loads(_fit.benchmark_json_text(p.to_json(), s, [1, 2]))
    assert report_bits(without_times(pooled)) == report_bits(without_times(inline))
    assert fitting.benchmark(p, STRATEGIES, [1, 2]).seeds == [1, 2]


@pytest.mark.parametrize("seed", [0, 7])
def test_draw_truth_is_what_the_json_door_gives(seed):
    p = case()
    out = json.loads(_fit.truth_json_text(p.to_json(), seed))
    expected = fitting.Truth(out["seed"], dict(out["values"]),
                             [fitting.Dataset.from_json(d) for d in out["data"]])
    actual = fitting.draw_truth(p, seed)
    assert actual.values["layer[main:0].thickness"] != 80.0
    assert report_bits(actual) == report_bits(expected)
    for a, e in zip(actual.data, expected.data, strict=True):
        for name in ("wavelengths", "values", "sigma", "angle_deg", "env", "weight"):
            assert type(getattr(a, name)) is type(getattr(e, name)), (a.id, name)


def test_draw_truth_shares_no_array_with_the_problem():
    p = case()
    truth = fitting.draw_truth(p, 3)
    before = [np.array(d.wavelengths) for d in p.data]
    for d in truth.data:
        d.wavelengths[:] = 0.0
        d.values[:] = 0.0
    assert all(np.array_equal(b, d.wavelengths) for b, d in zip(before, p.data))


def test_draw_truth_without_spectra():
    p = problem(1, 7)
    p.data = []
    p.nk_data = [fitting.NkDataset("nk", "film", [500.0, 600.0], {"n": ([2.2, 2.2], 0.01)})]
    assert fitting.draw_truth(p, 1).data == []
