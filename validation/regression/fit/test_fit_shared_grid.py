# SPDX-License-Identifier: MPL-2.0
import json

import numpy as np
import pytest

from navette import _fit
from navette import fit as fitting
from validation.benches.fit.bench_request_cost import problem, report_bits


def data_and_nk():
    case = problem(2, 7)
    grid = case.data[0].wavelengths
    case.model["materials"][2] = {
        "name": "film", "model": "TableMaterial",
        "n_data": {"wavelengths": [620.0, 650.0, 680.0],
                   "values": [2.2, 2.25, 2.27]},
        "k_data": {"wavelengths": [620.0, 650.0, 680.0],
                   "values": [0.01, 0.02, 0.03]},
    }
    case.nk_data = [
        fitting.NkDataset("nk-0", "film", grid, {
            "n": (np.linspace(2.2, 2.25, 7), 0.01),
            "k": (np.linspace(0.01, 0.03, 7), np.linspace(0.01, 0.02, 7)),
        }),
        fitting.NkDataset("nk-1", "film", grid.copy(), {
            "n": ([2.2, 2.22, 2.24, 2.26, 2.28, 2.3, 2.32], 0.02),
        }),
    ]
    return case


def assert_same_bits(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape
    assert np.array_equal(a.view(np.uint64), b.view(np.uint64))


def test_default_keeps_per_entry_wavelengths_and_old_format(tmp_path):
    case = data_and_nk()
    expected = case.to_document()
    section = expected["sections"]["fit"]
    assert "wavelengths" not in section
    for key in ("data", "nk_data"):
        assert all("wavelengths" in entry for entry in section[key])
    assert case.to_document(shared_grid=False) == expected
    path = tmp_path / "default.json"
    case.save(path)
    assert path.read_text(encoding="utf-8") == json.dumps(expected, indent=1)


def test_shared_grid_hoists_one_copy_for_data_and_nk_data(tmp_path):
    case = data_and_nk()
    ordinary = case.to_document()
    hoisted = case.to_document(shared_grid=True)
    section = hoisted["sections"]["fit"]
    assert json.dumps(section).count('"wavelengths"') == 1
    assert section["wavelengths"] == ordinary["sections"]["fit"]["data"][0]["wavelengths"]
    for key in ("data", "nk_data"):
        assert section[key]
        assert all("wavelengths" not in entry for entry in section[key])

    path = tmp_path / "shared.json"
    case.save(path, shared_grid=True)
    assert json.loads(path.read_text(encoding="utf-8")) == hoisted
    loaded = fitting.FitProblem.load(path)
    assert loaded.to_document() == ordinary

    for original, restored in zip(case.data, loaded.data, strict=True):
        for field in ("wavelengths", "values", "sigma"):
            assert_same_bits(getattr(original, field), getattr(restored, field))
    for original, restored in zip(case.nk_data, loaded.nk_data, strict=True):
        assert_same_bits(original.wavelengths, restored.wavelengths)
        for quantity in original.columns:
            for i in (0, 1):
                assert_same_bits(original.columns[quantity][i],
                                 restored.columns[quantity][i])

    assert report_bits(fitting.evaluate(loaded)) == report_bits(fitting.evaluate(case))


@pytest.mark.parametrize("change", ["length", "last bit", "nk grid"])
def test_differing_grids_fall_back_to_ordinary_form(change):
    case = data_and_nk() if change == "nk grid" else problem(2, 7)
    if change == "length":
        case.data[1].wavelengths = case.data[1].wavelengths[:-1]
        case.data[1].values = case.data[1].values[:-1]
        case.data[1].sigma = case.data[1].sigma[:-1]
    elif change == "last bit":
        grid = case.data[1].wavelengths.copy()
        grid[-1] = np.nextafter(grid[-1], np.inf)
        case.data[1].wavelengths = grid
    else:
        grid = case.nk_data[1].wavelengths.copy()
        grid[-1] = np.nextafter(grid[-1], np.inf)
        case.nk_data[1].wavelengths = grid
    section = case.to_document(shared_grid=True)["sections"]["fit"]
    assert "wavelengths" not in section
    for key in ("data", "nk_data"):
        assert all("wavelengths" in entry for entry in section.get(key, ()))


@pytest.mark.parametrize("kind", ["data", "nk_data"])
def test_one_dataset_alone_counts_as_shared(kind):
    case = data_and_nk()
    if kind == "data":
        case.nk_data = []
    else:
        case.data = []
        case.nk_data = case.nk_data[:1]
    section = case.to_document(shared_grid=True)["sections"]["fit"]
    assert "wavelengths" in section
    assert "wavelengths" not in section[kind][0]


def test_no_datasets_writes_ordinary_form():
    case = problem(2, 7)
    case.data = []
    section = case.to_document(shared_grid=True)["sections"]["fit"]
    assert "wavelengths" not in section


def test_problem_and_strategy_are_not_mutated():
    case = data_and_nk()
    strategy = fitting.Strategy("two passes", [
        fitting.Stage("first", ["kind=thickness"], datasets=["band-0"]),
        fitting.Stage("all", ["kind=thickness"], accept="if_better"),
    ])
    strategy_before = strategy.to_json()
    before = case.to_document(strategy)
    grids = [d.wavelengths.copy() for d in [*case.data, *case.nk_data]]

    hoisted = case.to_document(strategy, shared_grid=True)

    assert case.to_document(strategy) == before
    assert strategy.to_json() == strategy_before
    fit = hoisted["sections"]["fit"]
    assert fit["strategy"] == strategy_before
    assert fit["wavelengths"] == before["sections"]["fit"]["data"][0]["wavelengths"]
    assert "wavelengths" in case.data[0].to_json()
    for dataset, grid in zip([*case.data, *case.nk_data], grids, strict=True):
        assert_same_bits(dataset.wavelengths, grid)


def test_json_door_accepts_a_hoisted_document():
    case = data_and_nk()
    ordinary = _fit.evaluate_program_json(json.dumps(case.to_document()))
    hoisted = _fit.evaluate_program_json(json.dumps(case.to_document(shared_grid=True)))
    assert report_bits(json.loads(hoisted)) == report_bits(json.loads(ordinary))
