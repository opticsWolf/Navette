# SPDX-License-Identifier: MPL-2.0
import json

import numpy as np
import pytest

from navette import _fit
from navette import fit as fitting
from validation.benches.fit.bench_request_cost import problem, report_bits


def assert_same_report(actual, reference):
    for pair in zip(actual.curves, reference.curves, strict=True):
        for field in ("wavelengths", "measured", "simulated", "sigma"):
            a, b = (getattr(curve, field).view(np.uint64) for curve in pair)
            assert np.array_equal(a, b), (pair[0].id, field)
    assert report_bits(actual) == report_bits(reference)


def json_report(text, solve):
    run = _fit.fit_program_json if solve else _fit.evaluate_program_json
    return fitting.FitReport.from_json(json.loads(run(text)))


def windowed():
    case = problem(3, 51)
    a, b, c = case.data
    a.window, a.sigma = (423.0, 670.0), 0.01
    b.wavelengths = np.arange(408, 802, 6, dtype=np.int32)
    b.values = np.linspace(-0.0, 0.16, len(b.wavelengths), dtype=np.float32)
    b.values[0] = -0.0
    b.window = (408.0, 600.0)
    b.sigma = np.linspace(0.01, 0.03, len(b.wavelengths) * 2)[::2]
    c.window, c.sigma = (700.0, 773.0), [0.02]
    return case


def table_and_nk():
    case = problem(2, 7)
    grid = np.linspace(620.0, 680.0, 7)
    for dataset in case.data:
        dataset.wavelengths = grid
    case.model["materials"][2] = {
        "name": "film", "model": "TableMaterial",
        "n_data": {"wavelengths": [620.0, 650.0, 680.0], "values": [2.2, 2.25, 2.27]},
        "k_data": {"wavelengths": [620.0, 650.0, 680.0], "values": [0.01, 0.02, 0.03]},
    }
    case.nk_data = [
        fitting.NkDataset("optical constants", "film", grid, {
            "n": (np.linspace(2.2, 2.25, 7), np.linspace(0.01, 0.02, 7)),
            "k": (np.linspace(0.01, 0.03, 7), 0.02),
        }, window=(629.0, 661.0)),
        fitting.NkDataset("optical constants", "film", grid[::2], {
            "n": ([2.2, 2.22, 2.24, 2.26], [0.03]),
        }),
    ]
    return case


def staged():
    case = windowed()
    case.strategy = fitting.Strategy("two passes", [
        fitting.Stage("first", ["kind=thickness"], datasets=["band-0"]),
        fitting.Stage("all", ["kind=thickness"], accept="if_better"),
    ])
    return case


@pytest.mark.parametrize("make_case", [problem, windowed, table_and_nk, staged])
@pytest.mark.parametrize("solve", [False, True], ids=["evaluate", "fit"])
def test_fit_doors_match_bit_for_bit(make_case, solve):
    case = make_case()
    run = fitting.fit if solve else fitting.evaluate
    assert_same_report(run(case), json_report(case.to_json(), solve))


def test_array_reply_carries_only_simulation_and_kept_points():
    case = windowed()
    program, arrays, _ = fitting._program_arrays(case)
    text, pool = _fit.evaluate_program_arrays(program, arrays)
    curve = json.loads(text)["curves"][0]
    assert set(curve) == {"kind", "id", "env", "channel", "angle_deg"}
    simulated, kept = pool[0]
    assert simulated.dtype == np.float64
    assert kept.dtype == np.uint64
    a = case.data[0]
    lo, hi = a.window
    assert np.array_equal(kept, np.flatnonzero((lo <= a.wavelengths) & (a.wavelengths <= hi)))


def test_curve_reconstruction_preserves_the_bits_of_a_nonfinite_point():
    case = problem(1, 3)
    # Fits reject non-finite residuals. Supply the two reply representations
    # here to test reconstruction independently of that solver check.
    doc = json.loads(_fit.evaluate_program_json(case.to_json()))
    doc["curves"][0]["simulated"][0] = None
    expected = fitting.FitReport.from_json(doc)
    program, arrays, section = fitting._program_arrays(case)
    text, pool = _fit.evaluate_program_arrays(program, arrays)
    pool[0][0][0] = np.nan
    assert_same_report(fitting._array_report((text, pool), arrays, section), expected)


def test_progress_uses_the_original_dataset_in_the_reply():
    case = windowed()
    expected = json_report(case.to_json(), solve=True)
    events = []

    def progress(event):
        events.append(event["event"])
        if event["event"] == "stage_start":
            data = case.data[0]
            data.values[:] = 0.0
            data.id = "changed during fit"

    assert_same_report(fitting.fit(case, progress=progress), expected)
    assert events[0] == "stage_start"
    assert events[-1] == "stage_end"


@pytest.mark.parametrize("invalid, message", [
    ("range", "out of range"), ("reuse", "reused array pool entry"),
    ("unused", "unused array pool entry"), ("scalar", "in scalar slot"),
    ("malformed", "invalid array pool marker"), ("nonfinite", "non-finite value"),
])
def test_array_door_rejects_bad_pool_markers(invalid, message):
    text, arrays, _ = fitting._program_arrays(problem(1, 7))
    doc = json.loads(text)
    data = doc["sections"]["fit"]["data"][0]
    if invalid == "range":
        data["wavelengths"] = {"$pool": len(arrays)}
    elif invalid == "reuse":
        data["values"] = data["wavelengths"]
    elif invalid == "unused":
        arrays.append(np.zeros(7))
    elif invalid == "scalar":
        data["angle_deg"] = data["wavelengths"]
    elif invalid == "malformed":
        data["wavelengths"] = {"$pool": 0, "value": "unexpected"}
    else:
        arrays[data["values"]["$pool"]][0] = np.nan
    with pytest.raises(ValueError, match=message):
        _fit.evaluate_program_arrays(json.dumps(doc), arrays)


def test_hoisted_grid_loads_and_fits_like_per_entry_grid(tmp_path):
    case = table_and_nk()
    regular = case.to_document()
    hoisted = case.to_document()
    section = hoisted["sections"]["fit"]
    section["wavelengths"] = section["data"][0].pop("wavelengths")
    section["data"][1].pop("wavelengths")
    section["nk_data"][0].pop("wavelengths")
    # The second nk entry keeps its shorter explicit grid.
    path = tmp_path / "hoisted.json"
    path.write_text(json.dumps(hoisted), encoding="utf-8")
    loaded = fitting.FitProblem.load(path)
    assert loaded.to_document() == fitting.FitProblem.from_document(regular).to_document()
    assert loaded.to_document() == regular
    for solve in (False, True):
        expected = json_report(json.dumps(regular), solve)
        public_run = fitting.fit if solve else fitting.evaluate
        assert_same_report(public_run(loaded), expected)
        assert_same_report(json_report(json.dumps(hoisted), solve), expected)


def test_array_door_inherits_a_pooled_default_grid():
    case = problem(1, 7)
    program, arrays, source_section = fitting._program_arrays(case)
    doc = json.loads(program)
    section = doc["sections"]["fit"]
    section["wavelengths"] = section["data"][0].pop("wavelengths")
    reply = _fit.evaluate_program_arrays(json.dumps(doc), arrays)
    expected = json_report(case.to_json(), solve=False)
    assert_same_report(fitting._array_report(reply, arrays, source_section), expected)


@pytest.mark.parametrize("kind", ["data", "nk_data"])
@pytest.mark.parametrize("grid", ["missing", "wrong default", "wrong override"])
def test_hoisted_grid_rejects_missing_or_mismatched_grid(kind, grid):
    doc = table_and_nk().to_document()
    section = doc["sections"]["fit"]
    data = section[kind][0]
    wavelengths = data.pop("wavelengths")
    if grid == "wrong default":
        section["wavelengths"] = wavelengths[:-1]
    elif grid == "wrong override":
        section["wavelengths"] = wavelengths
        data["wavelengths"] = wavelengths[:-1]
    error = "wavelengths" if grid == "missing" else "values for .* wavelengths"
    with pytest.raises(ValueError, match=error):
        fitting.FitProblem.from_document(doc)
    with pytest.raises(ValueError, match=error):
        _fit.evaluate_program_json(json.dumps(doc))
