# SPDX-License-Identifier: MPL-2.0
"""The ``kk_transform`` mark of documents with Kramers-Kronig materials (issue #8)."""
import copy
import json
import warnings

import numpy as np
import pytest

from navette.config import load_document, load_program
from navette.fit import (Dataset, Environment, FitProblem, Parameter, convert_kk_document,
                         evaluate)

GRID = np.linspace(400.0, 800.0, 9)
TL = {"name": "aSi", "model": "TaucLorentz",
      "params": {"Eg": 1.6, "epsilon_inf": 1.0,
                 "osc": [[100.0, 3.6, 2.2]]}}
AIR = {"name": "air", "model": "Konstant", "params": {"n": 1.0}}
GLASS = {"name": "glass", "model": "Konstant", "params": {"n": 1.52}}
UNMARKED = "without the 'kk_transform' mark"


def problem(film=TL):
    return FitProblem(
        model={"materials": [AIR, GLASS, copy.deepcopy(film)],
               "structures": [{"label": "main", "groups": [], "layers": [
                   {"material_code": film["name"], "thickness_nm": 30.0}]}]},
        environments=[Environment("s", "air", "glass", [{"structure": "main"}])],
        data=[Dataset("R", "Rs", GRID, np.full(9, 0.3), 0.01, angle_deg=0.0)],
        parameters=[Parameter("layer[main:0].thickness", lb=10.0, ub=60.0)])


def write(tmp_path, doc, name="doc.json"):
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


@pytest.fixture
def old(tmp_path):
    """A file as 0.12.3 wrote it: no mark."""
    doc = problem().to_document()
    del doc["kk_transform"]
    return write(tmp_path, doc)


def test_a_new_file_is_marked_and_loads_quietly(tmp_path):
    path = tmp_path / "new.json"
    problem().save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["kk_transform"] == 2
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = FitProblem.load(path)
        load_program(path, GRID)
        FitProblem.from_document(problem().to_document())
    assert loaded.to_document() == problem().to_document()
    evaluate(loaded)


def test_other_materials_leave_the_file_as_it_was(tmp_path):
    film = {"name": "film", "model": "Konstant", "params": {"n": 2.2}}
    doc = problem(film).to_document()
    assert "kk_transform" not in doc
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FitProblem.load(write(tmp_path, doc))


def test_an_old_file_warns_once_and_names_the_material(old):
    for load in (FitProblem.load, load_document, lambda p: load_program(p, GRID),
                 lambda p: FitProblem.from_document(json.loads(p.read_text(encoding="utf-8")))):
        with pytest.warns(UserWarning, match=UNMARKED) as caught:
            load(old)
        assert len(caught) == 1
        assert "aSi" in str(caught[0].message)


def test_the_warning_points_at_the_caller(old):
    with pytest.warns(UserWarning, match=UNMARKED) as caught:
        FitProblem.load(old)
        FitProblem.from_document(json.loads(old.read_text(encoding="utf-8")))
        load_document(old)
        load_program(old, GRID)
    assert [w.filename for w in caught] == [__file__] * 4


def test_saving_an_old_file_again_does_not_mark_it(old, tmp_path):
    with pytest.warns(UserWarning, match=UNMARKED):
        loaded = FitProblem.load(old)
    again = tmp_path / "again.json"
    loaded.save(again)
    with pytest.warns(UserWarning, match=UNMARKED):
        FitProblem.load(again)


def test_nested_and_standalone_materials_are_seen(tmp_path):
    alloy = {"name": "alloy", "model": "EMA", "params": {
        "constituents": [{"model": TL["model"], "params": TL["params"]}]}}
    doc = {"schema_version": 4, "kind": "materials", "materials": [AIR, alloy]}
    with pytest.warns(UserWarning, match="alloy"):
        load_document(write(tmp_path, doc))


def test_the_converter_marks_what_it_converted(old, tmp_path):
    doc = json.loads(old.read_text(encoding="utf-8"))
    out, _ = convert_kk_document(doc, "keep", window=(400, 800))
    assert out["kk_transform"] == 2 and "kk_transform" not in doc
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        FitProblem.load(write(tmp_path, out, "converted.json"))
    with pytest.raises(ValueError, match="already belong"):
        convert_kk_document(out, "keep", window=(400, 800))


@pytest.mark.parametrize("mark", [1, 3, "2", None])
def test_an_unknown_mark_is_refused(old, mark):
    doc = json.loads(old.read_text(encoding="utf-8"))
    doc["kk_transform"] = mark
    with pytest.raises(ValueError, match="kk_transform"):
        load_document(write(old.parent, doc, "bad.json"))
