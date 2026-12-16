# SPDX-License-Identifier: MPL-2.0
import json

import numpy as np
import pytest

from navette import _fit
from validation.benches.fit.bench_request_cost import problem


def test_fit_writer_casts_integers_and_preserves_saved_format(tmp_path):
    case = problem(1, 3)
    data = case.data[0]
    data.wavelengths = np.array([400, 500, 600], dtype=np.int32)
    data.sigma = [1, 2, 3]

    text = case.to_json()
    dataset, = json.loads(text)["sections"]["fit"]["data"]
    assert dataset["wavelengths"] == [400.0, 500.0, 600.0]
    assert dataset["sigma"] == [1.0, 2.0, 3.0]
    assert all(type(v) is float for v in dataset["wavelengths"] + dataset["sigma"])
    _fit.evaluate_program_json(text)
    restored = case.from_document(json.loads(text))
    np.testing.assert_array_equal(restored.data[0].wavelengths, data.wavelengths)
    np.testing.assert_array_equal(restored.data[0].sigma, data.sigma)

    path = tmp_path / "fit.json"
    case.save(path)
    assert path.read_text(encoding="utf-8") == json.dumps(case.to_document(), indent=1)


def test_fit_writer_nonfinite_data_is_rejected():
    case = problem(1, 3)
    case.data[0].values[1] = np.nan
    with pytest.raises(ValueError):
        _fit.evaluate_program_json(case.to_json())


def test_fit_writer_nonfinite_option_does_not_become_a_default():
    case = problem(1, 3)
    case.parameters[0].lb = np.nan
    with pytest.raises(ValueError, match="invalid JSON"):
        _fit.evaluate_program_json(case.to_json())
