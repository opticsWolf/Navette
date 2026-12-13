# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Explicit incidence cosines at the Python solver boundary."""

import numpy as np
import pytest

from navette import _smatrix as native
from navette.smatrix.smatrix import Request


def _solve(indices, thicknesses, requested, *, flags=None, rough=None, **kw):
    n = len(indices)
    if flags is None:
        flags = np.zeros(n, dtype=np.int32)
    if rough is None:
        rough = np.zeros(n)
    cache = np.asarray(indices, dtype=np.complex128).view(np.float64)
    types = np.where(rough > 0.0, 5, 0).astype(np.int32)
    return native.core_engine(np.array([550.0]), np.array([1.0, 1.0]), n, cache,
                              np.array(thicknesses), flags, types, rough, 1, requested, **kw)


def test_core_engine_uses_the_cosine_for_each_angle():
    cos = np.array([1e-8, 1e-10])
    mask = Request.RS_C | Request.RP_C
    exact = _solve([1.5, 1.0], [0.0, 0.0], mask, cos_theta=cos)
    legacy = _solve([1.5, 1.0], [0.0, 0.0], mask)
    c_exit = np.sqrt(1.0 - 1.5**2 + 0j)
    for key, y0, y_exit in (("rs_c", 1.5 * cos, c_exit),
                             ("rp_c", 1.5 / cos, 1.0 / c_exit)):
        want = (y0 - y_exit) / (y0 + y_exit)
        np.testing.assert_allclose(np.ravel(exact[key]), want, rtol=0.0, atol=1e-14)
        assert np.max(np.abs(np.ravel(legacy[key]) - want)) > 1e-10


@pytest.mark.parametrize("mask,key", [(Request.RS, "Rs"), (Request.RP, "Rp"),
                                       (Request.RS | Request.RP, "Rs")])
def test_cosine_reaches_the_rough_incoherent_intensity_path(mask, key):
    indices = [1.5, 1.8 + 0.001j, 2.3, 1.7]
    d = [0.0, 1000.0, 120.0, 0.0]
    opts = dict(flags=np.array([0, 1, 0, 0], dtype=np.int32),
                rough=np.array([0.0, 2.0, 0.0, 0.0]),
                cos_theta=np.array([1e-8, 1e-10]))
    lean = _solve(indices, d, mask, **opts)[key]
    full = _solve(indices, d, mask | Request.RS_C | Request.RP_C, **opts)[key]
    np.testing.assert_array_equal(lean, full)
    assert lean.flat[0] != lean.flat[1]


def test_needle_engine_uses_and_validates_the_cosine():
    cache = np.array([1.5, 2.3, 1.7], dtype=np.complex128).view(np.float64)
    args = (np.array([550.0]), np.array([1.0, 1.0]), 3, cache,
            np.array([0.0, 100.0, 0.0]), np.zeros(3, dtype=np.int32),
            np.zeros(3), np.array([2.0 + 0j]), np.array([50.0]), native.NREQ_P)
    exact = native.needle_engine(*args, cos_theta=np.array([1e-8, 1e-10]))["P_s"]
    legacy = native.needle_engine(*args)["P_s"]
    assert np.isfinite(exact).all()
    assert exact.flat[0] != exact.flat[1]
    np.testing.assert_array_equal(legacy[0], legacy[1])
    with pytest.raises(ValueError, match="cos_theta length"):
        native.needle_engine(*args, cos_theta=np.array([1e-8]))


def test_differential_phase_references_the_supplied_cosine():
    cos = np.array([1e-8, 1e-10])
    solved = _solve([1.5, 2.3, 1.7], [0.0, 100.0, 0.0],
                    Request.TS_C | Request.PD_TS, cos_theta=cos)
    want = np.angle(np.ravel(solved["ts_c"])) - 2.0 * np.pi * 1.5 * cos / 550.0 * 100.0
    want -= 2.0 * np.pi * np.round(want / (2.0 * np.pi))
    np.testing.assert_allclose(np.ravel(solved["PDts"]), want, rtol=0.0, atol=1e-15)


def test_core_engine_rejects_inconsistent_cosine():
    with pytest.raises(ValueError, match=r"sin_theta\[0\] and cos_theta\[0\]"):
        _solve([1.5, 1.0], [0.0, 0.0], Request.RS, cos_theta=np.array([0.5, 0.0]))
