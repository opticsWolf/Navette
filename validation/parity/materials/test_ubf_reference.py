# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""The UBF kernel against brute-force quadrature, over the parameter range."""

import numpy as np
import pytest
import ubf_reference as ref

from navette import _materials as native

# Eg, Ec, Eu, A, Γ, γ
SETS = {
    "typical": (3.3, 4.3, 0.08, 30.0, 1.5, 1.5),
    "steep_tail": (4.4, 6.1, 0.005, 5.0, 0.8, 2.0),
    "broad_uv": (6.0, 12.0, 0.2, 40.0, 8.0, 0.7),
    "slow_decay": (3.0, 5.0, 0.1, 0.1, 1.0, 3.0),
    "at_the_limit": (3.0, 4.0, 0.1, 1e-3, 1.0, 3.9),
    "narrow_line": (3.0, 6.0, 0.1, 1.0, 0.01, 1.2),
    "overdamped": (2.0, 1.0, 0.3, 3.0, 9.0, 0.5),
    "critical": (3.0, 4.0, 0.1, 5.0, 8.0, 2.0),
    "small_gap": (0.2, 3.0, 0.3, 3.0, 1.0, 0.4),
    "infrared": (0.0, 0.06, 0.05, 0.04, 0.03, 0.0),
}


@pytest.mark.parametrize("name", SETS)
def test_eps1_matches_quadrature(name):
    Eg, Ec, Eu, A, G, y = SETS[name]
    osc = np.array([[Eg, Ec, 1.0 / Eu, A, G, y]])
    E = np.concatenate([np.geomspace(0.03, 150.0, 40), Eg + Eu * np.array([-2.0, 0.0, 2.0]),
                        [Ec - G / 2, Ec, Ec + G / 2]])
    E = E[E > 0.01]
    got = np.asarray(native.ubf_nk(ref.HC / E, osc, 1.0)) ** 2
    want = ref.eps1(E, osc, 1.0)
    assert np.abs(got.real - want).max() < 1e-11 * max(1.0, np.abs(want - 1.0).max())
    np.testing.assert_allclose(got.imag, ref.eps2(E, osc), rtol=1e-9, atol=1e-13 * np.abs(want).max())


def test_a_wavelength_does_not_depend_on_its_neighbours():
    osc = np.array([[3.3, 4.3, 12.5, 30.0, 1.5, 1.5], [0.2, 3.0, 3.0, 3.0, 1.0, 0.4]])
    wl = np.geomspace(100.0, 20000.0, 300)  # wide: the lowest energy sets one grid
    together = np.asarray(native.ubf_nk(wl, osc, 1.0))
    alone = np.array([np.asarray(native.ubf_nk(np.array([w]), osc, 1.0))[0] for w in wl])
    np.testing.assert_allclose(together, alone, rtol=1e-11)
