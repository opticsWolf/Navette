# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""UBF ε₁ by brute-force quadrature, the reference for the Rust kernel.

ε₁(E) − ε∞ = (2/π) ∫₀^∞ [t·ε₂(t) − E·ε₂(E)] / (t² − E²) dt

(the subtracted term integrates to zero as a principal value). Gauss-Legendre on
panels that end at E and are graded towards every feature of the integrand, and
in ln t far out. It shares no method with the kernel: no substitution, no
poles, no grid that depends on Eu alone.
"""

import numpy as np

HC = 1239.8419843320028  # eV·nm
_X, _W = np.polynomial.legendre.leggauss(24)


def eps2(t, osc):
    """osc rows [Eg, Ec, β, A, Γ, γ]."""
    out = np.zeros_like(t)
    for Eg, Ec, beta, A, G, y in osc:
        # Numerator and denominator over max(t, 1)⁴, so that neither overflows.
        s = np.maximum(t, 1.0)
        out += A * G * Ec * (np.logaddexp(0.0, beta * (t - Eg)) / s) ** y * s ** (y - 4) / (
            ((t - Ec) / s * ((t + Ec) / s)) ** 2 + (G * (t / s) / s) ** 2)
    return out


def eps1_part(E, row):
    """One oscillator's part of ε₁ − ε∞ at the energy E."""
    Eg, Ec, beta, _, G, y = row
    osc = [row]
    top = 50.0 * max(E, Ec, Eg, G)
    steps = np.concatenate([[0.0], np.geomspace(1e-7, 1.0, 36)])
    # E: only the removable singularity, so a coarse grading does.
    edges = [np.array([0.0, E, top]), np.linspace(0.0, top, 60),
             np.geomspace(1e-9 * E, E, 30)]
    for centre, width in ((Eg, 1.0 / beta), (Ec, G)):
        for reach in (width * np.linspace(0, 45, 46), top * steps[8:]):
            edges += [centre - reach, centre + reach]
    reach = E * np.geomspace(1e-3, 1.0, 12)
    edges += [E - reach, E + reach]
    edges = np.unique(np.concatenate(edges))
    edges = edges[(edges >= 0.0) & (edges <= top)]
    edges = edges[np.concatenate([[True], np.diff(edges) > 1e-12 * top])]
    half = np.diff(edges)[:, None] / 2
    t = (edges[:-1, None] + half + half * _X).ravel()
    w = (half * _W).ravel()
    at_e = E * eps2(np.array([E]), osc)[0]
    near = np.sum(w * (t * eps2(t, osc) - at_e) / ((t - E) * (t + E)))
    # Beyond `top`: t = e^v for the first term, the second in closed form.
    v_end = np.log(top) + 38.0 / (4.0 - y)
    n = max(8, int(np.ceil(v_end - np.log(top))))
    v = np.linspace(np.log(top), v_end, n + 1)
    half = np.diff(v)[:, None] / 2
    t = np.exp((v[:-1, None] + half + half * _X).ravel())
    w = (half * _W).ravel()
    far = np.sum(w * eps2(t, osc) / ((1 - E / t) * (1 + E / t)))
    far -= at_e / (2 * E) * np.log((top + E) / (top - E))
    return 2 / np.pi * (near + far)


def eps1(E, osc, eps_inf):
    return np.array([eps_inf + sum(eps1_part(e, row) for row in osc) for e in np.atleast_1d(E)])


def ubf_nk(wl, osc, eps_inf):
    E = HC / np.asarray(wl, dtype=np.float64)
    return np.sqrt(eps1(E, osc, eps_inf) + 1j * eps2(E, osc))
