# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Bit-exact regression pins for oblique s/p refinement and normal-incidence fast path.

`test_needle_pin.py` only demands 0 deg; this file closes the gap by pinning:
1. A deterministic oblique-angle refine at [0, 35, 60] deg with distinct s and p
   R/T targets and dispersive weakly-absorbing materials (simulate + analytic LM
   + FD LM).
2. An oblique-only [20, 45, 65] deg stack with roughness (Nevot-Croce) and a
   strongly absorbing metal-like layer (simulate + analytic LM).
3. Normal-incidence [0] deg stacks with Gaussian (type 4) and Nevot-Croce
   (type 5) roughness and strongly absorbing layers through the Python API,
   verifying both s/p bit-equality and bit-exact parity with the pre-pass-2
   baseline `db7c08a` (before the normal-incidence fast path existed).

Digests are platform-keyed (Windows recorded from `db7c08a` release build).
"""

import hashlib
import platform

import numpy as np
import pytest

from navette._smatrix import LmConfig, SmatrixContext
from navette.spectralweave.target import SpectralTarget, TargetCollection
from navette.synthesis import build_merit_spec
from navette.synthesis.pipeline import stack_from_layers


def _canon(obj):
    if isinstance(obj, bool) or isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj.hex()
    if isinstance(obj, complex):
        return [obj.real.hex(), obj.imag.hex()]
    if isinstance(obj, dict):
        return {str(k): _canon(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_canon(x) for x in obj.ravel().tolist()]
    return repr(obj)


def _sha(payload) -> str:
    return hashlib.sha256(repr(_canon(payload)).encode("utf-8")).hexdigest()


def _dispersive_indices(wl: np.ndarray):
    lam_um = wl * 1e-3
    inv2 = 1.0 / (lam_um * lam_um)
    n_h = (2.22 + 0.045 * inv2) + 1j * (1e-4 + 2e-3 * np.exp(-(wl - 350.0) / 50.0))
    n_l = (1.45 + 0.0035 * inv2) + 1j * np.full_like(wl, 1e-5)
    n_sub = (1.505 + 0.0042 * inv2) + 0j
    n_metal = (0.15 + 0.05 * lam_um) + 1j * (2.5 + 4.5 * lam_um)
    return n_h, n_l, n_sub, n_metal


def _oblique_0_35_60_digest() -> str:
    wl = np.linspace(400.0, 800.0, 41)
    angles = np.array([0.0, 35.0, 60.0])
    n_h, n_l, n_sub, _ = _dispersive_indices(wl)
    layers, names = [], []
    for i in range(8):
        is_h = (i % 2) == 0
        qw = 550.0 / (4.0 * (2.35 if is_h else 1.46))
        d = qw * (1.0 + 0.25 * np.sin(1.7 * i + 0.4))
        layers.append((n_h if is_h else n_l, float(d)))
        names.append(f"{'H' if is_h else 'L'}{i}")

    tc = TargetCollection()
    for af in angles:
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.02 + 0.001 * af), np.full_like(wl, 0.01), "s", "R", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.12 + 0.002 * af), np.full_like(wl, 0.01), "p", "R", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.94 - 0.002 * af), np.full_like(wl, 0.01), "s", "T", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.84 - 0.001 * af), np.full_like(wl, 0.01), "p", "T", kind="e", angle_deg=float(af)))

    spec = build_merit_spec(tc)

    def fresh():
        return stack_from_layers(layers, wl, None, names=names, substrate=(n_sub, "sub"))[0]

    ctx = SmatrixContext(spec, wl, angles_deg=angles)
    sim = ctx.simulate(fresh())
    merit = float(spec.merit(sim, 1e6))
    resid = np.asarray(spec.residuals(sim))

    st_an = fresh()
    ctx_an = SmatrixContext(spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=10))
    mf_an, rep_an = ctx_an.refine_thicknesses_report(st_an)

    st_fd = fresh()
    ctx_fd = SmatrixContext(spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=5, jacobian="fd"))
    mf_fd, rep_fd = ctx_fd.refine_thicknesses_report(st_fd)

    return _sha({
        "merit": merit,
        "resid": resid,
        "an_mf": float(mf_an),
        "an_iters": int(rep_an["iterations"]),
        "an_evals": int(rep_an["evals"]),
        "an_jacs": int(rep_an["analytic_jacobians"]),
        "an_d": [float(f["thickness"]) for f in st_an.films()],
        "fd_mf": float(mf_fd),
        "fd_iters": int(rep_fd["iterations"]),
        "fd_d": [float(f["thickness"]) for f in st_fd.films()],
    })


def _oblique_rough_metal_digest() -> str:
    wl = np.linspace(400.0, 800.0, 41)
    angles = np.array([20.0, 45.0, 65.0])
    n_h, n_l, n_sub, n_metal = _dispersive_indices(wl)
    layers = [
        (n_h, 65.0),
        (n_l, 110.0),
        (n_metal, 14.0),
        (n_l, 95.0),
        (n_h, 72.0),
        (n_l, 120.0),
    ]
    names = ["H0", "L1", "M2", "L3", "H4", "L5"]
    tc = TargetCollection()
    for af in angles:
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.30 + 0.002 * af), np.full_like(wl, 0.02), "s", "R", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.15 + 0.003 * af), np.full_like(wl, 0.02), "p", "R", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.40 - 0.002 * af), np.full_like(wl, 0.02), "s", "T", kind="e", angle_deg=float(af)))
        tc.add(SpectralTarget(wl, np.full_like(wl, 0.50 - 0.002 * af), np.full_like(wl, 0.02), "p", "T", kind="e", angle_deg=float(af)))

    spec = build_merit_spec(tc)
    flags = dict(roughness=1.5, rough_type=5)

    def fresh():
        return stack_from_layers(layers, wl, None, names=names, substrate=(n_sub, "sub"), film_flags=flags)[0]

    ctx = SmatrixContext(spec, wl, angles_deg=angles)
    sim = ctx.simulate(fresh())
    st_an = fresh()
    ctx_an = SmatrixContext(spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=5))
    mf_an, rep_an = ctx_an.refine_thicknesses_report(st_an)

    return _sha({
        "merit": float(spec.merit(sim, 1e6)),
        "resid": np.asarray(spec.residuals(sim)),
        "an_mf": float(mf_an),
        "an_iters": int(rep_an["iterations"]),
        "an_d": [float(f["thickness"]) for f in st_an.films()],
    })


def _normal_rough_absorbing_digest() -> str:
    wl = np.linspace(400.0, 800.0, 41)
    angles = np.array([0.0])
    n_h, n_l, n_sub, n_metal = _dispersive_indices(wl)
    layers = [
        (n_h, 70.0),
        (n_metal, 16.0),
        (n_l, 105.0),
        (n_h, 60.0),
    ]
    names = ["H0", "M1", "L2", "H3"]
    tc = TargetCollection()
    tc.add(SpectralTarget(wl, np.full_like(wl, 0.25), np.full_like(wl, 0.02), "s", "R", kind="e", angle_deg=0.0))
    tc.add(SpectralTarget(wl, np.full_like(wl, 0.35), np.full_like(wl, 0.02), "p", "R", kind="e", angle_deg=0.0))
    tc.add(SpectralTarget(wl, np.full_like(wl, 0.45), np.full_like(wl, 0.02), "s", "T", kind="e", angle_deg=0.0))
    tc.add(SpectralTarget(wl, np.full_like(wl, 0.55), np.full_like(wl, 0.02), "p", "T", kind="e", angle_deg=0.0))
    spec = build_merit_spec(tc)

    out = {}
    for rtype in (0, 4, 5):
        flags = None if rtype == 0 else dict(roughness=1.5, rough_type=rtype)

        def fresh():
            return stack_from_layers(layers, wl, None, names=names, substrate=(n_sub, "sub"), film_flags=flags)[0]

        ctx = SmatrixContext(spec, wl, angles_deg=angles)
        sim = ctx.simulate(fresh())

        # Also verify normal-incidence s == p bit-for-bit via ScatterMatrix API
        from navette.smatrix.smatrix import ScatterMatrix
        n_amb = np.ones_like(wl, dtype=np.complex128)
        n_mat = np.vstack([n_amb, *[arr for arr, _ in layers], n_sub])
        d_arr = np.array([0.0, *[d for _, d in layers], 0.0], dtype=float)
        r_vals = np.full(len(d_arr), 0.0 if rtype == 0 else 1.5, dtype=float)
        r_vals[0] = 0.0
        r_types = np.full(len(d_arr), rtype, dtype=np.int32)
        r_types[0] = 0
        sm = ScatterMatrix(
            n_mat, d_arr, wavelengths=wl, angles_deg=angles,
            roughness_values=r_vals, roughness_types=r_types,
        )
        rt_u = sm.reflectance_transmittance(pol="u")
        assert np.array_equal(rt_u["Rs"], rt_u["Rp"])
        assert np.array_equal(rt_u["Ts"], rt_u["Tp"])

        st_an = fresh()
        ctx_an = SmatrixContext(spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=5))
        mf_an, _ = ctx_an.refine_thicknesses_report(st_an)
        out[f"rt{rtype}"] = {
            "merit": float(spec.merit(sim, 1e6)),
            "resid": np.asarray(spec.residuals(sim)),
            "an_mf": float(mf_an),
            "an_d": [float(f["thickness"]) for f in st_an.films()],
        }
    return _sha(out)


# Recorded on Windows from `db7c08a` (item 5, before pass-2 and pass-3).
# Re-recorded for 0.12.1 (AVX2+FMA kernel B2, s_left reuse B1): the two
# smooth-stack digests moved in the last bits; `oblique_rough_metal` did not,
# since rough stacks keep the scalar kernel.
# `oblique_0_35_60` re-recorded again after the AVX2 csqrt / EPS_COS / flux
# guard fixes from the 0.12.1 accuracy review (its absorbing layer had carried
# the csqrt cancellation error).
RECORDED = {
    "Windows": {
        "oblique_0_35_60": "b589328459175f0cfb0c24e18f95a88aaa3ae2e6e0c4e8000c379bb6fb4f9301",
        "oblique_rough_metal": "51e8880ba5a5346bc8d9d2c3dda46bd7cd68a00ed2477458fefc9e22603dbe3c",
        "normal_rough_absorbing": "ffb327ccbe07e30ae941009b2d43d228911c31a35413f3f1c886efeb14d7a84f",
    }
}


def test_oblique_0_35_60_pin():
    pins = RECORDED.get(platform.system())
    if pins is None:
        pytest.skip(f"no recorded oblique digest for {platform.system()}")
    d1 = _oblique_0_35_60_digest()
    d2 = _oblique_0_35_60_digest()
    assert d1 == d2
    assert d1 == pins["oblique_0_35_60"]


def test_oblique_rough_metal_pin():
    pins = RECORDED.get(platform.system())
    if pins is None:
        pytest.skip(f"no recorded oblique rough/metal digest for {platform.system()}")
    d1 = _oblique_rough_metal_digest()
    d2 = _oblique_rough_metal_digest()
    assert d1 == d2
    assert d1 == pins["oblique_rough_metal"]


def test_normal_incidence_fast_path_roughness_and_absorbing_pin():
    pins = RECORDED.get(platform.system())
    if pins is None:
        pytest.skip(f"no recorded normal rough/absorbing digest for {platform.system()}")
    d1 = _normal_rough_absorbing_digest()
    d2 = _normal_rough_absorbing_digest()
    assert d1 == d2
    assert d1 == pins["normal_rough_absorbing"]
