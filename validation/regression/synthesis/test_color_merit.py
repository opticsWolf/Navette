# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Color demands end to end: bound ``compile_merit_spec`` -> merit/residuals
vs independent oracles (Rust ``color_merit`` + ``merit`` twins, plan R3)."""
import json

import numpy as np
import pytest

from navette._smatrix import build_needle_targets, compile_merit_spec
from navette.spectralweave import ColorTarget, TargetCollection
from navette.synthesis import build_merit_spec, sim_curves_from_arrays
import navette._color as C
from navette.data import load_cie_table

CMF = load_cie_table("CIE", "cmf", "CIE_xyz_1931_2deg.json")
D65 = load_cie_table("CIE", "sds", "CIE_std_illum_D65_S_D65.json")
LAM = np.asarray(CMF["lambda"], dtype=np.float64)
CX = np.asarray(CMF["x_bar(lambda)"], dtype=np.float64)
CY = np.asarray(CMF["y_bar(lambda)"], dtype=np.float64)
CZ = np.asarray(CMF["z_bar(lambda)"], dtype=np.float64)
DLAM = np.asarray(D65["lambda"], dtype=np.float64)
E65 = np.asarray(D65["S_D65(lambda)"], dtype=np.float64)


def window(a, b):
  """Interior slice [a, b] of the 1 nm tables (node-exact resample)."""
  m = (LAM >= a) & (LAM <= b)
  me = (DLAM >= a) & (DLAM <= b)
  return (LAM[m], CX[m], CY[m], CZ[m], DLAM[me], E65[me])


def demand(curve="Rs", angle=0.0, quantity="Lab", reference=(60.0, 10.0, -20.0),
           distance="DeltaE2000", weight=1.0, tables=None, names=False,
           wr=None):
  if names:
    illum, cmf = "D65", "1931_2deg"
  else:
    wl, x, y, z, el, ev = tables
    illum = {"wavelengths": el.tolist(), "values": ev.tolist()}
    cmf = {"wavelengths": wl.tolist(),
           "xyz": np.stack([x, y, z], axis=1).tolist()}
  doc = {"spectral": [], "angular": [],
         "color": [{"curve": curve, "angle_deg": angle,
                    "illuminant": illum, "observer": cmf,
                    "quantity": quantity,
                    "reference": (list(reference) if isinstance(reference, (tuple, list)) else reference),
                    "distance": distance, "weight": weight,
                    "wavelength_range": wr}],
         "cache_size": 128, "tolerance_floor": 1e-12}
  return compile_merit_spec(json.dumps(doc))


def xyz_oracle(row, wl, x, y, z, ev):
  """Pure-Python-loop XYZ (mirrors the Rust summation op-for-op).
  Aligned grids only (no resample) — callers slice interior nodes."""
  n = len(wl)
  dw = [wl[i + 1] - wl[i] for i in range(n - 1)] + [wl[-1] - wl[-2]]
  den = 0.0
  for i in range(n):
    den += ev[i] * y[i] * dw[i]
  k = 1.0 / den
  out = [0.0, 0.0, 0.0]
  for c, cc in enumerate((x, y, z)):
    s = 0.0
    for i in range(n):
      w = row[i] * ev[i] * k * dw[i]
      s += w * cc[i]
    out[c] = s
  return out


def xyy_of(xyz):
  s = xyz[0] + xyz[1] + xyz[2]
  inv = 1.0 / s
  return [xyz[0] * inv, xyz[1] * inv, xyz[1]]


def color_spec(**target):
  col = TargetCollection()
  col.add(ColorTarget(curve="Rs", **target))
  return build_merit_spec(col)


def color_sim(wl, row):
  return sim_curves_from_arrays(wl, {"Rs": row}, angles_deg=[0.0])


@pytest.mark.parametrize("target", [
    dict(quantity="uv76", distance="DeltaUV"),
    dict(quantity="Lab", distance="DeltaAB"),
    dict(quantity="LCh", distance="DeltaAB"),
    dict(quantity="Lab", distance="Channels", tolerances=(None, 1.0, 1.0)),
    dict(quantity="LCh", distance="Channels", tolerances=(None, 1.0, None)),
    dict(quantity="XyY", distance="Channels", tolerances=(1.0, 1.0, None)),
    dict(quantity="XyY", distance="DeltaXY"),
    dict(quantity="uv76", distance="Channels"),
])
def test_flat_reflector_is_neutral_against_own_white(target):
  spec = color_spec(reference="white", **target)
  sim = color_sim(LAM, np.full(LAM.size, 0.43))
  assert spec.residuals(sim)[0] == pytest.approx(0.0, abs=1e-10)


def test_lab_delta_ab_white_equals_sample_chroma():
  row = 0.43 + 0.27 * np.sin(LAM / 70.0)
  ev = np.interp(LAM, DLAM, E65)
  cmf = [v.tolist() for v in (LAM, CX, CY, CZ, ev)]
  xyz = xyz_oracle(row.tolist(), *cmf)
  white = xyz_oracle([1.0] * LAM.size, *cmf)
  _, a, b = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  spec = color_spec(quantity="Lab", reference="white", distance="DeltaAB")
  assert spec.residuals(color_sim(LAM, row))[0] == pytest.approx(np.hypot(a, b), rel=1e-12)


def test_illuminant_a_sample_against_d65_white():
  cie_a = load_cie_table("CIE", "sds", "CIE_std_illum_A_1nm_S_A.json")
  ev_a = np.interp(LAM, cie_a["lambda"], cie_a["S_A(lambda)"])
  ev_d65 = np.interp(LAM, DLAM, E65)
  cmf = [v.tolist() for v in (LAM, CX, CY, CZ)]

  def xyz_white(ev):
    return xyz_oracle([1.0] * LAM.size, *cmf, ev.tolist())

  def uv_of(xyz):
    x, y, z = xyz
    return np.array([4.0 * x, 9.0 * y]) / (x + 15.0 * y + 3.0 * z)

  white_a = xyz_white(ev_a)
  white_d65 = xyz_white(ev_d65)
  uvd65 = uv_of(white_d65)
  np.testing.assert_allclose(uvd65, [0.1978, 0.4683], rtol=0.0, atol=1e-4)
  table_a = {"wavelengths": LAM, "values": ev_a}
  table_d65 = {"wavelengths": LAM, "values": ev_d65}
  expected_uv = np.linalg.norm(uv_of(white_a) - uvd65)
  sim = color_sim(LAM, np.full(LAM.size, 0.42))
  for source in ("D65", table_d65):
    spec = color_spec(quantity="uv76", reference="white", distance="DeltaUV",
                      illuminant=table_a, reference_illuminant=source)
    assert spec.residuals(sim)[0] == pytest.approx(expected_uv, rel=1e-12)
  expected_xy = np.linalg.norm(np.array(xyy_of(white_a)[:2]) - xyy_of(white_d65)[:2])
  xy = color_spec(quantity="XyY", reference="white", distance="Channels",
                  tolerances=(1.0, 1.0, None), illuminant=table_a, reference_illuminant="D65")
  assert xy.residuals(sim)[0] == pytest.approx(expected_xy, rel=1e-12)
  delta_xy = color_spec(quantity="XyY", reference="white", distance="DeltaXY",
                        illuminant=table_a, reference_illuminant="D65")
  assert delta_xy.residuals(sim)[0] == pytest.approx(expected_xy, rel=1e-12)


@pytest.mark.parametrize("quantity,reference,distance", [
    ("Lab", (62.0, 18.0, -34.0), "DeltaE76"),
    ("Lab", (62.0, 18.0, -34.0), "DeltaE2000"),
    ("Lab", "white", "DeltaAB"),
    ("uv76", (0.18, 0.49), "DeltaUV"),
    ("XyY", (0.28, 0.36, 0.5), "DeltaXY"),
])
def test_within_radius_residual_and_gradient(quantity, reference, distance):
  wl = np.arange(400.0, 701.0, 10.0)
  angles = np.array([0.0])
  row = 0.5 + 0.2 * np.sin((wl - wl[0]) / 30.0)
  kwargs = dict(quantity=quantity, reference=reference, distance=distance,
                tolerance=0.25, weight=4.0)
  sim = color_sim(wl, row)
  baseline = color_spec(**kwargs)
  plain = baseline.residuals(sim)[0]
  d = plain * kwargs["tolerance"] / np.sqrt(kwargs["weight"])
  assert d > 0.0

  def fold_grad(spec):
    return np.asarray(build_needle_targets(spec, wl, sim, angles_deg=angles)["s"]["grads_r"]) / 2.0

  zero = color_spec(**kwargs, within=0.0)
  assert zero.residuals(sim).tobytes() == baseline.residuals(sim).tobytes()
  assert fold_grad(zero).tobytes() == fold_grad(baseline).tobytes()

  inside = color_spec(**kwargs, within=1.01 * d)
  assert inside.residuals(sim)[0].hex() == float(0.0).hex()
  assert fold_grad(inside).tobytes() == np.zeros(wl.size).tobytes()

  radius = 0.55 * d
  outside = color_spec(**kwargs, within=radius)
  want = 2.0 * (d - radius) / kwargs["tolerance"]
  assert outside.residuals(sim)[0] == pytest.approx(want, rel=1e-13)
  assert outside.merit(sim, 1e6) == pytest.approx(want**2, rel=1e-13)
  fd = np.empty(wl.size)
  for i in range(wl.size):
    plus, minus = row.copy(), row.copy()
    plus[i] += 1e-5
    minus[i] -= 1e-5
    fd[i] = (outside.merit(color_sim(wl, plus), 1e6) - outside.merit(color_sim(wl, minus), 1e6)) / 2e-5
  np.testing.assert_allclose(fold_grad(outside), fd, rtol=2e-6, atol=1e-7)


def test_uv76_delta_uv_matches_the_d65_chromaticity():
  wl, x, y, z, _, ev = window(360.0, 830.0)
  row = np.ones(wl.size)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(), z.tolist(), ev.tolist())
  denom = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2]
  uv = np.array([4.0 * xyz[0], 9.0 * xyz[1]]) / denom
  np.testing.assert_allclose(uv, [0.1978, 0.4683], rtol=0.0, atol=1e-4)
  ref = [0.18, 0.49]
  spec = color_spec(quantity="uv76", reference=ref, distance="DeltaUV", tolerance=0.02,
                    weight=4.0)
  want = 2.0 * np.linalg.norm(uv - ref) / 0.02
  assert spec.residuals(color_sim(wl, row))[0] == pytest.approx(want, rel=1e-12)
  assert spec.residuals(color_sim(wl, 0.4 * row))[0] == pytest.approx(want, rel=1e-12)
  with pytest.raises(ValueError, match="degenerate XYZ in uv76"):
    spec.residuals(color_sim(wl, 0.0 * row))


def test_xyy_delta_xy_matches_the_xy_oracle_and_ignores_y():
  wl, x, y, z, _, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(), z.tolist(), ev.tolist())
  xy = np.array(xyy_of(xyz)[:2])
  ref = (0.30, 0.36)
  want = 2.0 * np.linalg.norm(xy - ref) / 0.02
  for big_y in (0.1, 50.0):
    spec = color_spec(quantity="XyY", reference=(*ref, big_y), distance="DeltaXY",
                      tolerance=0.02, weight=4.0)
    assert spec.residuals(color_sim(wl, row))[0] == pytest.approx(want, rel=1e-12)
    assert spec.residuals(color_sim(wl, 0.4 * row))[0] == pytest.approx(want, rel=1e-12)
  with pytest.raises(ValueError, match="degenerate XYZ in xy"):
    spec.residuals(color_sim(wl, 0.0 * row))


def test_delta_ab_ignores_reference_lightness_and_lch_matches_lab():
  wl = np.arange(400.0, 701.0)
  sim = color_sim(wl, 0.6 + 0.12 * np.cos(wl / 31.0))
  lab = color_spec(reference=(35.0, 10.0, -20.0), distance="DeltaAB")
  brighter = color_spec(reference=(80.0, 10.0, -20.0), distance="DeltaAB")
  lch_ref = _lch_of([65.0, 10.0, -20.0])
  lch = color_spec(quantity="LCh", reference=lch_ref, distance="DeltaAB")
  residual = lab.residuals(sim)[0]
  assert residual > 0.0
  assert brighter.residuals(sim)[0].hex() == residual.hex()
  assert lch.residuals(sim)[0] == pytest.approx(residual, rel=1e-14)


def test_de2000_uses_all_three_factors_and_the_scalar_tolerance():
  wl, x, y, z, _, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (62.0, 18.0, -34.0)
  tables = dict(illuminant={"wavelengths": wl, "values": ev},
                observer={"wavelengths": wl, "xyz": np.column_stack((x, y, z)).tolist()})
  spec = color_spec(reference=ref, kL=1e6, kC=1.5, kH=2.5, tolerance=0.5, **tables)
  cmf = [v.tolist() for v in (wl, x, y, z, ev)]
  xyz = xyz_oracle(row.tolist(), *cmf)
  white = xyz_oracle([1.0] * wl.size, *cmf)
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)
  expected = C.delta_E_CIE2000(lab, np.array([ref]), 1e6, 1.5, 2.5, False)[0] / 0.5
  assert spec.residuals(color_sim(wl, row))[0] == pytest.approx(expected, rel=1e-12)


def test_channel_tolerances_for_scalar_pair_and_ignored_luminance():
  wl = np.arange(400.0, 701.0)
  row = 0.5 + 0.2 * np.cos(wl / 31.0)
  xy = color_spec(quantity="XyY", reference=(0.3, 0.4, 0.8), distance="Channels",
                  tolerances=(0.02, 0.03, None))
  assert xy.residuals(color_sim(wl, row))[0] == pytest.approx(
      xy.residuals(color_sim(wl, 0.5 * row))[0], rel=1e-14)
  y = color_spec(quantity="Y", reference=0.2, distance="Channels", tolerances=0.1)
  assert y.residuals(color_sim(wl, np.full(wl.size, 0.5)))[0] == pytest.approx(3.0)
  white = color_spec(quantity="White", reference=(90.0, 999.0), distance="Channels",
                     tolerances=(5.0, None))
  assert white.residuals(color_sim(LAM, np.ones(LAM.size)))[0] == pytest.approx(2.0)
  uv = color_spec(quantity="uv76", reference=(0.17, 0.46), distance="Channels",
                  tolerances=np.array([0.02, 0.02]))
  delta = color_spec(quantity="uv76", reference=(0.17, 0.46), distance="DeltaUV", tolerance=0.02)
  assert uv.residuals(color_sim(wl, row))[0] == pytest.approx(delta.residuals(color_sim(wl, row))[0])


@pytest.mark.parametrize("target", [
    dict(quantity="uv76", reference=(0.18, 0.49), distance="DeltaUV", tolerance=0.02),
    dict(reference=(62.0, 18.0, -34.0), distance="DeltaAB", tolerance=2.0),
    dict(reference=(62.0, 18.0, -34.0), distance="DeltaE2000", kL=1e6),
    dict(quantity="XyY", reference=(0.3, 0.4, 0.5), distance="Channels",
         tolerances=(0.02, 0.03, None)),
    dict(quantity="XyY", reference=(0.3, 0.4, 0.5), distance="DeltaXY", tolerance=0.02),
])
def test_new_color_needle_buckets_match_full_merit_finite_differences(target):
  wl = np.arange(400.0, 701.0, 10.0)
  row = 0.5 + 0.2 * np.sin((wl - wl[0]) / 30.0)
  spec = color_spec(**target)
  sim = color_sim(wl, row)
  fold = build_needle_targets(spec, wl, sim, angles_deg=np.array([0.0]))["s"]
  grad = np.asarray(fold["grads_r"]) / 2.0  # s-only demands fold at twice their weight.
  assert np.max(np.abs(grad)) > 1e-3
  fd = np.empty(wl.size)
  for i in range(wl.size):
    plus, minus = row.copy(), row.copy()
    plus[i] += 1e-5
    minus[i] -= 1e-5
    fd[i] = (spec.merit(color_sim(wl, plus), 1e6) - spec.merit(color_sim(wl, minus), 1e6)) / 2e-5
  np.testing.assert_allclose(grad, fd, rtol=2e-6, atol=1e-7)


def test_xyy_channels_hex_against_oracle():
  # Strictest test in the batch: fully analytic path, bitwise.
  wl, x, y, z, el, ev = window(500.0, 519.0)
  row = 0.2 + 0.6 * (wl - wl[0]) / (wl[-1] - wl[0])
  ref = (0.35, 0.36, 0.55)
  spec = demand(quantity="XyY", reference=ref, distance="Channels",
                weight=2.0, tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  assert spec.n_residuals() == 1 and len(got) == 1
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  c = xyy_of(xyz)
  f = 2.0 * sum(((a - b) / 1.0) ** 2 for a, b in zip(c, ref))
  assert got[0].hex() == (f ** 0.5).hex()
  assert spec.merit(sim, 1e6).hex() == (got[0] * got[0]).hex()


def test_lab_de00_against_color_pipeline():
  wl, x, y, z, el, ev = window(400.0, 700.0)
  assert len(wl) == 301
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (62.0, 18.0, -34.0)
  spec = demand(quantity="Lab", reference=ref, distance="DeltaE2000",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  d = C.delta_E_CIE2000(np.array([lab]), np.array([ref]), 1.0, 1.0, 1.0, False)[0]
  assert got[0] == pytest.approx(float(d), rel=1e-12)


def test_missing_curve_penalty_parity():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  spec = demand(quantity="XyY", reference=(0.3, 0.3, 0.5),
                distance="Channels",
                tables=(wl, x, y, z, el, ev))
  row = np.full((1, len(wl)), 0.5)
  full = sim_curves_from_arrays(wl, {"Rs": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(full, 1e6))
  empty = sim_curves_from_arrays(wl, {}, angles_deg=np.array([0.0]))
  assert spec.merit(empty, 1e6) == 1e6  # one penalty (shared key group)
  with pytest.raises(ValueError, match="Rs"):
    spec.residuals(empty)


def test_n_residuals_counts_color_as_one():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  spec = demand(quantity="XyY", reference=(0.3, 0.3, 0.5),
                distance="Channels", tables=(wl, x, y, z, el, ev))
  assert spec.n_residuals() == 1
  row = np.full((1, len(wl)), 0.5)
  sim = sim_curves_from_arrays(wl, {"Rs": row}, angles_deg=np.array([0.0]))
  assert len(spec.residuals(sim)) == 1


def test_named_tables_resolve():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  spec = demand(quantity="Lab", reference=(60.0, 10.0, -20.0),
                distance="DeltaE76", names=True)
  row = np.full((1, len(wl)), 0.5)
  sim = sim_curves_from_arrays(wl, {"Rs": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(sim, 1e6))


def _lch_of(lab):
  l, a, b = lab
  import math
  h = math.degrees(math.atan2(b, a))
  return [l, math.hypot(a, b), h if h >= 0 else h + 360.0]


def test_lch_channels_against_color_pipeline():
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (62.0, 18.0, 100.0)
  spec = demand(quantity="LCh", reference=ref, distance="DeltaE76",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  lch = C.Lab_to_LCHab(np.array([lab]))[0]
  # DeltaE76 path converts the LCh ref to Lab; Channels compares in LCh.
  lab_ref = C.LCHab_to_Lab(np.array([ref]))[0]
  d = C.delta_E_CIE1976(np.array([lab]), np.array([lab_ref]), )[0]
  assert got[0] == pytest.approx(float(d), rel=1e-12)


def test_lch_channels_hue_cut_twin():
  # Ref hue 181 deg past the op hue: wrapped gap is 179, raw would be 181.
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  h0 = _lch_of(lab.tolist())[2]
  ref = (60.0, 20.0, h0 + 181.0)
  spec = demand(quantity="LCh", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)[0]
  lch = C.Lab_to_LCHab(np.array([lab]))[0]
  wrap = lambda d: d - 360.0 * round(d / 360.0)
  expect = sum(((a - b) if i < 2 else wrap(a - b)) ** 2
               for i, (a, b) in enumerate(zip(lch, ref))) ** 0.5
  raw = sum((a - b) ** 2 for a, b in zip(lch, ref)) ** 0.5
  assert got == pytest.approx(expect, rel=1e-12)
  assert abs(got - raw) > 1.0  # wrapped, provably not raw


def test_oklab_channels_hex_against_pipeline():
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (0.55, 0.02, -0.03)
  spec = demand(quantity="Oklab", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  adapted = C.chromatic_adaptation_VonKries(
    np.array([xyz]), white, list(C.REF_WHITE_D65), False)[0]
  ok = C.XYZ_to_Oklab(np.array([adapted]))[0]
  f = sum((a - b) ** 2 for a, b in zip(ok, ref))
  assert got[0].hex() == (f ** 0.5).hex()


def test_y_scalar_hex_against_hand_oracle():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  row = 0.2 + 0.6 * (wl - wl[0]) / (wl[-1] - wl[0])
  spec = demand(quantity="Y", reference=0.45, distance="Channels",
                weight=2.0, tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  assert spec.n_residuals() == 1
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  f = 2.0 * ((xyz[1] - 0.45) / 1.0) ** 2
  assert got[0].hex() == (f ** 0.5).hex()


def _domwl_oracle(xyz, white, locus):
  """Independent ray-vs-locus oracle (same math, numpy scalar ops)."""
  s = sum(xyz)
  ws = sum(white)
  w = [white[0] / ws, white[1] / ws]
  p = [xyz[0] / s, xyz[1] / s]
  d = [p[0] - w[0], p[1] - w[1]]
  if d[0] * d[0] + d[1] * d[1] < 1e-18:
    return (0.0, 0.0)
  fwd, bwd = None, None
  for (ax, ay, la), (bx, by, lb) in zip(locus[:-1], locus[1:]):
    ex, ey = bx - ax, by - ay
    den = d[0] * ey - d[1] * ex
    if abs(den) < 1e-300:
      continue
    awx, awy = ax - w[0], ay - w[1]
    t = (awx * ey - awy * ex) / den
    sg = (awx * d[1] - awy * d[0]) / den
    if not (0.0 <= sg <= 1.0):
      continue
    lam = la + sg * (lb - la)
    if t > 1.0 - 1e-9 and (fwd is None or t < fwd[0]):
      fwd = (t, lam)
    u = -t
    if u > 1e-9 and (bwd is None or u < bwd[0]):
      bwd = (u, lam)
  if fwd is not None:
    return (fwd[1], 1.0 / fwd[0])
  if bwd is not None:
    return (bwd[1], -1.0 / bwd[0])
  raise AssertionError("oracle missed locus")


def test_domwl_against_independent_oracle():
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = np.exp(-((wl - 550.0) / 15.0) ** 2)
  ref = (550.0, 0.9)
  spec = demand(quantity="DomWl", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  locus = [(a / (a + b + c), b / (a + b + c), w)
           for a, b, c, w in zip(x.tolist(), y.tolist(), z.tolist(), wl.tolist())
           if a + b + c > 0]
  lam, purity = _domwl_oracle(xyz, white, locus)
  assert lam == pytest.approx(550.0, abs=3.0) and purity > 0.8
  f = ((lam - ref[0]) / 1.0) ** 2 + ((purity - ref[1]) / 1.0) ** 2
  assert got[0] == pytest.approx(f ** 0.5, rel=1e-9)


def test_srgb_channels_against_pipeline():
  # In-gamut gray ramp: kernel == bound pipeline (adapt + unclipped map).
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = np.linspace(0.05, 0.9, len(wl))
  ref = (0.5, 0.5, 0.5)
  spec = demand(quantity="sRGB", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  adapted = C.chromatic_adaptation_VonKries(
    np.array([xyz]), white, list(C.REF_WHITE_D65), False)
  rgb = C.XYZ_to_sRGB(adapted, clip=False)[0]
  f = sum((a - b) ** 2 for a, b in zip(rgb, ref))
  assert got[0] == pytest.approx(f ** 0.5, rel=1e-12)


def test_luv_channels_against_pipeline():
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (50.0, 10.0, -20.0)
  spec = demand(quantity="Luv", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  luv = C.XYZ_to_Luv(np.array([xyz]), illuminant=white)[0]
  f = sum((a - b) ** 2 for a, b in zip(luv, ref))
  assert got[0] == pytest.approx(f ** 0.5, rel=1e-12)


def test_xyz_channels_hex_against_hand_oracle():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  row = 0.2 + 0.6 * (wl - wl[0]) / (wl[-1] - wl[0])
  ref = (0.3, 0.4, 0.2)
  spec = demand(quantity="XYZ", reference=ref, distance="Channels",
                weight=2.0, tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  f = 2.0 * sum((a - b) ** 2 for a, b in zip(xyz, ref))
  assert got[0].hex() == (f ** 0.5).hex()


def test_din99_channels_against_numpy():
  # Independent oracle: Lab (via _color) -> DIN99 closed form in numpy.
  import math
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (50.0, 5.0, 5.0)
  spec = demand(quantity="Din99", reference=ref, distance="Channels",
                tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  def din99(lab):
    l, a, b = lab
    l99 = 105.509 * math.log1p(0.0158 * l)
    e = a * math.cos(math.radians(16.0)) + b * math.sin(math.radians(16.0))
    f = 0.7 * (-a * math.sin(math.radians(16.0)) + b * math.cos(math.radians(16.0)))
    g = math.hypot(e, f)
    if g < 1e-12:
      return (l99, 0.0, 0.0)
    c = math.log1p(0.045 * g) / 0.045
    h = math.atan2(f, e)
    return (l99, c * math.cos(h), c * math.sin(h))
  d = din99(lab.tolist())
  f = sum((a - b) ** 2 for a, b in zip(d, ref))
  assert got[0] == pytest.approx(f ** 0.5, rel=1e-12)


def test_white_yellow_against_hand_oracles():
  wl, x, y, z, el, ev = window(500.0, 519.0)
  row = 0.2 + 0.6 * (wl - wl[0]) / (wl[-1] - wl[0])
  xyz = xyz_oracle(row.tolist(), wl.tolist(), x.tolist(), y.tolist(),
                   z.tolist(), ev.tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  # Whiteness pair vs closed form (1e-12; same fractions, both sides).
  wspec = demand(quantity="White", reference=(90.0, 2.0), distance="Channels",
                 tables=(wl, x, y, z, el, ev))
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = wspec.residuals(sim)
  s, ws = sum(xyz), sum(white)
  w = 100.0 * xyz[1] + 800.0 * (white[0] / ws - xyz[0] / s) + 1700.0 * (white[1] / ws - xyz[1] / s)
  tw = 1000.0 * (white[0] / ws - xyz[0] / s) - 650.0 * (white[1] / ws - xyz[1] / s)
  assert got[0] == pytest.approx(((w - 90.0) ** 2 + (tw - 2.0) ** 2) ** 0.5, rel=1e-12)
  # Yellowness scalar vs E313 hand formula (HEX: identical op order).
  yspec = demand(quantity="Yellow", reference=5.0, distance="Channels",
                 tables=(wl, x, y, z, el, ev))
  goty = yspec.residuals(sim)
  yi = 100.0 * (1.3013 * xyz[0] - 1.1498 * xyz[2]) / xyz[1]
  # sqrt(r^2) rounds once vs abs(): 1e-12, not hex.
  assert goty[0] == pytest.approx(abs(yi - 5.0), rel=1e-12)


def test_wavelength_range_windows_the_sample_only():
  # Full tables + wr=[500, 519] vs oracle integrating ONLY that slice.
  # White stays full-range: oracle Lab uses the full-table white.
  wl, x, y, z, el, ev = window(400.0, 700.0)
  row = 0.5 + 0.3 * np.sin((wl - 400.0) / 300.0 * np.pi)
  ref = (60.0, 10.0, -20.0)
  spec = demand(quantity="Lab", reference=ref, distance="DeltaE2000",
                tables=(wl, x, y, z, el, ev), wr=[500.0, 519.0])
  sim = sim_curves_from_arrays(wl, {"Rs": row.reshape(1, -1)}, angles_deg=np.array([0.0]))
  got = spec.residuals(sim)
  assert spec.n_residuals() == 1 and len(got) == 1
  m = (wl >= 500.0) & (wl <= 519.0)
  xyz = xyz_oracle(row[m].tolist(), wl[m].tolist(), x[m].tolist(),
                   y[m].tolist(), z[m].tolist(), ev[m].tolist())
  white = xyz_oracle([1.0] * len(wl), wl.tolist(), x.tolist(), y.tolist(),
                     z.tolist(), ev.tolist())
  lab = C.XYZ_to_Lab(np.array([xyz]), illuminant=white)[0]
  tlab = np.asarray(ref)
  d = C.delta_E_CIE2000(np.array([lab]), np.array([ref]), 1.0, 1.0, 1.0, False)[0]
  assert got[0] == pytest.approx(float(d), rel=1e-12)
  # Reversed range refuses LOUD at compile (named, not silent).
  with pytest.raises(Exception, match="lo < hi"):
    demand(quantity="Lab", reference=ref, distance="DeltaE2000",
           tables=(wl, x, y, z, el, ev), wr=[519.0, 500.0])
