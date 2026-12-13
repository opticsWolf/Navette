# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression coverage for issue #5 at both target ingestion doors."""
import warnings
from dataclasses import replace

import numpy as np
import pytest

from navette._smatrix import build_needle_targets
from navette._spectralweave import OpticalWeaver, TargetWeaver, calculate_merit
from navette.spectralweave.target import (AngularTarget, SpectralTarget,
                                          TargetCollection)
from navette.synthesis import build_merit_spec, sim_curves_from_arrays

WL = np.linspace(450.0, 650.0, 5)


def spectral(level, mode="auto", spectral="R", *, wavelengths=WL, polarization="s", **kw):
  return SpectralTarget(wavelengths=wavelengths, values=np.full(wavelengths.size, level),
                        tolerances=np.full(wavelengths.size, 0.005), polarization=polarization,
                        spectral=spectral, kind="b", normalization_mode=mode,
                        angle_deg=0.0, **kw)


def collect(*targets):
  c = TargetCollection()
  for t in targets:
    c.add(t)
  return c


def entry(target):
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    return collect(target).build_weaver().export_entries()[0]


def norm_warnings(fn):
  with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter("always")
    fn()
  got = [w for w in rec if "normalized linearly" in str(w.message)]
  assert all(w.category is UserWarning for w in got)
  return [str(w.message) for w in got]


@pytest.mark.parametrize("level", [0.0, 1e-15, 0.0045, 0.5])
def test_absolute_reads_raw_units(level):
  e = entry(spectral(level, "absolute", band=0.002))
  assert e["mode"] == "linear" and e["norm_factor"] == 1.0
  np.testing.assert_array_equal(e["targets"], np.full(WL.size, level))
  np.testing.assert_array_equal(e["tolerances"], np.full(WL.size, 0.005))
  np.testing.assert_array_equal(e["band"], np.full(WL.size, 0.002))


@pytest.mark.parametrize("level", [0.0, 1e-15, 0.0045, 0.5, (0.0, 0.0, 0.0045, 0.0045, 0.0045)])
def test_auto_reflectance_table_uses_the_same_raw_window(level):
  target = spectral(level)
  c = collect(target)
  tw = c.build_weaver()
  (e,) = tw.export_entries()
  assert e["mode"] == "linear" and e["norm_factor"] == 1.0
  np.testing.assert_array_equal(e["targets"], target.values)
  np.testing.assert_array_equal(e["tolerances"], target.tolerances)

  values = target.values + target.tolerances
  optical = OpticalWeaver()
  optical.set_data((0.0, "s", "R"), values, WL)
  angles = np.array([0.0])
  sim = sim_curves_from_arrays(WL, {"Rs": values}, angles_deg=angles)
  spec = build_merit_spec(c)
  np.testing.assert_allclose(spec.residuals(sim), 1.0, rtol=0, atol=1e-14)
  assert calculate_merit(optical, tw) == pytest.approx(WL.size, rel=1e-14)
  auto = build_needle_targets(spec, WL, sim, angles_deg=angles)
  absolute = build_needle_targets(build_merit_spec(collect(spectral(level, "absolute"))),
                                  WL, sim, angles_deg=angles)
  assert np.any(np.asarray(auto["s"]["r"]["weights"]) > 0.0)
  for field in ("weights", "targets"):
    np.testing.assert_array_equal(auto["s"]["r"][field], absolute["s"]["r"][field])


def test_positive_high_dynamic_range_still_uses_log():
  levels = (1e-4, 1e-4, 1e-2, 1e-2, 1e-4)
  auto = entry(spectral(levels))
  explicit = entry(spectral(levels, "log"))
  assert auto["mode"] == explicit["mode"] == "log"
  assert auto["norm_factor"] == explicit["norm_factor"]
  np.testing.assert_array_equal(auto["targets"], explicit["targets"])


@pytest.mark.parametrize("level", [0.0, 1e-15])
@pytest.mark.parametrize("angular", [False, True])
def test_explicit_linear_refuses_near_zero_at_both_doors(level, angular):
  target = spectral(level, "linear")
  if angular:
    target = AngularTarget(550.0, np.full(3, level), np.full(3, 0.005), "s", "R",
                           normalization_mode="linear", angles_deg=np.array([0.0, 20.0, 40.0]))
  c = collect(target)
  for fn in (c.build_weaver, lambda: build_merit_spec(c)):
    with pytest.raises(ValueError, match=r'mean magnitude >= 1e-12.*"absolute"'):
      fn()


def test_explicit_linear_retains_relative_nonnegative_scaling():
  for level in (1e-12, 0.0045, 0.5):
    e = entry(spectral(level, "linear", wavelengths=WL[:1]))
    assert e["norm_factor"] == pytest.approx(1 / level, rel=1e-15)


@pytest.mark.parametrize("label", ["S1R", "DiattR", "RatioR"])
@pytest.mark.parametrize("angular", [False, True])
def test_auto_relative_linear_floor_at_both_doors(label, angular):
  kw = dict(polarization="u", spectral=label, kind="e")
  if label == "S1R":
    kw["stokes_input"] = (1.0, 0.0, 0.0)

  def target(level, mode):
    if angular:
      return AngularTarget(550.0, np.array([level]), np.array([0.005]),
                           angles_deg=np.array([45.0]), normalization_mode=mode, **kw)
    return SpectralTarget(WL[:1], np.array([level]), np.array([0.005]),
                          angle_deg=45.0, normalization_mode=mode, **kw)

  for level in (0.0, 1e-15, np.nextafter(1e-12, 0.0)):
    c = collect(target(level, "auto"))
    for fn in (c.build_weaver, lambda: build_merit_spec(c)):
      with pytest.raises(ValueError, match=r'"auto".*mean magnitude >= 1e-12.*"absolute"'):
        fn()
    c = collect(target(level, "absolute"))
    assert c.build_weaver().export_entries()[0]["norm_factor"] == 1.0
    build_merit_spec(c)

  c = collect(target(1e-12, "auto"))
  assert c.build_weaver().export_entries()[0]["norm_factor"] == 1e12
  build_merit_spec(c)


@pytest.mark.parametrize("last", [1.0, 1.001, 1.1])
def test_signed_stokes_table_scales_by_mean_magnitude(last):
  values = np.array([-1.0, -1.0, 1.0, last])
  t = spectral(values, spectral="S1R", wavelengths=WL[:4],
               polarization="u", stokes_input=(1.0, 0.0, 0.0))
  e = entry(t)
  assert e["mode"] == "linear"
  assert e["norm_factor"] == pytest.approx(1 / np.abs(values).mean(), rel=1e-15)
  assert e["tolerances"][0] / e["norm_factor"] == pytest.approx(0.005 * np.abs(values).mean())


@pytest.mark.parametrize("door", ["weaver", "spec"])
def test_tightening_warns_on_both_doors(door):
  def run(t):
    c = collect(t)
    return norm_warnings(c.build_weaver if door == "weaver" else lambda: build_merit_spec(c))

  for label in ("R", "T", "A", "RB", "TB", "AB"):
    got = run(spectral(0.0045, "linear", label))
    assert len(got) == 1, (label, got)
    assert "222x" in got[0] and 'normalization_mode="absolute"' in got[0]
    assert run(spectral(0.0045, "auto", label)) == []
  for quiet in (spectral(0.0045, "absolute"), spectral(0.05, "linear"), spectral(0.0),
                spectral(0.5, "linear"),
                spectral(0.0045, "linear", "DiattR", polarization="u")):
    assert run(quiet) == []


def test_angular_curve_warns_once_on_its_shared_mean():
  t = AngularTarget(wavelength=550.0, values=np.array([0.002, 0.004, 0.003]),
                    tolerances=np.full(3, 0.005), polarization="s", spectral="T",
                    kind="b", normalization_mode="linear", angles_deg=np.array([0.0, 20.0, 40.0]))
  c = collect(t)
  for fn in (c.build_weaver, lambda: build_merit_spec(c)):
    got = norm_warnings(fn)
    assert len(got) == 1 and "T is" in got[0] and "333x" in got[0], got
  c = collect(replace(t, normalization_mode="auto"))
  for fn in (c.build_weaver, lambda: build_merit_spec(c)):
    assert norm_warnings(fn) == []
  assert [e["norm_factor"] for e in c.build_weaver().export_entries()] == [1.0] * 3


def test_phase_demand_is_exempt():
  t = SpectralTarget(wavelengths=WL, values=np.full(WL.size, 0.01),
                     tolerances=np.full(WL.size, 0.05), polarization="s",
                     spectral="R", phase=True, normalization_mode="linear", angle_deg=0.0)
  assert norm_warnings(lambda: build_merit_spec(collect(t))) == []


def test_misspelt_mode_is_refused():
  with pytest.raises(ValueError, match='"absolut"'):
    spectral(0.1, "absolut")
  tw = TargetWeaver()
  with pytest.raises(ValueError, match='"relative"'):
    tw.add_spectral_target(WL, np.full(WL.size, 0.1), np.full(WL.size, 0.01),
                           "u", "R", "e", "relative", angle_deg=0.0)
  with pytest.raises(ValueError, match='"relative"'):
    tw.add_angular_target(550.0, np.array([0.1]), np.array([0.01]),
                          "u", "R", "e", "relative", angles_deg=np.array([0.0]))
