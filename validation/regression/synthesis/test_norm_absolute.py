# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""``normalization_mode="absolute"`` and the small-level warning.

``linear`` (and ``auto`` when it resolves linear) divides a curve by ONE
mean, so its tolerances are fractions of that mean: an R = 0.0045 curve
reads ``tolerances=0.005`` as +-2.25e-5 raw R, an all-zero curve as
+-0.005. The seams pinned here:

  * ``absolute`` resolves as linear with nf = 1 on both doors
    (``build_weaver`` and ``build_merit_spec``), so tolerances and band
    are raw units at every level;
  * the existing modes keep their factors (the R = 0.0045 cliff is still
    there under ``auto``: the fix is opt-in until the next minor);
  * an R/T/A curve that resolves linear with nf > 20 warns on both doors,
    naming ``"absolute"``; ``absolute``, levels >= 0.05, other labels and
    ``phase=True`` demands stay quiet;
  * a misspelt mode is refused instead of resolving as ``auto``.
"""
import warnings

import numpy as np
import pytest

from navette._spectralweave import TargetWeaver
from navette.spectralweave.target import (AngularTarget, SpectralTarget,
                                          TargetCollection)
from navette.synthesis import build_merit_spec

WL = np.linspace(450.0, 650.0, 5)


def spectral(level, mode="auto", spectral="R", **kw):
  return SpectralTarget(wavelengths=WL, values=np.full(WL.size, level),
                        tolerances=np.full(WL.size, 0.005), polarization="u",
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
  return [str(w.message) for w in rec if "normalized linearly" in str(w.message)]


@pytest.mark.parametrize("level", [0.0, 1e-15, 0.0045, 0.5])
def test_absolute_reads_raw_units(level):
  e = entry(spectral(level, "absolute", band=0.002))
  assert e["mode"] == "linear" and e["norm_factor"] == 1.0
  np.testing.assert_array_equal(e["targets"], np.full(WL.size, level))
  np.testing.assert_array_equal(e["tolerances"], np.full(WL.size, 0.005))
  np.testing.assert_array_equal(e["band"], np.full(WL.size, 0.002))


def test_existing_modes_unchanged():
  assert entry(spectral(0.0))["norm_factor"] == 1.0
  assert entry(spectral(0.0045))["norm_factor"] == pytest.approx(1 / 0.0045, rel=1e-15)
  assert entry(spectral(0.5))["norm_factor"] == 2.0


@pytest.mark.parametrize("door", ["weaver", "spec"])
def test_tightening_warns_on_both_doors(door):
  def run(t):
    c = collect(t)
    return norm_warnings(c.build_weaver if door == "weaver" else lambda: build_merit_spec(c))

  for label in ("R", "T", "A", "RB", "TB", "AB"):
    for mode in ("auto", "linear"):
      got = run(spectral(0.0045, mode, label))
      assert len(got) == 1, (label, mode, got)
      assert "222x" in got[0] and 'normalization_mode="absolute"' in got[0]
  for quiet in (spectral(0.0045, "absolute"), spectral(0.05), spectral(0.0),
                spectral(0.5, "linear")):
    assert run(quiet) == []


def test_angular_curve_warns_once_on_its_shared_mean():
  t = AngularTarget(wavelength=550.0, values=np.array([0.002, 0.004, 0.003]),
                    tolerances=np.full(3, 0.005), polarization="s", spectral="T",
                    kind="b", angles_deg=np.array([0.0, 20.0, 40.0]))
  for fn in (collect(t).build_weaver, lambda: build_merit_spec(collect(t))):
    got = norm_warnings(fn)
    assert len(got) == 1 and got[0].split(":")[1].strip().startswith("T is"), got


def test_phase_demand_is_exempt():
  t = SpectralTarget(wavelengths=WL, values=np.full(WL.size, 0.01),
                     tolerances=np.full(WL.size, 0.05), polarization="s",
                     spectral="R", phase=True, angle_deg=0.0)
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
