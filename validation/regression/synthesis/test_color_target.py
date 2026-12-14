# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Color Python surface: ``ColorTarget`` validation mirrors native messages,
_dump resolution, ``build_merit_spec`` color section, TargetSet roundtrip
(plan R5). Program documents carry no targets section (materials/groups/
structure/architect/program only), so the roundtrip is TargetSet JSON —
dump -> JSON -> compile -> same merit."""
import json

import numpy as np
import pytest

from navette.spectralweave import ColorTarget, TargetCollection
from navette.synthesis import build_merit_spec, sim_curves_from_arrays
from navette.data import load_cie_table

WL = np.linspace(500., 519., 20)


def test_construction_refusals_mirror_native():
  with pytest.raises(ValueError, match="front R/T"):
    ColorTarget(curve="Nope")
  with pytest.raises(ValueError, match="back-incidence"):
    ColorTarget(curve="RBs")
  with pytest.raises(ValueError, match="unknown quantity"):
    ColorTarget(quantity="Nope")
  with pytest.raises(ValueError, match="unknown distance"):
    ColorTarget(distance="DIN99")
  with pytest.raises(ValueError, match="scalar reference"):
    ColorTarget(reference=1.5)
  with pytest.raises(ValueError, match="pair reference"):
    ColorTarget(reference=[1.0, 2.0])
  with pytest.raises(ValueError, match="\\[3\\] triple"):
    ColorTarget(reference=[1.0, 2.0, 3.0, 4.0])
  with pytest.raises(ValueError, match="unknown illuminant"):
    ColorTarget(illuminant="F2")
  # Defaults construct clean.
  ColorTarget()
  ColorTarget(quantity="XyY", reference=(0.3, 0.3, 0.5), distance="Channels")
  ColorTarget(quantity="XyY", reference=(0.3, 0.3, 0.5), distance="DeltaXY", within=0.004)
  ColorTarget(quantity="XyY", reference="white", distance="DeltaXY", reference_illuminant="D65")


@pytest.mark.parametrize("kwargs,message", [
    (dict(distance="DeltaUV"), "needs quantity 'uv76'"),
    (dict(distance="DeltaXY"), "needs quantity 'XyY'"),
    (dict(quantity="uv76", reference=[0.2, 0.5], distance="DeltaXY"), "needs quantity 'XyY'"),
    (dict(quantity="XyY", reference=(0.3, 0.3, 0.5), distance="DeltaXY",
          tolerances=(1.0, 1.0, None)), "use scalar 'tolerance'"),
    (dict(quantity="uv76", reference=[0.2, 0.5], distance="DeltaAB"), "needs quantity 'Lab' or 'LCh'"),
    (dict(quantity="uv76", reference=[0.2, 0.5]), "takes 'DeltaUV' or 'Channels'"),
    (dict(quantity="uv76", distance="DeltaUV"), "pair reference"),
    (dict(distance="Channels", tolerances=(1.0, 2.0)), "3 channel"),
    (dict(quantity="Y", reference=0.5, distance="Channels", tolerances=(1.0, 2.0)), "1 channel"),
    (dict(distance="Channels", tolerances=(None, None, None)), "at least one"),
    (dict(distance="Channels", tolerances=0.0), r"tolerances.*finite and > 0"),
    (dict(distance="Channels", tolerances=[1.0, -1.0, None]), r"tolerances.*finite and > 0"),
    (dict(distance="Channels", tolerances=[1.0, float("inf"), None]), r"tolerances.*finite and > 0"),
    (dict(distance="Channels", tolerance=1.0), "requires a named distance"),
    (dict(tolerances=[1.0, None, 1.0]), "use scalar 'tolerance'"),
    (dict(tolerance=-1.0), r"tolerance.*finite and > 0"),
    (dict(tolerance=float("nan")), r"tolerance.*finite and > 0"),
    (dict(kL=0.0), r"kL.*finite and > 0"),
    (dict(kC=float("inf")), r"kC.*finite and > 0"),
    (dict(distance="DeltaE76", kH=1.1), "requires 'DeltaE2000'"),
])
def test_color_metric_options_refuse_invalid_values(kwargs, message):
  with pytest.raises(ValueError, match=message):
    ColorTarget(**kwargs)


def test_metric_options_dump_uses_null_for_ignored_channels_and_omits_defaults():
  target = ColorTarget(distance="Channels", tolerances=(1.0, 0.05, None))
  assert json.loads(json.dumps(target._dump()))["tolerances"] == [1.0, 0.05, None]
  assert ColorTarget(kL=1e6, tolerance=0.5)._dump()["kL"] == 1e6
  assert ColorTarget(kL=1e6, tolerance=0.5)._dump()["tolerance"] == 0.5
  assert not {"tolerances", "tolerance", "kL", "kC", "kH"} & ColorTarget()._dump().keys()
  ColorTarget(tolerances=[1.0, 1.0, 1.0])


@pytest.mark.parametrize("quantity", ["Oklab", "Luv", "XYZ", "sRGB", "Din99",
                                      "DomWl", "White", "Yellow", "Y"])
def test_white_refuses_quantities_without_white_reference_semantics(quantity):
  with pytest.raises(ValueError, match="supported for Lab, LCh, XyY and uv76"):
    ColorTarget(quantity=quantity, reference="white", distance="Channels")


@pytest.mark.parametrize("options,message", [
    (dict(reference="White", distance="DeltaAB"), "reference must be"),
    (dict(reference="white", distance="DeltaE76"), "requires DeltaAB"),
    (dict(reference="white", quantity="LCh"), "requires DeltaAB"),
    (dict(reference="white", distance="Channels"), "requires L ignored"),
    (dict(reference="white", quantity="LCh", distance="Channels", tolerances=(None, 1.0, 1.0)),
     "requires hue ignored"),
    (dict(reference="white", quantity="XyY", distance="Channels"), "requires Y ignored"),
    (dict(reference="white", quantity="XyY", distance="DeltaUV"), "needs quantity 'uv76'"),
    (dict(reference="white", distance="DeltaAB", reference_illuminant="D65"),
     "reference_illuminant requires uv76 or XyY"),
    (dict(reference="white", quantity="LCh", distance="DeltaAB", reference_illuminant="D65"),
     "reference_illuminant requires uv76 or XyY"),
    (dict(reference=(62.0, 18.0, -34.0), reference_illuminant="D65"), "requires reference"),
    (dict(reference="white", quantity="uv76", distance="DeltaUV", reference_illuminant="F2"),
     "unknown reference_illuminant"),
    (dict(reference="white", quantity="uv76", distance="DeltaUV",
          reference_illuminant={"wavelengths": [500.0, 510.0], "values": [1.0]}),
     "values must be finite and match"),
    (dict(distance="Channels", within=0.0), "'within' requires a named distance"),
    (dict(within=-1.0), r"within.*finite and >= 0"),
    (dict(within=float("nan")), r"within.*finite and >= 0"),
    (dict(within=float("inf")), r"within.*finite and >= 0"),
])
def test_white_reference_and_radius_refusals(options, message):
  with pytest.raises(ValueError, match=message):
    ColorTarget(**options)


def test_white_reference_fields_dump_and_roundtrip():
  target = ColorTarget(quantity="uv76", reference="white", distance="DeltaUV",
                       reference_illuminant="D65", within=0.004)
  doc = target._dump()
  assert doc["reference"] == "white" and doc["reference_illuminant"] == "D65"
  assert doc["within"] == 0.004
  from navette._smatrix import compile_merit_spec
  assert compile_merit_spec(json.dumps({"color": [doc]})).n_residuals() == 1
  assert not {"reference_illuminant", "within"} & ColorTarget()._dump().keys()


def test_named_color_sources_match_explicit_tables():
  def power_table(key, column):
    data = load_cie_table("sds", key)
    return {"wavelengths": data["lambda"], "values": data[column]}

  cmf = load_cie_table("cmf", "CIE_xyz_1964_10deg.json")
  observer = {
      "wavelengths": cmf["lambda"],
      "xyz": np.column_stack([cmf[f"{axis}bar_10(lambda)"] for axis in "xyz"]).tolist(),
  }
  kwargs = dict(quantity="uv76", reference="white", distance="DeltaUV")
  named = ColorTarget(**kwargs, illuminant="A", observer="1964_10deg", reference_illuminant="FL2")
  explicit = ColorTarget(
      **kwargs, illuminant=power_table("CIE_std_illum_A_1nm_S_A.json", "S_A(lambda)"),
      observer=observer, reference_illuminant=power_table("CIE_illum_FLs_1nm_FL2.json", "FL2"),
  )

  wl = np.arange(380., 781.)
  rows = np.linspace(0.1, 0.8, wl.size).reshape(1, -1)
  sim = sim_curves_from_arrays(wl, {"Ru": rows}, angles_deg=np.array([0.0]))
  merits = []
  for target in (named, explicit):
    col = TargetCollection()
    col.add(target)
    merits.append(build_merit_spec(col).merit(sim, 1e6))
  assert 0.0 < merits[0] == merits[1]


def test_dump_passes_names_through():
  # Deviation from the D6 draft (recorded in the plan): _dump does NOT
  # bake 471-point tables into every document — names ride through and the
  # native compiler resolves them from the sync-guarded embedded defaults.
  # Smaller docs, single canonical table source at compile.
  d = ColorTarget()._dump()
  assert d["illuminant"] == "D65" and d["observer"] == "1931_2deg"
  assert d["kind"] == "Exact" and d["transform"] == "linear"
  assert d["reference"] == [62.0, 18.0, -34.0]
  # Explicit dicts pass through (arrays normalized to lists).
  e = ColorTarget(illuminant={"wavelengths": np.array([500., 600.]),
                              "values": np.array([1., 1.])})._dump()
  assert e["illuminant"] == {"wavelengths": [500., 600.], "values": [1., 1.]}


def test_collection_and_build_merit_spec():
  col = TargetCollection()
  col.add(ColorTarget())
  assert col.count == 1 and len(col.color_targets) == 1
  spec = build_merit_spec(col)
  assert spec.n_residuals() == 1
  row = np.full((1, len(WL)), 0.5)
  sim = sim_curves_from_arrays(WL, {"Ru": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(sim, 1e6))
  col.clear()
  assert col.count == 0


def test_target_set_json_roundtrip_same_merit():
  col = TargetCollection()
  col.add(ColorTarget(quantity="XyY", reference=(0.3, 0.3, 0.5),
                      distance="Channels", weight=2.0))
  doc = {"spectral": [], "angular": [],
         "color": [t._dump() for t in col.color_targets]}
  from navette._smatrix import compile_merit_spec
  a = compile_merit_spec(json.dumps(doc))
  b = compile_merit_spec(json.dumps(json.loads(json.dumps(doc))))
  row = np.full((1, len(WL)), 0.5)
  sim = sim_curves_from_arrays(WL, {"Ru": row}, angles_deg=np.array([0.0]))
  assert a.n_residuals() == b.n_residuals() == 1
  assert a.merit(sim, 1e6).hex() == b.merit(sim, 1e6).hex()
  assert a.residuals(sim).tobytes().hex() == b.residuals(sim).tobytes().hex()


def test_named_and_explicit_tables_agree():
  # Embedded-name resolution == source-file tables, numerically.
  cmf = load_cie_table("CIE", "cmf", "CIE_xyz_1931_2deg.json")
  d65 = load_cie_table("CIE", "sds", "CIE_std_illum_D65_S_D65.json")
  from navette._smatrix import compile_merit_spec
  ref = [60.0, 10.0, -20.0]
  named = compile_merit_spec(json.dumps(
    {"spectral": [], "angular": [],
     "color": [{"curve": "Ru", "angle_deg": 0.0, "illuminant": "D65",
                 "observer": "1931_2deg", "quantity": "Lab",
                 "reference": ref, "distance": "DeltaE76"}]}))
  explicit = compile_merit_spec(json.dumps(
    {"spectral": [], "angular": [],
     "color": [{"curve": "Ru", "angle_deg": 0.0,
                 "illuminant": {"wavelengths": d65["lambda"].tolist(),
                                 "values": d65["S_D65(lambda)"].tolist()},
                 "observer": {"wavelengths": cmf["lambda"].tolist(),
                              "xyz": np.stack([cmf["x_bar(lambda)"], cmf["y_bar(lambda)"],
                                                 cmf["z_bar(lambda)"]], axis=1).tolist()},
                 "quantity": "Lab", "reference": ref, "distance": "DeltaE76"}]}))
  row = np.full((1, len(WL)), 0.5)
  sim = sim_curves_from_arrays(WL, {"Ru": row}, angles_deg=np.array([0.0]))
  assert named.merit(sim, 1e6).hex() == explicit.merit(sim, 1e6).hex()


def test_p2_quantities_construct_and_compile():
  col = TargetCollection()
  col.add(ColorTarget(quantity="LCh", reference=(60.0, 20.0, 100.0),
                      distance="DeltaE2000"))
  col.add(ColorTarget(quantity="Oklab", reference=(0.55, 0.02, -0.03),
                      distance="Channels"))
  col.add(ColorTarget(quantity="Y", reference=0.45, distance="Channels"))
  assert col.count == 3
  spec = build_merit_spec(col)
  assert spec.n_residuals() == 3
  wl = np.linspace(500., 519., 20)
  row = np.full((1, len(wl)), 0.5)
  sim = sim_curves_from_arrays(wl, {"Ru": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(sim, 1e6))
  # Pair gates still fire through the surface.
  with pytest.raises(ValueError, match="Oklab"):
    ColorTarget(quantity="Oklab", reference=(0.5, 0.0, 0.0),
                distance="DeltaE76")
  with pytest.raises(ValueError, match="'Y'"):
    ColorTarget(quantity="Y", reference=0.45, distance="DeltaE2000")


def test_domwl_constructs_and_compiles():
  col = TargetCollection()
  col.add(ColorTarget(curve="Rs", quantity="DomWl", reference=(550.0, 0.9),
                      distance="Channels"))
  spec = build_merit_spec(col)
  assert spec.n_residuals() == 1
  wl = np.linspace(400., 700., 301)
  row = np.exp(-((wl - 550.0) / 15.0) ** 2).reshape(1, -1)
  sim = sim_curves_from_arrays(wl, {"Rs": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(sim, 1e6))
  with pytest.raises(ValueError, match="DomWl"):
    ColorTarget(quantity="DomWl", reference=(60.0, 10.0, -20.0))
  with pytest.raises(ValueError, match="pair reference"):
    ColorTarget(reference=(550.0, 0.9))


def test_coordinate_quantities_construct_and_compile():
  for q, ref in [("sRGB", (0.5, 0.5, 0.5)), ("Luv", (50.0, 10.0, -20.0)),
                 ("XYZ", (0.3, 0.4, 0.2))]:
    col = TargetCollection()
    col.add(ColorTarget(quantity=q, reference=ref, distance="Channels"))
    spec = build_merit_spec(col)
    assert spec.n_residuals() == 1
    wl = np.linspace(500., 519., 20)
    row = np.full((1, len(wl)), 0.5)
    sim = sim_curves_from_arrays(wl, {"Ru": row}, angles_deg=np.array([0.0]))
    assert np.isfinite(spec.merit(sim, 1e6))
    with pytest.raises(ValueError, match="take Channels"):
      ColorTarget(quantity=q, reference=ref, distance="DeltaE76")


def test_index_quantities_construct_and_compile():
  cases = [("Din99", (50.0, 5.0, 5.0), {}),
           ("White", (90.0, 2.0), {}),
           ("Yellow", 5.0, {}),
           ("Yellow", 5.0, {"yi_cx": 1.2769, "yi_cz": 1.0592})]
  for q, ref, kw in cases:
    col = TargetCollection()
    col.add(ColorTarget(quantity=q, reference=ref, distance="Channels", **kw))
    spec = build_merit_spec(col)
    assert spec.n_residuals() == 1
    wl = np.linspace(500., 519., 20)
    row = np.full((1, len(wl)), 0.5)
    sim = sim_curves_from_arrays(wl, {"Ru": row}, angles_deg=np.array([0.0]))
    assert np.isfinite(spec.merit(sim, 1e6))
    with pytest.raises(ValueError, match="Channels"):
      ColorTarget(quantity=q, reference=ref, distance="DeltaE76", **kw)


def test_wavelength_range_surface():
  col = TargetCollection()
  col.add(ColorTarget(quantity="Lab", reference=(60.0, 10.0, -20.0),
                      wavelength_range=(500.0, 519.0)))
  spec = build_merit_spec(col)
  assert spec.n_residuals() == 1
  wl = np.linspace(400., 700., 301)
  row = np.full((1, len(wl)), 0.5)
  sim = sim_curves_from_arrays(wl, {"Ru": row}, angles_deg=np.array([0.0]))
  assert np.isfinite(spec.merit(sim, 1e6))
  with pytest.raises(ValueError, match="lo < hi"):
    ColorTarget(quantity="Lab", reference=(60.0, 10.0, -20.0),
                wavelength_range=(519.0, 500.0))
