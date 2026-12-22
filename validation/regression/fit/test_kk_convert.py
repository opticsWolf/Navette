# SPDX-License-Identifier: MPL-2.0
"""The converter for Kramers-Kronig models from navette <= 0.12.3 (issue #8).

``golden/kk_0_12_3.json`` was written by the real 0.12.3 (``gen_kk_legacy.py``):
true optical constants, the spec 0.12.3 fitted to them, and what 0.12.3
returned for that spec.
"""

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from navette.fit import NkDataset, convert_kk, convert_kk_document, legacy_kk_nk
from navette.materials import MaterialSpec, evaluate

CASES = json.loads((Path(__file__).parent / "golden" / "kk_0_12_3.json").read_text("utf-8"))
AIR = {"model": "Konstant", "params": {"n": 1.0, "k": 0.0}}
#: Largest |n - n_true| after `refit_curve`; the old fits are 4e-3 to 6e-2 off.
CURVE_TOL = {"tauc": 1e-6, "tauc_two": 1e-6, "tauc_noisy": 1.5e-3, "cody": 2e-6,
             "ubf": 1e-6, "ubf_two": 4e-3, "bspline": 1.2e-3}
#: The cases whose old fit had not reached its optimum.
UNCONVERGED = {"ubf_two", "bspline"}


def nk(curve):
    return np.array(curve["n"]) + 1j * np.array(curve["k"])


def off(spec, case):
    return np.abs(evaluate(spec, np.array(case["wavelengths"])) - nk(case["true_curve"])).max()


def measured(case, material="film"):
    m = case["measured"]
    return NkDataset("m", material, case["wavelengths"], {"n": (m["n"], 1e-3), "k": (m["k"], 1e-3)})


@pytest.fixture(params=sorted(CASES))
def named(request):
    return request.param, CASES[request.param]


def test_legacy_curve_is_what_0_12_3_returned(named):
    _, case = named
    wl = case["wavelengths"]
    np.testing.assert_allclose(legacy_kk_nk(case["fitted"], wl), nk(case["old_curve"]),
                               rtol=0, atol=1e-12)
    mix = {"model": "Bruggeman", "params": {"host": case["fitted"], "inclusion": AIR,
                                            "fraction": 0.2}}
    want = nk(case["old_mixture"])
    np.testing.assert_allclose(legacy_kk_nk(mix, wl), want, rtol=0, atol=1e-12)
    # Unsorted, repeated and single wavelengths take the same values.
    pick = [40, 3, 3]
    np.testing.assert_allclose(legacy_kk_nk(mix, np.array(wl)[pick]), want[pick], atol=1e-12)
    np.testing.assert_allclose(legacy_kk_nk(mix, [wl[7]]), want[[7]], atol=1e-12)


def test_refit_to_the_data_recovers_the_truth(named):
    name, case = named
    r = convert_kk(case["fitted"], "refit_data", data=[measured(case)])
    assert off(r.spec, case) < (1.5e-3 if name == "tauc_noisy" else 1e-4)
    for states in r.residuals.values():
        assert states["converted"][0] < states["old"][0]


def test_refit_to_the_data_gets_past_its_first_bounds():
    case = CASES["ubf"]
    far = copy.deepcopy(case["truth"])
    far["params"]["osc"][0]["A"] *= 6.0
    data = [measured(case)]
    once = convert_kk(far, "refit_data", data=data, lsq={"max_iterations": 200})
    assert "osc[0].A stopped at its bound, 0.25 times the old value" in once.notes
    r = convert_kk(far, "refit_data", data=data)
    assert off(r.spec, case) < 1e-6 < off(once.spec, case)
    assert r.notes == []


def test_refit_to_the_old_curve_recovers_the_truth(named):
    name, case = named
    given = copy.deepcopy(case["fitted"])
    r = convert_kk(case["fitted"], "refit_curve", wavelengths=case["wavelengths"])
    assert case["fitted"] == given
    assert off(r.spec, case) < CURVE_TOL[name]
    if name != "tauc_noisy":
        assert off(r.spec, case) < 0.2 * off(case["fitted"], case)
    # The old fit in the old transform is on the old curve by definition.
    assert max(top for s in r.residuals.values() for _, top in [s["old"]]) == 0.0
    if name in UNCONVERGED:
        assert r.method == "curve" and r.fit is not None
        assert "not at an optimum" in r.notes[0] and r.notes[0] in r.summary()
    else:
        assert (r.method, r.fit, r.notes) == ("optimum", None, [])


def test_refit_to_the_old_curve_is_as_good_as_the_noisy_data():
    case = CASES["tauc_noisy"]
    curve = convert_kk(case["fitted"], "refit_curve", wavelengths=case["wavelengths"])
    data = convert_kk(case["fitted"], "refit_data", data=[measured(case)])
    wl = np.array(case["wavelengths"])
    # Closer to each other than to the truth: what is left is the noise.
    apart = np.abs(evaluate(curve.spec, wl) - evaluate(data.spec, wl)).max()
    assert apart < 0.2 * off(data.spec, case)


def test_a_nested_refit_reports_its_trouble():
    case = CASES["ubf_two"]
    mix = {"model": "Bruggeman", "params": {"host": case["fitted"], "inclusion": CASES["tauc"]["fitted"],
                                            "fraction": 0.2}}
    r = convert_kk(mix, "refit_curve", wavelengths=np.linspace(300, 1200, 61),
                   lsq={"max_iterations": 1})
    assert any(n.startswith("host: the refit did not converge (MaxIterations)") for n in r.notes)
    assert all(n in r.summary() for n in r.notes)


def test_keep_changes_nothing_and_reports_the_shift():
    case = CASES["tauc_two"]
    r = convert_kk(MaterialSpec(**case["truth"]), "keep", window=(200, 1200))
    assert r.spec == case["truth"] and r.parameters == {} and r.fit is None
    assert 3e-3 < r.residuals["curve", "n"]["kept"][1] < 1e-2


def test_what_moves():
    case = CASES["ubf_two"]
    r = convert_kk(case["fitted"], "refit_curve", wavelengths=case["wavelengths"],
                   hold=["osc[*].gamma", "epsilon_inf"])
    assert set(r.parameters) == {f"osc[{i}].{k}" for i in (0, 1)
                                 for k in ("Eg", "Ec", "Eu", "A", "Gamma")}
    assert r.spec["params"]["epsilon_inf"] == case["fitted"]["params"]["epsilon_inf"]

    case = CASES["bspline"]
    r = convert_kk(case["fitted"], "refit_curve", wavelengths=case["wavelengths"])
    p, q = r.spec["params"], case["fitted"]["params"]
    assert p["energies"] == q["energies"]
    assert [i for i, v in enumerate(p["eps2"]) if v == 0.0] == [0, 1, 9]

    # An omitted epsilon_inf is 1 and takes part.
    spec = {"model": "TaucLorentz", "params": {"Eg": 1.6, "osc": [(120.0, 3.5, 2.5)]}}
    assert "epsilon_inf" in convert_kk(spec, "refit_curve", window=(300, 1200)).parameters


def test_nested_constituents():
    case = CASES["tauc"]
    inner = {"model": "Looyenga", "params": {"host": AIR, "inclusion": case["fitted"],
                                             "fraction": 0.9}}
    spec = {"model": "Roughness", "params": {"bottom": inner, "top": AIR}}
    r = convert_kk(spec, "refit_curve", wavelengths=case["wavelengths"],
                   hold=["*.Eg"])
    assert set(r.parameters) == {f"bottom.inclusion.{a}" for a in
                                 ("epsilon_inf", "osc[0][0]", "osc[0][1]", "osc[0][2]")}
    leaf = r.spec["params"]["bottom"]["params"]["inclusion"]
    assert leaf["params"]["Eg"] == case["fitted"]["params"]["Eg"]
    assert r.spec["params"]["bottom"]["params"]["fraction"] == 0.9
    assert off(leaf, case) < 0.5 * off(case["fitted"], case)

    # Against data the mixture is fitted as a whole.
    wl = np.array(case["wavelengths"])
    truth = copy.deepcopy(inner)
    truth["params"]["inclusion"] = case["truth"]
    want = evaluate(truth, wl)
    data = NkDataset("m", "mix", wl, {"n": (want.real, 1e-3), "k": (want.imag, 1e-3)})
    r = convert_kk(inner, "refit_data", data=[data])
    assert np.abs(evaluate(r.spec, wl) - want).max() < 1e-6


def test_refusals():
    fitted, wl = CASES["tauc"]["fitted"], CASES["tauc"]["wavelengths"]
    for match, args, kwargs in [
        ("use one of", (fitted, "refit"), {}),
        ("does not use", (AIR, "keep"), {"window": (300, 900)}),
        ("needs data", (fitted, "refit_data"), {}),
        ("either wavelengths or window", (fitted, "refit_curve"), {}),
        ("either wavelengths or window", (fitted, "keep"),
         {"window": (300, 900), "wavelengths": wl}),
        ("shortest", (fitted, "keep"), {"window": (900, 300)}),
        ("did you mean refit_data", (fitted, "refit_curve"),
         {"window": (300, 900), "data": [measured(CASES["tauc"])]}),
        ("matches none", (fitted, "refit_curve"), {"window": (300, 900), "hold": ["E0"]}),
        ("nothing to refit", (fitted, "refit_curve"), {"window": (300, 900), "hold": ["*"]}),
        ("nothing to refit", ({"model": "Looyenga", "params": {
            "host": fitted, "inclusion": AIR, "fraction": 0.2}}, "refit_curve"),
         {"window": (300, 900), "hold": ["*"]}),
        ("no effect", (fitted, "keep"), {"window": (300, 900), "hold": ["Eg"]}),
        ("no effect", (fitted, "keep"), {"window": (300, 900), "sigma": (1e-3, 1e-2)}),
        ("no effect", (fitted, "keep"), {"window": (300, 900), "lsq": {"max_iterations": 9}}),
        ("sigma from the datasets", (fitted, "refit_data"),
         {"data": [measured(CASES["tauc"])], "sigma": (1e-3, 1e-2)}),
        ("0.01-80 eV", (fitted, "keep"), {"window": (10, 900)}),
    ]:
        with pytest.raises(ValueError, match=match):
            convert_kk(*args, **kwargs)


def test_a_null_epsilon_inf_is_an_omitted_one():
    params = {"Eg": 1.6, "osc": [[120.0, 3.5, 2.5]]}
    omitted, null = ({"model": "TaucLorentz", "params": {**params, **extra}}
                     for extra in ({}, {"epsilon_inf": None}))
    wl = np.linspace(300, 1200, 31)
    np.testing.assert_array_equal(legacy_kk_nk(null, wl), legacy_kk_nk(omitted, wl))
    a, b = (convert_kk(s, "refit_curve", wavelengths=wl) for s in (omitted, null))
    assert a.spec == b.spec and "epsilon_inf" in b.parameters


def program():
    tauc, cody = CASES["tauc"], CASES["cody"]
    return {
        "schema_version": 4, "kind": "program", "name": "saved",
        "sections": {
            "materials": [
                {"name": "air", **AIR},
                {"name": "amorphous silicon", "code": "aSi", **tauc["fitted"]},
                {"name": "alloy", **cody["fitted"]},
            ],
            "fit": {
                "wavelengths": tauc["wavelengths"],
                "nk_data": [{"id": "e", "material": "aSi", "columns": [
                    {"quantity": q, "values": tauc["measured"][q], "sigma": 1e-3}
                    for q in ("n", "k")]}],
                "parameters": [
                    {"addr": "material[aSi].epsilon_inf",
                     "value": tauc["fitted"]["params"]["epsilon_inf"],
                     "lb": tauc["fitted"]["params"]["epsilon_inf"] - 1e-6, "ub": 9.0},
                    {"addr": "material[alloy].Eg", "value": 1.0},
                ],
            },
        },
    }


def test_document():
    doc = program()
    given = copy.deepcopy(doc)
    out, reports = convert_kk_document(
        doc, {"aSi": "refit_data", "alloy": {"mode": "keep", "window": (400, 900)}},
        window=(300, 1200), hold=["Eg"])
    assert doc == given
    assert set(reports) == {"aSi", "alloy"}
    air, asi, alloy = out["sections"]["materials"]
    assert air == given["sections"]["materials"][0]
    assert alloy == given["sections"]["materials"][2]
    assert (asi["name"], asi["code"], asi["model"]) == ("amorphous silicon", "aSi", "TaucLorentz")
    assert asi["params"] == reports["aSi"].spec["params"]
    assert asi["params"]["Eg"] == CASES["tauc"]["fitted"]["params"]["Eg"]
    eps, eg = out["sections"]["fit"]["parameters"]
    assert eps["value"] == asi["params"]["epsilon_inf"]
    assert eps["lb"] <= eps["value"] <= eps["ub"] == 9.0
    assert eg == given["sections"]["fit"]["parameters"][1]
    json.dumps(out)


def test_document_names_the_priors_it_leaves():
    doc = program()
    old = CASES["tauc"]["fitted"]["params"]["Eg"]
    fit = doc["sections"]["fit"]
    fit["parameters"] = [
        {"addr": "material[aSi].Eg", "value": old, "prior": [old, 1e-3]},
        {"select": "material[*].osc*", "prior": [3.0, 1.0]},
        {"addr": "material[alloy].Eg", "prior": [1.6, 0.1]},
    ]
    out, reports = convert_kk_document(
        doc, {"aSi": "refit_data", "alloy": "keep"}, window=(300, 1200))
    own, selected = reports["aSi"].notes
    assert "material[aSi].Eg" in own and f"{old:.6g}" in own and own in reports["aSi"].summary()
    assert "material[*].osc*" in selected
    assert reports["alloy"].notes == []
    assert out["sections"]["fit"]["parameters"][0]["prior"] == [old, 1e-3]
    # A material's own option that its mode does not use is refused.
    with pytest.raises(ValueError, match="sigma from the datasets"):
        convert_kk_document(doc, {"aSi": {"mode": "refit_data", "sigma": (1e-3, 1e-3)},
                                  "alloy": "keep"}, window=(300, 1200))


def test_document_shared_and_own_options():
    doc = {"materials": program()["sections"]["materials"]}
    out, reports = convert_kk_document(
        doc, {"aSi": {"mode": "refit_curve", "wavelengths": CASES["tauc"]["wavelengths"]},
              "alloy": "refit_curve"}, window=(300, 1200))
    assert off(out["materials"][1], CASES["tauc"]) < CURVE_TOL["tauc"]
    assert reports["alloy"].parameters


def test_document_refusals():
    doc = program()
    with pytest.raises(ValueError, match=r"missing \['alloy'\]"):
        convert_kk_document(doc, {"aSi": "keep"}, window=(300, 900))
    with pytest.raises(ValueError, match=r"unknown \['air'\]"):
        convert_kk_document(doc, {"aSi": "keep", "alloy": "keep", "air": "keep"},
                            window=(300, 900))
    with pytest.raises(ValueError, match="no measured data for material 'alloy'"):
        convert_kk_document(doc, "refit_data")
    with pytest.raises(ValueError, match="'alloy': mode None"):
        convert_kk_document(doc, {"aSi": "keep", "alloy": {}}, window=(300, 900))
    with pytest.raises(TypeError, match="windows"):
        convert_kk_document(doc, "keep", windows=(300, 900))
