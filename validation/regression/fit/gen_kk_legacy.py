# SPDX-License-Identifier: MPL-2.0
"""Regenerate ``golden/kk_0_12_3.json``: fits made by the real navette 0.12.3.

Two steps, because the truth needs the corrected transform and the fits the
old one::

    python gen_kk_legacy.py truth out.json     # with navette >= 0.13
    python gen_kk_legacy.py fit out.json       # with navette == 0.12.3

Each case holds a true spec and its curve, the measured curve (the true one,
plus noise in ``tauc_noisy``), the spec 0.12.3 fitted to it (what a user has on
disk), and what 0.12.3 returned for that spec.
"""

import json
import sys

import numpy as np

from navette.fit import NkDataset, Parameter, fit_dispersion
from navette.materials import evaluate

CONST = {"model": "Konstant", "params": {"n": 1.0, "k": 0.0}}


def ubf(eps, *osc):
    keys = ("Eg", "Ec", "Eu", "A", "Gamma", "gamma")
    return {"model": "UBF", "params": {"osc": [dict(zip(keys, o)) for o in osc],
                                       "epsilon_inf": eps}}


TL = {"model": "TaucLorentz", "params": {"Eg": 1.6, "osc": [[120.0, 3.5, 2.5]],
                                         "epsilon_inf": 1.2}}
CASES = {
    "tauc": (TL, (300.0, 1200.0)),
    "tauc_two": ({"model": "TaucLorentz", "params": {
        "Eg": 3.0, "osc": [[25.0, 4.0, 1.2], [8.0, 9.0, 2.5]], "epsilon_inf": 1.0}},
        (200.0, 1200.0)),
    "cody": ({"model": "CodyLorentz", "params": {
        "Eg": 1.6, "Et": 1.8, "Eu": 0.05, "osc": [[3.6, 75.0, 2.4, 1.0]], "epsilon_inf": 1.0}},
        (300.0, 1200.0)),
    "ubf": (ubf(2.0, (3.3, 4.3, 0.08, 30.0, 1.5, 1.5)), (250.0, 1200.0)),
    "ubf_two": (ubf(1.5, (3.3, 4.3, 0.08, 20.0, 1.2, 1.5), (4.5, 6.5, 0.2, 15.0, 3.0, 1.0)),
                (250.0, 1200.0)),
    "bspline": ({"model": "BSplineEps", "params": {
        "energies": [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 8.0, 10.0],
        "eps2": [0.0, 0.0, 0.5, 4.0, 8.0, 6.0, 4.0, 3.0, 1.0, 0.0], "epsilon_inf": 1.5}},
        (250.0, 1200.0)),
}


CASES["tauc_noisy"] = CASES["tauc"]


def curve(spec, wl, noise=0.0):
    nk = evaluate(spec, wl)
    rng = np.random.default_rng(8)
    nk = nk + noise * (rng.normal(size=wl.size) + 1j * rng.normal(size=wl.size))
    return {"n": nk.real.tolist(), "k": nk.imag.tolist()}


def numbers(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            if k != "energies":
                yield from numbers(v, f"{path}.{k}")
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from numbers(v, f"{path}[{i}]")
    elif value != 0.0:
        yield path, value


def main(step, path):
    if step == "truth":
        out = {}
        for name, (spec, (lo, hi)) in CASES.items():
            wl = np.linspace(lo, hi, 61)
            out[name] = {"wavelengths": wl.tolist(), "truth": spec, "true_curve": curve(spec, wl),
                         "measured": curve(spec, wl, 1e-3 if name == "tauc_noisy" else 0.0)}
    else:
        out = json.load(open(path, encoding="utf-8"))
        for case in out.values():
            wl = np.array(case["wavelengths"])
            t = case["measured"]
            data = [NkDataset("m", "m", wl, {"n": (t["n"], 1e-3), "k": (t["k"], 1e-3)})]
            free = [Parameter(f"material[m]{a}", lb=min(v / 4, v * 4), ub=max(v / 4, v * 4),
                              scale=abs(v))
                    for a, v in numbers(case["truth"]["params"])]
            fitted, report = fit_dispersion(case["truth"], data, free)
            print(report.termination, report.evals, f"chi2_red {report.chi2_reduced:.3g}")
            case["fitted"] = fitted
            case["old_curve"] = curve(fitted, wl)
            mix = {"model": "Bruggeman", "params": {"host": fitted, "inclusion": CONST,
                                                    "fraction": 0.2}}
            case["old_mixture"] = curve(mix, wl)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
