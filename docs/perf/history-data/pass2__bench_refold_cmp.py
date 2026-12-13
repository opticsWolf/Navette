#!/usr/bin/env python3
"""Compare bench_refold and 10-film 60-iter LM between base_al and c5_al."""
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time

CHILD = r"""
import importlib.util, json, os, sys, time
import numpy as np
tree = os.environ["NAVETTE_TREE"]
sys.path.insert(0, os.path.join(tree, "src"))
sys.path.insert(0, "validation/benches")
spec = importlib.util.spec_from_file_location("br", "validation/benches/synthesis/bench_refold.py")
br = importlib.util.module_from_spec(spec)
spec.loader.exec_module(br)
dt_on, r_on = br.timed_run(True, repeats=7)
dt_off, r_off = br.timed_run(False, repeats=7)

from navette.materials import MaterialSpec
from navette.spectralweave.target import SpectralTarget, TargetCollection
from navette.synthesis import build_merit_spec
from navette.synthesis.pipeline import stack_from_layers
from navette._smatrix import LmConfig, SmatrixContext

wl = np.linspace(400.0, 700.0, 61)
angs = np.array([0.0])
layers = [(MaterialSpec("Konstant", dict(n=2.35 if i % 2 == 0 else 1.46)), 95.0 if i % 2 == 0 else 160.0) for i in range(10)]
tc = TargetCollection()
tc.add(SpectralTarget(wl, np.zeros(wl.size), np.full(wl.size, 0.01), "s", "R", kind="e", angle_deg=0.0))
ms = build_merit_spec(tc)
ctx_a = SmatrixContext(ms, wl, lm=LmConfig(max_iterations=60, jacobian="analytic"), angles_deg=angs)
ctx_f = SmatrixContext(ms, wl, lm=LmConfig(max_iterations=60, jacobian="fd"), angles_deg=angs)
best_a = best_f = 1e9
mf_a = mf_f = None
for _ in range(5):
    st, _ = stack_from_layers(layers, wl, {})
    t0 = time.perf_counter(); mf_a = ctx_a.refine_thicknesses(st); best_a = min(best_a, time.perf_counter() - t0)
    st, _ = stack_from_layers(layers, wl, {})
    t0 = time.perf_counter(); mf_f = ctx_f.refine_thicknesses(st); best_f = min(best_f, time.perf_counter() - t0)
print(json.dumps(dict(
    refold_on_ms=dt_on * 1e3, refold_off_ms=dt_off * 1e3,
    mf_on=r_on["final_mf"], mf_off=r_off["final_mf"],
    lm_analytic_ms=best_a * 1e3, lm_fd_ms=best_f * 1e3,
    mf_a=mf_a, mf_f=mf_f,
)))
"""

results = {s: [] for s in ("base_al", "c5_al")}
for r in range(5):
    for snap in (("base_al", "c5_al") if r % 2 == 0 else ("c5_al", "base_al")):
        env = os.environ.copy()
        env["NAVETTE_TREE"] = f"D:/navette_perf_forensics/pass2/snaps/{snap}"
        p = subprocess.run([sys.executable, "-c", CHILD], env=env, check=True, capture_output=True, text=True)
        results[snap].append(json.loads(p.stdout))

for key in ("refold_on_ms", "refold_off_ms", "lm_analytic_ms", "lm_fd_ms"):
    b = statistics.median([x[key] for x in results["base_al"]])
    c = statistics.median([x[key] for x in results["c5_al"]])
    print(f"{key:16s}: base={b:7.3f} ms  c5={c:7.3f} ms  delta={100*(c/b - 1):+6.2f}%")

assert results["base_al"][0]["mf_on"] == results["c5_al"][0]["mf_on"]
assert results["base_al"][0]["mf_off"] == results["c5_al"][0]["mf_off"]
assert results["base_al"][0]["mf_a"] == results["c5_al"][0]["mf_a"]
assert results["base_al"][0]["mf_f"] == results["c5_al"][0]["mf_f"]
print("All refold/LM merits bit-identical!")
