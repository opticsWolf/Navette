#!/usr/bin/env python3
"""Measure exact numerical deviation of bit-changing snapshots vs c5_al."""
import json
import os
import subprocess
import sys
import numpy as np

CHILD = r"""
import json, os, sys
sys.path.insert(0, 'D:/navette_rebench')
import rebench_simulate as h
from navette._smatrix import LmConfig
layers, names, materials, targets, _ = h.problem()
spec = h.build_merit_spec(targets)
def fresh(): return h.stack_from_layers(layers, h.WL, materials, names=names)[0]
stack = fresh()
ctx = h.SmatrixContext(spec, h.WL, angles_deg=h.ANGLES)
sim = ctx.simulate(stack)
merit = spec.merit(sim, 1e6)
resid = spec.residuals(sim).tolist()
ref_ctx = h.SmatrixContext(spec, h.WL, lm=LmConfig(max_iterations=2), angles_deg=h.ANGLES)
st2 = fresh()
rmf = ref_ctx.refine_thicknesses(st2)
rd = [f['thickness'] for f in st2.films()]
print(json.dumps(dict(merit=merit, resid=resid, rmf=rmf, rd=rd)))
"""


def run(snap):
    env = os.environ.copy()
    env["NAVETTE_TREE"] = f"D:/navette_perf_forensics/pass2/snaps/{snap}"
    p = subprocess.run([sys.executable, "-c", CHILD], env=env, check=True, capture_output=True, text=True)
    return json.loads(p.stdout)


base = run("c5_al")
for name in ("b1_al", "b2_al"):
    cur = run(name)
    r0, r1 = np.array(base["resid"]), np.array(cur["resid"])
    d0, d1 = np.array(base["rd"]), np.array(cur["rd"])
    dm = abs(cur["merit"] - base["merit"])
    dr_abs = np.max(np.abs(r1 - r0))
    dr_rel = np.max(np.abs(r1 - r0) / np.maximum(np.abs(r0), 1e-300))
    drmf = abs(cur["rmf"] - base["rmf"])
    dd_abs = np.max(np.abs(d1 - d0))
    dd_rel = np.max(np.abs(d1 - d0) / np.maximum(np.abs(d0), 1e-300))
    print(f"{name} vs c5_al:")
    print(f"  merit:  abs={dm:.3e}  rel={dm / abs(base['merit']):.3e}  ({cur['merit']!r} vs {base['merit']!r})")
    print(f"  resid:  max_abs={dr_abs:.3e}  max_rel={dr_rel:.3e}")
    print(f"  ref_mf: abs={drmf:.3e}  rel={drmf / abs(base['rmf']):.3e}")
    print(f"  ref_d:  max_abs={dd_abs:.3e} nm  max_rel={dd_rel:.3e}")
