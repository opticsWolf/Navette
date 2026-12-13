#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebench bench_eval.py's `simulate` phase at one ref, like-for-like.

The fixed problem, the phase and the best-of reduction are copied from
validation/benches/synthesis/bench_eval.py, the only committed simulate
benchmark. Additions: a warm-up before recording, every block kept so spread
is visible, and an optional controlled mode (one rayon thread, one pinned
CPU, high priority) for a shared host.

Modes:
  default     the recorded benchmark's conditions: rayon's default pool, no
              affinity/priority change, wall-clock best-of blocks.
  controlled  RAYON_NUM_THREADS=1, process pinned to CPU 2, high priority;
              isolates code cost from the 32-way scheduler contention.

Run with NAVETTE_TREE pointing at an extracted ref.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import statistics
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TREE = Path(os.environ["NAVETTE_TREE"]).resolve()
MODE = os.environ.get("NAVETTE_MODE", "default")
sys.path.insert(0, str(TREE / "src"))

import numpy as np  # noqa: E402

import navette  # noqa: E402
import navette._navette as native  # noqa: E402
from navette._smatrix import SmatrixContext  # noqa: E402
from navette.materials import MaterialSpec  # noqa: E402
from navette.spectralweave.target import SpectralTarget, TargetCollection  # noqa: E402
from navette.synthesis import build_merit_spec  # noqa: E402
from navette.synthesis.pipeline import stack_from_layers  # noqa: E402

# --- the fixed bench_eval.py problem, verbatim ---------------------------
WL = np.linspace(400.0, 700.0, 61)
ANGLES = np.array([0.0, 30.0])
N_H, N_L = 2.35, 1.46
D_H, D_L = 95.0, 160.0
N_PAIRS = 6

HIGH_PRIORITY_CLASS = 0x00000080


def problem():
    layers = []
    for _ in range(N_PAIRS):
        layers.append((MaterialSpec("Konstant", dict(n=N_H)), D_H))
        layers.append((MaterialSpec("Konstant", dict(n=N_L)), D_L))
    names = [f"film{i}" for i in range(len(layers))]
    materials = {"H": MaterialSpec("Konstant", dict(n=N_H)),
                 "L": MaterialSpec("Konstant", dict(n=N_L))}
    tc = TargetCollection()
    n_demands = 0
    for ang in ANGLES:
        tc.add(SpectralTarget(WL, np.zeros(WL.size), np.full(WL.size, 0.01),
                              "s", "R", kind="e", angle_deg=float(ang)))
        tc.add(SpectralTarget(WL, np.ones(WL.size), np.full(WL.size, 0.01),
                              "p", "T", kind="e", angle_deg=float(ang)))
        n_demands += 2
    return layers, names, materials, tc, n_demands


def pin_and_raise():
    """One CPU, high priority. Called only in controlled mode."""
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k.SetProcessAffinityMask.restype = ctypes.c_int
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k.SetPriorityClass.restype = ctypes.c_int
    k.GetPriorityClass.argtypes = [ctypes.c_void_p]
    k.GetPriorityClass.restype = ctypes.c_uint32
    cpus = int(os.environ.get("NAVETTE_CPUS", "1"))
    h = k.GetCurrentProcess()
    ok_aff = k.SetProcessAffinityMask(h, (1 << cpus) - 1)
    ok_pri = k.SetPriorityClass(h, HIGH_PRIORITY_CLASS)
    return {"cpus": cpus, "affinity_mask": hex((1 << cpus) - 1),
            "affinity_ok": bool(ok_aff), "priority_ok": bool(ok_pri),
            "priority_class": hex(k.GetPriorityClass(h))}


def block(fn, inner):
    t0 = time.perf_counter()
    for _ in range(inner):
        fn()
    return (time.perf_counter() - t0) / inner


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 31
    inner = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    warmup_blocks = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    assert "_navette" in native.__file__, native.__file__
    assert Path(navette.__file__).resolve().is_relative_to(TREE), navette.__file__

    control = {}
    if MODE == "controlled":
        cpus = os.environ.get("NAVETTE_CPUS", "1")
        assert os.environ.get("RAYON_NUM_THREADS") == cpus, "runner must set RAYON_NUM_THREADS=NAVETTE_CPUS"
        control = pin_and_raise()

    layers, names, materials, tc, n_demands = problem()
    spec = build_merit_spec(tc)
    stack, pool = stack_from_layers(layers, WL, materials, names=names)
    ctx = SmatrixContext(spec, WL, angles_deg=ANGLES)

    merit = float(spec.merit(ctx.simulate(stack), 1e6))
    residuals = np.asarray(spec.residuals(ctx.simulate(stack))).ravel()
    merit_hex = struct.unpack("<Q", struct.pack("<d", merit))[0]

    fn = lambda: ctx.simulate(stack)  # noqa: E731
    cold = block(fn, inner)
    for _ in range(warmup_blocks):
        block(fn, inner)

    blocks = [block(fn, inner) for _ in range(repeats)]

    out = {
        "label": os.environ.get("NAVETTE_LABEL", TREE.name),
        "mode": MODE,
        "tree": str(TREE),
        "version": navette.__version__,
        "native": native.__file__,
        "build_profile": native.build_profile(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS", "default"),
        "control": control,
        "pid": os.getpid(),
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "problem": {
            "n_films": len(layers),
            "n_wavelengths": int(WL.size),
            "n_angles": int(ANGLES.size),
            "n_demands": n_demands,
            "n_residuals": int(residuals.size),
            "n_pool_materials": len(pool),
        },
        "merit": repr(merit),
        "merit_hex": f"0x{merit_hex:016x}",
        "merit_fingerprint": struct.pack("<d", merit).hex(),
        "residual_sum": repr(float(residuals.sum())),
        "timing": {
            "repeats": repeats,
            "inner": inner,
            "warmup_blocks": warmup_blocks,
            "reduction": "best-of (min block mean), plus all blocks",
            "cold_block_s": cold,
            "simulate_best_s": min(blocks),
            "simulate_median_s": statistics.median(blocks),
            "simulate_mean_s": statistics.fmean(blocks),
            "simulate_stdev_s": statistics.stdev(blocks),
            "simulate_min_s": min(blocks),
            "simulate_max_s": max(blocks),
            "blocks_s": blocks,
        },
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
