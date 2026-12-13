#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Benchmark: broad-condition matrix for simulate, simulate+merit, and LM refine.

Measures ``simulate``, ``simulate+merit``, analytic ``refine_thicknesses_report``,
and finite-difference ``refine_thicknesses_report`` across a fractional design
varying one factor at a time from a realistic thin-film baseline (24 films,
301 wavelengths 350-1100 nm, 5 angles [0, 15, 30, 45, 60], distinct s/p R&T
targets per polarization and angle, dispersive weakly-absorbing materials,
plain interfaces) plus small/large extremes.

Run on the installed build (1, 8, 16, 32 threads):
    python validation/benches/synthesis/bench_conditions.py

Compare built snapshots under a snapshots directory:
    python validation/benches/synthesis/bench_conditions.py \\
        --snaps-dir D:/navette_perf_forensics/pass3/snaps \\
        --snaps 07ca063 db7c08a c586130 --rounds 3
"""

from __future__ import annotations

# --- bench preamble (R2.1/R2.2) ------------------------------------------
# UTF-8 console, repo `src/` on sys.path, and a hard gate against timing a
# debug build. Must precede any `navette` import.
import os as _os
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from _bench_common import bench_provenance, require_release, setup_bench  # noqa: E402

setup_bench()
_navette_tree = _os.environ.get("NAVETTE_TREE")
if _navette_tree:
    _sys.path.insert(0, str(_Path(_navette_tree) / "src"))
require_release()
# -------------------------------------------------------------------------

import argparse
import ctypes
import hashlib
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from navette._smatrix import LmConfig, SmatrixContext
from navette.spectralweave.target import SpectralTarget, TargetCollection
from navette.synthesis import build_merit_spec
from navette.synthesis.pipeline import stack_from_layers

DEFAULT_THREADS = ("1", "8", "16", "default")
TOL = 0.01


def _case(
    name: str,
    factor: str,
    n_films: int = 24,
    wl_range: tuple[float, float, int] = (350.0, 1100.0, 301),
    angles: tuple[float, ...] = (0.0, 15.0, 30.0, 45.0, 60.0),
    targets: str = "sp_distinct",
    materials: str = "dispersive",
    flags: dict | None = None,
) -> dict:
    return dict(
        name=name,
        factor=factor,
        n_films=n_films,
        wl_range=list(wl_range),
        angles=list(angles),
        targets=targets,
        materials=materials,
        flags=flags or {},
    )


ANGLES_29 = tuple(2.5 * i for i in range(29))  # 0.0 .. 70.0 in 2.5 deg steps

CASES: list[dict] = [
    _case("base", "baseline"),
    # Factor: spectral range
    _case("wl_61", "spectral", wl_range=(400.0, 700.0, 61)),
    _case("wl_1001", "spectral", wl_range=(300.0, 2500.0, 1001)),
    # Factor: angles
    _case("ang_0", "angles", angles=(0.0,)),
    _case("ang_0_30", "angles", angles=(0.0, 30.0)),
    _case("ang_oblique", "angles", angles=(20.0, 40.0, 60.0)),
    _case("ang_29", "angles", angles=ANGLES_29),
    # Factor: targets
    _case("tgt_unpol", "targets", targets="unpol"),
    # Factor: materials
    _case("mat_metal", "materials", materials="metal"),
    # Factor: layer features
    _case("feat_rough4", "features", flags=dict(roughness=1.5, rough_type=4)),
    _case("feat_rough5", "features", flags=dict(roughness=1.5, rough_type=5)),
    _case("feat_interface", "features", flags=dict(interface=True, interface_thickness=2.0)),
    _case("feat_inhomogen", "features", flags=dict(inhomogen=True, inh_delta=0.05)),
    # Factor: film count
    _case("films_8", "films", n_films=8),
    _case("films_48", "films", n_films=48),
    # Extremes
    _case(
        "ext_small",
        "extremes",
        n_films=8,
        wl_range=(400.0, 700.0, 61),
        angles=(0.0,),
    ),
    _case(
        "ext_large",
        "extremes",
        n_films=48,
        wl_range=(300.0, 2500.0, 1001),
        angles=(20.0, 40.0, 60.0),
    ),
]


def _materials_arrays(wl: np.ndarray, kind: str):
    """Per-wavelength dispersive complex indices (n + i*k)."""
    lam_um = wl * 1e-3
    inv2 = 1.0 / (lam_um * lam_um)
    inv4 = inv2 * inv2
    # TiO2-like high index with weak UV-tail absorption
    n_h = (2.22 + 0.045 * inv2 + 0.002 * inv4) + 1j * (
        1e-4 + 2e-3 * np.exp(-(wl - 300.0) / 40.0)
    )
    # SiO2-like low index with weak absorption
    n_l = (1.45 + 0.0035 * inv2) + 1j * np.full_like(wl, 1e-5)
    # BK7-like substrate
    n_sub = (1.505 + 0.0042 * inv2) + 0j
    n_metal = None
    if kind == "metal":
        # Strongly absorbing Drude/Ag-like dispersive metal layer
        n_metal = (0.15 + 0.05 * lam_um) + 1j * (2.5 + 4.5 * lam_um)
    return n_h, n_l, n_sub, n_metal


def build_problem(c: dict):
    """Build (layers, names, n_sub, targets, wl) for a matrix case."""
    w0, w1, n_wl = c["wl_range"]
    wl = np.linspace(float(w0), float(w1), int(n_wl))
    n_h, n_l, n_sub, n_metal = _materials_arrays(wl, c["materials"])

    n_films = int(c["n_films"])
    metal_idx = n_films // 2 if n_metal is not None else -1
    layers, names = [], []
    for i in range(n_films):
        if i == metal_idx:
            layers.append((n_metal, 15.0))
            names.append(f"M{i}")
            continue
        is_h = (i % 2) == 0
        qw = 550.0 / (4.0 * (2.35 if is_h else 1.46))
        d = qw * (1.0 + 0.25 * np.sin(1.7 * i + 0.4))
        layers.append((n_h if is_h else n_l, float(d)))
        names.append(f"{'H' if is_h else 'L'}{i}")

    tc = TargetCollection()
    for a in c["angles"]:
        af = float(a)
        if c["targets"] == "sp_distinct":
            # Distinct R and T targets per polarization and angle
            rs_tgt = np.full_like(wl, min(0.95, 0.02 + 0.001 * af))
            rp_tgt = np.full_like(wl, min(0.95, 0.10 + 0.002 * af))
            ts_tgt = np.full_like(wl, max(0.05, 0.95 - 0.002 * af))
            tp_tgt = np.full_like(wl, max(0.05, 0.85 - 0.001 * af))
            tc.add(SpectralTarget(wl, rs_tgt, np.full_like(wl, TOL), "s", "R", kind="e", angle_deg=af))
            tc.add(SpectralTarget(wl, rp_tgt, np.full_like(wl, TOL), "p", "R", kind="e", angle_deg=af))
            tc.add(SpectralTarget(wl, ts_tgt, np.full_like(wl, TOL), "s", "T", kind="e", angle_deg=af))
            tc.add(SpectralTarget(wl, tp_tgt, np.full_like(wl, TOL), "p", "T", kind="e", angle_deg=af))
        elif c["targets"] == "unpol":
            ru_tgt = np.full_like(wl, min(0.95, 0.05 + 0.0015 * af))
            tu_tgt = np.full_like(wl, max(0.05, 0.92 - 0.0015 * af))
            tc.add(SpectralTarget(wl, ru_tgt, np.full_like(wl, TOL), "u", "R", kind="e", angle_deg=af))
            tc.add(SpectralTarget(wl, tu_tgt, np.full_like(wl, TOL), "u", "T", kind="e", angle_deg=af))
        else:
            raise ValueError(f"Unknown targets mode: {c['targets']}")

    return layers, names, n_sub, tc, wl


def _raise_priority():
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass.restype = ctypes.c_int
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)


def _time_adaptive(fn, target_block_s: float = 0.012, blocks: int = 5) -> tuple[float, float]:
    """Warm up, pick inner count for ~target_block_s per block, return (median_s, min_s)."""
    # Warmup + probe
    t0 = time.perf_counter()
    fn()
    dt1 = max(time.perf_counter() - t0, 1e-7)
    inner = max(1, min(200, int(target_block_s / dt1)))
    # Extra warmup block
    for _ in range(max(1, min(inner, 4))):
        fn()
    samples = []
    for _ in range(blocks):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        samples.append((time.perf_counter() - t0) / inner)
    return statistics.median(samples), min(samples)


def _hash_thicknesses(stack) -> str:
    ds = [float(f["thickness"]) for f in stack.films()]
    return hashlib.sha256(struct.pack(f"<{len(ds)}d", *ds)).hexdigest()


def measure_case(c: dict, lm_iters: int = 3, lm_repeats: int = 3, skip_fd: bool = False) -> dict:
    layers, names, n_sub, tc, wl = build_problem(c)
    spec = build_merit_spec(tc)
    angles = np.asarray(c["angles"], dtype=float)
    flags = c["flags"] or None

    def fresh_stack():
        st, _ = stack_from_layers(
            layers, wl, None, names=names, substrate=(n_sub, "sub"), film_flags=flags
        )
        return st

    stack = fresh_stack()
    ctx = SmatrixContext(spec, wl, angles_deg=angles)
    sim = ctx.simulate(stack)
    merit = float(spec.merit(sim, 1e6))
    resid_sha = hashlib.sha256(np.asarray(spec.residuals(sim)).tobytes()).hexdigest()
    merit_hex = struct.pack("<d", merit).hex()

    sim_med, sim_min = _time_adaptive(lambda: ctx.simulate(stack))
    sm_med, sm_min = _time_adaptive(lambda: spec.merit(ctx.simulate(stack), 1e6))

    # Analytic LM (fixed iteration budget)
    ctx_an = SmatrixContext(spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=lm_iters))
    ctx_an.refine_thicknesses_report(fresh_stack())  # warmup
    an_times = []
    an_mf_hex = an_d_sha = None
    an_rep = None
    for _ in range(lm_repeats):
        st = fresh_stack()
        t0 = time.perf_counter()
        mf, rep = ctx_an.refine_thicknesses_report(st)
        an_times.append(time.perf_counter() - t0)
        mf_hex = struct.pack("<d", float(mf)).hex()
        d_sha = _hash_thicknesses(st)
        if an_mf_hex is None:
            an_mf_hex, an_d_sha, an_rep = mf_hex, d_sha, rep
        else:
            assert mf_hex == an_mf_hex and d_sha == an_d_sha, f"non-deterministic analytic LM on {c['name']}"

    # FD LM (fixed iteration budget)
    fd_med = fd_min = None
    fd_mf_hex = fd_d_sha = None
    fd_rep = None
    if not skip_fd:
        ctx_fd = SmatrixContext(
            spec, wl, angles_deg=angles, lm=LmConfig(max_iterations=lm_iters, jacobian="fd")
        )
        # Use 1 warmup + fewer repeats if very slow
        t0 = time.perf_counter()
        st0 = fresh_stack()
        mf0, rep0 = ctx_fd.refine_thicknesses_report(st0)
        dt0 = time.perf_counter() - t0
        fd_reps = 1 if dt0 > 1.0 else lm_repeats
        fd_times = []
        if fd_reps == 1:
            fd_times.append(dt0)
            fd_mf_hex = struct.pack("<d", float(mf0)).hex()
            fd_d_sha = _hash_thicknesses(st0)
            fd_rep = rep0
        else:
            for _ in range(fd_reps):
                st = fresh_stack()
                t0 = time.perf_counter()
                mf, rep = ctx_fd.refine_thicknesses_report(st)
                fd_times.append(time.perf_counter() - t0)
                mf_hex = struct.pack("<d", float(mf)).hex()
                d_sha = _hash_thicknesses(st)
                if fd_mf_hex is None:
                    fd_mf_hex, fd_d_sha, fd_rep = mf_hex, d_sha, rep
                else:
                    assert mf_hex == fd_mf_hex and d_sha == fd_d_sha, f"non-deterministic FD LM on {c['name']}"
        fd_med = statistics.median(fd_times)
        fd_min = min(fd_times)

    return {
        "case": c["name"],
        "factor": c["factor"],
        "n_films": c["n_films"],
        "n_wl": c["wl_range"][2],
        "n_angles": len(c["angles"]),
        "points": c["wl_range"][2] * len(c["angles"]),
        "merit": merit,
        "merit_hex": merit_hex,
        "resid_sha256": resid_sha,
        "sim_us": sim_med * 1e6,
        "sim_min_us": sim_min * 1e6,
        "sim_merit_us": sm_med * 1e6,
        "sim_merit_min_us": sm_min * 1e6,
        "an_ms": statistics.median(an_times) * 1e3,
        "an_min_ms": min(an_times) * 1e3,
        "an_iters": an_rep["iterations"],
        "an_evals": an_rep["evals"],
        "an_jacs": an_rep["analytic_jacobians"],
        "an_merit_hex": an_mf_hex,
        "an_d_sha256": an_d_sha,
        "fd_ms": None if fd_med is None else fd_med * 1e3,
        "fd_min_ms": None if fd_min is None else fd_min * 1e3,
        "fd_iters": None if fd_rep is None else fd_rep["iterations"],
        "fd_merit_hex": fd_mf_hex,
        "fd_d_sha256": fd_d_sha,
    }


def _run_child(case_names: list[str], lm_iters: int, lm_repeats: int, skip_fd: bool):
    if os.environ.get("BENCH_HIGH_PRI", "1") == "1":
        _raise_priority()
    selected = [c for c in CASES if not case_names or c["name"] in case_names]
    out = [measure_case(c, lm_iters=lm_iters, lm_repeats=lm_repeats, skip_fd=skip_fd) for c in selected]
    print(json.dumps(out))


def _print_comparison(records: list[dict], stages: list[str], threads_list: list[str]):
    base = stages[0]
    cases_order = [c["name"] for c in CASES if any(r["case"] == c["name"] for r in records)]
    for t in threads_list:
        print(f"\n=== Threads: {t} ===")
        hdr = f"{'case':<14} {'metric':<8} " + " ".join(f"{s:>12}" for s in stages)
        if len(stages) >= 2:
            hdr += f" {'last/base':>10}"
        print(hdr)
        for cname in cases_order:
            for metric, unit, key in (
                ("sim", "us", "sim_us"),
                ("sim+m", "us", "sim_merit_us"),
                ("an_lm", "ms", "an_ms"),
                ("fd_lm", "ms", "fd_ms"),
            ):
                vals = []
                for s in stages:
                    pts = [
                        r[key]
                        for r in records
                        if r["stage"] == s and r["threads"] == t and r["case"] == cname and r[key] is not None
                    ]
                    vals.append(statistics.median(pts) if pts else None)
                if all(v is None for v in vals):
                    continue
                row = f"{cname:<14} {metric:<8} " + " ".join(
                    f"{v:10.2f}{unit}" if v is not None else f"{'-':>12}" for v in vals
                )
                if len(stages) >= 2 and vals[0] and vals[-1]:
                    pct = 100.0 * (vals[-1] / vals[0] - 1.0)
                    row += f" {pct:+9.2f}%"
                print(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--cases", nargs="*", default=[], help="Subset of case names to run")
    ap.add_argument("--threads", nargs="*", default=list(DEFAULT_THREADS), help="Thread counts (1, 8, 16, default)")
    ap.add_argument("--lm-iters", type=int, default=3)
    ap.add_argument("--lm-repeats", type=int, default=3)
    ap.add_argument("--skip-fd", action="store_true")
    ap.add_argument("--snaps-dir", type=str, default=None, help="Directory of built snapshots")
    ap.add_argument("--snaps", nargs="*", default=[], help="Snapshot names under --snaps-dir to compare")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--allow-bit-change", action="store_true")
    ap.add_argument("--out", type=str, default=None, help="Write JSONL records to this path")
    args = ap.parse_args()

    if args.child:
        _run_child(args.cases, args.lm_iters, args.lm_repeats, args.skip_fd)
        return

    stages = args.snaps if args.snaps else ["current"]
    records: list[dict] = []
    out_file = Path(args.out).open("w", encoding="utf-8") if args.out else None

    try:
        for r_idx in range(args.rounds):
            s_order = stages[r_idx % len(stages) :] + stages[: r_idx % len(stages)]
            if r_idx % 2 == 1:
                s_order = s_order[::-1]
            t_order = args.threads[r_idx % len(args.threads) :] + args.threads[: r_idx % len(args.threads)]
            for t in t_order:
                for s in s_order:
                    env = os.environ.copy()
                    env.pop("RAYON_NUM_THREADS", None)
                    env.pop("NAVETTE_LM_THREADS", None)
                    env.pop("NAVETTE_TREE", None)
                    if t != "default":
                        env["RAYON_NUM_THREADS"] = str(t)
                    if args.snaps_dir and s != "current":
                        env["NAVETTE_TREE"] = str(Path(args.snaps_dir) / s)
                    cmd = [
                        sys.executable,
                        __file__,
                        "--child",
                        f"--lm-iters={args.lm_iters}",
                        f"--lm-repeats={args.lm_repeats}",
                    ]
                    if args.skip_fd:
                        cmd.append("--skip-fd")
                    if args.cases:
                        cmd.extend(["--cases", *args.cases])
                    p = subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
                    rows = json.loads(p.stdout)
                    for row in rows:
                        row.update(stage=s, threads=str(t), round=r_idx + 1)
                        records.append(row)
                        if out_file:
                            print(json.dumps(row), file=out_file, flush=True)
            print(f"round {r_idx + 1}/{args.rounds} done", flush=True)
    finally:
        if out_file:
            out_file.close()

    # Verify bit-exactness across stages and thread counts
    if not args.allow_bit_change:
        mismatches = []
        by_case: dict[str, dict] = {}
        for rec in records:
            cname = rec["case"]
            fp = (
                rec["merit_hex"],
                rec["resid_sha256"],
                rec["an_merit_hex"],
                rec["an_d_sha256"],
                rec["fd_merit_hex"],
                rec["fd_d_sha256"],
            )
            if cname not in by_case:
                by_case[cname] = (fp, rec["stage"], rec["threads"])
            elif by_case[cname][0] != fp:
                mismatches.append((cname, by_case[cname][1:], (rec["stage"], rec["threads"]), by_case[cname][0], fp))
        if mismatches:
            print("\nBIT-EXACTNESS MISMATCHES:", file=sys.stderr)
            for m in mismatches[:10]:
                print(" ", m, file=sys.stderr)
            sys.exit(1)
        print("\nBit-exactness verified across all stages and thread counts.")

    _print_comparison(records, stages, [str(t) for t in args.threads])


if __name__ == "__main__":
    main()
