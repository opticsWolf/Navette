#!/usr/bin/env python3
"""Interleaved benchmark harness for Navette 0.12 perf pass 2.

Compares snapshots under D:/navette_perf_forensics/pass2/snaps/<name> across
RAYON_NUM_THREADS = 1, 8, 16, default (32) with HIGH_PRIORITY_CLASS (optional)
and verifies all bit-exact fingerprints (simulate merit, residuals SHA-256,
refine merit, refine thicknesses SHA-256) on every process.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SNAPS = ROOT / "snaps"
THREADS = ("1", "8", "16", "default")
PIN_MERIT = "46dc154d6946ee40"
PIN_RESID = "0698c6f02f57ce89649c9ab5ba03deb0056108d30bd727f1684a935be69672d5"
PIN_REFINE_MF = "9b4d984c083fe340"
PIN_REFINE_D = "35d2a1c38695e60f8b5ab2731843bfbbd404112b15ef44c7f010009a9e9e8bac"


def raise_priority():
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass.restype = ctypes.c_int
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)


def child():
    if os.environ.get("PASS2_HIGH_PRI", "1") == "1":
        raise_priority()
    sys.path.insert(0, "D:/navette_rebench")
    import rebench_simulate as h
    from navette._smatrix import LmConfig

    layers, names, materials, targets, _ = h.problem()
    spec = h.build_merit_spec(targets)

    def fresh_stack():
        return h.stack_from_layers(layers, h.WL, materials, names=names)[0]

    stack = fresh_stack()
    ctx = h.SmatrixContext(spec, h.WL, angles_deg=h.ANGLES)
    sim = ctx.simulate(stack)
    merit = spec.merit(sim, 1e6)
    digest = hashlib.sha256(spec.residuals(sim).tobytes()).hexdigest()

    call = lambda: ctx.simulate(stack)
    for _ in range(3):
        h.block(call, 120)
    samples = [1e6 * h.block(call, 120) for _ in range(11)]

    # 2-iteration refine_thicknesses (same as item5/run-item5.py)
    lm = LmConfig(max_iterations=2)
    refine = h.SmatrixContext(spec, h.WL, lm=lm, angles_deg=h.ANGLES)
    refine.refine_thicknesses(fresh_stack())
    durations = []
    fingerprints = []
    thickness_hashes = []
    for _ in range(5):
        trial = fresh_stack()
        begin = time.perf_counter()
        mf = refine.refine_thicknesses(trial)
        durations.append(1e6 * (time.perf_counter() - begin))
        fingerprints.append(struct.pack("<d", mf).hex())
        thicknesses = [film["thickness"] for film in trial.films()]
        thickness_hashes.append(
            hashlib.sha256(struct.pack(f"<{len(thicknesses)}d", *thicknesses)).hexdigest()
        )
    assert len(set(fingerprints)) == len(set(thickness_hashes)) == 1

    print(
        json.dumps(
            dict(
                profile=h.native.build_profile(),
                merit=merit,
                merit_fingerprint=struct.pack("<d", merit).hex(),
                residual_sha256=digest,
                refine_fingerprint=fingerprints[0],
                refine_thickness_sha256=thickness_hashes[0],
                simulate_us=statistics.median(samples),
                simulate_min_us=min(samples),
                simulate_blocks_us=samples,
                refine_us=statistics.median(durations),
                refine_min_us=min(durations),
            )
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--allow-bit-change", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("stages", nargs="*")
    args = ap.parse_args()

    if args.child:
        child()
        return

    stages = tuple(args.stages)
    if not stages:
        print("Specify at least one snapshot name under snaps/", file=sys.stderr)
        sys.exit(2)

    out_path = Path(args.out) if args.out else ROOT / "trials_latest.jsonl"
    records = []
    with out_path.open("w", encoding="utf-8") as log:
        for i in range(args.rounds):
            order = stages[i % len(stages) :] + stages[: i % len(stages)]
            if i % 2:
                order = order[::-1]
            t_order = THREADS[i % len(THREADS) :] + THREADS[: i % len(THREADS)]
            for threads in t_order:
                for stage in order:
                    env = os.environ.copy()
                    env["NAVETTE_TREE"] = str(SNAPS / stage)
                    env.pop("RAYON_NUM_THREADS", None)
                    env.pop("NAVETTE_LM_THREADS", None)
                    if threads != "default":
                        env["RAYON_NUM_THREADS"] = threads
                    p = subprocess.run(
                        [sys.executable, __file__, "--child"],
                        env=env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    data = json.loads(p.stdout)
                    data.update(stage=stage, threads=threads, round=i + 1, exit=p.returncode)
                    print(json.dumps(data), file=log, flush=True)
                    records.append(data)
                    assert data["profile"] == "release", data
                    if not args.allow_bit_change:
                        assert data["merit_fingerprint"] == PIN_MERIT, data
                        assert data["residual_sha256"] == PIN_RESID, data
                        assert data["refine_fingerprint"] == PIN_REFINE_MF, data
                        assert data["refine_thickness_sha256"] == PIN_REFINE_D, data
            print(f"round {i+1}/{args.rounds}: done", flush=True)

    base = stages[0]
    print(f"\n{'threads':>7} {'stage':<14} {'sim med us':>10} {'[min,max]':>17} {'vs base':>8} {'ref med us':>10} {'vs base':>8} {'fp':>16}")
    for threads in THREADS:
        base_sim = statistics.median(
            [x["simulate_us"] for x in records if (x["threads"], x["stage"]) == (threads, base)]
        )
        base_ref = statistics.median(
            [x["refine_us"] for x in records if (x["threads"], x["stage"]) == (threads, base)]
        )
        for stage in stages:
            data = [x for x in records if (x["threads"], x["stage"]) == (threads, stage)]
            s_med = statistics.median([x["simulate_us"] for x in data])
            s_min = min(x["simulate_us"] for x in data)
            s_max = max(x["simulate_us"] for x in data)
            r_med = statistics.median([x["refine_us"] for x in data])
            ds = 100.0 * (s_med / base_sim - 1.0)
            dr = 100.0 * (r_med / base_ref - 1.0)
            print(
                f"{threads:>7} {stage:<14} {s_med:10.3f} [{s_min:7.2f},{s_max:7.2f}] {ds:+7.2f}% {r_med:10.3f} {dr:+7.2f}% {data[0]['merit_fingerprint']:>16}"
            )


if __name__ == "__main__":
    main()
