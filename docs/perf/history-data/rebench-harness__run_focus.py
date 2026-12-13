#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Focused fixed-thread runs (default N=8, N=16) with more rounds."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\navette_rebench")
PY = r"D:\User\Documents\Python\Navette\.venv\Scripts\python.exe"
HARNESS = ROOT / "rebench_simulate.py"
REFS = [("0.10.0", ROOT / "0.10.0"), ("0.11.0", ROOT / "0.11.0"), ("head", ROOT / "head")]


def run_one(cpus, label, tree, repeats=15, inner=1200, warmup=2):
    env = dict(os.environ)
    env["NAVETTE_TREE"] = str(tree)
    env["NAVETTE_LABEL"] = label
    env["NAVETTE_MODE"] = "controlled"
    env["NAVETTE_CPUS"] = str(cpus)
    env["RAYON_NUM_THREADS"] = str(cpus)
    out = subprocess.run(
        [PY, str(HARNESS), str(repeats), str(inner), str(warmup)],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"cpus={cpus}/{label} failed rc={out.returncode}\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    for cpus, inner in [(8, 1200), (16, 1600)]:
        dest = ROOT / "logs" / f"focus_{cpus}.jsonl"
        with dest.open("w", encoding="utf-8") as fh:
            for r in range(rounds):
                order = REFS[r % 3:] + REFS[:r % 3]
                for label, tree in order:
                    rec = run_one(cpus, label, tree, repeats=15, inner=inner)
                    rec["round"] = r
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    t = rec["timing"]
                    print(f"cpus={cpus:2d} r{r} {label:8s} best {t['simulate_best_s']*1e6:7.2f} "
                          f"median {t['simulate_median_s']*1e6:7.2f} "
                          f"spread {t['simulate_stdev_s']/t['simulate_median_s']*100:4.1f}%")
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()
