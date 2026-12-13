#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interleaved fixed-thread comparison of arbitrary candidate trees."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\navette_rebench")
PY = r"D:\User\Documents\Python\Navette\.venv\Scripts\python.exe"
HARNESS = ROOT / "rebench_simulate.py"

REFS = [
    ("0.10.0", ROOT / "0.10.0"),
    ("d9faa79", ROOT / "bisect" / "d9faa79"),
    ("c9e964d", ROOT / "bisect" / "c9e964d"),
    ("0.11.0", ROOT / "0.11.0"),
]


def run_one(cpus, label, tree, repeats, inner):
    env = dict(os.environ)
    env["NAVETTE_TREE"] = str(tree)
    env["NAVETTE_LABEL"] = label
    env["NAVETTE_MODE"] = "controlled"
    env["NAVETTE_CPUS"] = str(cpus)
    env["RAYON_NUM_THREADS"] = str(cpus)
    out = subprocess.run(
        [PY, str(HARNESS), str(repeats), str(inner), "2"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"{label} failed rc={out.returncode}\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    cpus = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    inner = int(sys.argv[3]) if len(sys.argv) > 3 else 1200
    dest = ROOT / "logs" / "bisect_ndarray.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in range(rounds):
            k = r % len(REFS)
            order = REFS[k:] + REFS[:k]
            for label, tree in order:
                rec = run_one(cpus, label, tree, 15, inner)
                rec["round"] = r
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                t = rec["timing"]
                print(f"r{r} {label:8s} best {t['simulate_best_s']*1e6:7.2f} "
                      f"median {t['simulate_median_s']*1e6:7.2f} "
                      f"fp {rec['merit_fingerprint']}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
