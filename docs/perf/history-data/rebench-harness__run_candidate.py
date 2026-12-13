#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure one candidate commit against 0.10.0 and 0.11.0 anchors at N=8."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(r"D:\navette_rebench")
PY = r"D:\User\Documents\Python\Navette\.venv\Scripts\python.exe"
HARNESS = ROOT / "rebench_simulate.py"


def run_one(label, tree, cpus=8, repeats=15, inner=1200):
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
    cand_label = sys.argv[1]
    cand_tree = ROOT / "bisect" / cand_label
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    cpus = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    inner = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
    repeats = int(sys.argv[5]) if len(sys.argv) > 5 else 15
    refs = [("0.10.0", ROOT / "0.10.0"), (cand_label, cand_tree), ("0.11.0", ROOT / "0.11.0")]
    dest = ROOT / "logs" / f"cand{cpus}_{cand_label}.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in range(rounds):
            k = r % len(refs)
            for label, tree in refs[k:] + refs[:k]:
                rec = run_one(label, tree, cpus=cpus, inner=inner, repeats=repeats)
                rec["round"] = r
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                t = rec["timing"]
                print(f"r{r} {label:8s} best {t['simulate_best_s']*1e6:7.2f} "
                      f"median {t['simulate_median_s']*1e6:7.2f} fp {rec['merit_fingerprint']}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
