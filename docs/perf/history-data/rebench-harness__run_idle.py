#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Idle-host default-thread runs (no affinity, rayon default pool)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(r"D:\navette_rebench")
PY = r"D:\User\Documents\Python\Navette\.venv\Scripts\python.exe"
HARNESS = ROOT / "rebench_simulate.py"
REFS = [("0.10.0", ROOT / "0.10.0"), ("0.11.0", ROOT / "0.11.0"), ("head", ROOT / "head")]


def run_one(label, tree):
    env = dict(os.environ)
    env["NAVETTE_TREE"] = str(tree)
    env["NAVETTE_LABEL"] = label
    env["NAVETTE_MODE"] = "default"
    env.pop("RAYON_NUM_THREADS", None)
    out = subprocess.run(
        [PY, str(HARNESS), "31", "50", "3"],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"{label} failed rc={out.returncode}\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    rounds = 24
    dest = ROOT / "logs" / "rebench_default_idle.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in range(rounds):
            order = REFS[r % 3:] + REFS[:r % 3]
            for label, tree in order:
                rec = run_one(label, tree)
                rec["round"] = r
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                t = rec["timing"]
                print(f"r{r:02d} {label:8s} best {t['simulate_best_s']*1e6:6.2f} "
                      f"median {t['simulate_median_s']*1e6:6.2f} "
                      f"spread {t['simulate_stdev_s']/t['simulate_median_s']*100:4.1f}%")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
