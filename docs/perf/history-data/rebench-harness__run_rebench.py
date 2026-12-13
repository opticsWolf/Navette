#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interleaved rebench runner: rotates the three refs round by round."""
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

# mode -> (rounds, repeats, inner, warmup)
CONFIG = {
    "default": (12, 31, 50, 3),
    "controlled": (9, 25, 300, 3),
}


def run_one(mode, label, tree):
    env = dict(os.environ)
    env["NAVETTE_TREE"] = str(tree)
    env["NAVETTE_LABEL"] = label
    env["NAVETTE_MODE"] = mode
    env.pop("RAYON_NUM_THREADS", None)
    if mode == "controlled":
        env["RAYON_NUM_THREADS"] = "1"
    rounds, repeats, inner, warmup = CONFIG[mode]
    out = subprocess.run(
        [PY, str(HARNESS), str(repeats), str(inner), str(warmup)],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"{mode}/{label} failed rc={out.returncode}\n{out.stderr[-2000:]}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def main():
    modes = sys.argv[1:] or ["default", "controlled"]
    for mode in modes:
        rounds = CONFIG[mode][0]
        dest = ROOT / "logs" / f"rebench_{mode}.jsonl"
        with dest.open("w", encoding="utf-8") as fh:
            for r in range(rounds):
                order = REFS[r % 3:] + REFS[:r % 3]
                for label, tree in order:
                    rec = run_one(mode, label, tree)
                    rec["round"] = r
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    t = rec["timing"]
                    print(f"{mode} r{r:02d} {label:8s} best {t['simulate_best_s']*1e6:8.2f} us  "
                          f"median {t['simulate_median_s']*1e6:8.2f}  "
                          f"spread {t['simulate_stdev_s']/t['simulate_median_s']*100:5.1f}%")
        print(f"wrote {dest}")


if __name__ == "__main__":
    main()
