#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run each ref's own bench_eval.py with its recorded defaults (5, 50)."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(r"D:\navette_rebench")
PY = r"D:\User\Documents\Python\Navette\.venv\Scripts\python.exe"
REFS = [("0.10.0", ROOT / "0.10.0"), ("0.11.0", ROOT / "0.11.0"), ("head", ROOT / "head")]
LINE = re.compile(r"^\s+(assemble|simulate|merit_only|simulate_merit|eval)\s+([0-9.]+) us")


def run(label, tree):
    env = dict(os.environ)
    env.pop("RAYON_NUM_THREADS", None)
    out = subprocess.run(
        [PY, str(tree / "validation" / "benches" / "synthesis" / "bench_eval.py")],
        cwd=str(tree), env=env, capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise SystemExit(f"{label} failed rc={out.returncode}\n{out.stderr[-2000:]}")
    phases = {}
    merit = None
    for line in out.stdout.splitlines():
        m = LINE.match(line)
        if m:
            phases[m.group(1)] = float(m.group(2)) * 1e-6
        if line.startswith("merit:"):
            merit = float(line.split(":", 1)[1])
    assert len(phases) == 5, out.stdout
    return {"label": label, "phases": phases, "merit": merit, "rc": out.returncode}


def main():
    rounds = 6
    dest = ROOT / "logs" / "bench_eval_defaults.jsonl"
    with dest.open("w", encoding="utf-8") as fh:
        for r in range(rounds):
            for label, tree in REFS[r % 3:] + REFS[:r % 3]:
                rec = run(label, tree)
                rec["round"] = r
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                t = rec["phases"]
                print(f"r{r} {label:8s} assemble {t['assemble']*1e6:7.2f} "
                      f"simulate {t['simulate']*1e6:6.2f} merit {t['merit_only']*1e6:5.2f} "
                      f"eval {t['eval']*1e6:7.2f}")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
