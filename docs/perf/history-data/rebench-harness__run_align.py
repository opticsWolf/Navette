#!/usr/bin/env python3
"""Alignment check: 7abe705 vs 300c170, default codegen and forced alignment,
interleaved rounds at fixed thread counts. Prints per-ref median of best."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_candidate import ROOT, run_one  # noqa: E402

REFS = [
    ("7abe705", ROOT / "bisect" / "7abe705"),
    ("300c170", ROOT / "bisect" / "300c170"),
    ("7abe705_al", ROOT / "bisect" / "7abe705_al"),
    ("300c170_al", ROOT / "bisect" / "300c170_al"),
]


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    for cpus in (8, 16):
        best = {label: [] for label, _ in REFS}
        fps = set()
        dest = ROOT / "logs" / f"align_{cpus}.jsonl"
        with dest.open("w", encoding="utf-8") as fh:
            for r in range(rounds):
                k = r % len(REFS)
                for label, tree in REFS[k:] + REFS[:k]:
                    rec = run_one(label, tree, cpus=cpus)
                    rec["round"] = r
                    fh.write(json.dumps(rec) + "\n")
                    best[label].append(rec["timing"]["simulate_best_s"] * 1e6)
                    fps.add(rec["merit_fingerprint"])
        med = {k: statistics.median(v) for k, v in best.items()}
        print(f"N={cpus} fingerprints={sorted(fps)}")
        for label, _ in REFS:
            print(f"  {label:11s} median(best) {med[label]:7.2f} us  runs {[round(x, 2) for x in best[label]]}")
        print(f"  default  300c170/7abe705 {100 * (med['300c170'] / med['7abe705'] - 1):+.2f} %")
        print(f"  aligned  300c170/7abe705 {100 * (med['300c170_al'] / med['7abe705_al'] - 1):+.2f} %")


if __name__ == "__main__":
    main()
