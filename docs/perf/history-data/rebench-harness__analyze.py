#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Summarize the interleaved rebench JSONL: floors, spreads, paired ratios."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(r"D:\navette_rebench\logs")
ORDER = ["0.10.0", "0.11.0", "head"]


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def load(mode):
    recs = [json.loads(line) for line in (ROOT / f"rebench_{mode}.jsonl").read_text().splitlines()]
    by = {label: [] for label in ORDER}
    for rec in recs:
        by[rec["label"]].append(rec)
    return recs, by


def us(x):
    return x * 1e6


def summarize(mode):
    recs, by = load(mode)
    rounds = max(r["round"] for r in recs) + 1
    print(f"\n=== {mode} mode: {rounds} interleaved rounds per ref ===")
    print("ref       runs   best-of-bests   median-of-bests   min-block   p05-block   max-block   median spread")
    pooled = {}
    for label in ORDER:
        runs = by[label]
        bests = [r["timing"]["simulate_best_s"] for r in runs]
        medians = [r["timing"]["simulate_median_s"] for r in runs]
        blocks = [b for r in runs for b in r["timing"]["blocks_s"]]
        pooled[label] = blocks
        spreads = [r["timing"]["simulate_stdev_s"] / r["timing"]["simulate_median_s"] for r in runs]
        print(f"{label:8s} {len(runs):5d} {us(min(bests)):13.2f} {us(statistics.median(bests)):17.2f} "
              f"{us(min(blocks)):11.2f} {us(pct(blocks, 0.05)):11.2f} {us(max(blocks)):11.2f} "
              f"{statistics.median(spreads)*100:12.1f}%")

    print("\npaired per-round ratios (same round, same host state):")
    print("comparison        metric            median   min     max")
    metrics = [("simulate_best_s", "best"), ("simulate_median_s", "median")]
    for a, b in [("0.11.0", "0.10.0"), ("head", "0.11.0"), ("head", "0.10.0")]:
        for key, name in metrics:
            ratios = []
            for r in range(rounds):
                ra = next(x for x in by[a] if x["round"] == r)[key] if False else None
                ma = [x for x in by[a] if x["round"] == r][0]["timing"][key]
                mb = [x for x in by[b] if x["round"] == r][0]["timing"][key]
                ratios.append(ma / mb)
            print(f"{a:>5s}/{b:<5s} {name:8s} {statistics.median(ratios)-1:+8.2%} "
                  f"{min(ratios)-1:+7.2%} {max(ratios)-1:+7.2%}")

    print("\npooled block quantiles (all blocks, all runs):")
    print("ref       p00(min)   p01     p05     p25   median")
    for label in ORDER:
        blocks = pooled[label]
        print(f"{label:8s} {us(min(blocks)):9.2f} {us(pct(blocks,0.01)):7.2f} {us(pct(blocks,0.05)):7.2f} "
              f"{us(pct(blocks,0.25)):7.2f} {us(statistics.median(blocks)):7.2f}")

    # floors as ratios
    print("\nfloor ratios (min of all blocks):")
    floor = {label: min(pooled[label]) for label in ORDER}
    print(f"0.11/0.10 = {floor['0.11.0']/floor['0.10.0']:.4f}x   "
          f"head/0.11 = {floor['head']/floor['0.11.0']:.4f}x   "
          f"head/0.10 = {floor['head']/floor['0.10.0']:.4f}x")

    # merit agreement
    fps = {label: {r["merit_fingerprint"] for r in by[label]} for label in ORDER}
    print("\nmerit fingerprints:", {k: sorted(v) for k, v in fps.items()})
    vers = {label: sorted({r["version"] for r in by[label]}) for label in ORDER}
    print("package versions:", vers)


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["default", "controlled"]:
        summarize(mode)
