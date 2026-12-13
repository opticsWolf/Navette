#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Consolidated summary of the Navette 0.12 rebench data."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

LOGS = Path(r"D:\navette_rebench\logs")


def load(name):
    return [json.loads(x) for x in (LOGS / name).read_text().splitlines() if x.strip()]


def us(x):
    return x * 1e6


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(q * (len(xs) - 1))))]


def grouped(recs, labels):
    out = {k: [] for k in labels}
    for r in recs:
        if r["label"] in out:
            out[r["label"]].append(r)
    return out


def table(title, groups):
    print(f"\n== {title} ==")
    print(f"{'ref':10s} {'runs':>4s} {'floor':>8s} {'p05':>8s} {'median(best)':>13s} "
          f"{'p25':>8s} {'median':>8s} {'spread':>7s}")
    for label, recs in groups.items():
        bests = [r["timing"]["simulate_best_s"] for r in recs]
        blocks = [b for r in recs for b in r["timing"]["blocks_s"]]
        spreads = [r["timing"]["simulate_stdev_s"] / r["timing"]["simulate_median_s"] for r in recs]
        print(f"{label:10s} {len(recs):4d} {us(min(blocks)):8.2f} {us(pct(blocks,0.05)):8.2f} "
              f"{us(statistics.median(bests)):13.2f} {us(pct(blocks,0.25)):8.2f} "
              f"{us(statistics.median(blocks)):8.2f} {statistics.median(spreads)*100:6.1f}%")
    floors = {k: min(b for r in v for b in r["timing"]["blocks_s"]) for k, v in groups.items()}
    keys = list(groups)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            print(f"  floor {keys[j]}/{keys[i]} = {floors[keys[j]]/floors[keys[i]]:.4f}x")
    fps = {k: sorted({r["merit_fingerprint"] for r in v}) for k, v in groups.items()}
    print("  fingerprints:", fps)


def main():
    d = load("rebench_default.jsonl")
    table("default threads (32 logical, wall)", grouped(d, ["0.10.0", "0.11.0", "head"]))
    table("N=1 pinned (9 rounds)",
          grouped(load("rebench_controlled.jsonl"), ["0.10.0", "0.11.0", "head"]))
    table("N=2 pinned (4 rounds)", grouped(load("scaling_2.jsonl"), ["0.10.0", "0.11.0", "head"]))
    table("N=4 pinned (4 rounds)", grouped(load("scaling_4.jsonl"), ["0.10.0", "0.11.0", "head"]))
    table("N=8 pinned (12 rounds)",
          grouped(load("scaling_8.jsonl") + load("focus_8.jsonl"), ["0.10.0", "0.11.0", "head"]))
    table("N=16 pinned (12 rounds)",
          grouped(load("scaling_16.jsonl") + load("focus_16.jsonl"), ["0.10.0", "0.11.0", "head"]))
    table("N=32 pinned (4 rounds)", grouped(load("scaling_32.jsonl"), ["0.10.0", "0.11.0", "head"]))

    print("\n== bisect at N=8 pinned, candidate vs anchors ==")
    print(f"{'commit':10s} {'N=8 median':>11s} {'0.10 anchor':>12s} {'0.11 anchor':>12s} "
          f"{'vs 0.10':>9s} {'runs':>5s}")
    rows = []
    four = load("bisect_ndarray.jsonl")
    for name in ["d9faa79", "c9e964d"]:
        rows.append((name, grouped(four, ["0.10.0", name, "0.11.0"])))
    for name, fname in [("2d748b0", "cand_2d748b0.jsonl"),
                        ("7abe705", "cand8_7abe705.jsonl"),
                        ("300c170", "cand8_300c170.jsonl")]:
        rows.append((name, grouped(load(fname), ["0.10.0", name, "0.11.0"])))
    out = []
    for name, g in rows:
        c = statistics.median([r["timing"]["simulate_best_s"] for r in g[name]])
        a = statistics.median([r["timing"]["simulate_best_s"] for r in g["0.10.0"]])
        b = statistics.median([r["timing"]["simulate_best_s"] for r in g["0.11.0"]])
        out.append((name, c, a, b, len(g[name])))
    for name, c, a, b, n in sorted(out, key=lambda r: r[1]):
        print(f"{name:10s} {us(c):11.2f} {us(a):12.2f} {us(b):12.2f} {c/a-1:+8.2%} {n:5d}")


if __name__ == "__main__":
    main()
