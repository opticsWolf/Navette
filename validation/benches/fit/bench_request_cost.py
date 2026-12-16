# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Measure fit request/reply costs and optionally compare full reports by bit."""

import argparse
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _bench_common import bench_provenance, require_release, setup_bench

setup_bench()

import numpy as np
from navette import _fit
from navette import fit as fitting


def problem(bands=16, points=2001):
    grid = np.linspace(400.0, 800.0, points)
    return fitting.FitProblem(
        model={
            "materials": [
                {"name": name, "model": "Konstant", "params": {"n": n}}
                for name, n in [("air", 1.0), ("glass", 1.52), ("film", 2.2)]
            ],
            "structures": [{"label": "main", "layers": [
                {"material_code": "film", "thickness_nm": 80.0},
            ], "groups": []}],
        },
        environments=[fitting.Environment("sample", "air", "glass", [{"structure": "main"}])],
        data=[
            fitting.Dataset(f"band-{i}", ("Rs", "Rp", "Ts", "Tp")[i % 4], grid,
                            np.full(points, 0.1 if i % 4 < 2 else 0.9),
                            np.full(points, 0.01), angle_deg=7.1 + 12.0 * (i // 4))
            for i in range(bands)
        ],
        parameters=[fitting.Parameter("layer[main:0].thickness", lb=50.0, ub=120.0)],
        lsq={"max_iterations": 4},
    )


def report_bits(value):
    if is_dataclass(value):
        return {field.name: report_bits(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return value.view(np.uint64).tolist()
    if isinstance(value, (float, np.floating)):
        return int(np.float64(value).view(np.uint64))
    if isinstance(value, dict):
        return {k: report_bits(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [report_bits(v) for v in value]
    return value


def measure(case, rounds):
    document = case.to_document()
    if hasattr(_fit, "evaluate_program_arrays"):
        program, arrays, _ = fitting._program_arrays(case)
        reply, _ = _fit.evaluate_program_arrays(program, arrays)
        door = "arrays"
    else:
        reply = _fit.evaluate_program_json(case.to_json())
        door = "json"
    phases = {
        "to_json": case.to_json,
        "json_dumps": lambda: json.dumps(document),
        "evaluate": lambda: fitting.evaluate(case),
        "fit": lambda: fitting.fit(case),
        "json_loads": lambda: json.loads(reply),
    }
    samples = {name: [] for name in phases}
    for fn in phases.values():
        fn()
    for _ in range(rounds):
        for name, fn in phases.items():
            start = perf_counter()
            fn()
            samples[name].append(perf_counter() - start)
    return {
        "door": door,
        "reply_bytes": len(reply.encode("utf-8")),
        "samples_s": samples,
        "median_s": {name: median(values) for name, values in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--write-reference", type=Path)
    parser.add_argument("--compare-reference", type=Path)
    args = parser.parse_args()
    if args.rounds < 5:
        parser.error("at least five rounds are required")
    require_release()
    provenance = bench_provenance()
    provenance["recorded_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        import orjson
    except ImportError:
        orjson = None
    provenance["orjson_installed"] = None if orjson is None else orjson.__version__

    if args.write_reference or args.compare_reference:
        case = problem()
        reports = {"evaluate": report_bits(fitting.evaluate(case)), "fit": report_bits(fitting.fit(case))}
        if args.write_reference:
            args.write_reference.write_text(json.dumps(reports), encoding="utf-8")
        if args.compare_reference:
            expected = json.loads(args.compare_reference.read_text(encoding="utf-8"))
            for name, report in reports.items():
                if report != expected[name]:
                    raise SystemExit(f"{name} report differs from the reference")
            print("Full evaluate and fit reports match the reference bit-for-bit")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8", newline="\n") as out:
        for bands, points in [(16, 2001), (1, 2001), (16, 51)]:
            row = {"provenance": provenance, "bands": bands, "points": points,
                   **measure(problem(bands, points), args.rounds)}
            out.write(json.dumps(row) + "\n")
            print(bands, points, row["median_s"], row["reply_bytes"])


if __name__ == "__main__":
    main()
