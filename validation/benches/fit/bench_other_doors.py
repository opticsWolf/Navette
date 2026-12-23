# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Time the other `navette.fit` JSON doors and estimate their JSON share.

Doors: `generate`, `tournament`, `benchmark`, `draw_truth`, `to_solver`,
`from_solver`, `fit_dispersion` and `table_to_model`. Problem-based doors run
at 16 bands x 2001 points, 1 x 2001 and 16 x 51; the spectrum doors at 2001
and 51 points; the optical-constant doors at 2001 and 51 nk points.
`generate` has no data axis, so its two rows are the same strategy request.
Solver work is kept small: `max_iterations` 4, one strategy, one seed.

For each door and size the script records:

* total: wall time of the public `navette.fit` call;
* python_encode: wall time of the Python-side request encoding, mirroring the
  public function (`json.dumps`, `_floats`, `FitProblem.to_json`, ...);
* native_call: wall time of the `_fit.*_json_text` call on a pre-encoded
  request, without the Python encode or decode;
* python_decode: wall time of `json.loads` plus the dataclass reconstruction
  the public function does with the reply;
* request_bytes and reply_bytes: UTF-8 bytes of all string arguments handed
  to the native call, and of the native reply text;
* unmarshaled_s and native_json_share_s: the native call time minus the time
  of the same work without bulk JSON marshaling, where that can be measured.

Since 0.13 the public `tournament`, `benchmark` and `draw_truth` use array
doors. Their `total` times those; the other phases still time the JSON doors,
which makes them the reference to compare `total` with.

The unmarshaled baseline is the private array door
`_fit.fit_program_arrays(program, arrays)`, which carries structure as small
JSON metadata and numeric arrays as NumPy pools. It is measured only where
the array door performs the same solver work:

* `tournament`: one strategy fit through `fit_program_arrays`;
* `fit_dispersion`: the same dispersion fit expressed as a `FitProblem`
  with the same explicit parameters and lsq settings;
* `table_to_model`: one such array-door fit per candidate, summed.

The array door also builds the curve pool the JSON tournament reply omits,
and converts replied NumPy arrays, so the subtraction is an estimate and can
come out slightly negative on a fast round. For `generate`, `draw_truth`,
`benchmark`, `to_solver` and `from_solver`
there is no unmarshaled path to the same work in the public bindings, so both
`unmarshaled_s` and `native_json_share_s` are null rather than guessed.
Timings are medians of `--rounds` rounds (at least five); raw samples are in
the JSONL output.
"""

import argparse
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


STRATEGY = fitting.Strategy("thickness", [fitting.Stage("all", ["kind=thickness"])])
LSQ = {"max_iterations": 4}


def strategy_request():
    return [
        fitting.orderings(["thicknesses", "groups", "materials"], sample=(6, 0)),
        fitting.groupings([[["thicknesses"], ["groups"]],
                           [["groups"], ["thicknesses"]]]),
    ]


def solver_record(points):
    wl = np.linspace(400.0, 800.0, points)
    return {
        "id": "R",
        "quantity": {"spectrum": "R_avg"},
        "angle": 8.0,
        "abscissa": wl,
        "columns": [0.2 + 0.01 * np.sin(wl / 50.0)],
    }


def dispersion_case(points):
    wl = np.linspace(300.0, 1200.0, points)
    n = 1.45 + 0.004 * (wl - 300.0) / 900.0
    spec = {"model": "Cauchy", "params": {"A": 1.45, "B": 0.004, "C": 0.0}}
    data = [fitting.NkDataset("n", "silica", wl, {"n": (n, 0.002)})]
    parameters = [fitting.Parameter("material[silica].A"),
                  fitting.Parameter("material[silica].B")]
    return spec, data, parameters


def table_case(points):
    wl = np.linspace(400.0, 800.0, points)
    n = 1.45 + 0.004 * (wl - 400.0) / 400.0
    table = {"model": "Table", "params": {"n_data": [wl.tolist(), n.tolist()]}}
    candidates = [
        {"model": "Konstant", "params": {"n": 1.46}},
        {"model": "Cauchy", "params": {"A": 1.45, "B": 0.004, "C": 0.0}},
    ]
    return table, candidates, wl, n


def _decode_tournament(out):
    out = json.loads(out)
    entries = []
    for e in out["entries"]:
        r = e["report"]
        rep = None
        if r is not None:
            rep = fitting.FitReport._from_report(r["report"])
            rep._adopt_strategy(r)
        entries.append(fitting.TournamentEntry(
            e["name"], e["rank"], fitting._nan(e["chi2"]), fitting._nan(e["chi2_reduced"]),
            fitting._nan(e["bic"]), fitting._nan(e["rel_uncertainty"]), e["evals"],
            e["time_s"], e["error"], list(r["stages"]) if r else [], rep))
    return entries, list(out["notes"])


def _decode_benchmark(out):
    out = json.loads(out)
    entries = [fitting.BenchmarkEntry(
        e["name"], e["rank"], fitting._nan(e["mean_recovery"]),
        fitting._nan(e["worst_recovery"]), fitting._nan(e["mean_chi2_reduced"]),
        fitting._nan(e["mean_evals"]), e["successes"], e["failures"],
        list(e["runs"])) for e in out["entries"]]
    return fitting.BenchmarkReport(list(out["seeds"]), out["n_free"], entries,
                                   list(out["notes"]))


def _decode_truth(out):
    out = json.loads(out)
    return fitting.Truth(out["seed"], {a: v for a, v in out["values"]},
                         [fitting.Dataset.from_json(d) for d in out["data"]])


def _decode_table_to_model(out):
    out = json.loads(out)
    for c in out:
        if c["report"] is not None:
            c["report"] = fitting.FitReport._from_report(c["report"])
    return out


def _baseline_fit(baseline_problem):
    program, arrays, _ = fitting._program_arrays(baseline_problem)
    return lambda: _fit.fit_program_arrays(program, arrays)


def make_case(door, bands, points):
    """Public call, request encode, native call, reply decode and baseline."""
    if door == "generate":
        strategies = strategy_request()
        cap = _fit.DEFAULT_ORDERING_CAP

        def encode():
            return (fitting._strategies_json(strategies), cap)

        return {
            "call": lambda: fitting.generate(strategies, cap),
            "encode": encode,
            "invoke": lambda args: _fit.generate_json_text(*args),
            "decode": lambda out: (
                out := json.loads(out),
                ([fitting.Strategy.from_json(s) for s in out["strategies"]],
                 list(out["notes"])))[1],
            "baseline": None,
            "baseline_label": None,
        }

    if door in ("tournament", "benchmark", "draw_truth"):
        case = problem(bands, points)
        if door == "tournament":
            strategies = [STRATEGY]
            cap = _fit.DEFAULT_ORDERING_CAP

            def encode():
                return (case.to_json(), fitting._strategies_json(strategies), cap)

            program, arrays, _ = fitting._program_arrays(case, STRATEGY)
            baseline = lambda: _fit.fit_program_arrays(program, arrays)
            return {
                "call": lambda: fitting.tournament(case, strategies, cap),
                "encode": encode,
                "invoke": lambda args: _fit.tournament_json_text(*args),
                "decode": _decode_tournament,
                "baseline": baseline,
                "baseline_label": "fit_program_arrays (one strategy)",
            }
        if door == "benchmark":
            strategies = [STRATEGY]
            cap = _fit.DEFAULT_ORDERING_CAP
            seeds = [1]

            def encode():
                return (case.to_json(), fitting._strategies_json(strategies), seeds, cap)

            return {
                "call": lambda: fitting.benchmark(case, strategies, seeds, cap),
                "encode": encode,
                "invoke": lambda args: _fit.benchmark_json_text(*args),
                "decode": _decode_benchmark,
                "baseline": None,
                "baseline_label": None,
            }
        seed = 1

        def encode():
            return (case.to_json(), seed)

        return {
            "call": lambda: fitting.draw_truth(case, seed),
            "encode": encode,
            "invoke": lambda args: _fit.truth_json_text(*args),
            "decode": _decode_truth,
            "baseline": None,
            "baseline_label": None,
        }

    if door == "to_solver":
        raw0 = solver_record(points)
        convention = "nm_deg"

        def encode():
            raw = dict(raw0)
            raw["abscissa"] = fitting._floats(raw["abscissa"])
            raw["columns"] = [fitting._floats(c) for c in raw["columns"]]
            raw["sigma"] = [fitting._floats(c) for c in raw.get("sigma", [])]
            return (json.dumps(raw), fitting._convention(convention))

        return {
            "call": lambda: fitting.to_solver(raw0, convention),
            "encode": encode,
            "invoke": lambda args: _fit.to_solver_json_text(*args),
            "decode": lambda out: [fitting.Dataset.from_json(d) for d in json.loads(out)],
            "baseline": None,
            "baseline_label": None,
        }

    if door == "from_solver":
        raw = solver_record(points)
        convention = "nm_deg"
        data = fitting.to_solver(raw, convention)

        def encode():
            return ("R", json.dumps([d.to_json() for d in data]),
                    fitting._convention(convention))

        return {
            "call": lambda: fitting.from_solver("R", data, convention),
            "encode": encode,
            "invoke": lambda args: _fit.from_solver_json_text(*args),
            "decode": json.loads,
            "baseline": None,
            "baseline_label": None,
        }

    if door == "fit_dispersion":
        spec, data, parameters = dispersion_case(points)

        def encode():
            params = None if parameters is None else json.dumps([p.to_json() for p in parameters])
            return (json.dumps(dict(spec)), json.dumps([d.to_json() for d in data]),
                    params, json.dumps(dict(LSQ)))

        baseline_problem = fitting.FitProblem(
            model={"materials": [{"name": "silica", **spec}]},
            environments=[], data=[], nk_data=data,
            parameters=parameters, lsq=LSQ)
        return {
            "call": lambda: fitting.fit_dispersion(spec, data, parameters, LSQ),
            "encode": encode,
            "invoke": lambda args: _fit.fit_dispersion_json_text(*args),
            "decode": lambda out: (
                out := json.loads(out),
                (out["spec"], fitting.FitReport.from_json(out)))[1],
            "baseline": _baseline_fit(baseline_problem),
            "baseline_label": "fit_program_arrays (same dispersion fit)",
        }

    if door == "table_to_model":
        table, candidates, wl, n = table_case(points)

        def encode():
            return (json.dumps(dict(table)),
                    json.dumps([dict(c) for c in candidates]),
                    json.dumps(dict(LSQ)))

        baselines = []
        for candidate in candidates:
            params = [fitting.Parameter(f"material[candidate].{key}")
                      for key in candidate["params"]]
            baseline_problem = fitting.FitProblem(
                model={"materials": [{"name": "candidate", **candidate}]},
                environments=[], data=[],
                nk_data=[fitting.NkDataset("table", "candidate", wl,
                                           {"n": (n, 1.0)})],
                parameters=params, lsq=LSQ)
            baselines.append(fitting._program_arrays(baseline_problem)[:2])

        def baseline():
            for program, arrays in baselines:
                _fit.fit_program_arrays(program, arrays)

        return {
            "call": lambda: fitting.table_to_model(table, candidates, LSQ),
            "encode": encode,
            "invoke": lambda args: _fit.table_to_model_json_text(*args),
            "decode": _decode_table_to_model,
            "baseline": baseline,
            "baseline_label": "fit_program_arrays (one fit per candidate, summed)",
        }

    raise KeyError(door)


def sizes_for(door):
    if door in ("tournament", "benchmark", "draw_truth"):
        return [(16, 2001), (1, 2001), (16, 51)]
    return [(None, 2001), (None, 51)]


def measure(case, rounds):
    encoded = case["encode"]()
    reply = case["invoke"](encoded)
    baseline = case["baseline"]
    request_bytes = sum(len(arg.encode("utf-8")) for arg in encoded if isinstance(arg, str))
    reply_bytes = len(reply.encode("utf-8"))

    case["call"]()
    case["encode"]()
    case["invoke"](encoded)
    case["decode"](reply)
    if baseline is not None:
        baseline()

    samples = {"total": [], "python_encode": [], "native_call": [], "python_decode": []}
    if baseline is not None:
        samples["unmarshaled"] = []
    for _ in range(rounds):
        start = perf_counter()
        case["call"]()
        samples["total"].append(perf_counter() - start)

        start = perf_counter()
        case["encode"]()
        samples["python_encode"].append(perf_counter() - start)

        start = perf_counter()
        case["invoke"](encoded)
        samples["native_call"].append(perf_counter() - start)

        start = perf_counter()
        case["decode"](reply)
        samples["python_decode"].append(perf_counter() - start)

        if baseline is not None:
            start = perf_counter()
            baseline()
            samples["unmarshaled"].append(perf_counter() - start)

    medians = {name: median(values) for name, values in samples.items()}
    unmarshaled = medians.get("unmarshaled")
    share = None if unmarshaled is None else medians["native_call"] - unmarshaled
    return {
        "request_bytes": request_bytes,
        "reply_bytes": reply_bytes,
        "samples_s": samples,
        "median_s": medians,
        "unmarshaled_s": unmarshaled,
        "native_json_share_s": share,
        "baseline_label": case["baseline_label"],
    }


DOORS = ["generate", "tournament", "benchmark", "draw_truth", "to_solver",
         "from_solver", "fit_dispersion", "table_to_model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8", newline="\n") as out:
        for door in DOORS:
            for bands, points in sizes_for(door):
                case = make_case(door, bands, points)
                row = {"provenance": provenance, "door": door, "bands": bands,
                       "points": points, **measure(case, args.rounds)}
                out.write(json.dumps(row) + "\n")
                print(door, bands, points, row["median_s"], row["native_json_share_s"])


if __name__ == "__main__":
    main()
