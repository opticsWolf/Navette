#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Run the 0.12.1 re-measurement (release 0.13 plan item D1) across three builds.

Each build is a detached checkout in ``D:/navette_rebench_0121/<commit>``
with its own ``.venv`` and a ``maturin develop --release`` extension.  The
current ``validation/benches/synthesis/bench_conditions.py`` drives all
three: it gets ``--snaps-dir D:/navette_rebench_0121 --snaps <commit>`` so its
child processes put ``<commit>/src`` first on ``sys.path`` and import that
build's ``src/navette`` (and its compiled extension) instead of the current
worktree's.

The default case set is all 17 cases of the realistic matrix.  That covers
the extra cells required by HISTORY section 10: ``ext_small`` and ``wl_61``
at 16 and 32 threads (item 3), and the 16-thread ``ang_0`` / ``ang_29``
cases (item 8).  The default thread counts are 1, 16 and 32; rounds default
to 2, and the build order reverses between rounds.

One JSONL file is written per build (``rebench0121__<commit>.jsonl`` by
default).  Use ``--dry-run`` to print the commands and the run estimate
without executing anything.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BENCH = REPO_ROOT / "validation" / "benches" / "synthesis" / "bench_conditions.py"
DEFAULT_REBENCH_DIR = Path("D:/navette_rebench_0121")
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "perf" / "history-data"

# Oldest first.  Rounds alternate this order and its reverse.
BUILDS = ("07ca063", "8ceea66", "eec2453")
DEFAULT_THREADS = ("1", "16", "32")

# The 17 cases of the realistic matrix in bench_conditions.py.
REALISTIC_CASES = (
    "base",
    "wl_61",
    "wl_1001",
    "ang_0",
    "ang_0_30",
    "ang_oblique",
    "ang_29",
    "tgt_unpol",
    "mat_metal",
    "feat_rough4",
    "feat_rough5",
    "feat_interface",
    "feat_inhomogen",
    "films_8",
    "films_48",
    "ext_small",
    "ext_large",
)

# Cells the plan asks this run to settle (HISTORY section 10 items 3 and 8).
REQUIRED_CELLS = (
    ("ext_small", "16"),
    ("ext_small", "32"),
    ("wl_61", "16"),
    ("wl_61", "32"),
    ("ang_0", "16"),
    ("ang_29", "16"),
)


def _python_exe(build_dir: Path) -> Path:
    parts = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return build_dir.joinpath(".venv", *parts)


def _display(cmd: list[str]) -> str:
    if os.name == "nt":
        return subprocess.list2cmdline(cmd)
    return shlex.join(cmd)


def _build_order(round_idx: int) -> list[str]:
    order = list(BUILDS)
    if round_idx % 2 == 1:
        order.reverse()
    return order


def _thread_order(round_idx: int, base: list[str]) -> list[str]:
    order = list(base)
    if round_idx % 2 == 1:
        order.reverse()
    return order


def _command(
    python: Path,
    bench: Path,
    rebench_dir: Path,
    label: str,
    threads: list[str],
    cases: list[str],
    lm_iters: int,
    lm_repeats: int,
    out_path: Path,
    skip_fd: bool,
) -> list[str]:
    cmd = [
        str(python),
        str(bench),
        "--snaps-dir",
        str(rebench_dir),
        "--snaps",
        label,
        "--threads",
        *threads,
        "--cases",
        *cases,
        "--rounds",
        "1",
        "--lm-iters",
        str(lm_iters),
        "--lm-repeats",
        str(lm_repeats),
        "--out",
        str(out_path),
    ]
    if skip_fd:
        cmd.append("--skip-fd")
    return cmd


def _env_for_build(build_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("RAYON_NUM_THREADS", None)
    env.pop("NAVETTE_LM_THREADS", None)
    # The parent bench_conditions process needs this for its own import-time
    # require_release(); its children are re-pointed via --snaps-dir/--snaps.
    env["NAVETTE_TREE"] = str(build_dir)
    env["VIRTUAL_ENV"] = str(build_dir / ".venv")
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebench-dir", type=Path, default=DEFAULT_REBENCH_DIR,
                    help="Directory holding the <commit> build clones")
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH,
                    help="Path to the current bench_conditions.py")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                    help="Directory for the per-build JSONL files")
    ap.add_argument("--log-dir", type=Path, default=None,
                    help="Directory for subprocess logs (default: <rebench-dir>/logs)")
    ap.add_argument("--threads", nargs="+", default=list(DEFAULT_THREADS),
                    help="Thread counts (default: 1 16 32)")
    ap.add_argument("--cases", nargs="+", default=list(REALISTIC_CASES),
                    help="Case names (default: all 17 realistic-matrix cases)")
    ap.add_argument("--rounds", type=int, default=2,
                    help="Number of interleaved rounds (default: 2)")
    ap.add_argument("--lm-iters", type=int, default=3)
    ap.add_argument("--lm-repeats", type=int, default=3)
    ap.add_argument("--skip-fd", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="Mark every record as a smoke test; do not commit the output")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print commands and run estimate, execute nothing")
    args = ap.parse_args()

    args.bench = args.bench.resolve()
    if args.log_dir is None:
        args.log_dir = args.rebench_dir / "logs"

    if args.rounds < 1:
        ap.error("--rounds must be at least 1")
    if not args.smoke and args.rounds < 2:
        ap.error("a full run needs --rounds 2 or more")
    unknown = [c for c in args.cases if c not in REALISTIC_CASES]
    if unknown:
        ap.error(f"unknown case name(s): {', '.join(unknown)}")
    if not args.smoke:
        missing = [
            f"{case} at {thr}T"
            for case, thr in REQUIRED_CELLS
            if case not in args.cases or thr not in args.threads
        ]
        if missing:
            ap.error(
                "full run is missing required HISTORY section 10 cells: "
                + ", ".join(missing)
            )

    builds: dict[str, Path] = {
        label: args.rebench_dir / label for label in BUILDS
    }
    if not args.dry_run:
        if not args.bench.is_file():
            ap.error(f"bench_conditions.py not found: {args.bench}")
        for label, build_dir in builds.items():
            if not build_dir.is_dir():
                ap.error(f"missing build directory: {build_dir}")
            if not _python_exe(build_dir).is_file():
                ap.error(f"missing build venv python: {_python_exe(build_dir)}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        args.log_dir.mkdir(parents=True, exist_ok=True)

    prefix = "rebench0121__smoke__" if args.smoke else "rebench0121__"
    out_files = {label: args.out_dir / f"{prefix}{label}.jsonl" for label in BUILDS}
    temp_dir = args.log_dir / "tmp_out"
    if not args.dry_run:
        for path in out_files.values():
            path.write_text("", encoding="utf-8")

    invocations = args.rounds * len(BUILDS)
    child_runs = invocations * len(args.threads)
    records = child_runs * len(args.cases)

    print(f"bench_conditions: {args.bench}")
    print(f"builds: {', '.join(str(builds[b]) for b in BUILDS)}")
    print(f"threads: {', '.join(args.threads)}; cases: {len(args.cases)}; "
          f"rounds: {args.rounds}; lm-iters={args.lm_iters}, "
          f"lm-repeats={args.lm_repeats}, skip-fd={args.skip_fd}")
    print(f"estimate: {invocations} bench_conditions invocations, "
          f"{child_runs} child runs ({len(BUILDS)} builds x {args.rounds} rounds "
          f"x {len(args.threads)} thread counts), {records} case records "
          f"({len(args.cases)} cases each)")
    if not args.smoke:
        print("required cells: " + ", ".join(f"{c}@{t}T" for c, t in REQUIRED_CELLS))
    if args.smoke:
        print("SMOKE TEST: records are marked smoke=true and output is not for commit")

    for r_idx in range(args.rounds):
        order = _build_order(r_idx)
        threads = _thread_order(r_idx, args.threads)
        for label in order:
            build_dir = builds[label]
            out_path = temp_dir / f"{label}__round{r_idx + 1}.jsonl"
            cmd = _command(
                _python_exe(build_dir),
                args.bench,
                args.rebench_dir,
                label,
                threads,
                args.cases,
                args.lm_iters,
                args.lm_repeats,
                out_path,
                args.skip_fd,
            )
            print(f"\nround {r_idx + 1}/{args.rounds} build order: {', '.join(order)}")
            print(f"  [{label}] {_display(cmd)}")
            if args.dry_run:
                continue

            temp_dir.mkdir(parents=True, exist_ok=True)
            if out_path.exists():
                out_path.unlink()
            log_path = args.log_dir / f"run_{label}_round{r_idx + 1}.log"
            with log_path.open("w", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    cmd,
                    env=_env_for_build(build_dir),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0:
                text = log_path.read_text(encoding="utf-8", errors="replace")
                print(f"FAILED [{label}] round {r_idx + 1} (exit {proc.returncode}); "
                      f"log: {log_path}", file=sys.stderr)
                print(text[-4000:], file=sys.stderr)
                return proc.returncode
            if not out_path.is_file():
                print(f"FAILED [{label}] round {r_idx + 1}: no JSONL written",
                      file=sys.stderr)
                return 1

            rows = []
            with out_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    row["round"] = r_idx + 1
                    row["stage"] = label
                    if args.smoke:
                        row["smoke"] = True
                    rows.append(row)
            expected = len(args.threads) * len(args.cases)
            if len(rows) != expected:
                print(f"FAILED [{label}] round {r_idx + 1}: expected {expected} "
                      f"records, got {len(rows)}", file=sys.stderr)
                return 1
            with out_files[label].open("a", encoding="utf-8") as out_fh:
                for row in rows:
                    print(json.dumps(row), file=out_fh)
            print(f"  [{label}] wrote {len(rows)} records -> {out_files[label]}")

    if args.dry_run:
        return 0

    print("\nwrote:")
    for label in BUILDS:
        n = sum(
            1 for line in out_files[label].read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        print(f"  {out_files[label]} ({n} records)")
    if args.smoke:
        print("SMOKE TEST output: do not commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
