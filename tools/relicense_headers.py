# SPDX-License-Identifier: MPL-2.0
"""Navette 0.12 relicense sweep: `LGPL-3.0-or-later` SPDX tags -> `MPL-2.0`.

The project moved from LGPL-3.0-or-later to MPL-2.0 in 0.12.0. Every live
source file carried the old tag, and two branches that were in flight at the
time (CIE data, performance) still add files with it, so the switch has to be
re-runnable after they merge instead of a one-off edit of ~320 files.

A *live tag* is a line whose content starts with `SPDX-License-Identifier:
LGPL-3.0-or-later`, optionally behind a comment marker (`#`, `//`, `/*`, `*`,
`;`, `--`, `%`, `<!--`). Eight files put the tag inside the module docstring
with no marker at all; those are swept too. Prose that quotes the tag as part
of a record -- `docs/remediation_plan.md` item R6.4 lists it inside a numbered
sentence -- is not a header and is left alone, by the sweep and by `--check`
alike.

Files are reopened with `newline=""`, so every line ending is kept as it is
(this tree mixes LF and CRLF), and with `surrogateescape`, so a byte that is
not valid UTF-8 round-trips to itself instead of being replaced. Binary files
(`.npz`, `.npy`, wheels) are skipped on a NUL byte in the first 8 KiB, so a
golden data file can never be rewritten even if it happens to contain the tag.

Stdlib only. Usage:

    python tools/relicense_headers.py           # rewrite, print changed count
    python tools/relicense_headers.py --check   # exit 1 if a live tag remains
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OLD = "LGPL-3.0-or-later"
NEW = "MPL-2.0"

#: A live tag line: the tag, optionally preceded by a comment marker. The
#: captured group is the prefix so a substitution keeps it (`# ` stays `# `).
_TAG = re.compile(
    r"(?m)^([ \t]*(?:#|//|/\*|\*|;|--|%|<!--)?[ \t]*SPDX-License-Identifier: )"
    + re.escape(OLD)
    + r"(?![-\w.])"
)

#: A NUL byte this early means binary: skip, never rewrite.
_BINARY_PROBE = 8192


def tracked_files() -> list[Path]:
    """Every file git knows about, relative to the repo root."""
    out = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        check=True,
        capture_output=True,
    ).stdout
    return [ROOT / name.decode("utf-8") for name in out.split(b"\0") if name]


def read_text(path: Path) -> str | None:
    """The file's text, or None when it is binary or unreadable."""
    try:
        with path.open("rb") as fh:
            if b"\0" in fh.read(_BINARY_PROBE):
                return None
        with path.open("r", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            return fh.read()
    except OSError:
        return None


def write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        fh.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help=f"do not write; exit 1 if any live {OLD} SPDX tag remains",
    )
    args = parser.parse_args(argv)

    changed: list[str] = []
    remaining: list[str] = []
    files = tracked_files()
    for path in files:
        if not path.is_file():
            continue
        text = read_text(path)
        if text is None:
            continue
        hits = list(_TAG.finditer(text))
        if not hits:
            continue
        rel = path.relative_to(ROOT).as_posix()
        if args.check:
            lines = ", ".join(str(text.count("\n", 0, m.start()) + 1) for m in hits)
            remaining.append(f"{rel} (line {lines})")
            continue
        write_text(path, _TAG.sub(r"\g<1>" + NEW, text))
        changed.append(rel)

    if args.check:
        if remaining:
            print(f"relicense: {len(remaining)} file(s) still carry an {OLD} SPDX tag:")
            for item in remaining:
                print(f"  {item}")
            print(f"Run: python tools/relicense_headers.py  (rewrites {OLD} -> {NEW})")
            return 1
        print(f"relicense: no {OLD} SPDX tag in {len(files)} tracked files")
        return 0

    print(f"relicense: {len(changed)} file(s) rewritten {OLD} -> {NEW}")
    if changed:
        print(f"  (wrote {NEW} tags; re-run --check to confirm nothing is left)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
