# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""``navette.data`` — bundled reference spectra (CIE illuminants, CMFs, …)."""

from __future__ import annotations

import numpy as np

__all__ = ["cie_names", "load_cie_table"]


def __getattr__(name: str):
  if name == "data_path":
    # A from-import replaces AttributeError with a generic import error.
    raise ImportError(
        "navette.data.data_path was removed. Use navette.data.load_cie_table(*parts).")
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cie_names() -> list[str]:
  """Return the sorted, slash-separated keys of the embedded CIE tables."""
  from navette._color import cie_table_names
  return cie_table_names()


def load_cie_table(*parts: str) -> dict[str, np.ndarray]:
  """Load an embedded CIE table as a dict of named float64 arrays.

  Pass a key from ``cie_names()`` or its separate path components.
  The original leading ``"CIE"`` component is also accepted.
  """
  from navette._color import cie_table_text, parse_cie_tables
  key = "/".join(parts).removeprefix("CIE/")
  text = cie_table_text(key)
  if text is None:
    raise FileNotFoundError(f"Unknown CIE table {key!r}. Use navette.data.cie_names() to list keys.")
  try:
    return dict(parse_cie_tables(text))
  except ValueError as exc:
    raise ValueError(f"{key}: {exc}") from exc
