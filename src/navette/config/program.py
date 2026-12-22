# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Program documents: versioned envelopes for full or partial restore.

A *program* file restores a complete setup (materials, groups, named
structures, architect chain) in dependency order; every section is
schema-identical to its standalone document, so partial restore reuses
the same loaders. References are by name (layers → material codes,
blocks → structure labels); missing refs raise, never silently default.

Versioning matches the state discipline: ``schema_version`` is refused
when missing/stale/future. Legacy flat files (``materials:`` /
``layers:`` at top level, no envelope) keep loading.

Multi-load collisions: ``prefix`` prepends to every imported name (material
names/codes, group names, structure/block labels) with all references
rewritten consistently, so two programs coexist in one session.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
from typing import Literal

from .builders import (
    architect_from_config,
    group_from_config,
    layer_from_config,
    material_provider_from_library,
    structure_from_config,
)
from .io import load_json, load_yaml
from .models import (
    BlockConfig,
    GroupConfig,
    LayerConfig,
    MaterialDefinition,
    NamedStructureConfig,
)

PROGRAM_SCHEMA_VERSION = 4
"""The program envelope version this build WRITES (mirrors ``config.rs``).

F2.4 bumped it to 2 for the ``design:`` / ``environments:`` sections. A v1
build handed a v2 program does not refuse them — it drops them and
optimizes a single-environment stack that looks entirely plausible — so the
bump is what makes an old build fail loudly on a new document.

v3 flips the grading sign to the literature's (``+inh_delta`` raises the
index toward the outer surface). A v1/v2 document's ``inh_delta``,
``inh_delta_summand`` and ``inh_delta_error_params`` offsets are negated on
read, so it describes the same films.

v4 adds the ``fit`` section: what to fit against which data
(``navette.fit``). A v3 build refuses it as an unknown section; the bump
makes the refusal say the document is newer than the build.
"""

MIN_READABLE_PROGRAM_SCHEMA_VERSION = 1
"""The oldest program envelope this build READS (mirrors ``config.rs``).

A v1 program carries no environments, so nothing about it is ambiguous to a
v2 reader: it loads unchanged.
"""

KK_TRANSFORM = 2
"""The Kramers-Kronig transform documents are marked with (mirrors ``config.rs``).

Up to 0.12.3 the transform behind :data:`KK_MODELS` was slightly wrong (issue
#8), and parameters fitted with it absorbed the error. A document whose
materials use one of them records ``kk_transform: 2`` at the top level once
its parameters belong to the corrected transform; without it, loading warns.
"""

KK_MODELS: Tuple[str, ...] = ("TaucLorentz", "CodyLorentz", "UBF", "BSplineEps")
"""The models whose ε₁ comes from the Kramers-Kronig transform."""

Kind = Literal["materials", "groups", "structure", "architect", "program"]
KINDS: Tuple[str, ...] = ("materials", "groups", "structure", "architect", "program")


def _gate(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    """Legacy shim: gating lives natively (see ``load_document``)."""
    return raw


def _uses_kk(value: Any) -> bool:
    if isinstance(value, Mapping):
        return value.get("model") in KK_MODELS or any(_uses_kk(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        # Constituents are mappings; a list of numbers is a table.
        return any(_uses_kk(v) for v in value if isinstance(v, (Mapping, list, tuple)))
    return False


def kk_materials(materials: Any) -> List[str]:
    """Names of the ``materials`` section's entries that use one of
    :data:`KK_MODELS`, alone or as a constituent."""
    if not isinstance(materials, (list, tuple)):
        return []
    return [str(m.get("code") or m.get("name")) for m in materials
            if isinstance(m, Mapping) and _uses_kk(m)]


def warn_kk_unmarked(names: List[str], where: str, stacklevel: int = 2) -> None:
    """Warn that ``names`` may hold parameters of the old transform."""
    # TODO(0.15.0): the converter goes; point to navette 0.14 instead (item D6
    # in docs/plans/release_0_13_plan.md).
    warnings.warn(
        f"{where}: {', '.join(names)}: Kramers-Kronig models without the "
        f"'kk_transform' mark. navette 0.13 corrected their transform, so parameters "
        f"fitted with 0.12.3 or earlier now give a different n. Convert the document "
        f"with navette.fit.convert_kk_document (mode 'keep' if they come from the "
        f"literature or other software), or add \"kk_transform\": {KK_TRANSFORM} at its "
        f"top level if they are right as they are.",
        UserWarning, stacklevel=stacklevel + 1)


def load_document(
    path: Union[str, Path], fmt: Optional[str] = None
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Read + validate a program/section file.

    Returns ``(kind, name, payload)`` where payload is the section content:
    for ``kind == "program"`` the ``sections`` mapping, otherwise the
    document minus envelope keys. Legacy flat files map to
    ``("materials" | "structure", None, raw)``.

    Warns when materials use a Kramers-Kronig model and the document does not
    say that their parameters belong to the corrected transform
    (:data:`KK_TRANSFORM`).
    """
    kind, name, payload, unmarked = _open_document(path, fmt)
    if unmarked:
        warn_kk_unmarked(unmarked, str(path))
    return kind, name, payload


def _open_document(
    path: Union[str, Path], fmt: Optional[str] = None
) -> Tuple[str, Optional[str], Any, List[str]]:
    """:func:`load_document` without the warning, and the materials it is about."""
    # Thin over the native gate: parse the file to a document, gate +
    # classify in Rust (version, kind, unknown keys, legacy-flat).
    import json as _json
    from navette._structure import gate_document as _gate_doc
    path = Path(path)
    if fmt is None:
        fmt = "json" if path.suffix.lower() == ".json" else "yaml"
    text = path.read_text(encoding="utf-8") if fmt == "json" else _json.dumps(load_yaml(path))
    kind, name, payload_text = _gate_doc(text)
    payload = _json.loads(payload_text)
    unmarked: List[str] = []
    if kind in ("materials", "program") and "kk_transform" not in _json.loads(text):
        unmarked = kk_materials(payload if kind == "materials" else payload.get("materials"))
    if kind in ("materials", "groups"):
        return kind, name, list(payload), unmarked
    return kind, name, dict(payload), unmarked


def _px(value: str, prefix: Optional[str]) -> str:
    return f"{prefix}{value}" if prefix else value


# -- section loaders (each usable standalone or nested) ---------------------

def load_materials(
    items: List[Mapping[str, Any]],
    wavelength: np.ndarray,
    prefix: Optional[str] = None,
) -> Any:
    """MaterialObjectProvider from a ``materials`` section (prefix-aware)."""
    defs = [MaterialDefinition.model_validate(m) for m in items]
    if prefix:
        defs = [d.model_copy(update={"name": _px(d.name, prefix),
                                     "code": _px(d.code or d.name, prefix)})
                for d in defs]
    return material_provider_from_library(defs, wavelength)


def load_groups(
    items: List[Mapping[str, Any]], prefix: Optional[str] = None
) -> Dict[str, Any]:
    """``{name: Group}`` from a ``groups`` section (prefix-aware)."""
    out = {}
    for raw in items:
        cfg = GroupConfig.model_validate(raw)
        if prefix:
            cfg = cfg.model_copy(update={"name": _px(cfg.name, prefix)})
        out[cfg.name] = group_from_config(cfg)
    return out


def load_structure(
    payload: Mapping[str, Any],
    materials: Any,
    library_groups: Optional[Mapping[str, Any]] = None,
    prefix: Optional[str] = None,
) -> Any:
    """Navette_Structure from a ``structure`` section (prefix-aware).

    Per-structure ``groups`` merge over ``library_groups`` (own wins).
    """
    if materials is None:
        raise KeyError("structure section needs materials: no provider given.")
    layers = [LayerConfig.model_validate(item) for item in payload["layers"]]
    own = [GroupConfig.model_validate(item) for item in payload.get("groups", [])]
    if prefix:
        layers = [item.model_copy(update={"material_code": _px(item.material_code, prefix)})
                  for item in layers]
        own = [item.model_copy(update={"name": _px(item.name, prefix)}) for item in own]
    merged: Dict[str, Any] = dict(library_groups or {})
    merged.update({c.name: group_from_config(c) for c in own})
    # Build directly (names already final — structure_from_config would
    # re-derive them from configs, so assemble here instead).
    from navette.structure import Navette_Structure
    from .builders import layer_from_config as _layer
    built = [_layer(c, materials) for c in layers]
    return Navette_Structure(layer_list=built, group_dict=merged, materials=materials)


def load_named_structures(
    items: List[Mapping[str, Any]],
    materials: Any,
    library_groups: Optional[Mapping[str, Any]] = None,
    prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """``{label: Navette_Structure}`` (duplicate labels raise)."""
    out: Dict[str, Any] = {}
    for raw in items:
        cfg = NamedStructureConfig.model_validate(raw)
        label = _px(cfg.label, prefix)
        if label in out:
            raise ValueError(f"duplicate structure label '{label}'.")
        out[label] = load_structure(
            {"layers": [item.model_dump() for item in cfg.layers],
             "groups": [item.model_dump() for item in cfg.groups]},
            materials, library_groups, prefix,
        )
    return out


def load_architect(
    payload: Mapping[str, Any],
    structures: Mapping[str, Any],
    materials: Any = None,
    prefix: Optional[str] = None,
) -> Any:
    """Navette_Architect: blocks reference ``structures`` by label."""
    blocks = [BlockConfig.model_validate(b) for b in payload["blocks"]]
    if prefix:
        blocks = [b.model_copy(update={"structure": _px(b.structure, prefix),
                                       "label": _px(b.label, prefix) if b.label else b.label})
                  for b in blocks]
    return architect_from_config(structures, blocks, materials)


# -- full program ------------------------------------------------------------

@dataclass
class LoadedProgram:
    """Everything a program file restores (absent sections stay empty)."""

    name: Optional[str] = None
    materials: Any = None
    groups: Dict[str, Any] = field(default_factory=dict)
    structures: Dict[str, Any] = field(default_factory=dict)
    architect: Any = None
    #: F2.4: ``{segment_name: segment}``, shape-checked by the loader and
    #: otherwise carried verbatim. These are request DATA, not objects:
    #: what turns them into a stack is ``run_needle(design=..., ...)``,
    #: which is the same compiler the ``design=`` keyword reaches.
    design: Dict[str, Any] = field(default_factory=dict)
    #: F2.4: the environment roster, in evaluation order. Empty is the
    #: flat case and is what every pre-F2.4 program document is.
    environments: list = field(default_factory=list)
    #: v4: the ``fit`` section (``navette.fit``), request data carried
    #: verbatim; ``None`` when the program has none.
    fit: Optional[Dict[str, Any]] = None
    #: ``{material code: (min_nm, max_nm)}`` from the ``materials``
    #: section's ``thickness_bounds``. ``design_from_program`` hands them
    #: on, so a design run from this document keeps the intervals.
    material_bounds: Dict[str, Any] = field(default_factory=dict)


def _section_bounds(items, prefix: Optional[str]) -> Dict[str, Any]:
    """``{code: (min_nm, max_nm)}`` for the bounded entries of a materials
    section, keyed as the provider keys them (the prefixed code)."""
    out = {}
    for m in items or ():
        b = m.get("thickness_bounds")
        if b is None:
            continue
        code = _px(m.get("code") or m["name"], prefix)
        out[code] = (float(b["min_nm"]), float(b["max_nm"]))
    return out


def load_program(
    path: Union[str, Path],
    wavelength: np.ndarray,
    *,
    fmt: Optional[str] = None,
    prefix: Optional[str] = None,
    context: Optional[Mapping[str, Any]] = None,
) -> LoadedProgram:
    """Restore a full program (or a standalone section) from file.

    Sections load in dependency order (materials → groups → structures →
    architect). File sections win; ``context`` (materials/groups/
    structures/architect) fills ABSENT sections only. A standalone
    section document loads just that part (same code path).
    """
    kind, name, payload, unmarked = _open_document(path, fmt)
    if unmarked:
        warn_kk_unmarked(unmarked, str(path))
    context = context or {}
    if not context:
        # Whole-document native path: assemble in Rust, adopt here.
        # (Context merges stay section-wise below — live-object dict ops.)
        return _load_program_native(wavelength, prefix, kind, name, payload)
    prog = LoadedProgram(name=name)

    sections = payload if kind == "program" else {kind: payload}

    if "materials" in sections:
        prog.materials = load_materials(sections["materials"], wavelength, prefix)
        prog.material_bounds = _section_bounds(sections["materials"], prefix)
    elif "materials" in context:
        prog.materials = context["materials"]

    if "groups" in sections:
        prog.groups = load_groups(sections["groups"], prefix)
    elif "groups" in context:
        prog.groups = dict(context["groups"])

    # Program sections use the plural list form; the singular "structure"
    # kind exists only for standalone documents (loaded below as one entry).
    if kind == "structure":
        label = payload.get("label", "stack")
        prog.structures[_px(label, prefix)] = load_structure(
            payload, prog.materials, prog.groups, prefix)
    elif "structures" in sections:
        prog.structures = load_named_structures(sections["structures"],
                                                prog.materials, prog.groups, prefix)
    elif "structures" in context:
        prog.structures = dict(context["structures"])

    if kind == "architect":
        # Standalone architect documents carry their structures inline.
        if "structures" not in payload:
            raise ValueError("standalone architect document needs 'structures' + 'blocks'.")
        prog.structures = load_named_structures(payload["structures"],
                                                 prog.materials, prog.groups, prefix)
        sections = {"architect": {"blocks": payload["blocks"]}}

    arch_payload = sections.get("architect")
    if arch_payload is not None:
        prog.architect = load_architect(arch_payload, prog.structures,
                                        prog.materials, prefix)
    elif "architect" in context:
        prog.architect = context["architect"]
    # F2.4: request data, carried verbatim. There is nothing to merge from
    # `context` -- a design segment is not a live object anyone could hand
    # in -- and nothing to prefix either: segment names are internal to the
    # request and never collide across programs the way material codes do.
    # The deep shape check belongs to the compiler that consumes them
    # (`run_needle(design=..., environments=...)`); the one invariant
    # repeated here is the one that makes the section unreachable rather
    # than merely wrong.
    if sections.get("design"):
        prog.design = dict(sections["design"])
    if sections.get("environments"):
        prog.environments = list(sections["environments"])
    if sections.get("fit") is not None:
        prog.fit = dict(sections["fit"])
    if prog.design and not prog.environments:
        raise ValueError(
            "program section 'design' is defined but 'environments' is not - "
            "a design segment is only reachable through an environment that "
            "references it.")
    return prog


def _load_program_native(wavelength, prefix, kind, name, payload):
    """Whole-document path: single native assembly, adopted here."""
    import json as _json
    from navette._structure import load_program as _native_load
    from navette.structure import Navette_Architect, Navette_Structure
    from navette.structure.materials import MaterialObjectProvider
    wl = np.ascontiguousarray(np.asarray(wavelength, dtype=np.float64))
    # F2.4: the envelope is rebuilt here to hand the native loader one
    # document, and it used to write a literal 1. That literal was the same
    # trap `config.rs`'s gate had -- a bump would have made this path
    # re-stamp every document as v1 and the range gate would have accepted
    # it, so a v2 program's sections would have been read under a v1 label.
    # The constant is the only version this build writes.
    _v = PROGRAM_SCHEMA_VERSION
    if kind == "program":
        doc = {"schema_version": _v, "kind": "program",
               "name": name, "sections": payload}
    elif kind in ("materials", "groups"):
        doc = {"schema_version": _v, "kind": kind, kind: payload}
    else:
        doc = {"schema_version": _v, "kind": kind, **payload}
    parts = _native_load(_json.dumps(doc), wl, prefix)
    prog = LoadedProgram(name=parts["name"])
    raw_sections = payload if kind == "program" else {kind: payload}
    if parts["materials"] is not None:
        items = {}
        for m in raw_sections.get("materials", []):
            d = dict(m)
            d["name"] = _px(d["name"], prefix)
            d["code"] = _px(d.get("code") or d["name"], prefix)
            items[d["code"]] = d
        mats = MaterialObjectProvider.__new__(MaterialObjectProvider)
        mats._dict = dict(items)
        mats._wavelength = wl
        mats._native = parts["materials"]
        mats._memo = {}
        prog.materials = mats
        prog.material_bounds = _section_bounds(raw_sections.get("materials"), prefix)
    prog.groups = dict(parts["groups"])
    for label, st in parts["structures"].items():
        prog.structures[label] = Navette_Structure._from_native(st, prog.materials)
    if parts["architect"] is not None:
        prog.architect = Navette_Architect._from_native(
            parts["architect"], prog.materials, list(prog.structures.values()))
    # F2.4: the two request sections come back as JSON text (the native
    # side validated their SHAPE; their MEANING is checked by the compiler
    # that consumes them, which is the same one `run_needle(design=...)`
    # reaches). Absent stays empty, so a pre-F2.4 program restores to the
    # same object it always did.
    if parts.get("design") is not None:
        prog.design = _json.loads(parts["design"])
    if parts.get("environments") is not None:
        prog.environments = _json.loads(parts["environments"])
    if parts.get("fit") is not None:
        prog.fit = _json.loads(parts["fit"])
    return prog
