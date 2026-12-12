# -*- coding: utf-8 -*-
# SPDX-License-Identifier: LGPL-3.0-or-later
"""navette.synthesis.pipeline — needle synthesis driver.

Thin wrapper over the native pipeline (``navette._smatrix``): target
definition stays on the spectralweave surface — pass a
:class:`~navette.spectralweave.target.TargetCollection` (or a ready-made
``MeritSpec``) and a layer list; this module evaluates materials onto the
simulation grid, builds the native ``DesignStack`` + ``NeedlePipeline``,
and runs the macro-loop. All target options (kind/band/phase/weight/
count/integral, PD labels) flow through ``build_merit_spec`` untouched.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from navette._smatrix import (
    DesignStack as _NativeDesignStack,
    LayerSpec as _NativeLayerSpec,
    LmConfig as _NativeLmConfig,
    NeedleCycleConfig as _NativeNeedleCycleConfig,
    NeedlePipeline as _NativePipeline,
    PipelineConfig as _NativePipelineConfig,
    SmatrixContext as _NativeContext,
)
from navette.materials import MaterialSpec, evaluate
from navette.spectralweave.target import TargetCollection
from navette.synthesis import build_merit_spec as _build_merit_spec

__all__ = [
    "LayerSpec",
    "DesignStack",
    "SmatrixContext",
    "LmConfig",
    "PipelineConfig",
    "NeedleCycleConfig",
    "NeedlePipeline",
    "layer_from_material",
    "stack_from_layers",
    "run_needle",
    "design_from_program",
]

# Re-export native classes under friendly names.
LayerSpec = _NativeLayerSpec
DesignStack = _NativeDesignStack
SmatrixContext = _NativeContext
LmConfig = _NativeLmConfig
PipelineConfig = _NativePipelineConfig
NeedleCycleConfig = _NativeNeedleCycleConfig
NeedlePipeline = _NativePipeline


def _eval_nk(material: Any, wavelengths: np.ndarray) -> np.ndarray:
    """MaterialSpec (or mapping) → complex nk on ``wavelengths``."""
    if isinstance(material, MaterialSpec):
        return np.ascontiguousarray(evaluate(material, wavelengths))
    if isinstance(material, Mapping):
        return np.ascontiguousarray(
            evaluate(MaterialSpec(model=material["model"],
                                  params=dict(material.get("params", {}))),
                     wavelengths)
        )
    arr = np.ascontiguousarray(np.asarray(material, dtype=np.complex128))
    if arr.shape != wavelengths.shape:
        raise ValueError(
            f"nk array shape {arr.shape} != wavelengths shape {wavelengths.shape}."
        )
    return arr


def layer_from_material(material: Any, thickness: float, wavelengths,
                        name: str = "", **flags) -> Any:
    """One native ``LayerSpec`` from a spec/mapping/nk array + thickness.

    ``flags``: coherent, rough_type, rough_val, optimize, needle.
    """
    wl = np.ascontiguousarray(np.asarray(wavelengths, dtype=np.float64))
    return LayerSpec(str(name), _eval_nk(material, wl), float(thickness), **flags)


_LAYER_KEYS = ("roughness", "rough_type", "interface", "interface_thickness")
_FILM_DEFAULTS = dict(coherent=True, optimize=True, needle=True,
                      roughness=0.0, rough_type=0, inhomogen=False,
                      inh_delta=0.1, interface=False,
                      interface_thickness=0.0,
                      gradient=None, interlayer=None)

_EMA_RULE_NAMES = ("Bruggeman", "MaxwellGarnett", "Looyenga",
                   "Lichtenecker", "MoriTanaka", "PowerLaw")


def _norm_gradient(g, film_name, wl, film_nk):
    """Shape one film's ``gradient`` flag into the native dict (F1.1/A5).

    The design path has no materials library - every nk is film-supplied
    - so the inclusion spectrum is evaluated HERE and rides the film
    dict (``nk_b``), registered under a provider key of its own
    (``<film>~b``, overridable via ``b_name``). ``material_a`` defaults
    to the film's own name: its registered nk IS the host spectrum.
    ``ema`` is a rule name (defaults per variant) or a one-key
    ``{name: params}`` map. The profile mode needs exactly one slope
    spelling (A9.2): ``f_end`` (FixedSpan - the F1.1 mode) or ``rate``
    (RateCapped - F1.2: ``f(z) = f_start + rate*z/ref_thickness``
    clamped to ``[f_min, f_max]``; supplying both is refused).
    """
    if not isinstance(g, Mapping):
        raise TypeError(f"film {film_name!r}: gradient must be a mapping.")
    g = dict(g)
    if "material_b" not in g:
        raise ValueError(f"film {film_name!r}: gradient requires 'material_b'.")
    mb = g["material_b"]
    if isinstance(mb, str):
        raise ValueError(
            f"film {film_name!r}: gradient material_b must be a material "
            "(spec/mapping/nk array) - the design path has no materials "
            "library to resolve a bare name; the host is the film itself "
            "(material_a defaults to the film's own name)."
        )
    ema = _norm_ema(g.get("ema", "Bruggeman"), film_name)
    nk_b = _eval_nk(mb, wl)
    if np.array_equal(nk_b, film_nk):
        raise ValueError(
            f"film {film_name!r}: gradient materials are identical "
            "(the film's own nk IS material_b's) - a gradient of a material "
            "with itself is a spec bug; single-material drift is inhomogen."
        )
    mode = _norm_mode(g, film_name, "gradient", required=True)
    g["ema"] = ema
    g["mode"] = mode
    g["material_a"] = g.get("material_a", film_name)
    g["material_b"] = g.get("b_name", f"{film_name}~b")
    g["nk_b"] = [(float(z.real), float(z.imag)) for z in nk_b]
    return g


def _norm_interlayer(v, film_name):
    """Shape one film's ``interlayer`` flag into the native dict.

    ``True`` is the default profile: a linear FixedSpan from the film above
    (``f = 0``) to the film below (``f = 1``), Bruggeman. A mapping takes
    the gradient vocabulary without the materials (they are the
    neighbours): ``ema``, ``f_start``/``f_end`` or ``rate`` (with
    ``ref_thickness``, ``f_min``, ``f_max``), ``sublayers``.
    """
    if v is True:
        v = {}
    if not isinstance(v, Mapping):
        raise TypeError(
            f"film {film_name!r}: interlayer must be True or a mapping of its profile."
        )
    g = dict(v)
    for key in ("material_a", "material_b", "b_name"):
        if key in g:
            raise ValueError(
                f"film {film_name!r}: an interlayer takes its materials from its "
                f"neighbours; drop {key!r}."
            )
    unknown = set(g) - {"ema", "f_start", "f_end", "rate", "ref_thickness",
                        "f_min", "f_max", "sublayers"}
    if unknown:
        raise ValueError(f"film {film_name!r}: unknown interlayer keys {sorted(unknown)}.")
    mode = _norm_mode(g, film_name, "interlayer", required=False)
    return {"ema": _norm_ema(g.get("ema", "Bruggeman"), film_name),
            "mode": mode, "sublayers": g.get("sublayers")}


def _norm_ema(ema, film_name):
    """A mixing rule: a rule name, or a one-key ``{name: params}`` map."""
    if isinstance(ema, str):
        if ema not in _EMA_RULE_NAMES:
            raise ValueError(
                f"film {film_name!r}: unknown mixing rule {ema!r} "
                f"(one of {', '.join(_EMA_RULE_NAMES)})."
            )
    elif isinstance(ema, Mapping):
        if len(ema) != 1:
            raise ValueError(
                f"film {film_name!r}: ema map must have exactly one key "
                "(the rule name)."
            )
        ((name, params),) = ema.items()
        if name not in _EMA_RULE_NAMES:
            raise ValueError(
                f"film {film_name!r}: unknown mixing rule {name!r} "
                f"(one of {', '.join(_EMA_RULE_NAMES)})."
            )
        if params is not None and not isinstance(params, Mapping):
            raise ValueError(f"film {film_name!r}: ema params must be a mapping.")
    else:
        raise TypeError(f"film {film_name!r}: ema must be a name or a one-key mapping.")
    return ema


def _norm_mode(g, film_name, what, required):
    """The profile mode of a gradient-like flag (``what`` names it).

    F1.2: exactly one slope spelling (A9.2: two slope-like keys are
    refused, no silent precedence). Without either, ``required`` refuses;
    otherwise the default is the full FixedSpan ``0 -> 1``.
    """
    has_rate = "rate" in g
    has_f_end = "f_end" in g
    if has_rate and has_f_end:
        raise ValueError(
            f"film {film_name!r}: {what}: 'rate' and 'f_end' are the same "
            "slope - give one."
        )
    if has_rate:
        mode = {"RateCapped": {
            "f_start": g.get("f_start", 0.0),
            "rate": g["rate"],
            "ref_thickness": g.get("ref_thickness", 100.0),
            "f_min": g.get("f_min", 0.0),
            "f_max": g.get("f_max", 1.0),
        }}
        for key in ("rate", "ref_thickness", "f_min", "f_max", "f_start"):
            if key in mode["RateCapped"] and not isinstance(mode["RateCapped"][key], (int, float)):
                raise TypeError(f"film {film_name!r}: {what} {key} must be a number.")
    elif has_f_end:
        mode = {"FixedSpan": {"f_start": g.get("f_start", 0.0), "f_end": g["f_end"]}}
    elif required:
        raise ValueError(
            f"film {film_name!r}: {what} requires 'f_end' (FixedSpan) or "
            "'rate' (RateCapped)."
        )
    else:
        mode = {"FixedSpan": {"f_start": g.get("f_start", 0.0), "f_end": 1.0}}
    return mode


def _film_dicts(layers, names, wl, film_flags=None, per_film_flags=None):
    """Shape ``[(material, d)]`` films into native ``ArrayFilm`` dicts.

    Merge order per film: defaults < global ``film_flags`` < per-film
    override (``rough_val`` aliases ``roughness``); materials evaluate
    to nk on ``wl``. Shared by ``stack_from_layers`` and ``run_needle``.

    F1.1: the ``gradient`` flag carries a mixture gradient. Its
    ``material_b`` is an evaluable material (evaluated HERE - the design
    path has no materials library, so the inclusion spectrum rides the
    film dict as ``nk_b``, registered under a ``<film>~b`` provider
    key); ``material_a`` defaults to the film's own name, whose
    registered nk IS the host spectrum. Background-pinned gradient
    films (``optimize=False, needle=False``) expand WITH the profile
    (inclusive endpoint sampling: the first sublayer IS ``f_start``,
    the last IS ``f_end``); any other gradient film homogenizes to the
    EMA at ``f_mid`` with a warning (R4 - a gradient film has no base
    index to flip to).

    The ``interlayer`` flag (per film only) makes a film a gradient
    interlayer: give ``None`` as its material and ``True`` or a profile
    mapping (``ema``, ``f_start``/``f_end`` or ``rate``, ``sublayers``)
    as the flag. Its gradient runs from the film above to the film below,
    and its thickness is taken from both in proportion to theirs when the
    stack is built, never more than the two hold together (it is cut down
    to that). It never hosts a needle.
    """
    flags = dict(film_flags or {})
    if "interlayer" in flags:
        raise TypeError(
            "interlayer is a per-film flag (per_film_flags); it cannot apply to every film."
        )
    if "rough_val" in flags:
        flags["roughness"] = flags.pop("rough_val")
    unknown = set(flags) - set(_FILM_DEFAULTS)
    if unknown:
        raise TypeError(f"unknown film flags {sorted(unknown)}.")
    overrides = per_film_flags or {}
    out = []
    for (mat, d), nm in zip(layers, names):
        fd = dict(_FILM_DEFAULTS)
        fd.update(flags)
        local = dict(overrides.get(nm, {}))
        if "rough_val" in local:
            local["roughness"] = local.pop("rough_val")
        unknown = set(local) - set(_FILM_DEFAULTS)
        if unknown:
            raise TypeError(f"film {nm!r}: unknown flags {sorted(unknown)}.")
        fd.update(local)
        interlayer = fd["interlayer"]
        if interlayer is not None and interlayer is not False:
            # A gradient interlayer names no material: its entry's material
            # is None (anything else is refused, so a real material is never
            # silently dropped), and its profile runs between its neighbours.
            if mat is not None:
                raise ValueError(
                    f"film {nm!r}: an interlayer takes its materials from its "
                    "neighbours; give None as its material."
                )
            row = {
                "name": str(nm), "nk": np.zeros(0, dtype=np.complex128),
                "d_nm": float(d),
                "coherent": bool(fd["coherent"]),
                "roughness": float(fd["roughness"]),
                "rough_type": int(fd["rough_type"]),
                "inhomogen": bool(fd["inhomogen"]),
                "inh_delta": float(fd["inh_delta"]),
                "interface": bool(fd["interface"]),
                "interface_thickness": float(fd["interface_thickness"]),
                "optimize": bool(fd["optimize"]),
                "needle": False,
                "interlayer": _norm_interlayer(interlayer, str(nm)),
            }
            out.append(row)
            continue
        row_nk = _eval_nk(mat, wl)
        row = {
            "name": str(nm), "nk": row_nk, "d_nm": float(d),
            "coherent": bool(fd["coherent"]),
            "roughness": float(fd["roughness"]),
            "rough_type": int(fd["rough_type"]),
            "inhomogen": bool(fd["inhomogen"]),
            "inh_delta": float(fd["inh_delta"]),
            "interface": bool(fd["interface"]),
            "interface_thickness": float(fd["interface_thickness"]),
            "optimize": bool(fd["optimize"]),
            "needle": bool(fd["needle"]),
        }
        if fd["gradient"] is not None:
            row["gradient"] = _norm_gradient(fd["gradient"], str(nm), wl, row_nk)
        out.append(row)
    return out


def _bounds_of(material):
    """A mapping material's ``thickness_bounds`` as ``(min_nm, max_nm)``.

    Spelled as in a materials document (``{"min_nm": .., "max_nm": ..}``)
    or as a pair. Anything that is not a mapping, or has no interval, has
    none (``None``).
    """
    if not isinstance(material, Mapping):
        return None
    raw = material.get("thickness_bounds")
    if raw is None:
        return None
    return _bounds_pair(raw, "thickness_bounds")


def _bounds_pair(raw, where: str):
    """``{"min_nm", "max_nm"}`` or ``(min_nm, max_nm)`` -> a float pair."""
    if isinstance(raw, Mapping):
        unknown = set(raw) - {"min_nm", "max_nm"}
        if unknown or not {"min_nm", "max_nm"} <= set(raw):
            raise ValueError(
                f"{where}: an interval is {{'min_nm': .., 'max_nm': ..}} or "
                f"(min_nm, max_nm) - got keys {sorted(raw)}."
            )
        return float(raw["min_nm"]), float(raw["max_nm"])
    pair = tuple(raw)
    if len(pair) != 2:
        raise ValueError(
            f"{where}: an interval is (min_nm, max_nm) - got {len(pair)} values."
        )
    return float(pair[0]), float(pair[1])


def _merge_bounds(into: Dict[str, Any], label: str, pair, where: str) -> None:
    """Add one interval; the same label given two different ones refuses."""
    old = into.setdefault(label, pair)
    if old != pair:
        raise ValueError(
            f"{where}: {label!r} is given two different intervals, "
            f"{old} and {pair}."
        )


def _half_nk(value, wl):
    """Half-space nk: constant indices broadcast (mirrors old ``fixed``)."""
    if isinstance(value, (int, float, complex)):
        return np.full(wl.shape, complex(value), dtype=np.complex128)
    return _eval_nk(value, wl)


def _group_map(groups):
    """Bound groups pass through; param dicts construct natively."""
    from navette._structure import Group as _RsGroup
    return {str(name): (g if isinstance(g, _RsGroup) else _RsGroup(str(name), **dict(g)))
            for name, g in (groups or {}).items()}


def _pool(materials, wl):
    """``materials`` -> ``[(label, nk)]`` for the core, or ``None``.

    ``None`` leaves the pool to the core: one entry per material (film
    name) among the layers. A mapping is ``{label: material}``; the label names
    the needles (``"<label>#<n>"``). An empty mapping inserts nothing.
    """
    if materials is None:
        return None
    if not isinstance(materials, Mapping):
        raise TypeError(
            "materials must be a mapping {label: material}, or None for the "
            f"layers' own materials - got {type(materials).__name__}."
        )
    return [(str(k), _eval_nk(v, wl)) for k, v in materials.items()]


def stack_from_layers(layers: Sequence[Tuple[Any, float]],
                      wavelengths, materials: Optional[Mapping[Any, Any]] = None,
                      ambient: Tuple[Any, str] = (1.0, "air"),
                      substrate: Tuple[Any, str] = (1.52, "sub"),
                      names: Optional[Sequence[str]] = None,
                      film_flags: Optional[Dict[str, Any]] = None,
                      groups: Optional[Mapping[str, Any]] = None,
                      per_film_flags: Optional[Mapping[str, Dict[str, Any]]] = None,
                      ) -> Tuple[Any, Dict[str, Any]]:
    """Native ``(DesignStack, pool)`` from ``[(material, d_nm)]`` films.

    Materials are ``MaterialSpec`` / mappings / nk arrays / constants
    (plain names are not resolvable here — pass specs). ``names`` gives
    the film material names (default ``film0…``); ``materials`` is the
    needle material pool ``{label: material}`` (``None``: the films' own
    materials), returned as a list of ``LayerSpec``. ``ambient``/``substrate`` are
    ``(material, name)``; always fixed, non-hosts. ``film_flags`` are
    per-film ``LayerSpec`` defaults (``optimize``/``needle``/…, and the
    F1.1 ``gradient`` mixture profile - see ``_film_dicts``).
    ``groups`` maps material name → bound ``Group`` (or param dict):
    thickness/nk scaling, roughness and interface policy expand here —
    the silent-drop limitation is gone. Graded films take one of two
    paths, implied by their flags (no separate declaration): a graded
    film with ``optimize=False`` *and* ``needle=False`` expands WITH
    the profile as pinned background (silent; excluded from needle
    candidacy and thickness optimization; merge/cleanup preserve the
    span). Any other graded film homogenizes with a warning (base
    index — pin it to keep the profile). ``per_film_flags`` overrides
    ``film_flags`` per film name (e.g. grade only the substrate).
    Span-aware graded optimization is future work (D2).
    """
    # Thin over native assemble_design: shaping here, expansion in Rust.
    from navette._smatrix import assemble_design as _assemble
    wl = np.ascontiguousarray(np.asarray(wavelengths, dtype=np.float64))
    names = list(names) if names is not None else [f"film{i}" for i in range(len(layers))]
    if len(names) != len(layers):
        raise ValueError("names length must match layers length.")
    films = _film_dicts(layers, names, wl, film_flags, per_film_flags)
    return _assemble(
        _half_nk(ambient[0], wl), str(ambient[1] if len(ambient) > 1 else "air"),
        _half_nk(substrate[0], wl), str(substrate[1] if len(substrate) > 1 else "sub"),
        films, _group_map(groups), _pool(materials, wl), wl)



# --- F2.4: the multi-environment request -----------------------------------

_ROW_KEYS = ("coherent", "roughness_nm", "rough_type", "inhomogen", "inh_delta",
             "interface", "interface_thickness_nm", "layer_type", "gradient",
             "optimize", "needle")


def _tab(code: str, material: Any, wl: np.ndarray) -> Dict[str, Any]:
    """One library entry: the material, evaluated onto the run's own grid.

    The design path has no materials library of its own — every nk is
    caller-supplied — so a material arrives here as a spec, a mapping, an
    nk array or a constant, and leaves as a `TableMaterial` on exactly the
    wavelengths the run uses. No resampling happens later because there is
    nothing left to resample onto.
    """
    # `_half_nk`, not `_eval_nk`: a constant index is a legal material on
    # this surface (and on the flat one), and broadcasting it here is what
    # makes `(1.52, "sub")` mean the same thing in both.
    nk = _half_nk(material, wl)
    wls = [float(x) for x in wl]
    tab = {
        "name": code, "code": code, "model": "TableMaterial", "params": {},
        "n_data": {"wavelengths": wls, "values": [float(z.real) for z in nk]},
        "k_data": {"wavelengths": wls, "values": [float(z.imag) for z in nk]},
    }
    # The material's deposition interval travels with its table: the core
    # reads `library[].thickness_bounds` as the film's own clamp.
    bounds = _bounds_of(material)
    if bounds is not None:
        tab["thickness_bounds"] = {"min_nm": bounds[0], "max_nm": bounds[1]}
    return tab


def _entry_parts(entry, default_name: str):
    """One layer entry -> (material, thickness, name, row flags).

    Three spellings, in order of how much they say: ``(material, d_nm)``,
    ``(material, d_nm, name)``, and a mapping for everything else
    (roughness, interface, ``layer_type`` for an ambient or substrate
    row, a gradient spec).
    """
    if isinstance(entry, Mapping):
        e = dict(entry)
        try:
            material = e.pop("material")
            thickness = e.pop("thickness_nm")
        except KeyError as exc:
            raise ValueError(
                f"layer entry {default_name!r}: a mapping needs 'material' and "
                f"'thickness_nm' (missing {exc.args[0]!r})."
            ) from None
        name = str(e.pop("name", default_name))
        unknown = set(e) - set(_ROW_KEYS)
        if unknown:
            raise ValueError(
                f"layer entry {name!r}: unknown row keys {sorted(unknown)} "
                f"(one of {', '.join(_ROW_KEYS)})."
            )
        return material, thickness, name, e
    seq = tuple(entry)
    if len(seq) == 2:
        return seq[0], seq[1], default_name, {}
    if len(seq) == 3:
        return seq[0], seq[1], str(seq[2]), {}
    raise ValueError(
        f"layer entry {default_name!r}: expected (material, d_nm), "
        f"(material, d_nm, name) or a mapping - got {len(seq)} items."
    )


def _program_material(materials, code: str, where: str):
    """One `material_code` -> something `_tab` can evaluate.

    The SPEC is preferred over the provider's evaluated curve, because the
    provider was built on the grid the program was LOADED with and the run
    has a grid of its own. Handing the spec through means the material is
    evaluated once, on the run's grid, exactly as an inline material is —
    which is what lets a document and a keyword call land on the same bits
    instead of on the same bits plus a resample.
    """
    if materials is None:
        raise ValueError(
            f"{where}: material_code {code!r} cannot be resolved - the "
            "program has no materials section and none was supplied."
        )
    shelf = getattr(materials, "_dict", None)
    if shelf is not None and code in shelf:
        return shelf[code]
    if getattr(materials, "contains", lambda _c: False)(code):
        # A provider without a spec shelf (a weaver, say). Its curve is on
        # its own grid; `_eval_nk` will refuse a length mismatch, which is
        # the right failure - silently interpolating here would be the
        # resample the docstring above exists to avoid.
        return materials.get_nk(code)
    raise ValueError(
        f"{where}: unknown material_code {code!r} - a design row resolves "
        "against the program's materials section, like a structure's layers do."
    )


def _with_bounds(material, pair):
    """The material, carrying ``thickness_bounds`` when it has an interval.

    A spec becomes the equivalent mapping (``_eval_nk`` evaluates both the
    same way); a mapping that already says its interval is left alone.
    """
    if pair is None or _bounds_of(material) is not None:
        return material
    if isinstance(material, MaterialSpec):
        material = {"model": material.model, "params": dict(material.params)}
    elif not isinstance(material, Mapping):
        # An evaluated curve (a provider without a spec shelf): there is
        # nowhere to put the interval, and dropping it silently is the bug
        # this exists to close.
        raise ValueError(
            "a bounded material reached the design path as an evaluated "
            "curve - pass its spec, or give the interval as "
            "run_needle(thickness_bounds=...)."
        )
    out = dict(material)
    out["thickness_bounds"] = {"min_nm": pair[0], "max_nm": pair[1]}
    return out


def _program_rows(rows, materials, where: str, bounds=None):
    """`[LayerRow]` from a document -> `[mapping]` for `_entry_parts`.

    `material_code` is the film NAME as well as the material: on this
    surface a film name is the parameter's identity across environments,
    and a document has no second field to spell it with. Two rows of the
    same code in one run are therefore one parameter named twice, which
    `_environments_request` refuses by name.
    """
    out = []
    for i, row in enumerate(rows or ()):
        if not isinstance(row, Mapping) or "material_code" not in row:
            raise ValueError(
                f"{where}: layer {i} needs a 'material_code' "
                "(a design document's rows are LayerRows)."
            )
        r = dict(row)
        code = str(r.pop("material_code"))
        thickness = r.pop("thickness_nm", 0.0)
        # Keep only the flags this surface carries; a document may spell
        # defaults the request shape leaves implicit.
        flags = {k: v for k, v in r.items() if k in _ROW_KEYS}
        unknown = set(r) - set(_ROW_KEYS)
        if unknown:
            raise ValueError(
                f"{where}: layer {code!r} has unknown row keys "
                f"{sorted(unknown)} (one of {', '.join(_ROW_KEYS)})."
            )
        material = _with_bounds(_program_material(materials, code, where),
                                (bounds or {}).get(code))
        out.append({"material": material,
                    "thickness_nm": float(thickness), "name": code, **flags})
    return out


def design_from_program(program, materials=None):
    """``(design, environments)`` kwargs from a loaded program document.

    ``run_needle(design=..., environments=...)`` takes materials, because
    the design path has no library of its own; a program document takes
    material CODES, because it has one. This is the bridge, and it is the
    only one — both halves then go through `_environments_request`, so a
    run described in a file and the same run described in Python are the
    same request.

    ``materials`` overrides the program's own provider (the ``context=``
    case, where the library was supplied rather than parsed).

    A material's ``thickness_bounds`` from the program's materials section
    ride along on its rows, so the run clamps those films to it.
    """
    mats = materials if materials is not None else getattr(program, "materials", None)
    # The section's intervals belong to the section's provider; a supplied
    # provider speaks for itself (its spec mappings may carry their own).
    bounds = (getattr(program, "material_bounds", None) or {}) if materials is None else {}
    design_doc = getattr(program, "design", None) or {}
    env_doc = getattr(program, "environments", None) or []
    if not design_doc:
        raise ValueError(
            "this program has no 'design' section - nothing to run as a "
            "multi-environment design."
        )
    design = {}
    for seg, body in design_doc.items():
        rows = _program_rows(body.get("layers"), mats, f"design segment {seg!r}",
                             bounds)
        edges = {k: body[k] for k in ("outer", "inner") if body.get(k) is not None}
        design[str(seg)] = {"layers": rows, **edges} if edges else rows
    environments = []
    for env in env_doc:
        name = str(env.get("name", ""))
        stack = []
        for j, part in enumerate(env.get("stack") or ()):
            # The document spells the union with both keys present and one
            # of them null (serde `Option`); the run door spells it with
            # exactly one key. Translate, rather than teaching the door a
            # second spelling.
            ref = part.get("design")
            rows = part.get("layers")
            if ref is not None:
                entry = {"design": str(ref)}
                if part.get("repeat") is not None:
                    entry["repeat"] = part["repeat"]
                if part.get("inverted"):
                    entry["inverted"] = True
                stack.append(entry)
            elif rows is not None:
                stack.append({"layers": _program_rows(
                    rows, mats, f"environment {name!r} segment {j}", bounds)})
            else:
                raise ValueError(
                    f"environment {name!r}: stack entry {j} gives neither "
                    "'design' nor 'layers'."
                )
        environments.append({"name": name, "stack": stack})
    return design, environments


def _environments_request(design, environments, materials, wl,
                          ambient, substrate, film_flags, per_film_flags,
                          groups, thickness_bounds=None) -> Dict[str, Any]:
    """The `DesignRequest` a multi-environment run is, as plain JSON data.

    This is the whole of F2.4's surface: `run_needle(design=...,
    environments=[...])` shapes this document and hands it to the core,
    which compiles it exactly as it compiles the same document loaded from
    a program file. One schema, one compiler, one set of refusals — the
    Python surface cannot drift from the file surface because there is
    nothing here for it to drift with.

    Film NAMES are the cross-environment parameter identity, and they are
    the library codes too: two films of the same physical material are two
    parameters and get two codes carrying identical tables. Unnamed films
    are named after their segment and position (``coat0``, ``coat1``), so
    a design that never mentions a name still has stable ones.
    """
    library: Dict[str, Dict[str, Any]] = {}

    def register(code: str, material) -> str:
        if code in library:
            raise ValueError(
                f"duplicate film name {code!r} - a film name is a design "
                "parameter's identity across environments, so it must be "
                "unique within the run."
            )
        library[code] = _tab(code, material, wl)
        return code

    if not isinstance(design, Mapping) or not design:
        raise ValueError(
            "design must be a non-empty mapping of segment id -> layer list."
        )
    design_doc: Dict[str, Any] = {}
    for seg, value in design.items():
        edges: Dict[str, Any] = {}
        if isinstance(value, Mapping):
            unknown = set(value) - {"layers", "outer", "inner"}
            if unknown or "layers" not in value:
                raise ValueError(
                    f"design segment {seg!r}: a mapping needs 'layers' and "
                    "may add 'outer' and 'inner' - got keys "
                    f"{sorted(value)}."
                )
            layers = value["layers"]
            _, outer, inner = _needle_rules(None, value.get("outer"),
                                            value.get("inner"))
            edges = {k: v for k, v in (("outer", outer), ("inner", inner))
                     if v is not None}
        else:
            layers = value
        rows = []
        for i, entry in enumerate(layers):
            material, d, name, flags = _entry_parts(entry, f"{seg}{i}")
            register(name, material)
            rows.append({"material_code": name, "thickness_nm": float(d), **flags})
        design_doc[str(seg)] = {"layers": rows, **edges}

    env_doc = []
    seen_env = set()
    for env in environments:
        if not isinstance(env, Mapping):
            raise ValueError(
                "each environment must be a mapping with 'name' and 'stack'."
            )
        name = str(env.get("name", ""))
        if not name:
            raise ValueError("each environment needs a non-empty 'name'.")
        if name in seen_env:
            raise ValueError(f"duplicate environment name {name!r}.")
        seen_env.add(name)
        unknown = set(env) - {"name", "stack"}
        if unknown:
            raise ValueError(
                f"environment {name!r}: unknown keys {sorted(unknown)} "
                "(only 'name' and 'stack')."
            )
        stack = []
        for j, part in enumerate(env.get("stack") or ()):
            if not isinstance(part, Mapping):
                raise ValueError(
                    f"environment {name!r}: stack entry {j} must be "
                    "{'design': id} or {'layers': [...]}."
                )
            has_design, has_layers = "design" in part, "layers" in part
            if has_design == has_layers:
                raise ValueError(
                    f"environment {name!r}: stack entry {j} must give exactly "
                    "one of 'design' or 'layers'."
                )
            if has_design:
                unknown = set(part) - {"design", "repeat", "inverted"}
                if unknown:
                    raise ValueError(
                        f"environment {name!r}: stack entry {j} has unknown "
                        f"keys {sorted(unknown)} (a design reference takes "
                        "'design', 'repeat' and 'inverted')."
                    )
                ref = {"design": str(part["design"])}
                if "repeat" in part:
                    repeat = part["repeat"]
                    if isinstance(repeat, bool) or not isinstance(repeat, int) \
                            or repeat < 1:
                        raise ValueError(
                            f"environment {name!r}: stack entry {j}: 'repeat' "
                            f"must be an integer >= 1, got {repeat!r}."
                        )
                    ref["repeat"] = repeat
                if "inverted" in part:
                    inverted = part["inverted"]
                    if not isinstance(inverted, bool):
                        raise ValueError(
                            f"environment {name!r}: stack entry {j}: "
                            f"'inverted' must be True or False, got {inverted!r}."
                        )
                    if inverted:
                        ref["inverted"] = True
                stack.append(ref)
                continue
            rows = []
            for i, entry in enumerate(part["layers"]):
                material, d, fname, flags = _entry_parts(entry, f"{name}~{j}~{i}")
                register(fname, material)
                rows.append({"material_code": fname,
                             "thickness_nm": float(d), **flags})
            stack.append({"layers": rows})
        env_doc.append({"name": name, "stack": stack})

    # Ambient and substrate: half-space rows, one per environment, unless
    # the caller placed their own (`layer_type` 0/2 inside a fixed
    # segment). Absent entirely, the core's n = 1.0 / 1.52 apply.
    for slot, value, ltype, default_name in (
        ("ambient", ambient, 0, "air"), ("substrate", substrate, 2, "sub"),
    ):
        if value is None:
            continue
        material = value[0] if isinstance(value, (tuple, list)) else value
        code = str(value[1]) if isinstance(value, (tuple, list)) and len(value) > 1 \
            else default_name
        library.setdefault(code, _tab(code, material, wl))
        row = {"material_code": code, "thickness_nm": 0.0, "layer_type": ltype}
        for env in env_doc:
            own = any(r.get("layer_type") == ltype
                      for part in env["stack"] for r in part.get("layers") or ())
            if own:
                continue
            if slot == "ambient":
                env["stack"].insert(0, {"layers": [row]})
            else:
                env["stack"].append({"layers": [row]})

    # The needle pool: each label a library code. A label that is already
    # a film's code must carry that film's table - one code, one material.
    pool = None
    if materials is not None:
        if not isinstance(materials, Mapping):
            raise TypeError(
                "materials must be a mapping {label: material}, or None for "
                f"the design's own materials - got {type(materials).__name__}."
            )
        pool = []
        for label, material in materials.items():
            code = str(label)
            tab = _tab(code, material, wl)
            if library.setdefault(code, tab) != tab:
                raise ValueError(
                    f"materials: {code!r} names a film of another material - "
                    "give the needle material its own label."
                )
            pool.append(code)

    # Keyword intervals land on the library entry of their label. Every
    # film name and pool label is a library code here, so an unknown label
    # is a typo; an entry whose material already says a different interval
    # is a contradiction, and both refuse rather than pick one.
    for label, raw in (thickness_bounds or {}).items():
        code = str(label)
        pair = _bounds_pair(raw, f"thickness_bounds[{code!r}]")
        if code not in library:
            raise ValueError(
                f"thickness_bounds: {code!r} names no film and no needle "
                "material of this run."
            )
        entry = library[code]
        old = entry.get("thickness_bounds")
        new = {"min_nm": pair[0], "max_nm": pair[1]}
        if old is not None and old != new:
            raise ValueError(
                f"thickness_bounds: {code!r} is given two different intervals, "
                f"({old['min_nm']}, {old['max_nm']}) and {pair}."
            )
        entry["thickness_bounds"] = new

    return {
        "structure": {"label": "design", "layers": [], "groups": list(groups or ())},
        "library": list(library.values()),
        "materials": pool,
        "film_flags": dict(film_flags or {}),
        "per_film_flags": {str(k): dict(v) for k, v in (per_film_flags or {}).items()},
        "ambient_name": "air",
        "substrate_name": "sub",
        "design": design_doc,
        "environments": env_doc,
    }


def _needle_rules(insert_rules, outer, inner):
    """``(insert_rules, outer, inner)`` as plain data for the core.

    Labels become strings; a single label where a list is expected (an
    edge, or one host's needles) is a list of one.
    """
    def labels(value):
        if value is None:
            return None
        if isinstance(value, str):
            return [value]
        return [str(v) for v in value]

    if insert_rules is not None and not isinstance(insert_rules, Mapping):
        raise TypeError(
            "insert_rules must be a mapping {host label: [needle labels]} - "
            f"got {type(insert_rules).__name__}."
        )
    rules = (None if insert_rules is None
             else {str(h): labels(ns) for h, ns in insert_rules.items()})
    return rules, labels(outer), labels(inner)


def _grid(angles):
    """An angle grid as the native doors take it; ``None`` stays ``None``."""
    if angles is None:
        return None
    return np.ascontiguousarray(np.asarray(angles, dtype=np.float64)).ravel()


def run_needle(layers: Optional[Sequence[Tuple[Any, float]]] = None,
               targets: Any = None,
               wavelengths=None,
               materials: Optional[Mapping[Any, Any]] = None,
               pipeline_config=None, needle_config=None, lm_config=None,
               callback: Optional[Callable[[int, Dict], None]] = None,
               *,
               design: Optional[Mapping[str, Any]] = None,
               environments: Optional[Sequence[Mapping[str, Any]]] = None,
               insert_rules: Optional[Mapping[Any, Any]] = None,
               outer: Any = None,
               inner: Any = None,
               seed_edges: Optional[float] = None,
               angles_deg=None,
               angles_rad=None,
               thickness_bounds: Optional[Mapping[str, Any]] = None,
               **stack_kwargs) -> Dict[str, Any]:
    """Design a coating with the needle pipeline, end to end.

    Parameters
    ----------
    layers : [(material, d_nm)] films (ambient/substrate via ``stack_kwargs``).
        Materials are ``MaterialSpec`` / mappings / nk arrays (constant
        complex also accepted).
    targets : TargetCollection or MeritSpec (native).
    wavelengths : solver wavelength grid (nm).
    angles_deg / angles_rad : solver angle grid, in degrees or in radians.
        Give exactly one; the targets name their own unit.
    materials : {label: material} — the needle material pool. Every film
        whose ``needle`` flag is set accepts a needle of every other pool
        material; each insertion is the single best
        (position, material) pair over all of them. A needle is a film of
        its own, named ``"<label>#<n>"``, and accepts needles in later
        cycles. ``None`` (the default) pools the films' own materials, one
        entry per film name; give a mapping to add materials no film
        is made of (an SiO2 start with SiO2, Al2O3 and HfO2 to insert).
        ``{}`` inserts nothing. Touching films of one material merge. A
        material is its label (a film's name, a needle's pool label): two
        labels of one index are two materials.
    insert_rules : {host label: [needle labels]} — which pool materials
        may go into which. A film is matched to the pool entry of its own
        label (else of its index), so needles follow the rules too. A host
        with no key accepts every other pool material; ``[]`` accepts
        nothing. The key ``"*"`` is the rule for a needle-flagged film that
        matches no pool entry; without it such a film is an error once any rule
        is given.
    outer / inner : pool label, or a list of them — the materials allowed
        for the film facing the ambient (``outer``) and the film on the
        substrate (``inner``). The starting design must already comply.
        An interior needle never changes an edge, and a boundary needle
        on an edge must be on its list. Cleanup skips a removal that would
        expose a disallowed film, and the thickness floor holds such a
        film rather than remove it (the phase's ``clamp_report`` lists it
        under ``edges_held``). An edge must be a layer: a film with an
        interface slice qualifies (its bulk is matched), a graded or
        gradient film never does.
        Labels are pool labels: the keys of ``materials``, or, with
        ``materials=None``, the film names. An edge film matches by label
        (a needle's ``#n`` suffix stripped), or else by index.
        With ``design``, edge lists belong to a segment (see ``design``);
        these two are that segment's lists when there is one segment, and
        refuse when there are several.
    seed_edges : float (nm), optional — a starting design whose edge film
        is off its list gets a film of the list's first material, this
        thick, on that edge instead of an error; the old edge film stays
        behind it. The clamp floor (``clamp_min_nm``) is the natural
        value. With ``environments`` it seeds a segment's edge in every
        copy.
    thickness_bounds : {label: (min_nm, max_nm)}, optional — a material's
        own deposition interval. Films of that label are clamped into it
        instead of into the run's ``clamp_min_nm`` / ``clamp_max_nm``
        (a film under the minimum is still removed: the legal set is
        ``{0} ∪ [min, max]``), and its needles go in at no less than the
        minimum. Labels are film names and pool labels, as for
        ``insert_rules``; a needle ``"<label>#<n>"`` takes its label's
        interval. A mapping material may say the same thing itself
        (``{"model": .., "params": .., "thickness_bounds": {"min_nm": ..,
        "max_nm": ..}}``), as a program document's materials section does.
        An unknown label, or two different intervals for one label,
        refuses.
    pipeline_config / needle_config / lm_config : native configs (or None).
    callback : ``(macro_cycle, phase_dict)``; raising aborts (USER_ABORT).
    stack_kwargs : ambient, substrate, per-film flags (see
        :func:`stack_from_layers`).

    design : {segment id: [(material, d_nm)]} — named design segments,
        each defined ONCE and shared by every environment that references
        it. Mutually exclusive with ``layers``: one of the two, never both
        and never neither. Entries also accept ``(material, d_nm, name)``
        or a mapping (``material``, ``thickness_nm``, ``name``, plus row
        flags including ``layer_type`` for a half-space row). A segment
        may also be ``{"layers": [...], "outer": ..., "inner": ...}``:
        its own edge lists, checked on its own first film (facing the
        incoming light) and last film in every environment, whatever
        surrounds it there.
    environments : [{"name": ..., "stack": [{"design": id} | {"layers": [...]}]}]
        Each environment's ordered segment list. Every environment
        references each design segment at least once; ``{"design": id,
        "repeat": n}`` places ``n`` copies back to back, and a second
        reference places another. Copies are one design: each film is one
        parameter (its first copy in the first environment; the others
        follow it, ``optimize`` false in the returned stack), and a needle
        lands in every copy. ``{"design": id, "inverted": True}`` places
        the segment turned over, last film first, as the Architect expands
        an inverted block: each interface slice and roughness stays with
        the plane it belongs to, a needle lands at the mirror depth, and
        the segment's ``outer`` list still applies to its first film, which
        now faces away from the light. Graded films cannot be inverted, and
        a film whose interface slice one copy can place and another cannot
        (the first film of a stack, the last of an inverted copy) refuses.
        One environment with copies or an inverted segment runs jointly,
        so cleanup and inflate refuse there too. The shared design films
        are the free variables; everything in a ``layers`` segment is
        fixed surroundings, and the row schema forces ``optimize`` and
        ``needle`` false there — an explicit ``true`` refuses, and since
        0.7.6 so does a ``per_film_flags`` entry that names a
        surrounding's material with either flag set true (review PB, M1;
        it is applied after the row, so the assembler refuses it one
        stage later). ``film_flags`` needs no such guard: the global map
        is applied BEFORE the row, so the forced false wins on its own
        and asking to optimize the design stays the ordinary thing to
        say. Requires ``design``; the roster must match
        the one given to ``build_merit_spec(environments=...)`` **in the
        same order**, because a demand's environment is a POSITION in
        that list. Since 0.7.7 a mismatch refuses, naming both lists
        (review PB, M7): a spec compiled from a roster the caller wrote
        carries it, and the run door compares names, not just counts. A
        spec whose target set named no environments keeps the count check
        alone, so untagged single-environment runs are unaffected.
        Passing the ``TargetCollection`` instead of a pre-built spec
        keeps the two rosters the same object and remains the simplest
        spelling.

    With ``design``/``environments`` the default pool is the design
    segments' own materials; a surrounding's material is a needle only
    when ``materials`` names it.

    Returns the native result dict (``termination``, ``final_mf``,
    ``best_cycle``, ``returned_cycle``, ``phases``, final ``stack``, and
    ``alternate``, the other polished design when
    ``PipelineConfig(return_both=True)``, else ``None``). With environments
    the returned stack is environment 0's assembly, which IS the shared
    design object.
    """
    if (layers is None) == (design is None):
        raise ValueError(
            "run_needle: give exactly one of `layers` (a flat film list) or "
            "`design` (named segments shared across `environments`) - "
            + ("both were given." if layers is not None else "neither was given.")
        )
    for name, value in (("targets", targets), ("wavelengths", wavelengths)):
        if value is None:
            raise ValueError(f"run_needle: `{name}` is required.")
    if "contrast" in stack_kwargs:
        raise TypeError(
            "run_needle: `contrast` (host -> seed) is gone; pass `materials`, "
            "the needle material pool {label: material}, or leave it out to "
            "pool the films' own materials."
        )
    rules, outer, inner = _needle_rules(insert_rules, outer, inner)
    if design is not None:
        return _run_needle_environments(
            design, environments, targets, angles_deg, angles_rad, wavelengths,
            materials, pipeline_config, needle_config, lm_config, callback,
            stack_kwargs, rules, outer, inner, seed_edges, thickness_bounds)
    if environments is not None:
        raise ValueError(
            "run_needle: `environments` needs `design` - a flat film list has "
            "no named segments for an environment to reference."
        )
    # Thin over native run_design: evaluate + flag shaping here,
    # assembly + macro-loop in Rust.
    from navette._smatrix import run_design as _run_design
    wl = np.ascontiguousarray(np.asarray(wavelengths, dtype=np.float64))
    names = stack_kwargs.pop("names", None)
    if names is None:
        names = [f"film{i}" for i in range(len(layers))]
    names = list(names)
    if len(names) != len(layers):
        raise ValueError("names length must match layers length.")
    ambient = stack_kwargs.pop("ambient", (1.0, "air"))
    substrate = stack_kwargs.pop("substrate", (1.52, "sub"))
    film_flags = stack_kwargs.pop("film_flags", None)
    groups = stack_kwargs.pop("groups", None)
    per_film_flags = stack_kwargs.pop("per_film_flags", None)
    if stack_kwargs:
        raise TypeError(f"run_needle: unknown stack options {sorted(stack_kwargs)}.")
    films = _film_dicts(layers, names, wl, film_flags, per_film_flags)
    spec =(_build_merit_spec(targets) if isinstance(targets, TargetCollection)
            else targets)
    amb_nk = _half_nk(ambient[0], wl)
    sub_nk = _half_nk(substrate[0], wl)
    gmap = _group_map(groups)
    # Intervals: a film's (mapping) material, then a pool entry, then the
    # keyword - all by label, and one label never gets two intervals.
    bounds: Dict[str, Any] = {}
    for (mat, _d), nm in zip(layers, names):
        pair = _bounds_of(mat)
        if pair is not None:
            _merge_bounds(bounds, str(nm), pair, "layers")
    for label, mat in (materials or {}).items() if isinstance(materials, Mapping) else ():
        pair = _bounds_of(mat)
        if pair is not None:
            _merge_bounds(bounds, str(label), pair, "materials")
    for label, raw in (thickness_bounds or {}).items():
        _merge_bounds(bounds, str(label),
                      _bounds_pair(raw, f"thickness_bounds[{str(label)!r}]"),
                      "thickness_bounds")
    return _run_design(
        amb_nk, str(ambient[1] if len(ambient) > 1 else "air"),
        sub_nk, str(substrate[1] if len(substrate) > 1 else "sub"),
        films, gmap, _pool(materials, wl), wl, spec,
        pipeline_config=pipeline_config, needle_config=needle_config,
        lm=lm_config, callback=callback,
        insert_rules=rules, outer=outer, inner=inner, seed_edges=seed_edges,
        angles_deg=_grid(angles_deg), angles_rad=_grid(angles_rad),
        thickness_bounds=bounds or None)


def _run_needle_environments(design, environments, targets, angles_deg,
                             angles_rad, wavelengths, materials,
                             pipeline_config, needle_config, lm_config,
                             callback, stack_kwargs, insert_rules=None,
                             outer=None, inner=None,
                             seed_edges=None,
                             thickness_bounds=None) -> Dict[str, Any]:
    """The `design=`/`environments=` arm of :func:`run_needle` (F2.4).

    Shapes the request document and hands it to the core in one call. The
    flat arm above is untouched by this: it still goes through
    ``run_design`` with evaluated arrays, which is what keeps old calls on
    the bitwise path rather than on a re-implementation of it.
    """
    import json as _json
    from navette._smatrix import run_design_environments as _run_envs
    wl = np.ascontiguousarray(np.asarray(wavelengths, dtype=np.float64))
    if not environments:
        raise ValueError(
            "run_needle: `design` needs `environments` - a design segment is "
            "only reachable through an environment that references it."
        )
    ambient = stack_kwargs.pop("ambient", None)
    substrate = stack_kwargs.pop("substrate", None)
    film_flags = stack_kwargs.pop("film_flags", None)
    groups = stack_kwargs.pop("groups", None)
    per_film_flags = stack_kwargs.pop("per_film_flags", None)
    if stack_kwargs:
        raise TypeError(f"run_needle: unknown stack options {sorted(stack_kwargs)}.")
    request = _environments_request(
        design, environments, materials, wl, ambient, substrate,
        film_flags, per_film_flags, groups, thickness_bounds)
    request.update(insert_rules=insert_rules, outer=outer, inner=inner,
                   seed_edges=seed_edges)
    roster = [e["name"] for e in request["environments"]]
    spec = (_build_merit_spec(targets, environments=roster)
            if isinstance(targets, TargetCollection) else targets)
    return _run_envs(
        _json.dumps(request), wl, spec,
        pipeline_config=pipeline_config, needle_config=needle_config,
        lm=lm_config, callback=callback,
        angles_deg=_grid(angles_deg), angles_rad=_grid(angles_rad))
