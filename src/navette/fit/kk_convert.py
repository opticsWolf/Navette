# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""Carry Kramers-Kronig models from navette <= 0.12.3 over to 0.13 (issue #8).

Up to 0.12.3 the ε₁ of ``TaucLorentz``, ``CodyLorentz``, ``UBF`` and
``BSplineEps`` was slightly wrong. Parameters fitted with those versions
absorbed the error, so with the corrected transform they no longer give the
curve they were fitted to. :func:`convert_kk` converts one material spec,
:func:`convert_kk_document` the materials of a saved program, in one of three
modes. The parameters alone do not say which one is right:

``"keep"``
    The parameters come from the literature or from other software. They were
    right all along; only the report is new.
``"refit_data"``
    The parameters were fitted with navette <= 0.12.3 and the measured n, k
    are at hand. Refits to them.
``"refit_curve"``
    The parameters were fitted with navette <= 0.12.3 and the measurement is
    gone. Recovers what the old fit says about it: where the old fit reached
    its optimum, the parameters it would have given with the corrected
    transform, otherwise a refit to the curve the old version returned
    (:func:`legacy_kk_nk`).

This module is temporary: it is planned for removal in 0.15.0.
"""

# TODO(0.15.0): remove the converter. The list of what goes with it is item D6
# in docs/plans/release_0_13_plan.md.

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from navette.config.program import KK_MODELS, KK_TRANSFORM
from navette.materials import MaterialSpec, evaluate

from . import FitReport, NkDataset, Parameter, fit_dispersion

__all__ = ["KK_MODELS", "KkConversion", "convert_kk", "convert_kk_document", "legacy_kk_nk"]

MODES: Tuple[str, ...] = ("keep", "refit_data", "refit_curve")

SpecLike = Union[MaterialSpec, Mapping[str, Any]]
Path = Tuple[Union[str, int], ...]

_HC_EV_NM = 1239.8419843320028  # `materials::units::HC_EV_NM`
_CURVE_POINTS = 201
_SIGMA = (1e-3, 1e-3)  # of n and k in `refit_curve`
_BOUND_FACTOR = 4.0
_MAX_RESTARTS = 4
# `LmTermination::is_converged`, as `FitReport.termination` spells it.
_CONVERGED = ("Gradient", "Step", "Cost", "Converged", "NoFreeParameters")


# ---------------------------------------------------------------------------
# The transform of navette <= 0.12.3, frozen. Its errors are the point: do not
# fix them, and do not replace them with a call to the current kernel.
# ---------------------------------------------------------------------------

_OLD_N = 8192
_OLD_M = 32768


def _old_eps1(eps2: np.ndarray, eps_inf: float) -> np.ndarray:
    buf = np.zeros(_OLD_M)
    buf[_OLD_N + 1:2 * _OLD_N + 1] = eps2
    buf[1:_OLD_N + 1] = -eps2[::-1]
    spec = -1j * np.fft.rfft(buf)
    spec[0] = 0.0
    return eps_inf - np.fft.irfft(spec, n=_OLD_M)[_OLD_N:2 * _OLD_N]


def _old_leaf_nk(spec: Mapping[str, Any], wl: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.01, 80.0, _OLD_N)
    energy = _HC_EV_NM / wl
    if energy.min() < grid[0] or energy.max() > grid[-1]:
        raise ValueError(f"{spec['model']}: wavelengths outside the 0.01-80 eV grid")
    # ε₂ never depended on the transform, so the current kernel supplies it:
    # Im (n + ik)² at the old grid's energies. The nudge keeps the last one
    # from rounding to just above 80 eV.
    at = _HC_EV_NM / grid
    at[-1] = np.nextafter(at[-1], np.inf)
    eps2 = np.imag(evaluate(spec, at) ** 2)
    eps1 = np.interp(energy, grid, _old_eps1(eps2, float(spec["params"].get("epsilon_inf", 1.0))))
    return np.sqrt(eps1 + 1j * np.imag(evaluate(spec, wl) ** 2))


def legacy_kk_nk(spec: SpecLike, wavelength_nm: Any) -> np.ndarray:
    """``n + ik`` of ``spec`` as navette <= 0.12.3 returned it.

    Models that do not use the transform come out as they do now; an EMA or
    ``Roughness`` spec mixes its constituents' old values.
    """
    spec = _plain_spec(spec)
    wl = np.asarray(wavelength_nm, dtype=np.float64)
    if wl.ndim != 1 or wl.size == 0:
        raise ValueError("wavelength_nm must be a non-empty 1-D array")
    if spec["model"] in KK_MODELS:
        return _old_leaf_nk(spec, wl)
    leaves = [p for p, _ in _kk_leaves(spec)]
    if not leaves:
        return evaluate(spec, wl)
    # Each old constituent as a table with a node at every wavelength asked for.
    grid, back = np.unique(wl, return_inverse=True)
    nodes = grid if grid.size > 1 else np.array([grid[0], grid[0] * 1.001])
    for path in leaves:
        nk = _old_leaf_nk(_get(spec, path), nodes)
        _set(spec, path, {"model": "Table", "params": {
            "n_data": [nodes.tolist(), nk.real.tolist()],
            "k_data": [nodes.tolist(), nk.imag.tolist()]}})
    return evaluate(spec, nodes)[back]


# ---------------------------------------------------------------------------
# Specs as plain data
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """A deep copy in dicts, lists and Python scalars."""
    if isinstance(value, MaterialSpec):
        return {"model": value.model, "params": _plain(value.params)}
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _plain_spec(spec: SpecLike) -> Dict[str, Any]:
    """``spec`` as plain data. A program file may hold ``epsilon_inf: null``
    for the default; ``evaluate`` wants it absent."""
    out = _plain(spec)
    out.setdefault("params", {})
    for _, leaf in _kk_leaves(out):
        params = leaf.get("params", {})
        if params.get("epsilon_inf", 1.0) is None:
            del params["epsilon_inf"]
    return out


def _get(tree: Any, path: Path) -> Any:
    for key in path:
        tree = tree[key]
    return tree


def _set(tree: Any, path: Path, value: Any) -> None:
    _get(tree, path[:-1])[path[-1]] = value


def _kk_leaves(spec: Mapping[str, Any], path: Path = ()) -> Iterator[Tuple[Path, Mapping[str, Any]]]:
    """Every Kramers-Kronig model in ``spec``, with its path."""
    if spec["model"] in KK_MODELS:
        yield path, spec
        return
    for key, value in spec.get("params", {}).items():
        if isinstance(value, Mapping) and "model" in value:
            yield from _kk_leaves(value, path + ("params", key))


def _numbers(value: Any, path: Path = ()) -> Iterator[Tuple[Path, float]]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield path, float(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _numbers(item, path + (key,))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _numbers(item, path + (i,))


def _scalars(spec: Mapping[str, Any]) -> Dict[str, Tuple[Path, float]]:
    """``{address below the material: (path, value)}`` of every number the
    Kramers-Kronig models of ``spec`` hold, spline energies aside."""
    out = {}
    for base, leaf in _kk_leaves(spec):
        for path, value in _numbers(leaf["params"], base + ("params",)):
            if leaf["model"] == "BSplineEps" and path[len(base) + 1] == "energies":
                continue
            text = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in path)
            out[_strip_params(text)] = (path, value)
    return out


def _strip_params(text: str) -> str:
    """Addresses skip the ``params`` level: ``host.Eg``, not
    ``params.host.params.Eg``."""
    return text.replace(".params", "").lstrip(".")


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------


@dataclass
class KkConversion:
    """What :func:`convert_kk` did to one material.

    ``method`` says how ``refit_curve`` arrived at the spec: ``"optimum"``,
    from the condition that the old fit was at its least-squares optimum, or
    ``"curve"``, a plain refit to the old curve, used where that condition has
    no solution (``"mixed"`` when the constituents of a nested spec differ).
    ``notes`` lists what makes the result less certain: an old fit that had not
    converged, a refit that did not, a parameter at its bound.

    ``residuals`` holds, per target dataset and quantity, the ``(rms, max)``
    distance to the target for ``"old"`` (the given parameters as
    navette <= 0.12.3 evaluated them), ``"kept"`` (the same parameters now)
    and ``"converted"`` (the returned spec now). The target is the measured
    data in ``refit_data`` and the old curve otherwise.

    In ``refit_curve`` the converted curve is *not* expected to reach the old
    one: the old fit itself missed the measurement where the transform was
    wrong, and a correct model cannot follow it there.
    """

    mode: str
    spec: Dict[str, Any]
    #: ``{address: (old, new)}`` for every number that was free.
    parameters: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    residuals: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = field(default_factory=dict)
    #: The least-squares report; ``None`` for ``"optimum"`` and nested specs.
    fit: Optional[FitReport] = None
    method: Optional[str] = None
    notes: List[str] = field(default_factory=list)

    @property
    def largest_move(self) -> Tuple[Optional[str], float]:
        """The address that moved most, and by what fraction of its value."""
        moves = {a: abs(new - old) / abs(old) for a, (old, new) in self.parameters.items()}
        if not moves:
            return None, 0.0
        addr = max(moves, key=moves.__getitem__)
        return addr, moves[addr]

    def summary(self) -> str:
        """A plain-text table of the residuals and the parameter moves."""
        target = "the measured data" if self.mode == "refit_data" else "the <= 0.12.3 curve"
        lines = [f"{self.spec['model']}: {self.mode}; distance to {target}, rms (max)"]
        for (dataset, quantity), states in self.residuals.items():
            cells = "  ".join(f"{s} {rms:.1e} ({top:.1e})" for s, (rms, top) in states.items())
            lines.append(f"  {dataset} {quantity:<4}  {cells}")
        if self.method is not None:
            lines.append(f"  method: {self.method}")
        if self.fit is not None:
            lines.append(f"  fit: {self.fit.termination}, {self.fit.evals} evals")
        width = max((len(a) for a in self.parameters), default=0)
        for addr, (old, new) in self.parameters.items():
            lines.append(f"  {addr:<{width}}  {old:12.6g} -> {new:12.6g}  "
                         f"({100.0 * (new - old) / abs(old):+.1f} %)")
        lines += [f"  NOTE: {note}" for note in self.notes]
        return "\n".join(lines)


def _column(nk: np.ndarray, quantity: str) -> np.ndarray:
    if quantity in ("n", "k"):
        return nk.real if quantity == "n" else nk.imag
    if quantity in ("eps1", "eps2"):
        eps = nk * nk
        return eps.real if quantity == "eps1" else eps.imag
    raise ValueError(f"unknown nk quantity {quantity!r}")


def _residuals(old: Mapping[str, Any], new: Mapping[str, Any], data: Sequence[NkDataset]
               ) -> Dict[Tuple[str, str], Dict[str, Tuple[float, float]]]:
    out: Dict[Tuple[str, str], Dict[str, Tuple[float, float]]] = {}
    for d in data:
        wl = np.asarray(d.wavelengths, dtype=np.float64)
        keep = np.ones(wl.size, dtype=bool)
        if d.window is not None:
            keep = (wl >= d.window[0]) & (wl <= d.window[1])
        if not keep.any():
            continue
        wl = wl[keep]
        states = {"old": legacy_kk_nk(old, wl), "kept": evaluate(old, wl),
                  "converted": evaluate(new, wl)}
        for quantity, (values, _) in d.columns.items():
            want = np.asarray(values, dtype=np.float64)[keep]
            row = {}
            for state, nk in states.items():
                diff = _column(nk, quantity) - want
                row[state] = (float(np.sqrt(np.mean(diff ** 2))), float(np.abs(diff).max()))
            out[d.id, quantity] = row
    return out


# ---------------------------------------------------------------------------
# One material
# ---------------------------------------------------------------------------


def _held(addr: str, hold: Sequence[str]) -> bool:
    return any(re.fullmatch(".*".join(map(re.escape, h.split("*"))), addr) for h in hold)


def _free_parameters(name: str, scalars: Mapping[str, Tuple[Path, float]], hold: Sequence[str],
                     prior: bool) -> List[Parameter]:
    for h in hold:
        if not any(_held(a, [h]) for a in scalars):
            raise ValueError(f"hold {h!r} matches none of {sorted(scalars)}")
    out = []
    for addr, (_, v) in scalars.items():
        # A zero stays zero: an absent tail, a spline end.
        if v == 0.0 or _held(addr, hold):
            continue
        lb, ub = sorted((v / _BOUND_FACTOR, v * _BOUND_FACTOR))
        # Overlapping oscillators trade off against each other almost freely;
        # the weak prior keeps the refit near the parameters it started from.
        out.append(Parameter(f"material[{name}].{addr}", lb=lb, ub=ub, scale=abs(v),
                             prior=(v, abs(v)) if prior else None))
    if not out:
        raise ValueError("nothing to refit: every parameter is zero or held")
    return out


def _at_old_optimum(start: Mapping[str, Any], near: Mapping[str, Any], names: Sequence[str],
                    wl: np.ndarray, sigma: Tuple[float, float]) -> Optional[Dict[str, Any]]:
    """The parameters whose corrected curve the old fit would have answered
    with ``start``, or ``None`` when there are none.

    The old fit ended where its residual was orthogonal to the old model's
    derivatives: ``Jᵀ (measured - old curve) = 0``, one equation per free
    parameter, with everything but ``measured`` known. Asking the corrected
    curve to satisfy them in place of the measurement gives the parameters
    back. Fitting it to the old curve instead would also fit the part of the
    old misfit that the corrected model can follow.
    """
    from scipy.optimize import least_squares

    scalars = _scalars(start)
    paths = [scalars[a][0] for a in names]
    v = np.array([scalars[a][1] for a in names])
    guess = _scalars(near)
    weight = 1.0 / np.concatenate([np.broadcast_to(s, wl.shape) for s in sigma])
    eye = np.eye(v.size)
    step = 1e-5  # relative, central differences

    def spec_at(u: np.ndarray) -> Dict[str, Any]:
        out = copy.deepcopy(dict(start))
        for path, x in zip(paths, u * v):
            _set(out, path, float(x))
        return out

    def rows(model: Any, u: np.ndarray) -> np.ndarray:
        nk = model(spec_at(u), wl)
        return np.concatenate([nk.real, nk.imag]) * weight

    def slopes(model: Any, u: np.ndarray) -> np.ndarray:
        return np.stack([(rows(model, u + step * e) - rows(model, u - step * e)) / (2.0 * step)
                         for e in eye], axis=1)

    old = rows(legacy_kk_nk, np.ones_like(v))
    basis, s, _ = np.linalg.svd(slopes(legacy_kk_nk, np.ones_like(v)), full_matrices=False)
    if s.size < v.size or s[-1] < 1e-9 * s[0]:
        # A parameter without effect: the old fit had left the region where the
        # model means something, and its equations no longer pin the others.
        return None
    basis = basis.T
    prior = 0.1  # for the combinations the old curve hardly depends on
    lo, hi = 1.0 / _BOUND_FACTOR, _BOUND_FACTOR
    u0 = np.clip([guess[a][1] / x for a, x in zip(names, v)], 1.01 * lo, 0.99 * hi)
    try:
        res = least_squares(
            lambda u: np.concatenate([basis @ (rows(evaluate, u) - old), prior * (u - 1.0)]), u0,
            lambda u: np.concatenate([basis @ slopes(evaluate, u), prior * eye]),
            bounds=(lo, hi), x_scale="jac", max_nfev=80)
    except ValueError:  # a trial point the model refuses
        return None
    # As many equations as unknowns: unless they are met, the old fit was not
    # at an optimum (it ran out of iterations, or a parameter sat at a bound).
    miss = rows(evaluate, res.x) - old
    if np.linalg.norm(basis @ miss) > max(0.02 * np.linalg.norm(miss), 0.5):
        return None
    # The old misfit is about as large as the plain refit leaves it. A root
    # much further from the old curve is a spurious one.
    plain = rows(evaluate, np.array([guess[a][1] for a in names]) / v) - old
    if np.linalg.norm(miss) > 1.5 * np.linalg.norm(plain) + 0.5:
        return None
    return spec_at(res.x)


def _settled(report: FitReport) -> bool:
    return report.termination in _CONVERGED and not any(p.at_bound for p in report.parameters)


def _refit_data(start: Mapping[str, Any], data: Sequence[NkDataset], name: str,
                free: List[Parameter], hold: Sequence[str], lsq: Optional[Mapping[str, Any]]
                ) -> Tuple[Dict[str, Any], FitReport]:
    """``fit_dispersion``, taken up again from where it stopped, with bounds
    around the new values, while it stops early and still improves. An old fit
    of several overlapping oscillators can be further off than one round of
    bounds reaches."""
    new, report = fit_dispersion(start, data, free, lsq)
    if {"max_iterations", "max_evals"} & set(lsq or {}):
        return new, report  # the caller's budget is for one run
    for _ in range(_MAX_RESTARTS):
        if _settled(report):
            break
        again, second = fit_dispersion(
            new, data, _free_parameters(name, _scalars(new), hold, prior=False), lsq)
        gain = report.chi2_reduced - second.chi2_reduced
        if not gain >= 0.0:
            break
        done = gain <= 0.01 * report.chi2_reduced
        new, report = again, second
        if done:
            break
    return new, report


def _bound_notes(fit: Optional[FitReport], moved: Mapping[str, Tuple[float, float]]) -> List[str]:
    if fit is not None:
        at = [p.addr.split("].", 1)[1] for p in fit.parameters if p.at_bound]
    else:
        at = [a for a, (old, new) in moved.items()
              if min(abs(new / old - 1.0 / _BOUND_FACTOR), abs(new / old - _BOUND_FACTOR)) < 1e-4]
    return [f"{a} stopped at its bound, {moved[a][1] / moved[a][0]:.3g} times the old value"
            for a in at if a in moved]


def convert_kk(
    spec: SpecLike,
    mode: str,
    *,
    data: Sequence[NkDataset] = (),
    wavelengths: Optional[Any] = None,
    window: Optional[Tuple[float, float]] = None,
    sigma: Optional[Tuple[float, float]] = None,
    hold: Sequence[str] = (),
    lsq: Optional[Mapping[str, Any]] = None,
) -> KkConversion:
    """Convert a material spec from navette <= 0.12.3 to the corrected transform.

    ``mode`` is ``"keep"``, ``"refit_data"`` or ``"refit_curve"`` (see the
    module docs). ``spec`` is a ``TaucLorentz``, ``CodyLorentz``, ``UBF`` or
    ``BSplineEps`` spec, or an EMA or ``Roughness`` spec that nests one.

    ``refit_data`` needs ``data``: the measured constants of this material, as
    in :func:`navette.fit.fit_dispersion`. The other modes need ``wavelengths``
    or, failing that, ``window``, a range in nm that is sampled evenly.

    For ``refit_curve`` give the ``wavelengths`` of the original measurement,
    the ``sigma`` of n and k (1e-3 each by default) if the fit weighted them
    differently, and as
    ``hold`` the parameters it did not free. If that fit had converged, the
    result is then as good as a refit to the measurement: the corrected
    parameters are the ones the old fit would have answered with ``spec``. On
    another grid the error can be ten times larger or more. Outside the
    original range the old curve means nothing. If the old fit had not
    converged, ``notes`` says so and the result is a plain refit to the old
    curve.

    A refit frees the nonzero numbers of the Kramers-Kronig models, except a
    spline's energies, between a quarter and four times their value;
    ``refit_data`` goes on from the result with new bounds if it stops at one or
    runs out of iterations, unless ``lsq`` sets that budget. ``hold``
    names the ones to leave alone by their address below the material, with
    ``*`` as wildcard: ``"Eg"``, ``"osc[*].gamma"``, ``"host.epsilon_inf"``.

    The returned :class:`KkConversion` has the new ``spec``; the given one is
    not modified.
    """
    if mode not in MODES:
        raise ValueError(f"mode {mode!r}: use one of {MODES}")
    if mode == "refit_data" and sigma is not None:
        raise ValueError("refit_data takes sigma from the datasets")
    if mode == "keep" and (sigma is not None or hold or lsq):
        raise ValueError("keep moves no parameter; sigma, hold and lsq have no effect")
    if sigma is None:
        sigma = _SIGMA
    old = _plain_spec(spec)
    leaves = list(_kk_leaves(old))
    if not leaves:
        raise ValueError(f"{old['model']} does not use the Kramers-Kronig transform; "
                         f"only {KK_MODELS} need converting")
    if mode == "refit_data":
        if not data:
            raise ValueError("refit_data needs data: the measured optical constants")
        if window is not None or wavelengths is not None:
            raise ValueError("refit_data takes its wavelengths from the datasets")
        target = list(data)
    else:
        if data:
            raise ValueError(f"{mode} does not use data; did you mean refit_data?")
        if (window is None) == (wavelengths is None):
            raise ValueError(f"{mode} needs either wavelengths or window")
        if window is not None:
            if not 0.0 < window[0] < window[1]:
                raise ValueError("window is (shortest, longest) wavelength in nm")
            wl = np.linspace(window[0], window[1], _CURVE_POINTS)
        else:
            wl = np.array(wavelengths, dtype=np.float64)
        nk = legacy_kk_nk(old, wl)
        target = [NkDataset("curve", "material", wl, {"n": (nk.real, sigma[0]),
                                                      "k": (nk.imag, sigma[1])})]
    if mode == "keep":
        return KkConversion(mode, copy.deepcopy(old), residuals=_residuals(old, old, target))

    # An omitted epsilon_inf is 1, and has to exist to be fitted.
    start = copy.deepcopy(old)
    for path, _ in leaves:
        _get(start, path)["params"].setdefault("epsilon_inf", 1.0)

    if mode == "refit_curve" and leaves[0][0]:
        # Constituents one by one, each against its own old curve: a mixture
        # says little about a small fraction.
        new = copy.deepcopy(start)
        moved: Dict[str, Tuple[float, float]] = {}
        notes: List[str] = []
        methods = set()
        known = _scalars(start)
        for h in hold:
            if not any(_held(a, [h]) for a in known):
                raise ValueError(f"hold {h!r} matches none of {sorted(known)}")
        for path, _ in leaves:
            prefix = ".".join(str(p) for p in path if p != "params")
            leaf = _get(start, path)
            held = [a for a in _scalars(leaf) if _held(f"{prefix}.{a}", hold)]
            free = [a for a, (_, v) in _scalars(leaf).items() if v != 0.0 and a not in held]
            if not free:
                continue
            part = convert_kk(leaf, mode, wavelengths=wl, sigma=sigma, hold=held, lsq=lsq)
            _set(new, path, part.spec)
            moved.update({f"{prefix}.{a}": m for a, m in part.parameters.items()})
            notes += [f"{prefix}: {note}" for note in part.notes]
            methods.add(part.method)
        if not moved:
            raise ValueError("nothing to refit: every parameter is zero or held")
        method = methods.pop() if len(methods) == 1 else "mixed"
        return KkConversion(mode, new, moved, _residuals(old, new, target),
                            method=method, notes=notes)

    names = {d.material for d in target}
    if len(names) != 1:
        raise ValueError(f"data names several materials: {sorted(names)}")
    scalars = _scalars(start)
    name = names.pop()
    free = _free_parameters(name, scalars, hold, prior=mode == "refit_curve")
    if mode == "refit_data":
        new, report = _refit_data(start, target, name, free, hold, lsq)
    else:
        new, report = fit_dispersion(start, target, free, lsq)
    fit: Optional[FitReport] = report
    freed = [p.addr.split("].", 1)[1] for p in free if p.addr is not None]
    method = None
    notes = []
    if mode == "refit_curve":
        better = _at_old_optimum(start, new, freed, wl, sigma)
        method = "curve" if better is None else "optimum"
        if better is None:
            notes.append("the old fit was not at an optimum on these wavelengths, or held "
                         "parameters that are free here; expect a larger error")
        else:
            new, fit = better, None
    # "Stalled" is the usual end of a fit with nothing left to gain.
    if fit is not None and fit.termination not in (*_CONVERGED, "Stalled"):
        notes.append(f"the refit did not converge ({fit.termination})")
    after = _scalars(new)
    moved = {a: (scalars[a][1], after[a][1]) for a in freed}
    notes += _bound_notes(fit, moved)
    return KkConversion(mode, new, moved, _residuals(old, new, target), fit, method, notes)


# ---------------------------------------------------------------------------
# A saved program
# ---------------------------------------------------------------------------


#: The :func:`convert_kk` keywords each mode takes, ``data`` aside.
_OPTIONS = {
    "keep": {"wavelengths", "window"},
    "refit_data": {"hold", "lsq"},
    "refit_curve": {"wavelengths", "window", "sigma", "hold", "lsq"},
}


def convert_kk_document(
    document: Mapping[str, Any],
    modes: Union[str, Mapping[str, Union[str, Mapping[str, Any]]]],
    *,
    data: Sequence[NkDataset] = (),
    **options: Any,
) -> Tuple[Dict[str, Any], Dict[str, KkConversion]]:
    """Convert every affected material of a saved program or materials file.

    ``document`` is the parsed file (``json.loads``, ``yaml.safe_load``).
    ``modes`` is one mode for all, or a mapping from material to its mode; the
    mapping must name every affected material, because one left out would
    silently keep parameters that may need a refit. Materials go by their
    ``code``, or their ``name`` when they have none.

    ``options`` are the keywords of :func:`convert_kk`, used wherever a mode
    takes them. A material with its own writes them next to the mode::

        convert_kk_document(doc, {
            "TiO2": {"mode": "refit_curve", "wavelengths": wl, "hold": ["osc[*].gamma"]},
            "aSi": "keep",
        }, window=(300, 1200))

    ``refit_data`` uses the entries of ``data`` that name the material, and
    the document's own ``fit.nk_data`` when there are none. Start values and
    bounds in the ``fit`` section are updated for the parameters that moved: a
    ``value`` is replaced, a bound that the new value crosses is widened to it.
    A ``prior`` is left alone, since it may come from the literature, and named
    in the report's ``notes``.

    Returns the converted document and ``{material: KkConversion}``; the given
    document is not modified. The converted one is marked ``kk_transform: 2``,
    so that loading it does not warn; a document that has the mark is refused.
    """
    doc = _plain(document)
    if "kk_transform" in doc:
        raise ValueError("the document is marked 'kk_transform': its parameters already belong to "
                         "the corrected transform. Remove the key if that is wrong")
    sections = doc.get("sections", doc)
    materials = {m.get("code") or m["name"]: m for m in sections.get("materials", [])
                 if "model" in m and any(True for _ in _kk_leaves(m))}
    chosen = {name: modes for name in materials} if isinstance(modes, str) else dict(modes)
    if set(chosen) != set(materials):
        missing = sorted(set(materials) - set(chosen))
        extra = sorted(set(chosen) - set(materials))
        raise ValueError(f"modes must name the affected materials {sorted(materials)}"
                         + (f"; missing {missing}" if missing else "")
                         + (f"; not affected or unknown {extra}" if extra else ""))
    unknown = set(options) - _OPTIONS["refit_curve"]
    if unknown:
        raise TypeError(f"unknown options {sorted(unknown)}")
    fit_section = sections.get("fit") or {}

    reports: Dict[str, KkConversion] = {}
    for name, material in materials.items():
        own = chosen[name]
        own = {"mode": own} if isinstance(own, str) else dict(own)
        mode = own.pop("mode", None)
        if mode not in MODES:
            raise ValueError(f"material {name!r}: mode {mode!r}: use one of {MODES}")
        # A shared option yields to the material's own, and to the mode.
        shared = {k: v for k, v in options.items() if k in _OPTIONS[mode]}
        if {"wavelengths", "window"} & set(own):
            shared = {k: v for k, v in shared.items() if k not in ("wavelengths", "window")}
        mine: List[NkDataset] = []
        if mode == "refit_data":
            mine = [d for d in data if d.material == name]
            if not mine:
                default = fit_section.get("wavelengths")
                mine = [NkDataset.from_json(d if "wavelengths" in d or default is None
                                            else {**d, "wavelengths": default})
                        for d in fit_section.get("nk_data", []) if d["material"] == name]
            if not mine:
                raise ValueError(f"refit_data: no measured data for material {name!r}")
        report = convert_kk(
            {"model": material["model"], "params": material.get("params", {})}, mode,
            **{"data": mine, **shared, **own})
        material["params"] = copy.deepcopy(report.spec["params"])
        reports[name] = report
        for p in fit_section.get("parameters", []):
            addr = p.get("addr") or ""
            if p.get("select") and p.get("prior") is not None and report.parameters:
                report.notes.append(f"the fit section has a prior at {p['prior'][0]:.6g} on "
                                    f"{p['select']!r}; if that covers this material, check it")
            move = (report.parameters.get(addr[len(name) + 11:])
                    if addr.startswith(f"material[{name}].") else None)
            if move is None:
                continue
            if p.get("prior") is not None:
                report.notes.append(f"the fit section still has a prior at {p['prior'][0]:.6g} on "
                                    f"{addr}, now {move[1]:.6g}; a new fit is pulled towards it. "
                                    "Move it if it came from the old fit")
            if p.get("value") is not None:
                p["value"] = move[1]
            if p.get("lb") is not None:
                p["lb"] = min(p["lb"], move[1])
            if p.get("ub") is not None:
                p["ub"] = max(p["ub"], move[1])
    if materials:
        doc["kk_transform"] = KK_TRANSFORM
    return doc, reports
