# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MPL-2.0
"""The needle-run fingerprint pin (ground rule 5 / R1, F0.1).

Until this file existed there was no in-tree test that pinned a bit-exact
needle run: the coverage was spread over ``validation/review/*.py`` and a
scratchpad harness outside the repo. This pin is committed BEFORE the
first line of ``DesignStack`` changes, so every later "fingerprint
unmoved" claim names a test that lives in the tree (F0.1, ground rule 5).

The run is deterministic by construction: fixed design, fixed targets,
fixed needle materials, no error groups (so `from_design` expands
deterministically), a deterministic P-function scan and deterministic LM.
The double-run assertion proves that at pin time; the recorded digest is
what every later item in the plan must hold.

Recorded at 0.6.32 (``72a2d4d``, release build, before F0.1).

Platform-keyed digests (amendment 3, C1; probe run 34770933572). The
run's float values come from the Rust LM trajectory; libm
``exp``/``cos``/``powf`` differ per platform by design (each within its
ulp contract), and ``float.hex()`` is exact and bit-for-bit determined
by the value, so the digest moves exactly when the trajectory's values
move ON THAT PLATFORM. A digest recorded on one platform does not
constrain another.

Provenance per entry: (tree commit, runner image / OS, toolchain, build
profile). Both recorded at the 0.6.32 tree, on release builds:
- Windows: ``8a0ea5c``, windows-latest (= windows-2025), MSVC.
- Linux: ``8a0ea5c``, ubuntu-latest (= ubuntu-24.04), GCC - read from
  the probe run's printed digest, then confirmed bit-identical at the
  0.6.42 tip (run 34749211804): the whole series moved neither.

Adding a platform to the CI matrix requires recording its digest at the
current tree first; the skip below names that. A digest that moves with
an unchanged tree is an environment move (e.g. a runner image rotation
shifting libm): re-record it with a provenance note in the commit
message - a gate move, not a code move, and it never travels silently
(ground rule 5, cross-platform sentence).
"""

import hashlib
import platform

import numpy as np
import pytest

from navette.spectralweave.target import TargetCollection, SpectralTarget, AngularTarget
from navette.synthesis.pipeline import run_needle

WL = np.linspace(450.0, 750.0, 31)
ANGS = [0.0, 30.0]

# air | H 100 | L 80 | H 150 | glass  -- constant-index, roughness-free.
_N_H = 2.35 + 0.01j
_N_L = 1.46 + 0.0j
_N_SUB = 1.52 + 0.0j

LAYERS = [
    (np.full(WL.shape, _N_H), 100.0),
    (np.full(WL.shape, _N_L), 80.0),
    (np.full(WL.shape, _N_H), 150.0),
]
NAMES = ["film0", "film1", "film2"]
# The needle pool: the films' own two materials, so every film accepts
# the other one, and every needle is a film that accepts needles.
MATERIALS = {
    "H": np.full(WL.shape, _N_H),
    "L": np.full(WL.shape, _N_L),
}


def _targets():
    # Satisfiable mix: spectral exact + integral band + angular exact.
    tc = TargetCollection()
    tc.add(SpectralTarget(WL, np.full(31, 0.15), np.full(31, 0.02),
                          "s", "R", kind="e", weight=2.0, angle_deg=0.0))
    tc.add(SpectralTarget(WL, np.full(31, 0.85), np.full(31, 0.10),
                          "s", "T", kind="a", integral=True,
                          weight=3.0, angle_deg=0.0))
    tc.add(AngularTarget(600.0, np.array([0.0]),
                         np.array([0.05]), "p", "R", kind="e",
                         normalize_count=True, angles_deg=np.array([0.0])))
    return tc


def _cfg():
    from navette._smatrix import PipelineConfig
    return PipelineConfig(max_macro_cycles=3, needles_per_cycle=2,
                          enable_cleanup=True, enable_inflate=True,
                          stagnation_window=100)


def _canon(obj):
    """Recursively render floats bit-exactly (hex) for hashing."""
    if isinstance(obj, bool) or isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj.hex()
    if isinstance(obj, complex):
        return [obj.real.hex(), obj.imag.hex()]
    if isinstance(obj, dict):
        return {str(k): _canon(obj[k]) for k in sorted(obj, key=str)}
    if isinstance(obj, (list, tuple)):
        return [_canon(v) for v in obj]
    if isinstance(obj, str):
        return obj
    if obj is None:
        return None
    return repr(obj)


def _digest(res):
    payload = {
        "termination": res["termination"],
        "final_mf": res["final_mf"],
        "final_layer_count": res["final_layer_count"],
        "final_total_thickness_nm": res["final_coating_thickness_nm"],
        "stagnation_detail": res["stagnation_detail"],
        "phases": res["phases"],
        "stack": res["stack"].to_dict(),
    }
    # F0.2 licence item 6 (B4): phase dicts may gain a clamp_report key
    # when a clamp pass removed or capped something - licensed reporting
    # of removals that happened silently at 0.6.32. The pin is a
    # TRAJECTORY fingerprint: it strips that one key so a licensed report
    # cannot move it, which is also what makes the pin prove the
    # trajectory itself is bit-identical across F0.2. The report's own
    # behaviour is pinned by its deletion-report twin, not by this file.
    # Insertion records gained `boundary` with boundary needles (always
    # False here: the option is off); stripping it keeps the pin a
    # trajectory fingerprint, and the recorded digests stand. The key's
    # own behaviour is pinned by test_boundary_needles.py. `seed_nm` (the
    # thickness the needle went in at) is the seed thickness here, and
    # stripped for the same reason. Films gained `label` (W7: a needle's
    # pool label, `None` for these freely named films), stripped too.
    # Phases gained `inflate_rolled_back` (issue #6: always False here,
    # rollback is off), stripped for the same reason.
    payload = _strip_keys(payload, {"clamp_report", "boundary", "seed_nm", "label",
                                    "inflate_rolled_back"})
    # D7 renamed the thickness keys to say coating (same values: these
    # stacks have no incoherent film). Hashing them under the names the
    # digests were recorded with keeps the pin a trajectory fingerprint.
    payload = _rename_keys(payload, {
        "coating_thickness_nm": "total_thickness_nm",
        "coating_thickness_before": "total_thickness_before",
        "coating_thickness_after": "total_thickness_after",
    })
    blob = repr(_canon(payload)).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _rename_keys(obj, names):
    if isinstance(obj, dict):
        return {names.get(k, k): _rename_keys(v, names) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rename_keys(v, names) for v in obj]
    return obj


def _strip_keys(obj, drop):
    if isinstance(obj, dict):
        return {k: _strip_keys(v, drop) for k, v in obj.items() if k not in drop}
    if isinstance(obj, list):
        return [_strip_keys(v, drop) for v in obj]
    return obj


# Recorded on the 0.6.32 release build BEFORE F0.1 touched DesignStack.
# Placeholder on first run; the value below is what F0.1 and every later
# item must reproduce bit-exactly.
#
# Re-recorded (Windows) for the needle material pool, a deliberate
# trajectory change: a needle is now a film of its own that accepts
# needles (cycle 2 inserts H into an earlier L needle), needles are named
# "<label>#<n>", and touching layers of one index merge whatever their
# names.
#
# Re-recorded (Windows) when synthesis Ts/Tp moved from the backward
# channel |t_back|^2 Re(y0)/Re(y_exit) to the forward one the engine
# reports, |t_fwd|^2 Re(y_exit)/Re(y0). Equal in exact arithmetic on this
# transparent substrate, not in the last bits; into an absorbing substrate
# the backward one was wrong.
#
# Linux re-read for both changes at once from CI run 40737848279
# (``4c2d969``, ubuntu-24.04, release build; the python and the
# dependency-floors jobs printed the same digest).
#
# Re-recorded (Windows) for the polarization-correct needle fold (W1): the
# fold now has one branch per polarization, an s or p demand folding at
# twice its weight on its own branch where it used to fold at its weight
# on both. At normal incidence that is the same sum in exact arithmetic,
# not in the last bits of the predicted gains the phases record.
#
# Linux re-read for W1 from CI run 43078666530 (``d93c93c``, ubuntu-24.04,
# release build; the python and the dependency-floors jobs printed the
# same digest, as has every run of this branch since the retardance
# targets, so the later work moved it no more than it moved Windows).
#
# Re-recorded (Windows) for keep-best (issue #6): this run's three cycles
# diverge (mf_end 29666 -> 95002 -> 118755, unchanged), and the pipeline
# now returns the cycle-1 design (final_mf 29666.49, 5 layers) instead of
# the diverged cycle-3 one. The phases are bit-identical; only the
# returned design and the final numbers moved.
#
# Linux re-read for keep-best from CI run 48967256904 (``c88d5b9``,
# ubuntu-24.04, release build; the python and the dependency-floors jobs
# printed the same digest).
# Both re-recorded for issue #5 Phase 2: bounded `auto` now uses raw
# tolerances for the spectral R and T demands, changing the trajectory.
# Linux from CI run 49060010121 (``45c1a3e``, ubuntu-24.04; the python and
# the dependency-floors jobs printed the same digest).
# Re-recorded (Windows) for 0.12.1: the 4-wide AVX2+FMA kernel (B2) and the
# s_left reuse (B1) move the last bits. Same design as 0.12.0 (5 layers,
# 1100.4845953425197 nm, final_mf 687.9059690555 to 1e-14 relative).
# Linux from CI run 49141004209 (``6ea46f5``, ubuntu-24.04; the python and
# the dependency-floors jobs printed the same digest).
RECORDED_DIGESTS = {
    "Windows": "49fe548b10b9c842ab55b8d954ba81032d7312a0a940204397f85550e8dc2e8b",
    "Linux": "5d363788a0cd6046191b3b32bd864f7c31eaa5bb799ec1710561b846ef813cba",
}
DIGEST = RECORDED_DIGESTS.get(platform.system())


def test_needle_run_is_deterministic_and_matches_the_recorded_digest():
    if DIGEST is None:
        pytest.skip(
            f"no recorded needle digest for {platform.system()} - "
            "record one at the current tree before gating it (amendment 3, C1)"
        )
    res1 = run_needle(LAYERS, _targets(), WL, MATERIALS,
                      pipeline_config=_cfg(), names=NAMES, angles_deg=ANGS)
    res2 = run_needle(LAYERS, _targets(), WL, MATERIALS,
                      pipeline_config=_cfg(), names=NAMES, angles_deg=ANGS)
    d1, d2 = _digest(res1), _digest(res2)
    # Determinism first: two runs of the same inputs, one digest. If this
    # fails the pin is measuring noise, and the recorded value is void.
    assert d1 == d2, "needle run is not deterministic - pin is void"
    assert d1 == DIGEST, (
        f"needle fingerprint moved on {platform.system()}: "
        f"recorded {DIGEST}, got {d1}"
    )


def test_needle_run_shape():
    # Sanity on the pin's problem: the run must actually exercise the
    # machinery the fingerprint is supposed to cover (insertions happened,
    # cleanup ran, more than one macro cycle).
    res = run_needle(LAYERS, _targets(), WL, MATERIALS,
                     pipeline_config=_cfg(), names=NAMES, angles_deg=ANGS)
    assert len(res["phases"]) == 3
    assert any(p["needle_results"] for p in res["phases"]), (
        "the pin must cover needle insertions - this design inserts nothing"
    )
    films = res["stack"].films()
    assert len(films) == res["final_layer_count"]
