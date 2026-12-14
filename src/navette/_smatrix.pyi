# SPDX-License-Identifier: MPL-2.0
# Type stubs for the compiled extension navette._smatrix
# (submodule of the aggregated navette._navette extension, built from
# rust/navette-py over the navette Rust crate).
#
# Wavelengths are nanometres, thicknesses nanometres. Every incidence angle
# names its unit: exactly one of `angles_deg=` / `angles_rad=` (or
# `angle_deg=` / `angle_rad=`), range-checked to [0, 90] deg / [0, pi/2] rad. The `n_stack_cache` buffers are wav-major flat:
# layer `j` at wavelength `i` lives at `i * n_layers + j`. `Solver.__init__` is
# the exception -- its `indices` is layer-major (`layer * n_wavs + wav`), which
# is what a C-contiguous `(n_layers, n_wavs)` array ravels to; the Rust side
# transposes it into the wav-major cache.
#
# Kept in sync with the PyO3 registration list by tools/check_pyi_sync.py.
from __future__ import annotations

from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
ComplexArray = npt.NDArray[np.complex128]
IntArray = npt.NDArray[np.int32]
BoolArray = npt.NDArray[np.bool_]

# ---------------------------------------------------------------------------
# Request bits
# ---------------------------------------------------------------------------
# `requested` is a bitmask over these. The helper builders below assemble the
# usual combinations; OR them directly for anything else. The returned dict of
# `Solver.solve` / `core_engine` carries one entry per requested channel.

# The observables needing the p-s coherency channel (C2). Bound, not copied:
# the `ScatterMatrix` door refuses these under FRONT_BLOCK on a flagged stack
# and must test the same bits the engine does.
NEEDS_CROSS: int

NREQ_P: int
NREQ_P_MB: int
NREQ_P_T: int
NREQ_P_A: int
NREQ_P_PHI: int
NREQ_P_MB_T: int
NREQ_P_MB_A: int
NREQ_P_TB: int
NREQ_P_RB: int
NREQ_P_AB: int
NREQ_P_MB_TB: int
NREQ_P_MB_RB: int
NREQ_P_MB_AB: int
NREQ_DPHI: int
NREQ_DGD: int
NREQ_DGDD: int
NREQ_DTOD: int
NREQ_DFOD: int

def solver_rt_request(pol: str) -> int: ...
def solver_ellipsometry_request(transmission: bool) -> int: ...
def solver_absorption_request() -> int: ...
def solver_amplitudes_request() -> int: ...
def solver_stokes_request(reflection: bool, transmission: bool) -> int: ...
def solver_dispersion_request(
    reflection: bool, transmission: bool, s_pol: bool, p_pol: bool
) -> int: ...
def solver_differential_phase_request(s_pol: bool, p_pol: bool) -> int: ...
def solver_energy_conservation(
    rs: FloatArray, rp: FloatArray, ts: FloatArray, tp: FloatArray
) -> FloatArray:
    """`max(|1 - Rs - Ts|, |1 - Rp - Tp|)` per grid point.

    One residual per point, maxed *over* the two polarizations -- not one
    row per polarization. The four inputs must share a shape, 1-D `(n,)` or
    2-D `(n_angles, n_wavs)`, and the result comes back in that same shape.
    """
    ...

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------

def w_function(q: complex, rough_type: int) -> complex:
    """Graded-interface form factor W(q) for roughness model `rough_type`.

    Covers the analytic profiles only -- 1 LINEAR, 2 STEP, 3 EXPONENTIAL,
    4 GAUSSIAN. Types 0 (NONE) and 5 (NEVOT_CROCE) return 1.0: this is *not*
    where Nevot-Croce is applied. Type 5 uses a separate pair of amplitude
    factors inside the interface builders, and carries a validity limit that
    `navette.structure.types.RoughnessType` documents.
    """
    ...

def redheffer_product_complex_field(
    r_a_front: complex, t_a_back: complex, t_a_fwd: complex, r_a_back: complex,
    r_b_front: complex, t_b_back: complex, t_b_fwd: complex, r_b_back: complex,
) -> tuple[complex, complex, complex, complex]: ...
def redheffer_product_real(
    ra_rf: float, ra_tb: float, ra_tf: float, ra_rb: float,
    rb_rf: float, rb_tb: float, rb_tf: float, rb_rb: float,
) -> tuple[float, float, float, float]: ...
def redheffer_product_cross(
    a_cf: complex, a_db: complex, a_df: complex, a_cb: complex,
    b_cf: complex, b_db: complex, b_df: complex, b_cb: complex,
) -> tuple[complex, complex, complex, complex]: ...
def solve_coherent_block_fields(
    start_idx: int,
    end_idx: int,
    n_stack: ComplexArray,
    d_stack: FloatArray,
    rough_vals: FloatArray,
    rough_types: IntArray,
    lam: float,
    nsin_fi: complex,
    pol: int,
) -> tuple[complex, complex, complex, complex, float, float, float, float]:
    """`(r_front, t_back, t_fwd, r_back, R_front, T_back, T_fwd, R_back)`."""
    ...

def core_engine(
    wavls: FloatArray,
    sin_theta_arr: FloatArray,
    n_layers: int,
    n_stack_cache: FloatArray,
    thicknesses: FloatArray,
    incoherent_flags: IntArray,
    rough_types: IntArray,
    rough_vals: FloatArray,
    coherence_mode: int,
    requested: int,
    *,
    cos_theta: FloatArray | None = ...,
) -> dict[str, Any]:
    """One-shot solve. `n_stack_cache` is the wav-major interleaved
    `[re, im]` index buffer. Prefer `Solver` when solving the same stack more
    than once — it keeps the index cache. Supply `cos_theta` alongside
    `sin_theta_arr` to preserve incidence precision near grazing."""
    ...

def needle_engine(
    wavls: FloatArray,
    sin_theta_arr: FloatArray,
    n_layers: int,
    n_stack_cache: FloatArray,
    thicknesses: FloatArray,
    rough_types: IntArray,
    rough_vals: FloatArray,
    needle_n_per_wav: ComplexArray,
    z_grid: FloatArray,
    requested: int,
    incoherent_flags: IntArray | None = ...,
    targets_r: FloatArray | None = ...,
    weights_r: FloatArray | None = ...,
    targets_t: FloatArray | None = ...,
    weights_t: FloatArray | None = ...,
    targets_a: FloatArray | None = ...,
    weights_a: FloatArray | None = ...,
    targets_phi: FloatArray | None = ...,
    weights_phi: FloatArray | None = ...,
    targets_tb: FloatArray | None = ...,
    weights_tb: FloatArray | None = ...,
    targets_rb: FloatArray | None = ...,
    weights_rb: FloatArray | None = ...,
    targets_ab: FloatArray | None = ...,
    weights_ab: FloatArray | None = ...,
    grads_r: FloatArray | None = ...,
    grads_t: FloatArray | None = ...,
    start_idx: int = ...,
    end_idx: int | None = ...,
    channel: int = ...,
    calc_s: bool = ...,
    calc_p: bool = ...,
    host_mask: BoolArray | None = ...,
    *,
    cos_theta: FloatArray | None = ...,
) -> dict[str, Any]: ...
def scan_landscape(
    n_stack: ComplexArray,
    thicknesses: FloatArray,
    rough_types: IntArray,
    rough_vals: FloatArray,
    lam: float,
    pol: int,
    real_min: float,
    real_max: float,
    imag_min: float,
    imag_max: float,
    points_real: int,
    points_imag: int,
) -> tuple[list[float], list[float], FloatArray]:
    """`(real_vals, imag_vals, landscape)` for an eigenmode search."""
    ...

def find_local_minima(
    landscape: FloatArray,
    real_vals: Sequence[float],
    imag_vals: Sequence[float],
    median_factor: float,
) -> list[tuple[float, float]]: ...
def nelder_mead(
    n_stack: ComplexArray,
    thicknesses: FloatArray,
    rough_types: IntArray,
    rough_vals: FloatArray,
    lam: float,
    pol: int,
    x0: tuple[float, float],
    step: float,
    tol: float,
    max_iter: int,
) -> tuple[float, float, float]:
    """`(n_eff_real, n_eff_imag, residual)`."""
    ...

def field_profile(
    n_stack: ComplexArray,
    thicknesses: FloatArray,
    rough_types: IntArray,
    rough_vals: FloatArray,
    lam: float,
    n_eff: complex,
    pol: int,
    points_per_layer: int,
) -> tuple[list[float], list[float], list[float], list[float], list[complex]]: ...

# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------

class Solver:
    """A stack, held so it can be solved repeatedly without rebuilding the
    index cache.

    `indices` is layer-major flat (`layer * n_wavs + wav`), i.e. exactly a
    C-contiguous `(n_layers, n_wavs)` array raveled.
    """

    def __init__(
        self,
        wavelengths: FloatArray,
        indices: ComplexArray,
        n_layers: int,
        thicknesses: FloatArray | None = ...,
        incoherent_flags: IntArray | None = ...,
        roughness_types: IntArray | None = ...,
        roughness_values: FloatArray | None = ...,
        coherence_mode: int = ...,
        roughness_cap: float = ...,
        *,
        angles_deg: FloatArray | None = ...,
        angles_rad: FloatArray | None = ...,
    ) -> None: ...
    @property
    def roughness_cap(self) -> float:
        """Each interface is solved with `min(sigma, d / roughness_cap)` over
        the films touching it; 0 is off. Default 2.0."""
        ...
    @property
    def n_angles(self) -> int: ...
    @property
    def sin_theta(self) -> FloatArray:
        """The sines of the incidence grid, exactly as the solve uses them."""
        ...
    @property
    def n_wavs(self) -> int: ...
    def solve(self, requested: int) -> dict[str, Any]:
        """One entry per channel in the `requested` bitmask."""
        ...

    def landscape(
        self,
        real_range: tuple[float, float],
        imag_range: tuple[float, float],
        points_real: int,
        points_imag: int,
        pol: int,
        wavelength: float | None = ...,
        wav_index: int | None = ...,
    ) -> tuple[list[float], list[float], list[float]]: ...
    def refine_mode(
        self,
        guess: complex,
        pol: int,
        wavelength: float | None = ...,
        wav_index: int | None = ...,
        step: float = ...,
        tol: float = ...,
        max_iter: int = ...,
    ) -> tuple[complex, float]: ...
    def find_eigenmodes(
        self,
        real_range: tuple[float, float],
        imag_range: tuple[float, float],
        points: tuple[int, int] = ...,
        median_factor: float = ...,
        refine: bool = ...,
        pol: int = ...,
        wavelength: float | None = ...,
        wav_index: int | None = ...,
    ) -> list[complex]: ...
    def field_profile(
        self,
        n_eff: complex,
        pol: int,
        wavelength: float | None = ...,
        wav_index: int | None = ...,
        points_per_layer: int = ...,
    ) -> tuple[list[float], list[float], list[float], list[float], list[complex]]: ...
    def needle_gradient(
        self,
        needle_n_per_wav: ComplexArray,
        z_grid: FloatArray,
        requested: int,
        incoherent_flags: IntArray | None = ...,
        targets_r: FloatArray | None = ...,
        weights_r: FloatArray | None = ...,
        targets_t: FloatArray | None = ...,
        weights_t: FloatArray | None = ...,
        targets_a: FloatArray | None = ...,
        weights_a: FloatArray | None = ...,
        targets_phi: FloatArray | None = ...,
        weights_phi: FloatArray | None = ...,
        targets_tb: FloatArray | None = ...,
        weights_tb: FloatArray | None = ...,
        targets_rb: FloatArray | None = ...,
        weights_rb: FloatArray | None = ...,
        targets_ab: FloatArray | None = ...,
        weights_ab: FloatArray | None = ...,
        grads_r: FloatArray | None = ...,
        grads_t: FloatArray | None = ...,
        start_idx: int = ...,
        end_idx: int | None = ...,
        channel: int = ...,
        calc_s: bool = ...,
        calc_p: bool = ...,
        host_mask: BoolArray | None = ...,
        gain_shift_phi: float = ...,
    ) -> dict[str, Any]: ...

# ---------------------------------------------------------------------------
# Merit
# ---------------------------------------------------------------------------

class SimCurves:
    """Simulated curves on one (angle, wavelength) grid, keyed by curve id.

    `total_d` / `n_front` / `n_back` feed the differential-phase reference;
    the indices take a float (length-1 broadcast) or a per-wavelength array
    (PD2); leaving them at their defaults reproduces absolute phase
    bit-for-bit.
    """

    def __init__(
        self,
        wavelengths: FloatArray,
        total_d: float = ...,
        n_front: float | FloatArray = ...,
        n_back: float | FloatArray = ...,
        *,
        angles_deg: FloatArray | None = ...,
        angles_rad: FloatArray | None = ...,
    ) -> None: ...
    def set_curve(self, curve_id: str, values: FloatArray) -> None: ...
    def set_complex(self, curve_id: str, values: ComplexArray) -> None: ...

class MeritSpec:
    """Compiled merit: keys (angle, curve) plus the targets hung off them."""

    def __init__(self) -> None: ...
    def add_key(
        self, curve_id: str, *, angle_deg: float | None = ..., angle_rad: float | None = ...
    ) -> int: ...
    def add_target(
        self,
        key_idx: int,
        wavelengths: FloatArray,
        normalized: FloatArray,
        tolerances: FloatArray,
        kind: str,
        transform: str,
        norm_factor: float,
        band: FloatArray | None = ...,
        phase: bool = ...,
        differential_passes: float | None = ...,
        weight: float = ...,
        count_norm: float | None = ...,
        integral: bool = ...,
        retardance: bool = ...,
        ratio: Literal["s/p", "p/s", "diattenuation", "psi_r", "psi_t"] | None = ...,
        dispersion: Literal[1, 2, 3, 4] | None = ...,
        stokes: Literal["s0", "s1", "s2", "s3", "dop"] | None = ...,
        stokes_input: tuple[float, float, float] | None = ...,
        point_weights: FloatArray | None = ...,
    ) -> None: ...
    def merit(self, sim: SimCurves, missing_penalty: float) -> float: ...
    def residuals(self, sim: SimCurves) -> FloatArray: ...
    def n_residuals(self) -> int: ...

class WeightProfile:
    """A weight over a target's axis: nm for spectral, degrees for angular."""

    @staticmethod
    def constant(value: float) -> WeightProfile: ...
    @staticmethod
    def ramp(lo: float, hi: float, w_lo: float, w_hi: float) -> WeightProfile: ...
    @staticmethod
    def gaussian(center: float, fwhm: float, peak: float, base: float = ...) -> WeightProfile: ...
    @staticmethod
    def bands(bands: list[tuple[float, float, float]], outside: float = ...) -> WeightProfile: ...
    @staticmethod
    def table(x: list[float], w: list[float], interp: str = ...) -> WeightProfile: ...
    @staticmethod
    def product(*factors: WeightProfile) -> WeightProfile: ...
    @staticmethod
    def from_json(text: str) -> WeightProfile: ...
    def evaluate(self, x: FloatArray) -> FloatArray: ...
    def to_json(self) -> str: ...

def compile_merit_spec(request_json: str) -> MeritSpec:
    """Compile TargetSet JSON, including color demands.

    Color illuminants accept CIE names such as `A`, `D65`, and `FL2`,
    using the 1 nm grid when available. Named observers are `1931_2deg`,
    `1964_10deg`, `2006_2deg`, and `2006_10deg`. Both accept explicit
    tables. `reference_illuminant` accepts the same names and tables as
    `illuminant`.

    Color Channels accept `tolerances` as a positive scalar or an array of
    positive scales with null for ignored channels. Named distances accept
    a scalar `tolerance`. DeltaE2000 also accepts `kL`, `kC`, and `kH`.
    `uv76` takes a [u′, v′] reference and supports Channels and DeltaUV.
    DeltaXY needs XyY and measures x, y distance with Y ignored.
    DeltaAB, DeltaE76, and DeltaE2000 accept Lab and LCh.
    Named distances accept a nonnegative `within` radius. References
    may be `"white"` with DeltaAB, DeltaXY, uv76, or Channels with the appropriate
    lightness and undefined hue channels ignored. Only uv76 and XyY
    white references accept an alternate `reference_illuminant`.
    """
    ...
def reference_rotation(
    wavelengths: FloatArray,
    n_inc: float | FloatArray = ...,
    total_d: float = ...,
    passes: float = ...,
    *,
    angle_deg: float | None = ...,
    angle_rad: float | None = ...,
) -> ComplexArray:
    """`exp(-i * passes * k * D * cos)` per wavelength — the differential-phase
    reference."""
    ...

def rotate_rows(rows: Sequence[complex], rot: Sequence[complex]) -> list[complex]: ...
def build_needle_targets(
    spec: MeritSpec,
    wavelengths: FloatArray,
    sim: SimCurves | None = ...,
    *,
    angles_deg: FloatArray | None = ...,
    angles_rad: FloatArray | None = ...,
) -> dict[str, Any]:
    """Per-channel `targets`/`weights` surfaces for `needle_gradient`.

    Returns `{"s": branch, "p": branch}`; feed `"s"` to
    `needle_gradient(pol="s")` and `"p"` to `pol="p"`. Each branch holds
    `r`/`t`/`a`/`rb`/`tb`/`ab` and `phi0..phi3` pairs (`phi*` with a
    `gain_shift`) plus the colour buckets `grads_r`/`grads_t`. Summed over
    both branches and the spectral points, the needle P is the merit's
    slope `dM/dδ`.
    """
    ...

# ---------------------------------------------------------------------------
# Synthesis pipeline
# ---------------------------------------------------------------------------

class LayerSpec:
    def __init__(
        self,
        material: str,
        nk: ComplexArray,
        thickness: float,
        coherent: bool = ...,
        rough_type: int = ...,
        rough_val: float = ...,
        optimize: bool = ...,
        needle: bool = ...,
        label: str | None = ...,
    ) -> None: ...
    @property
    def material(self) -> str: ...
    @property
    def nk(self) -> ComplexArray: ...
    @property
    def thickness(self) -> float: ...
    @property
    def coherent(self) -> bool: ...
    @property
    def rough_type(self) -> int: ...
    @property
    def rough_val(self) -> float: ...
    @property
    def optimize(self) -> bool: ...
    @property
    def needle(self) -> bool: ...
    @property
    def label(self) -> str | None:
        """The pool material this film is made of, or ``None``."""

class DesignStack:
    """Ambient / films / substrate, with the film edits synthesis performs."""

    def __init__(
        self, ambient: LayerSpec, substrate: LayerSpec, films: Sequence[LayerSpec]
    ) -> None: ...
    @staticmethod
    def from_design(
        ambient: LayerSpec,
        substrate: LayerSpec,
        films: Sequence[Any],
        nk: Mapping[str, ComplexArray],
        groups: Mapping[str, Any],
        wavelengths: FloatArray,
        background: Sequence[str] | None = ...,
    ) -> DesignStack: ...
    @staticmethod
    def design_from_config(
        request_json: str, wavelengths: FloatArray
    ) -> tuple[DesignStack, list[LayerSpec]]: ...
    def film_count(self) -> int: ...
    def total_thickness(self) -> float: ...
    def coating_thickness(self) -> float: ...
    def films(self) -> list[dict[str, Any]]: ...
    def interlayers(self) -> list[dict[str, Any]]: ...
    def to_dict(self) -> dict[str, Any]: ...
    def set_thickness(self, film_idx: int, thickness: float) -> None: ...
    def insert_needle_seed(
        self, film_idx: int, depth_into_layer_nm: float, seed: LayerSpec
    ) -> None: ...
    def insert_film_at_boundary(self, row: int, film: LayerSpec) -> None: ...
    def merge_adjacent(self) -> int: ...
    def remove_film(self, film_idx: int) -> LayerSpec: ...
    def clamp_all(self, min_nm: float, max_nm: float) -> tuple[int, int]: ...
    @property
    def roughness_cap(self) -> float:
        """Each interface is solved with `min(sigma, d / roughness_cap)` over
        the films touching it; 0 is off. Default 2.0. The films keep their
        stored roughness."""
        ...
    @roughness_cap.setter
    def roughness_cap(self, ratio: float) -> None: ...

class LmConfig:
    """Levenberg-Marquardt settings. `backend` selects the solver;
    `available_lsq_backends()` lists what this build carries. `opt-basin` adds
    `basin_lm_qr` and `basin_trf`.

    A report's `termination` is one of: converged -- `Gradient`, `Step`,
    `Cost`, `Converged`, `NoFreeParameters`; budget -- `MaxIterations`,
    `MaxEvaluations`; no progress -- `Stalled`, `StuckAtBound` (an unbounded
    backend saturated at a bound it should leave)."""

    def __init__(
        self,
        max_iterations: int = ...,
        max_evals: int = ...,
        ftol: float = ...,
        xtol: float = ...,
        gtol: float = ...,
        lambda_init: float = ...,
        lambda_up: float = ...,
        lambda_down: float = ...,
        damping: str = ...,
        gtol_scale_invariant: bool = ...,
        jacobian: str = ...,
        backend: str = ...,
    ) -> None: ...

class PipelineConfig:
    """Loop-control parameters for ``NeedlePipeline``.

    ``inflate_rollback=True`` discards an inflate step whose
    post-reoptimization merit exceeds the pre-inflate baseline
    (``mf_after_cleanup`` or ``mf_after_needle`` when cleanup is off),
    so the next macro-cycle starts from the pre-inflate stack.

    ``keep_best=True`` (default) returns the design of the macro-cycle
    with the lowest ``mf_end``; ``keep_best=False`` returns the last
    cycle's design. The search is identical either way. The result reports
    ``best_cycle`` (lowest ``mf_end``) and ``returned_cycle`` (the design
    that came back) in both modes.

    ``return_both=True`` also returns the design ``keep_best`` did not
    pick, given the same final polish, as ``result["alternate"]`` (a dict
    with ``cycle``, ``final_mf``, ``final_layer_count``,
    ``final_coating_thickness_nm``, ``stack`` and, when clamps ran,
    ``clamp_report``). It is ``None`` when the best cycle is the last one.
    """

    def __init__(
        self,
        max_film_layers: int = ...,
        max_total_thickness_nm: float = ...,
        max_macro_cycles: int = ...,
        merit_target: float = ...,
        clamp_min_nm: float = ...,
        clamp_max_nm: float = ...,
        needles_per_cycle: int = ...,
        enable_cleanup: bool = ...,
        cleanup_min_nm: float | None = ...,
        cleanup_max_removals: int | None = ...,
        enable_inflate: bool = ...,
        inflate_addon_qwot: float = ...,
        inflate_reference_wl: float = ...,
        inflate_max_layers: int | None = ...,
        stagnation_window: int = ...,
        stagnation_gradient_tol: float = ...,
        stagnation_oscillation_ratio: float = ...,
        stagnation_divergence_count: int = ...,
        thin_layer_policy: str = ...,
        inflate_rollback: bool = ...,
        keep_best: bool = ...,
        return_both: bool = ...,
    ) -> None: ...

class NeedleCycleConfig:
    """Inner insertion-loop knobs.

    `record_timing=True` adds a `timing` dict to every `needle_results`
    record: wall seconds in `refold`, `scan`, `merit` and `lm` for that
    insertion, plus `initial_lm` (the pass's opening optimization, on its
    first record only). Off (the default), no clock is read and the records
    carry no `timing` key; on or off, the run itself is bit-identical.

    `boundary_needles=True` also scans every span boundary, the outer
    edges included: a needle there is a new film between two layers. Its
    index must differ from both neighbours', every neighbouring needle
    host must accept it under the insertion rules, and on an outer edge it
    must be on that edge's list. Such insertions carry `boundary: True`.
    A boundary on a rough interface is not scored by P, which cannot see
    the jump a film slipped into a rough interface makes: the merit is
    evaluated with the needle in place at its start thickness
    `max(needle_seed_thickness_nm, roughness_cap * sigma)`, and the needle
    goes in at that thickness. Such a record has `best_p: None` and the
    measured gain as `predicted_improvement`. Every insertion record
    carries `seed_nm`, the thickness the needle went in at.
    Off (the default), the run is exactly what it was. Flat runs only: a
    multi-environment run refuses it.
    """

    def __init__(
        self,
        max_needles: int = ...,
        convergence_threshold: float = ...,
        needle_seed_thickness_nm: float = ...,
        scan_step_nm: float = ...,
        refold_per_cycle: bool = ...,
        record_timing: bool = ...,
        boundary_needles: bool = ...,
    ) -> None: ...

class SmatrixContext:
    """A merit spec bound to a grid — simulate, score, or optimize a stack
    against it."""

    def __init__(
        self,
        spec: MeritSpec,
        wavelengths: FloatArray,
        clamp_min: float = ...,
        clamp_max: float = ...,
        lm: LmConfig | None = ...,
        thin_layer_policy: str = ...,
        *,
        angles_deg: FloatArray | None = ...,
        angles_rad: FloatArray | None = ...,
    ) -> None: ...
    def simulate(self, stack: DesignStack) -> SimCurves: ...
    def evaluate_merit(self, stack: DesignStack) -> float: ...
    def refine_thicknesses(self, stack: DesignStack) -> float: ...
    def refine_thicknesses_report(
        self, stack: DesignStack
    ) -> tuple[float, dict[str, Any] | None]: ...

class NeedlePipeline:
    """Needle synthesis over a material pool (`None`: the stack's layers'
    own materials). `insert_rules` ({host label: [needle labels]}),
    `outer` and `inner` (allowed edge materials) take pool labels;
    `seed_edges` (nm) puts a film of the list's first material on an edge
    off its list instead of refusing. `run` reports through `callback`,
    which may abort by raising."""

    def __init__(
        self,
        stack: DesignStack,
        spec: MeritSpec,
        wavelengths: FloatArray,
        materials: Sequence[LayerSpec] | None = ...,
        pipeline_config: PipelineConfig | None = ...,
        needle_config: NeedleCycleConfig | None = ...,
        lm: LmConfig | None = ...,
        insert_rules: Mapping[str, Sequence[str]] | None = ...,
        outer: Sequence[str] | None = ...,
        inner: Sequence[str] | None = ...,
        seed_edges: float | None = ...,
        *,
        angles_deg: FloatArray | None = ...,
        angles_rad: FloatArray | None = ...,
    ) -> None: ...
    def run(self, callback: Callable[..., Any] | None = ...) -> dict[str, Any]: ...

def available_lsq_backends() -> list[str]:
    """Backends this build carries: always `builtin` and `trf`, plus
    `minpack_lm` / `argmin_*` when their cargo features are on."""
    ...

def assemble_design(
    ambient_nk: Sequence[complex],
    ambient_name: str,
    substrate_nk: Sequence[complex],
    substrate_name: str,
    films: Sequence[Any],
    groups: Mapping[str, Any],
    materials: Sequence[tuple[str, Sequence[complex]]] | None,
    wavelengths: FloatArray,
) -> tuple[DesignStack, list[LayerSpec]]: ...
def run_design(
    ambient_nk: Sequence[complex],
    ambient_name: str,
    substrate_nk: Sequence[complex],
    substrate_name: str,
    films: Sequence[Any],
    groups: Mapping[str, Any],
    materials: Sequence[tuple[str, Sequence[complex]]] | None,
    wavelengths: FloatArray,
    spec: MeritSpec,
    pipeline_config: PipelineConfig | None = ...,
    needle_config: NeedleCycleConfig | None = ...,
    lm: LmConfig | None = ...,
    callback: Callable[..., Any] | None = ...,
    insert_rules: Mapping[str, Sequence[str]] | None = ...,
    outer: Sequence[str] | None = ...,
    inner: Sequence[str] | None = ...,
    seed_edges: float | None = ...,
    *,
    angles_deg: FloatArray | None = ...,
    angles_rad: FloatArray | None = ...,
    thickness_bounds: Mapping[str, tuple[float, float]] | None = ...,
) -> dict[str, Any]: ...
def run_design_environments(
    request_json: str,
    wavelengths: FloatArray,
    spec: MeritSpec,
    pipeline_config: PipelineConfig | None = ...,
    needle_config: NeedleCycleConfig | None = ...,
    lm: LmConfig | None = ...,
    callback: Callable[..., Any] | None = ...,
    *,
    angles_deg: FloatArray | None = ...,
    angles_rad: FloatArray | None = ...,
) -> dict[str, Any]: ...
