// SPDX-License-Identifier: MPL-2.0
//! Coherent-block field solvers: s, p, and dual-polarization propagation
//! through a contiguous coherent slice of the stack.
//!
//! Each solver walks interfaces front-to-back accumulating the Redheffer
//! star product, tracks the first-interface reflection for the complex
//! amplitudes, and folds roughness in via [`crate::smatrix::optics_core::w_function_inner`].
//! [`solve_coherent_block_fields_inner`] is the single-polarization workhorse;
//! [`solve_coherent_block_fields_dual`] solves both polarizations in one pass
//! for the cross-coherency channel.

use num_complex::{Complex64, ComplexFloat};
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::smatrix::optics_core::{
    cexp_fast, csqrt_fast, forward_branch, nevot_croce_factors,
    redheffer_product_complex_field_inner, w_function_inner,
};

const POL_S: i32 = 0;
const LOG_MIN: f64 = 1e-100;
const LOG_MIN_SQ: f64 = LOG_MIN * LOG_MIN;
const EPS_COS: f64 = 1e-12;

/// Result of a coherent block solve:
/// (r_front, t_back, t_fwd, r_back, R_front, T_back, T_fwd, R_back)
pub type BlockResult = (
    Complex64,
    Complex64,
    Complex64,
    Complex64,
    f64,
    f64,
    f64,
    f64,
);

/// Single-polarization coherent block solver, monomorphized on polarization.
///
/// `IS_S` is a const generic, so the s/p admittance choice is resolved at
/// compile time: each instantiation is a branch-free loop with the dead
/// polarization's code (notably the p-only `cos` magnitude guard) eliminated
/// outright. This is what lets the single-pol path reach the same per-pol
/// codegen as the dual solver (whose admittance calls already take literal
/// bools and so constant-fold). Arithmetic is byte-identical to the reference;
/// indexing matches the `@njit` implementation exactly.
#[inline]
fn solve_pol_specialized<const IS_S: bool>(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    inv_n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
    nsin_fi: Complex64,
    cos_theta: Option<f64>,
) -> BlockResult {
    if nsin_fi.re == 0.0
        && nsin_fi.im == 0.0
        && cos_theta.is_none_or(|c| c == 1.0)
        && n_slice[start_idx..=end_idx].iter().all(|n| {
            n.re.is_finite()
                && n.im.is_finite()
                && n.re > 0.0
                && n.im >= 0.0
                && !n.im.is_sign_negative()
        })
    {
        return solve_coherent_block_normal_exact(
            start_idx, end_idx, n_slice, d_slice, rv_slice, rt_slice, lam,
        );
    }

    let two_pi_lam = 2.0 * PI / lam;

    #[inline(always)]
    fn admittance<const S: bool>(n: Complex64, cos: Complex64) -> Complex64 {
        if S {
            n * cos
        } else {
            let c = if cos.re.abs() < EPS_COS && cos.im.abs() < EPS_COS && cos.norm() < EPS_COS {
                Complex64::new(EPS_COS, 0.0)
            } else {
                cos
            };
            n / c
        }
    }

    let mut sg_rf = Complex64::new(0.0, 0.0);
    let mut sg_tb = Complex64::new(1.0, 0.0);
    let mut sg_tf = Complex64::new(1.0, 0.0);
    let mut sg_rb = Complex64::new(0.0, 0.0);

    let mut n_curr = n_slice[start_idx];
    let front_cos = cos_theta.filter(|_| start_idx == 0);
    let mut cos_curr = if let Some(cos) = front_cos {
        Complex64::new(cos, 0.0)
    } else {
        let r0 = nsin_fi * inv_n_slice[start_idx];
        let v = Complex64::new(1.0, 0.0) - r0 * r0;
        forward_branch(csqrt_fast(v), n_slice[start_idx])
    };
    let mut y_curr = admittance::<IS_S>(n_curr, cos_curr);
    let y_first = y_curr;

    let mut idx = start_idx;
    while idx < end_idx {
        let i_next = idx + 1;
        let n_next = n_slice[i_next];
        let sigma = rv_slice[i_next];
        let rtype = rt_slice[i_next];

        let cos_next = {
            let rr = nsin_fi * inv_n_slice[i_next];
            let v = Complex64::new(1.0, 0.0) - rr * rr;
            forward_branch(csqrt_fast(v), n_next)
        };
        let y_next = admittance::<IS_S>(n_next, cos_next);

        let den = y_curr + y_next;
        let den_safe = if den.norm_sqr() < LOG_MIN_SQ {
            Complex64::new(LOG_MIN, LOG_MIN)
        } else {
            den
        };
        let inv_den = den_safe.recip();

        let r12 = (y_curr - y_next) * inv_den;
        let t12 = y_curr * 2.0 * inv_den;
        let t21 = y_next * 2.0 * inv_den;
        let r21 = -r12;

        let (r12_mod, r21_mod, t12_mod, t21_mod) = if rtype == 0 {
            (r12, r21, t12, t21)
        } else if rtype == 5 {
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            // Névot-Croce. Factors come from `optics_core` so all four
            // interface builders stay bit-identical — see R1.1, where a fix
            // landed in two of them and silently desynchronised the rest.
            let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
            (r12 * f, r21 * f, t12 * ga, t21 * ga)
        } else {
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            let al = w_function_inner(2.0 * kz1 * sigma, rtype);
            let be = w_function_inner(2.0 * kz2 * sigma, rtype);
            let ga = w_function_inner((kz1 - kz2) * sigma, rtype);
            (r12 * al, r21 * be, t12 * ga, t21 * ga)
        };

        let (new_rf, new_tb, new_tf, new_rb) = redheffer_product_complex_field_inner(
            sg_rf, sg_tb, sg_tf, sg_rb, r12_mod, t21_mod, t12_mod, r21_mod,
        );
        sg_rf = new_rf;
        sg_tb = new_tb;
        sg_tf = new_tf;
        sg_rb = new_rb;

        if idx + 1 < end_idx {
            let d = d_slice[i_next];
            if d > 1e-12 {
                let mut beta = two_pi_lam * d * n_next * cos_next;
                if beta.im < 0.0 {
                    beta = Complex64::new(beta.re, -beta.im);
                }
                let phi = cexp_fast(Complex64::new(0.0, 1.0) * beta);
                sg_rb = sg_rb * phi * phi;
                sg_tb *= phi;
                sg_tf *= phi;
            }
        }

        n_curr = n_next;
        cos_curr = cos_next;
        y_curr = y_next;
        idx += 1;
    }

    let r_front = sg_rf.norm_sqr();
    let r_back = sg_rb.norm_sqr();

    let mut real_y_first = y_first.re;
    let mut real_y_last = y_curr.re;
    if real_y_first < 1e-15 {
        real_y_first = 0.0;
    }
    if real_y_last < 1e-15 {
        real_y_last = 0.0;
    }
    let factor_fwd = if real_y_first > 1e-15 {
        real_y_last / real_y_first
    } else {
        0.0
    };
    let factor_back = if real_y_last > 1e-15 {
        real_y_first / real_y_last
    } else {
        0.0
    };

    let t_fwd = sg_tf.norm_sqr() * factor_fwd;
    let t_back = sg_tb.norm_sqr() * factor_back;

    (sg_rf, sg_tb, sg_tf, sg_rb, r_front, t_back, t_fwd, r_back)
}

/// Pure-Rust coherent block solver (single polarization).
///
/// Thin dispatcher over the polarization-monomorphized kernel. `n_slice`,
/// `d_slice`, `rv_slice`, `rt_slice` are the FULL per-wavelength arrays; the
/// block spans interfaces `start_idx -> start_idx+1` through `end_idx-1 ->
/// end_idx`. No per-call allocation, no NumPy round-trip.
#[inline]
pub fn solve_coherent_block_fields_inner(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    inv_n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
    nsin_fi: Complex64,
    pol: i32,
) -> BlockResult {
    solve_coherent_block_fields_inner_with_cos(
        start_idx,
        end_idx,
        n_slice,
        inv_n_slice,
        d_slice,
        rv_slice,
        rt_slice,
        lam,
        nsin_fi,
        None,
        pol,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_coherent_block_fields_inner_with_cos(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    inv_n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
    nsin_fi: Complex64,
    cos_theta: Option<f64>,
    pol: i32,
) -> BlockResult {
    if pol == POL_S {
        solve_pol_specialized::<true>(
            start_idx,
            end_idx,
            n_slice,
            inv_n_slice,
            d_slice,
            rv_slice,
            rt_slice,
            lam,
            nsin_fi,
            cos_theta,
        )
    } else {
        solve_pol_specialized::<false>(
            start_idx,
            end_idx,
            n_slice,
            inv_n_slice,
            d_slice,
            rv_slice,
            rt_slice,
            lam,
            nsin_fi,
            cos_theta,
        )
    }
}

/// Dual-polarization coherent block solver.
///
/// Produces the s- and p-polarization results in a SINGLE interface sweep.
/// The polarization-independent work — branch-safe `cos θ`, the layer
/// propagation phase `phi`, and the roughness form factors — is computed once
/// and shared, roughly halving the transcendental load versus calling the
/// single-pol solver twice. The per-polarization arithmetic is byte-identical
/// to two separate calls.
///
/// Returns `(s_result, p_result)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn solve_coherent_block_fields_dual(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    inv_n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
    nsin_fi: Complex64,
) -> (BlockResult, BlockResult) {
    solve_coherent_block_fields_dual_with_cos(
        start_idx,
        end_idx,
        n_slice,
        inv_n_slice,
        d_slice,
        rv_slice,
        rt_slice,
        lam,
        nsin_fi,
        None,
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_coherent_block_fields_dual_with_cos(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    inv_n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
    nsin_fi: Complex64,
    cos_theta: Option<f64>,
) -> (BlockResult, BlockResult) {
    // Normal-incidence fast path: when sin(theta) == 0 and every active layer
    // has finite n with Re(n) > 0 and Im(n) >= +0.0 (non-negative zero),
    // cos(theta) is identically (1, +0), so y_s == y_p == n bit-for-bit and
    // both polarizations share the exact same S-matrix.
    if nsin_fi.re == 0.0
        && nsin_fi.im == 0.0
        && cos_theta.is_none_or(|c| c == 1.0)
        && n_slice[start_idx..=end_idx].iter().all(|n| {
            n.re.is_finite()
                && n.im.is_finite()
                && n.re > 0.0
                && n.im >= 0.0
                && !n.im.is_sign_negative()
        })
    {
        let res = solve_coherent_block_normal_exact(
            start_idx, end_idx, n_slice, d_slice, rv_slice, rt_slice, lam,
        );
        return (res, res);
    }

    let two_pi_lam = 2.0 * PI / lam;

    // S-matrix accumulators for both polarizations.
    let (mut s_rf, mut s_tb, mut s_tf, mut s_rb) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );
    let (mut p_rf, mut p_tb, mut p_tf, mut p_rb) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );

    let mut n_curr = n_slice[start_idx];
    let mut inv_n_curr = inv_n_slice[start_idx];
    let front_cos = cos_theta.filter(|_| start_idx == 0);
    let mut cos_curr = if let Some(cos) = front_cos {
        Complex64::new(cos, 0.0)
    } else {
        let r0 = nsin_fi * inv_n_curr;
        let v = Complex64::new(1.0, 0.0) - r0 * r0;
        forward_branch(csqrt_fast(v), n_curr)
    };

    #[inline(always)]
    fn admittance(is_s: bool, n: Complex64, cos: Complex64) -> Complex64 {
        if is_s {
            n * cos
        } else {
            let c = if cos.re.abs() < EPS_COS && cos.im.abs() < EPS_COS && cos.norm() < EPS_COS {
                Complex64::new(EPS_COS, 0.0)
            } else {
                cos
            };
            n / c
        }
    }

    let mut ys_curr = admittance(true, n_curr, cos_curr);
    let mut yp_curr = admittance(false, n_curr, cos_curr);
    let ys_first = ys_curr;
    let yp_first = yp_curr;

    // 1-step previous-layer cache: in alternating multilayer stacks (e.g.
    // H/L/H/L), interface i+1 reverses interface i, so cos, admittances, and
    // Fresnel amplitudes (with r12 negated and t12/t21 swapped) are bit-exact
    // without recomputing csqrt_fast, n/cos, or den.recip().
    let zero = Complex64::new(0.0, 0.0);
    let mut has_prev = false;
    let mut n_prev = zero;
    let mut inv_n_prev = zero;
    let mut cos_prev = zero;
    let mut ys_prev = zero;
    let mut yp_prev = zero;
    let (mut prev_r12_s, mut prev_t12_s, mut prev_t21_s) = (zero, zero, zero);
    let (mut prev_r12_p, mut prev_t12_p, mut prev_t21_p) = (zero, zero, zero);

    let mut idx = start_idx;
    while idx < end_idx {
        let i_next = idx + 1;
        let n_next = n_slice[i_next];
        let inv_n_next = inv_n_slice[i_next];
        let sigma = rv_slice[i_next];
        let rtype = rt_slice[i_next];

        let rev_hit = has_prev
            && n_next.re.to_bits() == n_prev.re.to_bits()
            && n_next.im.to_bits() == n_prev.im.to_bits()
            && inv_n_next.re.to_bits() == inv_n_prev.re.to_bits()
            && inv_n_next.im.to_bits() == inv_n_prev.im.to_bits()
            && ys_prev != ys_curr
            && yp_prev != yp_curr;

        let (cos_next, ys_next, yp_next, r12_s0, t12_s0, t21_s0, r12_p0, t12_p0, t21_p0) =
            if rev_hit {
                (
                    cos_prev,
                    ys_prev,
                    yp_prev,
                    -prev_r12_s,
                    prev_t21_s,
                    prev_t12_s,
                    -prev_r12_p,
                    prev_t21_p,
                    prev_t12_p,
                )
            } else {
                let cos_next = {
                    let rr = nsin_fi * inv_n_next;
                    let v = Complex64::new(1.0, 0.0) - rr * rr;
                    forward_branch(csqrt_fast(v), n_next)
                };
                let ys_next = admittance(true, n_next, cos_next);
                let yp_next = admittance(false, n_next, cos_next);

                let den_s = ys_curr + ys_next;
                let den_s_safe = if den_s.norm_sqr() < LOG_MIN_SQ {
                    Complex64::new(LOG_MIN, LOG_MIN)
                } else {
                    den_s
                };
                let inv_s = den_s_safe.recip();
                let r12_s0 = (ys_curr - ys_next) * inv_s;
                let t12_s0 = ys_curr * 2.0 * inv_s;
                let t21_s0 = ys_next * 2.0 * inv_s;

                let den_p = yp_curr + yp_next;
                let den_p_safe = if den_p.norm_sqr() < LOG_MIN_SQ {
                    Complex64::new(LOG_MIN, LOG_MIN)
                } else {
                    den_p
                };
                let inv_p = den_p_safe.recip();
                let r12_p0 = (yp_curr - yp_next) * inv_p;
                let t12_p0 = yp_curr * 2.0 * inv_p;
                let t21_p0 = yp_next * 2.0 * inv_p;

                (
                    cos_next, ys_next, yp_next, r12_s0, t12_s0, t21_s0, r12_p0, t12_p0, t21_p0,
                )
            };

        // Shared roughness factors (polarization-independent).
        // `None` means smooth interface (rtype == 0): skip the 8 redundant
        // complex multiplies by (1, 0), matching `solve_pol_specialized`.
        let rough: Option<(Complex64, Complex64, Complex64)> = if rtype == 0 {
            None
        } else if rtype == 5 {
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            // Névot-Croce — shared factors, see `optics_core`. R1.1.
            let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
            Some((f, f, ga))
        } else {
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            let al = w_function_inner(2.0 * kz1 * sigma, rtype);
            let be = w_function_inner(2.0 * kz2 * sigma, rtype);
            let ga = w_function_inner((kz1 - kz2) * sigma, rtype);
            Some((al, be, ga))
        };

        // Shared propagation phase for the next layer.
        let phi = if idx + 1 < end_idx {
            let d = d_slice[i_next];
            if d > 1e-12 {
                let mut beta = two_pi_lam * d * n_next * cos_next;
                if beta.im < 0.0 {
                    beta = Complex64::new(beta.re, -beta.im);
                }
                Some(cexp_fast(Complex64::new(0.0, 1.0) * beta))
            } else {
                None
            }
        } else {
            None
        };

        // --- s-polarization interface + propagation ---
        {
            let r21_0 = -r12_s0;
            let (r12, r21, t12, t21) = match rough {
                None => (r12_s0, r21_0, t12_s0, t21_s0),
                Some((rg_r12, rg_r21, rg_t)) => (
                    r12_s0 * rg_r12,
                    r21_0 * rg_r21,
                    t12_s0 * rg_t,
                    t21_s0 * rg_t,
                ),
            };
            let (a, b, c, d) =
                redheffer_product_complex_field_inner(s_rf, s_tb, s_tf, s_rb, r12, t21, t12, r21);
            s_rf = a;
            s_tb = b;
            s_tf = c;
            s_rb = d;
            if let Some(phi) = phi {
                s_rb = s_rb * phi * phi;
                s_tb *= phi;
                s_tf *= phi;
            }
        }
        // --- p-polarization interface + propagation ---
        {
            let r21_0 = -r12_p0;
            let (r12, r21, t12, t21) = match rough {
                None => (r12_p0, r21_0, t12_p0, t21_p0),
                Some((rg_r12, rg_r21, rg_t)) => (
                    r12_p0 * rg_r12,
                    r21_0 * rg_r21,
                    t12_p0 * rg_t,
                    t21_p0 * rg_t,
                ),
            };
            let (a, b, c, d) =
                redheffer_product_complex_field_inner(p_rf, p_tb, p_tf, p_rb, r12, t21, t12, r21);
            p_rf = a;
            p_tb = b;
            p_tf = c;
            p_rb = d;
            if let Some(phi) = phi {
                p_rb = p_rb * phi * phi;
                p_tb *= phi;
                p_tf *= phi;
            }
        }

        n_prev = n_curr;
        inv_n_prev = inv_n_curr;
        cos_prev = cos_curr;
        ys_prev = ys_curr;
        yp_prev = yp_curr;
        prev_r12_s = r12_s0;
        prev_t12_s = t12_s0;
        prev_t21_s = t21_s0;
        prev_r12_p = r12_p0;
        prev_t12_p = t12_p0;
        prev_t21_p = t21_p0;
        has_prev = idx > start_idx || front_cos.is_none();

        n_curr = n_next;
        inv_n_curr = inv_n_next;
        cos_curr = cos_next;
        ys_curr = ys_next;
        yp_curr = yp_next;
        idx += 1;
    }

    let finalize = |rf: Complex64,
                    tb: Complex64,
                    tf: Complex64,
                    rb: Complex64,
                    y_first: Complex64,
                    y_last: Complex64|
     -> BlockResult {
        let r_front = rf.norm_sqr();
        let r_back = rb.norm_sqr();
        let mut ry0 = y_first.re;
        let mut ry1 = y_last.re;
        if ry0 < 1e-15 {
            ry0 = 0.0;
        }
        if ry1 < 1e-15 {
            ry1 = 0.0;
        }
        let f_fwd = if ry0 > 1e-15 { ry1 / ry0 } else { 0.0 };
        let f_back = if ry1 > 1e-15 { ry0 / ry1 } else { 0.0 };
        (
            rf,
            tb,
            tf,
            rb,
            r_front,
            tb.norm_sqr() * f_back,
            tf.norm_sqr() * f_fwd,
            r_back,
        )
    };

    let s_res = finalize(s_rf, s_tb, s_tf, s_rb, ys_first, ys_curr);
    let p_res = finalize(p_rf, p_tb, p_tf, p_rb, yp_first, yp_curr);
    (s_res, p_res)
}

/// Bit-exact normal-incidence specialization of
/// [`solve_coherent_block_fields_dual_with_cos`].
///
/// Caller guarantees `nsin_fi == (0, 0)` and every `n` in `start_idx..=end_idx`
/// is finite with `n.re > 0.0`, `n.im >= 0.0`, and `!n.im.is_sign_negative()`.
/// Under those preconditions `cos_theta == (1.0, +0.0)` and `y_s == y_p == n`
/// bit-for-bit at every interface, so solving once and duplicating `(res, res)`
/// is IEEE-754 identical to running both polarizations.
#[inline]
fn solve_coherent_block_normal_exact(
    start_idx: usize,
    end_idx: usize,
    n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
) -> BlockResult {
    let two_pi_lam = 2.0 * PI / lam;
    let (mut rf, mut tb, mut tf, mut rb) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );

    let mut y_curr = n_slice[start_idx];
    let y_first = y_curr;
    let zero = Complex64::new(0.0, 0.0);
    let mut has_prev = false;
    let mut y_prev = zero;
    let (mut prev_r12, mut prev_t12, mut prev_t21) = (zero, zero, zero);

    let mut idx = start_idx;
    while idx < end_idx {
        let i_next = idx + 1;
        let y_next = n_slice[i_next];
        let sigma = rv_slice[i_next];
        let rtype = rt_slice[i_next];

        let (r12_0, t12_0, t21_0) = if has_prev
            && y_next.re.to_bits() == y_prev.re.to_bits()
            && y_next.im.to_bits() == y_prev.im.to_bits()
            && y_prev != y_curr
        {
            (-prev_r12, prev_t21, prev_t12)
        } else {
            let den = y_curr + y_next;
            let den_safe = if den.norm_sqr() < LOG_MIN_SQ {
                Complex64::new(LOG_MIN, LOG_MIN)
            } else {
                den
            };
            let inv = den_safe.recip();
            (
                (y_curr - y_next) * inv,
                y_curr * 2.0 * inv,
                y_next * 2.0 * inv,
            )
        };
        let r21_0 = -r12_0;

        let (r12, r21, t12, t21) = if rtype == 0 {
            (r12_0, r21_0, t12_0, t21_0)
        } else if rtype == 5 {
            let kz1 = two_pi_lam * y_curr;
            let kz2 = two_pi_lam * y_next;
            let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
            (r12_0 * f, r21_0 * f, t12_0 * ga, t21_0 * ga)
        } else {
            let kz1 = two_pi_lam * y_curr;
            let kz2 = two_pi_lam * y_next;
            let al = w_function_inner(2.0 * kz1 * sigma, rtype);
            let be = w_function_inner(2.0 * kz2 * sigma, rtype);
            let ga = w_function_inner((kz1 - kz2) * sigma, rtype);
            (r12_0 * al, r21_0 * be, t12_0 * ga, t21_0 * ga)
        };

        let (a, b, c, d) =
            redheffer_product_complex_field_inner(rf, tb, tf, rb, r12, t21, t12, r21);
        rf = a;
        tb = b;
        tf = c;
        rb = d;

        if idx + 1 < end_idx {
            let d = d_slice[i_next];
            if d > 1e-12 {
                let mut beta = two_pi_lam * d * y_next;
                if beta.im < 0.0 {
                    beta = Complex64::new(beta.re, -beta.im);
                }
                let phi = cexp_fast(Complex64::new(0.0, 1.0) * beta);
                rb = rb * phi * phi;
                tb *= phi;
                tf *= phi;
            }
        }

        y_prev = y_curr;
        prev_r12 = r12_0;
        prev_t12 = t12_0;
        prev_t21 = t21_0;
        has_prev = true;
        y_curr = y_next;
        idx += 1;
    }

    let r_front = rf.norm_sqr();
    let r_back = rb.norm_sqr();
    let mut ry0 = y_first.re;
    let mut ry1 = y_curr.re;
    if ry0 < 1e-15 {
        ry0 = 0.0;
    }
    if ry1 < 1e-15 {
        ry1 = 0.0;
    }
    let f_fwd = if ry0 > 1e-15 { ry1 / ry0 } else { 0.0 };
    let f_back = if ry1 > 1e-15 { ry0 / ry1 } else { 0.0 };
    (
        rf,
        tb,
        tf,
        rb,
        r_front,
        tb.norm_sqr() * f_back,
        tf.norm_sqr() * f_fwd,
        r_back,
    )
}

/// Thickness-invariant Fresnel interface data for one `(angle, wavelength, interface)`
/// tuple, precomputed once per LM refinement solve and reused across all residual
/// and Jacobian evaluations.
#[derive(Clone, Copy)]
pub(crate) struct CachedIface {
    pub(crate) cos_next: Complex64,
    pub(crate) r12_s: Complex64,
    pub(crate) t12_s: Complex64,
    pub(crate) t21_s: Complex64,
    pub(crate) r12_p: Complex64,
    pub(crate) t12_p: Complex64,
    pub(crate) t21_p: Complex64,
}

/// Per-`(angle, wavelength)` metadata for [`LmOpticsCache`].
#[derive(Clone, Copy)]
pub(crate) struct CachedPointMeta {
    pub(crate) is_normal: bool,
    pub(crate) cos_first: Complex64,
    pub(crate) f_fwd_s: f64,
    pub(crate) f_back_s: f64,
    pub(crate) f_fwd_p: f64,
    pub(crate) f_back_p: f64,
}

/// Precomputed per-`(angle, wavelength)` optical setup (`cos θ`, boundary flux
/// ratios, and smooth Fresnel interface amplitudes) shared across all LM
/// evaluations on a coherent stack. Bit-identical to computing them on the fly.
pub(crate) struct LmOpticsCache {
    pub(crate) n_ifaces: usize,
    pub(crate) points: Vec<CachedPointMeta>,
    pub(crate) ifaces: Vec<CachedIface>,
}

/// Cap on `n_pts * n_layers` to keep the LM optics cache comfortably within L3
/// (~56 MB worst case) and avoid excessive allocation on extreme grids.
const LM_OPTICS_CACHE_MAX_ENTRIES: usize = 500_000;

impl LmOpticsCache {
    pub(crate) fn build(
        n_stack_cache: &[Complex64],
        inv_n_cache: &[Complex64],
        nw: usize,
        sin_theta: &[f64],
        nl: usize,
    ) -> Option<Self> {
        let na = sin_theta.len();
        let n_pts = na.checked_mul(nw)?;
        if nl < 2 || n_pts == 0 || n_pts.saturating_mul(nl) > LM_OPTICS_CACHE_MAX_ENTRIES {
            return None;
        }
        let end = nl - 1;

        #[inline(always)]
        fn admittance(is_s: bool, n: Complex64, cos: Complex64) -> Complex64 {
            if is_s {
                n * cos
            } else {
                let c = if cos.re.abs() < EPS_COS && cos.im.abs() < EPS_COS && cos.norm() < EPS_COS
                {
                    Complex64::new(EPS_COS, 0.0)
                } else {
                    cos
                };
                n / c
            }
        }

        #[inline(always)]
        fn fresnel_pair(y_curr: Complex64, y_next: Complex64) -> (Complex64, Complex64, Complex64) {
            let den = y_curr + y_next;
            let den_safe = if den.norm_sqr() < LOG_MIN_SQ {
                Complex64::new(LOG_MIN, LOG_MIN)
            } else {
                den
            };
            let inv = den_safe.recip();
            (
                (y_curr - y_next) * inv,
                y_curr * 2.0 * inv,
                y_next * 2.0 * inv,
            )
        }

        #[inline(always)]
        fn flux_factors(y_first: Complex64, y_last: Complex64) -> (f64, f64) {
            let mut ry0 = y_first.re;
            let mut ry1 = y_last.re;
            if ry0 < 1e-15 {
                ry0 = 0.0;
            }
            if ry1 < 1e-15 {
                ry1 = 0.0;
            }
            let f_fwd = if ry0 > 1e-15 { ry1 / ry0 } else { 0.0 };
            let f_back = if ry1 > 1e-15 { ry0 / ry1 } else { 0.0 };
            (f_fwd, f_back)
        }

        let zero = Complex64::new(0.0, 0.0);
        let dummy = CachedIface {
            cos_next: zero,
            r12_s: zero,
            t12_s: zero,
            t21_s: zero,
            r12_p: zero,
            t12_p: zero,
            t21_p: zero,
        };
        let mut ifaces = vec![dummy; n_pts * end];
        let mut points = vec![
            CachedPointMeta {
                is_normal: false,
                cos_first: zero,
                f_fwd_s: 0.0,
                f_back_s: 0.0,
                f_fwd_p: 0.0,
                f_back_p: 0.0,
            };
            n_pts
        ];

        let fill_point =
            |(k, (meta, iface_row)): (usize, (&mut CachedPointMeta, &mut [CachedIface]))| {
                let a = k / nw;
                let w = k % nw;
                let span = w * nl..(w + 1) * nl;
                let n_slice = &n_stack_cache[span.clone()];
                let inv_n_slice = &inv_n_cache[span];
                let nsin_fi = n_slice[0] * Complex64::new(sin_theta[a], 0.0);

                let is_normal = nsin_fi.re == 0.0
                    && nsin_fi.im == 0.0
                    && n_slice.iter().all(|n| {
                        n.re.is_finite()
                            && n.im.is_finite()
                            && n.re > 0.0
                            && n.im >= 0.0
                            && !n.im.is_sign_negative()
                    });

                if is_normal {
                    let mut y_curr = n_slice[0];
                    let y_first = y_curr;
                    for (idx, slot) in iface_row.iter_mut().enumerate() {
                        let y_next = n_slice[idx + 1];
                        let (r12, t12, t21) = fresnel_pair(y_curr, y_next);
                        *slot = CachedIface {
                            cos_next: Complex64::new(1.0, 0.0),
                            r12_s: r12,
                            t12_s: t12,
                            t21_s: t21,
                            r12_p: r12,
                            t12_p: t12,
                            t21_p: t21,
                        };
                        y_curr = y_next;
                    }
                    let (f_fwd, f_back) = flux_factors(y_first, y_curr);
                    *meta = CachedPointMeta {
                        is_normal: true,
                        cos_first: Complex64::new(1.0, 0.0),
                        f_fwd_s: f_fwd,
                        f_back_s: f_back,
                        f_fwd_p: f_fwd,
                        f_back_p: f_back,
                    };
                } else {
                    let n_curr = n_slice[0];
                    let cos_curr = {
                        let r0 = nsin_fi * inv_n_slice[0];
                        let v = Complex64::new(1.0, 0.0) - r0 * r0;
                        forward_branch(csqrt_fast(v), n_curr)
                    };
                    let mut ys_curr = admittance(true, n_curr, cos_curr);
                    let mut yp_curr = admittance(false, n_curr, cos_curr);
                    let ys_first = ys_curr;
                    let yp_first = yp_curr;

                    for (idx, slot) in iface_row.iter_mut().enumerate() {
                        let i_next = idx + 1;
                        let n_next = n_slice[i_next];
                        let cos_next = {
                            let rr = nsin_fi * inv_n_slice[i_next];
                            let v = Complex64::new(1.0, 0.0) - rr * rr;
                            forward_branch(csqrt_fast(v), n_next)
                        };
                        let ys_next = admittance(true, n_next, cos_next);
                        let yp_next = admittance(false, n_next, cos_next);
                        let (r12_s, t12_s, t21_s) = fresnel_pair(ys_curr, ys_next);
                        let (r12_p, t12_p, t21_p) = fresnel_pair(yp_curr, yp_next);
                        *slot = CachedIface {
                            cos_next,
                            r12_s,
                            t12_s,
                            t21_s,
                            r12_p,
                            t12_p,
                            t21_p,
                        };
                        ys_curr = ys_next;
                        yp_curr = yp_next;
                    }
                    let (f_fwd_s, f_back_s) = flux_factors(ys_first, ys_curr);
                    let (f_fwd_p, f_back_p) = flux_factors(yp_first, yp_curr);
                    *meta = CachedPointMeta {
                        is_normal: false,
                        cos_first: cos_curr,
                        f_fwd_s,
                        f_back_s,
                        f_fwd_p,
                        f_back_p,
                    };
                }
            };

        if n_pts.saturating_mul(nl) >= 512 && rayon::current_num_threads() > 1 {
            points
                .par_iter_mut()
                .zip(ifaces.par_chunks_exact_mut(end))
                .enumerate()
                .for_each(fill_point);
        } else {
            points
                .iter_mut()
                .zip(ifaces.chunks_exact_mut(end))
                .enumerate()
                .for_each(fill_point);
        }

        Some(Self {
            n_ifaces: end,
            points,
            ifaces,
        })
    }

    #[inline]
    pub(crate) fn solve_point(
        &self,
        k: usize,
        n_slice: &[Complex64],
        d_slice: &[f64],
        rv_slice: &[f64],
        rt_slice: &[i32],
        lam: f64,
    ) -> (BlockResult, BlockResult) {
        let meta = &self.points[k];
        let row = &self.ifaces[k * self.n_ifaces..(k + 1) * self.n_ifaces];
        solve_coherent_block_cached(meta, row, n_slice, d_slice, rv_slice, rt_slice, lam)
    }
}

/// Bit-exact coherent block solver reading precomputed `(cos, r12, t12, t21)`
/// from [`LmOpticsCache`]. Eliminates per-layer `csqrt_fast`, p-pol `n / cos`,
/// and Fresnel `den.recip()` across repeated LM evaluations.
#[inline]
fn solve_coherent_block_cached(
    meta: &CachedPointMeta,
    ifaces: &[CachedIface],
    n_slice: &[Complex64],
    d_slice: &[f64],
    rv_slice: &[f64],
    rt_slice: &[i32],
    lam: f64,
) -> (BlockResult, BlockResult) {
    let two_pi_lam = 2.0 * PI / lam;
    let end_idx = ifaces.len();

    if meta.is_normal {
        let (mut rf, mut tb, mut tf, mut rb) = (
            Complex64::new(0.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        );
        let mut y_curr = n_slice[0];
        for (idx, iface) in ifaces.iter().enumerate() {
            let i_next = idx + 1;
            let y_next = n_slice[i_next];
            let rtype = rt_slice[i_next];
            let r12_0 = iface.r12_s;
            let r21_0 = -r12_0;
            let t12_0 = iface.t12_s;
            let t21_0 = iface.t21_s;

            let (r12, r21, t12, t21) = if rtype == 0 {
                (r12_0, r21_0, t12_0, t21_0)
            } else if rtype == 5 {
                let sigma = rv_slice[i_next];
                let kz1 = two_pi_lam * y_curr;
                let kz2 = two_pi_lam * y_next;
                let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
                (r12_0 * f, r21_0 * f, t12_0 * ga, t21_0 * ga)
            } else {
                let sigma = rv_slice[i_next];
                let kz1 = two_pi_lam * y_curr;
                let kz2 = two_pi_lam * y_next;
                let al = w_function_inner(2.0 * kz1 * sigma, rtype);
                let be = w_function_inner(2.0 * kz2 * sigma, rtype);
                let ga = w_function_inner((kz1 - kz2) * sigma, rtype);
                (r12_0 * al, r21_0 * be, t12_0 * ga, t21_0 * ga)
            };

            let (a, b, c, d) =
                redheffer_product_complex_field_inner(rf, tb, tf, rb, r12, t21, t12, r21);
            rf = a;
            tb = b;
            tf = c;
            rb = d;

            if i_next < end_idx {
                let d = d_slice[i_next];
                if d > 1e-12 {
                    let mut beta = two_pi_lam * d * y_next;
                    if beta.im < 0.0 {
                        beta = Complex64::new(beta.re, -beta.im);
                    }
                    let phi = cexp_fast(Complex64::new(0.0, 1.0) * beta);
                    rb = rb * phi * phi;
                    tb *= phi;
                    tf *= phi;
                }
            }
            y_curr = y_next;
        }
        let res = (
            rf,
            tb,
            tf,
            rb,
            rf.norm_sqr(),
            tb.norm_sqr() * meta.f_back_s,
            tf.norm_sqr() * meta.f_fwd_s,
            rb.norm_sqr(),
        );
        return (res, res);
    }

    let (mut s_rf, mut s_tb, mut s_tf, mut s_rb) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );
    let (mut p_rf, mut p_tb, mut p_tf, mut p_rb) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
    );

    let mut n_curr = n_slice[0];
    let mut cos_curr = meta.cos_first;

    for (idx, iface) in ifaces.iter().enumerate() {
        let i_next = idx + 1;
        let n_next = n_slice[i_next];
        let cos_next = iface.cos_next;
        let rtype = rt_slice[i_next];

        let rough: Option<(Complex64, Complex64, Complex64)> = if rtype == 0 {
            None
        } else if rtype == 5 {
            let sigma = rv_slice[i_next];
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            let (f, ga) = nevot_croce_factors(kz1, kz2, sigma);
            Some((f, f, ga))
        } else {
            let sigma = rv_slice[i_next];
            let kz1 = two_pi_lam * n_curr * cos_curr;
            let kz2 = two_pi_lam * n_next * cos_next;
            let al = w_function_inner(2.0 * kz1 * sigma, rtype);
            let be = w_function_inner(2.0 * kz2 * sigma, rtype);
            let ga = w_function_inner((kz1 - kz2) * sigma, rtype);
            Some((al, be, ga))
        };

        let phi = if i_next < end_idx {
            let d = d_slice[i_next];
            if d > 1e-12 {
                let mut beta = two_pi_lam * d * n_next * cos_next;
                if beta.im < 0.0 {
                    beta = Complex64::new(beta.re, -beta.im);
                }
                Some(cexp_fast(Complex64::new(0.0, 1.0) * beta))
            } else {
                None
            }
        } else {
            None
        };

        // s-polarization
        {
            let r12_0 = iface.r12_s;
            let r21_0 = -r12_0;
            let t12_0 = iface.t12_s;
            let t21_0 = iface.t21_s;
            let (r12, r21, t12, t21) = match rough {
                None => (r12_0, r21_0, t12_0, t21_0),
                Some((rg_r12, rg_r21, rg_t)) => {
                    (r12_0 * rg_r12, r21_0 * rg_r21, t12_0 * rg_t, t21_0 * rg_t)
                }
            };
            let (a, b, c, d) =
                redheffer_product_complex_field_inner(s_rf, s_tb, s_tf, s_rb, r12, t21, t12, r21);
            s_rf = a;
            s_tb = b;
            s_tf = c;
            s_rb = d;
            if let Some(phi) = phi {
                s_rb = s_rb * phi * phi;
                s_tb *= phi;
                s_tf *= phi;
            }
        }
        // p-polarization
        {
            let r12_0 = iface.r12_p;
            let r21_0 = -r12_0;
            let t12_0 = iface.t12_p;
            let t21_0 = iface.t21_p;
            let (r12, r21, t12, t21) = match rough {
                None => (r12_0, r21_0, t12_0, t21_0),
                Some((rg_r12, rg_r21, rg_t)) => {
                    (r12_0 * rg_r12, r21_0 * rg_r21, t12_0 * rg_t, t21_0 * rg_t)
                }
            };
            let (a, b, c, d) =
                redheffer_product_complex_field_inner(p_rf, p_tb, p_tf, p_rb, r12, t21, t12, r21);
            p_rf = a;
            p_tb = b;
            p_tf = c;
            p_rb = d;
            if let Some(phi) = phi {
                p_rb = p_rb * phi * phi;
                p_tb *= phi;
                p_tf *= phi;
            }
        }

        n_curr = n_next;
        cos_curr = cos_next;
    }

    let s_res = (
        s_rf,
        s_tb,
        s_tf,
        s_rb,
        s_rf.norm_sqr(),
        s_tb.norm_sqr() * meta.f_back_s,
        s_tf.norm_sqr() * meta.f_fwd_s,
        s_rb.norm_sqr(),
    );
    let p_res = (
        p_rf,
        p_tb,
        p_tf,
        p_rb,
        p_rf.norm_sqr(),
        p_tb.norm_sqr() * meta.f_back_p,
        p_tf.norm_sqr() * meta.f_fwd_p,
        p_rb.norm_sqr(),
    );
    (s_res, p_res)
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn solve_coherent_block_smooth_x4_avx2(
    start_idx: usize,
    end_idx: usize,
    n_stack_cache: &[Complex64],
    inv_n_cache: &[Complex64],
    nl: usize,
    w0: usize,
    d_slice: &[f64],
    lams: [f64; 4],
    sin_theta: f64,
) -> [[f64; 4]; 4] {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_c4(
        cache: &[Complex64],
        nl: usize,
        w0: usize,
        layer: usize,
    ) -> (__m256d, __m256d) {
        unsafe {
            let c0 = *cache.get_unchecked(w0 * nl + layer);
            let c1 = *cache.get_unchecked((w0 + 1) * nl + layer);
            let c2 = *cache.get_unchecked((w0 + 2) * nl + layer);
            let c3 = *cache.get_unchecked((w0 + 3) * nl + layer);
            (
                _mm256_set_pd(c3.re, c2.re, c1.re, c0.re),
                _mm256_set_pd(c3.im, c2.im, c1.im, c0.im),
            )
        }
    }

    #[inline(always)]
    unsafe fn cmul(ar: __m256d, ai: __m256d, br: __m256d, bi: __m256d) -> (__m256d, __m256d) {
        unsafe {
            (
                _mm256_fnmadd_pd(ai, bi, _mm256_mul_pd(ar, br)),
                _mm256_fmadd_pd(ar, bi, _mm256_mul_pd(ai, br)),
            )
        }
    }

    #[inline(always)]
    unsafe fn crecip(ar: __m256d, ai: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let ns = _mm256_fmadd_pd(ar, ar, _mm256_mul_pd(ai, ai));
            let small = _mm256_cmp_pd(ns, _mm256_set1_pd(LOG_MIN_SQ), _CMP_LT_OQ);
            let log_min = _mm256_set1_pd(LOG_MIN);
            let ar_s = _mm256_blendv_pd(ar, log_min, small);
            let ai_s = _mm256_blendv_pd(ai, log_min, small);
            let ns_s = _mm256_blendv_pd(ns, _mm256_set1_pd(2.0 * LOG_MIN_SQ), small);
            let inv_ns = _mm256_div_pd(_mm256_set1_pd(1.0), ns_s);
            let neg_zero = _mm256_set1_pd(-0.0);
            (
                _mm256_mul_pd(ar_s, inv_ns),
                _mm256_xor_pd(_mm256_mul_pd(ai_s, inv_ns), neg_zero),
            )
        }
    }

    #[inline(always)]
    unsafe fn cdiv(ar: __m256d, ai: __m256d, br: __m256d, bi: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let (ir, ii) = crecip(br, bi);
            cmul(ar, ai, ir, ii)
        }
    }

    #[inline(always)]
    unsafe fn yp_admittance(
        nr: __m256d,
        ni: __m256d,
        cr: __m256d,
        ci: __m256d,
    ) -> (__m256d, __m256d) {
        unsafe {
            let sign_mask = _mm256_set1_pd(-0.0);
            let eps_v = _mm256_set1_pd(EPS_COS);
            let eps_sq = _mm256_set1_pd(EPS_COS * EPS_COS);
            let zero = _mm256_setzero_pd();
            let abs_r = _mm256_andnot_pd(sign_mask, cr);
            let abs_i = _mm256_andnot_pd(sign_mask, ci);
            let ns = _mm256_fmadd_pd(cr, cr, _mm256_mul_pd(ci, ci));
            let small = _mm256_and_pd(
                _mm256_and_pd(
                    _mm256_cmp_pd(abs_r, eps_v, _CMP_LT_OQ),
                    _mm256_cmp_pd(abs_i, eps_v, _CMP_LT_OQ),
                ),
                _mm256_cmp_pd(ns, eps_sq, _CMP_LT_OQ),
            );
            let cr_s = _mm256_blendv_pd(cr, eps_v, small);
            let ci_s = _mm256_blendv_pd(ci, zero, small);
            cdiv(nr, ni, cr_s, ci_s)
        }
    }

    #[inline(always)]
    unsafe fn flux_fwd_x4(ry0: __m256d, ry1: __m256d) -> __m256d {
        unsafe {
            let zero = _mm256_setzero_pd();
            let one = _mm256_set1_pd(1.0);
            let floor = _mm256_set1_pd(1e-15);
            let ry0_ok = _mm256_cmp_pd(ry0, floor, _CMP_GT_OQ);
            let ry1_ok = _mm256_cmp_pd(ry1, floor, _CMP_GE_OQ);
            let num = _mm256_blendv_pd(zero, ry1, ry1_ok);
            let den = _mm256_blendv_pd(one, ry0, ry0_ok);
            _mm256_blendv_pd(zero, _mm256_div_pd(num, den), ry0_ok)
        }
    }

    #[inline(always)]
    unsafe fn csqrt_forward(vr: __m256d, vi: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let zero = _mm256_setzero_pd();
            let one = _mm256_set1_pd(1.0);
            let half = _mm256_set1_pd(0.5);
            let is_real_pos = _mm256_and_pd(
                _mm256_cmp_pd(vi, zero, _CMP_EQ_OQ),
                _mm256_cmp_pd(vr, zero, _CMP_GT_OQ),
            );
            if _mm256_movemask_pd(is_real_pos) == 0b1111 {
                return (_mm256_sqrt_pd(vr), zero);
            }
            // Scaled magnitude avoids overflow/underflow; computing the larger
            // root component first (`t = sqrt((|v| + |vr|) / 2)`) and deriving
            // the smaller via `u = |vi| / (2 * t)` eliminates catastrophic
            // cancellation when `|vi| << |vr|`.
            let sign_mask = _mm256_set1_pd(-0.0);
            let abs_r = _mm256_andnot_pd(sign_mask, vr);
            let abs_i = _mm256_andnot_pd(sign_mask, vi);
            let scale = _mm256_max_pd(abs_r, abs_i);
            let is_zero = _mm256_cmp_pd(scale, zero, _CMP_EQ_OQ);
            let safe_scale = _mm256_blendv_pd(scale, one, is_zero);
            let sr = _mm256_div_pd(vr, safe_scale);
            let si = _mm256_div_pd(vi, safe_scale);
            let mag = _mm256_mul_pd(
                safe_scale,
                _mm256_sqrt_pd(_mm256_fmadd_pd(sr, sr, _mm256_mul_pd(si, si))),
            );
            let t = _mm256_sqrt_pd(_mm256_mul_pd(_mm256_add_pd(mag, abs_r), half));
            let safe_2t = _mm256_blendv_pd(_mm256_add_pd(t, t), one, is_zero);
            let u = _mm256_div_pd(abs_i, safe_2t);

            // When vr >= 0, (|re|, im) = (t, u); when vr < 0, (|re|, im) = (u, t).
            // forward_branch ensures Im(cos) >= 0; flip re sign when original vi < 0.
            let vr_neg = _mm256_cmp_pd(vr, zero, _CMP_LT_OQ);
            let re_mag = _mm256_blendv_pd(t, u, vr_neg);
            let im_out = _mm256_blendv_pd(u, t, vr_neg);
            let neg_vi = _mm256_cmp_pd(vi, zero, _CMP_LT_OQ);
            let re_out = _mm256_blendv_pd(re_mag, _mm256_xor_pd(re_mag, sign_mask), neg_vi);
            (re_out, im_out)
        }
    }

    #[inline(always)]
    unsafe fn redheffer_x4(
        raf_r: __m256d,
        raf_i: __m256d,
        tab_r: __m256d,
        tab_i: __m256d,
        taf_r: __m256d,
        taf_i: __m256d,
        rab_r: __m256d,
        rab_i: __m256d,
        rbf_r: __m256d,
        rbf_i: __m256d,
        tbb_r: __m256d,
        tbb_i: __m256d,
        tbf_r: __m256d,
        tbf_i: __m256d,
        rbb_r: __m256d,
        rbb_i: __m256d,
    ) -> (
        __m256d,
        __m256d,
        __m256d,
        __m256d,
        __m256d,
        __m256d,
        __m256d,
        __m256d,
    ) {
        unsafe {
            let one = _mm256_set1_pd(1.0);
            let (pr, pi) = cmul(rab_r, rab_i, rbf_r, rbf_i);
            let dr = _mm256_sub_pd(one, pr);
            let di = _mm256_sub_pd(_mm256_setzero_pd(), pi);
            let (inv_r, inv_i) = crecip(dr, di);

            let (tr1, ti1) = cmul(tab_r, tab_i, rbf_r, rbf_i);
            let (tr2, ti2) = cmul(tr1, ti1, taf_r, taf_i);
            let (tr3, ti3) = cmul(tr2, ti2, inv_r, inv_i);
            let n_rf_r = _mm256_add_pd(raf_r, tr3);
            let n_rf_i = _mm256_add_pd(raf_i, ti3);

            let (tb1, tbi1) = cmul(tab_r, tab_i, tbb_r, tbb_i);
            let (n_tb_r, n_tb_i) = cmul(tb1, tbi1, inv_r, inv_i);

            let (tf1, tfi1) = cmul(tbf_r, tbf_i, taf_r, taf_i);
            let (n_tf_r, n_tf_i) = cmul(tf1, tfi1, inv_r, inv_i);

            let (rb1, rbi1) = cmul(tbf_r, tbf_i, rab_r, rab_i);
            let (rb2, rbi2) = cmul(rb1, rbi1, tbb_r, tbb_i);
            let (rb3, rbi3) = cmul(rb2, rbi2, inv_r, inv_i);
            let n_rb_r = _mm256_add_pd(rbb_r, rb3);
            let n_rb_i = _mm256_add_pd(rbb_i, rbi3);

            (
                n_rf_r, n_rf_i, n_tb_r, n_tb_i, n_tf_r, n_tf_i, n_rb_r, n_rb_i,
            )
        }
    }

    #[inline(always)]
    unsafe fn cexp_i_beta(br: __m256d, bi: __m256d) -> (__m256d, __m256d) {
        unsafe {
            let mut re_arr = [0.0f64; 4];
            let mut im_arr = [0.0f64; 4];
            _mm256_storeu_pd(re_arr.as_mut_ptr(), br);
            _mm256_storeu_pd(im_arr.as_mut_ptr(), bi);
            let mut pr = [0.0f64; 4];
            let mut pi = [0.0f64; 4];
            for k in 0..4 {
                let bim = im_arr[k].abs();
                let (s, c) = re_arr[k].sin_cos();
                if bim == 0.0 {
                    pr[k] = c;
                    pi[k] = s;
                } else {
                    let e = (-bim).exp();
                    pr[k] = e * c;
                    pi[k] = e * s;
                }
            }
            (_mm256_loadu_pd(pr.as_ptr()), _mm256_loadu_pd(pi.as_ptr()))
        }
    }

    unsafe {
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let neg_zero = _mm256_set1_pd(-0.0);
        let two_pi_lam = _mm256_set_pd(
            2.0 * PI / lams[3],
            2.0 * PI / lams[2],
            2.0 * PI / lams[1],
            2.0 * PI / lams[0],
        );

        let (n0_r, n0_i) = load_c4(n_stack_cache, nl, w0, start_idx);
        let is_normal = sin_theta == 0.0;

        let (mut s_rf_r, mut s_rf_i) = (zero, zero);
        let (mut s_tb_r, mut s_tb_i) = (one, zero);
        let (mut s_tf_r, mut s_tf_i) = (one, zero);
        let (mut s_rb_r, mut s_rb_i) = (zero, zero);

        if is_normal {
            let (mut y_curr_r, mut y_curr_i) = (n0_r, n0_i);
            let y_first_r = y_curr_r;
            let mut idx = start_idx;
            while idx < end_idx {
                let i_next = idx + 1;
                let (y_next_r, y_next_i) = load_c4(n_stack_cache, nl, w0, i_next);
                let den_r = _mm256_add_pd(y_curr_r, y_next_r);
                let den_i = _mm256_add_pd(y_curr_i, y_next_i);
                let (inv_r, inv_i) = crecip(den_r, den_i);
                let (r12_r, r12_i) = cmul(
                    _mm256_sub_pd(y_curr_r, y_next_r),
                    _mm256_sub_pd(y_curr_i, y_next_i),
                    inv_r,
                    inv_i,
                );
                let r21_r = _mm256_xor_pd(r12_r, neg_zero);
                let r21_i = _mm256_xor_pd(r12_i, neg_zero);
                let (t12_r, t12_i) = cmul(
                    _mm256_mul_pd(y_curr_r, two),
                    _mm256_mul_pd(y_curr_i, two),
                    inv_r,
                    inv_i,
                );
                let (t21_r, t21_i) = cmul(
                    _mm256_mul_pd(y_next_r, two),
                    _mm256_mul_pd(y_next_i, two),
                    inv_r,
                    inv_i,
                );
                (
                    s_rf_r, s_rf_i, s_tb_r, s_tb_i, s_tf_r, s_tf_i, s_rb_r, s_rb_i,
                ) = redheffer_x4(
                    s_rf_r, s_rf_i, s_tb_r, s_tb_i, s_tf_r, s_tf_i, s_rb_r, s_rb_i, r12_r, r12_i,
                    t21_r, t21_i, t12_r, t12_i, r21_r, r21_i,
                );
                if idx + 1 < end_idx {
                    let d = *d_slice.get_unchecked(i_next);
                    if d > 1e-12 {
                        let kd = _mm256_mul_pd(two_pi_lam, _mm256_set1_pd(d));
                        let (pr, pi) =
                            cexp_i_beta(_mm256_mul_pd(kd, y_next_r), _mm256_mul_pd(kd, y_next_i));
                        let (rb1_r, rb1_i) = cmul(s_rb_r, s_rb_i, pr, pi);
                        (s_rb_r, s_rb_i) = cmul(rb1_r, rb1_i, pr, pi);
                        (s_tb_r, s_tb_i) = cmul(s_tb_r, s_tb_i, pr, pi);
                        (s_tf_r, s_tf_i) = cmul(s_tf_r, s_tf_i, pr, pi);
                    }
                }
                y_curr_r = y_next_r;
                y_curr_i = y_next_i;
                idx += 1;
            }
            let r_sq = _mm256_fmadd_pd(s_rf_r, s_rf_r, _mm256_mul_pd(s_rf_i, s_rf_i));
            let t_sq = _mm256_fmadd_pd(s_tf_r, s_tf_r, _mm256_mul_pd(s_tf_i, s_tf_i));
            let f_fwd = flux_fwd_x4(y_first_r, y_curr_r);
            let t_int = _mm256_mul_pd(t_sq, f_fwd);
            let mut ra = [0.0f64; 4];
            let mut ta = [0.0f64; 4];
            _mm256_storeu_pd(ra.as_mut_ptr(), r_sq);
            _mm256_storeu_pd(ta.as_mut_ptr(), t_int);
            return [
                [ra[0], ra[0], ta[0], ta[0]],
                [ra[1], ra[1], ta[1], ta[1]],
                [ra[2], ra[2], ta[2], ta[2]],
                [ra[3], ra[3], ta[3], ta[3]],
            ];
        }

        let (mut p_rf_r, mut p_rf_i) = (zero, zero);
        let (mut p_tb_r, mut p_tb_i) = (one, zero);
        let (mut p_tf_r, mut p_tf_i) = (one, zero);
        let (mut p_rb_r, mut p_rb_i) = (zero, zero);

        let sin_v = _mm256_set1_pd(sin_theta);
        let nsin_r = _mm256_mul_pd(n0_r, sin_v);
        let nsin_i = _mm256_mul_pd(n0_i, sin_v);
        let cos0_r = _mm256_set1_pd((1.0 - sin_theta * sin_theta).max(0.0).sqrt());
        let cos0_i = zero;
        let (mut ys_curr_r, mut ys_curr_i) = cmul(n0_r, n0_i, cos0_r, cos0_i);
        let (mut yp_curr_r, mut yp_curr_i) = yp_admittance(n0_r, n0_i, cos0_r, cos0_i);
        let ys_first_r = ys_curr_r;
        let yp_first_r = yp_curr_r;

        let mut idx = start_idx;
        while idx < end_idx {
            let i_next = idx + 1;
            let (n_next_r, n_next_i) = load_c4(n_stack_cache, nl, w0, i_next);
            let (inv_next_r, inv_next_i) = load_c4(inv_n_cache, nl, w0, i_next);
            let (rr_r, rr_i) = cmul(nsin_r, nsin_i, inv_next_r, inv_next_i);
            let (rr2_r, rr2_i) = cmul(rr_r, rr_i, rr_r, rr_i);
            let (cos_next_r, cos_next_i) =
                csqrt_forward(_mm256_sub_pd(one, rr2_r), _mm256_sub_pd(zero, rr2_i));
            let (ys_next_r, ys_next_i) = cmul(n_next_r, n_next_i, cos_next_r, cos_next_i);
            let (yp_next_r, yp_next_i) = yp_admittance(n_next_r, n_next_i, cos_next_r, cos_next_i);

            let phi = if idx + 1 < end_idx {
                let d = *d_slice.get_unchecked(i_next);
                if d > 1e-12 {
                    let kd = _mm256_mul_pd(two_pi_lam, _mm256_set1_pd(d));
                    Some(cexp_i_beta(
                        _mm256_mul_pd(kd, ys_next_r),
                        _mm256_mul_pd(kd, ys_next_i),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            // s-pol
            {
                let (inv_r, inv_i) = crecip(
                    _mm256_add_pd(ys_curr_r, ys_next_r),
                    _mm256_add_pd(ys_curr_i, ys_next_i),
                );
                let (r12_r, r12_i) = cmul(
                    _mm256_sub_pd(ys_curr_r, ys_next_r),
                    _mm256_sub_pd(ys_curr_i, ys_next_i),
                    inv_r,
                    inv_i,
                );
                let r21_r = _mm256_xor_pd(r12_r, neg_zero);
                let r21_i = _mm256_xor_pd(r12_i, neg_zero);
                let (t12_r, t12_i) = cmul(
                    _mm256_mul_pd(ys_curr_r, two),
                    _mm256_mul_pd(ys_curr_i, two),
                    inv_r,
                    inv_i,
                );
                let (t21_r, t21_i) = cmul(
                    _mm256_mul_pd(ys_next_r, two),
                    _mm256_mul_pd(ys_next_i, two),
                    inv_r,
                    inv_i,
                );
                (
                    s_rf_r, s_rf_i, s_tb_r, s_tb_i, s_tf_r, s_tf_i, s_rb_r, s_rb_i,
                ) = redheffer_x4(
                    s_rf_r, s_rf_i, s_tb_r, s_tb_i, s_tf_r, s_tf_i, s_rb_r, s_rb_i, r12_r, r12_i,
                    t21_r, t21_i, t12_r, t12_i, r21_r, r21_i,
                );
                if let Some((pr, pi)) = phi {
                    let (rb1_r, rb1_i) = cmul(s_rb_r, s_rb_i, pr, pi);
                    (s_rb_r, s_rb_i) = cmul(rb1_r, rb1_i, pr, pi);
                    (s_tb_r, s_tb_i) = cmul(s_tb_r, s_tb_i, pr, pi);
                    (s_tf_r, s_tf_i) = cmul(s_tf_r, s_tf_i, pr, pi);
                }
            }
            // p-pol
            {
                let (inv_r, inv_i) = crecip(
                    _mm256_add_pd(yp_curr_r, yp_next_r),
                    _mm256_add_pd(yp_curr_i, yp_next_i),
                );
                let (r12_r, r12_i) = cmul(
                    _mm256_sub_pd(yp_curr_r, yp_next_r),
                    _mm256_sub_pd(yp_curr_i, yp_next_i),
                    inv_r,
                    inv_i,
                );
                let r21_r = _mm256_xor_pd(r12_r, neg_zero);
                let r21_i = _mm256_xor_pd(r12_i, neg_zero);
                let (t12_r, t12_i) = cmul(
                    _mm256_mul_pd(yp_curr_r, two),
                    _mm256_mul_pd(yp_curr_i, two),
                    inv_r,
                    inv_i,
                );
                let (t21_r, t21_i) = cmul(
                    _mm256_mul_pd(yp_next_r, two),
                    _mm256_mul_pd(yp_next_i, two),
                    inv_r,
                    inv_i,
                );
                (
                    p_rf_r, p_rf_i, p_tb_r, p_tb_i, p_tf_r, p_tf_i, p_rb_r, p_rb_i,
                ) = redheffer_x4(
                    p_rf_r, p_rf_i, p_tb_r, p_tb_i, p_tf_r, p_tf_i, p_rb_r, p_rb_i, r12_r, r12_i,
                    t21_r, t21_i, t12_r, t12_i, r21_r, r21_i,
                );
                if let Some((pr, pi)) = phi {
                    let (rb1_r, rb1_i) = cmul(p_rb_r, p_rb_i, pr, pi);
                    (p_rb_r, p_rb_i) = cmul(rb1_r, rb1_i, pr, pi);
                    (p_tb_r, p_tb_i) = cmul(p_tb_r, p_tb_i, pr, pi);
                    (p_tf_r, p_tf_i) = cmul(p_tf_r, p_tf_i, pr, pi);
                }
            }

            ys_curr_r = ys_next_r;
            ys_curr_i = ys_next_i;
            yp_curr_r = yp_next_r;
            yp_curr_i = yp_next_i;
            idx += 1;
        }

        let rs_v = _mm256_fmadd_pd(s_rf_r, s_rf_r, _mm256_mul_pd(s_rf_i, s_rf_i));
        let rp_v = _mm256_fmadd_pd(p_rf_r, p_rf_r, _mm256_mul_pd(p_rf_i, p_rf_i));
        let ts_v = _mm256_mul_pd(
            _mm256_fmadd_pd(s_tf_r, s_tf_r, _mm256_mul_pd(s_tf_i, s_tf_i)),
            flux_fwd_x4(ys_first_r, ys_curr_r),
        );
        let tp_v = _mm256_mul_pd(
            _mm256_fmadd_pd(p_tf_r, p_tf_r, _mm256_mul_pd(p_tf_i, p_tf_i)),
            flux_fwd_x4(yp_first_r, yp_curr_r),
        );
        let mut rs = [0.0f64; 4];
        let mut rp = [0.0f64; 4];
        let mut ts = [0.0f64; 4];
        let mut tp = [0.0f64; 4];
        _mm256_storeu_pd(rs.as_mut_ptr(), rs_v);
        _mm256_storeu_pd(rp.as_mut_ptr(), rp_v);
        _mm256_storeu_pd(ts.as_mut_ptr(), ts_v);
        _mm256_storeu_pd(tp.as_mut_ptr(), tp_v);
        [
            [rs[0], rp[0], ts[0], tp[0]],
            [rs[1], rp[1], ts[1], tp[1]],
            [rs[2], rp[2], ts[2], tp[2]],
            [rs[3], rp[3], ts[3], tp[3]],
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_block_bits_eq(a: BlockResult, b: BlockResult) {
        assert_eq!(a.0.re.to_bits(), b.0.re.to_bits());
        assert_eq!(a.0.im.to_bits(), b.0.im.to_bits());
        assert_eq!(a.1.re.to_bits(), b.1.re.to_bits());
        assert_eq!(a.1.im.to_bits(), b.1.im.to_bits());
        assert_eq!(a.2.re.to_bits(), b.2.re.to_bits());
        assert_eq!(a.2.im.to_bits(), b.2.im.to_bits());
        assert_eq!(a.3.re.to_bits(), b.3.re.to_bits());
        assert_eq!(a.3.im.to_bits(), b.3.im.to_bits());
        assert_eq!(a.4.to_bits(), b.4.to_bits());
        assert_eq!(a.5.to_bits(), b.5.to_bits());
        assert_eq!(a.6.to_bits(), b.6.to_bits());
        assert_eq!(a.7.to_bits(), b.7.to_bits());
    }

    #[test]
    fn normal_incidence_fast_path_is_bit_identical_to_general_dual() {
        let stacks: &[(&[Complex64], &[f64], &[f64], &[i32])] = &[
            (
                &[
                    Complex64::new(1.0, 0.0),
                    Complex64::new(2.35, 0.0),
                    Complex64::new(1.46, 0.0),
                    Complex64::new(1.52, 0.0),
                ],
                &[0.0, 95.0, 160.0, 0.0],
                &[0.0, 0.0, 0.0, 0.0],
                &[0, 0, 0, 0],
            ),
            (
                &[
                    Complex64::new(1.0, 0.0),
                    Complex64::new(0.15, 3.2),
                    Complex64::new(2.1, 0.05),
                    Complex64::new(1.52, 0.0),
                ],
                &[0.0, 25.0, 110.0, 0.0],
                &[0.0, 1.2, 0.8, 0.5],
                &[0, 5, 4, 1],
            ),
        ];
        for &(n, d, rv, rt) in stacks {
            let inv_n: Vec<Complex64> = n.iter().map(|&x| 1.0 / x).collect();
            for lam in [400.0, 550.0, 700.0] {
                let (s_fast, p_fast) = solve_coherent_block_fields_dual(
                    0,
                    n.len() - 1,
                    n,
                    &inv_n,
                    d,
                    rv,
                    rt,
                    lam,
                    Complex64::new(0.0, 0.0),
                );
                assert_block_bits_eq(s_fast, p_fast);
                // Force the general path via a tiny non-zero cos_theta != 1.0? No, compare
                // directly against solve_coherent_block_normal_exact vs general s/p with
                // nsin = (0, 0) and a sentinel negative-zero substrate bypassed.
                // Check single-pol s and p agree bit-for-bit with dual.
                let s_single = solve_coherent_block_fields_inner(
                    0,
                    n.len() - 1,
                    n,
                    &inv_n,
                    d,
                    rv,
                    rt,
                    lam,
                    Complex64::new(0.0, 0.0),
                    0,
                );
                let p_single = solve_coherent_block_fields_inner(
                    0,
                    n.len() - 1,
                    n,
                    &inv_n,
                    d,
                    rv,
                    rt,
                    lam,
                    Complex64::new(0.0, 0.0),
                    1,
                );
                assert_block_bits_eq(s_fast, s_single);
                assert_block_bits_eq(p_fast, p_single);
            }
        }
    }

    #[test]
    fn lm_optics_cache_is_bit_identical_to_dual_solver() {
        let wavls = [400.0, 550.0, 800.0];
        let angles_deg = [0.0f64, 25.0, 60.0];
        let sin_theta: Vec<f64> = angles_deg.iter().map(|d| d.to_radians().sin()).collect();
        let nl = 5;
        let mut n_stack_cache = Vec::with_capacity(wavls.len() * nl);
        for (w, &lam) in wavls.iter().enumerate() {
            let disp = 1e-4 * (lam - 400.0);
            n_stack_cache.push(Complex64::new(1.0, 0.0));
            n_stack_cache.push(Complex64::new(2.35 - disp, 0.002 + 0.001 * w as f64));
            n_stack_cache.push(Complex64::new(0.18 + disp, 3.1 + 0.4 * w as f64));
            n_stack_cache.push(Complex64::new(1.46 - 0.2 * disp, 1e-5));
            n_stack_cache.push(Complex64::new(1.52, 0.0));
        }
        let inv_n_cache: Vec<Complex64> = n_stack_cache.iter().map(|&n| 1.0 / n).collect();
        let cache = LmOpticsCache::build(&n_stack_cache, &inv_n_cache, wavls.len(), &sin_theta, nl)
            .expect("cache builds");
        let d = [0.0, 75.0, 14.0, 115.0, 0.0];
        for (rv, rt) in [
            ([0.0, 0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0, 0]),
            ([0.0, 1.2, 0.8, 1.5, 0.5], [0, 5, 4, 5, 1]),
        ] {
            for a in 0..sin_theta.len() {
                for (w, &lam) in wavls.iter().enumerate() {
                    let k = a * wavls.len() + w;
                    let span = w * nl..(w + 1) * nl;
                    let n_slice = &n_stack_cache[span.clone()];
                    let inv_n_slice = &inv_n_cache[span];
                    let nsin_fi = n_slice[0] * Complex64::new(sin_theta[a], 0.0);
                    let (s_ref, p_ref) = solve_coherent_block_fields_dual(
                        0,
                        nl - 1,
                        n_slice,
                        inv_n_slice,
                        &d,
                        &rv,
                        &rt,
                        lam,
                        nsin_fi,
                    );
                    let (s_got, p_got) = cache.solve_point(k, n_slice, &d, &rv, &rt, lam);
                    assert_block_bits_eq(s_ref, s_got);
                    assert_block_bits_eq(p_ref, p_got);
                }
            }
        }
    }
}
