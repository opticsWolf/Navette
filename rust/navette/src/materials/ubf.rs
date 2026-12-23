// SPDX-License-Identifier: MPL-2.0
//! UBF (Monolog-Lorentz) Cody–Lorentz dielectric model.
//!
//! For each oscillator [Eg, Ec, β, A, Γ, γ] (β = 1/Eu), for E > 0:
//!
//!   ε₂(E) += (A/E) · [ln(1 + exp(β(E−Eg)))]^γ · E·Γ·Ec / ((E²−Ec²)² + Γ²E²)
//!
//! The oscillator array already carries β in column 2; the callers convert Eu.
//!
//! # ε₁
//!
//! ε₁(E) = ε∞ + (2/π) PV∫₀^∞ t·ε₂(t)/(t²−E²) dt, over the whole axis and
//! evaluated at the wanted energies only. No closed form is known for general
//! γ, so this is a quadrature, but one that converges exponentially. It does
//! not use [`crate::materials::kk`]: ε₂ falls only as E^(γ−4), and what that
//! grid drops above 80 eV reached 3e-2 in ε₁ for fitted films.
//!
//! With S(t) = ln(1 + e^x), x = β(t−Eg), D(t) = (t²−Ec²)² + Γ²t² and
//! C = A·Γ·Ec, extend the integral to t < 0 and put x = π·sinh(u). The branch
//! points of S^γ at x = ±iπ(2m+1) then all lie on the edges of the strip
//! |Im u| < π/2. Inside it the integrand is analytic but for simple poles at
//! t = ±E and at the roots ±p, ±q of D, all known exactly. The trapezoid rule
//! with step h, corrected by the residues of those poles, is therefore exact
//! to about exp(−π²/h):
//!
//!   Σⱼ wⱼ·2tⱼ/(tⱼ²−E²),   tⱼ = Eg + π·Eu·sinh(uⱼ),   uⱼ = (j+s)·h,
//!                          wⱼ = h·Eu·cosh(uⱼ)·C·S(tⱼ)^γ/D(tⱼ)
//!   + Σ_{z=±E} C·S(z)^γ/D(z) · cot(π(u_z/h − s))
//!   + 2Re Σ_{a=p,q} C·S(a)^γ·[cot(π(u_a/h − s)) + i] / ((a²−b²)(a²−E²))
//!
//! with b the other root. The part from t < 0 does not belong to the model and
//! is taken out by the same rule on t = −Eu·e^v; it is of relative size
//! exp(−γ·Eg/Eu) and skipped where that is negligible.
//!
//! The shift s is free. A node close to ±E would cancel against its cotangent,
//! so three shifted grids are built and each energy uses the one whose nodes
//! are farthest: two poles can spoil at most two of three.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use num_complex::Complex64;
use rayon::prelude::*;
use std::f64::consts::PI;

use crate::materials::common::PAR_THRESHOLD;
use crate::materials::units::energy_ev;

/// Trapezoid step in u; the discretisation error is about exp(−π²/STEP) = 6e-13.
const STEP: f64 = 0.35;
/// Relative size at which the integrand is cut off.
const TOL: f64 = 1e-12;
/// The same for S^γ below the gap, where the weight 1/D can be large.
const TAIL_TOL: f64 = 1e-16;
/// Offsets of the three interleaved grids, in steps.
const SHIFTS: [f64; 3] = [0.0, 1.0 / 3.0, 2.0 / 3.0];
/// Largest exponent γ. The transform diverges at 4, where ε₂ stops falling.
pub const GAMMA_MAX: f64 = 3.9;
/// How far Eg and γ may lie outside their limits and still count as on them:
/// a fit that ends at a bound lands there only to rounding.
const LIMIT_SLACK: f64 = 1e-12;

/// `osc` with Eg and γ that miss a limit by rounding put on it.
fn on_limits(osc: ArrayView2<f64>) -> Array2<f64> {
    let snap = |v: &mut f64, limit: f64| {
        if (*v - limit).abs() <= LIMIT_SLACK {
            *v = limit;
        }
    };
    let mut osc = osc.to_owned();
    for mut row in osc.rows_mut() {
        snap(&mut row[0], 0.0);
        snap(&mut row[5], 0.0);
        snap(&mut row[5], GAMMA_MAX);
    }
    osc
}

/// Band term [ln(1 + e^x)]^γ with overflow/underflow guards.
#[inline]
fn band(x: f64, y: f64) -> f64 {
    let base = if x > 50.0 {
        x
    } else if x < -50.0 {
        0.0
    } else {
        (1.0 + x.exp()).ln()
    };
    if y == 2.0 {
        base * base
    } else if y == 0.5 {
        base.sqrt()
    } else if y == 1.0 {
        base
    } else {
        base.powf(y)
    }
}

/// Monolog-Lorentz ε₂ at a single energy.
#[inline]
fn eps2_at(e: f64, osc: ArrayView2<f64>) -> f64 {
    if e < 1e-9 {
        return 0.0;
    }
    let e_sq = e * e;
    let mut val = 0.0;
    for row in osc.rows() {
        let (eg, ec, beta, a, g, y) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        let denom = (e_sq - ec * ec).powi(2) + (g * e).powi(2);
        let lorentz = (e * g * ec) / denom;
        val += (a / e) * band(beta * (e - eg), y) * lorentz;
    }
    val
}

/// Monolog-Lorentz ε₂ over an energy array (parallel above the threshold).
pub fn eps2_monolog(energies: &[f64], osc: ArrayView2<f64>) -> Vec<f64> {
    if energies.len() >= PAR_THRESHOLD {
        energies.par_iter().map(|&e| eps2_at(e, osc)).collect()
    } else {
        energies.iter().map(|&e| eps2_at(e, osc)).collect()
    }
}

/// S(x)^γ for real x, accurate far below the gap where [`band`] rounds to 0.
fn soft_pow(x: f64, y: f64) -> f64 {
    let ln_s = if x < -30.0 {
        x // ln(ln(1+q)) = x − q/2 …, q = e^x < 1e-13
    } else if x < 0.0 {
        x.exp().ln_1p().ln()
    } else {
        (x + (-x).exp().ln_1p()).ln()
    };
    (y * ln_s).exp()
}

/// ln(1 + z) without cancellation for small z.
fn ln_1p_c(z: Complex64) -> Complex64 {
    Complex64::new(
        0.5 * (2.0 * z.re + z.norm_sqr()).ln_1p(),
        z.im.atan2(1.0 + z.re),
    )
}

/// S(x)^γ continued into the plane cut along ±i[π, ∞). Left of the imaginary
/// axis S winds like e^x, so the principal power would be on the wrong sheet
/// for |Im x| > π.
fn soft_pow_c(x: Complex64, y: f64) -> Complex64 {
    let ln_s = if x.re < 0.0 {
        let q = x.exp();
        let r = if q.norm_sqr() < 1e-10 {
            -q / 2.0 + q * q * (5.0 / 24.0)
        } else {
            (ln_1p_c(q) / q).ln()
        };
        x + r
    } else {
        (x + ln_1p_c((-x).exp())).ln()
    };
    (ln_s * y).exp()
}

/// asinh, reflected so that a large negative real part does not cancel.
fn asinh_c(z: Complex64) -> Complex64 {
    if z.re < 0.0 {
        return -asinh_c(-z);
    }
    (z + (z * z + 1.0).sqrt()).ln()
}

/// cot(z) + i for Im z > 0; tends to 0 upwards.
fn cot_plus_i(z: Complex64) -> Complex64 {
    let e = (Complex64::new(0.0, 2.0) * z).exp();
    Complex64::new(0.0, -2.0) * e / (1.0 - e)
}

/// Distance of `u` (in steps) from the nearest node of the grid with offset `s`.
#[inline]
fn node_distance(u: f64, s: f64) -> f64 {
    let d = u - s;
    (d - d.round()).abs()
}

/// One trapezoid grid, with everything that does not depend on E.
struct Grid {
    t: Vec<f64>,
    /// 2·t·w
    w: Vec<f64>,
    /// Coefficients of 1/(p²−E²) and 1/(q²−E²).
    pole: [Complex64; 2],
}

impl Grid {
    /// Σ 2·t·w / (t²−E²), in four lanes so that it vectorises.
    fn sum(&self, e: f64) -> f64 {
        let mut acc = [0.0f64; 4];
        let ((t4, t_rest), (w4, w_rest)) = (self.t.as_chunks::<4>(), self.w.as_chunks::<4>());
        let rest: f64 = t_rest
            .iter()
            .zip(w_rest)
            .map(|(&t, &w)| w / ((t - e) * (t + e)))
            .sum();
        for (t, w) in t4.iter().zip(w4) {
            for k in 0..4 {
                acc[k] += w[k] / ((t[k] - e) * (t[k] + e));
            }
        }
        acc.iter().sum::<f64>() + rest
    }
}

/// One oscillator, prepared for ε₁ at any energy.
struct Oscillator {
    eg: f64,
    ec: f64,
    beta: f64,
    c: f64,
    g: f64,
    y: f64,
    /// p², q²: the squared roots of D in the upper half-plane.
    root_sq: [Complex64; 2],
    /// Whole axis, x = π·sinh(u).
    axis: [Grid; 3],
    /// The part from t < 0, t = −Eu·e^v, unless negligible.
    below_zero: Option<[Grid; 3]>,
}

impl Oscillator {
    /// `Ok(None)` for an oscillator without weight. `e_min` is the lowest
    /// energy that will be asked for.
    fn new(row: ArrayView1<f64>, e_min: f64) -> Result<Option<Self>, String> {
        let (eg, ec, beta, a, g, y) = (row[0], row[1], row[2], row[3], row[4], row[5]);
        if row.iter().any(|v| !v.is_finite()) {
            return Err("oscillator parameters must be finite, with Eu > 0".into());
        }
        if beta <= 0.0 {
            return Err("Eu must be > 0".into());
        }
        if eg < 0.0 {
            return Err(format!("Eg must be >= 0, got {eg}"));
        }
        if !(0.0..=GAMMA_MAX).contains(&y) {
            return Err(format!(
                "gamma must be in 0..={GAMMA_MAX}, got {y} (eps1 diverges at 4)"
            ));
        }
        let c = a * g * ec;
        if c == 0.0 {
            return Ok(None);
        }
        let (ec, g) = (ec.abs(), g.abs());
        // At γ = 0 neither Eg nor Eu has any effect. Fixed values keep them out
        // of the grid too: its rounding would look like a slope to a fit.
        let (eg, beta) = if y == 0.0 {
            (0.0, 1.0 / ec)
        } else {
            (eg, beta)
        };
        let eu = 1.0 / beta;
        let roots = Self::roots(ec, g);
        let root_sq = [roots[0] * roots[0], roots[1] * roots[1]];
        let residue = [
            2.0 * c / (root_sq[0] - root_sq[1]),
            2.0 * c / (root_sq[1] - root_sq[0]),
        ];

        // Cut the grids where S^γ or 1/D has fallen by TOL.
        let decay = -TOL.ln();
        let feature = ec.max(eg).max(g);
        let top = (feature.ln() + decay / (4.0 - y)).exp();
        let d_floor = feature * TOL.powf(-0.25);
        let s_floor = if y > 0.0 {
            -TAIL_TOL.ln() / y
        } else {
            f64::INFINITY
        }; // in x

        // C·S^γ/D, written so that D does not overflow far out.
        let strength = |t: f64| {
            let s = soft_pow(beta * (t - eg), y);
            if t.abs() > 1e15 {
                // here t > 0 and S = βt
                return c * (y * beta.ln() + (y - 4.0) * t.ln()).exp();
            }
            c * s / (((t - ec) * (t + ec)).powi(2) + (g * t).powi(2))
        };

        let u_lo = -(s_floor.min((d_floor + eg) * beta) / PI).asinh();
        let u_hi = (top * beta / PI).asinh();
        let u_root = roots.map(|r| asinh_c((r - eg) * (beta / PI)));
        let f_root = roots.map(|r| soft_pow_c((r - eg) * beta, y));
        let axis = SHIFTS.map(|s| {
            Self::grid(
                u_lo,
                u_hi,
                s,
                u_root,
                [0, 1].map(|i| residue[i] * f_root[i]),
                |u| {
                    let t = eg + PI * eu * u.sinh();
                    (t, STEP * eu * u.cosh() * strength(t))
                },
            )
        });

        let below_zero = ((-y * eg * beta).exp() > TAIL_TOL).then(|| {
            // Falls as t² towards 0, below every scale of the integrand.
            let scale = e_min.min(eu).min(roots[0].norm()).min(roots[1].norm());
            let v_lo = (scale * beta).ln() - decay / 2.0;
            let v_hi = s_floor.min(d_floor * beta).ln();
            let v_root = roots.map(|r| (r * beta).ln());
            // Of ±p, ±q only those right of the imaginary axis are in reach.
            let coef = [0, 1].map(|i| {
                if roots[i].re > 1e-9 * ec {
                    residue[i] * soft_pow_c((-roots[i] - eg) * beta, y)
                } else {
                    Complex64::ZERO
                }
            });
            SHIFTS.map(|s| {
                Self::grid(v_lo, v_hi, s, v_root, coef, |v| {
                    let t = eu * v.exp();
                    (t, STEP / PI * t * strength(-t))
                })
            })
        });
        Ok(Some(Self {
            eg,
            ec,
            beta,
            c,
            g,
            y,
            root_sq,
            axis,
            below_zero,
        }))
    }

    /// The roots p, q of D(t) = (t²−p²)(t²−q²) in the upper half-plane. They
    /// meet at Γ = 2Ec, where the partial fractions need them kept apart.
    fn roots(ec: f64, g: f64) -> [Complex64; 2] {
        let d = (ec - g / 2.0) * (ec + g / 2.0);
        let gap = 1e-5 * ec;
        if d <= -gap * gap {
            // Overdamped: both imaginary, with |p|·|q| = Ec².
            let p = g / 2.0 + (-d).sqrt();
            return [Complex64::new(0.0, p), Complex64::new(0.0, ec * ec / p)];
        }
        let re = d.max(gap * gap).sqrt();
        [Complex64::new(re, g / 2.0), Complex64::new(-re, g / 2.0)]
    }

    fn grid(
        lo: f64,
        hi: f64,
        shift: f64,
        u_root: [Complex64; 2],
        coef: [Complex64; 2],
        node: impl Fn(f64) -> (f64, f64),
    ) -> Grid {
        let (first, last) = ((lo / STEP).ceil() as i64, (hi / STEP).ceil() as i64);
        let (t, w) = (first..=last)
            .map(|j| {
                let (t, w) = node((j as f64 + shift) * STEP);
                (t, 2.0 * t * w)
            })
            .unzip();
        let pole = [0, 1].map(|i| {
            if coef[i] == Complex64::ZERO {
                return coef[i];
            }
            coef[i] * cot_plus_i((u_root[i] / STEP - shift) * PI)
        });
        Grid { t, w, pole }
    }

    /// The oscillator's part of ε₁ − ε∞.
    fn eps1(&self, e: f64) -> f64 {
        let over_d = self.c / (((e - self.ec) * (e + self.ec)).powi(2) + (self.g * e).powi(2));
        let e_sq = e * e;
        let poles = |g: &Grid| {
            (g.pole[0] / (self.root_sq[0] - e_sq) + g.pole[1] / (self.root_sq[1] - e_sq)).re
        };
        let cot = |u: f64, s: f64| 1.0 / (PI * (u - s)).tan();
        let farthest = |clearance: &dyn Fn(f64) -> f64| {
            (0..3)
                .max_by(|&i, &j| clearance(SHIFTS[i]).total_cmp(&clearance(SHIFTS[j])))
                .expect("three grids")
        };

        let place = |t: f64| {
            let x = self.beta * (t - self.eg);
            ((x / PI).asinh() / STEP, over_d * soft_pow(x, self.y))
        };

        let (up, above) = place(e);
        let Some(grids) = &self.below_zero else {
            // S^γ is negligible at −E, and the grid ends above it.
            let i = farthest(&|s| node_distance(up, s));
            return self.axis[i].sum(e) + above * cot(up, SHIFTS[i]) + poles(&self.axis[i]);
        };
        let (um, below) = place(-e);
        let i = farthest(&|s| node_distance(up, s).min(node_distance(um, s)));
        let s = SHIFTS[i];
        let whole =
            self.axis[i].sum(e) + above * cot(up, s) + below * cot(um, s) + poles(&self.axis[i]);
        let v = (e * self.beta).ln() / STEP;
        let i = farthest(&|s| node_distance(v, s));
        whole + grids[i].sum(e) + below * cot(v, SHIFTS[i]) + poles(&grids[i])
    }
}

/// UBF Cody–Lorentz complex refractive index. `osc` is (N, 6): (Eg, Ec, β, A, Γ, γ).
/// Returns `Err` for a wavelength that is not positive and finite, or an
/// oscillator the transform does not exist for (Eu ≤ 0, Eg < 0, γ outside
/// 0..=[`GAMMA_MAX`]).
pub fn ubf_nk(
    wavelength_nm: ArrayView1<f64>,
    osc: ArrayView2<f64>,
    eps_inf: f64,
) -> Result<Array1<Complex64>, String> {
    let target: Vec<f64> = wavelength_nm.iter().map(|&w| energy_ev(w)).collect();
    if let Some(i) = target.iter().position(|e| !(e.is_finite() && *e > 0.0)) {
        return Err(format!(
            "wavelengths must be positive and finite, got {}",
            wavelength_nm[i]
        ));
    }
    let osc = on_limits(osc);
    let osc = osc.view();
    let e_min = target.iter().cloned().fold(f64::INFINITY, f64::min);
    let mut prepared = Vec::with_capacity(osc.nrows());
    for (i, row) in osc.rows().into_iter().enumerate() {
        prepared.extend(Oscillator::new(row, e_min).map_err(|e| format!("oscillator {i}: {e}"))?);
    }

    let nk = |&e: &f64| {
        let eps1 = eps_inf + prepared.iter().map(|o| o.eps1(e)).sum::<f64>();
        Complex64::new(eps1, eps2_at(e, osc)).sqrt()
    };
    let out: Vec<Complex64> = if target.len() * prepared.len() >= PAR_THRESHOLD {
        target.par_iter().map(nk).collect()
    } else {
        target.iter().map(nk).collect()
    };
    Ok(Array1::from(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ε₁ − ε∞ of one oscillator (Eg, Ec, Eu, A, Γ, γ).
    fn eps1(p: [f64; 6], e: f64) -> f64 {
        let row = Array1::from(vec![p[0], p[1], 1.0 / p[2], p[3], p[4], p[5]]);
        Oscillator::new(row.view(), e).unwrap().unwrap().eps1(e)
    }

    fn close(got: f64, want: f64, tol: f64, what: &str) {
        assert!(
            (got - want).abs() <= tol * want.abs(),
            "{what}: {got} vs {want}"
        );
    }

    /// 30-digit quadrature (mpmath). Weak and strong damping, a gap above the
    /// resonance, exponents up to the limit, a jump at E = 0.
    #[test]
    fn eps1_matches_high_precision_quadrature() {
        for (p, e, want) in [
            ([2.0, 3.0, 0.5, 20.0, 1.0, 0.5], 1.0, 3.3762265079697893),
            ([2.0, 3.0, 0.5, 20.0, 1.0, 0.5], 3.0, 0.3156112983395945),
            ([1.5, 3.0, 0.2, 10.0, 1.0, 2.0], 1.0, 64.73303522097119),
            ([1.5, 3.0, 0.2, 10.0, 1.0, 2.0], 3.0, 85.12964241919795),
            ([0.5, 5.0, 0.3, 4.0, 0.5, 1.3], 0.2, 5.264034248080012),
            ([0.5, 5.0, 0.3, 4.0, 0.5, 1.3], 5.0, 1.1575334325433635),
            ([6.0, 9.0, 0.05, 2.0, 20.0, 2.7], 2.0, 7892.2030042664965),
            ([6.0, 9.0, 0.05, 2.0, 20.0, 2.7], 6.0, 8430.936798920644),
            ([3.0, 0.01, 1.0, 1.0, 0.5, 0.3], 0.01, -201.17316170231473),
            ([3.0, 4.0, 0.1, 1.0, 1.0, 3.6], 2.0, 9245.51459072302),
            ([3.0, 4.0, 0.1, 1.0, 1.0, 3.9], 3.5, 154240.4444956984),
        ] {
            close(eps1(p, e), want, 5e-12, &format!("{p:?} at {e} eV"));
        }
    }

    /// γ = 0 has a closed form: with u = t² the integrand is rational.
    #[test]
    fn gamma_zero_matches_its_closed_form() {
        for (ec, g) in [(3.0, 1.0), (0.06, 0.03), (2.0, 7.0), (27.0, 0.06)] {
            for e in [0.03, 0.5, 2.9, 11.0, 90.0] {
                let [p, q] = Oscillator::roots(ec, g).map(|r| r * r);
                let r = Complex64::from(e * e);
                let sum = (-p).ln() / ((p - q) * (p - r))
                    + (-q).ln() / ((q - p) * (q - r))
                    + r.ln() / ((r - p) * (r - q));
                let want = -(g * ec / PI) * sum.re;
                // Relative to the oscillator's peak, of order 1/(Ec·min(Γ, Ec)).
                let got = eps1([1.0, ec, 0.2, 1.0, g, 0.0], e);
                let scale = 1.0 / (ec * g.min(ec));
                assert!(
                    (got - want).abs() < 1e-11 * scale,
                    "Ec={ec} Γ={g} E={e}: {got} vs {want}"
                );
            }
        }
    }

    /// At γ = 0 the band term is 1, so Eg and Eu must not move a single bit:
    /// a fit would take the difference for a slope and run after it.
    #[test]
    fn gamma_zero_does_not_depend_on_the_gap() {
        for e in [0.3, 2.9, 11.0] {
            let want = eps1([2.0, 4.0, 0.15, 10.0, 1.5, 0.0], e);
            for (eg, eu) in [(2.0 + 1e-7, 0.15), (0.0, 0.15), (7.0, 0.15), (2.0, 0.4)] {
                let got = eps1([eg, 4.0, eu, 10.0, 1.5, 0.0], e);
                assert_eq!(got.to_bits(), want.to_bits(), "Eg={eg} Eu={eu} E={e}");
            }
        }
    }

    #[test]
    fn a_limit_missed_by_rounding_counts_as_the_limit() {
        let wl = Array1::from(vec![300.0, 500.0]);
        let ask = |eg: f64, y: f64| {
            let osc = Array2::from_shape_vec((1, 6), vec![eg, 4.0, 10.0, 1.0, 1.0, y]).unwrap();
            ubf_nk(wl.view(), osc.view(), 1.0)
        };
        for (off, on) in [
            ((-1e-16, 1.0), (0.0, 1.0)),
            ((3.0, -1e-16), (3.0, 0.0)),
            ((3.0, GAMMA_MAX + 4e-15), (3.0, GAMMA_MAX)),
        ] {
            assert_eq!(ask(off.0, off.1).unwrap(), ask(on.0, on.1).unwrap());
        }
        assert!(ask(-1e-9, 1.0).is_err() && ask(3.0, GAMMA_MAX + 1e-9).is_err());
    }

    /// The roots of D meet at Γ = 2Ec; nothing may happen to ε₁ there.
    #[test]
    fn critical_damping_is_smooth() {
        let at = |g: f64| eps1([3.0, 4.0, 0.1, 1.0, g, 1.7], 2.5);
        let mid = at(8.0);
        for d in [1e-12, 1e-10, 1e-8] {
            let mean = 0.5 * (at(8.0 - d) + at(8.0 + d));
            close(mean, mid, 1e-9, &format!("Γ = 8 ± {d}"));
        }
    }

    /// The nodes must never meet an energy asked for, wherever it falls.
    #[test]
    fn eps1_is_smooth_in_energy() {
        for p in [
            [0.3, 5.0, 0.2, 4.0, 0.5, 0.4],
            [3.3, 4.3, 0.08, 30.0, 1.5, 1.5],
        ] {
            let e: Vec<f64> = (1..4000).map(|i| 0.5 + 0.0005 * i as f64).collect();
            let v: Vec<f64> = e.iter().map(|&e| eps1(p, e)).collect();
            let peak = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            for (w, e) in v.windows(5).zip(&e) {
                let d4 = w[0] - 4.0 * w[1] + 6.0 * w[2] - 4.0 * w[3] + w[4];
                assert!(d4.abs() < 1e-10 * peak, "{p:?} near {e}: {d4:.1e}");
            }
        }
    }

    #[test]
    fn no_upper_energy_limit() {
        // 5 nm = 248 eV: ε₁ − 1 → −(2/π)∫t·ε₂dt/E², small and negative.
        let osc = Array2::from_shape_vec((1, 6), vec![8.0, 10.0, 5.0, 40.0, 5.0, 1.0]).unwrap();
        let nk = ubf_nk(Array1::from(vec![5.0]).view(), osc.view(), 1.0).unwrap();
        assert!(nk[0].re < 1.0 && nk[0].re > 0.99, "{}", nk[0]);
    }

    #[test]
    fn refuses_what_has_no_transform() {
        let wl = Array1::from(vec![500.0]);
        let ask = |row: [f64; 6]| {
            let osc = Array2::from_shape_vec((1, 6), row.to_vec()).unwrap();
            ubf_nk(wl.view(), osc.view(), 1.0)
        };
        for (row, text) in [
            ([3.0, 4.0, 10.0, 1.0, 1.0, 4.0], "gamma must be in 0..=3.9"),
            ([3.0, 4.0, 10.0, 1.0, 1.0, -0.1], "gamma must be in"),
            ([-0.1, 4.0, 10.0, 1.0, 1.0, 1.0], "Eg must be >= 0"),
            ([3.0, 4.0, f64::INFINITY, 1.0, 1.0, 1.0], "Eu > 0"),
            ([3.0, 4.0, -10.0, 1.0, 1.0, 1.0], "Eu must be > 0"),
            ([3.0, f64::NAN, 10.0, 1.0, 1.0, 1.0], "finite"),
        ] {
            let err = ask(row).unwrap_err();
            assert!(err.contains("oscillator 0") && err.contains(text), "{err}");
        }
        // No weight, no contribution.
        let nk = ask([3.0, 4.0, 10.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!(nk[0], Complex64::new(1.0, 0.0));
        let osc = Array2::from_shape_vec((1, 6), vec![3.0, 4.0, 10.0, 1.0, 1.0, 1.0]).unwrap();
        assert!(ubf_nk(Array1::from(vec![0.0]).view(), osc.view(), 1.0).is_err());
    }
}
