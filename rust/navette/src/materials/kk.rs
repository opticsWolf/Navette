// SPDX-License-Identifier: MPL-2.0
//! FFT Kramers–Kronig (Hilbert) transform — shared by Cody-Lorentz,
//! Tauc-Lorentz and `BSplineEps`. UBF has its own ([`crate::materials::ubf`]).
//!
//! ε₁(E) = ε∞ + (1/π) PV∫ ε₂(E′)/(E′−E) dE′ over the whole axis, with ε₂ odd.
//! The grid is E = h, 2h, … N·h with h = `GRID_MAX`/`GRID_N`, so the odd
//! extension −N·h … N·h is one uniform lattice with its zero at E = 0, and the
//! integral is a discrete convolution with 2/(π·m) at odd lags m and 0 at even
//! ones (the band-limited Hilbert kernel). The pad length leaves room for every
//! lag, so the FFT evaluates a linear, not a circular, convolution.
//!
//! `realfft`'s inverse is unnormalised, so its output is scaled by 1/M.
//!
//! Up to 0.12.3 this module differed in three ways, each an error in ε₁: the
//! result was read back one sample low (a shift by h, up to ~1e-2 in n near an
//! absorption edge); the extension had no sample at E = 0; and the kernel was
//! the periodic −i·sgn(k), whose wrap-around lowered ε₁ by about
//! (2π/3)·∫E·ε₂dE/(M·h)². Parameters fitted with those versions absorb the
//! error and need a refit.
//!
//! # Modelling limits, both silent
//!
//! * **The grid stops at 80 eV** ([`GRID_MAX`], 15.5 nm). ε₂ above it does
//!   not contribute to ε₁ (up to 6e-4 for a broad oscillator at 12 eV, with
//!   ε₂ falling as E⁻³; slower tails lose far more), and a
//!   model queried beyond it gets the 80 eV value: the interpolation clamps.
//! * **The step is 9.8 meV.** Apart from that cut-off, ε₁ matches the analytic
//!   Lorentz pair to about 1e-5 of its peak for linewidths of 0.1 eV and more;
//!   lines narrower than ~30 meV are under-resolved, here and in the linear
//!   interpolation onto the target energies.

use std::sync::{Arc, OnceLock};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Number of points on the KK integration grid.
pub const GRID_N: usize = 8192;
/// Upper energy bound of the KK grid [eV].
pub const GRID_MAX: f64 = 80.0;
/// Lower energy bound of the KK grid [eV], also its step: 80/8192 = 0.009765625.
pub const GRID_MIN: f64 = GRID_MAX / GRID_N as f64;

/// Zero-padded transform length: next power of two ≥ 2·N+1 (= 32768 = 4·N).
/// The lags in use run from −(N−1) to 2·N, so none of them alias.
fn pad_len() -> usize {
    let mut m = 1usize;
    while m < 2 * GRID_N + 1 {
        m <<= 1;
    }
    m
}

struct KkPlan {
    m: usize,
    /// Imaginary part of the kernel's half-spectrum (a real odd kernel has no
    /// real part).
    kernel: Vec<f64>,
    r2c: Arc<dyn RealToComplex<f64>>,
    c2r: Arc<dyn ComplexToReal<f64>>,
}

static KK: OnceLock<KkPlan> = OnceLock::new();

fn plan() -> &'static KkPlan {
    KK.get_or_init(|| {
        let m = pad_len();
        let mut planner = RealFftPlanner::<f64>::new();
        let r2c = planner.plan_fft_forward(m);
        let mut lag = vec![0.0f64; m];
        for j in (1..m / 2).step_by(2) {
            let w = 2.0 / (std::f64::consts::PI * j as f64);
            lag[j] = w;
            lag[m - j] = -w;
        }
        let mut spec = r2c.make_output_vec();
        r2c.process(&mut lag, &mut spec).expect("rfft");
        let mut kernel: Vec<f64> = spec.iter().map(|c| c.im).collect();
        // An odd sequence has neither a DC nor a Nyquist component.
        kernel[0] = 0.0;
        kernel[m / 2] = 0.0;
        KkPlan {
            m,
            kernel,
            r2c,
            c2r: planner.plan_fft_inverse(m),
        }
    })
}

/// ε₁(grid) = eps_inf − Hilbert{ε₂}, on [`energy_grid`]. `eps2` must have
/// length [`GRID_N`].
pub fn kk_fft(eps2: &[f64], eps_inf: f64) -> Vec<f64> {
    assert_eq!(eps2.len(), GRID_N, "kk_fft expects GRID_N samples");
    let pl = plan();
    let n = GRID_N;
    let m = pl.m;

    // Odd extension about buf[N], the sample at E = 0.
    let mut buf = vec![0.0f64; m];
    for i in 0..n {
        buf[n - 1 - i] = -eps2[i];
        buf[n + 1 + i] = eps2[i];
    }

    let mut spec = pl.r2c.make_output_vec(); // length m/2 + 1
    pl.r2c.process(&mut buf, &mut spec).expect("rfft");

    // (a + bi)·(i·k) = −b·k + a·k·i
    for (c, &k) in spec.iter_mut().zip(&pl.kernel) {
        (c.re, c.im) = (-c.im * k, c.re * k);
    }

    let mut hilb = pl.c2r.make_output_vec(); // length m
    pl.c2r.process(&mut spec, &mut hilb).expect("irfft");

    let inv_m = 1.0 / (m as f64);
    hilb[n + 1..=2 * n]
        .iter()
        .map(|h| eps_inf - h * inv_m)
        .collect()
}

/// The KK grid: `GRID_MIN`, 2·`GRID_MIN`, … [`GRID_MAX`] (exact in binary).
pub fn energy_grid() -> Vec<f64> {
    (1..=GRID_N).map(|i| i as f64 * GRID_MIN).collect()
}

/// Linear interpolation matching `np.interp` (clamped at the endpoints).
/// `xp` ascending. Used to lift ε₁ from the KK grid onto target energies.
pub fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x <= xp[0] {
        return fp[0];
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let i = xp.partition_point(|&v| v <= x) - 1; // last index with v ≤ x
    let (x0, x1, f0, f1) = (xp[i], xp[i + 1], fp[i], fp[i + 1]);
    f0 + (f1 - f0) * (x - x0) / (x1 - x0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The analytic Lorentz pair (ε₂, ε₁ − 1).
    fn lorentz(e: f64, e0: f64, g: f64, f: f64) -> (f64, f64) {
        let d = (e * e - e0 * e0).powi(2) + (g * e).powi(2);
        (f * g * e / d, f * (e0 * e0 - e * e) / d)
    }

    fn errors(e0: f64, g: f64, f: f64) -> Vec<(f64, f64)> {
        let grid = energy_grid();
        let eps2: Vec<f64> = grid.iter().map(|&e| lorentz(e, e0, g, f).0).collect();
        let eps1 = kk_fft(&eps2, 1.0);
        grid.iter()
            .zip(&eps1)
            .filter(|(e, _)| **e < 60.0)
            .map(|(&e, &v)| (e, v - 1.0 - lorentz(e, e0, g, f).1))
            .collect()
    }

    #[test]
    fn the_grid_is_a_lattice_through_zero() {
        let g = energy_grid();
        assert_eq!(g.len(), GRID_N);
        assert_eq!((g[0], g[GRID_N - 1]), (GRID_MIN, GRID_MAX));
        assert!(g.windows(2).all(|w| w[1] - w[0] == GRID_MIN));
    }

    /// Every sample against the closed form. A read-back shifted by one sample
    /// misses the first two by 3e-2 and more.
    #[test]
    fn eps1_matches_the_analytic_lorentz_pair() {
        for (e0, g, f, tol) in [
            (4.0, 1.2, 25.0, 5e-5),
            (6.0, 0.5, 36.0, 5e-5),
            (8.0, 2.0, 64.0, 2e-4),
            (0.5, 0.1, 0.25, 5e-6),
        ] {
            let worst = errors(e0, g, f)
                .iter()
                .fold(0.0f64, |m, &(_, d)| m.max(d.abs()));
            assert!(worst < tol, "E0={e0} Γ={g}: {worst:.2e}");
        }
    }

    /// The periodic kernel lowered ε₁ by a near-constant 5e-3 here; what is
    /// left is the ε₂ above 80 eV that the grid drops.
    #[test]
    fn a_broad_uv_oscillator_leaves_no_offset_in_the_visible() {
        for (e, d) in errors(12.0, 5.0, 144.0) {
            assert!(
                !(1.0..5.0).contains(&e) || d.abs() < 4e-4,
                "{e} eV: {d:.2e}"
            );
        }
    }
}
