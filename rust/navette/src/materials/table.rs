// SPDX-License-Identifier: MPL-2.0
//! Tabulated and constant dispersion models.
//!
//! [`konstant_nk`] is a wavelength-independent `n + ik`.
//! [`table_nk`] linearly interpolates measured `(wavelength, n, k)` tables
//! with `np.interp` (clamped) semantics via [`crate::materials::kk::interp`].
//! Only linear interpolation is supported; resample exotic tables offline.

use ndarray::{Array1, ArrayView1};
use num_complex::Complex64;

use crate::materials::kk::interp;

/// Wavelength-independent `n + ik`.
pub fn konstant_nk(wavelength_nm: ArrayView1<f64>, n: f64, k: f64) -> Array1<Complex64> {
    let nk = Complex64::new(n, k);
    wavelength_nm.mapv(|_| nk)
}

/// Largest relative difference at which two table wavelengths count as equal.
/// Wide enough for a grid that went through `f32`, far below any real spacing.
const GRID_RTOL: f64 = 1e-6;

/// The lengths [`table_nk`] needs: at least 2 grid points, and one `n` and
/// (if given) one `k` value for each.
pub fn table_shape_check(grid: usize, n: usize, k: Option<usize>) -> Result<(), String> {
    if grid < 2 {
        return Err(format!("table_nk needs at least 2 grid points, got {grid}"));
    }
    if n != grid {
        return Err(format!("grid/n length mismatch ({grid} vs {n})"));
    }
    match k {
        Some(k) if k != grid => Err(format!("grid/k length mismatch ({grid} vs {k})")),
        _ => Ok(()),
    }
}

/// `n` and `k` share one grid in [`table_nk`], so a `k_data` table on another
/// grid would put its values at the wrong wavelengths. Refuse it instead.
pub(crate) fn table_k_grid_check(n_wl: &[f64], k_wl: &[f64]) -> Result<(), String> {
    let same = n_wl.len() == k_wl.len()
        && n_wl
            .iter()
            .zip(k_wl)
            .all(|(a, b)| (a - b).abs() <= GRID_RTOL * a.abs());
    if same {
        Ok(())
    } else {
        Err(
            "Table k_data must use the same wavelengths as n_data; resample one of them first"
                .to_string(),
        )
    }
}

/// Linear table lookup with `np.interp` (clamped) semantics.
///
/// `grid_wl` ascending in nm; `k_vals` may be `None` (→ `k = 0`).
/// `n_factor` / `k_factor` scale the interpolated values.
///
/// # Panics
///
/// If the lengths fail [`table_shape_check`]; run it first on user input.
#[allow(clippy::too_many_arguments)]
pub fn table_nk(
    wavelength_nm: ArrayView1<f64>,
    grid_wl: ArrayView1<f64>,
    n_vals: ArrayView1<f64>,
    k_vals: Option<ArrayView1<f64>>,
    n_factor: f64,
    k_factor: f64,
) -> Array1<Complex64> {
    if let Err(msg) = table_shape_check(
        grid_wl.len(),
        n_vals.len(),
        k_vals.as_ref().map(|k| k.len()),
    ) {
        panic!("{msg}");
    }
    let gw: Vec<f64> = grid_wl.to_vec();
    let nv: Vec<f64> = n_vals.to_vec();
    let kv: Option<Vec<f64>> = k_vals.map(|k| k.to_vec());
    wavelength_nm.mapv(|w| {
        let n = interp(w, &gw, &nv) * n_factor;
        let k = match &kv {
            Some(k) => interp(w, &gw, k) * k_factor,
            None => 0.0,
        };
        Complex64::new(n, k)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn konstant_is_flat() {
        let wl = array![400.0, 500.0, 600.0];
        let nk = konstant_nk(wl.view(), 1.5, 0.01);
        assert!(nk.iter().all(|&z| z == Complex64::new(1.5, 0.01)));
    }

    #[test]
    fn table_exact_at_nodes_and_clamped() {
        let grid = array![400.0, 500.0, 600.0];
        let n = array![1.0, 2.0, 3.0];
        let wl = array![400.0, 450.0, 600.0, 700.0];
        let nk = table_nk(wl.view(), grid.view(), n.view(), None, 1.0, 1.0);
        assert!((nk[0].re - 1.0).abs() < 1e-12);
        assert!((nk[1].re - 1.5).abs() < 1e-12);
        assert!((nk[2].re - 3.0).abs() < 1e-12);
        assert!((nk[3].re - 3.0).abs() < 1e-12); // clamped
        assert!(nk.iter().all(|&z| z.im == 0.0));
    }

    #[test]
    fn shape_check_names_the_mismatch() {
        assert!(table_shape_check(2, 2, None).is_ok());
        assert!(table_shape_check(3, 3, Some(3)).is_ok());
        for (got, want) in [
            (table_shape_check(1, 1, None), "at least 2 grid points"),
            (table_shape_check(3, 2, None), "grid/n length mismatch"),
            (table_shape_check(3, 3, Some(2)), "grid/k length mismatch"),
        ] {
            assert!(got.unwrap_err().contains(want));
        }
    }

    #[test]
    fn k_grid_must_match_up_to_f32_rounding() {
        let n = [400.1, 550.3, 700.7];
        assert!(table_k_grid_check(&n, &n).is_ok());
        assert!(table_k_grid_check(&n, &n.map(|w| f64::from(w as f32))).is_ok());
        assert!(table_k_grid_check(&n, &[400.1, 550.4, 700.7]).is_err());
        assert!(table_k_grid_check(&n, &[400.1, 700.7]).is_err());
        assert!(table_k_grid_check(&n, &[400.1, f64::NAN, 700.7]).is_err());
    }
}
