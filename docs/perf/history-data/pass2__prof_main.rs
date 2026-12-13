use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

#[cfg(windows)]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut core::ffi::c_void;
    fn SetPriorityClass(hProcess: *mut core::ffi::c_void, dwPriorityClass: u32) -> i32;
}

fn raise_priority() {
    #[cfg(windows)]
    unsafe {
        SetPriorityClass(GetCurrentProcess(), 0x0000_0080); // HIGH_PRIORITY_CLASS
    }
}

use mimalloc::MiMalloc;
use num_complex::Complex64;
use rayon::prelude::*;

use navette::lsq::lm::LmConfig;
use navette::smatrix::coherent_block::solve_coherent_block_fields_dual;
use navette::smatrix::synthesis::config::ThinLayerPolicy;
use navette::smatrix::synthesis::context::DesignContext;
use navette::smatrix::synthesis::evaluator::SmatrixContext;
use navette::smatrix::synthesis::merit::{
    ConstraintKind, CurveId, MeritKey, MeritSpec, MeritTarget, Radians, SimTransform,
};
use navette::smatrix::synthesis::structure::{DesignStack, LayerSpec};

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

fn build_bench_eval() -> (DesignStack, SmatrixContext) {
    let nw = 61usize;
    let wavls: Vec<f64> = (0..nw).map(|i| 400.0 + 300.0 * (i as f64) / 60.0).collect();
    let angles_deg = [0.0_f64, 30.0_f64];
    let sin_theta: Vec<f64> = angles_deg.iter().map(|a| a.to_radians().sin()).collect();

    let ambient = LayerSpec::constant("ambient", 1.0, 0.0, 0.0, nw);
    let substrate = LayerSpec::constant("substrate", 1.52, 0.0, 0.0, nw);
    let mut films = Vec::new();
    for i in 0..6 {
        let mut h = LayerSpec::constant(&format!("film{}", 2 * i), 2.35, 0.0, 95.0, nw);
        h.optimize = true;
        let mut l = LayerSpec::constant(&format!("film{}", 2 * i + 1), 1.46, 0.0, 160.0, nw);
        l.optimize = true;
        films.push(h);
        films.push(l);
    }
    let stack = DesignStack::with_films(ambient, substrate, films).expect("stack");

    let mut spec = MeritSpec::new();
    let w_arc: Arc<[f64]> = wavls.as_slice().into();
    let tol_arc: Arc<[f64]> = vec![0.01; nw].into();
    let empty: Arc<[f64]> = Arc::from([]);
    for &ang in &angles_deg {
        let rad = Radians::from_degrees(ang).unwrap();
        let k_rs = spec.add_key(MeritKey { angle: rad, curve: CurveId::Rs }) as u32;
        spec.add_target(MeritTarget {
            key_idx: k_rs,
            env_idx: 0,
            wavelengths: w_arc.clone(),
            kind: ConstraintKind::Exact,
            transform: SimTransform::Linear,
            norm_factor: 1.0,
            normalized_targets: vec![0.0; nw].into(),
            tolerances: tol_arc.clone(),
            band: empty.clone(),
            phase: false,
            differential_passes: None,
            retardance: false,
            ratio: None,
            dispersion: None,
            stokes: None,
            weight: 1.0,
            integral: false,
            count_norm: None,
            point_weights: empty.clone(),
        }).unwrap();
        let k_tp = spec.add_key(MeritKey { angle: rad, curve: CurveId::Tp }) as u32;
        spec.add_target(MeritTarget {
            key_idx: k_tp,
            env_idx: 0,
            wavelengths: w_arc.clone(),
            kind: ConstraintKind::Exact,
            transform: SimTransform::Linear,
            norm_factor: 1.0,
            normalized_targets: vec![1.0; nw].into(),
            tolerances: tol_arc.clone(),
            band: empty.clone(),
            phase: false,
            differential_passes: None,
            retardance: false,
            ratio: None,
            dispersion: None,
            stokes: None,
            weight: 1.0,
            integral: false,
            count_norm: None,
            point_weights: empty.clone(),
        }).unwrap();
    }

    let ctx = SmatrixContext {
        wavls,
        sin_theta,
        spec,
        clamp_min_nm: 2.0,
        clamp_max_nm: 2000.0,
        thin_layer_policy: ThinLayerPolicy::Remove,
        lm: LmConfig {
            max_iterations: 2,
            ..LmConfig::default()
        },
        clamp_accumulator: Default::default(),
        envs: None,
    };
    (stack, ctx)
}

fn bench_us<F: FnMut()>(mut f: F, warmup: usize, blocks: usize, inner: usize) -> f64 {
    for _ in 0..warmup {
        for _ in 0..inner {
            f();
        }
    }
    let mut samples = Vec::with_capacity(blocks);
    for _ in 0..blocks {
        let t0 = Instant::now();
        for _ in 0..inner {
            f();
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6 / (inner as f64);
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn main() {
    raise_priority();
    let (stack, mut ctx) = build_bench_eval();
    let threads = rayon::current_num_threads();
    let nw = ctx.wavls.len();
    let na = ctx.sin_theta.len();
    let n_pts = na * nw;

    // Verify merit fingerprint
    let sim = ctx.simulate(&stack).unwrap();
    let merit = ctx.spec.merit(&sim, 1e6);
    println!(
        "=== RAYON_NUM_THREADS={} | merit={:.12} | fp={:016x} ===",
        threads,
        merit,
        merit.to_bits().swap_bytes()
    );

    // 1. solver_arrays (public flat f64)
    let t_sa = bench_us(|| { black_box(stack.solver_arrays()); }, 3, 11, 500);

    // 2. inv_n_cache
    let sa = stack.solver_arrays();
    let nl = sa.n_layers as usize;
    let n_cplx: Vec<Complex64> = sa
        .n_stack_cache
        .chunks_exact(2)
        .map(|c| Complex64::new(c[0], c[1]))
        .collect();
    let t_inv = bench_us(
        || {
            let v: Vec<Complex64> = n_cplx.iter().map(|&n| 1.0 / n).collect();
            black_box(v);
        },
        3,
        11,
        500,
    );
    let inv_n: Vec<Complex64> = n_cplx.iter().map(|&n| 1.0 / n).collect();

    // 3. Pure serial solve_coherent_block_fields_dual x 122 points (zero alloc)
    let t_kernel_serial = bench_us(
        || {
            let mut acc = 0.0_f64;
            for k in 0..n_pts {
                let a = k / nw;
                let w = k % nw;
                let lam = ctx.wavls[w];
                let span = w * nl..(w + 1) * nl;
                let n_slice = &n_cplx[span.clone()];
                let inv_slice = &inv_n[span];
                let nsin_fi = n_slice[0] * Complex64::new(ctx.sin_theta[a], 0.0);
                let (s, p) = solve_coherent_block_fields_dual(
                    0,
                    nl - 1,
                    n_slice,
                    inv_slice,
                    &sa.thicknesses,
                    &sa.rough_vals,
                    &sa.rough_types,
                    lam,
                    nsin_fi,
                );
                acc += s.4 + p.6;
            }
            black_box(acc);
        },
        3,
        11,
        120,
    );

    // 4. Pure parallel collect of solve_coherent_block_fields_dual (in current global pool)
    let min_len_item5 = 96usize.div_ceil(nl).min((n_pts / threads / 2).max(1));
    let t_kernel_par_item5 = bench_us(
        || {
            let pts: Vec<_> = (0..n_pts)
                .into_par_iter()
                .with_min_len(min_len_item5)
                .map(|k| {
                    let a = k / nw;
                    let w = k % nw;
                    let lam = ctx.wavls[w];
                    let span = w * nl..(w + 1) * nl;
                    let n_slice = &n_cplx[span.clone()];
                    let inv_slice = &inv_n[span];
                    let nsin_fi = n_slice[0] * Complex64::new(ctx.sin_theta[a], 0.0);
                    solve_coherent_block_fields_dual(
                        0,
                        nl - 1,
                        n_slice,
                        inv_slice,
                        &sa.thicknesses,
                        &sa.rough_vals,
                        &sa.rough_types,
                        lam,
                        nsin_fi,
                    )
                })
                .collect();
            black_box(pts);
        },
        3,
        11,
        120,
    );

    // 5. Full Rust ctx.simulate(&stack)
    let t_sim = bench_us(|| { black_box(ctx.simulate(&stack).unwrap()); }, 3, 11, 120);

    // 6. Full Rust ctx.simulate_with_deposits(&stack, &par_films)
    let par_films: Vec<usize> = (0..stack.films().len()).collect();
    let t_sim_dep = bench_us(
        || { black_box(ctx.simulate_with_deposits(&stack, &par_films).unwrap()); },
        3,
        11,
        40,
    );

    // 7. Full Rust ctx.refine_thicknesses(&mut stack) (2 iters)
    let t_refine = bench_us(
        || {
            let mut st = stack.clone();
            black_box(ctx.refine_thicknesses(&mut st).unwrap());
        },
        2,
        7,
        3,
    );

    // 8. Dedicated pools of 4, 8, 12, 16 threads (calling pool.install from main thread)
    let mut dedicated_results = Vec::new();
    for &nt in &[2usize, 4, 6, 8, 12, 16] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(nt).build().unwrap();
        let ml = (n_pts / (nt * 2)).max(1);
        let t_pool = bench_us(
            || {
                let pts: Vec<_> = pool.install(|| {
                    (0..n_pts)
                        .into_par_iter()
                        .with_min_len(ml)
                        .map(|k| {
                            let a = k / nw;
                            let w = k % nw;
                            let lam = ctx.wavls[w];
                            let span = w * nl..(w + 1) * nl;
                            let n_slice = &n_cplx[span.clone()];
                            let inv_slice = &inv_n[span];
                            let nsin_fi = n_slice[0] * Complex64::new(ctx.sin_theta[a], 0.0);
                            solve_coherent_block_fields_dual(
                                0,
                                nl - 1,
                                n_slice,
                                inv_slice,
                                &sa.thicknesses,
                                &sa.rough_vals,
                                &sa.rough_types,
                                lam,
                                nsin_fi,
                            )
                        })
                        .collect()
                });
                black_box(pts);
            },
            3,
            11,
            120,
        );
        dedicated_results.push((nt, t_pool));
    }

    // 9. spec.residuals + spec.merit
    let mut rbuf = Vec::new();
    let t_residuals = bench_us(|| { rbuf.clear(); ctx.spec.residuals(&sim, &mut rbuf).unwrap(); black_box(&rbuf); }, 3, 11, 500);
    let t_merit = bench_us(|| { black_box(ctx.spec.merit(&sim, 1e6)); }, 3, 11, 500);
    let t_stack_clone = bench_us(|| { black_box(stack.clone()); }, 3, 11, 500);

    println!("  solver_arrays (f64)        : {:8.3} us", t_sa);
    println!("  inv_n_cache (854x 1/n)     : {:8.3} us", t_inv);
    println!("  stack.clone()              : {:8.3} us", t_stack_clone);
    println!("  spec.residuals             : {:8.3} us", t_residuals);
    println!("  spec.merit                 : {:8.3} us", t_merit);
    println!("  kernel_serial (122 pts)    : {:8.3} us", t_kernel_serial);
    println!("  kernel_par (min_len={:2})    : {:8.3} us", min_len_item5, t_kernel_par_item5);
    println!("  ctx.simulate (Rust)        : {:8.3} us", t_sim);
    println!("  ctx.simulate_with_deposits : {:8.3} us  (deposits delta = {:.3} us)", t_sim_dep, t_sim_dep - t_sim);
    println!("  ctx.refine_thicknesses(2)  : {:8.3} us", t_refine);
    for (nt, t) in dedicated_results {
        println!("  dedicated pool ({:2}T)       : {:8.3} us", nt, t);
    }
}
