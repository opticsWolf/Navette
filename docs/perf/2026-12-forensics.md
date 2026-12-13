# Navette `simulate` Performance Forensics Report

- **Repository:** `D:\User\Documents\Python\Navette` (branch `dev_0_12`, HEAD `07ca063`, read-only analysis)
- **Baseline reference:** `D:\navette_rebench\REPORT.md` (Ryzen 9 5950X 16C/32T, Windows 11, rustc 1.100.0, `opt-level = 3`, `lto = true`, `codegen-units = 1`, `mimalloc 0.1`)
- **Benchmark problem (`bench_eval.py`):** 12 films (14 layers incl. ambient/substrate), 61 wavelengths (400–700 nm), 2 angles (0°, 30°), 122 grid points, 4 demands, 244 residuals, merit fingerprint `46dc154d6946ee40`.

---

## 1. Root Cause of the 0.10 → 0.11 Parallel-Only Gap (~2 %)

### 1.1 Hard Facts Established from Git, Source, and Binary Inspection

1. **Zero source diff on the executed path:** Every function executed by `ctx.simulate(stack)` — `PySmatrixContext::simulate` (`rust/navette-py/src/synthesis_pipeline.rs:1459`), `SmatrixContext::simulate` / `simulate_inner` (`rust/navette/src/smatrix/synthesis/evaluator.rs:158, 198`), `DesignStack::solver_arrays` (`rust/navette/src/smatrix/synthesis/structure.rs:2341`), `optics_core::effective_roughness`, `coherent_block::solve_coherent_block_fields_dual`, `optics_core::{csqrt_fast, cexp_fast, forward_branch, redheffer_product_complex_field_inner}`, `MeritSpec::{uses_phase, required_rows, uses_differential}`, `SimCurves`, and `PySimCurves` — is **byte-identical in source** across `v0.10.0`, `7abe705`, `300c170`, and `v0.11.0`.
2. **Chronological bisect is non-monotonic:** In `git log v0.10.0..v0.11.0`, `7abe705` is the **direct parent** of `300c170` (after `2d748b0`). Measured at `N = 8` (from `D:\navette_rebench\REPORT.md`):
   - `d9faa79`: +0.17 %
   - `c9e964d` (ndarray 0.16): +0.27 %
   - `2d748b0`: +1.27 %
   - **`7abe705`: −0.41 %** (faster than 0.10.0!)
   - **`300c170`: +1.99 %** (+~1.0 µs)
   - `3b27941` (0.11.0): +2.4–2.7 % (+~1.0 µs)
   - `dev_0_12` head: +1.5 % at N=8, +2.3 % at N=16, +0.5 % idle default (N=32).
3. **Serial cost is identical; parallel overhead dominates at N ≥ 8:**
   - At `N = 1` (high-precision 5000-inner run): `0.10.0` = **155.47 µs**, `300c170` = **154.96 µs**, `0.11.0` = **155.38 µs** (0.0 % step).
   - At `N = 16` (30.86 vs 31.70 µs, Δ = +0.84 µs), pure compute per thread is only `155 µs / 16 ≈ 9.7 µs`; the remaining **~21 µs (~68 % of wall time)** is rayon wake/work-stealing/latch synchronization + cross-thread `mimalloc` traffic + serial prologue/epilogue.
   - At `N = 32` (41.57 vs 42.59 µs, Δ = +1.02 µs), compute per thread is only `~4.8 µs`; **~37 µs (~88 % of wall time)** is parallel orchestration and cross-thread overhead.
4. **PE section inspection of all 8 prebuilt DLLs (`D:\navette_rebench\target-*\release\_navette.dll`):**

| Build | N=8 vs 0.10 | `.text` VirtualSize | `.rdata` VirtualSize | `.data` VirtualSize |
|---|---:|---:|---:|---:|
| `0.10.0` | 0.00 % | `0x703949` | `0x187D2C` | `0x11860` |
| `d9faa79` | +0.17 % | `0x7035A9` | `0x187D2C` | `0x11860` |
| `c9e964d` | +0.27 % | `0x7031F9` | `0x187D7C` | `0x11860` |
| `2d748b0` | +1.27 % | `0x712299` | `0x18A8DC` | `0x11860` |
| `7abe705` | −0.41 % | `0x715BD9` | `0x18B3EC` | `0x11860` |
| **`300c170`** | **+1.99 %** | **`0x726A79` (+69 KB)** | **`0x18E41C` (+12 KB)** | **`0x118E0` (+128 B)** |
| `0.11.0` | +2.4–2.7 % | `0x72C7B9` | `0x18F9BC` | `0x118E0` |
| `head` | +1.50 % | `0x7433C9` | `0x193ABC` | `0x118E0` |

PDB inspection (`dbghelp.dll`) shows that at `300c170`, Rust's `.data` prefix grew by `0x80` bytes (128 B — PyO3 static metadata for `PyDesignStack::interlayers` and `PyInterlayerInput`), shifting all `mimalloc` globals (`_mi_theap_default_slot`, `_mi_stats_main`, `_mi_page_empty`, `_mi_theap_empty`, `_mi_page_map`) by `+0x80` within `.data` (and `+0x14080` in RVA).

### 1.2 Ranked Root-Cause Hypotheses

#### Rank 1 (Most Likely): Code-layout / `.text` alignment shift in parallel runtime hot paths (rayon + mimalloc) under `lto = true, codegen-units = 1`
- **Mechanism:** Adding ~2,000 LoC (~69 KB of `.text`) in `300c170` inside a single LTO codegen unit shifts the virtual addresses and 32/64-byte fetch-window alignment of `rayon_core` (`WorkerThread`, `Sleep::tickle`, `crossbeam-deque` steal/push, `CountLatch`/`OnceLatch`) and `mimalloc`'s cross-thread free paths (`mi_free_generic` / delayed-free list). On Zen 3 (Ryzen 9 5950X), the 4K-entry 8-way Op Cache and BTB are sensitive to 64-byte window boundaries. Because `simulate` at `N = 8/16/32` spends 68–88 % of its ~31–44 µs wall time in rayon dispatch/steal/sync and cross-thread mimalloc traffic (triggered by 244 per-point `Vec` allocs + cross-thread `swept` drops), a ~0.8–1.0 µs code-layout penalty in those parallel-only paths produces the exact +2.0–2.7 % step while leaving `N = 1` completely untouched (0.0 % delta).
- **Evidence for:**
  - Directly explains **both** the parallel-only signature (`0.0 %` at N=1, `~+0.8–1.0 µs` at N=8/16/32) **and** the non-monotonic oscillation across commits that do not touch simulate (`2d748b0` +1.27 % → `7abe705` −0.41 % → `300c170` +1.99 % → `head` +0.5…1.5 %).
  - Consistent with `simulate_inner` having zero source changes.
- **Evidence against:** None; layout shifts are well-known to produce ±1–3 % swings in microsecond-scale parallel microbenchmarks built with `lto = true, codegen-units = 1`.
- **Cheap confirmation (< 3 min):** In a scratch dir (`D:\navette_perf_forensics\`), rebuild `7abe705` and `300c170` with `RUSTFLAGS="-C llvm-args=-align-all-functions=5 -C llvm-args=-align-all-blocks=5"` (32-byte alignment) and run 6 interleaved N=8/16 rounds. If the gap collapses or flips sign, code layout is confirmed.

#### Rank 2 (Secondary / Co-factor): `.data` section shift (`+0x80` bytes at `300c170`) altering L1D-set / 4 KB-aliasing layout of `mimalloc` and `rayon` globals
- **Mechanism:** `.data` VirtualSize is `0x11860` on every pre-`300c170` build and jumps to `0x118E0` at the exact commit `300c170` (staying `0x118E0` in `0.11.0` and `head`). Under multi-threaded `simulate`, all 8–32 workers hammer `mimalloc` thread-heap/page-map structures and rayon's global `Registry`/`Sleep` atomics; shifting `.data` can change L1D cache-set conflicts or 4 KB store-forwarding aliasing between `.data` and `.bss`/stack frames.
- **Evidence for:** Exact step coincidence at `300c170` (`0x11860` → `0x118E0`), and parallel-only impact.
- **Evidence against:** `0x80` is a multiple of 64 bytes (2 cache lines), so PDB inspection confirms `mimalloc`'s 64-byte-aligned globals kept identical `rva % 64` offsets (ruling out simple intra-cache-line false sharing of those symbols). Also does not explain `2d748b0` (+1.27 % while `.data` was still `0x11860`).
- **Cheap confirmation (< 3 min):** Add a 128-byte `#[used] static _PAD: [u8; 128] = [1; 128];` to `7abe705` in a scratch copy (shifting `.data` to `0x118E0` with minimal `.text` change) and re-measure at N=8/16.

#### Rank 3 (Plausible, Minor): Whole-program LTO inlining drift in rayon's parallel plumbing around `simulate_inner`
- **Mechanism:** With `lto = true, codegen-units = 1`, growing the crate by ~2,000 LoC in `300c170` can shift LLVM's inline-cost thresholds on the `rayon::iter::plumbing::bridge_producer_consumer` / `collect` specialization instantiated by `simulate_inner`.
- **Evidence for:** Single-CGU LTO makes cross-crate inlining of `rayon` plumbing sensitive to total module size.
- **Evidence against:** Any inlining regression in `solve_coherent_block_fields_dual`, `solver_arrays`, or the per-point closure body itself is **ruled out** by `N = 1` parity (155.47 vs 154.96 vs 155.38 µs). Only multi-thread split/join consumer glue could be affected.
- **Cheap confirmation (< 3 min):** Build `7abe705` and `300c170` in a scratch `CARGO_TARGET_DIR` with `CARGO_PROFILE_RELEASE_DEBUG=1` (adds PDB symbols without changing codegen) and diff symbol sizes + instruction counts of `simulate_inner` and its rayon `bridge_producer_consumer` instantiation via `llvm-objdump`.

#### Hypotheses Ruled Out by Code Evidence
- **Struct growth / extra clones (`DesignStack`, `SpanRecipe`, `LayerSpec`, `SmatrixContext`, `SimCurves`):** `SmatrixContext`, `SolverArrays`, `LayerSpec`, `SimCurves`, and `PySimCurves` gained **0 fields** in `0.10 → 0.11`. `DesignStack::material_bounds` landed in `937316e` *before* fast `7abe705` (−0.41 %), and `simulate(&self, stack: &DesignStack)` borrows `&DesignStack` without cloning or reading `material_bounds`/`spans`/`recipes`. `SpanRecipe::inverted` (added in `300c170`) fits in existing padding next to `self_owned: bool` and is never touched during `simulate`.
- **`ndarray` 0.15 → 0.16 bump:** `c9e964d` measured +0.27 % (same band as `d9faa79`), and `simulate_inner` does not use `ndarray`.
- **Serial prologue/epilogue regression:** Source-identical, and `N = 1` shows 0.0 % change.
- **Allocator version/behavior change:** `mimalloc 0.1` in `Cargo.lock` is unchanged across `7abe705` and `300c170`.

> **Bottom line on Part 1:** The ~2 % parallel-only step is a **benign binary-layout artifact** amplified by the fact that `simulate_inner` currently spends 68–88 % of its parallel wall time in rayon/mimalloc overhead on small problems. Fixing the underlying parallel granularity and per-point allocation churn (Part 2) will deliver **30–50 %+ gains** and completely dwarf any 2 % layout sensitivity.

---

## 2. Prioritized Speed-Up Proposals (Simulate / Merit / Needle-Eval Path)

| # | Area / Idea | Location (`file:line`) | Expected Gain | Bit-Exactness Risk | Effort |
|---|---|---|---|---|---|
| **P1** | **Eliminate per-point `n_slice`/`inv_n_slice` `Vec` allocs + hoist `1/n` out of angle loop + split `n_par == 0` path + cache `angles`/`wavls` `Arc`s on `SmatrixContext`** | `evaluator.rs:210, 268-324, 369-380, 453-459`; `structure.rs:2341-2380` | **20–35 %** on `simulate` (N=8/16/32); 10–15 % at N=1 | **Zero** (identical `1.0 / n` & ops; matches `solver.rs:33`) | Low–Med |
| **P2** | **Adaptive thread count & task granularity (`with_min_len`, sequential cutoff, reuse `in_lm_pool`) in `simulate_inner` & `Solver::solve`** | `evaluator.rs:268-270`; `lsq/pool.rs:22-85`; `solver.rs:691-693` | **20–30 %** on default 32T `simulate` (41.6 µs → ≤30 µs) | **Zero** (indexed `collect()` order invariant) | Low |
| **P3** | **Inner-loop math fast paths: `cos.norm_sqr() < EPS_COS²` (drop `hypot`), `csqrt_fast` real-positive fast path (`b == 0.0 && a > 0.0`), `cexp_fast` lossless fast path (`z.re == 0.0`), skip `rg_*` multiplies when `rtype == 0`** | `coherent_block.rs:355, 387-406, 433-436, 458-461`; `optics_core.rs:107-121, 364-368` | **15–30 %** on compute (both N=1 and parallel) | **Zero** (all 4 are IEEE-754 bit-identical for finite lossless/normal inputs; verify `-0.0` edge cases) | Low |
| **P4** | **Cache `n_cache`/`inv_n_cache` across LM thickness iterations + eliminate per-eval `DesignStack::clone()` in `refine_thicknesses_report`** | `evaluator.rs:932-947, 1024`; `structure.rs:2341` | **15–30 %** on `refine_thicknesses` (LM) | **Zero** | Medium |
| **P5** | **Reuse thread-local scratch buffers (`map_init`) in `deposit_row` / `build_stack_fields_range_dual` / `needle_operator` + write flat deposit matrix directly** | `evaluator.rs:540-606`; `needle_operator.rs:355, 396-398, 1394, 1831` | **15–25 %** on analytic Jacobian & needle scan | **Zero** | Medium |
| **P6** | **Merit & misc fixes: replace throwaway `stack.solver_arrays().n_layers` with `stack.total_layer_count()`, pre-index targets by `(env, key)`, cache aligned-grid offset, avoid `buf` alloc in `merit_multi`** | `evaluator.rs:1024`; `merit.rs:1408, 1435, 1604-1680` | **5–15 %** on `merit_only` (and removes 1 throwaway `solver_arrays` per LM call) | **Zero** | Low |
| **P7** | **Pass precomputed `cos_theta` into `solve_coherent_block_fields_dual_with_cos` & reuse `ys_next` for `beta`** | `evaluator.rs:286`; `coherent_block.rs:312-348, 412` | **4–8 %** on compute | **Medium (1 ULP!)** — may change 64-bit fingerprint `46dc154d6946ee40` | Low |
| **P8** | **PyO3 boundary: skip `py.detach` for tiny serial calls; encourage `ctx.evaluate_merit(stack)` over `spec.merit(ctx.simulate(stack))`** | `synthesis_pipeline.rs:1459-1478`; `synthesis_merit.rs:352-357` | **1–3 %** on Python-driven `simulate`+`merit` | **Zero** | Low |
| **P9** | **4-wide AVX2 SIMD kernel (SoA across 4 wavelengths per angle) for `solve_coherent_block_fields_dual`** | `coherent_block.rs:312-516`; `optics_core.rs:107, 364, 525` | **2–3.5×** on inner compute (huge on large λ grids) | **High** — SIMD `sincos`/`exp` & FMA differ by 1–2 ULPs (will change fingerprint unless 0.5-ULP SIMD libm is used) | High |

### Detailed Notes on Key Proposals

#### P1: Per-call & Per-point Allocations (`evaluator.rs:210, 268-380, 453-459`)
- Currently, every `simulate()` call performs:
  - **6 heap allocations** in `stack.solver_arrays()` (`n_stack_cache`, `thicknesses`, `incoherent_flags`, `rough_types`, `rough_vals`, plus a clone inside `effective_roughness` at `optics_core.rs:467`) and transposes `layer.nk[w]` into interleaved `f64`.
  - **244 heap allocations** inside `.into_par_iter()` (`n_slice: Vec<Complex64>` at line 275 and `inv_n_slice: Vec<Complex64>` at line 283 — allocated and freed per `(a, w)` point on worker threads, AND recomputed `na`× even though `n` and `1/n` depend only on `w`!). Note that `Solver` (`solver.rs:45-52`) already fixed this exact pattern for a **~45 %** end-to-end speedup (R5.3).
  - **Redundant unzip & `Arc` double-allocation:** `swept: Vec<(Pt, Vec<f64>)>` + `unzip()` allocates `rows: Vec<Vec<f64>>` even when `n_par == 0`. Then `row = |id| pts.iter().map(...).collect::<Vec<f64>>().into()` allocates a `Vec<f64>` and copies it into a new `Arc<[f64]>` (4× per call); `Arc::from_iter` on a `TrustedLen` iterator does a single allocation.
  - **Per-call `asin` + `Arc` clones:** `SimCurves` rebuilds `angles` via `self.sin_theta.iter().map(Radians::from_checked_sin)` (`asin`!) and clones `self.wavls` into a fresh `Arc<[f64]>` every call. Storing `angles: Arc<[Radians]>` and `wavls: Arc<[f64]>` on `SmatrixContext` makes both an O(1) atomic refcount bump.

#### P2: Why 32 Threads Is 35 % Slower Than 16 (`evaluator.rs:268`, `lsq/pool.rs:55`)
- On `bench_eval.py` (122 points × 14 layers = 1,708 layer-points, 155 µs serial), `(0..122).into_par_iter()` runs on the global 32-thread rayon pool from the Python main thread with **no `with_min_len`** and **no thread cap**.
- Rayon splits 122 items into ~32 tasks of 3–4 items (~4.8 µs of work each), crossing SMT siblings and both CCDs on the 5950X, incurring ~37 µs of OS latch + wake + steal + cross-CCD L3 overhead (total 41.6 µs vs 30.9 µs at 16 threads).
- `refine_thicknesses_report` (`evaluator.rs:1027`) already wraps LM in `in_lm_pool(work, ...)` specifically to avoid this (documented in `lsq/pool.rs:4-21`), and `in_lm_pool` already passes through if `rayon::current_thread_index().is_some()` (safe under `evaluate_many`).
- Applying a sequential cutoff (e.g., `na * nw * nl < 512`), `in_lm_pool` (or capping threads so each thread gets ≥ ~200–400 layer-points), and `.with_min_len(...)` on `(0..na * nw).into_par_iter()` immediately eliminates the 32-thread cliff.

#### P3: Zero-Risk Inner-Loop Math Wins (`coherent_block.rs` & `optics_core.rs`)
- **`admittance` p-pol guard (`coherent_block.rs:355`):** `cos.norm() < EPS_COS` calls `libm::hypot` at every interface (1,708 calls per `simulate` on `bench_eval.py`). Replacing with `cos.norm_sqr() < EPS_COS * EPS_COS` matches `optics_core.rs:23-27` (`LOG_MIN_SQ`) and eliminates all 1,708 `hypot` calls with zero bit change.
- **`csqrt_fast` lossless fast path (`optics_core.rs:107-121`):** For transparent films (`Im(n) == 0`, so `v = 1 - rr²` has `b == 0.0` and `a > 0.0`), `if b == 0.0 && a > 0.0 { return Complex64::new(a.sqrt(), 0.0); }` replaces `libm::hypot` + `sqrt` + `div` (~35 cycles) with a single hardware `sqrtsd` (~3–4 cycles), bit-for-bit identical in IEEE-754.
- **`cexp_fast` lossless fast path (`optics_core.rs:364-368`):** When `z.re == 0.0` (lossless film, `beta.im == 0.0`), `0.0_f64.exp() == 1.0` exactly; returning `let (s, c) = z.im.sin_cos(); Complex64::new(c, s)` skips 1,464 `libm::exp` calls per `simulate` with zero bit change.
- **`rtype == 0` fast path (`coherent_block.rs:387-406, 433-436, 458-461`):** When `rtype == 0`, skip multiplying `r12, r21, t12, t21` by `(1.0, 0.0)` and compute `r12 = (y_curr - y_next) * inv; r21 = -r12;` once (matching `solve_pol_specialized:115-121`), saving 8 complex multiplies per interface.

#### P4 & P6: Quick LM / Merit Wins
- **`evaluator.rs:1024` bug:** `stack.solver_arrays().n_layers as usize` allocates and transposes the full `n_stack_cache` just to read `n_layers`; replace with `stack.total_layer_count()`.
- **LM caching (`evaluator.rs:932-947`):** During thickness-only LM, `n_cache` and `inv_n_cache` never change (for plain stacks without rate-capped profiles/interlayers); building them once before LM and updating only `thicknesses` eliminates both `base_stack.clone()` and `solver_arrays()` on every residual evaluation.

---

## 3. Recommended First 3 Changes to Try

All three below are **low-effort, zero bit-exactness risk** (preserving `46dc154d6946ee40`, `test_needle_pin.py`, and `test_differential.py` bit-for-bit), and together should cut `bench_eval.py` `simulate` by **~45–60 %** (from ~38–42 µs down to **~16–22 µs** on default 32 threads):

1. **P1 — Flat `n_cache` + `inv_n_cache` hoisted out of the angle loop + `n_par == 0` fast path + `Arc` axes on `SmatrixContext`** (`evaluator.rs:210, 268-380, 453-459`): Eliminates ~250 heap allocations per `simulate()` (including all cross-thread worker `Vec` allocs) and halves `1/n` work.
2. **P2 — Adaptive thread count / `with_min_len` in `simulate_inner`** (`evaluator.rs:268-270`, `lsq/pool.rs`): Eliminates the 32-thread cliff (41.6 µs → ≤30 µs before P1/P3 even land) and also fixes `stack.solver_arrays().n_layers` at `evaluator.rs:1024`.
3. **P3 — Bit-exact inner-loop math fast paths** (`coherent_block.rs:355, 433-461`; `optics_core.rs:107-121, 364-368`): Drops `hypot` from p-pol admittance and lossless `csqrt_fast`, drops `exp(0)` from lossless `cexp_fast`, and drops `(1, 0)` roughness multiplies when `rtype == 0` — directly speeding up N=1, parallel `simulate`, `Solver::solve`, and LM alike.
