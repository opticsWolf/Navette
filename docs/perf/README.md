# Performance work: reports and open proposals

Records of the 0.12 performance work (December 2026), kept so the next
round starts from what is already known. The reports are copied as the
workers wrote them. Paths inside them under `D:\navette_perf_forensics\`
and `D:\navette_rebench\` point to raw timing data and build directories
on the development machine; those are not in the repository.

## Reports, in order

| File | What it covers |
|---|---|
| [2026-12-rebench-0.10-vs-0.11.md](2026-12-rebench-0.10-vs-0.11.md) | The suspected 0.10 to 0.11 slowdown. The ~5 % did not reproduce; a ~2 % parallel-only gap was code layout and vanished with forced function alignment. |
| [2026-12-forensics.md](2026-12-forensics.md) | Code reading of the hot paths and proposals P1 to P7. Its 45 to 60 % forecast was too high. |
| [2026-12-pass1-item5.md](2026-12-pass1-item5.md) | Pass 1 (`db7c08a`): sqrt/exp fast paths, wavelength-major n and 1/n caches, adaptive parallel split. |
| [2026-12-pass2.md](2026-12-pass2.md) | Pass 2: why pass 1 fell short, the normal-incidence s = p fast path, compact sweeps, scratch reuse, the LM solver cache. |
| [2026-12-pass3.md](2026-12-pass3.md) | Pass 3 (`e32579d`): the 17-case realistic matrix, parallel column-major QR, LM optics cache, alternating-layer reuse, and B1/B2 measured on the matrix. |
| [2026-12-review-0.12.1-accuracy.md](2026-12-review-0.12.1-accuracy.md) | 0.12.1 pre-release accuracy review of B1/B2 against a 60-digit mpmath reference (Brewster, grazing, TIR, SPR, thick absorbers, filters); the four guards B2 had dropped, and why `lm_check.py` failed. |
| [2026-12-fit-marshaling.md](2026-12-fit-marshaling.md) | Fit request and reply costs across three dataset shapes. |
| [2026-12-rebench-0.12.1.md](2026-12-rebench-0.12.1.md) | The released 0.12.1 build measured against 0.12.0 and `07ca063`, with raw data; confirms the published gains, finds one regression (`wl_61` at 16 threads), and records the small-grid `simulate` fix in 0.13.0. |

## Result of 0.12 (pass 3 report, realistic baseline)

The baseline case is 24 films, 301 wavelengths, 5 angles, different s and
p targets per angle, and dispersive materials. Against `07ca063` (before
any 0.12 speed-up), with bit-identical results:

| | 1 thread | 16 threads | 32 threads |
|---|---|---|---|
| simulate | −51 % | −42 % | −31 % |
| refine, analytic Jacobian | −38 % | −41 % | −34 % |
| refine, finite differences | −57 % | −54 % | −44 % |

Gains are smallest on graded (inhomogeneous) layers, on very small
problems at many threads, and for stacks whose neighbouring materials do
not alternate (the alternating-layer reuse then does not apply).

## B1 and B2: applied in 0.12.1

Both change results in the last bits, so 0.12.0 shipped without them;
0.12.1 applies both, with a serial cut-off of 2048 point-layers on the B2
path (which fixed the `ext_small` regression: −59 % instead of +61 % at
32 threads) and re-recorded pins. The bench fingerprint became
`62003.29065983721 / e2db154d6946ee40`. Before release, an accuracy review
([2026-12-review-0.12.1-accuracy.md](2026-12-review-0.12.1-accuracy.md))
found that the B2 patch as measured had dropped four numerical guards of
the scalar path (cancellation-free complex sqrt, `EPS_COS`, flux floor,
`LOG_MIN_SQ`); 0.12.1 ships with them restored, which costs about 15 % of
B2's gain on one thread. Realistic case vs 0.12.0, 1 / 16 / 32 threads:
`simulate` −53 / −29 / −15 %, analytic refine −21 / −13 / −10 %,
finite-difference refine −45 / −33 / −30 %
([re-measured](2026-12-rebench-0.12.1.md)). The patch files below are kept
as the record of what was measured; they no longer apply to the tree.

Both patches applied to `e32579d` with `git apply`.

- **B1, [patches/proposal_b1_sleft_reuse.patch](patches/proposal_b1_sleft_reuse.patch):**
  derive the point result from the field sweep's `s_left` in
  `simulate_with_deposits` instead of a second forward sweep. `simulate`
  stays bit-identical; analytic refinement gets 9 to 14 % faster at one
  thread and 2 to 9 % in parallel; refined thicknesses move by about
  1e-13 nm.
- **B2, [patches/proposal_b2_avx2_simd.patch](patches/proposal_b2_avx2_simd.patch):**
  a 4-wide AVX2+FMA kernel over four wavelengths for smooth coherent
  sweeps, with runtime CPU detection. `simulate` 55 to 76 % faster at one
  thread, 20 to 51 % in parallel; finite-difference refinement 30 to
  52 % faster. Merit differs by 1.6e-12 to 2.2e-11 relative, so the
  needle digests, the oblique pins and the bench fingerprint must be
  re-recorded. It needs a higher serial cut-off on tiny grids (the 8 to
  32 thread numbers on `ext_small` got worse).

Recommendation at the end of 0.12 (superseded: both went into 0.12.1): take up B2 in a
later release together with one deliberate re-pin, and B1 with it.

## Tried and rejected

- Coarser parallel tasks (`WORK_PER_TASK = 384`) plus a parallel `1/n`
  cache: parallel `simulate` regressed by 10 to 120 % (load imbalance
  between normal-incidence and oblique points, one more barrier).
- A per-call 16-thread pool inside `with_solve_grid`: no gain on
  `simulate` at 32 threads; the second pool's wake-up cost ate it.
- Passing the incidence cosine into the solver (P7) on its own: within
  noise on `simulate`, and it changes bits.

## How to measure

- Benchmarks: `validation/benches/synthesis/bench_eval.py` (small, fixed,
  carries the merit fingerprint), `bench_refold.py`,
  `bench_lm_breakdown.py`, and `bench_conditions.py` (the realistic
  matrix; use it for any claim about typical work).
- Bit-exactness: the needle pin (`test_needle_pin.py`), the oblique and
  normal-incidence pins (`test_oblique_and_normal_pin.py`), the
  differential tests, and the bench fingerprint
  `62003.29065983721 / e2db154d6946ee40` (0.12.1; `62003.290659837934 /
  46dc154d6946ee40` through 0.12.0).
- Noise: differences under 2 to 3 % are code layout unless measured with
  forced alignment (`-C llvm-args=-align-all-functions=6 -C
  llvm-args=-align-all-nofallthru-blocks=5`) and interleaved rounds.
- The development machine has 16 physical cores and 32 SMT threads. Two
  threads on one core share a floating-point unit, so 32 threads add no
  compute over 16 and only add synchronisation cost.
