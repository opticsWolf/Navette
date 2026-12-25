# Deferred breaking changes

Changes that were decided or proposed but would break callers, kept here for
the next breaking release. The Kramers-Kronig converter has its own date and
stays in `release_0_13_plan.md` (D6, 0.15.0).

## B1. Return `Result` from the Urbach functions

**Decided 2026-12-25 (PR #18), deferred to the next breaking release.**

`CauchyUrbach`, `SellmeierUrbach` and `CodyLorentz` refuse a negative `Eu`
since 0.13.2. Python, `MaterialSpec::evaluate` (which fits use) and
`cody_lorentz_nk` report it as an error. These Rust entry points return a plain
array and cannot, so a negative `Eu` still gives a growing tail there:

- `materials::cauchy::cauchy_urbach_nk`
- `materials::sellmeier::sellmeier_urbach_nk`
- `Model::CauchyUrbach` and `Model::SellmeierUrbach` through `Dispersion::nk`

Three options were weighed:

| Option | Decision |
|---|---|
| Keep the signatures, document `materials::common::urbach_energy_check` | **Chosen for 0.13.x.** Breaks nobody; direct callers must run the check themselves. |
| Return `Result<Array1<Complex64>, String>`, as `cody_lorentz_nk` does | **Deferred to the next breaking release.** Callers cannot miss the error, but every direct caller has to change. |
| Panic on a bad `Eu` | **Rejected.** A bad value would stop the program, a running fit included. |

When it is done:

1. Return `Result` from both functions and run the check inside them. Drop the
   separate calls in `structure/specs.rs` and `rust/navette-py/src/materials.rs`.
2. Decide how `Model` reports it: make `Dispersion::nk` fallible, or check the
   values when a `Model` is built.
3. Remove the "`eu` is not checked here" notes from the Rust docs.
4. Name it in the changelog. navette-berreman calls both functions directly and
   has to follow.
