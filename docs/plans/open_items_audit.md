# Open items audit — every deferred, half-done or forgotten item before 0.13.0 planning

Audit date 2026-12-13, tree `185f0be` (0.12.1, `main`). Every item below comes
from a document that marks it open, deferred, TODO, "not done", "later",
"follow-up", "first cut", "debt", "latent", "decision required", "proposal", or
a plan step with no evidence it landed — and every status was checked against
the code, the tests and the git history, not against the document's own text.

> **Status note, 2026-12-23 (0.13.0).** The audit is a 2026-12-13 snapshot and
> is not rewritten. Items it lists as open that 0.13.0 closes: OI-001 (0.12.1
> re-measurement), OI-041 (`ext_small` and `wl_61` after the 2048 cut-off,
> including the small-grid `simulate` fix) and OI-042 (B1's 16-thread
> regressions, not seen in the released build). Evidence is in `CHANGELOG.md`
> `[0.13.0]`, `docs/perf/2026-12-rebench-0.12.1.md` and
> `docs/plans/release_0_13_plan.md` D1.

**Rules used.** A document sentence is not evidence. "Done" means a commit, a
file:line, a test name or a CHANGELOG entry that shows the behaviour exists
today; "open" means a search of the tree (and of every local branch) found no
trace. Where the only evidence is the document, the status says so. Sizes and
dependencies are my inference and are marked `(inference)`.

**Status vocabulary.** `open` · `partly done` · `done (doc stale)` ·
`superseded` · `dropped (decision recorded)` · `unclear`.

**Counting.** 84 items: 48 open, 4 partly done, 21 done (doc stale), 3
superseded, 6 dropped (decision recorded), 2 unclear. By kind: bug 4,
accuracy 7, performance 15, feature 11, API/breaking 5, docs 20, tests/CI 8,
housekeeping 6, decision 8. The stale-document count is 21 entries across 17
documents (section 3).

---

## 1. Summary table

| ID | Title | Kind | Status | Size | Source |
|---|---|---|---|---|---|
| OI-001 | The 0.12.1 performance table has no raw data and the README composite does not reproduce | accuracy | open | L | `docs/plans/release_0_13_plan.md` D1; `docs/perf/HISTORY.md` §9.3, §10.1 |
| OI-002 | The PD reference thickness would count an incoherent plate | accuracy | open | S | `docs/plans/synthesis_open_items.md` §1.4 |
| OI-003 | Single-block phase demands on a plate stack are dropped | feature | open | M | `synthesis_open_items.md` §2 W6.3, §3 D4; `spectralweave-target-kinds.md` |
| OI-004 | `roughness_values` and `incoherent_flags` are never validated | bug | open | S | `CHANGELOG.md` 0.5.9 "Known gaps" |
| OI-005 | Joint (K>1) runs difference the thickness Jacobian | performance | open | M | `CHANGELOG.md` 0.7.2 "Known limitation"; `environments.rs:2578` |
| OI-006 | Deep lossless multilayers round ~2× more under B2; the compensated `crecip` was never measured | accuracy | open | M | `docs/perf/HISTORY.md` §10.7 |
| OI-007 | `Layer.sub_layer_count` reports 1 for a gradient carrier; the sentinel decision is open | decision | open | S | `implementation_status.md` finding 6; `implementation_amendment_3.md` §4.3, §6 |
| OI-008 | `PipelineConfig.max_total_thickness_nm` counts coating only but still says "total" | API/breaking | open | S | `synthesis_open_items.md` §1.3; `config.rs:115` |
| OI-009 | The stubs type the request-shaped returns as `dict[str, Any]` | API/breaking | open | S | `CHANGELOG.md` 0.6.20 "Known" |
| OI-010 | PD "both sets of keys" (Option 3) is deferred | API/breaking | open | S | `CHANGELOG.md` 0.6.47 "Decided"; `implementation_plan_pd.md` |
| OI-011 | PDrs/PDrp: the round-trip reference plane is undecided | feature | open | M | `synthesis_targets_plan.md` §5; `synthesis_open_items.md` §3 D3 |
| OI-012 | Color D11 opacity is not implemented | feature | open | L | `color_targets_optionB_plan.md` D11 |
| OI-013 | Opacity: one alternate backing or two? | decision | open | S | `color_targets_optionB_plan.md` D11 |
| OI-014 | Per-layer EMA host selection is deferred | decision | open | M | `gradient_layers_plan.md` D9.4; `implementation_plan.md` §8.6 |
| OI-015 | `ProfileShape` has only `Linear` | feature | open | M | `implementation_plan.md` §8.7 |
| OI-016 | `DesignStack.substrate` → `exit` rename never happened | API/breaking | open | S | `synthesis_open_items.md` §3 D5 |
| OI-017 | Which instrument conventions ship first is undecided | decision | open | S | `general_fit_plan.md` §9.1 |
| OI-018 | The plan's Phase-B open decisions (1–5) were settled in code and never stamped | docs | partly done | S | `implementation_plan.md` §8; `multi_environment_plan.md` §8 |
| OI-019 | A QR-based LM solve instead of normal equations | performance | open | M | `docs/remediation_plan.md` §11 |
| OI-020 | sdist contents / macOS universal2 audit | housekeeping | open | S | `docs/remediation_plan.md` §11 |
| OI-021 | `tools/check_cie_sync.py` source-logic audit | tests/CI | open | S | `docs/remediation_plan.md` §11 |
| OI-022 | Remaining §18.1 unread-code deep reads | docs | open | M | `docs/remediation_plan.md` §11 |
| OI-023 | The closed-form Jellison–Modine ε₁ is not implemented | accuracy | dropped (decision recorded) | M | `docs/code_review.md` §23 |
| OI-024 | TRF is not the default (its iterates never touch a bound) | decision | dropped (decision recorded) | S | `CHANGELOG.md` 0.6.12 "Known" |
| OI-025 | `argmin_gauss_newton` is unusable on this problem class | decision | dropped (decision recorded) | S | `CHANGELOG.md` 0.6.16 "Known" |
| OI-026 | `unweave_collection` still trails the aliasing Python reference | decision | dropped (decision recorded) | S | `CHANGELOG.md` 0.6.13 "Known" |
| OI-027 | `inflate_max_layers` defaults to `None`, not `Some(1)` | decision | dropped (decision recorded) | S | issue #6 item 3; `config.rs:184` |
| OI-028 | Issue #5 (normalization RFC) is still open but shipped in 0.12.0 | docs | done (doc stale) | S | issue #5; `CHANGELOG.md` 0.12.0 "Breaking" |
| OI-029 | C1's "implementation half" — synthesis through a multiblock cascade | accuracy | done (doc stale) | M | `physics_review_coherence_r2.md` §3.1, §5.2 |
| OI-030 | W6 item 8: "no guard" for back incidence from an absorbing plate | bug | done (doc stale) | S | `synthesis_open_items.md` §2 W6.8 |
| OI-031 | `ForouhiBloomerMetal2021` silently dropped its free-electron term | accuracy | done (doc stale) | S | `docs/materials-implementation.md` |
| OI-032 | No construction-time input validation (`_validate_stack`) | bug | done (doc stale) | S | `docs/code_review.md` §21; `docs/remediation_plan.md` R3.1 |
| OI-033 | `energy_conservation()` wrapper read the wrong rows | bug | done (doc stale) | S | `docs/code_review.md` §15; `CHANGELOG.md` 0.5.2 |
| OI-034 | The rtype-5 transmission factor and the `needle_slopes` docstring | accuracy | done (doc stale) | S | `docs/code_review.md` §3.2, §19.3; `CHANGELOG.md` 0.6.17 |
| OI-035 | Weaver same-key concurrent writes were undocumented | docs | done (doc stale) | S | `docs/code_review.md` §22; `opticalweaver.rs:22` |
| OI-036 | Only `_materials` had a stub | docs | done (doc stale) | S | `docs/code_review.md` §24.1; `docs/remediation_plan.md` R6.5 |
| OI-037 | `bug_fix_plan.md`'s open BUG-A | docs | done (doc stale) | S | `docs/code_review.md` §24.2; `docs/plans/bug_fix_plan.md` |
| OI-038 | Seven findings of `implementation_status.md` | docs | done (doc stale) | S | `docs/implementation_status.md` §4 |
| OI-039 | `uv.lock` was neither tracked nor ignored | housekeeping | done (doc stale) | S | `implementation_status.md` finding 7 |
| OI-040 | Phase A shipped with no user documentation | docs | done (doc stale) | M | `implementation_status.md` finding 8 |
| OI-041 | `ext_small` and `wl_61` at 16/32 threads after the 2048 cut-off | performance | open | S | `docs/perf/HISTORY.md` §10.3 |
| OI-042 | B1's 16-thread regressions are unexplained | performance | open | S | `docs/perf/HISTORY.md` §10.8 |
| OI-043 | The `eval`-phase metric cannot see solve work | performance | open | S | `docs/perf/HISTORY.md` §10.2 |
| OI-044 | P8 (the PyO3 boundary) was never measured | performance | open | S | `docs/perf/HISTORY.md` §10.4 |
| OI-045 | No persistent axis caches on `SmatrixContext` | performance | open | L | `docs/perf/HISTORY.md` §10.5 |
| OI-046 | Graded layers without AVX2 stay slow | performance | open | L | `docs/perf/HISTORY.md` §10.6 |
| OI-047 | No AVX-512 and no ARM NEON path | performance | open | L | `docs/perf/HISTORY.md` §10.9 |
| OI-048 | The ~2 % layout sensitivity is unfixed | performance | open | S | `docs/perf/HISTORY.md` §10.10 |
| OI-049 | No bench and no Python exposure for ×K environments | tests/CI | open | M | `docs/perf/HISTORY.md` §10.11 |
| OI-050 | S-matrix embedding for ×K environments | performance | open | L | `multi_environment_plan.md` §6.6 |
| OI-051 | Analytic index columns on spectra (general fit) | performance | open | M | `general_fit_plan.md` §6 |
| OI-052 | Urbach/Lorentz dispersion columns are still differenced | performance | open | S | `general_fit_plan.md` §6 |
| OI-053 | No criterion benches and no CI perf gate | tests/CI | open | M | `docs/remediation_plan.md` §11 |
| OI-054 | The pipeline construction bench is still missing | performance | open | S | `rust_first_plan.md` §9.7 |
| OI-055 | Stokes of the back elements (RB/TB) | feature | open | M | `synthesis_targets_plan.md` §5.1 |
| OI-056 | Dispersion targets on the back elements, and across a plate | feature | open | M | `synthesis_targets_plan.md` §5.2 |
| OI-057 | Colour on back incidence is refused at compile | feature | open | M | `targets.rs:842`; `synthesis_open_items.md` §2 |
| OI-058 | Angle-cone and bandwidth-averaged targets | feature | open | L | `synthesis_targets_plan.md` §5.3 |
| OI-059 | Weight profiles per environment; colour with a spectral emphasis profile | feature | open | M | `synthesis_open_items.md` §2 |
| OI-060 | W7's `pool_share_tol` | performance | open | M | `synthesis_targets_plan.md` §6; `synthesis_open_items.md` §2 W7 |
| OI-061 | The shared-sweep and merge reports | feature | open | S | `synthesis_targets_plan.md` §6; `synthesis_open_items.md` §2 W7 |
| OI-062 | Target weights are refused by the `TargetWeaver` path | API/breaking | open | S | `spectralweave-target-kinds.md` |
| OI-063 | The Debye-Waller / TIS scatter-loss option | feature | open | L | `docs/plans/scatter_loss_plan.md` |
| OI-064 | `smatrix-SYNTHESIS_PLAN.md`'s Phase-7 cross-checks | tests/CI | unclear | S | `smatrix-SYNTHESIS_PLAN.md` |
| OI-065 | The non-ASCII message allowlist was never retired | tests/CI | open | S | `implementation_amendment_3.md` §6; `check_message_whitespace.py:56` |
| OI-066 | No cell-count check over the plan tables | tests/CI | open | S | `implementation_amendment_3.md` §6 |
| OI-067 | Remediation §7.3's optional tests | tests/CI | open | M | `docs/remediation_plan.md` §7.3 |
| OI-068 | The exposure audit's 203/90 counts are stale | docs | unclear | S | `docs/plans/exposure_audit.md` |
| OI-069 | "Loom" is still the project name in several docs | docs | open | S | `docs/remediation_plan.md` R6.4 item 4 |
| OI-070 | R6.4's doc-line batch is only partly applied | docs | partly done | S | `docs/remediation_plan.md` R6.4 item 5 |
| OI-071 | `structure_plan.md`'s deferred items are still `[P]` | docs | done (doc stale) | S | `docs/plans/structure_plan.md` |
| OI-072 | `rust_first_plan.md` §9.7's "Awaiting user" list | docs | partly done | S | `rust_first_plan.md` §9.7 |
| OI-073 | The leftover dropped surface (chain surgery, lookup, block-contains) | housekeeping | partly done | M | `rust_first_plan.md` §6, §9.7 |
| OI-074 | The dead `tests/` directory (delete/keep) | housekeeping | done (doc stale) | S | `rust_first_plan.md` §9.7 |
| OI-075 | Binaries untracked (registries host releases) | housekeeping | done (doc stale) | S | `rust_first_plan.md` §9.7 |
| OI-076 | The config pipeline builder "ready on request" | housekeeping | done (doc stale) | S | `rust_first_plan.md` §9.7 |
| OI-077 | `release_0_12_plan.md` still says the release ritual is pending | docs | done (doc stale) | S | `release_0_12_plan.md` §4 |
| OI-078 | `validation/README.md`'s NEEDS-PORT rows | docs | done (doc stale) | S | `CHANGELOG.md` 0.5.9; `validation/README.md` |
| OI-079 | `bug_fix_plan.md`'s title still names `expander.py` | docs | done (doc stale) | S | `docs/remediation_plan.md` R6.4 item 2 |
| OI-080 | `color_targets_proposal.md` still reads "proposal (not implemented)" | docs | superseded | S | `color_targets_proposal.md` |
| OI-081 | `spectralweave-optimization-notes.md` proposes a Cargo.toml/lib.rs rewrite for a crate layout that no longer exists | docs | superseded | S | `spectralweave-optimization-notes.md` |
| OI-082 | `synthesis_open_items.md` §5's release ritual is unstamped | docs | done (doc stale) | S | `synthesis_open_items.md` §5 |
| OI-083 | `multi_environment_plan.md`'s 0.4.32 version reservations | docs | superseded | S | `multi_environment_plan.md` §7 |
| OI-084 | The code carries one `#[ignore]` test | tests/CI | dropped (decision recorded) | S | `evaluator.rs:4776` |

---

## 2. Items in detail

### 2.1 Bugs, accuracy risks and the reviews that produced them

This section holds every item whose origin is a correctness review, including
the docs and CI items those reviews carried (OI-018, OI-021, OI-022); the
summary table above is the authoritative index of kind and status.

#### OI-001 — The 0.12.1 performance table has no raw data and the README composite does not reproduce

- **Sources:** `docs/plans/release_0_13_plan.md` D1 (lines 10–34);
  `docs/perf/HISTORY.md` §9.3 and §10.1; `docs/perf/README.md` ("B1 and B2:
  applied in 0.12.1"); `CHANGELOG.md` lines 20–46; `README.md` lines 45–46.
- **What it is:** The 0.12.1 CHANGELOG table (−51 / −26 / −21 % vs 0.12.0,
  FD −44 / −34 / −28 %, analytic −20 / −8 / −6 %, graded −71 %) was measured
  during development but the run matching the released, guarded kernel
  (`eec2453`) was never stored; the README's composite against `07ca063`
  (−76 / −54 / −44 %) does not multiply out from the two documented camps
  (the product gives −57.1 % and −45.5 % at 16 and 32 threads).
- **Status:** `open`. `docs/perf/history-data/` holds `pass2__*`, `pass3__*`,
  `item5__*` matrix files (the *unguarded* B2 matrix) and no `eec2453` file —
  verified by listing the directory. HISTORY §9.3(a) says the same, and §10.1
  is the work item; `release_0_13_plan.md` D1 records all four steps.
- **Kind:** accuracy · **Size:** L · **Deps (inference):** none; the same run
  can settle OI-041 and OI-042.

#### OI-002 — The PD reference thickness would count an incoherent plate

- **Sources:** `docs/plans/synthesis_open_items.md` §1.4 (latent);
  `docs/plans/synthesis_targets_plan.md` §5.1b (PDrs/PDrp deferred).
- **What it is:** `simulate_inner` takes `D = Σ thicknesses[1..nl-1]` for the
  differential-phase reference. On a stack holding a plate that sum would
  include the plate. It cannot be reached today because every phase demand on
  an incoherent stack is dropped at run setup; it becomes live only if
  reflection differential phase (OI-011) is allowed.
- **Status:** `open` (latent). The reasoning is in the document and I found no
  guard in the tree: `drop_infeasible` (`driver.rs:584-606`) drops every phase
  demand from an incoherent environment, so the path is unreachable rather
  than fixed. No `PDrs`/`PDrp` label exists anywhere in `rust/` or `src/`, so
  the trigger is absent too.
- **Kind:** accuracy · **Size:** S · **Deps (inference):** OI-011.

#### OI-003 — Single-block phase demands on a plate stack are dropped

- **Sources:** `docs/plans/synthesis_open_items.md` §2 (W6 item 3) and §3 D4,
  §3.1 "the open remainder"; `docs/spectralweave-target-kinds.md` line 65
  ("Phases that live inside one coherent block (front `r` of the front
  coating) are dropped too, for now").
- **What it is:** A phase demand that lives entirely in the first coherent
  block (front reflection off the coating) is physically defined even when a
  plate sits later in the stack, but `run_environments` drops *every* phase
  demand of an environment whose assembly holds an incoherent film. Keeping
  the single-block ones needs the back `r` from the last block, amplitude
  deposits for its films and a multiblock needle P for phase (D4's remainder).
- **Status:** `open`. `driver.rs:596-606` builds `drop_phase_demands` from
  `st.has_incoherent()` with no single-block exception, and the user doc still
  says "for now".
- **Kind:** feature (documented gap) · **Size:** M · **Deps (inference):**
  none for the forward half; the needle fold needs a phase-capable multiblock
  P.

#### OI-004 — `roughness_values` and `incoherent_flags` are never validated

- **Sources:** `CHANGELOG.md` 0.5.9 "Known gaps": "`roughness_values` and
  `incoherent_flags` are not validated (negative sigma is still accepted). Not
  in R3.1's scope; no silent-wrong-answer path is known for them."
- **What it is:** The construction validation added by R3.1 covers indices,
  thicknesses, wavelengths and angles on the Python door, but a negative
  roughness sigma and an arbitrary `incoherent_flags` value still pass into the
  solver arrays.
- **Status:** `open`. `Solver::new`/`from_layer_major`
  (`rust/navette/src/smatrix/solver.rs:229-284`) validates lengths, `n_layers`
  and `coherence_mode` only; no sigma or flag range check exists, and
  `src/navette/smatrix/smatrix.py:277,406,428` has index/thickness/wavelength
  helpers and no roughness helper.
- **Kind:** bug (input validation) · **Size:** S · **Deps (inference):** none.

#### OI-005 — Joint (K>1) runs difference the thickness Jacobian

- **Sources:** `CHANGELOG.md` 0.7.1 and 0.7.2 "Known limitation";
  `rust/navette/src/smatrix/synthesis/environments.rs:2578-2579`
  ("multi-environment spec declines the analytic Jacobian, so K = 2 converges
  by finite differences while K = 1 converges analytically").
- **What it is:** With more than one environment the thickness LM falls back to
  finite differences. W6 item 1 gave the *incoherent cascade* an analytic
  Jacobian, but joint runs still difference ("Joint runs still difference
  (F2.3, as for coherent stacks)", `synthesis_open_items.md` §2 W6.1).
- **Status:** `open`. The limitation is still asserted in a test doc comment
  in the production module (`environments.rs:2578`); no joint deposit routing
  exists that would remove it.
- **Kind:** performance · **Size:** M · **Deps (inference):** shares the fold
  machinery with OI-050.

#### OI-006 — Deep lossless multilayers round ~2× more under B2; the compensated `crecip` was never measured

- **Sources:** `docs/perf/HISTORY.md` §10.7; `CHANGELOG.md` 0.12.1 "Changed"
  (41-layer filter: 1.18e-11 → 2.68e-11 absolute, 3e-8 nm peak shift).
- **What it is:** The AVX2 kernel's complex reciprocal is less accurate than
  the scalar path's, so deep lossless stacks lose about one digit against a
  60-digit reference. A compensated reciprocal (Smith's algorithm) would
  remove part of that at some cost; nobody measured the trade.
- **Status:** `open`. The behaviour is accepted and documented in the
  CHANGELOG; the kernel has the plain form only (`csqrt_forward`,
  `yp_admittance`, `flux_fwd_x4` in `evaluator.rs`; no compensated reciprocal).
- **Kind:** accuracy · **Size:** M · **Deps (inference):** re-pins
  `test_needle_pin.py` and the oblique pins if it lands.

#### OI-007 — `Layer.sub_layer_count` reports 1 for a gradient carrier; the sentinel decision is open

- **Sources:** `docs/implementation_status.md` finding 6;
  `docs/implementation_amendment_3.md` §4.3 and §6 ("resolve or decline
  explicitly during the exposure re-audit").
- **What it is:** The public getter is gated on `self.inhomogen`, so a
  gradient-only layer returns 1 while it expands to ≥3 rows. A doc note now
  names the exception; whether the getter should return an honest sentinel was
  left to the F3.1 exposure re-audit, which shipped in 0.7.5 without settling
  it.
- **Status:** `open` (small). `rust/navette/src/structure/layer.rs:147-160`
  carries the note and still returns 1; nothing in the 0.7.5 CHANGELOG settles
  it.
- **Kind:** decision (API) · **Size:** S · **Deps (inference):** none.

#### OI-008 — `PipelineConfig.max_total_thickness_nm` counts coating only but still says "total"

- **Sources:** `docs/plans/synthesis_open_items.md` §1.3 ("Still named
  'total': the budget knob `PipelineConfig.max_total_thickness_nm`, which also
  counts coating only").
- **What it is:** D7 renamed the run-result keys to say "coating" and added
  `DesignStack.coating_thickness()`, but the budget knob kept a "total" name
  that no longer matches what it measures on a stack with a plate.
- **Status:** `open`. `rust/navette/src/smatrix/synthesis/config.rs:115` is
  still `max_total_thickness_nm`, with no doc sentence saying "coating only";
  the Python door exposes the same name.
- **Kind:** API/breaking (naming) · **Size:** S · **Deps (inference):**
  belongs with the 0.13.0 breaking list, if there is one.

#### OI-009 — The stubs type the request-shaped returns as `dict[str, Any]`

- **Sources:** `CHANGELOG.md` 0.6.20 "Known": "a `TypedDict` per request shape
  would be the next step, and is not one the review asked for."
- **What it is:** `core_engine`, `Solver.solve`, `needle_gradient`,
  `run_design` and `NeedlePipeline.run` return dictionaries whose keys depend
  on the request bitmask, so the stubs cannot type them. A `TypedDict` per
  request shape would make the stub surface useful for mypy users.
- **Status:** `open` (deferred, not refused). `src/navette/_smatrix.pyi`
  exists; nobody added TypedDicts.
- **Kind:** API/breaking (additive) · **Size:** S · **Deps (inference):**
  none.

#### OI-010 — PD "both sets of keys" (Option 3) is deferred

- **Sources:** `CHANGELOG.md` 0.6.47 "Decided": "Option 3 (both sets of keys)
  is deferred, not refused"; `docs/implementation_plan_pd.md` decision table
  row 3.
- **What it is:** PD3 chose one GD/GDD convention (over the corrected Δφ). A
  second, additive key set carrying the other convention was left available
  "without revisiting the decision".
- **Status:** `open` (deferred by decision). No second key set exists: the
  request-bit table in `src/navette/smatrix/smatrix.py` has one GD/GDD family.
- **Kind:** API/breaking (additive) · **Size:** S · **Deps (inference):**
  none.

#### OI-011 — PDrs/PDrp: the round-trip reference plane is undecided

- **Sources:** `docs/plans/synthesis_targets_plan.md` §5.1b and its matrix row
  (line 149); `docs/plans/synthesis_open_items.md` §3 D3 and §2 W8.
- **What it is:** Differential phase on reflection needs a decision about the
  reference plane of the round trip. `reference_phase` already supports
  `passes = 2`; the fold would be the existing phi pair plus the gain shift.
  Revisit "once a user case fixes the convention".
- **Status:** `open` (deferred deliberately). `src/navette/spectralweave/target.py:77`
  states the labels do not exist; there is no `PDrs`/`PDrp` in the engine.
- **Kind:** feature · **Size:** M · **Deps (inference):** OI-002 becomes live
  if this lands.

#### OI-012 — Color D11 opacity is not implemented

- **Sources:** `docs/plans/color_targets_optionB_plan.md` D11 (line 430:
  "DEFERRED 2026-09-07, spec locked … do NOT implement until recalled");
  `docs/plans/multi_environment_plan.md` line 16 (reserved 0.4.32) and §6
  item 8.
- **What it is:** The one colour feature left from the P3 list: a
  two-spectrum (opacity/contrast) demand, normative spec D11.1–D11.5 written
  and locked. Everything else on that list (DIN99, whiteness, yellowness, the
  per-target wavelength window) shipped 0.4.29–0.4.31.
- **Status:** `open` (deferred by user decision, not dropped). No `opacity`
  identifier exists in `rust/navette/src/color/` or `src/navette/`, and no
  local branch carries one (grep across every `refs/heads`).
- **Kind:** feature · **Size:** L · **Deps (inference):** OI-013.

#### OI-013 — Opacity: one alternate backing or two?

- **Sources:** `docs/plans/color_targets_optionB_plan.md` D11 "OPEN QUESTION"
  (line 437: flagged by the designer, awaiting the user's call on recall).
- **What it is:** One alternate backing (2 solves per eval, compare against
  the primary substrate by reframing) versus two explicit backings (3 solves,
  compare any pair regardless of primary substrate). The plan recommends one
  backing; the decision was never taken.
- **Status:** `open` (decision). The question is recorded and nowhere
  answered.
- **Kind:** decision · **Size:** S · **Deps (inference):** blocks OI-012.

#### OI-014 — Per-layer EMA host selection is deferred

- **Sources:** `docs/plans/gradient_layers_plan.md` D9.4 ("Deferred follow-up
  … do NOT design it now"); `docs/implementation_plan.md` §8.6.
- **What it is:** For the asymmetric mix rules (Maxwell-Garnett, Mori-Tanaka)
  `material_a` is always the host and `f` the volume fraction of B. Allowing a
  per-layer `host: A|B` (or auto-switching near f = 0.5) is deferred until a
  real asymmetric-mixture case lands.
- **Status:** `open` (deferred). `GradientSpec` has no host field
  (`rust/navette/src/structure/gradient.rs`), and the docstring carries the
  warning instead.
- **Kind:** decision · **Size:** M · **Deps (inference):** none.

#### OI-015 — `ProfileShape` has only `Linear`

- **Sources:** `docs/implementation_plan.md` §8.7 ("S-curve and exponential
  arrive as new enum variants, no schema break, each with its own twin
  batch"); `docs/plans/gradient_layers_plan.md` D9.
- **What it is:** The gradient profile shape enum ships with the single
  variant `Linear`; curved profiles are explicitly future variants rather than
  a schema change.
- **Status:** `open` (deferred by design). Grep for `ProfileShape` in
  `rust/navette/src/structure/` finds the one variant.
- **Kind:** feature · **Size:** M · **Deps (inference):** each variant needs
  its own twin batch.

#### OI-016 — `DesignStack.substrate` → `exit` rename never happened

- **Sources:** `docs/plans/synthesis_open_items.md` §3 D5 ("Possible later
  hard rename: `DesignStack.substrate` → `exit`"). The model decision itself
  is recorded (keep the current model, no `DesignStack.exit` field).
- **What it is:** The adopted model makes the exit medium whichever half-space
  row ends an environment, which can sit behind a substrate in multi-environment
  runs; the field name still says "substrate".
- **Status:** `open` (naming only; the model decision is `dropped (decision
  recorded)`). `DesignStack::substrate()` still exists and is used across the
  tree, including the warning text in `driver.rs`.
- **Kind:** API/breaking (naming) · **Size:** S · **Deps (inference):** none.

#### OI-017 — Which instrument conventions ship first is undecided

- **Sources:** `docs/plans/general_fit_plan.md` §9.1 — the only open question
  left in that section.
- **What it is:** The converter presets are data
  (`rust/navette/src/fit/conventions.json`) and ten generic presets ship, but
  which real instruments or file conventions to add next was left "to decide
  when the phase gets there".
- **Status:** `open` (decision). `conventions.json` holds axis/angle/Delta
  conventions (`nm_deg`, `nm_deg_tan_cos`, `ev_deg`, `wavenumber_deg_percent`,
  …), no instrument names.
- **Kind:** decision · **Size:** S · **Deps (inference):** none.

#### OI-018 — The plan's Phase-B open decisions (1–5) were settled in code and never stamped

- **Sources:** `docs/implementation_plan.md` §8 (decisions 1–5 carry no
  resolution marker); `docs/plans/multi_environment_plan.md` §8 (the same five
  questions, "resolve in S1"); `docs/implementation_status.md` finding 5.
- **What it is:** Default environment name, environment-list home,
  per-environment `missing_penalty`, exact-once relaxation and fixed-film user
  names were to be settled at F2.1. F2.1–F2.4 shipped in 0.7.1–0.7.4, so the
  answers exist in code, but decisions 1–5 still read as open (decisions 8–14
  *were* stamped by amendment 3 C3).
- **Status:** `partly done`. Evidence the semantics landed: `run_needle(environments=…)`,
  the program sections (`CHANGELOG.md` 0.7.4), `driver::drop_infeasible`
  refusing only when nothing is left. Evidence the document was not updated:
  no RESOLVED block, unlike 8–14.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-019 — A QR-based LM solve instead of normal equations

- **Sources:** `docs/remediation_plan.md` §11 item 1 ("scipy parity anchors
  current behavior; add the planned comment only").
- **What it is:** The built-in LM forms normal equations; a QR solve was
  explicitly deferred, with only a comment promised.
- **Status:** `open` (deferred). No CHANGELOG entry records the comment, and
  the normal-equation path is still what `levenberg_marquardt` uses (the
  parallel column-major QR added in 0.12.0 is the *trust-region subproblem*
  inside TRF, not this).
- **Kind:** performance/decision · **Size:** M · **Deps (inference):** none.

#### OI-020 — sdist contents / macOS universal2 audit

- **Sources:** `docs/remediation_plan.md` §11 item 3.
- **What it is:** What the sdist ships and whether a macOS universal2 wheel is
  needed was deferred with no change required at review time.
- **Status:** `open` (deferred). No sdist/universal2 audit appears in
  `.github/workflows/release.yml` or the CHANGELOG.
- **Kind:** housekeeping · **Size:** S · **Deps (inference):** none.

#### OI-021 — `tools/check_cie_sync.py` source-logic audit

- **Sources:** `docs/remediation_plan.md` §11 item 4 ("it passes").
- **What it is:** The tool that checks CIE table sync between the crate and the
  Python side was never read for correctness of its own logic.
- **Status:** `open` (deferred). The tool exists and runs in CI; no document
  records an audit of it.
- **Kind:** tests/CI · **Size:** S · **Deps (inference):** none.

#### OI-022 — Remaining §18.1 unread-code deep reads

- **Sources:** `docs/remediation_plan.md` §11 item 5 (the `navette-py` bindings
  and the pipeline stages).
- **What it is:** Two areas were named as not-yet-deep-read review work rather
  than as fixes.
- **Status:** `open` (deferred review work). `docs/code_review.md` §18.1–§24
  closed steps 1–6; the bindings module
  (`rust/navette-py/src/structure.rs`, 2 900+ lines) still has no dedicated
  review record.
- **Kind:** docs (review) · **Size:** M · **Deps (inference):** none.

#### OI-028 — Issue #5 (normalization RFC) is still open but shipped in 0.12.0

- **Sources:** GitHub issue #5 (open, `bug`/`enhancement`, 2026-12-11);
  `CHANGELOG.md` 0.12.0 "Breaking" and `docs/plans/release_0_12_plan.md` §1.
- **What it is:** Phase 2 of the RFC — `auto` resolves bounded intensities to
  absolute, relative linear refuses a mean below `1e-12`, the linear scale is
  `mean(|t|)` — is in the 0.12.0 release notes as the breaking change.
- **Status:** `done (doc stale)` on the issue tracker. Code:
  `rust/navette/src/spectralweave/targetweaver.rs:241-264` implements all
  three (`is_bounded_intensity`, the `NORM_FLOOR` refusal, `abs_sum / len`).
  Release hygiene (item 4) is visible too: the 0.12.1 bench fingerprint
  `62003.29065983721 / e2db154d6946ee40` is recorded. **Action for the
  maintainer:** close issue #5 (I did not touch it).
- **Kind:** docs/housekeeping · **Size:** S · **Deps (inference):** none.

#### OI-029 — C1's "implementation half" — synthesis through a multiblock cascade

- **Sources:** `docs/physics_review_coherence_r2.md` §3.1 note ("The
  implementation half — wiring the synthesis funnel to `p_function_multiblock`
  — is still open") and §5 item 2 ("The multiblock implementation (round 1
  option 2) stays a phase").
- **What it is:** Round 2 refused `coherent = false` in synthesis and left the
  real support as a phase. W6 (2026-11-11) delivered it: fixed incoherent
  films anywhere in the film list, forward through the engine's block cascade,
  needle P through the cascade adjoint, analytic Jacobian through the cascade.
- **Status:** `done (doc stale)`. Evidence: the 0.9.0 CHANGELOG block and
  `docs/plans/synthesis_open_items.md` §2 W6 ("Done: fixed incoherent films
  anywhere in the film list; forward through the engine's block cascade … LM
  with the analytic Jacobian"), plus the named W6 tests
  (`edge_lists_next_to_a_plate_treat_the_plate_as_the_edge`,
  `a_rough_plate_face_is_solved_and_differentiated_consistently`,
  `p_is_the_merit_slope_in_more_plate_layouts`). Note the mechanism differs
  from the review's proposal — `p_function_multiblock` is still not called
  from `synthesis/` (grep) — the goal was met through `needle_pass.rs`'s own
  site-to-host map, so the *sentence* is stale, not the feature.
- **Kind:** accuracy · **Size:** M · **Deps (inference):** none.

#### OI-030 — W6 item 8: "no guard" for back incidence from an absorbing plate

- **Sources:** `docs/plans/synthesis_open_items.md` §2 W6 item 8
  ("`check_back_exit` looks at the exit medium only … no guard") versus the
  same document's §5 note ("Updated 2026-11-13: … back demands on an absorbing
  exit, are dropped at run setup with one warning per kind").
- **What it is:** W6.8 recorded that a strongly absorbing plate makes
  back-incidence demands ill-conditioned but not undefined, with no guard. Two
  days later the run-setup drop was extended to back demands on an absorbing
  exit.
- **Status:** `done (doc stale)` — the two paragraphs contradict each other and
  the code follows the later one: `driver.rs:608-666` computes per-environment
  absorbing exit points and drops back demands whose wavelength range hits
  them, warning once per kind. Item 8's text was never updated.
- **Kind:** bug · **Size:** S · **Deps (inference):** none.

#### OI-031 — `ForouhiBloomerMetal2021` silently dropped its free-electron term

- **Sources:** `docs/materials-implementation.md` ("Observation left as-is …
  flagged not fixed: `ForouhiBloomerMetal2021` builds `_fe_params` but then
  calls the interband-only driver, so the free-electron term is silently
  dropped").
- **What it is:** The port preserved a Python bug in one material model: the
  2021 metal variant computed its free-electron parameters and then ran only
  the interband kernel.
- **Status:** `done (doc stale)`. Both doors now call the metal driver:
  `src/navette/materials/__init__.py:236-245` (`fb_metal_nk` with the `fe`
  triplet) and `rust/navette/src/structure/specs.rs:187-198` (`fb_metal_nk`).
- **Kind:** accuracy · **Size:** S · **Deps (inference):** none.

#### OI-032 — No construction-time input validation (`_validate_stack`)

- **Sources:** `docs/code_review.md` §21.1–§21.2 (duplicate wavelengths → NaN
  dispersion, negative/NaN thickness silently deletes the layer, θ > 90°
  aliases to its mirror, no input validation at all);
  `docs/remediation_plan.md` R3.1 (DONE 0.6.0).
- **What it is:** The review recommended one `_validate_stack(n, d, wavelengths,
  angles)` at `ScatterMatrix` construction; R3.1 designed it as a Python-door
  check with the Rust core left permissive for internal callers.
- **Status:** `done (doc stale)`. `src/navette/smatrix/smatrix.py:277,406,428`
  carries `_validate_indices`, `_validate_thicknesses`, `_validate_wavelengths`
  (and the angle checks in the same door), matching R3.1's design. The
  residual gap that remains is OI-004.
- **Kind:** bug · **Size:** S · **Deps (inference):** OI-004 is its residue.

#### OI-033 — `energy_conservation()` wrapper read the wrong rows

- **Sources:** `docs/code_review.md` §15 (the `energy_conservation()` wrapper
  as one of two defects that change results).
- **What it is:** The Python wrapper reconstructed R/T from the wrong channel
  rows.
- **Status:** `done (doc stale)`. `CHANGELOG.md` 0.5.2: "`solver_energy_conservation`
  accepts 1-D again … reconstructed from `solver_energy_conservation` (R1.2)";
  `validation/README.md` line 119 records it as closed.
- **Kind:** bug · **Size:** S · **Deps (inference):** none.

#### OI-034 — The rtype-5 transmission factor and the `needle_slopes` docstring

- **Sources:** `docs/code_review.md` §3.2 (rtype-5 transmission factor) and
  §19.3 (stale `needle_slopes` docstring).
- **What it is:** Two defects from the first review pass: a wrong transmission
  factor for the Névot-Croce roughness type, and a docstring that stated the
  wrong slope formula.
- **Status:** `done (doc stale)`. `CHANGELOG.md` 0.6.17 fixes both
  ("`needle_slopes` docstring: τ̂ is `iβ′(1+r₁₂²)/(1−r₁₂²)`, not
  `2iβ′/(1−r₁₂²)`") and 0.6.29 writes the Névot-Croce validity limit down where
  it is read.
- **Kind:** accuracy · **Size:** S · **Deps (inference):** none.

#### OI-035 — Weaver same-key concurrent writes were undocumented

- **Sources:** `docs/code_review.md` §22 (harness note) and its `get_weaved`
  key-probe suggestion.
- **What it is:** Per-frame locking only, so two threads writing the same key
  interleave and last writer wins per fragment; the review asked for a
  concurrency-doc sentence and a `contains_key`-style probe.
- **Status:** `done (doc stale)`. `rust/navette/src/spectralweave/opticalweaver.rs:15-22`
  documents both the no-torn-read property and "Two threads writing the SAME
  key concurrently therefore interleave"; `contains_key` exists
  (`opticalweaver.rs:363`).
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-036 — Only `_materials` had a stub

- **Sources:** `docs/code_review.md` §24.1 ("`_materials` is the only stubbed
  module"); `docs/remediation_plan.md` R6.5 (DONE 0.6.20).
- **What it is:** `_smatrix` (49 request bits, needle, eigenmode, pipeline) and
  `_spectralweave` were unstubbed, so IDE/mypy support stopped at materials.
- **Status:** `done (doc stale)`. Four stubs now exist:
  `src/navette/_materials.pyi`, `_smatrix.pyi`, `_spectralweave.pyi`,
  `_fit.pyi`; `tools/check_pyi_sync.py` runs in CI
  (`.github/workflows/ci.yml:185`).
- **Kind:** docs · **Size:** S · **Deps (inference):** OI-009 is the residue.

#### OI-037 — `bug_fix_plan.md`'s open BUG-A

- **Sources:** `docs/code_review.md` §24.2 and line 262 ("the open 🔴 BUG-A …
  references files that no longer exist"); `docs/plans/bug_fix_plan.md`.
- **What it is:** The review could not tell whether BUG-A (inverted interface
  slice: wrong plane and wrong mixing pair) was open, and R6.4 item 2 asked for
  a close or a re-scope.
- **Status:** `done (doc stale)`. `docs/plans/bug_fix_plan.md` line 1 now reads
  "**CLOSED (0.6.18)**" with every box ticked and the fixes attributed to
  `rust/navette/src/structure/expansion.rs`; a regression test pins the
  behaviour (`test_asymmetric_interface_position_and_pair`, per
  `docs/code_review.md` line 262).
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-038 — Seven findings of `implementation_status.md`

- **Sources:** `docs/implementation_status.md` §4 findings 1–7 (needle-pin
  portability, interface clamp-up deletion, 22-space message runs, the stale
  F1.7 comment, plan bookkeeping, `sub_layer_count`, `uv.lock`).
- **What it is:** The status review of 0.6.42 left seven findings, six of which
  became work items C1–C3 in the master table.
- **Status:** `done (doc stale)` for findings 1, 2, 3, 4, 5 and 7; finding 6 is
  OI-007 and finding 8 is OI-040. Evidence: `test_needle_pin.py` carries a
  per-platform digest (finding 1);
  `c2_interface_film_clamps_up_instead_of_being_deleted` and
  `c2_interface_film_above_the_floor_is_untouched` (finding 2);
  `structure.rs:1959` and `pipeline.rs:139` are single-line literals with the
  `\` continuation intact (finding 3); "until F1.7" is gone from `rust/`
  (finding 4); `implementation_plan.md:159` strikes F1.4 and §8 decisions 8–14
  carry RESOLVED blocks (finding 5); `git ls-files uv.lock` returns the file
  (finding 7). The document's own banner already says it is a historical
  snapshot, so the fix is finding-by-finding stamps.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-039 — `uv.lock` was neither tracked nor ignored

- **Sources:** `docs/implementation_status.md` finding 7.
- **Status:** `done (doc stale)`: `uv.lock` is tracked (`git ls-files uv.lock`),
  and `.gitignore:4` keeps lockfiles.
- **Kind:** housekeeping · **Size:** S · **Deps (inference):** none.

#### OI-040 — Phase A shipped with no user documentation

- **Sources:** `docs/implementation_status.md` finding 8;
  `docs/implementation_amendment_3.md` §6 first bullet.
- **What it is:** No README section, example or `docs/materials-*.md` line
  covered gradients, `ThinLayerPolicy`, scalable spans or profile refresh.
  F3.1 (0.7.5) carried the fix.
- **Status:** `done (doc stale)`. `README.md` documents gradients and the clamp
  policies (0.7.5 CHANGELOG), and `examples/rugate_gradient_vs_discrete.py` is
  the worked example.
- **Kind:** docs · **Size:** M · **Deps (inference):** none.

### 2.2 Decisions the maintainer must make

Items whose blocker is a choice, not code. OI-013, OI-014, OI-016, OI-017 and
OI-007 are detailed above.

| ID | Decision | Recommendation (my inference, not a decision) |
|---|---|---|
| OI-007 | `sub_layer_count` sentinel for gradient carriers | Declare the current answer and close it. |
| OI-013 | Opacity: one alternate backing or two explicit ones | Take the plan's recommendation (one backing) and write it down. |
| OI-014 | Per-layer EMA host selection | Keep deferred; the docstring warning is honest. |
| OI-016 | `substrate` → `exit` rename | Bundle with any 0.13.0 breaking batch, or drop it. |
| OI-017 | First instrument presets | Pick one real ellipsometer/vendor convention to prove the preset path. |
| OI-018 | Stamp Phase-B decisions 1–5 | A docs commit; no behaviour risk. |
| OI-023–OI-027 | Already decided (below) | Leave closed; recorded so they are not reopened. |
| OI-028 | Close issue #5 | It shipped in 0.12.0; closing is the only action left. |

#### OI-023 — The closed-form Jellison–Modine ε₁ is not implemented

- **Sources:** `docs/code_review.md` §23 ("a documented design tradeoff, not an
  error … explicitly noted as not implemented").
- **What it is:** All KK-family models compute ε₁ from an FFT Kramers-Kronig
  transform on the 0.01–80 eV grid, which is ~1 % accurate near a sharp
  resonance; the closed-form Jellison–Modine ε₁ would be exact but would break
  the one-shared-transform consistency.
- **Status:** `dropped (decision recorded)` — the trade is documented in the
  module headers and re-measured in the review. Not a defect; listed so 0.13.0
  does not reopen it by accident.
- **Correction (issue #8):** the ~1 % was a defect after all, in the transform
  rather than in the choice of an FFT: three errors in `kk_fft`, now fixed. The
  decision to leave the closed form out stands, with less reason to want it.
- **Kind:** accuracy · **Size:** M · **Deps (inference):** none.

#### OI-024 — TRF is not the default (its iterates never touch a bound)

- **Sources:** `CHANGELOG.md` 0.6.12 "Known".
- **What it is:** TRF keeps strictly interior iterates, so where the built-in
  returns exactly `50.0` TRF returns `49.999999999986834`; that is why TRF was
  not made the default.
- **Status:** `dropped (decision recorded)`. The backend stays opt-in and the
  behaviour is documented.
- **Kind:** decision · **Size:** S · **Deps (inference):** none.

#### OI-025 — `argmin_gauss_newton` is unusable on this problem class

- **Sources:** `CHANGELOG.md` 0.6.16 "Known": it "refuses" on two of three
  starts and lands on a worse cost on the third.
- **What it is:** The optional argmin backend's undamped Gauss-Newton step is
  undefined when `JᵀJ` is singular, which is the normal case for coating
  thickness problems.
- **Status:** `dropped (decision recorded)` — documented in the CHANGELOG's
  measured table; the backend stays opt-in.
- **Kind:** decision · **Size:** S · **Deps (inference):** none.

#### OI-026 — `unweave_collection` still trails the aliasing Python reference

- **Sources:** `CHANGELOG.md` 0.6.13 "Known": "Recorded in
  `docs/remediation_plan.md`; not done."
- **What it is:** The Rust weaver owns its fragments, so at 512-key scale it
  copies instead of aliasing the caller's numpy buffer and stays ~0.28× the
  Python reference. Closing the gap would require adopting the aliasing the
  Rust design rejects.
- **Status:** `dropped (decision recorded)` — the reasoning is in the CHANGELOG
  and in `README.md`'s bench table ("still the one path that can trail the
  reference at extreme key counts").
- **Kind:** decision (performance) · **Size:** S · **Deps (inference):** none.

#### OI-027 — `inflate_max_layers` defaults to `None`, not `Some(1)`

- **Sources:** issue #6 item 3 ("Optional: `inflate_max_layers = Some(1)` by
  default"); `rust/navette/src/smatrix/synthesis/config.rs:184`.
- **What it is:** Issue #6's primary items (keep-best design, opt-in
  `inflate_rollback`) shipped — `config.rs:146`, `pipeline.rs:342` and
  `rust/navette-py/src/synthesis_pipeline.rs` all carry `inflate_rollback`, and
  keep-best is the `keep_best` default. The optional third item (limit inflate
  to one layer) was not taken: the default is still `None`.
- **Status:** `dropped (decision recorded)` in effect — the issue was closed
  without item 3, and keeping `None` avoids changing results for anyone who
  enables inflate without setting the field. Worth one sentence in the issue
  close-out; no code change.
- **Kind:** decision · **Size:** S · **Deps (inference):** none.

### 2.3 Performance

#### OI-041 — `ext_small` and `wl_61` at 16/32 threads after the 2048 cut-off

- **Sources:** `docs/perf/HISTORY.md` §10.3.
- **What it is:** The serial cut-off at 2048 point-layers is documented to fix
  `ext_small`; nothing in the stored data shows its effect on `wl_61`, whose
  16-thread cell regressed 20.6 % under unguarded B2.
- **Status:** `open` (measurement). No `wl_61` row for the guarded build exists
  in `docs/perf/history-data/` (the `pass3__matrix_*` files are the unguarded
  matrix).
- **Kind:** performance · **Size:** S · **Deps (inference):** OI-001's run
  produces it for free.

#### OI-042 — B1's 16-thread regressions are unexplained

- **Sources:** `docs/perf/HISTORY.md` §10.8 (`ang_0` +4.8 %, `ang_29` +4.2 %).
- **What it is:** Two 16-thread cells regressed under B1 and were assumed noise
  without a repeat measurement.
- **Status:** `open` (measurement). The 0.12.1 table reports aggregate gains
  only; nothing re-measured these cells.
- **Kind:** performance · **Size:** S · **Deps (inference):** OI-001.

#### OI-043 — The `eval`-phase metric cannot see solve work

- **Sources:** `docs/perf/HISTORY.md` §10.2 and §5.9.
- **What it is:** The `eval` stage in the bench is dominated by assembly and
  cannot see a 1 µs change; a rebench should time `simulate` directly.
- **Status:** `open` (methodology). `validation/benches/synthesis/bench_conditions.py`
  still labels the `eval` stage; the recommendation is written but not applied.
- **Kind:** performance (measurement methodology) · **Size:** S ·
  **Deps (inference):** OI-001.

#### OI-044 — P8 (the PyO3 boundary) was never measured

- **Sources:** `docs/perf/HISTORY.md` §10.4 (P8 from the forensics report).
- **What it is:** The boundary cost of copying arrays across PyO3 was forecast
  at 1–3 % and never measured; on tiny batches it could matter more.
- **Status:** `open`. `docs/perf/2026-12-forensics.md` lists P8; no measurement
  report exists.
- **Kind:** performance · **Size:** S · **Deps (inference):** none.

#### OI-045 — No persistent axis caches on `SmatrixContext`

- **Sources:** `docs/perf/HISTORY.md` §10.5.
- **What it is:** Pass 1 deliberately skipped caching the context's axes
  because they are mutable (including staged synthesis); an API/invalidation
  design is the prerequisite.
- **Status:** `open`. Grep for `axis_cache`/`cached_axes`/`persistent` in
  `rust/navette/src/smatrix/synthesis/` finds nothing.
- **Kind:** performance (API design) · **Size:** L · **Deps (inference):**
  none.

#### OI-046 — Graded layers without AVX2 stay slow

- **Sources:** `docs/perf/HISTORY.md` §10.6.
- **What it is:** `feat_inhomogen` gains −22 % from all three bit-exact passes
  combined; the AVX2 kernel is what makes it −75 %, and alternating-layer reuse
  cannot apply to a graded stack by construction.
- **Status:** `open` (research). No non-SIMD idea exists; no aarch64 or
  non-AVX2 graded fast path in the tree.
- **Kind:** performance · **Size:** L · **Deps (inference):** related to
  OI-047.

#### OI-047 — No AVX-512 and no ARM NEON path

- **Sources:** `docs/perf/HISTORY.md` §10.9.
- **What it is:** The vector kernel is AVX2+FMA only; Apple silicon falls back
  to scalar and keeps 0.12.0 numbers; there is no plan for NEON.
- **Status:** `open`. Grep for `neon`/`aarch64` under
  `rust/navette/src/smatrix/` finds nothing; no branch carries one.
- **Kind:** performance · **Size:** L · **Deps (inference):** OI-046 shares
  the kernel structure.

#### OI-048 — The ~2 % layout sensitivity is unfixed

- **Sources:** `docs/perf/HISTORY.md` §10.10; `docs/perf/README.md` noise rule.
- **What it is:** A benign but real ~2 % timing step from code layout in the
  LTO unit; it reappears whenever a feature adds code to the unit.
- **Status:** `open` (accepted). The measurement rule (forced alignment,
  interleaved rounds) mitigates it; nothing fixes it.
- **Kind:** performance · **Size:** S · **Deps (inference):** none.

#### OI-050 — S-matrix embedding for ×K environments

- **Sources:** `docs/plans/multi_environment_plan.md` §6.6;
  `docs/implementation_plan.md` decision-table row 5 ("the S-matrix embedding
  follow-up (§6.6) becomes more valuable, still not v1").
- **What it is:** Joint runs concatenate K full solves per evaluation; because
  the surroundings are fixed, their S-matrices could be precomputed once and
  the per-eval solve reduced to the design segments through the in-tree
  Redheffer star product. Pure speedup, no semantic change.
- **Status:** `open`. `redheffer` exists in `smatrix/coherent_block.rs`,
  `core_engine.rs`, `needle_operator.rs`, `optics_core.rs` and `solver.rs` but
  not in `synthesis/` (grep).
- **Kind:** performance · **Size:** L · **Deps (inference):** OI-049 measures
  it.

#### OI-051 — Analytic index columns on spectra (general fit)

- **Sources:** `docs/plans/general_fit_plan.md` §6 ("**Index perturbation**
  (index columns on spectra) was not done … for a later phase").
- **What it is:** Phase 6 gave the fit analytic thickness columns and closed
  forms for Konstant/Cauchy/Sellmeier/Drude dispersion, but index columns on
  spectra stay differenced and are the largest remaining cost (the two Cauchy
  `A` columns take four of a ~8-evaluation Jacobian in `coat20`).
- **Status:** `open`. `rust/navette/src/fit/jacobian.rs:846` still differences
  index columns ("every column is differenced").
- **Kind:** performance · **Size:** M · **Deps (inference):** none.

#### OI-052 — Urbach/Lorentz dispersion columns are still differenced

- **Sources:** `docs/plans/general_fit_plan.md` §6 ("Urbach and Lorentz were
  left: Lorentz oscillators live in arrays … nk-only fits are microseconds per
  evaluation already").
- **What it is:** A deliberate scope cut, not a defect.
- **Status:** `open` (accepted small cost). No closed form in
  `fit/jacobian.rs` for those two models.
- **Kind:** performance · **Size:** S · **Deps (inference):** none.

#### OI-054 — The pipeline construction bench is still missing

- **Sources:** `docs/plans/rust_first_plan.md` §9.7 ("Ready on request:
  construction bench") and its §6 note ("Pipeline construction bench still
  open").
- **What it is:** No bench measures pipeline/stack construction, which D1's
  expansion change touched.
- **Status:** `open`. `validation/benches/synthesis/` holds `bench_eval`,
  `bench_conditions`, `bench_lm_breakdown`, `bench_needle_insertion`,
  `bench_optimizer_backends`, `bench_refold` — no construction bench.
- **Kind:** performance · **Size:** S · **Deps (inference):** OI-001/OI-050.

#### OI-060 — W7's `pool_share_tol`

- **Sources:** `docs/plans/synthesis_targets_plan.md` §6 ("**Not done**:
  `pool_share_tol` (item 7)"); `docs/plans/synthesis_open_items.md` §2 W7 and
  §3 D9 ("Off the to-do list until a user asks").
- **What it is:** Near-equal indices in the needle pool do not share a sweep
  (`pool_share_tol` would let them). No code was removed; neither affects
  results.
- **Status:** `open` (deliberately off the list). Grep for `pool_share_tol`
  across `rust/`, `src/`, `validation/` and every local branch finds only the
  two plan documents.
- **Kind:** performance · **Size:** M · **Deps (inference):** none.

### 2.4 Features and gaps

#### OI-055 — Stokes of the back elements (RB/TB)

- **Sources:** `docs/plans/synthesis_targets_plan.md` §5.1 ("Open: Stokes of
  the back elements"); `docs/plans/synthesis_open_items.md` §2 W8 ("Open: 2.
  Stokes of the back elements (RB/TB)").
- **What it is:** W8.6 gave front-element Stokes/DOP; the back elements have
  none, and S2/S3 read retardance so they are dropped through a plate.
- **Status:** `open`. The `StokesQuantity` label table (`targets.rs:624`)
  carries front labels only; the back Stokes bits do not exist.
- **Kind:** feature · **Size:** M · **Deps (inference):** OI-056 for the plate
  half.

#### OI-056 — Dispersion targets on the back elements, and across a plate

- **Sources:** `docs/plans/synthesis_targets_plan.md` §5.2 ("Open: the back
  elements (RB/TB), and dispersion across an incoherent plate (dropped there,
  like every phase demand)").
- **What it is:** W8.5 gave GD/GDD/TOD/FOD for the front elements with the
  stencil folded through the LM Jacobian and the needle; the back elements are
  absent and a plate drops dispersion with the other phase demands.
- **Status:** `open`. Front-only `dispersion` order on the phase demand
  (`synthesis_open_items.md` §2 W8).
- **Kind:** feature · **Size:** M · **Deps (inference):** OI-003 shares the
  plate-phase route.

#### OI-057 — Colour on back incidence is refused at compile

- **Sources:** `rust/navette/src/smatrix/synthesis/targets.rs:842`
  ("color: back-incidence color is not supported yet");
  `docs/plans/synthesis_open_items.md` §2 ("Colour on back incidence (compile
  refusal)"); `docs/plans/multi_environment_plan.md` §6 item 8
  ("Color × back refused … parked").
- **What it is:** A colour demand on a back-incidence curve is refused at
  compile instead of being computed; the multiplicative opacity composition
  was parked with it.
- **Status:** `open` (documented refusal). The error text still says "not
  supported yet".
- **Kind:** feature · **Size:** M · **Deps (inference):** OI-012.

#### OI-058 — Angle-cone and bandwidth-averaged targets

- **Sources:** `docs/plans/synthesis_targets_plan.md` §5.3;
  `docs/plans/synthesis_open_items.md` §2 "Further gaps" (W4 point weights are
  the building block).
- **What it is:** A cone of incidence angles and a finite source bandwidth
  would be integrated over (θ, λ) on the solver grid; today every demand is
  pointwise in angle and wavelength.
- **Status:** `open`. No cone/bandwidth target code exists in `synthesis/`
  (the only `bandwidth` hits are in `fit/data.rs`, the fit's own averaging
  refusal for non-intensity channels).
- **Kind:** feature · **Size:** L · **Deps (inference):** none.

#### OI-059 — Weight profiles per environment; colour with a spectral emphasis profile

- **Sources:** `docs/plans/synthesis_open_items.md` §2 "Further gaps".
- **What it is:** A target weight profile cannot be scoped to one environment,
  and a colour demand cannot carry a spectral emphasis profile.
- **Status:** `open`. `MeritTarget` carries one `weight` and the colour path
  takes none (`docs/spectralweave-target-kinds.md`: "colour demands take
  none").
- **Kind:** feature · **Size:** M · **Deps (inference):** OI-062.

#### OI-061 — The shared-sweep and merge reports

- **Sources:** `docs/plans/synthesis_targets_plan.md` §6 ("the shared-sweep
  and merge reports (items 6 and 8) — not done"); `synthesis_open_items.md` §2
  W7.
- **What it is:** Nothing reports which pool entries shared a sweep or which
  films fused. Deferred with `pool_share_tol` (D9).
- **Status:** `open` (off the list). Grep for `merge_report`/`sweep_report`
  finds nothing.
- **Kind:** feature · **Size:** S · **Deps (inference):** OI-060.

#### OI-062 — Target weights are refused by the `TargetWeaver` path

- **Sources:** `docs/spectralweave-target-kinds.md` ("weights on an **integral
  angular** target are refused …; colour demands take none; and the
  `TargetWeaver` path … refuses targets that carry them — they are read by
  `build_merit_spec` only").
- **What it is:** A documented asymmetry: weights work on the synthesis path
  and are refused on the weaver/`calculate_merit` path, and cannot be used on
  integral angular or colour targets at all.
- **Status:** `open` (documented limitation). The refusals are by design;
  whether that stays true is a product decision.
- **Kind:** API/breaking · **Size:** S · **Deps (inference):** OI-059.

#### OI-063 — The Debye-Waller / TIS scatter-loss option

- **Sources:** `docs/plans/scatter_loss_plan.md` line 3 ("**Status:** proposed
  (not yet scheduled)") and §6 "Explicitly out of scope (v1)".
- **What it is:** Every shipped roughness model is specular-only; the plan adds
  a physically grounded Debye-Waller/TIS scatter option plus a dedicated
  scatter channel so the lost energy is reported instead of being absorbed
  into the absorptance residual.
- **Status:** `open` (proposed, never scheduled). No `debye_waller`/`TIS`
  identifier exists in `rust/` or `src/` beyond the roughness enum values
  already shipped, and no branch carries it.
- **Kind:** feature · **Size:** L · **Deps (inference):** the accounting change
  touches every absorptance consumer.

### 2.5 API and breaking

OI-008, OI-009, OI-010, OI-016 and OI-062 are the API items and are detailed
above. No other breaking change is marked open anywhere: `CHANGELOG.md`
0.12.0's "Breaking" list is closed, and the `navette.data.data_path` removal
shipped with it.

### 2.6 Tests and CI

#### OI-049 — No bench and no Python exposure for ×K environments

- **Sources:** `docs/perf/HISTORY.md` §10.11.
- **What it is:** The only measurement of what an extra environment costs is a
  pinned-LM session measurement from the 0.7.x review, not a test. A gate wants
  a bench, and a bench wants `simulate_all`/`merit_multi` on the Python surface
  (neither is exposed).
- **Status:** `open`. Grep of `rust/navette-py/` finds no `simulate_all` or
  `merit_multi` binding.
- **Kind:** tests/CI (and API) · **Size:** M · **Deps (inference):** OI-050.

#### OI-053 — No criterion benches and no CI perf gate

- **Sources:** `docs/remediation_plan.md` §11 item 2 ("after R5.2 establishes
  the scaling baseline").
- **What it is:** Criterion benches and a CI performance gate were deferred;
  the scaling baseline landed in 0.6.15, so the stated condition is met.
- **Status:** `open`. Grep finds no `criterion` dependency in `Cargo.toml` or
  `rust/navette/Cargo.toml`; the benches remain pytest harnesses under
  `validation/benches/`.
- **Kind:** tests/CI · **Size:** M · **Deps (inference):** OI-001 (a stable
  measurement first).

#### OI-064 — `smatrix-SYNTHESIS_PLAN.md`'s Phase-7 cross-checks

- **Sources:** `docs/plans/smatrix-SYNTHESIS_PLAN.md` ("**Deferred to Phase
  7:** cross-check vs live `spectralweave.calculate_merit` through Python";
  "**Deferred to Phase 7:** first-insertion parity vs live Python
  `compute_p_function` on BBAR").
- **What it is:** Two cross-language parity checks postponed to a phase the
  plan never describes.
- **Status:** `unclear`. The suite has since grown parity oracles
  (`validation/parity/`, `test_needle_pin.py`) that cover the same ground at a
  different level, but no document says whether these two specific cross-checks
  were written or abandoned.
- **Kind:** tests/CI · **Size:** S · **Deps (inference):** none.

#### OI-065 — The non-ASCII message allowlist was never retired

- **Sources:** `docs/implementation_amendment_3.md` §6 (F3.1 retires C3's
  allowlist so "the tool goes fully blocking at that release");
  `docs/implementation_review_c.md` §6 (carry-forward item);
  `docs/implementation_plan.md` line 132.
- **What it is:** `tools/check_message_whitespace.py` allows non-ASCII
  characters that cp1252 can encode in seven named files; F3.1's exposure
  re-audit was supposed to empty that list and make the tool fully blocking.
  F3.1 shipped in 0.7.5 without it.
- **Status:** `open`. `tools/check_message_whitespace.py:56-63` still lists
  seven files (`color/tables.rs`, `smatrix/solver.rs`,
  `synthesis/color_merit.rs`, `synthesis/thickness_jacobian.rs`,
  `lsq/backends.rs`, `lsq/trf.rs`, `navette-py/src/synthesis_pipeline.rs`).
- **Kind:** tests/CI · **Size:** S · **Deps (inference):** none.

#### OI-066 — No cell-count check over the plan tables

- **Sources:** `docs/implementation_amendment_3.md` §6 last bullet ("F3.1's
  tool directory gains a cell-count check over the plan's tables (three lines
  of Python)").
- **What it is:** Two table-edit slips in the series were caught by hand; the
  check that would gate the class was scoped to F3.1 and never written.
- **Status:** `open`. `tools/` holds `check_cie_sync.py`, `check_exposure.py`,
  `check_message_whitespace.py`, `check_pyi_sync.py`, `check_review_docs.py`,
  `check_target_matrix.py`, `check_toolchain.py` and no table checker.
- **Kind:** tests/CI · **Size:** S · **Deps (inference):** none.

#### OI-067 — Remediation §7.3's optional tests

- **Sources:** `docs/remediation_plan.md` §7.3 items 1–7.
- **What it is:** Seven recommended-not-blocking tests: a lossless reciprocity
  property test, a Monte-Carlo statistics test vs the Python expander, a
  `UniInterpolator` pickle round-trip, hand-computed multiblock/hybrid cases,
  FH/Sprague interpolation vs scipy, coverage tooling in CI, and (item 7, done)
  the `get_weaved` key probe.
- **Status:** `open` for items 1–6, item 7 done. Evidence: `reciprocity`
  appears only in `validation/regression/structure/test_inversion.py` (a
  structural inversion test, not the R/T reciprocity oracle); no `pytest --cov`
  or `cargo llvm-cov` configuration exists in `pyproject.toml` or `ci.yml`.
- **Kind:** tests/CI · **Size:** M · **Deps (inference):** coverage tooling
  (item 6) would make the rest cheaper.

#### OI-084 — The code carries one `#[ignore]` test

- **Sources:** `rust/navette/src/smatrix/synthesis/evaluator.rs:4776`.
- **What it is:** `profile_lm_parts` is a profiling harness, run with
  `--ignored --nocapture`, not a skipped check.
- **Status:** `dropped (decision recorded)` in the doc comment ("a profile,
  not a check"). Listed so the marker inventory is complete; not a work item.
- **Kind:** tests/CI · **Size:** S · **Deps (inference):** none.

### 2.7 Docs

#### OI-068 — The exposure audit's 203/90 counts are stale

- **Sources:** `docs/plans/exposure_audit.md` ("Status: **203 pub fns, 90
  allowlisted internals, 0 gaps**").
- **What it is:** The audit states a count as its status; the crate has gained
  public functions since (fit, the AVX2 kernel internals, colour tables).
- **Status:** `unclear` whether the *count* is stale or the *claim*. The claim
  is enforced — `tools/check_exposure.py` runs in CI
  (`.github/workflows/ci.yml:178-179`), so "0 gaps" holds today by
  construction; only the printed numbers can be wrong. Re-running the tool is
  the check, and that needs a build.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-069 — "Loom" is still the project name in several docs

- **Sources:** `docs/remediation_plan.md` R6.4 item 4 and its 0.6.18 note
  ("items 4 (naming drift), 5 (doc-line batch) and 7 (README perf table) are
  still open").
- **What it is:** The project renamed to Navette but several documents keep the
  internal name in headers; the minimum accepted fix is one mapping line per
  document.
- **Status:** `open`. `grep -rl Loom docs/ README.md src/ rust/` still finds
  `docs/code_review.md`, `docs/materials-architecture.md`,
  `docs/plans/color/README.md`, `docs/plans/smatrix/REVIEW.md`,
  `docs/remediation_plan.md`, `rust/navette/src/color/mod.rs` and
  `rust/navette/src/smatrix/synthesis/structure.rs`.
  `docs/plans/color/README.md` now has the mapping paragraph, so the pattern to
  follow exists.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-070 — R6.4's doc-line batch is only partly applied

- **Sources:** `docs/remediation_plan.md` R6.4 item 5 (seven doc lines) and its
  0.6.18 note.
- **What it is:** Bradford matrix row-vector convention, `interp` `extrap`
  semantics, the KK 80 eV ceiling, the coverage-rule asymmetry for colour
  demands, weaver same-key concurrency semantics, the `seed=None` RNG comment,
  and the `SpectralTarget` docstring's spectral-label vocabulary.
- **Status:** `partly done`. Verified in the tree: `extrap='error'` now returns
  an `Err` naming the point and the suggestion
  (`rust/navette/src/interpolate/mod.rs:197-212`); the weaver same-key sentence
  exists (`opticalweaver.rs:22`); the `seed=None` asymmetry and the
  `SpectralTarget` label list still have no line I could find
  (`grep PDts src/navette/spectralweave/target.py` finds only `_PHASE_ONLY`),
  and the Bradford row-vector sentence is not in
  `docs/spectralweave-target-kinds.md`.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-071 — `structure_plan.md`'s deferred items are still `[P]`

- **Sources:** `docs/plans/structure_plan.md` line 10 ("Deferred items (c, f,
  g) get a proposal only") and the progress log ("STRUCT-3/6/7 remain [P]
  deferred").
- **Status:** `done (doc stale)`. The same document's round-2 log records
  STRUCT-3, STRUCT-6 and STRUCT-7 implemented, and
  `docs/plans/rust_first_plan.md` §0.1 states "STRUCT-1..10, all [V]". The
  header and the `[P]` markers were never rewritten.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-072 — `rust_first_plan.md` §9.7's "Awaiting user" list

- **Sources:** `docs/plans/rust_first_plan.md` §9.7.
- **What it is:** Five items awaiting the user (D2b definition, the dead
  `tests/` dir, program Phases 2–4 go-ahead, D2a go-ahead, the release re-run),
  three "ready on request" items and one housekeeping line.
- **Status:** `partly done`. `tests/` is gone (OI-074), binaries are untracked
  by policy (OI-075), the config pipeline builder exists (OI-076) and every
  later phase shipped (the 0.7/0.8/0.9 CHANGELOG entries and §10's order of
  work). The list still reads as a live queue.
- **Kind:** docs · **Size:** S · **Deps (inference):** OI-073.

#### OI-077 — `release_0_12_plan.md` still says the release ritual is pending

- **Sources:** `docs/plans/release_0_12_plan.md` §4 ("**Pending — usual release
  ritual** … then the tag `v0.12.0` and the publish").
- **Status:** `done (doc stale)`: 0.12.0 shipped and 0.12.1 follows it
  (`CHANGELOG.md`). The bullet was never marked done.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-078 — `validation/README.md`'s NEEDS-PORT rows

- **Sources:** `CHANGELOG.md` 0.5.9 "Known gaps" (the two whole-engine parity
  oracles loading a `navette_matrix` extension that does not exist);
  `validation/README.md` line 119.
- **Status:** `done (doc stale)`: R2.4a (0.6.11) ported them onto
  `core_engine`, and `validation/README.md` now states "No NEEDS-PORT rows".
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-079 — `docs/plans/bug_fix_plan.md`'s title still names `expander.py`

- **Sources:** `docs/remediation_plan.md` R6.4 item 2 note.
- **Status:** `done (doc stale)`: the page was closed in 0.6.18, but its
  subtitle still describes `navette.structure` internals (`structure.py`,
  `expander.py`, `architect.py`) that no longer exist as separate modules; the
  first line carries the CLOSED banner, which is the important half.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-080 — `color_targets_proposal.md` still reads "proposal (not implemented)"

- **Sources:** `docs/plans/color_targets_proposal.md` line 3.
- **Status:** `superseded`: the Option B plan shipped across 0.4.2x–0.12.0
  (colour targets, per-channel tolerances, `DeltaUV`, `DeltaAB`, the `within`
  radius, named illuminants), so the proposal is history, not a queue item.
  Only D11 (OI-012) survives from it.
- **Kind:** docs · **Size:** S · **Deps (inference):** OI-012.

#### OI-081 — `spectralweave-optimization-notes.md` proposes a manifest for a crate layout that no longer exists

- **Sources:** `docs/plans/spectralweave-optimization-notes.md` (a
  `navette-spectralweave` 0.2.0 manifest with edition 2024 and pyo3 0.28);
  `docs/perf/HISTORY.md` §12.9 calls it "a plan with no measurements".
- **Status:** `superseded`: the single-crate merge (0.4.x) removed the
  subcrate, and the copy optimizations it proposes were measured in the 0.12
  passes (`HISTORY.md` §5). No open item survives; worth a "historical" banner
  so it is not mistaken for a plan.
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-082 — `synthesis_open_items.md` §5's release ritual is unstamped

- **Sources:** `docs/plans/synthesis_open_items.md` §5 ("release ritual (7
  version sites, fingerprints) not yet run").
- **Status:** `done (doc stale)`: 0.9.0 shipped with re-recorded needle
  digests and the bench fingerprint (`CHANGELOG.md` 0.12.1 records the current
  one), and all seven version sites carry 0.12.1 (`pyproject.toml:14` and the
  workspace manifests).
- **Kind:** docs · **Size:** S · **Deps (inference):** none.

#### OI-083 — `multi_environment_plan.md`'s 0.4.32 version reservations

- **Sources:** `docs/plans/multi_environment_plan.md` §7 (S1 0.4.32 … S4
  0.4.35) and line 16 ("Reserves **0.4.32+** on acceptance; the deferred
  opacity spec").
- **Status:** `superseded`: the phases shipped as 0.7.1–0.7.4, and the opacity
  reservation moved (still open as OI-012). The version numbers are history.
- **Kind:** docs · **Size:** S · **Deps (inference):** OI-012.

### 2.8 Housekeeping

#### OI-073 — The leftover dropped surface (chain surgery, lookup, block-contains)

- **Sources:** `docs/plans/rust_first_plan.md` §6 and §9.7 ("leftover dropped
  surface (chain surgery, index/label lookup, `simple_layer_list`, architect
  block-`__contains__`)").
- **What it is:** After the Rust flip a few Python-side conveniences were left
  unported: chain surgery on the Architect, index/label lookup, the legacy
  `generate_simple_layer_list` adapter, and block-level membership on the
  Architect.
- **Status:** `partly done`. The PyO3 architect now has
  `insert_layer`/`remove_layer`/`replace_layer`
  (`rust/navette-py/src/structure.rs:2293-2320`) and
  `insert_layer_at_global`/`remove_layer_at_global`; `simple_layer_list`
  survives only as a sentence in a docstring
  (`src/navette/structure/structure.py:77`); the Rust `Architect`
  (`rust/navette/src/structure/architect.rs`) has no `move_layer`, `clear` or
  block `__contains__`. No document says which of these are wanted.
- **Kind:** housekeeping · **Size:** M · **Deps (inference):** none.

#### OI-074, OI-075, OI-076 — The §9.7 housekeeping trio

- **Sources:** `docs/plans/rust_first_plan.md` §9.7.
- **Statuses:** all `done (doc stale)`.
  - OI-074 (dead `tests/` dir): there is no `tests/` directory at the repo root
    (`ls` shows `validation/`, not `tests/`).
  - OI-075 (binaries untracked): `git ls-files` matches no
    `.exe/.dll/.so/.dylib`.
  - OI-076 (config pipeline builder): `pipeline_from_config` is documented in
    `rust/navette/src/smatrix/synthesis/design_config.rs:8` and used by the
    Python door.
- **Kind:** housekeeping · **Size:** S · **Deps:** none.

---

## 3. Done, but the docs still say open

Twenty-one sentences across seventeen documents are now false. Listed with the
line to change; nothing here was edited.

| Document | Line / section | What it still says | What is true |
|---|---|---|---|
| `docs/plans/synthesis_open_items.md` | §2 W6 item 8 | "no guard" for back incidence from an absorbing plate | dropped at run setup with a warning (`driver.rs:608-666`); the same document's §5 says so |
| `docs/plans/synthesis_open_items.md` | §2 W6 item 5 | "Record it as the adopted model or schedule the field (decision D5)" | D5 is decided ("Keep the current model"); only the rename (OI-016) is open |
| `docs/plans/synthesis_open_items.md` | §5 | "release ritual … not yet run" | 0.9.0 shipped; fingerprints recorded |
| `docs/plans/synthesis_open_items.md` | §1.5 | plan-text drift list | the generated matrix (`tools/check_target_matrix.py`, CI-enforced) landed; only §1.5's own text is stale |
| `docs/physics_review_coherence_r2.md` | §3.1 note, §5 item 2 | C1's implementation half "still open"; multiblock "stays a phase" | W6 delivered incoherent synthesis through the cascade |
| `docs/implementation_status.md` | banner, §4 findings 1–5, 7 | seven open findings | C1–C3 closed them (OI-038) |
| `docs/implementation_status.md` | §2 table, F2.1–F2.4 / F3.1 rows | "not started" | shipped 0.7.1–0.7.5 |
| `docs/implementation_plan.md` | §8 decisions 1–5 | open questions for F2.1 | settled by the shipped code, never stamped (OI-018) |
| `docs/plans/multi_environment_plan.md` | §8, §7 | five open questions; 0.4.32–0.4.35 schedule | 0.7.1–0.7.4 shipped; questions unstamped |
| `docs/plans/rust_first_plan.md` | §9.7 | "Awaiting user" queue; dead `tests/` to delete/keep; binaries untracked | all resolved or shipped (OI-072, OI-074–076) |
| `docs/plans/structure_plan.md` | line 10, progress log | STRUCT-3/6/7 deferred (`[P]`) | all implemented (round 2 / `rust_first_plan.md` §0.1) |
| `docs/plans/release_0_12_plan.md` | §4 "Pending" | release ritual, tag, publish pending | 0.12.0 and 0.12.1 shipped |
| `docs/plans/release_0_12_plan.md` | "Open decisions" | colour API alternatives as open | both shipped in 0.12.0 |
| `docs/plans/color_targets_optionB_plan.md` | P3 list ("Still open after this patch: opacity only") | five release numbers old | the *statement* is still correct (OI-012); the surrounding status text is stale |
| `docs/plans/bug_fix_plan.md` | title / subtitle | `expander.py`, `models.py`, `architect.py` internals | closed in 0.6.18 (OI-037) |
| `docs/plans/color_targets_proposal.md` | line 3 | "proposal (not implemented)" | superseded by the shipped Option B (OI-080) |
| `docs/plans/smatrix/REVIEW.md` | build section | `test_loom.py`, `maturin develop` for the subcrate | the single-crate layout and the `validation/` battery replaced both |
| `docs/plans/spectralweave-optimization-notes.md` | whole page | a `navette-spectralweave` 0.2.0 manifest | the subcrate no longer exists (OI-081) |
| `docs/code_review.md` | §21, §22, §24.1, §24.2, line 262 | five defects still open | all fixed (OI-032, OI-035, OI-036, OI-037) |
| `docs/materials-implementation.md` | "Observation left as-is" | `ForouhiBloomerMetal2021` drops the free-electron term | both doors call `fb_metal_nk` (OI-031) |
| `CHANGELOG.md` | 0.6.1 "Known gaps" | `needle_gradient` unguarded; roughness/flags unvalidated | the guard shipped (R3.2, 0.6.1); the roughness/flags gap is real and open (OI-004) — split this line |

Two of these matter before 0.13.0 planning reads them: the
`synthesis_open_items.md` W6.8 paragraph and the
`physics_review_coherence_r2.md` C1 note. Both describe a finished feature as
unfinished.

---

## 4. Contradictions between documents

1. **The 0.12.1 performance composite.** `CHANGELOG.md`'s 0.12.1 table (vs
   0.12.0) and 0.12.0's table (vs `07ca063`) are two campaigns, but the root
   `README.md` presents their product as one measurement (−76 / −54 / −44 %),
   and it does not multiply out (−76.0 / −57.1 / −45.5 %).
   `docs/perf/HISTORY.md` §9.3(b) documents the mismatch; `docs/perf/README.md`
   repeats the per-campaign numbers, which is the trustworthy half.
2. **`synthesis_open_items.md` against itself.** §2 W6 item 8 says there is no
   guard for back incidence from an absorbing plate; §5 (2026-11-13 update)
   says such demands are dropped at run setup. The code follows §5.
3. **`physics_review_coherence_r2.md` against `synthesis_open_items.md`.** The
   review says C1's implementation half is open and the multiblock
   implementation "stays a phase"; the synthesis document says W6 delivered
   incoherent synthesis and the analytic Jacobian through the cascade. Both
   were written by the same project eight weeks apart; the newer one is right.
4. **`docs/perf/HISTORY.md` §4.5 against §9.3.** §4.5 presents the 0.12.1
   release table as a result; §9.3 says no raw data exists for it and the
   composites do not reconcile. `release_0_13_plan.md` D1 resolves the
   disagreement in favour of §9.3 (the table is documentary).
5. **`implementation_status.md` §2 against `implementation_plan.md`.** The
   status review's table says F2.1–F2.4 and F3.1 are "not started"; the
   implementation plan's master table strikes them DONE (0.7.1–0.7.5). The
   status document's own banner concedes it is a 0.6.42 snapshot, but its
   findings list is still cited elsewhere as live.
6. **`multi_environment_plan.md` §6 item 8 against the release notes.** The
   plan parks "color × back" as unchanged from draft one; the implemented
   behaviour is a compile error with its own message (`targets.rs:842`), which
   the plan never records — so a reader of the plan alone cannot tell whether
   colour-on-back is parked or refused.
7. **`docs/remediation_plan.md` §11 against the CHANGELOG.** §11 lists the QR
   LM solve as deferred ("add the planned comment only"); the 0.12.0 CHANGELOG
   describes a "parallel, column-major QR in Levenberg-Marquardt", which a
   reader can mistake for this item. They are different QRs (the TRF
   subproblem vs the normal-equation solve). Worth one disambiguating
   sentence.
8. **`docs/plans/general_fit_plan.md` §0/§1 against §6.** §0 says a `select`
   declaration was "deferred from phase 3"; §6 says it expands over
   `FitModel::addresses`, and `fit/request.rs` implements it. The deferral
   note is stale; only `OptMask`-based selection is genuinely absent.

---

## 5. Code and test markers

The tree is unusually clean; the whole inventory:

| Marker | Location | Linked planning item |
|---|---|---|
| `#[ignore]` | `rust/navette/src/smatrix/synthesis/evaluator.rs:4776` (`profile_lm_parts`) | none — a profiling harness by design (OI-084) |
| `pytest.mark.skipif` | `validation/regression/forward/test_forward_golden.py:111` (needs `NAVETTE_GOLDEN_REPORT=1`) | none — opt-in summary |
| `pytest.mark.skipif` | `validation/smoke/test_optimizer_backend.py:104,172` (needs `opt-minpack-lm`) | none — feature-gated backend |
| `pytest.mark.skipif` | `validation/smoke/test_optimizer_backend.py:208` (needs `opt-basin`) | none — feature-gated backend |

No `TODO`, `FIXME`, `XXX`, `HACK`, `todo!()` or `unimplemented!()` exists in
`rust/`, `src/` or `validation/` (grep, case-sensitive). `docs/code_review.md`
line 103 recorded the same at 0.6.x: "No `TODO`/`FIXME`/`HACK` debt in the Rust
core". There is no `tests/` directory, so the task's `tests/` scope is empty.

---

## 6. GitHub issues

| Issue | State | Relation to this audit |
|---|---|---|
| #5 | OPEN | Phase 2 shipped in 0.12.0; nothing left but closing it (OI-028). |
| #6 | CLOSED | Items 1–2 shipped (`inflate_rollback`, keep-best); item 3 not taken (OI-027). |
| #4 | CLOSED | `cos_theta` shipped in 0.12.0. |
| #2 | CLOSED | Basin backends shipped (0.7.8/0.8.0). |

`gh issue list --state open` returns #5 only.

---

## 7. Suggested candidates for 0.13.0 (a suggestion, not a decision)

Ordered by "what makes the next release honest", not by size.

1. **OI-001 — re-measure the 0.12.1 numbers and fix the README composite.**
   The only item where the project currently publishes a number it cannot
   reproduce; one run settles OI-041 and OI-042 too.
2. **OI-028 — close issue #5.** Costs one click; removes a false "open RFC".
3. **OI-004 — validate `roughness_values`/`incoherent_flags`.** A small,
   self-contained input-validation gap open since 0.5.9.
4. **OI-003 — keep single-block phase on a plate stack.** The largest
   user-visible hole left in synthesis, and D4's design already names the
   pieces.
5. **OI-008/OI-016 — the two naming debts** (`max_total_thickness_nm`,
   `substrate`→`exit`), bundled if 0.13.0 takes a breaking batch; skip both
   otherwise.
6. **OI-005 — the analytic Jacobian for K>1.** Makes joint runs as fast as flat
   ones; the fold machinery exists.
7. **OI-051 — analytic index columns in the fit.** The largest remaining
   Jacobian cost, and the route (a depth integral through `needle_operator`) is
   already named.
8. **OI-065/OI-066 — the two missing CI guards** (allowlist retirement, plan
   table cell count). Both are small and both were promised to F3.1.
9. **OI-018 plus the two stale paragraphs in §3 — stamp the decisions and fix
   the two sentences.** Zero code risk, and 0.13.0 planning otherwise reads two
   completed features as unfinished.
10. **OI-012/OI-013 — recall opacity** only if the maintainer wants a colour
    feature this cycle; otherwise leave it deferred with the decision recorded.

Explicitly *not* suggested for 0.13.0: OI-045, OI-046, OI-047, OI-050, OI-058
and OI-063 (each L and none blocking), and the eight already-decided items
(OI-023–OI-027, OI-084).

---

## 8. Documents read, and the ones skipped

Read in full or in the sections that carry status text:

- `docs/plans/`: `release_0_13_plan.md`, `synthesis_open_items.md`,
  `release_0_12_plan.md`, `general_fit_plan.md`, `synthesis_targets_plan.md`
  (§5–§7, matrix rows), `multi_environment_plan.md` (§6–§8),
  `rust_first_plan.md` (§6, §9, §9.7, progress log), `rust_port_plan.md`,
  `structure_plan.md` (deferred items, progress log), `bug_fix_plan.md`,
  `scatter_loss_plan.md`, `gradient_layers_plan.md` (D9),
  `needle_gradients_plan.md` (N6–N8), `edge_needles_plan.md` (B7 + order),
  `angle_units_plan.md` (A9), `color_targets_optionB_plan.md` (D10–D11),
  `color_targets_proposal.md`, `exposure_audit.md`,
  `spectralweave-optimization-notes.md`, `smatrix-SYNTHESIS_PLAN.md` (the
  Phase 2/4/7 deferrals), `plans/smatrix/REVIEW.md`, `plans/color/README.md`.
- `docs/`: `code_review.md`, `remediation_plan.md` (§6.4, §7.3, §9–§11),
  `implementation_plan.md` (§0, §8, master table), `implementation_status.md`,
  `implementation_amendment_3.md` (§0, §4.3, §6), `implementation_review_b/c/pd`
  (disposition tables), `implementation_plan_pd.md` (options),
  `physics_review_coherence.md`, `physics_review_coherence_r2.md`,
  `basin-backends.md`, `forward-golden.md`, `graded-media.md`,
  `materials-architecture.md`, `materials-implementation.md`,
  `materials-dispersion-usage.md`, `fitting.md`,
  `spectralweave-target-kinds.md`.
- `docs/perf/`: `HISTORY.md` (§4.5, §5, §9, §10, §11–§12), `README.md`,
  `2026-12-review-0.12.1-accuracy.md`, `2026-12-pass3.md` (recommendations),
  `2026-12-forensics.md` (P1–P8), `2026-12-pass1-item5.md`,
  `2026-12-pass2.md`, `2026-12-rebench-0.10-vs-0.11.md`, `history-data/`
  (directory listing).
- Root and validation: `CHANGELOG.md` (0.12.1, 0.12.0, 0.11.0, 0.9.0, 0.7.x,
  0.6.x known-gap sections), `README.md`, `validation/README.md`,
  `validation/review/README.md`.
- Code: `rust/navette/src/smatrix/synthesis/{driver,structure,config,environments,evaluator,pipeline,merit,targets,color_merit}.rs`,
  `rust/navette/src/{spectralweave/targetweaver.rs,spectralweave/opticalweaver.rs,structure/{layer,architect,specs}.rs,smatrix/solver.rs,fit/{jacobian,conventions.json,request}.rs,interpolate/mod.rs}`,
  `rust/navette-py/src/{structure,synthesis_pipeline}.rs`,
  `src/navette/{smatrix/smatrix.py,spectralweave/target.py,materials/__init__.py,structure/structure.py}`,
  `tools/*.py`, `.github/workflows/ci.yml`.

Skipped, with the reason:

- `docs/plans/color/func_01..16_*.md` — per-function port records dated
  2026-09; `docs/plans/color/README.md` carries their status and the shipped
  code is covered by `docs/code_review.md` §11, so the individual sheets add no
  open item.
- `docs/plans/smatrix/unit_task_func_0..3.md` — the smatrix port task sheets,
  superseded by the single-crate merge and `plans/smatrix/REVIEW.md`.
- `docs/perf/history-data/*.jsonl` — raw timing data, not planning text. Only
  the file inventory was used (to prove what is *not* stored).
- `docs/implementation_plan_amendment.md`, `implementation_plan_amendment_2.md`
  and the body of `implementation_review_pb.md` — the amendment chain is
  superseded by amendment 3, and review B's disposition table says "Nothing
  from this review is left open".
- `site/`, `examples/` — content, not planning documents.

`docs/plans/edge_needles_plan.md` §B7 and `docs/plans/angle_units_plan.md` §A9
were read in full and have **no** open items: every B7 step is marked "Built"
and both A9 questions are marked settled.

