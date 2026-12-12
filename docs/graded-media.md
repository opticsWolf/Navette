# Graded media: spans, expansion, and the two things that bite

A mixture gradient is a layer **property**, not a hand-built stack of
sublayers. One span names its two endpoint materials, a mixing rule, and a
profile mode; the expansion into sublayers happens inside, at assembly.

```python
per_film_flags = {"grad": {"gradient": {
    "material_b": nk_high,     # the inclusion (material_a is the film itself)
    "f_start": 0.0, "f_end": 1.0,   # FixedSpan: linear across the span
    "ema": "Bruggeman",
}}}
```

Two profile modes, and exactly one slope spelling is accepted (giving both
is refused rather than silently preferred):

| mode | keys | meaning |
|---|---|---|
| `FixedSpan` | `f_start`, `f_end` | composition runs linearly across the span |
| `RateCapped` | `f_start`, `rate`, `ref_thickness`, `f_min`, `f_max` | `f(z) = f_start + rate·z/ref_thickness`, clamped — a thick span saturates into a pure-material tail |

Single-material drift (`inhomogen` + `inh_delta`) is the same idea with one
material and has the same two modes. Its sign follows the literature's
inhomogeneity, `δ = (n_outer − n_substrate) / n̄`: `inh_delta > 0` raises the
index toward the outer surface, `< 0` toward the substrate, and the complex
index runs from `1 + δ/2` at the outer face to `1 − δ/2` at the substrate
face. Up to 0.8.1 the sign was the opposite; states and programs written
before schema v3 are negated on read.

## Gradient interlayers: a gradient that belongs to two films

An **interlayer** (`LayerType::Interlayer`, `layer_type = 3`) is the third
kind of graded medium, and it has no material of its own: it sits between
two plain films and runs from the one above it (ambient side, `f = 0`) to
the one below it (substrate side, `f = 1`). Give the film `None` as its
material and the flag, and the endpoints come from its neighbours:

```python
per_film_flags = {"G": {"interlayer": True}}     # FixedSpan 0 -> 1, Bruggeman
per_film_flags = {"G": {"interlayer": {"ema": "MaxwellGarnett", "sublayers": 5}}}
```

The profile is the ordinary `GradientSpec` — kernel, profile mode, sublayer
count — with the endpoint names left empty; naming a material that is not a
neighbour is refused. A config document spells the same film as a
`layer_type: 3` row. It is a gradient like the others, so it expands into
sublayer rows too: its `sublayers` are what a solve pays for it.

Its **width is not its own**. The stored value stays as authored; the
expansion carves the emitted width out of both neighbours in proportion to
their thicknesses — with `a`, `b` and `g` the rows are
`a − g·a/(a+b)`, `g`, `b − g·b/(a+b)` — so the three never hold more than
`a + b` and no row goes negative. One stored thicker than its neighbours
together is cut down to their sum when the stack is built, with a warning,
and the neighbours reach zero thickness but stay in the stack. Chains are
resolved top-down in authored order; with group factors or thickness errors
on, the cut reads the final **drawn** thicknesses, so the interlayer never
exceeds its drawn neighbours.

In synthesis the three rows are the free variables — they are exactly the
stored values with `g ≤ a + b`, so the cut *is* the bound — the interlayer
and its neighbours are never removed, `DesignStack.interlayers()` reports
the stored split behind the current rows, and the type survives inverted
blocks and multi-environment designs. Two limits bite before you use one:
the neighbours must be **plain coherent films** (not graded, no `interface`
slice, not another interlayer), and no needle goes in next to an
interlayer — a needle may split a neighbour, and the interlayer then binds
to the adjacent piece.

## Spans are authored; rows are solved

This is the number that matters and the one that is easy to miss. A span
expands into sublayers at assembly, and everything downstream — the
solver, the needle operator, a timing — sees **rows**.

`examples/rugate_gradient_vs_discrete.py` measures it: a 1550 nm rugate
notch in SiO₂:Ta₂O₅, authored as 504 linear spans, reaches the solver as
1512 rows (3 sublayers each), against 80 rows for the stepped
quarter-wave equivalent over the same index range. The graded design is
the better filter — no third-order band where the stepped stack reflects
100 % at 525 nm, and no passband ripple above 6 % — which is the whole
reason a rugate is bought. But it costs 19× the rows, and the solve cost
is linear in rows.

Two consequences worth stating plainly:

- **In a multi-environment run the row cost is ×K.** Each environment
  assembles and solves its own stack, so a 64-sublayer cover carried by
  three environments is 192 extra rows *per evaluation*. Where the
  surroundings are thick and passive, an S-matrix embedding (solve them
  once, reuse) would remove most of that; it is a known follow-up, not
  part of v1. See the environment section in
  [spectralweave-target-kinds.md](spectralweave-target-kinds.md).
- **A span's thickness can be an optimizer parameter.** The span is the
  parameter, not its sublayers — which is also why the sublayers are
  exempt from the thin-layer sweep (below).

## Névot-Croce on a graded span: read this before setting rtype 5

Interface roughness type 5 applies a Névot-Croce factor at **every
boundary it is set on**. A graded span's sublayer boundaries are
boundaries. Switching rtype 5 on across that 504-span rugate therefore
means 1511 interface factors, not the handful the author had in mind.

That is not merely expensive, it is outside the model. Névot-Croce is a
small-perturbation result, valid for

> σ ≪ λ **and** σ ≪ the layer thickness

and a sublayer is thin *by construction* — the span's thickness divided by
its sublayer count — so the second condition is the one that fails first.
A 37 nm span at 3 sublayers gives 12 nm rows; a σ of 3 nm is already a
quarter of the row.

The rule that follows: **set interface roughness on the spans you meant,
not on the expansion.** Roughness belongs on the real boundaries of the
coating — substrate, cover, the top surface — and a graded span's internal
boundaries are an artifact of the discretization, not features of the
film. Putting a Névot-Croce factor on them models a physical roughness
that is not there and does it with an approximation that does not hold.

## The thin-gradient floor

Sublayer thickness is the span's thickness divided by its sublayer count,
so a thin span has thin sublayers. At default settings a **3 nm gradient
is three 1 nm rows**, below the usual `clamp_min_nm` of 2 nm.

Those rows are **not deleted**. The thin-layer sweep filters on
`optimize`, and a sublayer is not an independent parameter — the span is —
so the expansion is exempt. (Before F0.1 it was not, and `clamp_all`
deleted pinned sublayers; that is fixed.)

What the exemption does *not* do is make a 3 nm gradient meaningful. Three
steps do not resolve a profile: the staircase approximation needs enough
rows that the index change per row is small compared to what a wave at λ
can distinguish, and at three rows it is not an approximation of a
gradient so much as a three-layer stack with unusual indices. If a
gradient has to be that thin, it is a **mixed layer** — author it as one,
with `inhomogen` if it drifts at all, and say so.

Rule of thumb: below roughly 6 nm at default sublayer counts you are at
the floor, and the honest description of the film is a mixture rather than
a gradient.

## See also

- `examples/rugate_gradient_vs_discrete.py` — the rugate notch and the
  row-count comparison above, runnable; also how to build a smooth
  profile from linear spans.
- `examples/multi_environment_ar.py` — one design, several surroundings,
  where the ×K row cost applies.
- [spectralweave-target-kinds.md](spectralweave-target-kinds.md) — the
  demand side, including the environment tag and the ×K cost note.
