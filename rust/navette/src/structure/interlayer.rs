// SPDX-License-Identifier: LGPL-3.0-or-later
//! Gradient interlayer: a gradient film between two plain films that takes
//! its materials and its thickness from them.
//!
//! An interlayer (`LayerType::Interlayer`) defines no material of its own.
//! Its gradient runs from the film above it (`material_a`, the ambient
//! side, `f = 0`) to the film below it (`material_b`, the substrate side,
//! `f = 1`), through the usual [`GradientSpec`] machinery: kernel, mode,
//! shape and sublayer override come from the interlayer's own (optional)
//! `gradient` template, the endpoint names from its neighbours.
//!
//! STORED VALUES STAY AS ENTERED. The neighbours keep their thicknesses
//! `d_a` and `d_b`, and the interlayer keeps its own `d_g`. Only when the
//! solver rows are built (`expand`) does the interlayer take its width
//! from the neighbours, in proportion to their thicknesses:
//!
//! ```text
//! S     = d_a + d_b
//! width = min(d_g, S)                  (the cut-down rule)
//! d_a'  = d_a - width * d_a / S        (>= 0)
//! d_b'  = d_b - width * d_b / S        (>= 0)
//! d_a' + width + d_b' == S             (never more than the two neighbours)
//! ```
//!
//! The cut works on the thicknesses that are finally emitted: group-scaled
//! and, in an error run, after the thickness draws (the expander draws every
//! entry's thickness first when the sequence holds an interlayer). However a
//! group or a draw moves the three, the interlayer never comes out wider
//! than its neighbours hold. Interlayers are resolved from the top down in
//! their authored order, so a film shared by two interlayers gives to the
//! upper one first and the lower one takes from what is left.
//!
//! INVERSION. In an inverted run the traversal order is the authored order
//! turned over. An inverted interlayer's authored upper neighbour is the
//! entry AFTER it in traversal, so its gradient's `material_a` is that
//! entry's material; the expander's usual row reversal for inverted entries
//! then puts each material's end of the profile against its own film. The
//! cut is symmetric in the two neighbours, so only the order in which a
//! chain is resolved needs the authored view ([`interlayer_cut_order`]).
//!
//! Neighbours must be plain coherent films: no gradient, no `inhomogen`, no
//! `interface` slice, no half-space, no other interlayer.

use crate::structure::enums::LayerType;
use crate::structure::gradient::GradientSpec;
use crate::structure::layer::Layer;

/// What the cut-down rule did for one interlayer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InterlayerCut {
    /// The interlayer's emitted width, `min(d_g, d_a + d_b)`.
    pub width: f64,
    /// Thickness taken from the upper neighbour.
    pub from_upper: f64,
    /// Thickness taken from the lower neighbour.
    pub from_lower: f64,
    /// `true` when `d_g` asked for more than the neighbours hold.
    pub capped: bool,
}

/// The proportional cut-down rule (see the module docs). Negative inputs
/// count as zero. When the interlayer takes everything, the neighbours
/// reach exactly zero.
pub(crate) fn interlayer_cut(d_upper: f64, d_g: f64, d_lower: f64) -> InterlayerCut {
    let du = d_upper.max(0.0);
    let dl = d_lower.max(0.0);
    let g = d_g.max(0.0);
    let s = du + dl;
    if !(s > 0.0) {
        return InterlayerCut {
            width: 0.0,
            from_upper: 0.0,
            from_lower: 0.0,
            capped: g > 0.0,
        };
    }
    if g >= s {
        return InterlayerCut {
            width: s,
            from_upper: du,
            from_lower: dl,
            capped: g > s,
        };
    }
    let from_upper = (g * (du / s)).min(du);
    let from_lower = (g - from_upper).clamp(0.0, dl);
    InterlayerCut {
        width: g,
        from_upper,
        from_lower,
        capped: false,
    }
}

/// The inverse of [`interlayer_cut`] on its uncut branch: from the emitted
/// thicknesses `(a, g, b)` back to the stored `(d_a, d_g, d_b)`.
///
/// Every emitted triple with `a, b >= 0` comes from exactly one stored
/// triple with `d_g <= d_a + d_b`, so a thickness optimizer that moves the
/// three rows freely (each `>= 0`) explores exactly the stored designs
/// whose interlayer is not cut. When both neighbours are fully consumed
/// (`a + b == 0`) the split is not recoverable; it is reported as halves.
pub(crate) fn interlayer_stored(a: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let a = a.max(0.0);
    let b = b.max(0.0);
    let g = g.max(0.0);
    let ab = a + b;
    if ab > 0.0 {
        (a + g * (a / ab), g, b + g * (b / ab))
    } else {
        (0.5 * g, g, 0.5 * g)
    }
}

/// The template an interlayer uses when it carries no `gradient`: a linear
/// FixedSpan from the upper material (`f = 0`) to the lower (`f = 1`),
/// Bruggeman.
pub(crate) fn default_interlayer_gradient() -> GradientSpec {
    GradientSpec::fixed_span("", "", 0.0, 1.0)
}

/// The interlayer's gradient with its endpoints named after its neighbours.
/// A template may leave `material_a` / `material_b` empty (the usual
/// spelling) or name the neighbours themselves; any other name is refused.
pub(crate) fn resolve_interlayer_gradient(
    name: &str,
    template: Option<&GradientSpec>,
    upper: &str,
    lower: &str,
) -> Result<GradientSpec, String> {
    let mut g = template
        .cloned()
        .unwrap_or_else(default_interlayer_gradient);
    for (field, given, want) in [
        ("material_a", &mut g.material_a, upper),
        ("material_b", &mut g.material_b, lower),
    ] {
        if given.is_empty() {
            *given = want.to_string();
        } else if given != want {
            return Err(format!(
                "interlayer '{name}': gradient {field} '{given}' is not its neighbour \
                 '{want}'; an interlayer takes its materials from the films around it \
                 (leave {field} empty)"
            ));
        }
    }
    Ok(g)
}

/// The fatal shape checks for interlayer `k` of `seq`, as one message.
fn interlayer_error(seq: &[(Layer, bool)], k: usize) -> Option<String> {
    let g = &seq[k].0;
    let name = g.material.as_str();
    if g.inhomogen || g.interface || !g.coherent {
        return Some(format!(
            "interlayer '{name}' must be coherent, without inhomogen and without an \
             interface slice"
        ));
    }
    if k == 0 || k + 1 >= seq.len() {
        return Some(format!(
            "interlayer '{name}' needs a film on each side; it is at the edge of the stack"
        ));
    }
    for (side, (n, _)) in [("upper", &seq[k - 1]), ("lower", &seq[k + 1])] {
        let what = if n.layer_type == LayerType::Interlayer {
            Some("another interlayer")
        } else if n.layer_type != LayerType::Film {
            Some("a half-space (ambient or substrate)")
        } else if n.gradient.is_some() || n.inhomogen {
            Some("a graded film")
        } else if n.interface {
            Some("a film with an interface slice")
        } else if !n.coherent {
            Some("an incoherent film")
        } else if n.material == g.material {
            Some("a film of the interlayer's own name")
        } else {
            None
        };
        if let Some(what) = what {
            return Some(format!(
                "interlayer '{name}': its {side} neighbour '{}' is {what}; an interlayer \
                 sits between two plain coherent films",
                n.material
            ));
        }
    }
    None
}

/// `seq` with every interlayer's gradient resolved against its neighbours,
/// after checking each one's shape. `None` when `seq` holds no interlayer,
/// so stacks without one never pay for a copy.
pub(crate) fn lower_interlayers(
    seq: &[(Layer, bool)],
) -> Result<Option<Vec<(Layer, bool)>>, String> {
    if !seq
        .iter()
        .any(|(l, _)| l.layer_type == LayerType::Interlayer)
    {
        return Ok(None);
    }
    let mut out = seq.to_vec();
    for k in 0..seq.len() {
        if seq[k].0.layer_type != LayerType::Interlayer {
            continue;
        }
        if let Some(msg) = interlayer_error(seq, k) {
            return Err(msg);
        }
        // The authored upper neighbour: the traversal predecessor, or the
        // successor when the interlayer is an entry of an inverted run.
        let (upper, lower) = if seq[k].1 {
            (&seq[k + 1].0.material, &seq[k - 1].0.material)
        } else {
            (&seq[k - 1].0.material, &seq[k + 1].0.material)
        };
        let g = resolve_interlayer_gradient(
            &seq[k].0.material,
            seq[k].0.gradient.as_ref(),
            upper,
            lower,
        )?;
        if let Some(msg) = g.expansion_error(false) {
            return Err(format!("interlayer '{}': {msg}", seq[k].0.material));
        }
        out[k].0.gradient = Some(g);
    }
    Ok(Some(out))
}

/// The interlayers of `seq` (their entry indices) in the order the cut
/// resolves them: top-down in AUTHORED order. Traversal order, except that
/// each run of consecutive inverted entries is taken last entry first,
/// because that run was authored the other way up.
pub(crate) fn interlayer_cut_order(seq: &[(Layer, bool)]) -> Vec<usize> {
    cut_order_by(
        seq.len(),
        |k| seq[k].0.layer_type == LayerType::Interlayer,
        |k| seq[k].1,
    )
}

/// [`interlayer_cut_order`] over `n` entries described by two predicates:
/// which entries are interlayers and which are inverted. Edge entries are
/// never interlayers here (they have no neighbour pair).
pub(crate) fn cut_order_by(
    n: usize,
    interlayer: impl Fn(usize) -> bool,
    inverted: impl Fn(usize) -> bool,
) -> Vec<usize> {
    let is_inter = |k: usize| k > 0 && k + 1 < n && interlayer(k);
    let mut order = Vec::new();
    let mut i = 0;
    while i < n {
        if !inverted(i) {
            if is_inter(i) {
                order.push(i);
            }
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && inverted(j) {
            j += 1;
        }
        order.extend((i..j).rev().filter(|&k| is_inter(k)));
        i = j;
    }
    order
}

/// Apply the cut-down rule to the effective thicknesses `t` (one per entry
/// of `seq`), top-down in authored order. Returns each interlayer's index
/// and cut.
pub(crate) fn apply_interlayer_cuts(
    seq: &[(Layer, bool)],
    t: &mut [f64],
) -> Vec<(usize, InterlayerCut)> {
    let mut cuts = Vec::new();
    for k in interlayer_cut_order(seq) {
        let cut = interlayer_cut(t[k - 1], t[k], t[k + 1]);
        t[k - 1] = (t[k - 1] - cut.from_upper).max(0.0);
        t[k] = cut.width;
        t[k + 1] = (t[k + 1] - cut.from_lower).max(0.0);
        cuts.push((k, cut));
    }
    cuts
}

/// The inverse of [`apply_interlayer_cuts`] on its uncut branch: from the
/// emitted thicknesses `t` back to the stored ones, undoing the cuts in the
/// reverse of their order. A re-emission that runs through `expand` again
/// feeds it these, so the cut it applies lands on the rows it started from.
pub(crate) fn uncut_interlayers(seq: &[(Layer, bool)], t: &mut [f64]) {
    for k in interlayer_cut_order(seq).into_iter().rev() {
        let (a, g, b) = interlayer_stored(t[k - 1], t[k], t[k + 1]);
        t[k - 1] = a;
        t[k] = g;
        t[k + 1] = b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn film(name: &str, d: f64) -> (Layer, bool) {
        (Layer::film(d, name), false)
    }

    fn inter(name: &str, d: f64) -> (Layer, bool) {
        let mut l = Layer::film(d, name);
        l.layer_type = LayerType::Interlayer;
        (l, false)
    }

    #[test]
    fn cut_is_proportional_and_conserves_the_total() {
        let c = interlayer_cut(60.0, 20.0, 40.0);
        assert!(!c.capped);
        assert_eq!(c.width, 20.0);
        assert!((c.from_upper - 12.0).abs() < 1e-12);
        assert!((c.from_lower - 8.0).abs() < 1e-12);
        let total = (60.0 - c.from_upper) + c.width + (40.0 - c.from_lower);
        assert!((total - 100.0).abs() < 1e-12);
    }

    #[test]
    fn a_thicker_interlayer_is_cut_down_to_the_neighbours() {
        let c = interlayer_cut(30.0, 500.0, 70.0);
        assert!(c.capped);
        assert_eq!(c.width, 100.0);
        assert_eq!(c.from_upper, 30.0);
        assert_eq!(c.from_lower, 70.0);
        // Exactly at the sum: consumed, not capped.
        let c = interlayer_cut(30.0, 100.0, 70.0);
        assert!(!c.capped);
        assert_eq!((c.from_upper, c.from_lower), (30.0, 70.0));
    }

    #[test]
    fn degenerate_cuts() {
        let c = interlayer_cut(0.0, 5.0, 0.0);
        assert_eq!(c.width, 0.0);
        assert!(c.capped);
        let c = interlayer_cut(10.0, 0.0, 10.0);
        assert_eq!((c.width, c.from_upper, c.from_lower), (0.0, 0.0, 0.0));
        assert!(!c.capped);
        // One empty neighbour: everything comes from the other.
        let c = interlayer_cut(0.0, 4.0, 10.0);
        assert_eq!((c.from_upper, c.from_lower), (0.0, 4.0));
    }

    #[test]
    fn stored_values_round_trip_through_the_cut() {
        for &(da, dg, db) in &[
            (60.0, 20.0, 40.0),
            (1.0, 0.5, 300.0),
            (55.5, 0.0, 12.25),
            (10.0, 19.0, 10.0),
        ] {
            let c = interlayer_cut(da, dg, db);
            let (a, g, b) = (da - c.from_upper, c.width, db - c.from_lower);
            let (ra, rg, rb) = interlayer_stored(a, g, b);
            assert!((ra - da).abs() < 1e-9, "{da} {dg} {db}: a {ra}");
            assert_eq!(rg, dg);
            assert!((rb - db).abs() < 1e-9, "{da} {dg} {db}: b {rb}");
        }
        // A capped interlayer reports its emitted width, the cut-down value.
        let (ra, rg, rb) = interlayer_stored(0.0, 100.0, 0.0);
        assert_eq!((ra, rg, rb), (50.0, 100.0, 50.0));
    }

    #[test]
    fn lowering_names_the_neighbours_and_checks_the_shape() {
        let seq = vec![film("H", 50.0), inter("G", 10.0), film("L", 80.0)];
        let low = lower_interlayers(&seq).unwrap().unwrap();
        let g = low[1].0.gradient.as_ref().unwrap();
        assert_eq!((g.material_a.as_str(), g.material_b.as_str()), ("H", "L"));
        // No interlayer: nothing to copy.
        assert!(lower_interlayers(&[film("H", 1.0)]).unwrap().is_none());
        // At the edge.
        let e = lower_interlayers(&[inter("G", 1.0), film("H", 1.0)]).unwrap_err();
        assert!(e.contains("edge"), "{e}");
        // A graded neighbour.
        let mut bad = seq.clone();
        bad[2].0.inhomogen = true;
        let e = lower_interlayers(&bad).unwrap_err();
        assert!(e.contains("graded"), "{e}");
        // Two interlayers back to back.
        let e = lower_interlayers(&[
            film("H", 1.0),
            inter("G", 1.0),
            inter("G2", 1.0),
            film("L", 1.0),
        ])
        .unwrap_err();
        assert!(e.contains("another interlayer"), "{e}");
        // A template naming a foreign material.
        let mut bad = seq.clone();
        bad[1].0.gradient = Some(GradientSpec::fixed_span("X", "", 0.0, 1.0));
        let e = lower_interlayers(&bad).unwrap_err();
        assert!(e.contains("not its neighbour"), "{e}");
    }

    const WL: [f64; 2] = [1000.0, 1500.0];

    fn provider() -> crate::structure::DictProvider {
        use crate::structure::Entry;
        use num_complex::Complex64 as C;
        let mut e = std::collections::HashMap::new();
        e.insert(
            "H".to_string(),
            Entry::Array(vec![C::new(2.35, 0.01), C::new(2.33, 0.008)]),
        );
        e.insert(
            "L".to_string(),
            Entry::Array(vec![C::new(1.46, 0.0), C::new(1.45, 0.0)]),
        );
        crate::structure::DictProvider::with_grid(e, WL.to_vec()).unwrap()
    }

    fn expand_seq(
        seq: &[(Layer, bool)],
        groups: &std::collections::HashMap<String, crate::structure::Group>,
    ) -> (crate::structure::SolverArrays, Vec<crate::structure::Span>) {
        crate::structure::expand(
            seq,
            &provider(),
            &WL,
            groups,
            crate::structure::ExpandOptions::deterministic(),
        )
        .unwrap()
    }

    fn span_sum(sa: &crate::structure::SolverArrays, sp: &crate::structure::Span) -> f64 {
        sa.thicknesses[sp.start..sp.end].iter().sum()
    }

    #[test]
    fn expansion_carves_the_neighbours_and_runs_upper_to_lower() {
        use crate::structure::MaterialProvider;
        let seq = vec![film("H", 60.0), inter("G", 20.0), film("L", 40.0)];
        let (sa, spans) = expand_seq(&seq, &std::collections::HashMap::new());
        assert_eq!(spans.len(), 3);
        assert!((span_sum(&sa, &spans[0]) - 48.0).abs() < 1e-12);
        assert!((span_sum(&sa, &spans[1]) - 20.0).abs() < 1e-12);
        assert!((span_sum(&sa, &spans[2]) - 32.0).abs() < 1e-12);
        assert!(spans[1].end - spans[1].start >= 3, "a gradient span");
        // The first sublayer is the upper material, the last the lower.
        let h = provider().nk("H", &WL).unwrap();
        let l = provider().nk("L", &WL).unwrap();
        for (z, w) in sa.row(spans[1].start).iter().zip(&h) {
            assert!((z - w).norm() < 1e-9, "{z} vs {w}");
        }
        for (z, w) in sa.row(spans[1].end - 1).iter().zip(&l) {
            assert!((z - w).norm() < 1e-9, "{z} vs {w}");
        }
        // The stored values are untouched.
        assert_eq!(seq[0].0.thickness, 60.0);
        assert_eq!(seq[1].0.thickness, 20.0);
        assert_eq!(seq[2].0.thickness, 40.0);
    }

    #[test]
    fn expansion_cuts_an_oversized_interlayer_and_keeps_the_span_at_zero() {
        let seq = vec![film("H", 30.0), inter("G", 1000.0), film("L", 70.0)];
        let (sa, spans) = expand_seq(&seq, &std::collections::HashMap::new());
        assert_eq!(span_sum(&sa, &spans[0]), 0.0);
        assert_eq!(span_sum(&sa, &spans[1]), 100.0);
        assert_eq!(span_sum(&sa, &spans[2]), 0.0);
        let total: f64 = sa.thicknesses.iter().sum();
        assert_eq!(total, 100.0);
        // Width zero: the span is still a gradient span (of empty rows).
        let seq = vec![film("H", 30.0), inter("G", 0.0), film("L", 70.0)];
        let (sa, spans) = expand_seq(&seq, &std::collections::HashMap::new());
        assert!(spans[1].end - spans[1].start >= 3);
        assert_eq!(span_sum(&sa, &spans[1]), 0.0);
        assert_eq!(span_sum(&sa, &spans[0]), 30.0);
    }

    #[test]
    fn expansion_cuts_the_group_scaled_thicknesses() {
        let mut groups = std::collections::HashMap::new();
        let mut g = crate::structure::Group::new("H");
        g.thick_factor = 2.0; // H is deposited twice as thick
        groups.insert("H".to_string(), g);
        let seq = vec![film("H", 30.0), inter("G", 200.0), film("L", 40.0)];
        let (sa, spans) = expand_seq(&seq, &groups);
        // S = 60 + 40: the cap reads the effective H.
        assert_eq!(span_sum(&sa, &spans[1]), 100.0);
        assert_eq!(span_sum(&sa, &spans[0]), 0.0);
    }

    #[test]
    fn cuts_run_top_down_through_a_shared_film() {
        let seq = vec![
            film("A", 40.0),
            inter("G1", 30.0),
            film("B", 20.0),
            inter("G2", 100.0),
            film("C", 10.0),
        ];
        let mut t = vec![40.0, 30.0, 20.0, 100.0, 10.0];
        let cuts = apply_interlayer_cuts(&seq, &mut t);
        assert_eq!(cuts.len(), 2);
        // G1 takes 30 of 60 in proportion 40:20.
        assert!((t[0] - 20.0).abs() < 1e-12 && (t[1] - 30.0).abs() < 1e-12);
        // B is left with 10; G2 asks 100 of 10 + 10 and is cut to 20.
        assert!(cuts[1].1.capped);
        assert!(t[2].abs() < 1e-12 && t[4].abs() < 1e-12);
        assert!((t[3] - 20.0).abs() < 1e-12);
        let total: f64 = t.iter().sum();
        assert!((total - 70.0).abs() < 1e-12);
    }

    fn inv(mut e: (Layer, bool)) -> (Layer, bool) {
        e.1 = true;
        e
    }

    /// In an inverted run the chain resolves in authored order (the run
    /// turned over): the mirror of the forward case above.
    #[test]
    fn cuts_in_an_inverted_run_follow_the_authored_order() {
        let seq: Vec<(Layer, bool)> = vec![
            film("C", 10.0),
            inter("G2", 100.0),
            film("B", 20.0),
            inter("G1", 30.0),
            film("A", 40.0),
        ]
        .into_iter()
        .map(inv)
        .collect();
        assert_eq!(interlayer_cut_order(&seq), vec![3, 1]);
        let mut t = vec![10.0, 100.0, 20.0, 30.0, 40.0];
        apply_interlayer_cuts(&seq, &mut t);
        assert!((t[4] - 20.0).abs() < 1e-12 && (t[3] - 30.0).abs() < 1e-12);
        assert!(t[2].abs() < 1e-12 && t[0].abs() < 1e-12);
        assert!((t[1] - 20.0).abs() < 1e-12);
    }

    /// `uncut_interlayers` is the exact inverse of the cut on its uncut
    /// branch, chains included, in both orientations.
    #[test]
    fn uncut_inverts_the_cut_for_chains_both_ways() {
        let fwd = vec![
            film("A", 40.0),
            inter("G1", 10.0),
            film("B", 30.0),
            inter("G2", 15.0),
            film("C", 25.0),
        ];
        let inverted: Vec<(Layer, bool)> = fwd.iter().cloned().map(inv).collect();
        for seq in [fwd, inverted] {
            let stored: Vec<f64> = seq.iter().map(|(l, _)| l.thickness).collect();
            let mut t = stored.clone();
            apply_interlayer_cuts(&seq, &mut t);
            uncut_interlayers(&seq, &mut t);
            for (a, b) in t.iter().zip(&stored) {
                assert!((a - b).abs() < 1e-12, "{t:?} vs {stored:?}");
            }
        }
    }

    fn expand_errors(
        seq: &[(Layer, bool)],
        groups: &std::collections::HashMap<String, crate::structure::Group>,
        seed: u64,
    ) -> (crate::structure::SolverArrays, Vec<crate::structure::Span>) {
        crate::structure::expand(
            seq,
            &provider(),
            &WL,
            groups,
            crate::structure::ExpandOptions {
                apply_errors: true,
                seed: Some(seed),
            },
        )
        .unwrap()
    }

    fn thickness_offset(name: &str, abs: f64, rel: f64) -> crate::structure::Group {
        let mut g = crate::structure::Group::new(name);
        g.error_mask = [0; 6];
        g.error_mask[crate::structure::enums::ErrorMask::Thickness as usize] = 1;
        g.thickness_error_params.abs_mean_delta_g = abs;
        g.thickness_error_params.abs_std_dev = 0.0;
        g.thickness_error_params.rel_mean_delta_g = rel;
        g.thickness_error_params.rel_std_dev = 0.0;
        g
    }

    /// With errors on, the cut reads the DRAWN thicknesses: an interlayer
    /// drawn thicker than its neighbours is still cut to them, and a
    /// neighbour drawn thinner gives proportionally less.
    #[test]
    fn errors_are_drawn_before_the_cut() {
        let seq = vec![film("H", 60.0), inter("G", 20.0), film("L", 40.0)];
        // G drawn +300 nm: cut to the neighbours' 100.
        let mut groups = std::collections::HashMap::new();
        groups.insert("G".to_string(), thickness_offset("G", 300.0, 0.0));
        let (sa, spans) = expand_errors(&seq, &groups, 7);
        assert_eq!(span_sum(&sa, &spans[1]), 100.0);
        assert_eq!(span_sum(&sa, &spans[0]), 0.0);
        assert_eq!(span_sum(&sa, &spans[2]), 0.0);
        // H drawn at half: S = 30 + 40, G takes 20 in proportion 30:40.
        let mut groups = std::collections::HashMap::new();
        groups.insert("H".to_string(), thickness_offset("H", 0.0, -0.5));
        let (sa, spans) = expand_errors(&seq, &groups, 7);
        let from_h = 20.0 * 30.0 / 70.0;
        assert!((span_sum(&sa, &spans[0]) - (30.0 - from_h)).abs() < 1e-9);
        assert!((span_sum(&sa, &spans[1]) - 20.0).abs() < 1e-9);
        assert!((span_sum(&sa, &spans[2]) - (40.0 - (20.0 - from_h))).abs() < 1e-9);
    }

    /// Random draws on all three: the three spans never hold more than the
    /// two drawn neighbours, so no span is negative and the interlayer is
    /// never wider than the sum around it; and a seed reproduces the run.
    #[test]
    fn random_errors_keep_the_interlayer_inside_its_neighbours() {
        let mut groups = std::collections::HashMap::new();
        for name in ["H", "G", "L"] {
            let mut g = thickness_offset(name, 0.0, 0.0);
            g.thickness_error_params.abs_std_dev = 25.0;
            groups.insert(name.to_string(), g);
        }
        let seq = vec![film("H", 30.0), inter("G", 40.0), film("L", 20.0)];
        let mut capped = 0;
        for seed in 0..200 {
            let (sa, spans) = expand_errors(&seq, &groups, seed);
            let (a, g, b) = (
                span_sum(&sa, &spans[0]),
                span_sum(&sa, &spans[1]),
                span_sum(&sa, &spans[2]),
            );
            assert!(a >= 0.0 && g >= 0.0 && b >= 0.0);
            if a == 0.0 && b == 0.0 && g > 0.0 {
                capped += 1;
            }
            let again = expand_errors(&seq, &groups, seed).0;
            assert_eq!(sa.thicknesses, again.thicknesses);
        }
        assert!(
            capped > 0,
            "some draws must ask for more than the neighbours hold"
        );
    }

    /// The gradient's end rows are the very spectra its neighbours are
    /// emitted with: group-scaled and, with n/k errors on, the neighbours'
    /// own draws (not a second draw of their groups), forward and turned.
    #[test]
    fn gradient_ends_carry_the_neighbours_drawn_index() {
        use crate::structure::enums::ErrorMask;
        let mut groups = std::collections::HashMap::new();
        for (name, factor) in [("H", 1.1), ("L", 0.95)] {
            let mut g = crate::structure::Group::new(name);
            g.error_mask = [0; 6];
            g.error_mask[ErrorMask::NReal as usize] = 1;
            g.error_mask[ErrorMask::NImag as usize] = 1;
            g.n_error_params.abs_std_dev = 0.05;
            g.k_error_params.abs_std_dev = 0.01;
            g.n_factor = factor;
            groups.insert(name.to_string(), g);
        }
        let fwd = vec![film("H", 60.0), inter("G", 20.0), film("L", 40.0)];
        let turned: Vec<(Layer, bool)> = fwd.iter().rev().cloned().map(inv).collect();
        let nominal = expand_seq(&fwd, &groups).0;
        let mut moved = false;
        for seed in 0..20 {
            // In traversal order each end row touches the film before or
            // after it, whichever way the block is turned.
            for (seq, upper, lower) in [(&fwd, 0, 2), (&turned, 0, 2)] {
                let (sa, sp) = expand_errors(seq, &groups, seed);
                let g = &sp[1];
                assert!(g.end - g.start >= 2);
                // The mixing rule at a pure end is exact to rounding.
                let same = |r: usize, s: usize| {
                    sa.row(r)
                        .iter()
                        .zip(sa.row(s))
                        .all(|(p, q)| (p - q).norm() < 1e-12)
                };
                assert!(same(g.start, sp[upper].start), "seed {seed}: upper end");
                assert!(same(g.end - 1, sp[lower].start), "seed {seed}: lower end");
                if upper == 0 {
                    moved |= sa.row(sp[0].start) != nominal.row(0);
                }
            }
        }
        assert!(moved, "the draws must move the neighbours' index");
    }

    /// An inverted interlayer is the forward one turned over: its rows are
    /// the reversed rows of the authored order, so each material's end of
    /// the profile still meets its own film, even for an asymmetric
    /// profile; the cut is the same.
    #[test]
    fn an_inverted_interlayer_is_the_forward_one_turned_over() {
        let empty = std::collections::HashMap::new();
        let mut g = inter("G", 20.0);
        g.0.gradient = Some(GradientSpec::fixed_span("", "", 0.2, 0.7));
        // Authored L / G / H, traversed forward ...
        let fwd = vec![film("L", 40.0), g.clone(), film("H", 60.0)];
        let (fa, fs) = expand_seq(&fwd, &empty);
        // ... and the same block inverted: traversal H / G / L.
        let turned: Vec<(Layer, bool)> = fwd.iter().rev().cloned().map(inv).collect();
        let (ia, is) = expand_seq(&turned, &empty);
        assert_eq!(fs[1].end - fs[1].start, is[1].end - is[1].start);
        let n = fs[1].end - fs[1].start;
        for i in 0..n {
            assert_eq!(fa.row(fs[1].start + i), ia.row(is[1].end - 1 - i));
            assert_eq!(
                fa.thicknesses[fs[1].start + i],
                ia.thicknesses[is[1].end - 1 - i]
            );
        }
        assert_eq!(span_sum(&fa, &fs[0]), span_sum(&ia, &is[2])); // L
        assert_eq!(span_sum(&fa, &fs[2]), span_sum(&ia, &is[0])); // H
        // A forward-run interlayer between the same films grades the other
        // way: the inverted one is NOT a forward interlayer in place.
        let plain = vec![film("H", 60.0), g, film("L", 40.0)];
        let (pa, ps) = expand_seq(&plain, &empty);
        assert_ne!(pa.row(ps[1].start), ia.row(is[1].start));
    }
}
