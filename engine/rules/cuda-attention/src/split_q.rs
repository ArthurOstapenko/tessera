//! Split nope/rope MLA query and WHT view peeling.

use super::{AttendKind, MLA_LATENT, MLA_WIDTH};
use tessera_graph::{Op, Stage, View};
use tessera_lower::{Arg, Read, Step, T, Term, Tree};

const NOPE: usize = 512;
const ROPE: usize = MLA_WIDTH - NOPE;
const WHT128: Term = Term::Stage(Stage::Hadamard { block: 128 });

fn peel_term(tree: &Tree, t: T, term: &Term) -> (T, bool) {
    match tree.inner(t, term) {
        Some(&[src]) if tree.node(src).form == tree.node(t).form => (src, true),
        _ => (t, false),
    }
}

fn peel_had(tree: &Tree, t: T, on: bool) -> (T, bool) {
    if on {
        peel_term(tree, t, &WHT128)
    } else {
        (t, false)
    }
}

fn slice_src(tree: &Tree, t: T, want_start: u64, want_len: usize) -> Option<T> {
    if tree.node(t).shape.last() != Some(&want_len) {
        return None;
    }
    let Term::Op(Op::View(View::Slice { axis: 2, start, .. })) = &tree.node(t).term else {
        return None;
    };
    (start.value(&tree.g.dims, &|d| tree.size(d)) == Some(want_start)).then(|| tree.node(t).args[0])
}

/// Picks the MLA variant, looking past optional output WHT-128.
pub(super) fn mla_kind(tree: &Tree, at: T, wide: bool) -> AttendKind {
    let at = if !wide && tree.node(at).term == WHT128 {
        tree.node(at).args[0]
    } else {
        at
    };
    let nope = matches!(&tree.node(at).term, Term::Op(Op::Attend(_)))
        && tree.node(tree.node(at).args[0]).shape.last() == Some(&MLA_LATENT);
    match (wide, nope) {
        (false, false) => AttendKind::Mla,
        (false, true) => AttendKind::MlaNoPe,
        (true, false) => AttendKind::Mla64,
        (true, true) => AttendKind::Mla64NoPe,
    }
}

/// Unwraps `Concat(nope, rope)`, `[1, 0, 2]` permutes, and WHT-128.
pub(super) fn peel(
    tree: &Tree,
    q: T,
    rows: usize,
    heads: usize,
    allow_rot: bool,
) -> (T, Option<(T, bool, bool)>, bool) {
    let swap = Term::Op(Op::View(View::Permute(vec![1, 0, 2])));
    if let Some(&[nope, rope]) = tree.inner(q, &Term::Op(Op::View(View::Concat))) {
        let form = tree.node(q).form;
        if tree.node(nope).shape[..] == [rows, heads, NOPE]
            && tree.node(rope).shape[..] == [rows, heads, ROPE]
            && tree.node(nope).form == form
            && tree.node(rope).form == form
        {
            let (n0, h0) = peel_had(tree, nope, allow_rot);
            let (n1, n_swap) = peel_term(tree, n0, &swap);
            let (n2, h1) = peel_had(tree, n1, allow_rot);
            let rot = h0 ^ h1;
            if rot
                && !n_swap
                && !tree.root(n2)
                && !tree.root(rope)
                && let (Some(a), Some(b)) = (
                    slice_src(tree, n2, 0, NOPE),
                    slice_src(tree, rope, NOPE as u64, ROPE),
                )
                && a == b
                && tree.node(a).form == form
            {
                return (a, None, true);
            }
            let (rq, r_swap) = peel_term(tree, rope, &swap);
            return (n2, Some((rq, n_swap, r_swap)), rot);
        }
    }
    if allow_rot && tree.node(q).shape.last() == Some(&NOPE) {
        let (nq, rot) = peel_had(tree, q, true);
        return (nq, None, rot);
    }
    (q, None, false)
}

/// Appends optional split `q_rope` read after stage buffer.
pub(super) fn push_read(reads: &mut Vec<Read>, rope: Option<T>) {
    if let Some(r) = rope {
        reads.push(Read::Node(r));
    }
}

/// Pushes `(q_rope, q_nope_rs, q_nope_hs, q_rope_rs, q_rope_hs, q_rope_off)` kernel args.
pub(super) fn push_args(
    args: &mut Vec<Arg>,
    rows: usize,
    heads: usize,
    q_width: usize,
    split: Option<(bool, bool)>,
    has_stage: bool,
    step: &Step,
) {
    let (q_rope, counts) = match split {
        None => (
            step.read(0),
            [heads * q_width, q_width, heads * q_width, q_width, NOPE],
        ),
        Some((ns, rs)) => (
            step.read(if has_stage { 7 } else { 6 }),
            [
                if ns { NOPE } else { heads * NOPE },
                if ns { rows * NOPE } else { NOPE },
                if rs { ROPE } else { heads * ROPE },
                if rs { rows * ROPE } else { ROPE },
                0,
            ],
        ),
    };
    args.push(q_rope);
    args.extend(counts.map(Arg::count));
}

fn slice512(tree: &Tree, t: T) -> Option<T> {
    let inner = slice_src(tree, t, 0, MLA_LATENT)?;
    (!tree.root(inner) && matches!(tree.node(inner).term, Term::Op(Op::Attend(_)))).then_some(inner)
}

/// Peels optional WHT-128 and `..512` latent slice on MLA attend.
pub(super) fn out_width(tree: &Tree, at: T, mla: bool, rot: bool, full: usize) -> (T, usize, bool) {
    if mla && rot && tree.node(at).term == WHT128 {
        let inner = tree.node(at).args[0];
        if !tree.root(inner) {
            if let Some(att) = slice512(tree, inner) {
                return (att, MLA_LATENT, true);
            }
            if tree.node(inner).shape.last() == Some(&MLA_LATENT)
                && matches!(tree.node(inner).term, Term::Op(Op::Attend(_)))
            {
                return (inner, MLA_LATENT, true);
            }
        }
    }
    slice512(tree, at)
        .filter(|_| mla)
        .map_or((at, full, false), |a| (a, MLA_LATENT, false))
}
