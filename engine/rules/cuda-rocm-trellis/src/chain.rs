//! Site matchers for trellis MoE and dense chains.

use super::moe::{coded_compute, parse_trellis};
use crate::find_matmul;
use tessera_device::epilogue::EPI_RELU2;
use tessera_graph::{Act, Op, Stage, View};
use tessera_linear::io::BLOCK;
use tessera_linear::{Dense, Epi, is_io};
use tessera_lower::sites::Coded;
use tessera_lower::{Compute, T, Term, Tree};

/// Coded down, gate and up of a gated MoE chain.
pub struct CodedChain {
    pub down: Coded,
    pub down_reads: Vec<T>,
    pub dk2: u32,
    pub dbook: u32,
    pub gate: Coded,
    pub gate_reads: Vec<T>,
    pub gk2: u32,
    pub gbook: u32,
    pub up: Coded,
    pub up_reads: Vec<T>,
    pub uk2: u32,
    pub ubook: u32,
    /// The compute all three projections share.
    pub compute: Compute,
}

/// Walks the rotated trellis down, gate and up below `down_at`.
pub fn walk_chain(tree: &Tree, down_at: T) -> Option<CodedChain> {
    let (down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }

    let gate_t = down_reads[0];
    let (gate, gate_reads) = (!tree.root(gate_t))
        .then(|| Coded::find_capped(tree, gate_t, BLOCK))
        .flatten()?;
    let (gk2, gbook) = parse_trellis(&gate)?;
    let gate_ok = gate.turned
        && matches!(gate.post, 2 | 4 | 7 | 9)
        && (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    if !gate_ok {
        return None;
    }

    let up_t = *gate_reads.get(5)?;
    let (up, up_reads) = (!tree.root(up_t))
        .then(|| Coded::find_capped(tree, up_t, BLOCK))
        .flatten()?;
    let (uk2, ubook) = parse_trellis(&up)?;
    let key = |c: &Coded, r: &[T]| (c.rows, c.n, c.k, c.count, c.first, c.repeat, r[0], r[2]);
    let up_ok =
        up.turned && matches!(up.post, 0 | 3 | 6) && key(&up, &up_reads) == key(&gate, &gate_reads);
    if !up_ok {
        return None;
    }

    let compute = coded_compute(tree, down_at, down_reads.get(5).copied())?;
    let shared = [(gate_t, Some(up_t)), (up_t, None)]
        .into_iter()
        .all(|(node_t, skip)| coded_compute(tree, node_t, skip) == Some(compute));
    shared.then_some(CodedChain {
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        compute,
    })
}

/// Matches `Mul(r, r)` over `Relu(cap * tanh(up / cap))`.
pub(crate) fn match_clamped_relu2(
    tree: &Tree,
    at: T,
    pick: fn(&Tree, T) -> Option<Dense>,
) -> Option<(Dense, Epi, u32)> {
    let n = tree.node(at);
    if n.term != Term::Stage(Stage::Mul) || !is_io(n.form, true) {
        return None;
    }
    let &[r0, r1] = n.args.as_slice() else {
        return None;
    };
    if r0 != r1 || !tree.joins_square(r0) || !is_io(tree.node(r0).form, true) {
        return None;
    }
    let rn = tree.node(r0);
    if rn.term != Term::Stage(Stage::Act(Act::Relu)) || rn.args.len() != 1 {
        return None;
    }
    let (up_t, cap) = Coded::softcap(tree, rn.args[0])?;
    let up_mm = find_matmul(tree, up_t, None, 12).unwrap_or(up_t);
    if tree.root(up_t)
        || tree.compute_at(up_t) != tree.compute_at(at)
        || tree.compute_at(up_mm) != tree.compute_at(at)
    {
        return None;
    }
    let up = pick(tree, up_t)?;
    let epi = Epi {
        mode: EPI_RELU2,
        y_bf16: n.form.name() == "bf16",
        ..Epi::default()
    };
    Some((up, epi, cap.to_bits()))
}

/// Matches unshared split-half `silu(x[.., 0..k]) * x[.., k..2k]`.
pub(crate) fn match_split_silu(tree: &Tree, h: T, [m, k]: [usize; 2]) -> Option<T> {
    let hn = tree.node(h);
    if tree.root(h)
        || tree.outputs.iter().any(|(o, _)| *o == h)
        || tree.appends(h)
        || hn.term != Term::Stage(Stage::Mul)
        || hn.args.len() != 2
        || tree.elements(h) != m * k
    {
        return None;
    }
    let slice_at = |s: T, want: u64| -> Option<T> {
        let sn = tree.node(s);
        let Term::Op(Op::View(View::Slice { axis, start, len })) = &sn.term else {
            return None;
        };
        let last = sn.shape.len().checked_sub(1)?;
        (!tree.root(s)
            && *axis as usize == last
            && tree.eval(start) == Some(want)
            && tree.eval(len) == Some(k as u64))
        .then_some(sn.args[0])
    };
    for (g, v) in [(hn.args[0], hn.args[1]), (hn.args[1], hn.args[0])] {
        if !tree.root(g)
            && tree.node(g).term == Term::Stage(Stage::Act(Act::Silu))
            && let Some(raw) = slice_at(tree.node(g).args[0], 0)
            && slice_at(v, k as u64) == Some(raw)
            && tree.node(raw).shape.last() == Some(&(2 * k))
            && tree.elements(raw) == m * 2 * k
            && is_io(tree.node(raw).form, true)
        {
            return Some(raw);
        }
    }
    None
}

/// Matches unshared `gelu_tanh(gate) * up` feeding a trellis matmul.
pub(crate) fn match_geglu(tree: &Tree, h: T, [m, k]: [usize; 2]) -> Option<(T, T)> {
    let hn = tree.node(h);
    if tree.root(h)
        || tree.outputs.iter().any(|(o, _)| *o == h)
        || tree.appends(h)
        || hn.term != Term::Stage(Stage::Mul)
        || hn.args.len() != 2
        || tree.elements(h) != m * k
    {
        return None;
    }
    for (g, up) in [(hn.args[0], hn.args[1]), (hn.args[1], hn.args[0])] {
        if !tree.root(g)
            && !tree.outputs.iter().any(|(o, _)| *o == g)
            && !tree.appends(g)
            && tree.node(g).term == Term::Stage(Stage::Act(Act::GeluTanh))
            && let Some(&gate) = tree.node(g).args.first()
            && tree.node(gate).shape.last() == Some(&k)
            && tree.elements(gate) == m * k
            && is_io(tree.node(gate).form, true)
            && tree.node(up).shape.last() == Some(&k)
            && tree.elements(up) == m * k
            && is_io(tree.node(up).form, true)
        {
            return Some((gate, up));
        }
    }
    None
}
