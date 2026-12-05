//! K-sharding of replicated matmuls added into an existing `AllReduce`.

use super::{Fit, adopt, insert, lone_use, overlay_weight, place, sum_branch, whole_weight};
use crate::node::{Graph, Node, NodeId, Op, Row};
use crate::stages::Stage;
use crate::types::Placement;

/// Whether `id` is an entry or region output.
pub(super) fn is_boundary(g: &Graph, id: NodeId) -> bool {
    g.entries
        .iter()
        .flat_map(|e| &e.outputs)
        .any(|o| o.node == id)
        || g.regions.iter().flat_map(|r| &r.outputs).any(|&o| o == id)
}

/// Refreshes every region's input list after rewiring.
pub(super) fn refresh_regions(g: &mut Graph) {
    for r in 0..g.regions.len() {
        let (s, e) = (g.regions[r].start, g.regions[r].end);
        g.regions[r].inputs = g.reads(s, e);
    }
}

/// K-shards replicated matmuls added into an existing `AllReduce`.
pub(super) fn split_summed_k(out: &mut Graph, fit: &Fit) {
    if fit.parts.ranks() <= 1 {
        return;
    }
    let add = Op::Row(Row(vec![Stage::Add]));
    let mut at = 0;
    while at < out.nodes.len() {
        let id = NodeId(at as u32);
        at += 1;
        let node = out.node(id);
        let [a, b] = node.args[..] else {
            continue;
        };
        if node.op != add || a == b {
            continue;
        }
        let pick = match (sum_branch(out, a, id), sum_branch(out, b, id)) {
            (None, Some((_, _, ar))) => Some((a, ar)),
            (Some((_, _, ar)), None) => Some((b, ar)),
            _ => None,
        };
        let Some((mm, ar)) = pick else {
            continue;
        };
        let mnode = out.node(mm);
        if mnode.op != Op::Matmul
            || !lone_use(out, mm, id)
            || out.node(mnode.args[0]).ty.placement != Placement::Replicated
            || !whole_weight(out, mnode.args[1], 2)
            || overlay_weight(out, mnode.args[1])
        {
            continue;
        }
        let w = mnode.args[1];
        let Op::Weight(wi) = out.node(w).op else {
            continue;
        };
        let uses = out
            .nodes
            .iter()
            .filter(|n| n.args.iter().any(|&arg| out.node(arg).op == Op::Weight(wi)))
            .count();
        let exported = out
            .nodes
            .iter()
            .enumerate()
            .any(|(i, n)| n.op == Op::Weight(wi) && is_boundary(out, NodeId(i as u32)));
        if uses != 1 || exported {
            continue;
        }
        let numerics = out.node(ar).numerics;
        let mut tried = out.clone();
        place(&mut tried, w, 1);
        let sum = Node {
            op: Op::Row(Row(vec![Stage::AllReduce])),
            args: vec![mm],
            ty: tried.node(mm).ty.clone(),
            numerics,
        };
        insert(&mut tried, mm, sum);
        if adopt(out, tried, fit, 0, None) {
            at += 1;
        }
    }
}
