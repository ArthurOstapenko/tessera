//! Tensor-parallel sharding for Hy4 DFly2 / DFly v2.1 graphs.

use tessera_graph::{Graph, NodeId, Op, Parts, Placement, Select, Stage, VerifyError, verify};
use tessera_graph_passes::{MoeShard, Sharded, Shares, shard_mode};
use tessera_models_core::shared::dflash_shard::{adopt_split, insert_stage, shard_topk};
use tessera_trace::PathSeg;

fn weight_idx(g: &Graph, name: &str) -> Option<usize> {
    g.weights
        .iter()
        .position(|w| matches!(w.path.as_slice(), [PathSeg::Field(f)] if f == name))
}

fn split_logit_correction_mlp(out: &mut Graph, parts: &Parts, shares: &Shares) {
    let (Some(gw), Some(uw), Some(dw)) = (
        weight_idx(out, "lc_gate"),
        weight_idx(out, "lc_up"),
        weight_idx(out, "lc_down"),
    ) else {
        return;
    };
    if [gw, uw, dw]
        .iter()
        .any(|&i| out.weights[i].ty.placement != Placement::Replicated)
    {
        return;
    }
    let mut tried = out.clone();
    tried.weights[gw].ty.placement = Placement::split(0);
    tried.weights[uw].ty.placement = Placement::split(0);
    tried.weights[dw].ty.placement = Placement::split(1);
    let d_u32 = dw as u32;
    let mut mms: Vec<NodeId> = tried
        .nodes
        .iter()
        .enumerate()
        .filter_map(|(i, n)| {
            (n.op == Op::Matmul
                && n.args
                    .get(1)
                    .is_some_and(|a| tried.node(*a).op == Op::Weight(d_u32)))
            .then_some(NodeId(i as u32))
        })
        .collect();
    mms.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    for mm in mms {
        insert_stage(&mut tried, mm, Stage::AllReduce);
    }
    adopt_split(out, tried, parts, shares);
}

fn split_vocab_heads(out: &mut Graph, parts: &Parts, shares: &Shares) {
    let Some(hw) = weight_idx(out, "head") else {
        return;
    };
    if out.weights[hw].ty.placement != Placement::Replicated {
        return;
    }
    let ow = weight_idx(out, "lc_out_proj");
    if ow.is_some_and(|i| out.weights[i].ty.placement != Placement::Replicated) {
        return;
    }
    let mut tried = out.clone();
    tried.weights[hw].ty.placement = Placement::split(0);
    if let Some(i) = ow {
        tried.weights[i].ty.placement = Placement::split(0);
    }
    let mut ats: Vec<NodeId> = tried
        .nodes
        .iter()
        .filter_map(|n| match &n.op {
            Op::Select(Select::TopK { .. }) => n.args.first().copied(),
            _ => None,
        })
        .collect();
    if ats.is_empty() {
        return;
    }
    ats.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    ats.dedup();
    for at in ats {
        insert_stage(&mut tried, at, Stage::AllGather);
    }
    adopt_split(out, tried, parts, shares);
}

/// Shards a DFly2 / DFly v2.1 stepper graph across ranks.
pub fn shard(
    g: &Graph,
    parts: &Parts,
    shares: &Shares,
    moe: impl Into<MoeShard>,
) -> Result<Sharded, VerifyError> {
    let mut s = shard_mode(g, parts, shares, moe)?;
    if parts.ranks() > 1 {
        split_logit_correction_mlp(&mut s.graph, parts, shares);
        split_vocab_heads(&mut s.graph, parts, shares);
    }
    shard_topk(&mut s.graph, parts, shares);
    s.whole
        .retain(|w| s.graph.weights[w.weight as usize].ty.placement == Placement::Replicated);
    verify(&s.graph)?;
    Ok(s)
}
