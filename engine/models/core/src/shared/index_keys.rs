//! DSA indexer key scoring and top-k key selection.

use super::{Indexer, Turn, cat, layer_norm, turn_index};
use tessera_trace::DimName::Context;
use tessera_trace::{Act, DimExpr, DimName, Kept, Mask, Pairs, Tensor};

/// Indexer query heads.
pub const INDEX_HEADS: DimName = DimName::named("IndexHeads");
/// Indexer head width.
pub const INDEX_DIM: DimName = DimName::named("IndexDim");
/// Keys each query keeps.
pub const INDEX_KEEP: DimName = DimName::named("IndexKeep");

/// Each query's best `INDEX_KEEP` keys from the indexer weights `w`.
pub fn pick_index_keys_tree(
    w: &Indexer,
    (qr, h, kv_pos, rope_pos): (&Tensor, &Tensor, &Tensor, Turn),
    k_proj: Tensor,
    lead: &[DimExpr],
    step: Option<(&Tensor, &Kept)>,
    tree_meta: Option<&Tensor>,
    (rope, dim, theta, pairs, eps, nope): (u64, u64, f32, Pairs, f32, DimName),
) -> Tensor {
    let turn = |t| turn_index(t, rope_pos, rope, dim, theta, pairs, nope);
    let q = turn(
        qr.matmul(&w.wq)
            .reshape(cat(lead, [INDEX_HEADS.into(), INDEX_DIM.into()])),
    );
    let mut k = turn(layer_norm(&k_proj, &w.k_norm, &w.k_bias, eps));
    if let Some((slots, kept)) = step {
        k = k.append(kept, [slots, kv_pos]).gather(slots);
    }
    let by_head = h
        .matmul(&w.weights)
        .reshape(cat(lead, [1u64.into(), INDEX_HEADS.into()]));
    score_index_keys_tree(&q, &k, &by_head, lead, kv_pos, step.is_some(), tree_meta)
}

/// Each query's best `INDEX_KEEP` causal keys.
pub fn score_index_keys(
    q: &Tensor,
    k: &Tensor,
    by_head: &Tensor,
    lead: &[DimExpr],
    positions: &Tensor,
    is_step: bool,
) -> Tensor {
    score_index_keys_tree(q, k, by_head, lead, positions, is_step, None)
}

/// Each query's best `INDEX_KEEP` keys, under any tree mask.
pub fn score_index_keys_tree(
    q: &Tensor,
    k: &Tensor,
    by_head: &Tensor,
    lead: &[DimExpr],
    positions: &Tensor,
    is_step: bool,
    tree_meta: Option<&Tensor>,
) -> Tensor {
    let hits = q.matmul_rows(k).act(Act::Relu);
    let rank = lead.len() as u32 + 2;
    let swap: Vec<u32> = (0..rank - 2).chain([rank - 1, rank - 2]).collect();
    let mut ctx_shape = lead.to_vec();
    ctx_shape.push(Context.into());
    let scores = hits.permute(&swap).matmul_rows(by_head).reshape(ctx_shape);
    let seen = match tree_meta {
        Some(meta) => scores.tree_causal(meta),
        None if is_step => scores.causal(positions),
        None => scores.mask(Mask::Causal),
    };
    seen.top_k(INDEX_KEEP)
}
