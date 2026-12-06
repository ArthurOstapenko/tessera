//! Deterministic 1D chain load balancer for overlapping EP windows.

use crate::run::{group_of, part};
use crate::tensor::Error;
use tessera_graph::{Graph, Node, Op, Outer, Parts, Placement, Select};
use tessera_mem::Tensor;

/// The first table row a gather holds on rank `r`.
pub(crate) fn first_row(
    g: &Graph,
    n: &Node,
    parts: &Parts,
    r: usize,
    rows0: impl FnOnce(&Node) -> Result<usize, Error>,
) -> Result<usize, Error> {
    let Some(t) = n.args.first().map(|a| g.node(*a)) else {
        return Ok(0);
    };
    if !matches!(n.op, Op::Select(Select::Gather)) {
        return Ok(0);
    }
    match t.ty.placement {
        Placement::Split { axis: 0, groups } => Ok(part(parts, 0, groups, rows0(t)?, r)?.0),
        Placement::Overlap { extra } => Ok(overlap_part(parts, rows0(t)?, extra, r)?.0),
        Placement::Group {
            tp,
            outer: Outer::Split,
            ..
        } => {
            let (ep, _, ep_rank) = group_of(parts, tp, r)?;
            Ok(part(&Parts::even(ep), 0, 0, rows0(t)?, ep_rank)?.0)
        }
        _ => Ok(0),
    }
}

/// Rank `r`'s overlap slice `(first, count)`, or a mismatch error.
pub(crate) fn overlap_part(
    parts: &Parts,
    whole: usize,
    extra: u32,
    r: usize,
) -> Result<(usize, usize), Error> {
    parts
        .overlap_part(whole, extra, r)
        .ok_or_else(|| Error::Mismatch(format!("bad overlap {extra} for {whole}")))
}

/// Row ceiling for unique-expert decode weighting.
const DECODE_ROWS: usize = 72;

/// Masks `ids` so one rank owns each active expert.
pub(crate) fn balance(
    ids: &Tensor,
    experts: usize,
    extra: u32,
    parts: &Parts,
    rank: usize,
) -> Result<Tensor, Error> {
    let ranks = parts.ranks();
    let (_, count) = parts
        .overlap_part(experts, extra, rank)
        .ok_or_else(|| Error::Mismatch(format!("bad overlap {extra} for {experts}")))?;
    let span = experts - count;
    let first = |r: usize| r * span / (ranks - 1);
    let raw = ids.indices()?;
    let k = *ids.shape.last().unwrap_or(&1);
    let rows = raw.len() / k.max(1);
    let count_rows = rows > DECODE_ROWS;

    let mut weight = vec![0u32; experts];
    for &e in &raw {
        if e < experts {
            weight[e] = if count_rows { weight[e] + 1 } else { 1 };
        }
    }

    let mut fixed = vec![0u32; ranks];
    let mut ov = vec![0u32; ranks - 1];
    for r in 0..ranks {
        let lo = if r == 0 { 0 } else { first(r - 1) + count };
        let hi = if r + 1 == ranks {
            experts
        } else {
            first(r + 1)
        };
        fixed[r] = weight[lo..hi].iter().sum();
        if r + 1 < ranks {
            ov[r] = weight[first(r + 1)..first(r) + count].iter().sum();
        }
    }

    let mut lo = fixed.iter().copied().max().unwrap_or(0);
    let mut hi: u32 = fixed.iter().sum::<u32>() + ov.iter().sum::<u32>();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let mut carry = 0u32;
        let mut ok = true;
        for r in 0..ranks {
            let base = fixed[r] + carry;
            if base > mid {
                ok = false;
                break;
            }
            if r + 1 < ranks {
                let take = ov[r].min(mid - base);
                carry = ov[r] - take;
            }
        }
        if ok {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let cap = lo;

    let mut quota = vec![0u32; ranks - 1];
    let mut carry = 0u32;
    for r in 0..ranks - 1 {
        let room = cap.saturating_sub(fixed[r] + carry);
        let take = ov[r].min(room);
        quota[r] = take;
        carry = ov[r] - take;
    }

    let mut keep = vec![false; experts];
    let lo_fix = if rank == 0 {
        0
    } else {
        first(rank - 1) + count
    };
    let hi_fix = if rank + 1 == ranks {
        experts
    } else {
        first(rank + 1)
    };
    for slot in &mut keep[lo_fix..hi_fix] {
        *slot = true;
    }
    for (r, &q) in quota.iter().enumerate() {
        let mut used = 0u32;
        for e in first(r + 1)..first(r) + count {
            let w = weight[e];
            if w == 0 {
                continue;
            }
            let owner = if used + w / 2 < q {
                used += w;
                r
            } else {
                r + 1
            };
            if owner == rank {
                keep[e] = true;
            }
        }
    }

    let out: Vec<u32> = raw
        .iter()
        .map(|&e| {
            if e < experts && keep[e] {
                e as u32
            } else {
                u32::MAX
            }
        })
        .collect();
    Ok(Tensor::u32(ids.shape.clone(), out))
}
