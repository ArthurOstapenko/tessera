//! Reference Qwen Sparse Attention block indexer.

use crate::cpu::{angle, mrope_angle};
use crate::tensor::Error;
use std::cmp::Ordering;
use tessera_graph::Qsa;
use tessera_mem::Tensor;

/// Builds normalized and rotated block keys `[seqs, blocks, dim]`.
fn block_keys(
    op: &Qsa,
    k: &[f32],
    kn: &[f32],
    mrope: Option<(&[usize], usize)>,
    [seqs, keys, dim]: [usize; 3],
) -> Vec<f32> {
    let r = op.compress as usize;
    let blocks = keys / r;
    let rotary = op.rotary as usize;
    let half = rotary / 2;
    let inv_r = 1.0 / r as f32;
    let mut out = vec![0.0f32; seqs * blocks * dim];
    for s in 0..seqs {
        for b in 0..blocks {
            let dst = &mut out[(s * blocks + b) * dim..][..dim];
            for o in 0..r {
                let src = &k[(s * keys + b * r + o) * dim..][..dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
            }
            let mut sq = 0.0f32;
            for v in dst.iter_mut() {
                *v *= inv_r;
                sq += *v * *v;
            }
            let inv = 1.0 / (sq / dim as f32 + op.eps).sqrt();
            for d in 0..dim {
                dst[d] *= inv * (1.0 + kn[d]);
            }
            let pos = b * r;
            for j in 0..half {
                let ang = match (op.mrope, mrope) {
                    (Some(mr), Some((coords, axes))) => {
                        let at = (s * keys + pos) * axes;
                        mrope_angle(
                            &coords[at..at + axes],
                            j,
                            rotary,
                            op.theta,
                            mr.sections,
                            mr.interleaved,
                        )
                    }
                    _ => angle(pos, j, rotary, op.theta),
                };
                let (sin, cos) = ang.sin_cos();
                let (a, c) = (dst[j], dst[j + half]);
                dst[j] = a * cos - c * sin;
                dst[j + half] = a * sin + c * cos;
            }
        }
    }
    out
}

/// Descending score order, NaN last, ties to lower index.
fn cmp_score(a: &(usize, f32), b: &(usize, f32)) -> Ordering {
    match (a.1.is_nan(), b.1.is_nan()) {
        (true, true) => a.0.cmp(&b.0),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)),
    }
}

/// Picks token indices for each query row.
fn pick_rows(
    op: &Qsa,
    q: &[f32],
    k: &[f32],
    kn: &[f32],
    mrope: Option<&Tensor>,
    [seqs, keys, heads, dim]: [usize; 4],
    rows: &[(usize, usize)],
) -> Result<Vec<u32>, Error> {
    if op.mrope.is_some() != mrope.is_some() {
        return Err(Error::Mismatch("qsa mrope flag and operand differ".into()));
    }
    let mr_owned = match mrope {
        Some(m) => {
            let [ms, mk, axes] = m.shape[..] else {
                return Err(Error::Mismatch("qsa mrope wants rank 3".into()));
            };
            if ms != seqs || mk != keys {
                return Err(Error::Mismatch(
                    "qsa mrope shape does not match keys".into(),
                ));
            }
            Some((m.indices()?, axes))
        }
        None => None,
    };
    let r = op.compress as usize;
    let block_topk = (op.budget / op.compress) as usize;
    let picks = op.picks() as usize;
    let blocks = keys / r;
    let mr_ref = mr_owned.as_ref().map(|(v, a)| (v.as_slice(), *a));
    let bk = if blocks > block_topk {
        block_keys(op, k, kn, mr_ref, [seqs, keys, dim])
    } else {
        Vec::new()
    };
    let mut out = vec![u32::MAX; rows.len() * picks];
    let mut scored = Vec::with_capacity(blocks);
    for (row, &(slot, pos)) in rows.iter().enumerate() {
        if slot >= seqs || pos >= keys {
            let msg = format!("qsa row {row} at slot {slot}, pos {pos} outside ({seqs}, {keys})");
            return Err(Error::Mismatch(msg));
        }
        let dst = &mut out[row * picks..][..picks];
        let complete = (pos + 1) / r;
        if complete <= block_topk {
            for (t, cell) in dst[..=pos].iter_mut().enumerate() {
                *cell = t as u32;
            }
            continue;
        }
        scored.clear();
        for b in 0..complete {
            let kb = &bk[(slot * blocks + b) * dim..][..dim];
            let mut sum = 0.0f32;
            for h in 0..heads {
                let qh = &q[(row * heads + h) * dim..][..dim];
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += qh[d] * kb[d];
                }
                if dot > 0.0 {
                    sum += dot;
                }
            }
            scored.push((b, sum));
        }
        scored.sort_by(cmp_score);
        for (i, &(b, _)) in scored[..block_topk].iter().enumerate() {
            for o in 0..r {
                dst[i * r + o] = (b * r + o) as u32;
            }
        }
        let tail_start = complete * r;
        let tail_len = (pos + 1) % r;
        for o in 0..tail_len {
            dst[block_topk * r + o] = (tail_start + o) as u32;
        }
    }
    Ok(out)
}

/// Whole-sequence QSA indexer over `[Seqs, Context, Heads, Dim]`.
pub(crate) fn qsa(
    op: &Qsa,
    [q, k, kn]: [&Tensor; 3],
    mrope: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let [seqs, ctx, heads, dim] = q.shape[..] else {
        return Err(Error::Mismatch("qsa wants rank 4 queries".into()));
    };
    let mut rows = Vec::with_capacity(seqs * ctx);
    for s in 0..seqs {
        for t in 0..ctx {
            rows.push((s, t));
        }
    }
    let ids = pick_rows(
        op,
        q.floats()?,
        k.floats()?,
        kn.floats()?,
        mrope,
        [seqs, ctx, heads, dim],
        &rows,
    )?;
    Ok(Tensor::u32(vec![seqs, ctx, op.picks() as usize], ids))
}

/// Ragged QSA indexer over `[Rows, Heads, Dim]` queries.
pub(crate) fn qsa_rows(
    op: &Qsa,
    [q, k, kn]: [&Tensor; 3],
    [slots, positions]: [&Tensor; 2],
    mrope: Option<&Tensor>,
) -> Result<Tensor, Error> {
    let [n_rows, heads, dim] = q.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 queries".into()));
    };
    let [seqs, keys, _] = k.shape[..] else {
        return Err(Error::Mismatch("ragged qsa wants rank 3 keys".into()));
    };
    let (sl, po) = (slots.indices()?, positions.indices()?);
    let mut rows = Vec::with_capacity(n_rows);
    for r in 0..n_rows {
        rows.push((sl[r], po[r]));
    }
    let ids = pick_rows(
        op,
        q.floats()?,
        k.floats()?,
        kn.floats()?,
        mrope,
        [seqs, keys, heads, dim],
        &rows,
    )?;
    Ok(Tensor::u32(vec![n_rows, op.picks() as usize], ids))
}
