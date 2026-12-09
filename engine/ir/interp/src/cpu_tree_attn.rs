//! Exact reference implementations for tree-topology attention and masking.

use crate::round::Acc;
use crate::tensor::Error;
use tessera_graph::{Attend, Mask, Numerics};
use tessera_mem::Tensor;

/// True iff key `j` is visible to a tree node.
pub(crate) fn tree_key_visible(
    j: usize,
    from: usize,
    keys: usize,
    base: usize,
    anc_mask: u64,
) -> bool {
    if j < from || j >= keys {
        return false;
    }
    if j < base {
        return true;
    }
    let off = j - base;
    off < 64 && ((anc_mask >> off) & 1) != 0
}

/// Decodes `[base, mask_lo, mask_hi]` for row `r`.
pub(crate) fn tree_meta_row(meta: &[usize], r: usize) -> (usize, u64) {
    let base = meta[r * 3];
    let lo = (meta[r * 3 + 1] as u32) as u64;
    let hi = (meta[r * 3 + 2] as u32) as u64;
    (base, lo | (hi << 32))
}

/// Masks non-ancestor entries past `base` to `-inf`.
pub(crate) fn apply_tree_causal(
    out: &mut [f32],
    width: usize,
    meta: &[usize],
) -> Result<(), Error> {
    if width == 0 {
        return Ok(());
    }
    let rows = out.len() / width;
    if meta.len() != rows * 3 {
        let msg = format!("tree_meta has {} elements for {rows} rows", meta.len());
        return Err(Error::Mismatch(msg));
    }
    for (r, row) in out.chunks_mut(width).enumerate() {
        let (base, anc_mask) = tree_meta_row(meta, r);
        for (j, v) in row.iter_mut().enumerate() {
            if !tree_key_visible(j, 0, width, base, anc_mask) {
                *v = f32::NEG_INFINITY;
            }
        }
    }
    Ok(())
}

/// Dispatches `Op::Attend { tree: true }` from raw operand slice.
pub(crate) fn eval_attend(num: &Numerics, a: &Attend, args: &[&Tensor]) -> Result<Tensor, Error> {
    let keys = a.ids_arg().map(|i| args[i]);
    let sinks = a.sinks_arg().map(|i| args[i]);
    let meta = args[a.tree_meta_arg().expect("tree checked")];
    attend_tree_rows(
        num,
        a,
        [args[0], args[1], args[2]],
        [args[3], args[4]],
        keys,
        sinks,
        meta,
    )
}

/// Ragged tree attention over kept KV caches.
pub(crate) fn attend_tree_rows(
    n: &Numerics,
    a: &Attend,
    [q, k, v]: [&Tensor; 3],
    [slots, positions]: [&Tensor; 2],
    picked: Option<&Tensor>,
    sinks: Option<&Tensor>,
    tree_meta: &Tensor,
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [rows, heads, d] = q.shape[..] else {
        return Err(Error::Mismatch(
            "tree attention wants rank 3 queries".into(),
        ));
    };
    let (keys, kv_heads, dv) = (k.shape[1], k.shape[2], v.shape[3]);
    if kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
        return Err(Error::Mismatch(format!(
            "heads {heads} not divisible by kv_heads {kv_heads}"
        )));
    }
    let group = heads / kv_heads;
    let qs = q.floats()?;
    let (ks, vs) = (k.floats()?, v.floats()?);
    let (slots, positions) = (slots.indices()?, positions.indices()?);
    let meta = tree_meta.indices()?;
    if meta.len() != rows * 3 {
        return Err(Error::Mismatch(format!(
            "tree_meta len {} != {}",
            meta.len(),
            rows * 3
        )));
    }
    let lists = picked.map(Tensor::indices).transpose()?;
    let sink_vals = sinks.map(Tensor::floats).transpose()?;
    let per_token_sink = sinks.is_some_and(|s| s.shape.len() > 1);
    let mut out = vec![0.0f32; rows * heads * dv];
    let mut p = Vec::with_capacity(keys + 1);
    let mut visible = Vec::with_capacity(keys);

    for r in 0..rows {
        let (s, at) = (slots[r], positions[r]);
        if at >= keys {
            let msg = format!("row {r} at position {at} is past {keys} keys");
            return Err(Error::Mismatch(msg));
        }
        let from = match a.mask {
            Mask::Back(back) => at.saturating_sub(back as usize),
            _ => 0,
        };
        let (base, anc_mask) = tree_meta_row(&meta, r);
        visible.clear();
        match &lists {
            Some(ids) => {
                let width = ids.len() / rows.max(1);
                for &j in &ids[r * width..][..width] {
                    if tree_key_visible(j, from, keys, base, anc_mask) {
                        visible.push(j);
                    }
                }
            }
            None => {
                let hi = keys.min(base.saturating_add(64));
                for j in from..hi {
                    if tree_key_visible(j, from, keys, base, anc_mask) {
                        visible.push(j);
                    }
                }
            }
        }
        for h in 0..heads {
            let row = r * heads + h;
            let qrow = &qs[row * d..(row + 1) * d];
            p.clear();
            for &j in &visible {
                let ki = (s * keys + j) * kv_heads + h / group;
                p.push(acc.dot(qrow, &ks[ki * d..(ki + 1) * d]) * a.scale);
            }
            if let Some(sv) = sink_vals {
                p.push(sv[if per_token_sink { row } else { h }]);
            }
            softmax_in_place(acc, &mut p);
            let dst = &mut out[row * dv..(row + 1) * dv];
            for (&j, &pj) in visible.iter().zip(&p) {
                let vi = (s * keys + j) * kv_heads + h / group;
                for (oi, &val) in dst.iter_mut().zip(&vs[vi * dv..(vi + 1) * dv]) {
                    *oi = acc.add(*oi, pj * val);
                }
            }
        }
    }
    Ok(Tensor::f32(vec![rows, heads, dv], out))
}

fn softmax_in_place(acc: Acc, p: &mut [f32]) {
    if p.is_empty() {
        return;
    }
    let top = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if top == f32::NEG_INFINITY {
        p.fill(0.0);
        return;
    }
    for v in p.iter_mut() {
        *v = if *v == top { 1.0 } else { (*v - top).exp() };
    }
    let sum = acc.sum(p.iter().copied());
    if sum > 0.0 {
        for v in p.iter_mut() {
            *v /= sum;
        }
    }
}

/// Compacts kept rows in place with snapshot semantics.
pub(crate) fn compact_kept(
    old: &Tensor,
    written_old: &[bool],
    [slots, src_pos, dst_pos]: [&Tensor; 3],
    seqs: usize,
) -> Result<(Tensor, Vec<bool>), Error> {
    let (slots_i, src_i, dst_i) = (slots.indices()?, src_pos.indices()?, dst_pos.indices()?);
    let dtype = old.dtype();
    let len = old.shape[1];
    if old.shape[0] != seqs {
        return Err(Error::Mismatch(format!(
            "kept slots {} != {seqs}",
            old.shape[0]
        )));
    }
    let width: usize = old.shape[2..].iter().product();
    let row_bytes = width * dtype.bytes();
    let rows = slots_i.len();
    let old_bytes = old.bytes();
    let mut saved = vec![0u8; rows * row_bytes];
    for r in 0..rows {
        let (s, sp, dp) = (slots_i[r], src_i[r], dst_i[r]);
        if s == u32::MAX as usize {
            continue;
        }
        if s >= seqs || sp >= len || dp >= len {
            return Err(Error::Mismatch(format!("compact row {r} out of bounds")));
        }
        let src = &old_bytes[(s * len + sp) * row_bytes..][..row_bytes];
        saved[r * row_bytes..][..row_bytes].copy_from_slice(src);
    }
    let mut all = old_bytes.to_vec();
    let mut written = written_old.to_vec();
    for r in 0..rows {
        let (s, dp) = (slots_i[r], dst_i[r]);
        if s == u32::MAX as usize {
            continue;
        }
        all[(s * len + dp) * row_bytes..][..row_bytes]
            .copy_from_slice(&saved[r * row_bytes..][..row_bytes]);
        written[s * len + dp] = true;
    }
    Ok((Tensor::from_bytes(old.shape.clone(), dtype, &all), written))
}

/// Updates kept slot `i` in place with snapshot compaction.
pub(crate) fn compact_slot(
    kept: &mut [Option<Tensor>],
    written: &mut [Vec<bool>],
    i: usize,
    args: [&Tensor; 3],
    seqs: usize,
) -> Result<Tensor, Error> {
    let Some(old) = kept.get(i).and_then(Option::as_ref) else {
        return Err(Error::Mismatch(format!("kept {i} compacted before append")));
    };
    let (next, w) = compact_kept(old, &written[i], args, seqs)?;
    kept[i] = Some(next);
    written[i] = w;
    Ok(args[2].clone())
}
