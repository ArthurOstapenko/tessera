//! Multi-stream adaptive draft chaining and pruning over `SpecLen`.

use super::{CostModel, SpecLen};
use crate::row_bucket;

/// Pads `v` to `filled` by repeating its last item.
pub fn pad_tail<T: Copy>(v: &mut Vec<T>, filled: usize) {
    if let Some(&last) = v.last() {
        v.resize(filled, last);
    }
}

/// Extracts `width` floats at `col_off` from each strided row.
pub fn take_cols(
    src: &[f32],
    rows: usize,
    stride: usize,
    col_off: usize,
    width: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * width);
    for r in 0..rows {
        let lo = r * stride + col_off;
        out.extend_from_slice(&src[lo..lo + width]);
    }
    out
}

/// Top-1 softmax log-probability over `k` descending logits for `row`.
pub fn row_lp(vals: &[f32], row: usize, k: usize) -> f32 {
    let slice = &vals[row * k..(row + 1) * k];
    let best = slice[0];
    if !best.is_finite() {
        return f32::NAN;
    }
    let mut sum = 0.0f32;
    for &v in slice {
        sum += (v - best).exp();
    }
    if sum > 0.0 { -sum.ln() } else { f32::NAN }
}

/// Effective verify rows across decode and tiled kernels.
fn verify_tile_rows(rows: usize) -> usize {
    let bucket = row_bucket(rows);
    if bucket <= 8 {
        bucket
    } else {
        bucket.next_power_of_two()
    }
}

/// Best `(keep_m, rate)` for sorted survival candidates.
fn pick_batch_prefix(
    cands: &[(f64, usize, usize)],
    n: usize,
    drafted: usize,
    cost: CostModel,
    stateful: bool,
) -> (usize, f64) {
    let commit_ms = if stateful { 3.0 * n as f64 } else { 0.0 };
    let base_draft_ms = cost.draft_ms(drafted);
    let mut best_m = 0usize;
    let mut best_rate = (n as f64) / (cost.verify_ms(verify_tile_rows(n)) + base_draft_ms);
    let mut sum_e = n as f64;
    for (idx, &(s_val, _, _)) in cands.iter().enumerate() {
        sum_e += s_val;
        let m = idx + 1;
        let step_ms = cost.verify_ms(verify_tile_rows(n + m)) + commit_ms + base_draft_ms;
        let rate = sum_e / step_ms;
        if rate > best_rate * (1.0 + 1e-9) {
            best_rate = rate;
            best_m = m;
        }
    }
    (best_m, best_rate)
}

/// Sorted `(survival, stream, depth)` candidates for `specs` and `lps`.
fn batch_cands(
    specs: &[SpecLen],
    lps: &[Vec<f32>],
    depth: usize,
    extra: bool,
) -> Vec<(f64, usize, usize)> {
    let n = specs.len();
    let mut cands = Vec::with_capacity(n * (depth + usize::from(extra)));
    for i in 0..n {
        let mut s_prod = 1.0f64;
        for j in 1..=depth {
            s_prod *= specs[i].cond(j, lps[i].get(j - 1).copied());
            cands.push((s_prod, i, j));
        }
        if extra {
            s_prod *= specs[i].cond(depth + 1, None);
            cands.push((s_prod, i, depth + 1));
        }
    }
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    cands
}

/// Whether another batched MTP step beats its marginal cost.
pub fn batch_should_chain(
    specs: &[SpecLen],
    lps: &[Vec<f32>],
    step: usize,
    stateful: bool,
) -> bool {
    let n = specs.len();
    if n == 1 {
        let slice = (!lps[0].is_empty()).then_some(lps[0].as_slice());
        return specs[0].more(slice, step);
    }
    let cost = specs[0].cost;
    let cur = batch_cands(specs, lps, step, false);
    let (_, cur_rate) = pick_batch_prefix(&cur, n, step, cost, stateful);
    let next = batch_cands(specs, lps, step, true);
    let (_, next_rate) = pick_batch_prefix(&next, n, step + 1, cost, stateful);
    next_rate > cur_rate * (1.0 + 1e-9)
}

/// Prunes per-stream drafts to maximize aggregate tokens per millisecond.
pub fn prune_batch_drafts(
    out: &mut [Vec<u32>],
    lps: &mut [Vec<f32>],
    specs: &[SpecLen],
    stateful: bool,
) {
    let n = out.len();
    if n == 0 || out[0].is_empty() {
        return;
    }
    if n == 1 {
        let drafted = out[0].len();
        let lp_slice = (!lps[0].is_empty()).then_some(lps[0].as_slice());
        let keep = specs[0].choose(lp_slice, drafted, drafted);
        out[0].truncate(keep);
        lps[0].truncate(keep);
        return;
    }
    let drafted = out[0].len();
    let cands = batch_cands(specs, lps, drafted, false);
    let (best_m, _) = pick_batch_prefix(&cands, n, drafted, specs[0].cost, stateful);
    let mut keep_k = vec![0usize; n];
    for &(_, i, j) in &cands[..best_m] {
        keep_k[i] = keep_k[i].max(j);
    }
    for i in 0..n {
        out[i].truncate(keep_k[i]);
        lps[i].truncate(keep_k[i]);
    }
}
