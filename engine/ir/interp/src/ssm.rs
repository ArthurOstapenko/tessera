//! Selective state-space recurrence reference evaluators.

use crate::cpu_tree::{f32_cow, typed_float};
use crate::round::Acc;
use crate::tensor::Error;
use tessera_graph::Numerics;
use tessera_mem::Tensor;

/// Advances one head state `[StateDim, HeadDim]` by one step.
#[allow(clippy::too_many_arguments)]
fn ssm_head(
    acc: Acc,
    x_row: &[f32],
    b_row: &[f32],
    c_row: &[f32],
    decay: f32,
    dt: f32,
    head_st: &mut [f32],
    out: &mut [f32],
    col: &mut [f32],
) {
    let da = decay.exp();
    let (ns, hd) = (b_row.len(), x_row.len());
    for j in 0..hd {
        let dx = dt * x_row[j];
        for i in 0..ns {
            let next = da * head_st[i * hd + j] + dx * b_row[i];
            head_st[i * hd + j] = next;
            col[i] = next;
        }
        out[j] = acc.dot(col, c_row);
    }
}

/// Selective state-space recurrence over whole sequences.
pub(crate) fn ssm(n: &Numerics, args: [&Tensor; 5]) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [x, b, c, decay, dt] = args;
    let [seqs, ctx, heads, hd] = x.shape[..] else {
        return Err(Error::Mismatch("ssm wants rank 4".into()));
    };
    let (groups, ns) = (b.shape[2], b.shape[3]);
    let group = heads / groups;
    let (xs, bs, cs) = (f32_cow(x)?, f32_cow(b)?, f32_cow(c)?);
    let (decays, dts) = (f32_cow(decay)?, f32_cow(dt)?);
    let mut out = vec![0.0; seqs * ctx * heads * hd];
    let mut st = vec![0.0; ns * hd];
    let mut col = vec![0.0; ns];
    for s in 0..seqs {
        for h in 0..heads {
            st.fill(0.0);
            for t in 0..ctx {
                let row = (s * ctx + t) * heads + h;
                let at = ((s * ctx + t) * groups + h / group) * ns;
                ssm_head(
                    acc,
                    &xs[row * hd..(row + 1) * hd],
                    &bs[at..at + ns],
                    &cs[at..at + ns],
                    decays[row],
                    dts[row],
                    &mut st,
                    &mut out[row * hd..(row + 1) * hd],
                    &mut col,
                );
            }
        }
    }
    typed_float(vec![seqs, ctx, heads, hd], x.dtype(), out)
}

/// Ragged selective state-space recurrence updating `[Seqs, H, N, P]` state.
pub(crate) fn ssm_rows(
    n: &Numerics,
    args: [&Tensor; 7],
    seqs: usize,
    state: &mut [f32],
) -> Result<Tensor, Error> {
    let acc = Acc::new(n.accumulate)?;
    let [x, b, c, decay, dt, slots, positions] = args;
    let [rows, heads, hd] = x.shape[..] else {
        return Err(Error::Mismatch("ssm rows wants rank 3".into()));
    };
    let (groups, ns) = (b.shape[1], b.shape[2]);
    let group = heads / groups;
    let (xs, bs, cs) = (f32_cow(x)?, f32_cow(b)?, f32_cow(c)?);
    let (decays, dts) = (f32_cow(decay)?, f32_cow(dt)?);
    let (slots, positions) = (slots.indices()?, positions.indices()?);
    let mut out = vec![0.0; rows * heads * hd];
    let mut prev = vec![usize::MAX; seqs];
    let mut last = vec![0.0f32; seqs * heads * hd];
    let mut col = vec![0.0; ns];
    for r in 0..rows {
        let (s, pos) = (slots[r], positions[r]);
        if s >= seqs {
            return Err(Error::Mismatch(format!("slot {s} past {seqs}")));
        }
        let dst = &mut out[r * heads * hd..(r + 1) * heads * hd];
        if pos == prev[s] {
            dst.copy_from_slice(&last[s * heads * hd..(s + 1) * heads * hd]);
            continue;
        }
        let st = &mut state[s * heads * ns * hd..(s + 1) * heads * ns * hd];
        if pos == 0 {
            st.fill(0.0);
        }
        for h in 0..heads {
            let row = r * heads + h;
            let at = (r * groups + h / group) * ns;
            ssm_head(
                acc,
                &xs[row * hd..(row + 1) * hd],
                &bs[at..at + ns],
                &cs[at..at + ns],
                decays[row],
                dts[row],
                &mut st[h * ns * hd..(h + 1) * ns * hd],
                &mut dst[h * hd..(h + 1) * hd],
                &mut col,
            );
        }
        last[s * heads * hd..(s + 1) * heads * hd].copy_from_slice(dst);
        prev[s] = pos;
    }
    typed_float(vec![rows, heads, hd], x.dtype(), out)
}
