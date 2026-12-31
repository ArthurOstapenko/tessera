//! Persisting-L2 2D slab geometry and launch builders.

use crate::grouped_mx4::{GroupedMx4, Mx4Tune, gemm_n_tile, gemm_threads};
use crate::grouped_mx4_prep::{
    BK, BM_LARGE, BM_SMALL, BN_GU96, BN_WIDE, DMR_MAX_M, PickSite, THREADS, TILE,
    use_dmix_bn256_raw,
};
use crate::grouped_mx4_w4a4::{w4a4_dm_on, w4a4_is_mloop};
use tessera_lower::{Arg, L2Policy, Launch, Load, Shape, Slot, Step};

const DMIX_GN_AUTO: u32 = 5;
pub(crate) const THREADS_TMA: usize = 416;
pub(crate) const SMEM_GU_TMA: usize = 93_184;

fn dmix_gn_eff(
    req: Option<usize>,
    site: &PickSite,
    sm121: bool,
    res: u8,
    x_rows: u64,
    max_rpe: usize,
) -> u32 {
    if let Some(v) = req {
        return v as u32;
    }
    if sm121 && matches!(res, 2 | 3) && x_rows <= 4096 {
        1
    } else if site.planar
        && res == 2
        && max_rpe != 0
        && site.rows <= site.count().saturating_mul(max_rpe)
    {
        DMIX_GN_AUTO
    } else {
        0
    }
}

fn dmix_evict_eff(req: Option<usize>, _planar: bool, sm121: bool, res: u8, x_rows: u64) -> u32 {
    if let Some(v) = req {
        return v as u32;
    }
    if !sm121 {
        0
    } else if matches!(res, 2 | 3) {
        u32::from(x_rows >= 6144)
    } else {
        1 + u32::from(x_rows <= 1024)
    }
}

/// Whether a planar gate+up site uses 3D TMA.
pub(crate) fn gu_tma_ok(
    tune: &Mx4Tune,
    site: &PickSite,
    x_rows: usize,
    is_swiglu: bool,
    tile_m: usize,
    x_mode: u8,
) -> bool {
    tune.gu_tma() != 0
        && site.planar
        && is_swiglu
        && tile_m == TILE
        && x_mode != 1
        && x_rows > 0
        && site.count() > 0
        && site.n() > 0
        && site.k() > 0
        && site.n().is_multiple_of(BN_GU96)
        && site.k().is_multiple_of(512)
        && x_rows >= tune.gu_tma_rows()
        && site.rows >= site.count().saturating_mul(tune.gu_tma_rpe())
}

impl GroupedMx4 {
    /// Applies down-mix and persisting-L2 2D `(M_chunk, N_slab)` settings to `self`.
    pub(crate) fn apply_dmix(
        &mut self,
        tune: &Mx4Tune,
        site: &PickSite,
        sm121: bool,
        (dmix_res, dm_bm64, dmix_stripe, dmw): (u8, bool, usize, u8),
        (x_rows, target_rows, dmix_topk, g_bf16, bias_mode): (usize, u64, usize, bool, u8),
    ) {
        let (slab, chunk_m, l2, gn, evict) = slab_plan(
            tune,
            site,
            sm121,
            dmix_res,
            dmix_topk,
            (x_rows, target_rows, self.out_form.name() == "f32"),
        );
        self.dmix_bn256 = self.x_mode != 2
            && dmix_res == 0
            && dmw == 0
            && dmix_topk > 0
            && use_dmix_bn256_raw(tune.dmix_bn256(), site.n(), self.tile_m);
        self.dmix_res = dmix_res;
        self.dmr_bm64 = matches!(dmix_res, 2 | 3) && dm_bm64;
        self.dmix_stripe = dmix_stripe;
        self.dmix_slab = slab;
        self.dmix_chunk_m = chunk_m;
        self.dmix_l2 = l2;
        self.dmix_gn = gn;
        self.dmix_evict = evict;
        self.dmw = dmw;
        self.g_bf16 = g_bf16;
        self.bias_mode = bias_mode;
        self.dmix_topk = dmix_topk;
    }
}

fn dmr_bn(dmix_res: u8) -> usize {
    if dmix_res == 3 { TILE } else { BN_WIDE }
}

/// Resolves persisting-L2 `(slab_cols, chunk_m, persist_bytes)` for down_proj.
pub(crate) fn pick_slab_2d(
    (dmix_res, out_f32): (u8, bool),
    (dmix_topk, out_rows): (usize, usize),
    [count, n, k]: [usize; 3],
    (l2_mib, slab_req, chunk_m_req): (usize, usize, usize),
) -> (usize, usize, usize) {
    let bn = dmr_bn(dmix_res);
    if dmix_topk == 0 || !matches!(dmix_res, 2 | 3) || out_rows == 0 || !n.is_multiple_of(bn) {
        return (0, 0, 0);
    }
    let (elem_b, budget) = (if out_f32 { 4 } else { 2 }, l2_mib.saturating_mul(1 << 20));
    if budget == 0 && slab_req == 0 && chunk_m_req == 0 {
        return (0, 0, 0);
    }
    if slab_req > 0 || chunk_m_req > 0 {
        let cm = if chunk_m_req > 0 {
            chunk_m_req.min(out_rows)
        } else {
            out_rows
        };
        let Some(row_b) = cm.checked_mul(elem_b) else {
            return (0, 0, 0);
        };
        let sn = if slab_req > 0 {
            ((slab_req / bn) * bn).min(n)
        } else if budget > 0 {
            ((budget / row_b) / bn * bn).min(n)
        } else {
            n
        };
        if sn == 0 || (sn == n && cm == out_rows) {
            return (0, 0, 0);
        }
        return (
            sn,
            cm,
            if budget > 0 {
                row_b.saturating_mul(sn).min(budget)
            } else {
                0
            },
        );
    }
    if (out_rows as u128) * (n as u128) * (elem_b as u128) <= budget as u128 {
        return (0, 0, 0);
    }
    let max_slab = budget.saturating_add(budget / 2);
    let max_rows_1bn = max_slab / (bn * elem_b);
    if max_rows_1bn == 0 {
        return (0, 0, 0);
    }
    let total_tiles = n / bn;
    let s_m_min = out_rows.div_ceil(max_rows_1bn);
    let fit_rows = (budget / (bn * elem_b)).max(1);
    let s_m_max = out_rows.div_ceil(fit_rows).saturating_add(2).min(out_rows);
    let picks = (out_rows as u128) * (dmix_topk as u128);
    let active_all = (count as u128).min(picks).max(1);
    let min_bm = picks.div_ceil(active_all).div_ceil(TILE as u128);
    let x_1pass = picks.saturating_mul(k as u128).saturating_mul(33) / 32;
    let mut best = (u128::MAX, usize::MAX, usize::MAX, 0usize, 0usize);
    for s_m in s_m_min..=s_m_max {
        let cm = out_rows.div_ceil(s_m);
        let max_gn = (max_slab / cm.saturating_mul(bn).saturating_mul(elem_b)).min(total_tiles);
        if max_gn == 0 {
            continue;
        }
        let active_c = (count as u128)
            .min((cm as u128).saturating_mul(dmix_topk as u128))
            .max(1);
        let w_1 = active_c
            .saturating_mul(n as u128)
            .saturating_mul(k as u128)
            .saturating_mul(17)
            / 32;
        let rpe_c = ((cm as u128) * (dmix_topk as u128)).div_ceil(active_c);
        let bm_passes = (s_m as u128).saturating_mul(rpe_c.div_ceil(TILE as u128));
        let w_bytes = (s_m as u128)
            .saturating_mul(w_1)
            .saturating_add(bm_passes.saturating_sub(min_bm).saturating_mul(w_1) / 4);
        for gn in 1..=max_gn {
            let sn = gn * bn;
            if sn >= n && s_m == 1 {
                continue;
            }
            let n_slabs = n.div_ceil(sn);
            let slab_b = (cm as u128)
                .saturating_mul(sn as u128)
                .saturating_mul(elem_b as u128);
            let unpin = slab_b.saturating_sub(budget as u128);
            let x_bytes =
                x_1pass.saturating_mul(7 * n_slabs as u128 + 3 * total_tiles as u128) / 10;
            let slabs = s_m.saturating_mul(n_slabs);
            let spill = (slabs as u128)
                .saturating_mul(unpin)
                .saturating_mul(dmix_topk.max(2) as u128);
            let cost = w_bytes.saturating_add(x_bytes).saturating_add(spill);
            if (cost, s_m, slabs) < (best.0, best.1, best.2) {
                best = (cost, s_m, slabs, sn, cm);
            }
        }
    }
    if best.3 == 0 {
        return (0, 0, 0);
    }
    (
        best.3,
        best.4,
        best.4
            .saturating_mul(best.3)
            .saturating_mul(elem_b)
            .min(budget),
    )
}

/// Resolves `(slab_n, chunk_m, persist_bytes, gn, evict)` for a down_proj site.
pub(crate) fn slab_plan(
    tune: &Mx4Tune,
    site: &PickSite,
    sm121: bool,
    dmix_res: u8,
    dmix_topk: usize,
    (x_rows, target_rows, out_f32): (usize, u64, bool),
) -> (usize, usize, usize, u32, u32) {
    let (slab_n, chunk_m, l2) = pick_slab_2d(
        (dmix_res, out_f32),
        (dmix_topk, x_rows),
        [site.count(), site.n(), site.k()],
        (tune.dmix_l2_mib(), tune.dmix_slab_n(), tune.dmix_chunk_m()),
    );
    let base_gn = dmix_gn_eff(
        tune.dmix_gn(),
        site,
        sm121,
        dmix_res,
        target_rows,
        tune.dmix_gn_max_rpe(),
    );
    let base_ev = dmix_evict_eff(tune.dmix_evict(), site.planar, sm121, dmix_res, target_rows);
    let bn = dmr_bn(dmix_res);
    let gn = if slab_n > 0 && tune.dmix_gn().is_none() {
        (slab_n / bn).max(1) as u32
    } else {
        base_gn
    };
    let ev = if slab_n > 0 && tune.dmix_evict().is_none() {
        if gn > 1 { 1 } else { 2 }
    } else {
        base_ev
    };
    (slab_n, chunk_m, l2, gn, ev)
}

/// Scratch size in `f32` elements for one `[chunk_m, slab_n]` slab.
pub(crate) fn slab_scratch(chunk_m: usize, slab_n: usize, out_f32: bool) -> usize {
    if slab_n == 0 || chunk_m == 0 {
        return 0;
    }
    let elem_b = if out_f32 { 4 } else { 2 };
    chunk_m
        .saturating_mul(slab_n)
        .saturating_mul(elem_b)
        .div_ceil(4)
}

/// Per-launch L2 policy window for slabbed down_proj.
pub(crate) fn slab_window(
    k: &GroupedMx4,
    step: &Step,
    launch: usize,
) -> Option<(Slot, usize, L2Policy)> {
    if k.dmix_slab == 0 || k.dmix_l2 == 0 {
        return None;
    }
    let &slot = step.also.first()?;
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let cm = if k.dmix_chunk_m > 0 {
        k.dmix_chunk_m
    } else {
        out_rows
    };
    let last = 2 * out_rows.div_ceil(cm) * k.n.div_ceil(k.dmix_slab);
    let pol = if launch == last {
        L2Policy::Streaming
    } else {
        L2Policy::Persist
    };
    Some((slot, k.dmix_l2, pol))
}

fn push_dmr_tail(args: &mut Vec<Arg>, tok_lo: usize, tok_hi: usize, out_rows: usize) {
    args.extend([Arg::count(tok_lo), Arg::count(tok_hi), Arg::count(out_rows)]);
}

/// Builds zero, GEMM, and flush launches for 2D down_proj.
fn slab_launches(
    k: &GroupedMx4,
    step: &Step,
    in_place: bool,
    (n_tile, y_tiles, th): (usize, usize, usize),
    (xs_off, off_start, meta_off): (usize, usize, usize),
) -> Vec<Launch> {
    let off = usize::from(in_place);
    let out_f32 = k.out_form.name() == "f32";
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let chunk_m = if k.dmix_chunk_m > 0 {
        k.dmix_chunk_m.min(out_rows)
    } else {
        out_rows
    };
    let (slab, out) = (step.out_at(1), step.out());
    let v4_sh = if out_f32 { 2 } else { 3 };
    let bias_arg = if in_place {
        out.clone()
    } else if k.bias_mode > 0 {
        step.read(off + 5)
    } else {
        step.read(off + 2)
    };
    let flush_bmode = if in_place {
        if out_f32 { 1 } else { 2 }
    } else {
        k.bias_mode as usize
    };
    let make = |xq: Arg, dst: Arg, dims: [usize; 5], b: Arg, bm: usize, m_span: [usize; 2]| {
        let mut a = vec![
            xq,
            Arg::at(step.reads[off], xs_off),
            step.read(off + 1),
            step.read(off + 2),
            Arg::at(step.reads[off + 3], off_start),
            step.read(off + 4),
            Arg::at(step.reads[off + 3], meta_off),
            dst,
            Arg::count(dims[0]),
            Arg::count(dims[1]),
            Arg::count(dims[2]),
            Arg::count(dims[3]),
            Arg::count(dims[4]),
            Arg::count(usize::from(k.g_bf16)),
            Arg::count(k.dmix_topk),
            b,
            Arg::count(bm),
        ];
        push_dmr_tail(&mut a, m_span[0], m_span[1], out_rows);
        a
    };
    let num_m = out_rows.div_ceil(chunk_m);
    let num_n = k.n.div_ceil(k.dmix_slab);
    let mut out_launches = Vec::with_capacity(1 + 2 * num_m * num_n);
    let init_v4 = (chunk_m * k.dmix_slab) >> v4_sh;
    out_launches.push(Launch {
        args: make(
            step.read(off),
            slab.clone(),
            [k.dmix_slab, chunk_m, k.stride, k.offset, 0],
            step.read(off + 2),
            0,
            [0, 0],
        ),
        shape: Shape::grid((init_v4.div_ceil(th), 1), th),
    });
    for mc in 0..num_m {
        let tok_lo = mc * chunk_m;
        let cur_m = (out_rows - tok_lo).min(chunk_m);
        let tok_hi = tok_lo + cur_m;
        for s in 0..num_n {
            let n_off = s * k.dmix_slab;
            let cur_n = (k.n - n_off).min(k.dmix_slab);
            let last = (mc + 1 == num_m) && (s + 1 == num_n);
            out_launches.push(Launch {
                args: make(
                    step.read(off),
                    slab.clone(),
                    [cur_n, k.k, k.stride, k.offset + n_off, k.repeat],
                    step.read(off + 2),
                    0,
                    [tok_lo, tok_hi],
                ),
                shape: Shape::grid((cur_n.div_ceil(n_tile), y_tiles), th),
            });
            let flush_v4 = if last {
                init_v4
            } else {
                (cur_m * cur_n) >> v4_sh
            };
            out_launches.push(Launch {
                args: make(
                    slab.clone(),
                    out.clone(),
                    [cur_n, cur_m, k.n, n_off, if last { 3 } else { 2 }],
                    bias_arg.clone(),
                    flush_bmode,
                    [tok_lo, init_v4],
                ),
                shape: Shape::grid((flush_v4.div_ceil(th), 1), th),
            });
        }
    }
    out_launches
}

/// Cost-model load estimate for `GroupedMx4`.
pub(crate) fn mx4_load(k: &GroupedMx4) -> Option<Load> {
    let n_tile = gemm_n_tile(k);
    let active = k.count.min(k.rows);
    let rpe = k.rows.div_ceil(active.max(1));
    let (eff_m, est_tiles, w_passes) = match k.dmix_res {
        1 => (32, active, 1),
        2 | 3 => (
            if k.dmr_bm64 { BM_SMALL } else { TILE },
            k.rows.div_ceil(DMR_MAX_M).max(active),
            rpe.div_ceil(DMR_MAX_M),
        ),
        _ if w4a4_is_mloop(k.w4a4) => (
            k.tile_m,
            k.rows.div_ceil(DMR_MAX_M).max(active),
            rpe.div_ceil(DMR_MAX_M),
        ),
        _ => {
            let em = if k.w4a4 == 0 && (k.dmix_bn256 || k.dmix_res == 4) {
                BM_SMALL
            } else {
                k.tile_m
            };
            (em, k.rows.div_ceil(em).max(active), rpe.div_ceil(em))
        }
    };
    let groups = k.n.div_ceil(n_tile) * est_tiles;
    let w_factor = if k.fused { 2 } else { 1 };
    let w_row = (k.k / 32) * 17;
    let in_rows = k.rows / k.repeat;
    let x_row = if k.w4a4 != 0 && !k.r2w { k.k / 2 } else { k.k } + k.k / BK;
    let reads = vec![
        (w_factor * w_passes * active * k.n * w_row) as f64,
        (in_rows * x_row) as f64,
    ];
    let x_loads = if k.gu_q && k.tile_m == BM_LARGE {
        0.75
    } else {
        (eff_m / BM_SMALL) as f64 * 0.5
    };
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let written = if k.gu_q {
        (k.rows * (if w4a4_dm_on(k.w4a4) { k.n / 2 } else { k.n } + k.n / BK)) as f64
    } else {
        k.out_form.bytes(out_rows * k.n) as f64
    };
    let th = gemm_threads(k);
    let mut load = Load {
        threads: groups * th,
        group: th,
        trips: (k.k / BK) as f64,
        reads,
        written,
        flight: 1024.0,
        ..Load::default()
    };
    load.trip.loads = x_loads + 0.5;
    load.trip.width = 16.0;
    load.trip.fresh = 1.0;
    Some(load)
}

/// Builds all kernel launches for `GroupedMx4` and `GroupedMx4Ip`.
pub(crate) fn mx4_launches(k: &GroupedMx4, step: &Step, in_place: bool) -> Vec<Launch> {
    let n_tile = gemm_n_tile(k);
    let need_cap = w4a4_is_mloop(k.w4a4) || (matches!(k.dmix_res, 2 | 3) && k.rows > k.tile_m);
    let y_tiles = if k.dmix_res == 1 {
        k.count
    } else if need_cap {
        k.count + k.rows.div_ceil(DMR_MAX_M)
    } else if k.w4a4 == 0 && (k.dmix_bn256 || k.dmix_res == 4) && k.tile_m == TILE {
        k.max_tiles * 2
    } else {
        k.max_tiles
    };
    let off = usize::from(in_place);
    let pre_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    let off_start = k.sort_blocks * k.count;
    let in_rows = k.rows / k.repeat;
    let xs_off = if k.w4a4 != 0 && !k.r2w {
        in_rows * (k.k / 8)
    } else {
        match k.x_mode {
            2 => k.k / 4,
            1 => in_rows.div_ceil(TILE) * TILE * (k.k / 4),
            _ => in_rows * (k.k / 4),
        }
    };
    let meta_off = if need_cap {
        off_start + k.count + 3 + 2 * k.max_tiles
    } else {
        off_start + k.count + 2
    };
    let th = gemm_threads(k);
    if k.dmix_slab > 0 {
        return slab_launches(
            k,
            step,
            in_place,
            (n_tile, y_tiles, th),
            (xs_off, off_start, meta_off),
        );
    }
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let lim = f32::from_bits(k.swiglu_lim);
    let make_args = |k_arg: usize, repeat_arg: usize| {
        let mut args = vec![
            step.read(off),
            Arg::at(step.reads[off], xs_off),
            step.read(off + 1),
        ];
        if k.fused || k.dmix_topk > 0 {
            args.push(step.read(off + 2));
        }
        args.extend([
            Arg::at(step.reads[off + pre_idx], off_start),
            step.read(off + pre_idx + 1),
            Arg::at(step.reads[off + pre_idx], meta_off),
            step.out(),
        ]);
        if k.gu_q {
            args.push(Arg::at(
                step.write,
                k.rows * (k.n / if w4a4_dm_on(k.w4a4) { 8 } else { 4 }),
            ));
        }
        args.extend([Arg::count(k.n), Arg::count(k_arg), Arg::count(k.stride)]);
        if !k.fused {
            args.push(Arg::count(k.offset));
        }
        args.push(Arg::count(repeat_arg));
        if k.fused {
            args.push(Arg::value(&lim));
            if k.gu_bn96 == 4 {
                let x_stride = if k.x_mode == 2 { k.k + k.k / BK } else { k.k };
                args.extend([
                    Arg::count(k.count),
                    Arg::count(in_rows),
                    Arg::count(x_stride),
                ]);
            }
        } else if k.relu2 {
            args.push(Arg::value(&lim));
            args.push(Arg::count(k.relu2_flags as usize));
        } else if k.dmix_topk > 0 {
            args.push(Arg::count(usize::from(k.g_bf16)));
            args.push(Arg::count(k.dmix_topk));
            args.push(if k.bias_mode > 0 {
                step.read(off + 5)
            } else {
                step.read(off + 2)
            });
            args.push(Arg::count(k.bias_mode as usize));
            if matches!(k.dmix_res, 2 | 3) {
                push_dmr_tail(&mut args, 0, out_rows, out_rows);
            }
        }
        args
    };
    let shape = if k.gu_bn96 == 4 {
        let total = k.n.div_ceil(n_tile) * y_tiles;
        let ctas = if k.units > 0 {
            k.units.min(total)
        } else {
            total
        };
        Shape::grid((ctas.max(1), 1), th)
    } else {
        Shape::grid((k.n.div_ceil(n_tile), y_tiles), th)
    };
    let main = Launch {
        args: make_args(k.k, k.repeat),
        shape,
    };
    if in_place || k.gu_q || (!k.shared && k.dmix_topk == 0) {
        return vec![main];
    }
    let total_v4 = (out_rows * k.n) >> if k.out_form.name() == "f32" { 2 } else { 3 };
    let zero = Launch {
        args: make_args(out_rows, 0),
        shape: Shape::grid((total_v4.div_ceil(THREADS), 1), THREADS),
    };
    vec![zero, main]
}
