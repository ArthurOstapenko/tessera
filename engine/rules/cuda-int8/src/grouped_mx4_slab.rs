//! Persisting-L2 N-slab geometry and launch builders for MXFP4 down_proj.

use crate::grouped_mx4::{GroupedMx4, Mx4Tune, gemm_n_tile, gemm_threads};
use crate::grouped_mx4_prep::{
    BK, BN_GU96, BN_WIDE, DMR_MAX_M, PickSite, THREADS, TILE, use_dmix_bn256_raw,
};
use tessera_lower::{Arg, L2Policy, Launch, Shape, Slot, Step};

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
    /// Applies down-mix and persisting-L2 N-slab settings to `self`.
    pub(crate) fn apply_dmix(
        &mut self,
        tune: &Mx4Tune,
        site: &PickSite,
        sm121: bool,
        (dmix_res, dm_bm64, dmix_stripe, dmw): (u8, bool, usize, u8),
        (x_rows, target_rows, dmix_topk, g_bf16, bias_mode): (usize, u64, usize, bool, u8),
    ) {
        let (slab, l2, gn, evict) = slab_plan(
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
        self.dmix_l2 = l2;
        self.dmix_gn = gn;
        self.dmix_evict = evict;
        self.dmw = dmw;
        self.g_bf16 = g_bf16;
        self.bias_mode = bias_mode;
        self.dmix_topk = dmix_topk;
    }
}

/// Resolves `(slab_cols, persist_bytes)` for `dmix_res` N-slab execution.
pub(crate) fn pick_slab(
    dmix_res: u8,
    dmix_topk: usize,
    out_rows: usize,
    n: usize,
    out_f32: bool,
    l2_mib: usize,
    slab_req: usize,
) -> (usize, usize) {
    if dmix_topk == 0 || !matches!(dmix_res, 2 | 3) || out_rows == 0 {
        return (0, 0);
    }
    let bn = if dmix_res == 2 { BN_WIDE } else { TILE };
    if n <= bn || !n.is_multiple_of(bn) {
        return (0, 0);
    }
    let elem_b = if out_f32 { 4 } else { 2 };
    let Some(row_b) = out_rows.checked_mul(elem_b) else {
        return (0, 0);
    };
    let budget = l2_mib.saturating_mul(1024 * 1024);
    let slab_n = if slab_req > 0 {
        let s = (slab_req / bn) * bn;
        if s == 0 || s >= n { 0 } else { s }
    } else if budget > 0 {
        let max_n = (budget / row_b / bn) * bn;
        if max_n == 0 || max_n >= n { 0 } else { max_n }
    } else {
        0
    };
    if slab_n == 0 {
        return (0, 0);
    }
    let slab_bytes = row_b.saturating_mul(slab_n);
    let persist = if budget > 0 {
        slab_bytes.min(budget)
    } else {
        0
    };
    (slab_n, persist)
}

/// Resolves `(slab_n, persist_bytes, gn, evict)` for a down_proj site.
pub(crate) fn slab_plan(
    tune: &Mx4Tune,
    site: &PickSite,
    sm121: bool,
    dmix_res: u8,
    dmix_topk: usize,
    (x_rows, target_rows, out_f32): (usize, u64, bool),
) -> (usize, usize, u32, u32) {
    let (slab_n, l2) = pick_slab(
        dmix_res,
        dmix_topk,
        x_rows,
        site.n(),
        out_f32,
        tune.dmix_l2_mib(),
        tune.dmix_slab_n(),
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
    let bn = if dmix_res == 2 { BN_WIDE } else { TILE };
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
    (slab_n, l2, gn, ev)
}

/// Scratch size in `f32` elements for one `[out_rows, slab_n]` slab.
pub(crate) fn slab_scratch(out_rows: usize, slab_n: usize, out_f32: bool) -> usize {
    if slab_n == 0 {
        return 0;
    }
    let elem_b = if out_f32 { 4 } else { 2 };
    out_rows
        .saturating_mul(slab_n)
        .saturating_mul(elem_b)
        .div_ceil(4)
}

/// Per-launch L2 access policy window for a slabbed down_proj step.
pub(crate) fn slab_window(
    n: usize,
    slab_n: usize,
    l2_bytes: usize,
    step: &Step,
    launch: usize,
) -> Option<(Slot, usize, L2Policy)> {
    if slab_n == 0 || l2_bytes == 0 {
        return None;
    }
    let &slot = step.also.first()?;
    let last = 2 * n.div_ceil(slab_n);
    let pol = if launch == last {
        L2Policy::Streaming
    } else {
        L2Policy::Persist
    };
    Some((slot, l2_bytes, pol))
}

/// Builds zero, GEMM, and streaming flush launches for N-slab down_proj.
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
    let make = |xq: Arg, dst: Arg, dims: [usize; 5], b: Arg, bm: usize| {
        vec![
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
        ]
    };
    let num_slabs = k.n.div_ceil(k.dmix_slab);
    let mut out_launches = Vec::with_capacity(1 + 2 * num_slabs);
    let init_v4 = (out_rows * k.dmix_slab) >> v4_sh;
    out_launches.push(Launch {
        args: make(
            step.read(off),
            slab.clone(),
            [k.dmix_slab, out_rows, k.stride, k.offset, 0],
            step.read(off + 2),
            0,
        ),
        shape: Shape::grid((init_v4.div_ceil(th), 1), th),
    });
    for s in 0..num_slabs {
        let n_off = s * k.dmix_slab;
        let cur_n = (k.n - n_off).min(k.dmix_slab);
        let last = s + 1 == num_slabs;
        out_launches.push(Launch {
            args: make(
                step.read(off),
                slab.clone(),
                [cur_n, k.k, k.stride, k.offset + n_off, k.repeat],
                step.read(off + 2),
                0,
            ),
            shape: Shape::grid((cur_n.div_ceil(n_tile), y_tiles), th),
        });
        let flush_v4 = (out_rows * cur_n) >> v4_sh;
        out_launches.push(Launch {
            args: make(
                slab.clone(),
                out.clone(),
                [cur_n, out_rows, k.n, n_off, if last { 3 } else { 2 }],
                bias_arg.clone(),
                flush_bmode,
            ),
            shape: Shape::grid((flush_v4.div_ceil(th), 1), th),
        });
    }
    out_launches
}

/// Builds all kernel launches for `GroupedMx4` and `GroupedMx4Ip`.
pub(crate) fn mx4_launches(k: &GroupedMx4, step: &Step, in_place: bool) -> Vec<Launch> {
    let n_tile = gemm_n_tile(k);
    let need_cap = matches!(k.dmix_res, 2 | 3) && k.rows > k.tile_m;
    let y_tiles = if k.dmix_res == 1 {
        k.count
    } else if need_cap {
        k.count + k.rows.div_ceil(DMR_MAX_M)
    } else if (k.dmix_bn256 || k.dmix_res == 4) && k.tile_m == TILE {
        k.max_tiles * 2
    } else {
        k.max_tiles
    };
    let off = usize::from(in_place);
    let pre_idx = if k.fused || k.dmix_topk > 0 { 3 } else { 2 };
    let off_start = k.sort_blocks * k.count;
    let in_rows = k.rows / k.repeat;
    let xs_off = match k.x_mode {
        2 => k.k / 4,
        1 => in_rows.div_ceil(TILE) * TILE * (k.k / 4),
        _ => in_rows * (k.k / 4),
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
            args.push(Arg::at(step.write, k.rows * (k.n / 4)));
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
    let out_rows = k.rows.checked_div(k.dmix_topk).unwrap_or(k.rows);
    let total_v4 = (out_rows * k.n) >> if k.out_form.name() == "f32" { 2 } else { 3 };
    let zero = Launch {
        args: make_args(out_rows, 0),
        shape: Shape::grid((total_v4.div_ceil(THREADS), 1), THREADS),
    };
    vec![zero, main]
}
