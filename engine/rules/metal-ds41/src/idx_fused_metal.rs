//! Fused Metal 4 scorer and online top-k selector for `Op::SparseIndex`.

use tessera_graph::Order;
use tessera_hca::{IndexSite, index_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::kept::Layout;
use tessera_lower::module::Module;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

const THREADS: usize = 256;
const SMEM_BQ1: usize = 29_696;
const SMEM_BQ4: usize = 20_480;
const GH: usize = 32;
const BK: usize = 64;
const D: usize = 128;
const MIN_CAP: usize = 2048;
const MIN_SPLIT_COLS: usize = 2048;
const GUESS: f64 = 0.5e-12;
const SOURCE: &str = include_str!("idx_fused_metal.metal");

static FUSED_MODULE: Module =
    crate::idx_score_metal::flat_module("idx_fused_metal.metal", "ds_idx_fused_metal", SOURCE);

tessera_lower::knob_table! {
    kernel "ds_idx_fused_metal";
    fused, knob 0..=1, unset;
    auto_mb = 1024, knob 0..=16384;
    scratch_mb = 64, knob 1..=256;
    batch_rows, knob 1..=4096, unset;
    splits, knob 1..=256, unset;
    bq = 4, knob 1..=4;
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct FiCfg {
    seqs: u32,
    max_cols: u32,
    cols_per_split: u32,
    splits: u32,
    workers: u32,
    ih: u32,
    ratio: u32,
    kd: u32,
    topk: u32,
    ctopk: u32,
    f_cap: u32,
    c_cap: u32,
    cand_stride: u32,
    cand_off: u32,
    cand_len: u32,
    bs: u32,
    kept_param: u32,
    flags: u32,
    mode: u32,
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn k_fmt_code(form: &dyn Stored) -> Option<u8> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(3),
        _ => None,
    }
}

fn site_kept(site: &IndexSite) -> Option<(usize, usize, usize)> {
    if site.context == 0 || site.ratio == 0 {
        return None;
    }
    if !site.cfg.ragged {
        return Some((0, site.context, 0));
    }
    match (site.k_kept.page(), site.k_kept.name()) {
        (Some(page), _)
            if page.is_power_of_two() && page >= site.ratio && page.is_multiple_of(site.ratio) =>
        {
            let shift = page.trailing_zeros() as usize;
            (shift < 31).then(|| (1, site.context.div_ceil(page), shift))
        }
        (None, "dense") => Some((0, site.context, 0)),
        (None, "ring") if site.context.is_multiple_of(site.ratio) => Some((2, site.context, 0)),
        _ => None,
    }
}

/// Whether `site` fits the fused Metal 4 sparse indexer.
pub(crate) fn fits(tree: &Tree, site: &IndexSite) -> bool {
    let k_form = crate::idx_score_metal::resolve_k_form(tree, site);
    site.id == D
        && site.ih >= 16
        && site.kd >= 8
        && site.kd.is_multiple_of(8)
        && plain_bf16(site.q_form).is_some()
        && plain_bf16(site.w_form).is_some()
        && k_fmt_code(k_form).is_some()
        && (k_form.name() != "nvfp4_g16" || site.kd.is_multiple_of(16))
        && site_kept(site).is_some()
}

/// Whether the fused Metal 4 path should activate for `site`.
pub(crate) fn should_fuse(tree: &Tree, site: &IndexSite) -> bool {
    if !fits(tree, site) || !tree.msl_bfloat || !tree.tensor_ops {
        return false;
    }
    let rows = site.total_rows.most().max(1);
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let (bq, _) = choose_bq(tune, site, rows);
    let smem = if bq > 1 { SMEM_BQ4 } else { SMEM_BQ1 };
    if tree.group_bytes != 0 && tree.group_bytes < smem {
        return false;
    }
    match tune.fused() {
        Some(0) => false,
        Some(_) => true,
        None => {
            let unfused_bytes = rows.saturating_mul(site.max_cols).saturating_mul(4);
            let thresh = tune.auto_mb().saturating_mul(1024 * 1024);
            unfused_bytes > thresh
        }
    }
}

/// Plans a fused Metal 4 step when active.
pub(crate) fn plan_fused(tree: &Tree, site: &IndexSite) -> Option<(FusedIdxStep, usize)> {
    should_fuse(tree, site).then(|| build_step(tree, site))?
}

fn choose_bq(tune: Tune<'_>, site: &IndexSite, rows: usize) -> (usize, &'static str) {
    if tune.bq() >= 4
        && !site.cfg.has_cand
        && site.ih == GH
        && plain_bf16(site.q_form) == Some(true)
        && rows >= 4
    {
        return (4, "ds_idx_fused_bq4");
    }
    (1, "ds_idx_fused_bq1")
}

struct GridPlan {
    workers: usize,
    splits: usize,
    cols_per_split: usize,
    f_cap: usize,
    c_cap: usize,
    sc_len: usize,
}

fn plan_grid(tree: &Tree, tune: Tune<'_>, site: &IndexSite, bq: usize) -> GridPlan {
    let rows = site.total_rows.most().max(1);
    let topk = site.cfg.topk as usize;
    let ctopk = site.cfg.cand_topk as usize;
    let has_cand = site.cfg.has_cand;
    let bs = site.bs.max(1);
    let f_cap = if topk > 0 { topk.max(MIN_CAP) } else { 0 };
    let c_cap = if !has_cand && ctopk > 0 {
        ctopk.max(MIN_CAP)
    } else {
        0
    };
    let f_u64 = if topk > 0 { topk + f_cap } else { 0 };
    let c_u64 = if !has_cand && ctopk > 0 {
        ctopk + c_cap
    } else {
        0
    };
    let row_u64 = (f_u64 + c_u64).max(1);
    let n_groups = rows.div_ceil(bq).max(1);
    let target_tgs = if tree.units > 0 {
        (tree.units * 2).max(32)
    } else {
        160
    };
    let budget_bytes = tune.scratch_mb().saturating_mul(1024 * 1024);
    let slot_bytes = bq.saturating_mul(row_u64).saturating_mul(8).max(8);
    let max_slots = (budget_bytes / slot_bytes).max(1);

    let align = if !has_cand && ctopk > 0 {
        if BK.is_multiple_of(bs) {
            BK
        } else {
            bs.saturating_mul(BK.div_ceil(bs))
        }
    } else {
        BK
    };
    let min_cols = MIN_SPLIT_COLS.max(align);
    let want_splits = if let Some(s) = tune.splits() {
        s
    } else if tune.batch_rows().is_some() {
        1
    } else if n_groups < target_tgs && site.max_cols >= 2 * min_cols {
        (target_tgs / n_groups).min(site.max_cols / min_cols)
    } else {
        1
    };
    let cap_splits = (max_slots / n_groups).max(1);
    let splits_req = want_splits.min(cap_splits).max(1);
    let (splits, cols_per_split) = if splits_req > 1 && site.max_cols > align {
        let cps = site
            .max_cols
            .div_ceil(splits_req)
            .next_multiple_of(align)
            .max(align);
        let actual = site.max_cols.div_ceil(cps).max(1);
        (actual, cps)
    } else {
        (1, site.max_cols.max(1))
    };

    let (workers, total_slots) = if splits == 1 {
        let want_w = tune
            .batch_rows()
            .map_or(target_tgs, |br| br.div_ceil(bq).max(1));
        let w = n_groups.min(want_w).min(max_slots).max(1);
        (w, w.saturating_mul(bq))
    } else {
        (n_groups, n_groups.saturating_mul(splits).saturating_mul(bq))
    };
    let sc_len = total_slots.saturating_mul(row_u64).saturating_mul(2).max(2);
    GridPlan {
        workers,
        splits,
        cols_per_split,
        f_cap,
        c_cap,
        sc_len,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "ds_idx_fused_metal",
    order = Order::PerConfig,
    sizes = [self.seqs, self.total_rows.most(), self.max_cols, self.ih, self.bq],
    work = self.total_rows.most() * self.max_cols * self.ih,
    guess = GUESS,
    needs = fused_needs(self),
    accepts = fused_accepts,
    emits = fused_emits,
    source = Source::metal(FUSED_MODULE.text(), self.entry),
    launches = fused_launches,
    load = fused_load,
    load_key = fused_key(self),
)]
pub(crate) struct FusedIdxStep {
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    context: usize,
    max_cols: usize,
    cols_per_split: usize,
    splits: usize,
    workers: usize,
    ih: usize,
    ratio: usize,
    kd: usize,
    topk: usize,
    ctopk: usize,
    f_cap: usize,
    c_cap: usize,
    cand_stride: usize,
    cand_off: usize,
    cand_len: usize,
    bs: usize,
    kept_param: usize,
    flags: u32,
    ragged: bool,
    has_cand: bool,
    k_sparse: bool,
    has_dep: bool,
    k_kept: &'static dyn Layout,
    q_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    k_form: &'static dyn Stored,
    bq: usize,
    entry: &'static str,
}

/// Builds a fused Metal 4 step for `site`.
pub(crate) fn build_step(tree: &Tree, site: &IndexSite) -> Option<(FusedIdxStep, usize)> {
    if !fits(tree, site) {
        return None;
    }
    let rows = site.total_rows.most().max(1);
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let (bq, entry) = choose_bq(tune, site, rows);
    let grid = plan_grid(tree, tune, site, bq);
    let (kept_mode, kept_param, page_shift) = site_kept(site)?;
    let q_bf16 = usize::from(plain_bf16(site.q_form)?);
    let w_bf16 = usize::from(plain_bf16(site.w_form)?);
    let k_form = crate::idx_score_metal::resolve_k_form(tree, site);
    let k_fmt = usize::from(k_fmt_code(k_form)?);
    let flags_usize = usize::from(site.cfg.ragged)
        | (usize::from(site.cfg.has_cand) << 1)
        | (kept_mode << 2)
        | (q_bf16 << 4)
        | (w_bf16 << 5)
        | (k_fmt << 6)
        | (page_shift << 8);
    let flags = u32::try_from(flags_usize).ok()?;
    for v in [
        site.seqs,
        site.max_cols,
        grid.cols_per_split,
        grid.splits,
        grid.workers,
        site.ih,
        site.ratio,
        site.kd,
        site.cfg.topk as usize,
        site.cfg.cand_topk as usize,
        grid.f_cap,
        grid.c_cap,
        site.cand_stride,
        site.cand_off,
        site.cand_len,
        site.bs,
        kept_param,
    ] {
        u32::try_from(v).ok()?;
    }
    let step = FusedIdxStep {
        seqs: site.seqs,
        total_rows: site.total_rows,
        live_ctx: site.live_ctx,
        context: site.context,
        max_cols: site.max_cols,
        cols_per_split: grid.cols_per_split,
        splits: grid.splits,
        workers: grid.workers,
        ih: site.ih,
        ratio: site.ratio,
        kd: site.kd,
        topk: site.cfg.topk as usize,
        ctopk: site.cfg.cand_topk as usize,
        f_cap: grid.f_cap,
        c_cap: grid.c_cap,
        cand_stride: site.cand_stride,
        cand_off: site.cand_off,
        cand_len: site.cand_len,
        bs: site.bs,
        kept_param,
        flags,
        ragged: site.cfg.ragged,
        has_cand: site.cfg.has_cand,
        k_sparse: site.k_sparse,
        has_dep: site.dep.is_some(),
        k_kept: site.k_kept,
        q_form: site.q_form,
        w_form: site.w_form,
        k_form,
        bq,
        entry,
    };
    Some((step, grid.sc_len))
}

fn fused_key(k: &FusedIdxStep) -> u64 {
    load_key((
        (
            k.seqs,
            k.total_rows,
            k.live_ctx,
            k.context,
            k.max_cols,
            k.cols_per_split,
            k.splits,
            k.workers,
            k.ih,
            k.ratio,
        ),
        (
            k.kd,
            k.topk,
            k.ctopk,
            k.f_cap,
            k.c_cap,
            k.cand_stride,
            k.cand_off,
            k.cand_len,
            k.bs,
            k.kept_param,
        ),
        (
            k.flags,
            k.ragged,
            k.has_cand,
            k.k_sparse,
            k.has_dep,
            k.bq,
            k.entry,
            k.k_kept.name(),
            k.q_form.name(),
            k.w_form.name(),
            k.k_form.name(),
        ),
    ))
}

fn fused_needs(k: &FusedIdxStep) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, if k.bq > 1 { SMEM_BQ4 } else { SMEM_BQ1 })
    }
}

fn fused_accepts(k: &FusedIdxStep, input: usize, form: &dyn Stored) -> bool {
    let sl_i = 3 + usize::from(k.has_cand);
    let dep_i = sl_i + 2 * usize::from(k.ragged);
    match input {
        0 => form.name() == k.q_form.name(),
        1 => form.name() == k.w_form.name(),
        2 => form.name() == k.k_form.name(),
        i if (k.has_cand && i == 3) || (k.ragged && (i == sl_i || i == sl_i + 1)) => {
            form.name() == "u32"
        }
        i => k.has_dep && i == dep_i,
    }
}

fn fused_emits(_: &FusedIdxStep, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn make_cfg(k: &FusedIdxStep, mode: u32) -> FiCfg {
    FiCfg {
        seqs: k.seqs as u32,
        max_cols: k.max_cols as u32,
        cols_per_split: k.cols_per_split as u32,
        splits: k.splits as u32,
        workers: k.workers as u32,
        ih: k.ih as u32,
        ratio: k.ratio as u32,
        kd: k.kd as u32,
        topk: k.topk as u32,
        ctopk: k.ctopk as u32,
        f_cap: k.f_cap as u32,
        c_cap: k.c_cap as u32,
        cand_stride: k.cand_stride as u32,
        cand_off: k.cand_off as u32,
        cand_len: k.cand_len as u32,
        bs: k.bs as u32,
        kept_param: k.kept_param as u32,
        flags: k.flags,
        mode,
    }
}

fn fused_launches(k: &FusedIdxStep, step: &Step) -> Vec<Launch> {
    let cand_arg = if k.has_cand {
        step.read(3)
    } else {
        step.read(0)
    };
    let sl_i = 3 + usize::from(k.has_cand);
    let (sl_arg, pos_arg) = if k.ragged {
        (step.read(sl_i), step.read(sl_i + 1))
    } else {
        (step.read(0), step.read(0))
    };
    let page_table = if k.ragged {
        step.kept_for(k.k_kept, !k.k_sparse)
            .unwrap_or_else(|| step.read(0))
    } else {
        step.read(0)
    };
    let base_args = |mode: u32| {
        let cfg = make_cfg(k, mode);
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            cand_arg.clone(),
            sl_arg.clone(),
            pos_arg.clone(),
            page_table.clone(),
            step.out(),
            step.out_at(1),
            Arg::size(k.total_rows),
            Arg::size(k.live_ctx),
            Arg::value(&cfg),
        ]
    };
    let rows = k.total_rows.most().max(1);
    let n_groups = rows.div_ceil(k.bq).max(1);
    let scan_grid = if k.splits == 1 {
        (k.workers, 1)
    } else {
        (n_groups, k.splits)
    };
    let mut out = vec![Launch {
        args: base_args(0),
        shape: Shape::grid(scan_grid, THREADS),
    }];
    if k.splits > 1 {
        out.push(Launch {
            args: base_args(1),
            shape: Shape::grid((rows, 1), THREADS),
        });
    }
    out
}

fn fused_load(k: &FusedIdxStep, _: usize) -> Option<Load> {
    let rows = k.total_rows.most().max(1);
    let n_groups = rows.div_ceil(k.bq).max(1);
    let (groups, per_worker) = if k.splits == 1 {
        (k.workers, n_groups.div_ceil(k.workers))
    } else {
        (n_groups * k.splits, 1)
    };
    let trips = (per_worker * k.cols_per_split.div_ceil(BK) * k.ih.div_ceil(GH)) as f64;
    let k_rows = (k.seqs * k.context).min(rows * k.max_cols);
    let k_bytes = k.k_form.bytes(k_rows * D) as f64;
    let q_bytes = k.q_form.bytes(rows * k.ih * D) as f64;
    let out_bytes = (rows * (k.topk + k.ctopk) * 4) as f64;
    Some(Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: IndexSite = index_site(tree, at)?;
    let (step, sc_len) = plan_fused(tree, &site)?;
    let out_len = site.total_rows.most() * site.cfg.out_len() as usize;
    Some(vec![
        Draft::new(step, site.score_reads(), out_len).scratch(sc_len),
    ])
}

tessera_lower::rule!(
    "ds_idx_fused_metal",
    propose,
    lacks = Backend::Metal.others()
);
