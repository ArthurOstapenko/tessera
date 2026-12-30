//! Metal 4 tensor-op sparse index scorer for `Op::SparseIndex`.

use tessera_graph::{Op, Order};
use tessera_hca::{IndexSite, ScoreStep};
use tessera_lower::form::{Load as Stored, kv_read};
use tessera_lower::kept::Layout;
use tessera_lower::module::{Module, included_text};
use tessera_lower::{
    Arg, Kernel, Launch, Load, Needs, Shape, Source, Step, Term, Tree, ZoneKind, load_key,
    plan_target,
};

const THREADS: usize = 256;
const SMEM: usize = 28_672;
const SMEM_BQ: usize = 18_432;
const GH: usize = 32;
const BK: usize = 64;
const BK_BQ8: usize = 32;
const D: usize = 128;
const TARGET_TGS: usize = 160;
const MAX_AUTO_TILE: usize = 2048;
const GUESS: f64 = 1.0e-12;
const SOURCE: &str = include_str!("idx_score_metal.metal");

pub(crate) const fn flat_module(
    file: &'static str,
    rule: &'static str,
    raw: &'static str,
) -> Module {
    Module {
        krate: "metal-ds41",
        file,
        rule,
        raw,
        flat: included_text,
        needs: Needs::NONE,
        defines: &[],
        entries: [&[], &[]],
    }
}

static SCORE_MODULE: Module = flat_module("idx_score_metal.metal", "ds_score_metal", SOURCE);

tessera_lower::knob_table! {
    kernel "ds_score_metal";
    tile_cols, knob 64..=16384, dynamic;
    bq = 1, knob 1..=8;
    bq = 4, chip "applegpu_g17d";
}

fn is_plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn k_fmt_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(3),
        _ => None,
    }
}

pub(crate) fn resolve_k_form(tree: &Tree, site: &IndexSite) -> &'static dyn Stored {
    let raw = if site.cfg.ragged {
        match tree.node(site.k_t).term {
            Term::Op(Op::Append(_)) => kv_read(tree.node(site.k_t).form),
            Term::Op(Op::CacheComp(c)) => kv_read(tree.kept_row_form(c.kept)),
            _ => site.k_form,
        }
    } else {
        kv_read(tree.node(site.k_t).form)
    };
    match raw.name() {
        "nvfp4_g16" if site.kd.is_multiple_of(16) => raw,
        "fp8" | "bf16" | "f32" => raw,
        _ => site.k_form,
    }
}

fn kept_params(
    layout: &'static dyn Layout,
    context: usize,
    ratio: usize,
) -> Option<(usize, usize, usize)> {
    if context == 0 || ratio == 0 {
        return None;
    }
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() || page < ratio || !page.is_multiple_of(ratio) {
            return None;
        }
        let shift = page.trailing_zeros() as usize;
        if shift >= 31 {
            return None;
        }
        Some((1, context.div_ceil(page), shift))
    } else if layout.name() == "dense" {
        Some((0, context, 0))
    } else if layout.name() == "ring" && context.is_multiple_of(ratio) {
        Some((2, context, 0))
    } else {
        None
    }
}

fn choose_bq(tune: Tune<'_>, site: &IndexSite, rows: usize) -> (usize, &'static str) {
    let req = tune.bq();
    if !site.cfg.has_cand
        && site.ih == GH
        && site.max_cols >= 4096
        && is_plain_bf16(site.q_form) == Some(true)
    {
        if req >= 8 && rows >= 8 {
            return (8, "ds_score_metal_bq8");
        }
        if req >= 4 && rows >= 4 {
            return (4, "ds_score_metal_bq4");
        }
    }
    (1, "ds_score_metal")
}

fn choose_tile_cols(tune: Tune<'_>, row_groups: usize, max_cols: usize) -> usize {
    let want_tiles = TARGET_TGS.div_ceil(row_groups.max(1)).max(1);
    let auto = max_cols
        .div_ceil(want_tiles)
        .next_multiple_of(BK)
        .clamp(BK, MAX_AUTO_TILE);
    tune.tile_cols(|| auto).next_multiple_of(BK).max(BK)
}

/// Whether `site` fits the Metal 4 tensor-op sparse index scorer.
pub(crate) fn fits(site: &IndexSite) -> bool {
    let layout_ok =
        !site.cfg.ragged || kept_params(site.k_kept, site.context, site.ratio).is_some();
    site.id == D
        && site.ih >= 16
        && site.ratio >= 1
        && site.kd >= 8
        && site.kd.is_multiple_of(8)
        && site.context > 0
        && is_plain_bf16(site.q_form).is_some()
        && is_plain_bf16(site.w_form).is_some()
        && k_fmt_code(site.k_form).is_some()
        && (site.k_form.name() != "nvfp4_g16" || site.kd.is_multiple_of(16))
        && layout_ok
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "ds_score_metal",
    order = Order::PerConfig,
    sizes = [self.base.seqs, self.base.total_rows.most(), self.base.max_cols, self.base.ih, self.bq],
    work = self.base.total_rows.most() * self.base.max_cols * self.base.ih,
    guess = GUESS,
    needs = score_needs(self),
    accepts = score_accepts,
    emits = score_emits,
    source = Source::metal(SCORE_MODULE.text(), self.entry),
    launches = score_launches,
    load = score_load,
    load_key = score_key(self),
)]
pub(crate) struct ScoreTxStep {
    base: ScoreStep,
    tile_cols: usize,
    bq: usize,
    entry: &'static str,
}

impl ScoreTxStep {
    /// Builds a Metal 4 scorer step from `site`.
    pub(crate) fn from_site(tree: &Tree, site: &IndexSite) -> Self {
        let rows = site.total_rows.most().max(1);
        let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
        let (bq, entry) = choose_bq(tune, site, rows);
        let row_groups = rows.div_ceil(bq).max(1);
        let mut base = ScoreStep::from_site(ZoneKind::Gpu, site);
        base.k_form = resolve_k_form(tree, site);
        Self {
            base,
            tile_cols: choose_tile_cols(tune, row_groups, site.max_cols),
            bq,
            entry,
        }
    }
}

fn score_key(k: &ScoreTxStep) -> u64 {
    let b = &k.base;
    load_key((
        (
            b.seqs,
            b.total_rows,
            b.context,
            b.max_cols,
            k.tile_cols,
            b.ih,
            b.id,
            b.ratio,
            k.bq,
            k.entry,
        ),
        (
            b.kd,
            b.cand_stride,
            b.cand_off,
            b.cand_len,
            b.bs,
            b.ragged,
            b.has_cand,
            b.k_sparse,
            b.has_dep,
        ),
        (
            b.k_kept.name(),
            b.q_form.name(),
            b.w_form.name(),
            b.k_form.name(),
        ),
    ))
}

fn score_needs(k: &ScoreTxStep) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(THREADS, if k.bq > 1 { SMEM_BQ } else { SMEM })
    }
}

fn score_accepts(k: &ScoreTxStep, input: usize, form: &dyn Stored) -> bool {
    let b = &k.base;
    let sl_i = 3 + usize::from(b.has_cand);
    let dep_i = sl_i + 2 * usize::from(b.ragged);
    match input {
        0 => form.name() == b.q_form.name(),
        1 => form.name() == b.w_form.name(),
        2 => form.name() == b.k_form.name(),
        i if (b.has_cand && i == 3) || (b.ragged && (i == sl_i || i == sl_i + 1)) => {
            form.name() == "u32"
        }
        i => b.has_dep && i == dep_i,
    }
}

fn score_emits(_: &ScoreTxStep, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn score_launches(k: &ScoreTxStep, step: &Step) -> Vec<Launch> {
    let b = &k.base;
    let cand_arg = if b.has_cand {
        step.read(3)
    } else {
        step.read(0)
    };
    let sl_i = 3 + usize::from(b.has_cand);
    let (sl_arg, pos_arg) = if b.ragged {
        (step.read(sl_i), step.read(sl_i + 1))
    } else {
        (step.read(0), step.read(0))
    };
    let (kept_mode, kept_param, page_shift) = if b.ragged {
        kept_params(b.k_kept, b.context, b.ratio).expect("verified layout")
    } else {
        (0, b.context, 0)
    };
    let page_table = if b.ragged {
        step.kept_for(b.k_kept, !b.k_sparse)
            .unwrap_or_else(|| step.read(0))
    } else {
        step.read(0)
    };
    let q_bf16 = usize::from(is_plain_bf16(b.q_form).expect("verified q_form"));
    let w_bf16 = usize::from(is_plain_bf16(b.w_form).expect("verified w_form"));
    let k_fmt = k_fmt_code(b.k_form).expect("verified k_form");
    let flags = usize::from(b.ragged)
        | (usize::from(b.has_cand) << 1)
        | (kept_mode << 2)
        | (q_bf16 << 4)
        | (w_bf16 << 5)
        | (k_fmt << 6)
        | (page_shift << 8);

    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        cand_arg,
        sl_arg,
        pos_arg,
        page_table,
        Arg::count(b.seqs),
        Arg::size(b.total_rows),
        Arg::size(b.live_ctx),
    ];
    args.extend(
        [
            b.max_cols,
            k.tile_cols,
            b.ih,
            b.ratio,
            b.kd,
            b.cand_stride,
            b.cand_off,
            b.cand_len,
            b.bs,
            kept_param,
            flags,
        ]
        .map(Arg::count),
    );
    let rows = b.total_rows.most().max(1);
    let row_groups = rows.div_ceil(k.bq).max(1);
    let col_tiles = b.max_cols.div_ceil(k.tile_cols).max(1);
    vec![Launch {
        args,
        shape: Shape::grid((row_groups, col_tiles), THREADS),
    }]
}

fn score_load(k: &ScoreTxStep, _: usize) -> Option<Load> {
    let b = &k.base;
    let rows = b.total_rows.most().max(1);
    let row_groups = rows.div_ceil(k.bq).max(1);
    let col_tiles = b.max_cols.div_ceil(k.tile_cols).max(1);
    let groups = row_groups * col_tiles;
    let bk = if k.bq == 8 { BK_BQ8 } else { BK };
    let trips = (k.tile_cols.div_ceil(bk) * b.ih.div_ceil(GH)) as f64;
    let k_rows = (b.seqs * b.context).min(rows * b.max_cols);
    let k_bytes = b.k_form.bytes(k_rows * b.id) as f64;
    let q_bytes = b.q_form.bytes(rows * b.ih * b.id) as f64;
    let out_bytes = (rows * b.max_cols * 4) as f64;
    let flops = (2 * k.bq * GH * bk * D / THREADS) as f64;
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips,
        reads: vec![k_bytes, q_bytes],
        written: out_bytes,
        ..Load::default()
    };
    load.trip.tensor_flops = flops;
    Some(load)
}
