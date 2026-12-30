//! Metal score and top-k select for `Op::SparseIndex`.

use crate::idx_fused_metal;
use crate::idx_score_metal::{self, ScoreTxStep};
use tessera_graph::Order;
use tessera_hca::{IndexSite, ScoreStep, index_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree,
    ZoneKind,
};

const SEL_THREADS: usize = 256;
const SEL_SMEM: usize = 10_240;
const SEL_MAX_PICK: usize = 2048;
const GUESS: f64 = 1.0e-12;
const SOURCE: &str = include_str!("sparse_index_metal.metal");

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    crate = tessera_lower,
    name = "ds_sel_metal",
    order = Order::PerConfig,
    sizes = [self.seqs, self.total_rows.most(), self.max_cols],
    work = self.total_rows.most() * self.max_cols,
    guess = GUESS,
    needs = Needs::metal(SEL_THREADS, SEL_SMEM),
    accepts = pick_accepts,
    emits = pick_emits,
    source = Source::metal(SOURCE, "ds_sel_metal"),
    launches = pick_launches,
    shape = Shape::grid((self.total_rows.most().max(1), 1), SEL_THREADS),
    load = pick_load,
    load_key = tessera_lower::load_key(((self.seqs, self.total_rows, self.max_cols, self.ratio, self.topk), (self.ctopk, self.cand_stride, self.cand_off, self.bs, self.ragged, self.has_cand))),
)]
struct SelectStep {
    total_rows: Extent,
    live_ctx: Extent,
    seqs: usize,
    max_cols: usize,
    ratio: usize,
    topk: usize,
    ctopk: usize,
    bs: usize,
    cand_stride: usize,
    cand_off: usize,
    flags: usize,
    ragged: bool,
    has_cand: bool,
}

fn pick_accepts(k: &SelectStep, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        return form.name() == "f32";
    }
    let sl = 1 + usize::from(k.has_cand);
    let u32_in = (k.has_cand && input == 1) || (k.ragged && (input == sl || input == sl + 1));
    u32_in && form.name() == "u32"
}

fn pick_emits(_: &SelectStep, form: &dyn Stored) -> bool {
    form.name().eq("u32")
}

fn pick_launches(k: &SelectStep, step: &Step) -> Vec<Launch> {
    let sl_i = 1 + usize::from(k.has_cand);
    let mut args = vec![
        step.read(0),
        if k.has_cand { step.read(1) } else { step.out() },
    ];
    for i in 0..2 {
        args.push(if k.ragged {
            step.read(sl_i + i)
        } else {
            step.out()
        });
    }
    args.push(step.out());
    args.extend([
        Arg::count(k.seqs),
        Arg::size(k.total_rows),
        Arg::size(k.live_ctx),
    ]);
    args.extend(
        [
            k.max_cols,
            k.ratio,
            k.topk,
            k.ctopk,
            k.cand_stride,
            k.cand_off,
            k.bs,
            k.flags,
        ]
        .map(Arg::count),
    );
    let rows = k.total_rows.most().max(1);
    vec![Launch {
        args,
        shape: Shape::grid((rows, 1), SEL_THREADS),
    }]
}

fn pick_load(k: &SelectStep, _: usize) -> Option<Load> {
    let bytes = (k.total_rows.most() * k.max_cols * 4) as f64;
    Some(Load {
        threads: k.total_rows.most().max(1) * SEL_THREADS,
        group: SEL_THREADS,
        trips: k.max_cols as f64,
        trip: Ops::default(),
        reads: vec![bytes],
        written: (k.total_rows.most() * (k.topk + k.ctopk) * 4) as f64,
        ..Default::default()
    })
}

fn build_select(site: &IndexSite) -> Option<SelectStep> {
    let cfg = site.cfg;
    if cfg.has_cand && cfg.topk as usize > SEL_MAX_PICK {
        return None;
    }
    Some(SelectStep {
        seqs: site.seqs,
        total_rows: site.total_rows,
        live_ctx: site.live_ctx,
        max_cols: site.max_cols,
        ragged: cfg.ragged,
        has_cand: cfg.has_cand,
        ratio: site.ratio,
        topk: cfg.topk as usize,
        ctopk: cfg.cand_topk as usize,
        bs: site.bs,
        cand_stride: site.cand_stride,
        cand_off: site.cand_off,
        flags: usize::from(cfg.ragged) | (usize::from(cfg.has_cand) << 1),
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: IndexSite = index_site(tree, at)?;
    let out_len = site.total_rows.most() * site.cfg.out_len() as usize;
    let sc_reads = site.score_reads();
    if let Some((fused, fused_sc)) = idx_fused_metal::plan_fused(tree, &site) {
        return Some(vec![Draft::new(fused, sc_reads, out_len).scratch(fused_sc)]);
    }
    let sel = build_select(&site)?;
    let sc_len = (site.total_rows.most() * site.max_cols).max(1);
    let sel_reads = site.select_reads();
    let sc = ScoreStep::from_site(ZoneKind::Gpu, &site);
    let mut drafts = vec![
        Draft::new(sc, sc_reads.clone(), sc_len).choice(0),
        Draft::new(sel, sel_reads.clone(), out_len).choice(0),
    ];
    if idx_score_metal::fits(&site) {
        let tx = ScoreTxStep::from_site(tree, &site);
        drafts.push(Draft::new(tx, sc_reads, sc_len).choice(1));
        drafts.push(Draft::new(sel, sel_reads, out_len).choice(1));
    }
    Some(drafts)
}

fn propose_tx(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: IndexSite = index_site(tree, at)?;
    if idx_fused_metal::plan_fused(tree, &site).is_some() || !idx_score_metal::fits(&site) {
        return None;
    }
    let sel = build_select(&site)?;
    let sc_len = (site.total_rows.most() * site.max_cols).max(1);
    let out_len = site.total_rows.most() * site.cfg.out_len() as usize;
    let tx = ScoreTxStep::from_site(tree, &site);
    Some(vec![
        Draft::new(tx, site.score_reads(), sc_len),
        Draft::new(sel, site.select_reads(), out_len),
    ])
}

tessera_lower::rule!(
    "sparse_index_metal",
    propose,
    lacks = Backend::Metal.others()
);
tessera_lower::rule!(
    "ds_score_metal",
    propose_tx,
    lacks = Backend::Metal.others()
);
