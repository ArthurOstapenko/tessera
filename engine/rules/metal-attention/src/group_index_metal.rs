//! Native Metal compressed group DSA indexer rule.

use crate::indexer_metal::{k_fmt_idx, kept_params, plain_fmt};
use tessera_codegen::kept::Layout;
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Tree, load_key, plan_target, sites,
};

const SOURCE: &str = concat!(
    include_str!("kv.metal"),
    include_str!("group_index_metal.metal")
);
const LACKS: &[Backend] = Backend::Metal.others();
const SCRATCH_FLOATS: usize = 2 * 1024 * 1024;
const POOL_THREADS: usize = 128;
const POOL_SMEM: usize = 1_024;
const BATCH_THREADS: usize = 256;
const MMA_SMEM: usize = 13_312;
const GEN_SMEM: usize = 1_152;
const GUESS: f64 = 1.0e-12;

tessera_registry::knob_table! {
    kernel "group_index_metal";
    score_batch, knob 1..=2048, dynamic;
    tile_groups, knob 32..=8192, dynamic;
}

fn g_bytes(fmt: usize) -> usize {
    match fmt {
        3 => 1,
        1 | 2 => 2,
        _ => 4,
    }
}

fn form_match(fmt: usize, form: &dyn Stored) -> bool {
    k_fmt_idx(form) == Some(fmt)
}

/// Parallel Metal group-key pooling kernel for compressed DSA indexing.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_group_pool",
    sizes = [self.seqs, self.rows.most(), self.dim],
    work = self.rows.most() * self.dim,
    guess = GUESS,
    accepts = pool_accepts,
    emits = f32_out,
    needs = Needs::metal(POOL_THREADS, POOL_SMEM),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "gi_pool_metal"),
    launches = pool_launches,
    commit = pool_commit,
    load = pool_load,
    load_key = load_key((
        (self.seqs, self.rows, self.context, self.max_groups, self.ratio, self.dim, self.rope, self.keeping as u8),
        (self.kept.name(), self.fmts),
    )),
)]
struct MetalGroupPool {
    seqs: usize,
    keeping: Keeping,
    rows: Extent,
    context: usize,
    max_groups: usize,
    ratio: usize,
    dim: usize,
    rope: usize,
    eps: f32,
    theta: f32,
    kept: &'static dyn Layout,
    /// `[kv, kg, ape, kn, grp]` format codes matching `KvFmt`.
    fmts: [usize; 5],
}

fn f32_out(_: &MetalGroupPool, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn pool_commit(k: &MetalGroupPool) -> Option<KernelRef> {
    k.keeping.twin(|keeping| MetalGroupPool { keeping, ..*k })
}

fn pool_accepts(k: &MetalGroupPool, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_match(k.fmts[0], form),
        1 => form_match(k.fmts[1], form),
        2 => form_match(k.fmts[2], form),
        3 => form_match(k.fmts[3], form),
        4 | 5 => form.name() == "u32",
        6 => form_match(k.fmts[4], form),
        7 => form.name() == "f32",
        _ => false,
    }
}

fn pool_load(k: &MetalGroupPool, _: usize) -> Option<Load> {
    let par = k.rows.most() > 1;
    let threads = if par {
        k.rows.most().max(1) * POOL_THREADS
    } else {
        k.seqs.max(1) * POOL_THREADS
    };
    let trips = if par {
        1.0
    } else {
        k.rows.most().max(1) as f64
    };
    let raw = (k.seqs.max(1) * k.rows.most().max(1) * k.ratio * 2 * k.dim * 4) as f64;
    let group_rows = (k.rows.most().div_ceil(k.ratio.max(1)) * k.dim * g_bytes(k.fmts[4])) as f64;
    Some(Load {
        threads,
        group: POOL_THREADS,
        trips,
        trip: Ops {
            loads: 4.0,
            stores: 4.0,
            special: 2.0,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        },
        reads: vec![raw, raw],
        written: group_rows,
        flight: 16.0,
        ..Load::default()
    })
}

fn pool_launches(k: &MetalGroupPool, step: &Step) -> Vec<Launch> {
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(k.kept, k.context).expect("verified layout");
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(4));
    let flags = kept_mode
        | (k.fmts[0] << 2)
        | (k.fmts[1] << 4)
        | (k.fmts[2] << 6)
        | (k.fmts[3] << 8)
        | (k.fmts[4] << 10);
    let mk_args = |mode: usize| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.read(4),
            step.read(5),
            step.read(7),
            k.keeping.keep(step),
            step.read(6),
            table.clone(),
            Arg::count(mode),
            Arg::count(k.seqs),
            Arg::size(k.keeping.rows(k.rows)),
            Arg::count(k.max_groups),
            Arg::count(k.ratio),
            Arg::count(k.dim),
            Arg::count(k.rope),
            Arg::count(kept_param),
            Arg::count(page_shift),
            Arg::count(page_mask),
            Arg::count(flags),
            Arg::value(&k.eps),
            Arg::value(&k.theta),
        ]
    };
    if k.rows.most() > 1 {
        vec![
            Launch {
                args: mk_args(1),
                shape: Shape::Grid {
                    across: k.rows.most().max(1),
                    down: 1,
                    threads: POOL_THREADS,
                },
            },
            Launch {
                args: mk_args(2),
                shape: Shape::Grid {
                    across: k.seqs.max(1),
                    down: 1,
                    threads: POOL_THREADS,
                },
            },
        ]
    } else {
        vec![Launch {
            args: mk_args(0),
            shape: Shape::Grid {
                across: k.seqs.max(1),
                down: 1,
                threads: POOL_THREADS,
            },
        }]
    }
}

/// Metal batched group scorer and 4-pass radix top-k selector.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_group_index",
    sizes = [self.rows, self.max_groups, self.heads, self.dim],
    work = self.rows * self.max_groups * self.heads * self.dim,
    guess = GUESS,
    accepts = batch_accepts,
    emits = u32_out,
    needs = Needs::metal(BATCH_THREADS, if self.mma { MMA_SMEM } else { GEN_SMEM }),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, "gi_batch_metal"),
    launches = batch_launches,
    load = batch_load,
    load_key = load_key((
        (self.rows, self.max_groups, self.context, self.ratio, self.heads, self.dim, self.tile_groups),
        (self.group_topk, self.cand_topk, self.kept.name(), self.fmts, self.mma, self.batch),
    )),
)]
struct MetalGroupBatch {
    batch: usize,
    rows: usize,
    max_groups: usize,
    tile_groups: usize,
    context: usize,
    ratio: usize,
    heads: usize,
    dim: usize,
    group_topk: usize,
    cand_topk: usize,
    kept: &'static dyn Layout,
    /// `[q, hw, grp]` format codes matching `KvFmt`.
    fmts: [usize; 3],
    mma: bool,
}

fn u32_out(_: &MetalGroupBatch, form: &dyn Stored) -> bool {
    form.name() == "u32"
}

fn batch_accepts(k: &MetalGroupBatch, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_match(k.fmts[0], form),
        1 => form_match(k.fmts[1], form),
        2 => form_match(k.fmts[2], form),
        3 | 4 => form.name() == "u32",
        5 => form.name() == "f32",
        _ => false,
    }
}

fn batch_load(k: &MetalGroupBatch, _: usize) -> Option<Load> {
    let bx = if k.mma {
        k.max_groups.div_ceil(k.tile_groups)
    } else {
        k.max_groups.div_ceil(POOL_THREADS)
    };
    let by = if k.mma { k.rows.div_ceil(2) } else { k.rows };
    let bytes = (by * k.max_groups * k.dim * g_bytes(k.fmts[2])) as f64;
    Some(Load {
        threads: bx.max(1) * by.max(1) * POOL_THREADS,
        group: POOL_THREADS,
        trips: if k.mma {
            k.tile_groups.div_ceil(16) as f64
        } else {
            k.heads as f64
        },
        reads: vec![bytes],
        written: (k.rows * k.cand_topk * 4) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn batch_launches(k: &MetalGroupBatch, step: &Step) -> Vec<Launch> {
    let (kept_mode, kept_param, page_shift, page_mask) =
        kept_params(k.kept, k.context).expect("verified layout");
    let table = step.kept_for(k.kept, true).unwrap_or_else(|| step.read(3));
    let flags = kept_mode | (k.fmts[0] << 2) | (k.fmts[1] << 4) | (k.fmts[2] << 6);
    let score_mode = if k.mma { 0usize } else { 1usize };
    let score_bx = if k.mma {
        k.max_groups.div_ceil(k.tile_groups).max(1)
    } else {
        k.max_groups.div_ceil(POOL_THREADS).max(1)
    };
    let mut out = Vec::new();
    let mut m0 = 0usize;
    while m0 < k.rows {
        let nm = (k.rows - m0).min(k.batch);
        let mk_args = |mode: usize| {
            vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.read(3),
                step.read(4),
                step.read(5),
                step.out(),
                table.clone(),
                Arg::count(mode),
                Arg::count(m0),
                Arg::count(nm),
                Arg::count(k.max_groups),
                Arg::count(k.ratio),
                Arg::count(k.heads),
                Arg::count(k.dim),
                Arg::count(k.group_topk),
                Arg::count(k.cand_topk),
                Arg::count(k.tile_groups),
                Arg::count(kept_param),
                Arg::count(page_shift),
                Arg::count(page_mask),
                Arg::count(flags),
            ]
        };
        out.push(Launch {
            args: mk_args(score_mode),
            shape: Shape::Grid {
                across: score_bx,
                down: if k.mma { nm.div_ceil(2) } else { nm },
                threads: POOL_THREADS,
            },
        });
        out.push(Launch {
            args: mk_args(2),
            shape: Shape::Grid {
                across: nm.max(1),
                down: 1,
                threads: BATCH_THREADS,
            },
        });
        m0 += nm;
    }
    out
}

/// Lowers ragged `Op::GroupIndex` to native Metal kernels.
fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::GroupIndex = tree.site(at)?;
    let ([rk, gk], slots) = site.state?;
    if site.rows.runtime() {
        return None;
    }
    let [q, hw, kv, kg, ape, kn] = site.reads;
    let q_fmt = plain_fmt(plain(tree.node(q).form))?;
    let hw_fmt = plain_fmt(plain(tree.node(hw).form))?;
    let kv_fmt = plain_fmt(plain(tree.node(kv).form))?;
    let kg_fmt = plain_fmt(plain(tree.node(kg).form))?;
    let ape_fmt = plain_fmt(plain(tree.node(ape).form))?;
    let kn_fmt = plain_fmt(plain(tree.node(kn).form))?;
    let g_fmt = k_fmt_idx(tree.group_cache_form(q))?;
    let (kept, context) = tree.kept_layout(gk).map(|(_, l, c)| (l, c))?;
    kept_params(kept, context)?;
    let rows = site.rows.most();
    let ratio = site.cfg.ratio as usize;
    if ratio == 0 || !site.dim.is_multiple_of(ratio) {
        return None;
    }
    let max_groups = (site.context / ratio).max(1);
    let mma = site.heads > 0
        && site.heads.is_multiple_of(16)
        && site.dim == 128
        && (128usize / ratio).is_multiple_of(4);
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let auto_batch = {
        let b = (SCRATCH_FLOATS / max_groups).clamp(1, rows);
        if b >= 2 { (b / 2) * 2 } else { b }
    };
    let batch = rows.clamp(1, tune.score_batch(|| auto_batch));
    let down = batch.div_ceil(2).max(1);
    let auto_tg = max_groups
        .div_ceil(160usize.div_ceil(down).max(1))
        .next_multiple_of(32)
        .clamp(32, 2048);
    let tile_groups = tune.tile_groups(|| auto_tg).next_multiple_of(32).max(32);
    let scratch_len = batch * max_groups;
    let pool = MetalGroupPool {
        seqs: site.seqs,
        keeping: tree.keeping(),
        rows: site.rows,
        context,
        max_groups,
        ratio,
        dim: site.dim,
        rope: site.cfg.rope as usize,
        eps: site.cfg.eps,
        theta: site.cfg.theta,
        kept,
        fmts: [kv_fmt, kg_fmt, ape_fmt, kn_fmt, g_fmt],
    };
    let d0 = Draft::new(
        pool,
        vec![
            Read::Node(kv),
            Read::Node(kg),
            Read::Node(ape),
            Read::Node(kn),
            Read::Node(slots),
            Read::Node(site.positions),
            Read::Kept(gk),
            Read::Kept(rk),
        ],
        scratch_len,
    );
    let sel = MetalGroupBatch {
        batch,
        rows,
        max_groups,
        tile_groups,
        context,
        ratio,
        heads: site.heads,
        dim: site.dim,
        group_topk: site.cfg.group_topk as usize,
        cand_topk: site.cfg.candidate_topk as usize,
        kept,
        fmts: [q_fmt, hw_fmt, g_fmt],
        mma,
    };
    let d1 = Draft::new(
        sel,
        vec![
            Read::Node(q),
            Read::Node(hw),
            Read::Kept(gk),
            Read::Node(slots),
            Read::Node(site.positions),
            Read::Draft(0),
        ],
        site.out(),
    );
    Some(vec![d0, d1])
}

tessera_lower::rule!("group_index_metal", propose, lacks = LACKS);
