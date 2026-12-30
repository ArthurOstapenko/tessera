//! Metal 4 tensor-op dual attention for DeepSeek-V4.1.

use tessera_graph::{Op, Order};
use tessera_lower::{
    Arg, Backend, Draft, Extent, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term,
    Tree,
    form::{BF16_FORM, F32_FORM, Load as Stored, kv_read, plain, writable},
    kept::{Dense, Layout},
    load_key, plan_target,
};

tessera_lower::knob_table! {
    kernel "metal_ds41_dual_tx";
    splits, knob 1..=32, unset;
    split_goal, knob 1..=256, dynamic;
    split_min_keys = 128, knob 32..=4096;
    bk32_min_rows = 64, knob 1..=65536;
    bk32_min_rows = 16, chip "applegpu_g17d";
    bk32_w = 0, knob 0..=4;
    bk32_w = 3, chip "applegpu_g17d";
    bk32_w = 4, rows 256..=u64::MAX, chip "applegpu_g17d";
    bk16_sgs16 = 0, knob 0..=1;
    gh32_max_rows = 1, knob 0..=256;
    cast_q = 1, knob 0..=1;
    sg = 0, knob 0..=1;
}

const DUAL_DIM: usize = 512;
const MERGE_THREADS: usize = 256;
const MERGE_SMEM: usize = 256;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("dual_tx_metal.metal"),
    "\n",
    include_str!("dual_tx_sg.metal")
);
/// Low default guess so Metal 4 prefers tensor dual attention.
const GUESS: f64 = 1.0e-12;

fn plain_bit(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        _ => None,
    }
}

fn kv_fmt_code(form: &dyn Stored) -> Option<usize> {
    match form.name() {
        "f32" => Some(0),
        "bf16" => Some(1),
        "fp8" => Some(2),
        "nvfp4_g16" => Some(3),
        _ => None,
    }
}

fn swa_layout(
    layout: &'static dyn Layout,
    ctx: usize,
    seqs: usize,
) -> Option<(usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        return Some((2, ctx.div_ceil(page), page.trailing_zeros() as usize));
    }
    match layout.name() {
        "ring" | "dense" => Some((0, ctx, 0)),
        "interleaved" => Some((1, seqs, 0)),
        _ => None,
    }
}

fn comp_layout(
    layout: &'static dyn Layout,
    ctx: usize,
    seqs: usize,
) -> Option<(usize, usize, usize)> {
    if let Some(page) = layout.page() {
        if !page.is_power_of_two() {
            return None;
        }
        return Some((3, ctx.div_ceil(page), page.trailing_zeros() as usize));
    }
    match layout.name() {
        "dense" => Some((0, ctx, 0)),
        "interleaved" => Some((1, seqs, 0)),
        "ring" => Some((2, ctx, 0)),
        _ => None,
    }
}

type CompCache = (
    &'static dyn Layout,
    usize,
    bool,
    Read,
    Option<Read>,
    &'static dyn Stored,
);

fn resolve_comp(tree: &Tree, id: T) -> Option<CompCache> {
    let node = tree.node(id);
    let (ki, read, dep, form) = match node.term {
        Term::Op(Op::Append(ki)) => (ki, Read::Node(id), None, kv_read(node.form)),
        Term::Op(Op::CacheComp(c)) => (
            c.kept,
            Read::Kept(c.kept),
            Some(Read::Node(id)),
            kv_read(tree.kept_row_form(c.kept)),
        ),
        _ => return None,
    };
    let (_, layout, ctx) = tree.kept_layout(ki)?;
    Some((layout, ctx, tree.is_sparse_kept(ki), read, dep, form))
}

fn split_keys(tune: Tune<'_>, rows: usize, hgroups: usize, seen: usize, bk: usize) -> usize {
    if let Some(s) = tune.splits() {
        return s.clamp(1, 32);
    }
    if seen < tune.split_min_keys() {
        return 1;
    }
    let max_splits = (seen / (2 * bk)).clamp(1, 32);
    let groups = (rows * hgroups).max(1);
    let goal = tune.split_goal(|| if seen >= 512 { 80 } else { 64 });
    goal.div_ceil(groups).clamp(1, max_splits)
}

#[derive(Clone, Copy, Debug)]
struct DualTxSpec {
    ragged: bool,
    has_dep: bool,
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    heads: usize,
    splits: usize,
    window: usize,
    ratio: usize,
    id_stride: usize,
    topk: usize,
    cd: usize,
    scale: f32,
    swa_mode: usize,
    swa_param: usize,
    swa_pshift: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    comp_mode: usize,
    comp_param: usize,
    comp_pshift: usize,
    comp_kept: &'static dyn Layout,
    comp_sparse: bool,
    group_heads: usize,
    bk: usize,
    threads: usize,
    smem: usize,
    q_form: &'static dyn Stored,
    swa_form: &'static dyn Stored,
    comp_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
    sinks_form: &'static dyn Stored,
    entry: &'static str,
}

impl DualTxSpec {
    fn hgroups(&self) -> usize {
        self.heads.div_ceil(self.group_heads)
    }

    fn seen(&self) -> usize {
        (self.window + self.topk).max(1)
    }

    fn written(&self) -> &'static dyn Stored {
        if self.splits > 1 {
            F32_FORM
        } else {
            self.out_form
        }
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_ds41_dual_tx",
    sizes = [self.0.seqs, self.0.total_rows.most(), self.0.heads, DUAL_DIM, self.0.seen(), self.0.splits, self.0.group_heads, self.0.bk],
    work = self.0.total_rows.most() * self.0.heads * self.0.seen() * DUAL_DIM,
    guess = GUESS,
    accepts = da_accepts,
    emits = da_emits,
    needs = da_needs(&self.0),
    order = Order::PerConfig,
    source = Source::metal(SOURCE, self.0.entry),
    launches = da_launches,
    load = da_load,
    load_key = da_key(&self.0),
)]
struct MetalDualTx(DualTxSpec);

fn da_key(s: &DualTxSpec) -> u64 {
    load_key((
        (
            s.ragged,
            s.has_dep,
            s.seqs,
            s.total_rows,
            s.live_ctx,
            s.heads,
            s.splits,
            s.window,
            s.ratio,
            s.id_stride,
            s.topk,
            s.cd,
        ),
        (
            s.swa_mode,
            s.swa_param,
            s.swa_pshift,
            s.swa_sparse,
            s.comp_mode,
            s.comp_param,
            s.comp_pshift,
            s.comp_sparse,
            s.group_heads,
            s.bk,
            s.entry,
        ),
        (
            s.swa_kept.name(),
            s.comp_kept.name(),
            s.q_form.name(),
            s.swa_form.name(),
            s.comp_form.name(),
            s.out_form.name(),
            s.sinks_form.name(),
        ),
    ))
}

fn da_accepts(k: &MetalDualTx, input: usize, form: &dyn Stored) -> bool {
    let s = &k.0;
    let dep_i = 5 + 2 * usize::from(s.ragged);
    match input {
        0 => form.name() == s.q_form.name(),
        1 => form.name() == s.swa_form.name(),
        2 => form.name() == s.comp_form.name(),
        3 => form.name() == "u32",
        4 => form.name() == s.sinks_form.name(),
        5 | 6 if s.ragged => form.name() == "u32",
        i if s.has_dep && i == dep_i => plain_bit(form).is_some(),
        _ => false,
    }
}

fn da_emits(k: &MetalDualTx, form: &dyn Stored) -> bool {
    form.name() == k.0.written().name()
}

fn tx_needs(threads: usize, smem: usize) -> Needs {
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(threads, smem)
    }
}

fn da_needs(s: &DualTxSpec) -> Needs {
    tx_needs(s.threads, s.smem)
}

fn da_load(k: &MetalDualTx, _: usize) -> Option<Load> {
    let s = &k.0;
    let rows = s.total_rows.most().max(1);
    let hgroups = s.hgroups();
    let groups = rows * hgroups * s.splits;
    let q_bytes = s.q_form.bytes(rows * s.heads * DUAL_DIM) as f64;
    let swa_bytes = s.swa_form.bytes(rows * hgroups * s.window * DUAL_DIM) as f64;
    let comp_bytes = s.comp_form.bytes(rows * hgroups * s.topk * DUAL_DIM) as f64;
    let out_bytes = if s.splits == 1 {
        s.out_form.bytes(rows * s.heads * DUAL_DIM) as f64
    } else {
        (4 * rows * s.heads * s.splits * (DUAL_DIM + 2)) as f64
    };
    let flops = (4 * s.group_heads * s.bk * DUAL_DIM / s.threads) as f64;
    let mut load = Load {
        threads: groups * s.threads,
        group: s.threads,
        trips: s.seen().div_ceil(s.bk * s.splits) as f64,
        reads: vec![swa_bytes + comp_bytes, q_bytes],
        written: out_bytes,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.tensor_flops = flops;
    Some(load)
}

fn da_launches(k: &MetalDualTx, step: &Step) -> Vec<Launch> {
    let s = &k.0;
    let swa_pt = if s.ragged && s.swa_mode == 2 {
        step.kept_for(s.swa_kept, !s.swa_sparse)
            .unwrap_or_else(|| step.read(3))
    } else {
        step.read(3)
    };
    let comp_pt = if s.ragged && s.comp_mode == 3 {
        step.kept_for(s.comp_kept, !s.comp_sparse)
            .unwrap_or_else(|| step.read(3))
    } else {
        step.read(3)
    };
    let q_b = plain_bit(s.q_form).expect("verified q_form");
    let swa_f = kv_fmt_code(s.swa_form).expect("verified swa_form");
    let comp_f = kv_fmt_code(s.comp_form).expect("verified comp_form");
    let out_b = if s.splits > 1 {
        0
    } else {
        plain_bit(s.out_form).expect("verified out_form")
    };
    let sinks_b = plain_bit(s.sinks_form).expect("verified sinks_form");
    let flags = s.swa_mode
        | (s.comp_mode << 2)
        | (usize::from(s.ragged) << 4)
        | (q_b << 5)
        | (swa_f << 6)
        | (comp_f << 8)
        | (out_b << 10)
        | (sinks_b << 11);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        if s.ragged { step.read(5) } else { step.read(3) },
        if s.ragged { step.read(6) } else { step.read(3) },
        swa_pt,
        comp_pt,
        step.out(),
        Arg::value(&s.scale),
        Arg::count(s.seqs),
        Arg::size(s.total_rows),
        Arg::size(s.live_ctx),
        Arg::count(s.heads),
        Arg::count(s.splits),
        Arg::count(s.window),
        Arg::count(s.ratio),
        Arg::count(s.id_stride),
        Arg::count(s.topk),
        Arg::count(s.cd),
        Arg::count(s.swa_param),
        Arg::count(s.swa_pshift),
        Arg::count(s.comp_param),
        Arg::count(s.comp_pshift),
        Arg::count(flags),
    ];
    let shape = Shape::Grid {
        across: s.total_rows.most().max(1) * s.hgroups(),
        down: s.splits,
        threads: s.threads,
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_ds41_dual_tx_merge",
    source = Source::metal(SOURCE, "dual_tx_merge"),
    order = Order::PerConfig,
    sizes = [self.lists.most(), self.splits, DUAL_DIM],
    work = self.lists.most() * self.splits * DUAL_DIM,
    guess = GUESS,
    accepts = merge_accepts,
    emits = merge_emits,
    needs = merge_needs(),
    load = merge_load,
    launches = merge_launches,
    load_key = load_key((self.lists, self.splits, self.out_form.name())),
)]
struct MetalDualTxMerge {
    lists: Extent,
    splits: usize,
    out_form: &'static dyn Stored,
}

fn merge_accepts(_: &MetalDualTxMerge, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn merge_emits(m: &MetalDualTxMerge, form: &dyn Stored) -> bool {
    form.name() == m.out_form.name()
}

fn merge_needs() -> Needs {
    tx_needs(MERGE_THREADS, MERGE_SMEM)
}

fn merge_load(m: &MetalDualTxMerge, _: usize) -> Option<Load> {
    let lists = m.lists.most().max(1);
    let part = 4 * lists * m.splits * (DUAL_DIM + 2);
    let out = m.out_form.bytes(lists * DUAL_DIM);
    Some(Load {
        threads: lists * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: m.splits as f64,
        reads: vec![part as f64],
        written: out as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn merge_launches(m: &MetalDualTxMerge, step: &Step) -> Vec<Launch> {
    let out_b = plain_bit(m.out_form).expect("verified out_form");
    let args = vec![
        step.read(0),
        step.out(),
        Arg::size(m.lists),
        Arg::count(m.splits),
        Arg::count(out_b),
    ];
    let shape = Shape::Grid {
        across: m.lists.most().max(1),
        down: 1,
        threads: MERGE_THREADS,
    };
    vec![Launch { args, shape }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_ds41_dual_tx_cast",
    source = Source::metal(SOURCE, "dual_tx_cast"),
    order = Order::PerConfig,
    sizes = [self.total_rows.most(), self.heads, DUAL_DIM],
    work = self.total_rows.most() * self.heads * DUAL_DIM,
    guess = GUESS,
    accepts = cast_accepts,
    emits = cast_emits,
    needs = cast_needs(),
    load = cast_load,
    launches = cast_launches,
    load_key = load_key((self.total_rows, self.heads)),
)]
struct MetalDualTxCast {
    total_rows: Extent,
    heads: usize,
}

fn cast_accepts(_: &MetalDualTxCast, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn cast_emits(_: &MetalDualTxCast, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn cast_needs() -> Needs {
    tx_needs(MERGE_THREADS, 0)
}

fn cast_load(c: &MetalDualTxCast, _: usize) -> Option<Load> {
    let n = c.total_rows.most().max(1) * c.heads * DUAL_DIM;
    let n4 = n / 4;
    Some(Load {
        threads: n4.div_ceil(MERGE_THREADS) * MERGE_THREADS,
        group: MERGE_THREADS,
        trips: 1.0,
        reads: vec![(4 * n) as f64],
        written: (2 * n) as f64,
        flight: 128.0,
        ..Load::default()
    })
}

fn cast_launches(c: &MetalDualTxCast, step: &Step) -> Vec<Launch> {
    let n4 = c.total_rows.most().max(1) * c.heads * (DUAL_DIM / 4);
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::size(c.total_rows),
            Arg::count(c.heads),
        ],
        shape: Shape::Grid {
            across: n4.div_ceil(MERGE_THREADS).max(1),
            down: 1,
            threads: MERGE_THREADS,
        },
    }]
}

struct ParsedSite {
    seqs: usize,
    total_rows: Extent,
    live_ctx: Extent,
    heads: usize,
    dim: usize,
    cd: usize,
    swa_mode: usize,
    swa_param: usize,
    swa_pshift: usize,
    swa_kept: &'static dyn Layout,
    swa_sparse: bool,
    swa_form: &'static dyn Stored,
    comp_mode: usize,
    comp_param: usize,
    comp_pshift: usize,
    comp_kept: &'static dyn Layout,
    comp_sparse: bool,
    comp_read: Read,
    dep: Option<Read>,
    comp_form: &'static dyn Stored,
}

fn parse_ragged(tree: &Tree, q: T, swa: T, comp: T) -> Option<ParsedSite> {
    let &[_, heads, dim] = &tree.node(q).shape[..] else {
        return None;
    };
    let sn = tree.node(swa);
    let &[seqs, _, _, _] = &sn.shape[..] else {
        return None;
    };
    let Term::Op(Op::Append(swa_i)) = sn.term else {
        return None;
    };
    let (_, swa_kept, swa_ctx) = tree.kept_layout(swa_i)?;
    let swa_form = kv_read(sn.form);
    kv_fmt_code(swa_form)?;
    let (swa_mode, swa_param, swa_pshift) = swa_layout(swa_kept, swa_ctx, seqs)?;
    let &[_, _, cd] = &tree.node(comp).shape[..] else {
        return None;
    };
    let (comp_kept, comp_ctx, comp_sparse, comp_read, dep, comp_form) = resolve_comp(tree, comp)?;
    kv_fmt_code(comp_form)?;
    let (comp_mode, comp_param, comp_pshift) = comp_layout(comp_kept, comp_ctx, seqs)?;
    Some(ParsedSite {
        seqs,
        total_rows: tree.node(q).extents[0],
        live_ctx: sn.extents[1],
        heads,
        dim,
        cd,
        swa_mode,
        swa_param,
        swa_pshift,
        swa_kept,
        swa_sparse: tree.is_sparse_kept(swa_i),
        swa_form,
        comp_mode,
        comp_param,
        comp_pshift,
        comp_kept,
        comp_sparse,
        comp_read,
        dep,
        comp_form,
    })
}

fn parse_dense(tree: &Tree, q: T, swa: T, comp: T) -> Option<ParsedSite> {
    let qn = tree.node(q);
    if qn.extents[0].runtime() {
        return None;
    }
    let &[seqs, ctx, heads, dim] = &qn.shape[..] else {
        return None;
    };
    let swa_form = kv_read(tree.node(swa).form);
    let comp_form = kv_read(tree.node(comp).form);
    kv_fmt_code(swa_form)?;
    kv_fmt_code(comp_form)?;
    Some(ParsedSite {
        seqs,
        total_rows: Extent::Fixed(seqs * qn.extents[1].most()),
        live_ctx: qn.extents[1],
        heads,
        dim,
        cd: dim,
        swa_mode: 0,
        swa_param: ctx,
        swa_pshift: 0,
        swa_kept: &Dense,
        swa_sparse: false,
        swa_form,
        comp_mode: 0,
        comp_param: ctx,
        comp_pshift: 0,
        comp_kept: &Dense,
        comp_sparse: false,
        comp_read: Read::Node(comp),
        dep: None,
        comp_form,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    let Term::Op(Op::DualAttend(cfg)) = &node.term else {
        return None;
    };
    if cfg.no_sinks {
        return None;
    }
    let [q, swa, comp, ids, sinks] = [
        node.args[0],
        node.args[1],
        node.args[2],
        node.args[3],
        node.args[4],
    ];
    let q_form = plain(tree.node(q).form);
    let out_form = writable(node.form);
    let sinks_form = plain(tree.node(sinks).form);
    plain_bit(q_form)?;
    plain_bit(out_form)?;
    plain_bit(sinks_form)?;
    let id_stride = *tree.node(ids).shape.last()?;
    let topk = match cfg.topk {
        0 => id_stride,
        k => (k as usize).min(id_stride),
    };
    let site = if cfg.ragged {
        parse_ragged(tree, q, swa, comp)?
    } else {
        parse_dense(tree, q, swa, comp)?
    };
    let rows = site.total_rows.most();
    if site.dim != DUAL_DIM
        || site.heads == 0
        || site.seqs == 0
        || rows == 0
        || cfg.ratio == 0
        || !site.cd.is_multiple_of(8)
        || (site.comp_form.name() == "nvfp4_g16" && !site.cd.is_multiple_of(16))
        || (cfg.ragged && (site.swa_param == 0 || site.comp_param == 0))
    {
        return None;
    }
    let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
    let seen = (cfg.window as usize + topk).max(1);
    let narrow_kv = matches!(site.swa_form.name(), "bf16" | "fp8" | "nvfp4_g16")
        && matches!(site.comp_form.name(), "bf16" | "fp8" | "nvfp4_g16");
    let (group_heads, bk, threads, smem, entry, splits) =
        if site.heads <= 32 || rows <= tune.gh32_max_rows() {
            let s = split_keys(tune, rows, site.heads.div_ceil(32), seen, 16);
            (32, 16, 256, 19_456, "dual_tx_32_bk16", s)
        } else if rows >= tune.bk32_min_rows() {
            if tune.sg() != 0 && site.heads.is_multiple_of(64) {
                let s = split_keys(tune, rows, site.heads.div_ceil(64), seen, 64);
                let e = match (site.swa_form.name(), site.comp_form.name()) {
                    ("bf16", "bf16") => "dual_tx_sg",
                    ("fp8", "fp8") => "dual_tx_sg_fp8",
                    ("nvfp4_g16", "nvfp4_g16") => "dual_tx_sg_nvfp4",
                    _ => "dual_tx_sg_f32",
                };
                (64, 256, 512, 24_576, e, s)
            } else {
                match tune.bk32_w() {
                    4 => {
                        let s = split_keys(tune, rows, site.heads.div_ceil(64), seen, 64);
                        (64, 64, 512, 27_152, "dual_tx_64_bk64_u16", s)
                    }
                    3 if narrow_kv => {
                        let s = split_keys(tune, rows, site.heads.div_ceil(32), seen, 64);
                        (32, 64, 512, 30_864, "dual_tx_32_bk64", s)
                    }
                    w => {
                        let (t, sm, e) = match w {
                            1 => (1024, 30_720, "dual_tx_64_bk32w"),
                            2 | 3 => (1024, 30_720, "dual_tx_64_bk32r"),
                            _ => (512, 26_624, "dual_tx_64_bk32"),
                        };
                        let s = split_keys(tune, rows, site.heads.div_ceil(64), seen, 32);
                        (64, 32, t, sm, e, s)
                    }
                }
            }
        } else if tune.bk16_sgs16() != 0 {
            let s = split_keys(tune, rows, site.heads.div_ceil(64), seen, 16);
            (64, 16, 512, 22_016, "dual_tx_64_bk16w", s)
        } else {
            let s = split_keys(tune, rows, site.heads.div_ceil(64), seen, 16);
            (64, 16, 256, 22_016, "dual_tx_64_bk16", s)
        };
    let fused_q = splits == 1
        && matches!(
            entry,
            "dual_tx_32_bk64"
                | "dual_tx_64_bk64_u16"
                | "dual_tx_sg"
                | "dual_tx_sg_fp8"
                | "dual_tx_sg_nvfp4"
                | "dual_tx_sg_f32"
        );
    let cast_q = !fused_q && tune.cast_q() != 0 && q_form.name() == "f32";

    let mut reads = vec![
        Read::Node(q),
        Read::Node(swa),
        site.comp_read,
        Read::Node(ids),
        Read::Node(sinks),
    ];
    if cfg.ragged {
        reads.push(Read::Node(node.args[5]));
        reads.push(Read::Node(node.args[6]));
    }
    if let Some(d) = site.dep {
        reads.push(d);
    }

    let mut spec = DualTxSpec {
        ragged: cfg.ragged,
        has_dep: site.dep.is_some(),
        seqs: site.seqs,
        total_rows: site.total_rows,
        live_ctx: site.live_ctx,
        heads: site.heads,
        splits,
        window: cfg.window as usize,
        ratio: cfg.ratio as usize,
        id_stride,
        topk,
        cd: site.cd,
        scale: cfg.scale,
        swa_mode: site.swa_mode,
        swa_param: site.swa_param,
        swa_pshift: site.swa_pshift,
        swa_kept: site.swa_kept,
        swa_sparse: site.swa_sparse,
        comp_mode: site.comp_mode,
        comp_param: site.comp_param,
        comp_pshift: site.comp_pshift,
        comp_kept: site.comp_kept,
        comp_sparse: site.comp_sparse,
        group_heads,
        bk,
        threads,
        smem,
        q_form,
        swa_form: site.swa_form,
        comp_form: site.comp_form,
        out_form,
        sinks_form,
        entry,
    };

    let lists = rows * site.heads;
    let out_len = lists * DUAL_DIM;
    let mut drafts = Vec::with_capacity(3);
    let body_idx = if cast_q {
        let q_len = lists * DUAL_DIM;
        drafts.push(Draft::new(
            MetalDualTxCast {
                total_rows: site.total_rows,
                heads: site.heads,
            },
            [Read::Node(q)],
            q_len / 2,
        ));
        reads[0] = Read::Draft(0);
        spec.q_form = BF16_FORM;
        1
    } else {
        0
    };
    if splits == 1 {
        drafts.push(Draft::new(MetalDualTx(spec), reads, out_len));
    } else {
        let part_len = lists * splits * (DUAL_DIM + 2);
        let merge = MetalDualTxMerge {
            lists: site.total_rows.times(site.heads),
            splits,
            out_form,
        };
        drafts.push(Draft::new(MetalDualTx(spec), reads, part_len));
        drafts.push(Draft::new(merge, [Read::Draft(body_idx)], out_len));
    }
    Some(drafts)
}

tessera_lower::rule!("metal_ds41_dual_tx", propose, lacks = LACKS);
