//! Native Metal block-quantized matmul decode for small batches.

use tessera_graph::{Op, Order};
use tessera_lower::Backend;
use tessera_lower::form::Load as Stored;
use tessera_lower::names;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Term, Tree,
};

const THREADS: usize = 128;
const TILE_ROWS: usize = 4;
const SMALL_N: usize = 2048;
const LUT_SMEM: usize = 256 * 2;
const MMA_SMEM: usize = (8 * 36 + 64 * 36) * 4;
const SPLIT_K_MIN_K: usize = 2048;
const SPLIT_K_MIN_BLOCKS: usize = 8;
const SPLIT_K_MAX_TILES: usize = 96;
const SPLIT_K_GOAL_TGS: usize = 512;
const SPLIT_K_MAX: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();
const SOURCE: &str = concat!(
    include_str!("../rocmfpx.metal"),
    include_str!("../mxfp4.metal"),
    include_str!("../mx8_metal.metal"),
    include_str!("block_metal.metal")
);
const GUESS: f64 = 1.0e-13;

tessera_lower::knob_table! {
    kernel "block_metal" as BlockKnobs;
    small_n = SMALL_N, knob 128..=8192;
    splits, knob 1..=32, unset;
    split_min_k = SPLIT_K_MIN_K, knob 256..=16384;
    min_kblocks = SPLIT_K_MIN_BLOCKS, knob 1..=64;
    max_ntiles, knob 1..=2048, dynamic;
    lo_max_ntiles, knob 1..=2048, dynamic;
    goal_tgs, knob 1..=4096, dynamic;
    max_splits = SPLIT_K_MAX, knob 1..=32;
    mx_small_n = 16384, knob 128..=65536;
    mx_cols, knob 0..=4, dynamic;
    q8_mx, knob 0..=1, dynamic;
    q8_splits = 4, knob 1..=32;
    q8_min_rows, knob 1..=64, dynamic;
    int4_mx, knob 0..=1, dynamic;
    int4_splits = 4, knob 1..=32;
    reduce_mode = 0, knob 0..=2;
    reduce_mode = 2, chip "applegpu_g17d";
}

macro_rules! bm_entries {
    ($p:literal) => {
        names!([$p] "_m1" "_m2" "_m3" "_m4" "_m5" "_m6" "_m7" "_m8")
    };
}

macro_rules! mx_table {
    ($p:literal) => {
        MxEntries {
            lo_c1: names!([$p] "_m1_c1" "_m2_c1" "_m3_c1" "_m4_c1"),
            lo_c2: names!([$p] "_m1_c2" "_m2_c2" "_m3_c2" "_m4_c2"),
            lo_c4: names!([$p] "_m1" "_m2" "_m3" "_m4"),
            sk_c1: names!([$p] "_m1_c1_sk" "_m2_c1_sk" "_m3_c1_sk" "_m4_c1_sk"),
            sk_c2: names!([$p] "_m1_c2_sk" "_m2_c2_sk" "_m3_c2_sk" "_m4_c2_sk"),
            sk_c4: names!([$p] "_m1_sk" "_m2_sk" "_m3_sk" "_m4_sk"),
            hi_c2: names!([$p] "_m5" "_m6" "_m7" "_m8"),
            hi_c4: names!([$p] "_m5_c4" "_m6_c4" "_m7_c4" "_m8_c4"),
        }
    };
}

struct MxEntries {
    lo_c1: [&'static str; 4],
    lo_c2: [&'static str; 4],
    lo_c4: [&'static str; 4],
    sk_c1: [&'static str; 4],
    sk_c2: [&'static str; 4],
    sk_c4: [&'static str; 4],
    hi_c2: [&'static str; 4],
    hi_c4: [&'static str; 4],
}

const MXFP8: MxEntries = mx_table!("bm_mxfp8");
const MXINT8: MxEntries = mx_table!("bm_mxint8");
const Q8_MX: MxEntries = mx_table!("bm_q8_0_mx");
const INT4_MX: MxEntries = mx_table!("bm_int4_g32_mx");

const ENTRIES: &[(&str, [&str; 8], Option<&str>)] = &[
    ("mxfp4", bm_entries!("bm_mxfp4"), None),
    ("q8_0", bm_entries!("bm_q8_0"), None),
    (
        "int4_g32",
        bm_entries!("bm_int4_g32"),
        Some("bm_int4_g32_m1_c2"),
    ),
    ("q4_0", bm_entries!("bm_q4_0"), Some("bm_q4_0_m1_c2")),
    ("rocmfp4", bm_entries!("bm_rocmfp4"), None),
    ("rocmfp4_fast", bm_entries!("bm_rocmfp4_fast"), None),
    ("rocmfp2", bm_entries!("bm_rocmfp2"), None),
    ("fp8_g128", bm_entries!("bm_fp8_g128"), None),
];

fn mx_entries(form: &str, cfg: BlockKnobs<'_>, g17: bool) -> Option<&'static MxEntries> {
    match form {
        "mxfp8" => Some(&MXFP8),
        "mxint8" => Some(&MXINT8),
        "q8_0" if cfg.q8_mx(|| usize::from(g17)) == 1 => Some(&Q8_MX),
        "int4_g32" if cfg.int4_mx(|| usize::from(g17)) == 1 => Some(&INT4_MX),
        _ => None,
    }
}

fn block_elems(form: &str) -> usize {
    if form == "fp8_g128" { 128 } else { 32 }
}

fn lut_smem(form: &str) -> usize {
    LUT_SMEM * usize::from(form == "fp8_g128")
}

fn uses_split_k(m: usize) -> bool {
    (5..=8).contains(&m)
}

fn mx_nc(m: usize, n: usize, cfg: BlockKnobs<'_>, g17: bool) -> Option<usize> {
    let forced = cfg.mx_cols(|| if g17 { 0 } else { 4 });
    if !matches!(forced, 0 | 1 | 2 | 4) {
        return None;
    }
    if m > 8 {
        return (forced == 0 || forced == 4).then_some(4);
    }
    if (5..=8).contains(&m) {
        return match forced {
            0 => Some(2),
            2 | 4 => Some(forced),
            _ => None,
        };
    }
    if forced != 0 {
        return Some(forced);
    }
    Some(if n <= cfg.mx_small_n() {
        if m == 1 { 1 } else { 2 }
    } else {
        4
    })
}

/// Splits along `k`. `cols` is set for MX.
fn split_k(
    form: &str,
    [m, n, k]: [usize; 3],
    cols: Option<usize>,
    cfg: BlockKnobs<'_>,
    g17: bool,
    units: usize,
) -> usize {
    let mx_lo = cols.is_some() && (1..=4).contains(&m);
    if !uses_split_k(m) && !mx_lo {
        return 1;
    }
    // A forced split holds even past the block count.
    if let Some(forced) = cfg.splits() {
        return forced;
    }
    let blocks = (k / block_elems(form)).max(1);
    let n_tiles = n.div_ceil(cols.unwrap_or(32));
    let g17_u = crate::g17_units(units);
    let max_ntiles = if mx_lo {
        cfg.lo_max_ntiles(|| {
            if g17 {
                (g17_u * 64 / 10).clamp(64, 2048)
            } else {
                16
            }
        })
    } else {
        cfg.max_ntiles(|| {
            if g17 {
                (g17_u * 96 / 10).clamp(64, 2048)
            } else {
                SPLIT_K_MAX_TILES
            }
        })
    };
    if k < cfg.split_min_k() {
        return 1;
    }
    let max_by_k = blocks / cfg.min_kblocks();
    if cols.is_some() {
        match form {
            "q8_0" => return cfg.q8_splits().min(max_by_k).max(1),
            "int4_g32" if n > cfg.mx_small_n() => return 1,
            "int4_g32" => return cfg.int4_splits().min(max_by_k).max(1),
            _ => {}
        }
    }
    if n_tiles > max_ntiles {
        return 1;
    }
    let goal = cfg.goal_tgs(|| {
        if g17 {
            (g17_u * 128 / 10).clamp(128, 4096)
        } else {
            SPLIT_K_GOAL_TGS
        }
    });
    goal.div_ceil(n_tiles)
        .min(cfg.max_splits())
        .min(max_by_k)
        .max(1)
}

fn cols_per_tg(form: &str, m: usize, n: usize, small_n: usize) -> usize {
    if uses_split_k(m) {
        return 64;
    }
    match form {
        "int4_g32" | "q4_0" if m == 1 && n <= small_n => 8,
        "int4_g32" | "q4_0" if m == 1 => 32,
        _ => 16,
    }
}

fn row_tiles(m: usize) -> usize {
    if uses_split_k(m) {
        1
    } else {
        m.div_ceil(TILE_ROWS)
    }
}

fn mx_entry(tbl: &MxEntries, m: usize, nc: usize, splits: usize) -> &'static str {
    if m > 8 {
        return tbl.lo_c4[3];
    }
    if m >= 5 {
        let i = m - 5;
        return if nc == 4 { tbl.hi_c4[i] } else { tbl.hi_c2[i] };
    }
    let i = m - 1;
    match (splits > 1, nc) {
        (true, 1) => tbl.sk_c1[i],
        (true, 2) => tbl.sk_c2[i],
        (true, _) => tbl.sk_c4[i],
        (false, 1) => tbl.lo_c1[i],
        (false, 2) => tbl.lo_c2[i],
        (false, _) => tbl.lo_c4[i],
    }
}

fn entry(form: &str, m: usize, n: usize, small_n: usize) -> Option<&'static str> {
    let (_, names, small_m1) = ENTRIES.iter().find(|(name, _, _)| *name == form)?;
    if m == 1
        && n <= small_n
        && let Some(ent) = small_m1
    {
        return Some(ent);
    }
    let idx = if m <= 8 { m.checked_sub(1)? } else { 3 };
    Some(names[idx])
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("block_metal"),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = if self.m <= 8 { GUESS } else { tessera_lower::GUESS },
    accepts = form.name() == if input == 1 { self.form.name() } else { "f32" },
    emits = tessera_linear::f32_only,
    needs = metal_needs(self.mma, lut_smem(self.form.name())),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, self.entry),
    launches = launches,
    load = load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.splits, self.cols, self.priced, self.entry,
    )),
)]
struct BlockMetal {
    m: usize,
    n: usize,
    k: usize,
    splits: usize,
    cols: usize,
    mma: bool,
    priced: bool,
    form: &'static dyn Stored,
    entry: &'static str,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "block_metal_reduce",
    sizes = [self.m, self.n, self.splits],
    work = self.m * self.n * self.splits,
    guess = GUESS,
    accepts = form.name() == "f32",
    emits = form.name() == if self.y_bf16 { "bf16" } else { "f32" },
    needs = Needs::metal(reduce_threads(self), 0),
    order = Order::PerConfig,
    source = tessera_lower::Source::metal(SOURCE, reduce_entry(self)),
    launches = reduce_launches,
    load = reduce_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.splits, self.post, self.cap_bits, self.mode, self.y_bf16,
    )),
)]
struct BlockMetalReduce {
    m: usize,
    n: usize,
    splits: usize,
    post: u32,
    cap_bits: u32,
    mode: u8,
    y_bf16: bool,
}

fn reduce_scalar(r: &BlockMetalReduce) -> bool {
    r.mode == 2 && r.m * r.n <= 65_536
}

fn reduce_entry(r: &BlockMetalReduce) -> &'static str {
    if reduce_scalar(r) {
        "bm_reduce_f1"
    } else {
        "bm_reduce"
    }
}

fn reduce_threads(r: &BlockMetalReduce) -> usize {
    let total = r.m * r.n;
    if r.mode == 1 {
        if total <= 32_768 {
            32
        } else if total <= 65_536 {
            64
        } else {
            THREADS
        }
    } else if reduce_scalar(r) && total <= 4_096 {
        32
    } else {
        THREADS
    }
}

fn reduce_items(r: &BlockMetalReduce) -> usize {
    let total = r.m * r.n;
    if reduce_scalar(r) {
        total
    } else {
        total.div_ceil(4)
    }
}

pub(crate) fn reduce_mode(tree: &Tree, rows: usize) -> u8 {
    BlockKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, rows)).reduce_mode() as u8
}

pub(crate) fn reduce_post_draft(
    m: usize,
    n: usize,
    splits: usize,
    read: Read,
    post: u32,
    cap: f32,
    y_bf16: bool,
) -> Draft {
    reduce_mode_draft([m, n, splits], read, (post, cap), 0, y_bf16)
}

/// Reduces split-K partial sums with optional post-op.
pub fn reduce_mode_draft(
    shape: [usize; 3],
    read: Read,
    post: (u32, f32),
    mode: u8,
    y_bf16: bool,
) -> Draft {
    let [m, n, splits] = shape;
    Draft::new(
        BlockMetalReduce {
            m,
            n,
            splits,
            post: post.0,
            cap_bits: post.1.to_bits(),
            mode,
            y_bf16,
        },
        [read],
        m * n,
    )
}

fn reduce_load(r: &BlockMetalReduce, _: usize) -> Option<Load> {
    let total = r.m * r.n;
    let tg = reduce_threads(r);
    let out_bytes = if r.y_bf16 { 2 } else { 4 };
    Some(Load {
        threads: reduce_items(r).div_ceil(tg) * tg,
        group: tg,
        trips: r.splits as f64,
        reads: vec![(4 * r.splits * total) as f64],
        written: (out_bytes * total) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn reduce_launches(r: &BlockMetalReduce, step: &Step) -> Vec<Launch> {
    let total = r.m * r.n;
    let tg = reduce_threads(r);
    let cap = f32::from_bits(r.cap_bits);
    let post = r.post | (u32::from(r.y_bf16) << 2);
    let mut args = vec![step.read(0), step.out()];
    args.extend([total, r.splits].map(Arg::count));
    args.extend([Arg::value(&post), Arg::value(&cap)]);
    let shape = Shape::grid((reduce_items(r).div_ceil(tg), 1), tg);
    vec![Launch { args, shape }]
}

fn metal_needs(mma: bool, lut: usize) -> Needs {
    Needs {
        tile: mma,
        ..Needs::metal(THREADS, if mma { MMA_SMEM } else { 0 } + lut)
    }
}

fn load(b: &BlockMetal, _: usize) -> Option<Load> {
    let rtiles = row_tiles(b.m);
    let down = if b.splits > 1 { b.splits } else { rtiles };
    let groups = b.n.div_ceil(b.cols) * down;
    let smem = if b.mma { MMA_SMEM } else { 0 } + lut_smem(b.form.name());
    let mut l = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: b.k.div_ceil(256 * b.splits) as f64,
        // Weights streamed once per row tile plus activation reads.
        reads: vec![
            (b.form.bytes(b.n * b.k) * rtiles) as f64,
            (b.m * b.k * 4) as f64,
        ],
        written: (4 * b.splits * b.m * b.n) as f64,
        flight: 512.0,
        group_bytes: smem as f64,
        ..Load::default()
    };
    // Thirty-two lanes read contiguous 256-element stretches.
    l.trip.fresh = 1.0;
    if b.priced {
        if b.m <= 8 {
            l.trip.float = (3 * b.m * b.cols * 256 / (4 * THREADS)) as f64;
            l.trip.held = 16.0;
        } else {
            let blks = 256 / block_elems(b.form.name());
            l.reads[1] *= b.n.div_ceil(b.cols) as f64;
            l.trip.float = (2 * TILE_ROWS * b.cols * 256 / THREADS) as f64;
            l.trip.decode = (4 * b.cols * 256 / THREADS) as f64;
            if !matches!(b.form.name(), "mxint8" | "q8_0") {
                l.trip.shared = (b.cols * 256 / THREADS) as f64;
            }
            l.trip.loads = (blks * (TILE_ROWS + b.cols / 4)) as f64;
            l.trip.held = 16.0;
        }
    }
    Some(l)
}

fn launches(b: &BlockMetal, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([b.m, b.n, b.k].map(Arg::count));
    if uses_split_k(b.m) || b.splits > 1 {
        args.push(Arg::count(b.splits));
    }
    let rtiles = row_tiles(b.m);
    let down = if b.splits > 1 { b.splits } else { rtiles };
    let shape = Shape::grid((b.n.div_ceil(b.cols), down), THREADS);
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Op(Op::Matmul) || node.form.name() != "f32" {
        return None;
    }
    let (x, w) = (node.args[0], node.args[1]);
    if tree.node(x).form.name() != "f32" {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    let w_read = match &tree.node(w).term {
        Term::Op(Op::View(tessera_graph::View::Slice {
            axis: 0,
            start: tessera_graph::DimExpr::Const(0),
            ..
        })) => tree.node(w).args[0],
        _ => w,
    };
    let form = tree.node(w_read).form;
    if n == 0 || k == 0 || !k.is_multiple_of(block_elems(form.name())) {
        return None;
    }
    let m = tree.elements(x) / k;
    if m == 0 {
        return None;
    }
    let g17 = crate::is_g17_plus(&tree.chip);
    let cfg = BlockKnobs::at(&tree.knobs, tessera_lower::plan_target(tree, m));
    let name = form.name();
    // `lanes` is faster below this row count.
    if name == "q8_0" && m < cfg.q8_min_rows(|| if g17 { 2 } else { 1 }) {
        return None;
    }
    let mx = mx_entries(name, cfg, g17);
    let (cols, splits, ent) = if let Some(tbl) = mx {
        let nc = mx_nc(m, n, cfg, g17)?;
        let splits = split_k(name, [m, n, k], Some(4 * nc), cfg, g17, tree.units);
        (4 * nc, splits, mx_entry(tbl, m, nc, splits))
    } else {
        let cols = cols_per_tg(name, m, n, cfg.small_n());
        let splits = split_k(name, [m, n, k], None, cfg, g17, tree.units);
        (cols, splits, entry(name, m, n, cfg.small_n())?)
    };
    let priced = (m > 8
        || (name == "mxfp8"
            && tree.chip == "applegpu_g17d"
            && tree.tensor_ops
            && tree.compute_at(at) == Compute::Bf16
            && (m >= 8 || (m >= 6 && n >= 1024 && k >= 4096))))
        && (matches!(name, "mxfp8" | "mxint8" | "mxfp4")
            || (matches!(name, "q8_0" | "int4_g32")
                && tree.tensor_ops
                && tree.compute_at(at) == Compute::Bf16));
    let kernel = BlockMetal {
        m,
        n,
        k,
        splits,
        cols,
        mma: mx.is_none() && uses_split_k(m),
        priced,
        form,
        entry: ent,
    };
    let reads = [Read::Node(x), Read::Node(w_read)];
    let mut drafts = vec![Draft::new(kernel, reads, splits * m * n)];
    if splits > 1 {
        drafts.push(reduce_mode_draft(
            [m, n, splits],
            Read::Draft(0),
            (0, 0.0),
            cfg.reduce_mode() as u8,
            false,
        ));
    }
    Some(drafts)
}

tessera_lower::rule!("block_metal", propose, lacks = LACKS);
