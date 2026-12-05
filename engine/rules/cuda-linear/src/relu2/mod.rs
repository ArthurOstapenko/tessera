//! Fused CUDA prefill 2-projection ReLU^2 rotated trellis MoE.

use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Act, DimName, Op, Order, Select, Stage};
use tessera_linear::io::{BLOCK, THREADS, cuda_needs, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};
use tessera_mem::trellis::{parse_form_half, parse_mix_form};

const MOE_RELU2_GROUP: &str = include_str!("group.cu");
pub(crate) const MOE_RELU2_PF: &str = include_str!("prefill.cu");
const GROUP_SMEM: usize = 2064 * 4;
const MX8_TILE_WORDS: usize = 272;

const R2_X_BF16: u32 = 1 << 1;
const R2_HAS_SIGNS_IN: u32 = 1 << 2;
const R2_SIGNS_IN_BF16: u32 = 1 << 3;
const R2_X_ROUND_BF16: u32 = 1 << 4;
const R2_UP_Y_BF16: u32 = 1 << 5;
const R2_RELU_BF16: u32 = 1 << 6;
const R2_INNER_BF16: u32 = 1 << 7;

const R2_HAS_SIGNS_OUT: u32 = 1 << 1;
const R2_SIGNS_OUT_BF16: u32 = 1 << 2;
const R2_OUT_BF16: u32 = 1 << 3;
const R2_SKIP_ZERO: u32 = 1 << 4;
const R2_DN_SPLIT_HALF: u32 = 1 << 5;

const PF_PREP_SMEM: usize = 8 * MX8_TILE_WORDS * 4 + 512;
const PF_UP_SMEM: [usize; 3] = [21_248, 38_400, 42_496];
const PF16_UP_SMEM: [usize; 3] = [34_816, 40_960, 43_008];
const PF_DN_SMEM: [usize; 3] = [17_472, 38_464, 42_560];
const PF16_DN_SMEM: [usize; 3] = [34_880, 41_024, 43_072];
const PF_UP_GEN_EXTRA: usize = 64;

tessera_device::device_module!(
    pub(crate) moe_relu2_group_source,
    pub(crate) moe_relu2_group_source_with = Cuda("moe_relu2_group.kernel", MOE_RELU2_GROUP)
);

tessera_device::device_module!(
    pub(crate) moe_relu2_pf_source,
    pub(crate) moe_relu2_pf_source_with = Cuda("moe_relu2_pf.kernel", MOE_RELU2_PF)
);

tessera_lower::knob_table! {
    kernel "picked_trellis_relu2_prefill" as PrefillRelu2Tune;
    dual_ob, knob 0..=1, unset;
    bm, knob 64..=128, unset;
    bm128_rows_per_expert = 32, knob 1..=4096;
    down_swizzle = 0, knob 0..=64;
    pre_cs = 0, knob 0..=1;
    skip_zero, knob 0..=1, unset;
    dn_split_half, knob 0..=1, unset;
    prep_min_blocks, knob 1..=8, unset;
    up8_k2_min_blocks, knob 1..=4, unset;
    up_min_blocks, knob 1..=2, unset;
    dn_min_blocks, knob 1..=2, unset;
}

fn parse_trellis(site: &Coded) -> Option<(u32, u32)> {
    let name = site.form.name();
    parse_form_half(name)
        .or_else(|| parse_mix_form(name).map(|b| (0, b)))
        .or_else(|| (name == "trellis_mix_pmul1x_f16").then_some((0, 3)))
}

/// Reports whether `(k2, book)` uses the generic 2-bit kernel.
pub fn is_k2_form(k2: u32, book: u32) -> bool {
    book == 3 || !k2.is_multiple_of(2)
}

fn find_matmul(tree: &Tree, at: T, skip: Option<T>, depth: usize) -> Option<T> {
    if Some(at) == skip || depth == 0 {
        return None;
    }
    let node = tree.node(at);
    if node.term == Term::Op(Op::Matmul) {
        return Some(at);
    }
    if tree.leaf(at) || matches!(node.term, Term::Op(Op::Select(_))) {
        return None;
    }
    for &arg in &node.args {
        if let Some(mm) = find_matmul(tree, arg, skip, depth - 1) {
            return Some(mm);
        }
    }
    None
}

/// Upper bound on grouped expert tiles for `rows` routed picks.
pub fn max_tiles(rows: usize, count: usize, bm: usize) -> usize {
    (rows / bm + count + 1).min(rows)
}

/// Element count of the `r2_pf_group` metadata buffer.
pub fn meta_len(rows: usize, count: usize, bm: usize) -> usize {
    1 + 3 * max_tiles(rows, count, bm) + rows + 2 * (count + 1)
}

fn pre_needs(bytes: usize) -> Needs {
    Needs {
        fp16_tile: true,
        mxfp8_tile: true,
        ..cuda_needs(bytes)
    }
}

fn prefill_min_rows(tree: &Tree, count: usize) -> usize {
    let per = tree
        .knobs
        .read_default("picked_trellis", "pre_min_rows_per_expert", None, &[], 24);
    tree.knobs
        .read_or("picked_trellis", "pre_min_rows", None, &[], || {
            count.saturating_mul(per)
        })
}

fn decode_moe_max_rows(tree: &Tree) -> usize {
    tree.knobs
        .read_default("picked_trellis_relu2_decode", "max_rows", None, &[], 72)
}

fn pf_pre_len(d: PfDims) -> usize {
    max_tiles(d.rows, d.count, d.bm) * (d.k / BLOCK) * (d.bm / 8) * MX8_TILE_WORDS
}

fn coded_compute(tree: &Tree, at: T, skip: Option<T>) -> Option<Compute> {
    find_matmul(tree, at, skip, 12).map(|mm| tree.compute_at(mm))
}

fn resolve_signs_in(
    tree: &Tree,
    x_t: T,
    hidden: usize,
    fallback_bf16: bool,
) -> (T, bool, Option<(T, bool)>) {
    let node = tree.node(x_t);
    if !tree.root(x_t)
        && node.term == Term::Stage(Stage::Mul)
        && let &[a, b] = node.args.as_slice()
    {
        let elems = tree.elements(x_t);
        for (src, vec) in [(a, b), (b, a)] {
            let (vn, sn) = (tree.node(vec), tree.node(src));
            let ok = tree.leaf(vec)
                && vn.shape == [hidden]
                && tree.elements(src) == elems
                && matches!(vn.form.name(), "f32" | "bf16")
                && matches!(sn.form.name(), "f32" | "bf16");
            if ok {
                return (
                    src,
                    sn.form.name() == "bf16",
                    Some((vec, vn.form.name() == "bf16")),
                );
            }
        }
    }
    (x_t, fallback_bf16, None)
}

/// Matched 2-projection ReLU^2 rotated trellis MoE chain.
pub struct Relu2Chain {
    pub x_rows: usize,
    pub total_rows: usize,
    pub down: Coded,
    pub down_reads: Vec<T>,
    pub dk2: u32,
    pub dbook: u32,
    pub up: Coded,
    pub up_reads: Vec<T>,
    pub uk2: u32,
    pub ubook: u32,
    pub x_in: T,
    pub x_bf16: bool,
    pub signs_in: Option<(T, bool)>,
    pub relu_bf16: bool,
    pub pre_min: usize,
}

/// Matches a rotated trellis `up -> relu^2 -> down` MoE chain.
pub fn match_relu2_chain(tree: &Tree, at: T, prefill_only: bool) -> Option<Relu2Chain> {
    let (down, down_reads) = Coded::find_capped(tree, at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    let inner_t = down_reads[0];
    let inner_n = tree.node(inner_t);
    let inner_ok = down.turned
        && matches!(down.post, 0 | 1)
        && down.repeat == 1
        && !tree.root(inner_t)
        && inner_n.term == Term::Stage(Stage::Mul);
    let &[r0, r1] = inner_ok.then_some(inner_n.args.as_slice())? else {
        return None;
    };
    let r_node = tree.node(r0);
    let r_ok =
        r0 == r1 && tree.joins_square(r0) && r_node.term == Term::Stage(Stage::Act(Act::Relu));
    let &[up_t] = r_ok.then_some(r_node.args.as_slice())? else {
        return None;
    };
    let (up, up_reads) = (!tree.root(up_t)).then(|| Coded::find_capped(tree, up_t, BLOCK))??;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && up.post == 0
        && up.repeat > 0
        && down.rows.is_multiple_of(up.repeat)
        && (up.rows, up.n, up.count, up.first, up_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    let down_c = coded_compute(tree, at, down_reads.get(5).copied())?;
    let up_c = coded_compute(tree, up_t, None)?;
    if !up_ok
        || (prefill_only && (is_k2_form(uk2, ubook) || is_k2_form(dk2, dbook)))
        || down_c != Compute::Bf16
        || up_c != Compute::Bf16
    {
        return None;
    }
    let (x_in, x_bf16, signs_in) = resolve_signs_in(tree, up_reads[0], up.k, up.x_bf16);
    let (total_rows, pre_min) = (down.rows, prefill_min_rows(tree, down.count));
    Some(Relu2Chain {
        x_rows: total_rows / up.repeat,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        relu_bf16: r_node.form.name() == "bf16" && !up.y_bf16,
        pre_min,
    })
}

fn pf_source(
    entry: &'static str,
    kind: usize,
    down_swizzle: u32,
    pre_cs: bool,
    extra: impl IntoIterator<Item = (&'static str, usize)>,
) -> Source {
    let mut defs = vec![("R2_PF_KIND", kind)];
    if down_swizzle > 0 {
        defs.push(("R2_PF_DN_SWIZZLE", down_swizzle as usize));
    }
    if pre_cs {
        defs.push(("R2_PF_PRE_CS", 1));
    }
    defs.extend(extra);
    moe_relu2_pf_source_with(entry, defs)
}

#[derive(Clone, Copy, Debug, Hash)]
struct PfDims {
    rows: usize,
    k: usize,
    n: usize,
    count: usize,
    whole: usize,
    first: usize,
    bm: usize,
}

fn est_rows(d: PfDims) -> usize {
    if d.whole > d.count {
        (d.rows * d.count).div_ceil(d.whole)
    } else {
        d.rows
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_group",
    order = Order::PerConfig,
    source = moe_relu2_group_source_with("r2_pf_group", []),
    launches = pf_group_launches,
    load = pf_group_load,
    load_key = load_key((self.d.rows, self.d.count, self.d.first, self.d.bm)),
    needs = needs(Backend::Cuda, GROUP_SMEM, THREADS),
    accepts = pf_group_accepts,
    emits = pf_group_emits,
    sizes = [self.d.rows, self.d.count, self.d.bm],
    work = self.d.rows + self.d.count,
    shared,
    unproven,
)]
struct Relu2PfGroup {
    d: PfDims,
}

fn pf_group_load(g: &Relu2PfGroup, _: usize) -> Option<Load> {
    let d = g.d;
    Some(Load {
        threads: THREADS,
        group: THREADS,
        trips: d.rows.div_ceil(THREADS) as f64,
        reads: vec![(d.rows * 4) as f64],
        written: (meta_len(d.rows, d.count, d.bm) * 4) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn pf_group_accepts(_: &Relu2PfGroup, input: usize, form: &dyn Stored) -> bool {
    matches!((input, form.name()), (0, "u32"))
}

fn pf_group_emits(_: &Relu2PfGroup, form: &dyn Stored) -> bool {
    matches!(form.name(), "u32")
}

fn pf_group_launches(g: &Relu2PfGroup, step: &Step) -> Vec<Launch> {
    let d = g.d;
    let args = count_args(
        vec![step.read(0), step.out()],
        &[d.rows, d.count, d.first, d.bm],
    );
    vec![Launch {
        args,
        shape: Shape::grid((1, 1), THREADS),
    }]
}

/// Rotates routed prefill inputs into a single MXFP8 slot.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_prep",
    shared,
    unproven,
    order = Order::PerConfig,
    needs = pre_needs(PF_PREP_SMEM),
    accepts = pf_prep_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.k, self.d.bm],
    work = self.d.rows * self.d.k,
    source = pf_source("r2_pf_prep", 1, 0, self.pre_cs, self.min_blocks.map(|v| ("R2_PF_PREP_BLK", v as usize))),
    launches = pf_prep_launches,
    load = pf_prep_load,
    load_key = load_key((self.d, self.repeat, self.flags, self.pre_cs, self.min_blocks)),
)]
struct Relu2PfPrep {
    d: PfDims,
    repeat: usize,
    flags: u32,
    pre_cs: bool,
    min_blocks: Option<u32>,
}

fn pf_prep_accepts(p: &Relu2PfPrep, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.flags & R2_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.flags & R2_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == "f32",
        3 if has_sg => x_accepts((p.flags & R2_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn count_args(mut args: Vec<Arg>, dims: &[usize]) -> Vec<Arg> {
    args.extend(dims.iter().map(|&d| Arg::count(d)));
    args
}

fn pf_prep_launches(p: &Relu2PfPrep, step: &Step) -> Vec<Launch> {
    let sg = usize::from((p.flags & R2_HAS_SIGNS_IN) != 0) * 3;
    let base = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(sg),
        step.out(),
    ];
    let mut args = count_args(
        base,
        &[p.d.rows, p.d.k, p.d.count, p.repeat, p.d.first, p.d.bm],
    );
    args.push(Arg::value(&p.flags));
    let shape = Shape::grid(
        (max_tiles(p.d.rows, p.d.count, p.d.bm), p.d.k / BLOCK),
        THREADS,
    );
    vec![Launch { args, shape }]
}

fn pf_prep_load(p: &Relu2PfPrep, _: usize) -> Option<Load> {
    let tiles = max_tiles(est_rows(p.d), p.d.count, p.d.bm);
    let elem = |flag: u32| if (p.flags & flag) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (elem(R2_X_BF16) * (p.d.rows / p.repeat) * p.d.k) as f64,
        (4 * meta_len(p.d.rows, p.d.count, p.d.bm)) as f64,
        (4 * tiles.min(p.d.count) * p.d.k) as f64,
    ];
    if (p.flags & R2_HAS_SIGNS_IN) != 0 {
        reads.push((elem(R2_SIGNS_IN_BF16) * p.d.k) as f64);
    }
    Some(Load {
        reads,
        written: (p.d.rows * p.d.k) as f64,
        threads: (p.d.k / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: PF_PREP_SMEM as f64,
        ..Load::default()
    })
}

macro_rules! pf_names {
    ($id:ident, $p:literal) => {
        const $id: [&str; 6] = [
            concat!($p, "_k2_mul1"),
            concat!($p, "_k3_mul1"),
            concat!($p, "_k4_mul1"),
            concat!($p, "_k3_pmcgx"),
            concat!($p, "_k4_pmcgx"),
            concat!($p, "_gen"),
        ];
    };
}
pf_names!(UP8_NAMES, "r2_pf_up");
pf_names!(UP16_NAMES, "r2_pf16_up");
pf_names!(DN1_NAMES, "r2_pf_dn1");
pf_names!(DN2_NAMES, "r2_pf_dn2");
pf_names!(DN16_NAMES, "r2_pf16_dn1");

fn pf_variant(
    book: u32,
    k2: u32,
    names: [&'static str; 6],
    s: [usize; 3],
    gen_extra: usize,
) -> (&'static str, usize) {
    let (i, si, extra) = match (book, k2) {
        (1, 4) => (0, 0, 0),
        (1, 6) => (1, 1, 0),
        (1, 8) => (2, 2, 0),
        (2, 6) => (3, 1, 0),
        (2, 8) => (4, 2, 0),
        _ => (5, 2, gen_extra),
    };
    (names[i], s[si] + extra)
}

fn pf_up_entry(k: &Relu2PfUp) -> (&'static str, usize) {
    let (names, smems) = if k.d.bm == 128 {
        (UP16_NAMES, PF16_UP_SMEM)
    } else {
        (UP8_NAMES, PF_UP_SMEM)
    };
    pf_variant(k.ubook, k.uk2, names, smems, PF_UP_GEN_EXTRA)
}

fn pf_up_source(k: &Relu2PfUp) -> Source {
    let extra = k
        .min_blocks
        .map(|v| ("R2_PF_UP_BLK", v as usize))
        .into_iter()
        .chain(k.k2_min_blocks.map(|v| ("R2_PF_UP8_K2_BLK", v as usize)));
    pf_source(
        pf_up_entry(k).0,
        if k.d.bm == 128 { 5 } else { 2 },
        0,
        k.pre_cs,
        extra,
    )
}

/// Fused prefill up projection, ReLU^2, and down input rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_up",
    unproven,
    order = Order::PerConfig,
    needs = pre_needs(pf_up_entry(self).1),
    accepts = pf_up_accepts,
    emits = f32_only,
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_up_source(self),
    launches = pf_up_launches,
    load = pf_up_load,
    load_key = load_key((self.d, self.flags, self.pre_cs, self.up_form.name(), self.min_blocks, self.k2_min_blocks)),
)]
struct Relu2PfUp {
    d: PfDims,
    up_form: &'static dyn Stored,
    uk2: u32,
    ubook: u32,
    flags: u32,
    pre_cs: bool,
    min_blocks: Option<u32>,
    k2_min_blocks: Option<u32>,
}

fn pf_up_accepts(k: &Relu2PfUp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 4 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.up_form.name(),
        _ => false,
    }
}

fn pf_up_launches(k: &Relu2PfUp, step: &Step) -> Vec<Launch> {
    let base = (0..5).map(|i| step.read(i)).chain([step.out()]).collect();
    let mut args = count_args(base, &[k.d.rows, k.d.k, k.d.n, k.d.count, k.d.first]);
    args.extend([
        Arg::value(&k.uk2),
        Arg::value(&k.ubook),
        Arg::value(&k.flags),
    ]);
    let shape = Shape::grid(
        (k.d.n / BLOCK, max_tiles(k.d.rows, k.d.count, k.d.bm)),
        THREADS,
    );
    vec![Launch { args, shape }]
}

fn pf_up_load(k: &Relu2PfUp, _: usize) -> Option<Load> {
    let rows = est_rows(k.d);
    let tiles = max_tiles(rows, k.d.count, k.d.bm);
    let mut load = Load {
        reads: vec![
            (rows * k.d.k) as f64,
            (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
            k.up_form.bytes(tiles * k.d.n * k.d.k) as f64,
            (4 * tiles * k.d.n) as f64,
            (4 * tiles * k.d.n) as f64,
        ],
        written: (rows * k.d.n) as f64,
        threads: (k.d.n / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (k.d.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_up_entry(k).1 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let active_m = rows.div_ceil(tiles).next_multiple_of(8).min(k.d.bm);
    load.trip.fp8_flops = (2 * active_m * BLOCK * BLOCK / THREADS) as f64;
    Some(load)
}

fn pf_dn_entry(k: &Relu2PfDown) -> (&'static str, usize) {
    let full = k.d.bm == 128 && (k.flags & R2_DN_SPLIT_HALF) == 0;
    let (names, smems) = match (full, k.dual_ob) {
        (true, false) => (DN16_NAMES, PF16_DN_SMEM),
        (_, true) => (DN2_NAMES, PF_DN_SMEM),
        _ => (DN1_NAMES, PF_DN_SMEM),
    };
    pf_variant(k.dbook, k.dk2, names, smems, 0)
}

fn pf_dn_source(k: &Relu2PfDown) -> Source {
    let full = k.d.bm == 128 && (k.flags & R2_DN_SPLIT_HALF) == 0;
    let kind = match (full, k.dual_ob) {
        (true, false) => 6,
        (_, true) => 4,
        _ => 3,
    };
    let blk = k.min_blocks.map(|v| ("R2_PF_DN_BLK", v as usize));
    pf_source(pf_dn_entry(k).0, kind, k.down_swizzle, false, blk)
}

/// Fused prefill down projection with direct output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_r2_pf_down",
    unproven,
    order = Order::PerConfig,
    needs = pre_needs(pf_dn_entry(self).1),
    accepts = pf_dn_accepts,
    emits = pf_dn_emits,
    sizes = [self.d.rows, self.d.n, self.d.k, self.d.bm],
    work = self.d.rows * self.d.n * self.d.k,
    source = pf_dn_source(self),
    launches = pf_dn_launches,
    load = pf_dn_load,
    load_key = load_key((self.d, self.dual_ob, self.flags, self.down_swizzle, self.down_form.name(), self.min_blocks)),
)]
struct Relu2PfDown {
    d: PfDims,
    down_form: &'static dyn Stored,
    dual_ob: bool,
    down_swizzle: u32,
    flags: u32,
    dk2: u32,
    dbook: u32,
    min_blocks: Option<u32>,
}

fn pf_dn_accepts(k: &Relu2PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 if (k.flags & R2_HAS_SIGNS_OUT) != 0 => {
            x_accepts((k.flags & R2_SIGNS_OUT_BF16) != 0, form)
        }
        _ => false,
    }
}

fn pf_dn_emits(k: &Relu2PfDown, form: &dyn Stored) -> bool {
    x_accepts((k.flags & R2_OUT_BF16) != 0, form)
}

fn pf_dn_launches(k: &Relu2PfDown, step: &Step) -> Vec<Launch> {
    let sg = usize::from((k.flags & R2_HAS_SIGNS_OUT) != 0) * 4;
    let n_ob = k.d.n / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let down = max_tiles(k.d.rows, k.d.count, k.d.bm)
        * (1 + usize::from((k.flags & R2_DN_SPLIT_HALF) != 0));
    let base = (0..4)
        .map(|i| step.read(i))
        .chain([step.read(sg), step.out()])
        .collect();
    let mut args = count_args(base, &[k.d.rows, k.d.n, k.d.k, k.d.count, k.d.first]);
    args.extend([
        Arg::value(&k.dk2),
        Arg::value(&k.dbook),
        Arg::value(&k.flags),
    ]);
    vec![Launch {
        args,
        shape: Shape::grid((across, down), THREADS),
    }]
}

fn pf_dn_load(k: &Relu2PfDown, _: usize) -> Option<Load> {
    let rows = est_rows(k.d);
    let tiles = max_tiles(rows, k.d.count, k.d.bm);
    let split = (k.flags & R2_DN_SPLIT_HALF) != 0;
    let out_rows = if (k.flags & R2_SKIP_ZERO) != 0 {
        rows
    } else {
        k.d.rows
    };
    let grid_y = if split { tiles * 2 } else { tiles };
    let n_ob = k.d.n / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let elem = |flag: u32| if (k.flags & flag) != 0 { 2 } else { 4 };
    let mut reads = vec![
        (rows * k.d.k) as f64,
        (4 * meta_len(k.d.rows, k.d.count, k.d.bm)) as f64,
        k.down_form.bytes(tiles * k.d.n * k.d.k) as f64,
        (4 * tiles * k.d.n) as f64,
    ];
    if (k.flags & R2_HAS_SIGNS_OUT) != 0 {
        reads.push((elem(R2_SIGNS_OUT_BF16) * k.d.n) as f64);
    }
    let mut load = Load {
        reads,
        written: (elem(R2_OUT_BF16) * out_rows * k.d.n) as f64,
        threads: across * grid_y * THREADS,
        group: THREADS,
        trips: (k.d.k / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: pf_dn_entry(k).1 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let eff_bm = if split { 64 } else { k.d.bm };
    let active_m = rows.div_ceil(grid_y).next_multiple_of(8).min(eff_bm);
    let mult = if k.dual_ob { 4 } else { 2 };
    load.trip.fp8_flops = (mult * active_m * BLOCK * BLOCK / THREADS) as f64;
    Some(load)
}

fn sole_reader(tree: &Tree, target: T) -> Option<T> {
    if tree.outputs.iter().any(|&(o, _)| o == target) {
        return None;
    }
    let mut found = None;
    for i in (target.0 as usize + 1)..tree.len() {
        let t = T(i as u32);
        if tree.node(t).args.contains(&target) {
            if found.is_some() {
                return None;
            }
            found = Some(t);
        }
    }
    found
}

/// True when `at` feeds only a sharded `rms_gather_mix`.
fn sharded_rgm_consumer(tree: &Tree, at: T, m: &Relu2Chain) -> bool {
    let (ids, first, count) = (m.down_reads[2], m.down.first, m.down.count);
    let check = || -> Option<bool> {
        let rms_t = (m.x_rows >= m.up.repeat).then(|| sole_reader(tree, at))??;
        let rms = tree.node(rms_t);
        let rms_ok = !tree.root(rms_t)
            && matches!(rms.term, Term::Stage(Stage::Rms { .. }))
            && rms.args.first() == Some(&at);
        let mul_t = rms_ok.then(|| sole_reader(tree, rms_t))??;
        let mul = tree.node(mul_t);
        let &[a, b] = mul.args.as_slice() else {
            return None;
        };
        let gather_t = if a == rms_t { b } else { a };
        let gather = tree.node(gather_t);
        let &[table, g_ids] = gather.args.as_slice() else {
            return None;
        };
        let ok = !tree.root(mul_t)
            && mul.term == Term::Stage(Stage::Mul)
            && !tree.root(gather_t)
            && gather.term == Term::Op(Op::Select(Select::Gather))
            && g_ids == ids
            && tree.node(table).shape.first() == Some(&count)
            && tree.share(table).and_then(|s| s.first_axis0()) == Some(first)
            && whole_experts(tree, table, count) > count;
        let mix_t = ok.then(|| sole_reader(tree, mul_t))??;
        let mix = tree.node(mix_t);
        Some(matches!(mix.term, Term::Op(Op::Mix(_))) && mix.args.first() == Some(&mul_t))
    };
    check().unwrap_or(false)
}

fn whole_experts(tree: &Tree, table: T, count: usize) -> usize {
    tree.share(table).map_or(count, |s| {
        if s.axis == 0 {
            s.whole
        } else {
            s.outer_axis.map_or(count, |[_, _, w]| w)
        }
    })
}

fn flag(cond: bool, bit: u32) -> u32 {
    if cond { bit } else { 0 }
}

/// Builds a shared tile-grouping draft for routed ReLU^2 MoE picks.
pub fn group_draft(rows: usize, count: usize, first: usize, bm: usize, ids: Read) -> Draft {
    let d = PfDims {
        rows,
        k: 0,
        n: 0,
        count,
        whole: count,
        first,
        bm,
    };
    Draft::new(Relu2PfGroup { d }, [ids], meta_len(rows, count, bm))
}

/// Fuses prefill rotated trellis 2-projection ReLU^2 MoE stages.
fn propose_relu2_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = match_relu2_chain(tree, at, true)?;
    if m.total_rows <= m.up.repeat
        || (m.total_rows < m.pre_min && m.x_rows <= decode_moe_max_rows(tree))
    {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(m.x_rows as u64),
        chip: &tree.chip,
    };
    let tune = PrefillRelu2Tune::at(&tree.knobs, target);
    let whole = whole_experts(tree, m.down_reads[1], m.down.count);
    let bm = match tune.bm() {
        Some(v) if v >= 128 => 128,
        Some(_) => 64,
        None if m.total_rows >= whole.saturating_mul(tune.bm128_rows_per_expert()) => 128,
        None => 64,
    };
    let mut prep_flags = flag(m.x_bf16, R2_X_BF16);
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |=
            R2_HAS_SIGNS_IN | flag(sg_bf16, R2_SIGNS_IN_BF16) | flag(m.up.x_bf16, R2_X_ROUND_BF16);
        prep_reads.push(Read::Node(vec));
    }
    let up_flags = flag(m.up.y_bf16, R2_UP_Y_BF16)
        | flag(m.relu_bf16, R2_RELU_BF16)
        | flag(m.down.x_bf16, R2_INNER_BF16);
    let dual_ob = tune.dual_ob().map_or(bm == 64, |v| v != 0);
    let skip_zero = sharded_rgm_consumer(tree, at, &m) && tune.skip_zero().is_none_or(|v| v != 0);
    let split_half = bm == 128 && (dual_ob || tune.dn_split_half().is_some_and(|v| v != 0));
    let mut down_flags = flag(m.down.y_bf16, R2_OUT_BF16)
        | flag(split_half, R2_DN_SPLIT_HALF)
        | flag(skip_zero, R2_SKIP_ZERO);
    let mut down_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
    ];
    if m.down.post == 1 {
        down_flags |= R2_HAS_SIGNS_OUT | flag(m.down.o_bf16, R2_SIGNS_OUT_BF16);
        down_reads.push(Read::Node(m.down_reads[5]));
    }
    let pre_cs = tune.pre_cs() != 0;
    let up_dims = PfDims {
        rows: m.total_rows,
        k: m.up.k,
        n: m.up.n,
        count: m.down.count,
        whole,
        first: m.down.first,
        bm,
    };
    let dn_dims = PfDims {
        k: m.down.k,
        n: m.down.n,
        ..up_dims
    };
    let opt = |v: Option<usize>| v.map(|x| x as u32);
    let prep = Relu2PfPrep {
        d: up_dims,
        repeat: m.up.repeat,
        flags: prep_flags,
        pre_cs,
        min_blocks: opt(tune.prep_min_blocks()),
    };
    let k2_blk = (bm == 64 && m.ubook == 1 && m.uk2 == 4)
        .then(|| opt(tune.up8_k2_min_blocks()))
        .flatten();
    let up = Relu2PfUp {
        d: up_dims,
        up_form: m.up.form,
        uk2: m.uk2,
        ubook: m.ubook,
        flags: up_flags,
        pre_cs,
        min_blocks: opt(tune.up_min_blocks()),
        k2_min_blocks: k2_blk,
    };
    let down = Relu2PfDown {
        d: dn_dims,
        down_form: m.down.form,
        dual_ob,
        down_swizzle: tune.down_swizzle() as u32,
        flags: down_flags,
        dk2: m.dk2,
        dbook: m.dbook,
        min_blocks: opt(tune.dn_min_blocks()),
    };
    let up_reads = [
        Read::Draft(1),
        Read::Draft(0),
        Read::Node(m.up_reads[1]),
        Read::Node(m.up_reads[4]),
        Read::Node(m.down_reads[3]),
    ];
    let grp = group_draft(
        m.total_rows,
        m.down.count,
        m.down.first,
        bm,
        Read::Node(m.down_reads[2]),
    );
    Some(vec![
        grp,
        Draft::new(prep, prep_reads, pf_pre_len(up_dims)),
        Draft::new(up, up_reads, pf_pre_len(dn_dims)),
        Draft::new(down, down_reads, m.total_rows * m.down.n),
    ])
}

cuda_rule!("picked_trellis_relu2_prefill", propose_relu2_prefill);
