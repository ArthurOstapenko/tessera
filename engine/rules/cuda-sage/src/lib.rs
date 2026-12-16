//! Width 256 packed attention: INT8 QK, FP8 or BF16 PV.

use tessera_cuda_head::{QkvRope, match_qkv_rope};
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::DType;
use tessera_graph::{DimName, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::peel_row_slice;
use tessera_lower::{
    Arg, Attn, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    load_key, sites,
};

const D: usize = 256;
const BK: usize = 64;
const BQ: usize = 128;
const THREADS: usize = 256;
/// Prep shared bytes: Q codes, tables, FP8 V rows.
fn prep_smem(fp8: bool) -> usize {
    BK * D + D * 4 + if fp8 { BK * D * 2 } else { 0 }
}
const LOCAL: &[(&str, &str)] = &[
    ("sage.cuh", include_str!("sage.cuh")),
    tessera_device::ATTN_XPRE,
    tessera_device::QK_ROPE,
];

tessera_device::device_module!(
    prep_source,
    prep_with = Cuda("sage_prep.kernel", include_str!("prep.cu"), LOCAL)
);
tessera_device::device_module!(
    attn_source,
    attn_with = Cuda("sage_attn.kernel", include_str!("attn.cu"), LOCAL)
);

// Opt-in. BF16 packed attention stays the default.
tessera_kernel_registry::knob_table! {
    kernel "flash_sage_d256" as SageTune;
    enable = 0, knob 0..=1;
    fp8_pv = 1, knob 0..=1;
    smooth_k = 0, knob 0..=1;
    mean_chunks = 8, knob 1..=2147483647;
    q_smem = 2, knob 0..=8;
    bf16_q_smem = 2, knob 0..=8;
    l_codes = 0, knob 0..=1;
    rescale = 0, knob 0..=8;
    xpre = 1, knob 0..=1;
    full_tiles = 0, knob 0..=1;
}

/// Bytes of a `sage_pack` layout.
fn pack_bytes(m: usize, heads: usize, kv_heads: usize, fp8: bool) -> usize {
    let tiles = m.div_ceil(BK);
    let rows = tiles * BK;
    let kvt = kv_heads * tiles;
    let v = if fp8 { BK * D + 2 * D } else { 2 * BK * D };
    (heads + kv_heads) * rows * (D + 4) + kvt * v
}

/// Shared bytes of the K and V tiles.
fn tile_bytes(fp8: bool) -> usize {
    let (k, v) = (
        BK * D + 4 * BK,
        if fp8 { BK * D + 2 * D } else { 2 * BK * D },
    );
    if fp8 { 2 * (k + v) } else { k + 2 * v }
}

fn in_form(bf16: bool) -> &'static str {
    if bf16 { "bf16" } else { "f32" }
}

fn in_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn tile_needs(fp8: bool, group_bytes: usize, dynamic: usize) -> Needs {
    Needs {
        mxfp8_tile: fp8,
        bf16_tile: !fp8,
        dynamic_shared: dynamic,
        ..needs(Backend::Cuda, group_bytes, THREADS)
    }
}

/// A launch's load with fresh loads on every trip.
fn fresh(threads: usize, trips: usize, reads: Vec<f64>, written: usize, group: usize) -> Load {
    let mut load = Load {
        threads,
        group: THREADS,
        trips: trips as f64,
        reads,
        written: written as f64,
        flight: 512.0,
        group_bytes: group as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load
}

/// K column sums over row chunks of each KV head.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "flash_sage_d256_mean",
    sizes = [self.m, self.kv_heads, self.chunks],
    work = self.m * self.kv_heads * D,
    accepts = mean_accepts,
    emits = f32_only,
    needs = needs(Backend::Cuda, 8 * D * 4, THREADS),
    order = Order::PerConfig,
    source = mean_source(self),
    launches = mean_launches,
    load = mean_load,
    load_key = load_key((self.m, self.kv_heads, self.chunks, self.x_bf16)),
    unproven,
    pdl,
)]
struct SageMean {
    m: usize,
    kv_heads: usize,
    chunks: usize,
    x_bf16: bool,
    stride: usize,
    off: usize,
}

fn mean_accepts(k: &SageMean, _: usize, form: &dyn Stored) -> bool {
    form.name() == in_form(k.x_bf16)
}

fn mean_source(k: &SageMean) -> Source {
    prep_with("sage_kmean", k.x_bf16.then_some(("SAGE_X_BF16", 1)))
}

fn mean_launches(k: &SageMean, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.chunks,
        down: k.kv_heads,
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.stride),
        Arg::count(k.off),
        Arg::count(k.chunks),
    ];
    vec![Launch { args, shape }]
}

fn mean_load(k: &SageMean, len: usize) -> Option<Load> {
    let read = (in_bytes(k.x_bf16) * k.m * k.kv_heads * D) as f64;
    let groups = k.chunks * k.kv_heads;
    let trips = k.m.div_ceil(8 * k.chunks);
    Some(fresh(
        groups * THREADS,
        trips,
        vec![read],
        4 * len,
        8 * D * 4,
    ))
}

/// RMSNorm and MRoPE of a fused QKV row.
#[derive(Clone, Copy, Debug)]
struct Rope {
    axes: u32,
    sections: [u32; 3],
    theta: f32,
    eps: [f32; 2],
    flags: u32,
}

impl Rope {
    fn of(r: &QkvRope) -> Rope {
        let bits = [r.q.w_bf16, r.k.w_bf16, r.q.interleaved, r.q.cos_bf16];
        let flags = bits
            .iter()
            .enumerate()
            .map(|(i, b)| u32::from(*b) << i)
            .sum();
        let (axes, sections, theta) = (r.q.axes, r.q.sections, r.q.theta);
        Rope {
            axes,
            sections,
            theta,
            eps: [r.q.eps, r.k.eps],
            flags,
        }
    }
}

fn prep_name(k: &SagePrep) -> &'static str {
    match (k.rope.is_some(), k.fp8) {
        (false, true) => "flash_sage_d256_prep",
        (false, false) => "flash_sage_d256_prep_bf16pv",
        (true, true) => "flash_sage_d256_qkv",
        (true, false) => "flash_sage_d256_qkv_bf16pv",
    }
}

/// Packs INT8 Q and K, and FP8 or BF16 V.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = prep_name(self),
    sizes = [self.m, self.heads, self.kv_heads],
    work = self.m * (self.heads + 2 * self.kv_heads) * D,
    accepts = prep_accepts,
    emits = f32_only,
    needs = tile_needs(self.fp8, 0, prep_smem(self.fp8)),
    order = Order::PerConfig,
    source = prep_source_of(self),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key((
        [self.m, self.heads, self.kv_heads, self.chunks],
        [self.fp8, self.x_bf16, self.smooth],
        self.rope.map(|r| (r.axes, r.sections, r.flags)),
        self.rope.map(|r| [r.theta.to_bits(), r.eps[0].to_bits(), r.eps[1].to_bits()]),
    )),
    unproven,
    pdl,
)]
struct SagePrep {
    m: usize,
    heads: usize,
    kv_heads: usize,
    scale: f32,
    fp8: bool,
    x_bf16: bool,
    smooth: bool,
    chunks: usize,
    strides: [usize; 3],
    offs: [usize; 3],
    rope: Option<Rope>,
}

fn prep_accepts(k: &SagePrep, input: usize, form: &dyn Stored) -> bool {
    let w = |i: u32| in_form(k.rope.is_some_and(|r| r.flags & (1 << i) != 0));
    match (k.rope.is_some(), input) {
        (_, 0) | (false, 1..=2) => form.name() == in_form(k.x_bf16),
        (false, 3) => k.smooth && form.name() == "f32",
        (true, 1..=2) => form.name() == w(input as u32 - 1),
        (true, 3) => form.dtype() == DType::U32,
        _ => false,
    }
}

fn prep_source_of(k: &SagePrep) -> Source {
    let defs = [
        (k.x_bf16, "SAGE_X_BF16"),
        (!k.fp8, "SAGE_PV_BF16"),
        (k.smooth, "SAGE_SMOOTH_K"),
    ];
    let entry = if k.rope.is_some() {
        "sage_prep_rope"
    } else {
        "sage_prep"
    };
    prep_with(
        entry,
        defs.into_iter().filter_map(|(on, d)| on.then_some((d, 1))),
    )
}

fn prep_launches(k: &SagePrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.m.div_ceil(BK),
        down: k.heads,
        threads: THREADS,
    };
    let part = if k.smooth || k.rope.is_some() {
        step.read(3)
    } else {
        step.read(0)
    };
    let mut args = vec![step.read(0), step.read(1), step.read(2), part, step.out()];
    args.extend([Arg::value(&k.scale), Arg::count(k.m), Arg::count(k.heads)]);
    args.push(Arg::count(k.kv_heads));
    let Some(r) = k.rope else {
        for i in 0..3 {
            args.extend([Arg::count(k.strides[i]), Arg::count(k.offs[i])]);
        }
        args.push(Arg::count(k.chunks));
        return vec![Launch { args, shape }];
    };
    args.push(Arg::count(k.strides[0]));
    args.extend(k.offs.map(Arg::count));
    args.extend([r.axes, r.sections[0], r.sections[1], r.sections[2]].map(|v| Arg::value(&v)));
    args.extend([r.theta, r.eps[0], r.eps[1]].map(|v| Arg::value(&v)));
    args.push(Arg::value(&r.flags));
    vec![Launch { args, shape }]
}

fn prep_load(k: &SagePrep, _: usize) -> Option<Load> {
    let row = (in_bytes(k.x_bf16) * k.m * D) as f64;
    let reads = vec![
        row * k.heads as f64,
        row * k.kv_heads as f64,
        row * k.kv_heads as f64,
    ];
    let written = pack_bytes(k.m, k.heads, k.kv_heads, k.fp8);
    let groups = k.m.div_ceil(BK) * k.heads;
    let smem = prep_smem(k.fp8);
    Some(fresh(groups * THREADS, 1, reads, written, smem))
}

/// The attention over one pack, 128 query rows per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fp8 { "flash_sage_d256" } else { "flash_sage_d256_bf16pv" },
    sizes = self.attn.sizes(),
    work = self.attn.heads * self.attn.queries * self.attn.seen() * D,
    accepts = attn_accepts,
    emits = attn_emits,
    needs = attn_needs(self),
    order = Order::PerConfig,
    source = attn_source_of(self),
    launches = attn_launches,
    load = attn_load,
    load_key = load_key((
        self.attn.load_key(),
        [self.fp8, self.y_bf16, self.l_codes, self.xpre, self.full_tiles],
        [self.q_smem, self.rescale],
    )),
    unproven,
    pdl,
)]
struct SageAttend {
    attn: Attn,
    fp8: bool,
    y_bf16: bool,
    l_codes: bool,
    full_tiles: bool,
    q_smem: usize,
    rescale: usize,
    /// Writes the `o` GEMM's MXFP8 tiles, not rows.
    xpre: bool,
}

fn attn_needs(k: &SageAttend) -> Needs {
    let mut needs = tile_needs(k.fp8, (2 * BQ + 32) * 4, attn_dynamic(k));
    needs.mxfp8_tile |= k.xpre;
    needs
}

fn attn_dynamic(k: &SageAttend) -> usize {
    tile_bytes(k.fp8) + k.q_smem * 8 * 32 * 16
}

fn attn_accepts(_: &SageAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        _ => false,
    }
}

fn attn_emits(k: &SageAttend, form: &dyn Stored) -> bool {
    form.name() == in_form(k.y_bf16 && !k.xpre)
}

fn attn_source_of(k: &SageAttend) -> Source {
    let mut defs = vec![("SAGE_Q_SMEM", k.q_smem), ("SAGE_RESCALE", k.rescale)];
    let flags = [
        (!k.fp8, "SAGE_PV_BF16"),
        (k.y_bf16, "SAGE_Y_BF16"),
        (k.fp8 && k.l_codes, "SAGE_L_CODES"),
        (k.xpre, "SAGE_XPRE"),
        (k.full_tiles, "SAGE_FULL_TILES"),
    ];
    defs.extend(flags.into_iter().filter_map(|(on, d)| on.then_some((d, 1))));
    attn_with("sage_attn", defs)
}

fn attn_launches(k: &SageAttend, step: &Step) -> Vec<Launch> {
    let a = &k.attn;
    let shape = Shape::Grid {
        across: a.heads,
        down: a.queries.div_ceil(BQ),
        threads: THREADS,
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(a.queries),
        Arg::count(a.heads),
        Arg::count(a.kv_heads),
    ];
    vec![Launch { args, shape }]
}

fn attn_load(k: &SageAttend, len: usize) -> Option<Load> {
    let a = &k.attn;
    let blocks = a.queries.div_ceil(BQ);
    let seen = a.seen().max(1);
    let v_w = if k.fp8 { 1 } else { 2 };
    let q_bytes = (a.queries * a.heads * (D + 2)) as f64;
    let kv_bytes = ((1 + v_w) * seen * a.kv_heads * D * blocks.min(4)) as f64;
    let reads = vec![q_bytes + kv_bytes, (8 * a.queries) as f64];
    let written = if k.xpre {
        4 * len
    } else {
        in_bytes(k.y_bf16) * len
    };
    let smem = (2 * BQ + 32) * 4 + attn_dynamic(k);
    let mut load = fresh(
        blocks * a.heads * THREADS,
        seen.div_ceil(BK),
        reads,
        written,
        smem,
    );
    load.flight = 1024.0;
    load.trip.held = 240.0;
    let mma = (2 * BQ * BK * D) as f64 / THREADS as f64;
    load.trip.fp8_flops = if k.fp8 { 2.0 * mma } else { mma };
    load.trip.bf16_flops = if k.fp8 { 0.0 } else { mma };
    Some(load)
}

/// Q, K and V inputs: node, row stride, offset.
struct Inputs {
    q: (T, usize, usize),
    k: (T, usize, usize),
    v: (T, usize, usize),
}

fn inputs(tree: &Tree, site: &sites::Attend, fused: Option<&QkvRope>) -> Inputs {
    let a = &site.sizes;
    if let Some(r) = fused {
        let at = |off4: u32| (r.q.src, r.src_stride, off4 as usize * 4);
        let v = (r.q.src, r.src_stride, r.v_off);
        return Inputs {
            q: at(r.q.col_off4),
            k: at(r.k.col_off4),
            v,
        };
    }
    let peel = |t: T, w: usize| peel_row_slice(tree, t, a.queries, w, 8).unwrap_or((t, w, 0));
    Inputs {
        q: peel(site.q, a.heads * D),
        k: peel(site.k, a.kv_heads * D),
        v: peel(site.v, a.kv_heads * D),
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let ways = sage_ways(tree, at, None)?;
    let choices = ways.into_iter().enumerate();
    Some(
        choices
            .flat_map(|(c, way)| way.into_iter().map(move |d| d.choice(c)))
            .collect(),
    )
}

/// Sage under the `o` GEMM, writing its MXFP8 tiles.
fn propose_o(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    tessera_cuda_head::xpre_o_drafts(tree, at, |attn, mkl| sage_ways(tree, attn, Some(mkl)))
}

fn sage_shape(a: &Attn) -> bool {
    a.width == D
        && !a.mask.causal()
        && a.queries > 0
        && a.queries == a.seen()
        && a.kv_heads > 0
        && a.heads.is_multiple_of(a.kv_heads)
}

/// Prep and attention ways. With `xpre`, MXFP8 tiles for `o`.
fn sage_ways(tree: &Tree, at: T, xpre: Option<[usize; 3]>) -> Option<Vec<Vec<Draft>>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let site: sites::Attend = tree.site(at)?;
    let bounds = site.packed?;
    let a = site.sizes;
    if xpre.is_some_and(|[m, k, _]| m != a.queries || k != a.heads * D) {
        return None;
    }
    if !sage_shape(&a) {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(a.queries as u64),
        chip: &tree.chip,
    };
    let tune = SageTune::at(&tree.knobs, target);
    if tune.enable() == 0 || (xpre.is_some() && tune.xpre() == 0) {
        return None;
    }
    let x_bf16 = match (site.q_form.name(), a.k_form.name(), a.v_form.name()) {
        ("f32", "f32", "f32") => false,
        ("bf16", "bf16", "bf16") => true,
        _ => return None,
    };
    let y_bf16 = match a.out_form.name() {
        "f32" => false,
        "bf16" => true,
        _ => return None,
    };
    let smooth = tune.smooth_k() == 1;
    // Fused: K means off, BF16 Q, K offsets on 8.
    let fused = (!smooth)
        .then(|| match_qkv_rope(tree, at, &site, x_bf16))
        .flatten()
        .filter(|r| !x_bf16 || (r.q.col_off4 | r.k.col_off4).is_multiple_of(2));
    let io = inputs(tree, &site, fused.as_ref());
    let chunks = tune.mean_chunks();
    // FP8 PV bodies compile from sm_120 on: see `SAGE_ON`.
    let sm = tree
        .chip
        .strip_prefix("sm_")
        .and_then(|s| s.get(..3)?.parse::<u32>().ok());
    let modes: &[bool] = if tune.fp8_pv() == 1 && sm.is_some_and(|v| v >= 120) {
        &[true, false]
    } else {
        &[false]
    };
    let mut ways = Vec::with_capacity(modes.len());
    for &fp8 in modes {
        let mut way = Vec::with_capacity(3);
        let mut reads = vec![Read::Node(io.q.0), Read::Node(io.k.0), Read::Node(io.v.0)];
        if let Some(r) = &fused {
            reads = vec![
                Read::Node(r.q.src),
                Read::Node(r.q.weight),
                Read::Node(r.k.weight),
            ];
            reads.push(Read::Node(r.q.coords));
        }
        if smooth {
            let mean = SageMean {
                m: a.queries,
                kv_heads: a.kv_heads,
                chunks,
                x_bf16,
                stride: io.k.1,
                off: io.k.2,
            };
            way.push(Draft::new(
                mean,
                [Read::Node(io.k.0)],
                a.kv_heads * chunks * D,
            ));
            reads.push(Read::Draft(0));
        }
        let prep = SagePrep {
            m: a.queries,
            heads: a.heads,
            kv_heads: a.kv_heads,
            scale: site.scale,
            fp8,
            x_bf16,
            smooth,
            chunks,
            strides: [io.q.1, io.k.1, io.v.1],
            offs: [io.q.2, io.k.2, io.v.2],
            rope: fused.as_ref().map(Rope::of),
        };
        let pack = pack_bytes(a.queries, a.heads, a.kv_heads, fp8) / 4;
        way.push(Draft::new(prep, reads, pack));
        let attn = SageAttend {
            attn: a,
            fp8,
            y_bf16,
            l_codes: tune.l_codes() == 1,
            full_tiles: !fp8 && tune.full_tiles() == 1,
            q_smem: if fp8 {
                tune.q_smem()
            } else {
                tune.bf16_q_smem()
            },
            rescale: tune.rescale(),
            xpre: xpre.is_some(),
        };
        let reads = [Read::Draft(way.len() - 1), Read::Node(bounds)];
        let len = xpre.map_or(site.out(), |[.., len]| len);
        way.push(Draft::new(attn, reads, len));
        ways.push(way);
    }
    Some(ways)
}

cuda_rule!("flash_sage_d256", propose);
cuda_rule!("flash_sage_d256_o", propose_o);
