//! Width 256 packed attention: INT8 QK, FP8 or BF16 PV.

use tessera_cuda_head::peel_row_slice;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{DimName, Order};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Attn, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    load_key, sites,
};

const D: usize = 256;
const BK: usize = 64;
const BQ: usize = 128;
const THREADS: usize = 256;
/// Prep shared bytes: V tile, row maxima, K means.
const PREP_SMEM: usize = BK * D * 2 + (BK + D) * 4;
const LOCAL: &[(&str, &str)] = &[("sage.cuh", include_str!("sage.cuh"))];

tessera_device::device_module!(
    prep_source,
    prep_with = Cuda("sage_prep.kernel", include_str!("prep.cu"), LOCAL)
);
tessera_device::device_module!(
    attn_source,
    attn_with = Cuda("sage_attn.kernel", include_str!("attn.cu"), LOCAL)
);

// Opt-in. BF16 packed attention stays the default.
tessera_registry::knob_table! {
    kernel "flash_sage_d256" as SageTune;
    enable = 0, knob 0..=1;
    fp8_pv = 1, knob 0..=1;
    per_thread = 1, knob 0..=1;
    smooth_k = 1, knob 0..=1;
    mean_chunks = 8, knob 1..=2147483647;
    q_smem = 2, knob 0..=8;
    bf16_q_smem = 0, knob 0..=8;
    l_codes = 0, knob 0..=1;
    rescale = 0, knob 0..=8;
}

/// Bytes of a pack, as `sage_pack` lays it out.
fn pack_bytes(m: usize, heads: usize, kv_heads: usize, fp8: bool) -> usize {
    let tiles = m.div_ceil(BK);
    let rows = tiles * BK;
    let kvt = kv_heads * tiles;
    let v = if fp8 { BK * D + 2 * D } else { 2 * BK * D };
    heads * rows * (D + 2) + kv_heads * rows * D + kvt * (16 + v)
}

/// Bytes of one K and V stage of the attention.
fn stage_bytes(fp8: bool) -> usize {
    let v = if fp8 { BK * D + 2 * D } else { 2 * BK * D };
    BK * D + v + 16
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

/// Packs INT8 Q and K, and FP8 or BF16 V.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fp8 { "flash_sage_d256_prep" } else { "flash_sage_d256_prep_bf16pv" },
    sizes = [self.m, self.heads, self.kv_heads],
    work = self.m * (self.heads + 2 * self.kv_heads) * D,
    accepts = prep_accepts,
    emits = f32_only,
    needs = tile_needs(self.fp8, PREP_SMEM, 0),
    order = Order::PerConfig,
    source = prep_source_of(self),
    launches = prep_launches,
    load = prep_load,
    load_key = load_key((
        [self.m, self.heads, self.kv_heads, self.chunks],
        [self.fp8, self.x_bf16, self.smooth, self.per_thread],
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
    per_thread: bool,
    chunks: usize,
    strides: [usize; 3],
    offs: [usize; 3],
}

fn prep_accepts(k: &SagePrep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0..=2 => form.name() == in_form(k.x_bf16),
        3 => k.smooth && form.name() == "f32",
        _ => false,
    }
}

fn prep_source_of(k: &SagePrep) -> Source {
    let defs = [
        (k.x_bf16, "SAGE_X_BF16"),
        (!k.fp8, "SAGE_PV_BF16"),
        (k.smooth, "SAGE_SMOOTH_K"),
        (!k.per_thread, "SAGE_QK_WARP"),
    ];
    prep_with(
        "sage_prep",
        defs.into_iter().filter_map(|(on, d)| on.then_some((d, 1))),
    )
}

fn prep_launches(k: &SagePrep, step: &Step) -> Vec<Launch> {
    let shape = Shape::Grid {
        across: k.m.div_ceil(BK),
        down: k.heads,
        threads: THREADS,
    };
    let part = if k.smooth { step.read(3) } else { step.read(0) };
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        part,
        step.out(),
        Arg::value(&k.scale),
        Arg::count(k.m),
        Arg::count(k.heads),
        Arg::count(k.kv_heads),
    ];
    for i in 0..3 {
        args.push(Arg::count(k.strides[i]));
        args.push(Arg::count(k.offs[i]));
    }
    args.push(Arg::count(k.chunks));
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
    Some(fresh(groups * THREADS, 1, reads, written, PREP_SMEM))
}

/// The attention over one pack, 128 query rows per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.fp8 { "flash_sage_d256" } else { "flash_sage_d256_bf16pv" },
    sizes = self.attn.sizes(),
    work = self.attn.heads * self.attn.queries * self.attn.seen() * D,
    accepts = attn_accepts,
    emits = attn_emits,
    needs = tile_needs(self.fp8, (2 * BQ + 32) * 4, attn_dynamic(self)),
    order = Order::PerConfig,
    source = attn_source_of(self),
    launches = attn_launches,
    load = attn_load,
    load_key = load_key((
        self.attn.load_key(),
        [self.fp8, self.y_bf16, self.l_codes],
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
    q_smem: usize,
    rescale: usize,
}

fn attn_dynamic(k: &SageAttend) -> usize {
    2 * stage_bytes(k.fp8) + k.q_smem * 8 * 32 * 16
}

fn attn_accepts(_: &SageAttend, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == "u32",
        _ => false,
    }
}

fn attn_emits(k: &SageAttend, form: &dyn Stored) -> bool {
    form.name() == in_form(k.y_bf16)
}

fn attn_source_of(k: &SageAttend) -> Source {
    let mut defs = vec![("SAGE_Q_SMEM", k.q_smem), ("SAGE_RESCALE", k.rescale)];
    let flags = [
        (!k.fp8, "SAGE_PV_BF16"),
        (k.y_bf16, "SAGE_Y_BF16"),
        (k.fp8 && k.l_codes, "SAGE_L_CODES"),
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
    let written = in_bytes(k.y_bf16) * len;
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

fn inputs(tree: &Tree, site: &sites::Attend) -> Inputs {
    let a = &site.sizes;
    let peel = |t: T, w: usize| peel_row_slice(tree, t, a.queries, w, 8).unwrap_or((t, w, 0));
    Inputs {
        q: peel(site.q, a.heads * D),
        k: peel(site.k, a.kv_heads * D),
        v: peel(site.v, a.kv_heads * D),
    }
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let site: sites::Attend = tree.site(at)?;
    let bounds = site.packed?;
    let a = site.sizes;
    // Bidirectional packed rows only: one key range per query.
    if a.width != D
        || a.mask.causal()
        || a.queries == 0
        || a.queries != a.seen()
        || a.kv_heads == 0
        || !a.heads.is_multiple_of(a.kv_heads)
    {
        return None;
    }
    let target = Target {
        rows: tree.size(DimName::Rows).unwrap_or(a.queries as u64),
        chip: &tree.chip,
    };
    let tune = SageTune::at(&tree.knobs, target);
    if tune.enable() == 0 {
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
    let io = inputs(tree, &site);
    let smooth = tune.smooth_k() == 1;
    let chunks = tune.mean_chunks();
    let modes: &[bool] = if tune.fp8_pv() == 1 {
        &[true, false]
    } else {
        &[false]
    };
    let mut drafts = Vec::with_capacity(3 * modes.len());
    for (choice, &fp8) in modes.iter().enumerate() {
        let mut way = Vec::with_capacity(3);
        let mut reads = vec![Read::Node(io.q.0), Read::Node(io.k.0), Read::Node(io.v.0)];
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
            per_thread: tune.per_thread() == 1,
            chunks,
            strides: [io.q.1, io.k.1, io.v.1],
            offs: [io.q.2, io.k.2, io.v.2],
        };
        let pack = pack_bytes(a.queries, a.heads, a.kv_heads, fp8) / 4;
        way.push(Draft::new(prep, reads, pack));
        let attn = SageAttend {
            attn: a,
            fp8,
            y_bf16,
            l_codes: tune.l_codes() == 1,
            q_smem: if fp8 {
                tune.q_smem()
            } else {
                tune.bf16_q_smem()
            },
            rescale: tune.rescale(),
        };
        let pack_at = Read::Draft(way.len() - 1);
        way.push(Draft::new(attn, [pack_at, Read::Node(bounds)], site.out()));
        drafts.extend(way.into_iter().map(|d| d.choice(choice)));
    }
    Some(drafts)
}

cuda_rule!("flash_sage_d256", propose);
