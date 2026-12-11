//! Fused NHWC CUDA GroupNorm (+ optional SiLU) rule.

use tessera_device::{cuda_rule, f32_only};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_linear::io::cuda_needs;
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree, load_key,
};

const SRC: &str = include_str!("kernel.cu");
const GN_THREADS: usize = 256;
const MAX_GROUPS: usize = 64;
const MAX_TILES: usize = 192;
const STATS_SMEM: usize = 512 * 3 * 4;
const APPLY_SMEM: usize = MAX_GROUPS * 2 * 4;

const F_X_BF16: u32 = 1 << 0;
const F_W_BF16: u32 = 1 << 1;
const F_B_BF16: u32 = 1 << 2;
const F_Y_BF16: u32 = 1 << 3;
const F_SILU: u32 = 1 << 4;

tessera_device::device_module!(gn_module, gn_module_with = Cuda("group_norm.kernel", SRC));

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn elem_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn tile_count(pixels: usize) -> usize {
    pixels.div_ceil(128).clamp(1, MAX_TILES)
}

/// Pass 1: per-tile Chan statistics for NHWC GroupNorm.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_group_norm_stats",
    sizes = [self.seqs, self.pixels, self.width, self.groups],
    work = self.seqs * self.pixels * self.width,
    order = Order::PerConfig,
    needs = cuda_needs(STATS_SMEM),
    accepts = stats_accepts,
    emits = f32_only,
    source = Source::cuda(gn_module(), "cuda_group_norm_stats_k"),
    launches = stats_launches,
    shape = Shape::grid((self.tiles, self.seqs), GN_THREADS),
    load = stats_load,
    load_key = load_key((
        self.seqs,
        self.pixels,
        self.width,
        self.groups,
        self.tiles,
        self.flags & F_X_BF16,
    )),
    shared,
    unproven,
    pdl,
)]
struct GroupNormStats {
    seqs: usize,
    pixels: usize,
    width: usize,
    groups: usize,
    tiles: usize,
    flags: u32,
}

fn stats_accepts(k: &GroupNormStats, input: usize, form: &dyn Stored) -> bool {
    input == 0 && form_bf16(form) == Some((k.flags & F_X_BF16) != 0)
}

fn stats_launches(k: &GroupNormStats, step: &Step) -> Vec<Launch> {
    let flags = k.flags & F_X_BF16;
    vec![Launch {
        shape: Shape::grid((k.tiles, k.seqs), GN_THREADS),
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(k.seqs),
            Arg::count(k.pixels),
            Arg::count(k.width),
            Arg::count(k.groups),
            Arg::count(k.tiles),
            Arg::value(&flags),
        ],
    }]
}

fn stats_load(k: &GroupNormStats, _: usize) -> Option<Load> {
    let x_bytes = elem_bytes((k.flags & F_X_BF16) != 0) * k.seqs * k.pixels * k.width;
    let out_bytes = 4 * k.seqs * k.tiles * k.groups * 3;
    Some(Load {
        threads: k.seqs * k.tiles * GN_THREADS,
        group: GN_THREADS,
        trips: k.pixels.div_ceil(k.tiles) as f64,
        trip: Ops {
            float: 3.0,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![x_bytes as f64],
        written: out_bytes as f64,
        flight: 512.0,
        group_bytes: STATS_SMEM as f64,
    })
}

/// Pass 2: finalize group stats and apply affine (+ optional SiLU).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if (self.flags & F_SILU) != 0 { "cuda_group_norm_silu" } else { "cuda_group_norm" },
    sizes = [self.seqs, self.pixels, self.width, self.groups],
    work = self.seqs * self.pixels * self.width,
    order = Order::PerConfig,
    needs = cuda_needs(APPLY_SMEM),
    accepts = apply_accepts,
    emits = form_bf16(form) == Some((self.flags & F_Y_BF16) != 0),
    source = Source::cuda(gn_module(), "cuda_group_norm_apply_k"),
    launches = apply_launches,
    shape = Shape::grid((self.tiles, self.seqs), GN_THREADS),
    load = apply_load,
    load_key = load_key((
        self.seqs,
        self.pixels,
        self.width,
        self.groups,
        self.tiles,
        self.eps.to_bits(),
        self.flags,
    )),
    unproven,
    pdl,
)]
struct GroupNormApply {
    seqs: usize,
    pixels: usize,
    width: usize,
    groups: usize,
    tiles: usize,
    eps: f32,
    flags: u32,
}

fn apply_accepts(k: &GroupNormApply, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some((k.flags & F_X_BF16) != 0),
        1 => form.name() == "f32",
        2 => form_bf16(form) == Some((k.flags & F_W_BF16) != 0),
        3 => form_bf16(form) == Some((k.flags & F_B_BF16) != 0),
        _ => false,
    }
}

fn apply_launches(k: &GroupNormApply, step: &Step) -> Vec<Launch> {
    vec![Launch {
        shape: Shape::grid((k.tiles, k.seqs), GN_THREADS),
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::count(k.seqs),
            Arg::count(k.pixels),
            Arg::count(k.width),
            Arg::count(k.groups),
            Arg::count(k.tiles),
            Arg::value(&k.eps),
            Arg::value(&k.flags),
        ],
    }]
}

fn apply_load(k: &GroupNormApply, _: usize) -> Option<Load> {
    let x_bytes = elem_bytes((k.flags & F_X_BF16) != 0) * k.seqs * k.pixels * k.width;
    let st_bytes = 4 * k.seqs * k.tiles * k.groups * 3;
    let w_bytes = elem_bytes((k.flags & F_W_BF16) != 0) * k.width;
    let b_bytes = elem_bytes((k.flags & F_B_BF16) != 0) * k.width;
    let y_bytes = elem_bytes((k.flags & F_Y_BF16) != 0) * k.seqs * k.pixels * k.width;
    Some(Load {
        threads: k.seqs * k.tiles * GN_THREADS,
        group: GN_THREADS,
        trips: k.pixels.div_ceil(k.tiles) as f64,
        trip: Ops {
            float: if (k.flags & F_SILU) != 0 { 4.0 } else { 2.0 },
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![
            x_bytes as f64,
            st_bytes as f64,
            w_bytes as f64,
            b_bytes as f64,
        ],
        written: y_bytes as f64,
        flight: 512.0,
        group_bytes: APPLY_SMEM as f64,
    })
}

/// Per-channel scale and shift rows from group statistics.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_group_norm_coef",
    sizes = [self.gn.seqs, self.gn.width, self.gn.groups, self.gn.tiles],
    work = self.gn.seqs * self.gn.width * self.gn.tiles,
    order = Order::PerConfig,
    needs = cuda_needs(APPLY_SMEM),
    accepts = coef_accepts,
    emits = f32_only,
    source = Source::cuda(gn_module(), "cuda_group_norm_coef_k"),
    launches = coef_launches,
    shape = Shape::grid((self.gn.seqs, 1), GN_THREADS),
    load = coef_load,
    load_key = load_key((
        self.gn.seqs,
        self.gn.width,
        self.gn.groups,
        self.gn.tiles,
        self.gn.eps.to_bits(),
        self.gn.flags & (F_W_BF16 | F_B_BF16),
    )),
    unproven,
    pdl,
)]
struct GroupNormCoef {
    gn: GroupNormApply,
}

fn coef_accepts(k: &GroupNormCoef, input: usize, form: &dyn Stored) -> bool {
    apply_accepts(&k.gn, input + 1, form)
}

fn coef_launches(k: &GroupNormCoef, step: &Step) -> Vec<Launch> {
    let g = &k.gn;
    vec![Launch {
        shape: Shape::grid((g.seqs, 1), GN_THREADS),
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(g.seqs),
            Arg::count(g.width),
            Arg::count(g.groups),
            Arg::count(g.tiles),
            Arg::value(&g.eps),
            Arg::value(&g.flags),
        ],
    }]
}

fn coef_load(k: &GroupNormCoef, _: usize) -> Option<Load> {
    let g = &k.gn;
    let st_bytes = 4 * g.seqs * g.tiles * g.groups * 3;
    let wb_bytes = 4 * g.width;
    Some(Load {
        threads: g.seqs * GN_THREADS,
        group: GN_THREADS,
        trips: g.tiles.div_ceil(32) as f64,
        trip: Ops {
            float: 8.0,
            loads: 3.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![st_bytes as f64, wb_bytes as f64, wb_bytes as f64],
        written: (8 * g.seqs * g.width) as f64,
        flight: 512.0,
        group_bytes: APPLY_SMEM as f64,
    })
}

// Off by default: a recipe turns it on with `enable=1`.
tessera_lower::knob_table! {
    kernel "cuda_group_norm" as GnTune;
    unroll = 4, knob 1..=8;
    enable = 0, knob 0..=1;
}

/// Streams `act(x * scale + shift)` over BF16 rows from coefficient rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if (self.flags & F_SILU) != 0 { "cuda_group_norm_silu" } else { "cuda_group_norm" },
    sizes = [self.seqs, self.pixels, self.width],
    work = self.seqs * self.pixels * self.width,
    order = Order::PerConfig,
    needs = cuda_needs(0),
    accepts = scale_accepts,
    emits = form.name() == "bf16",
    source = gn_module_with("cuda_group_norm_scale_k", [("GN_UNROLL", self.unroll)]),
    launches = scale_launches,
    shape = Shape::grid((self.blocks(), self.seqs), GN_THREADS),
    load = scale_load,
    load_key = load_key((self.seqs, self.pixels, self.width, self.flags, self.unroll)),
    in_place,
    unproven,
    pdl,
)]
struct GroupNormScale {
    seqs: usize,
    pixels: usize,
    width: usize,
    flags: u32,
    /// Rows each thread keeps in flight.
    unroll: usize,
}

impl GroupNormScale {
    fn blocks(&self) -> usize {
        let rows = GN_THREADS / (self.width / 8);
        self.pixels.div_ceil(rows * self.unroll)
    }
}

fn scale_accepts(_: &GroupNormScale, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "bf16",
        1 => form.name() == "f32",
        _ => false,
    }
}

fn scale_launches(k: &GroupNormScale, step: &Step) -> Vec<Launch> {
    vec![Launch {
        shape: Shape::grid((k.blocks(), k.seqs), GN_THREADS),
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.pixels),
            Arg::count(k.width),
            Arg::value(&k.flags),
        ],
    }]
}

fn scale_load(k: &GroupNormScale, _: usize) -> Option<Load> {
    let bytes = 2 * k.seqs * k.pixels * k.width;
    Some(Load {
        threads: k.seqs * k.blocks() * GN_THREADS,
        group: GN_THREADS,
        trips: k.unroll as f64,
        trip: Ops {
            float: if (k.flags & F_SILU) != 0 { 32.0 } else { 16.0 },
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![bytes as f64, (8 * k.seqs * k.width) as f64],
        written: bytes as f64,
        flight: 512.0,
        group_bytes: 0.0,
    })
}

fn peel_reshapes(tree: &Tree, mut t: T) -> T {
    while !tree.root(t) && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_)))) {
        t = tree.node(t).args[0];
    }
    t
}

fn only_reader(tree: &Tree, t: T, user: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && tree.readers_of(t).into_iter().all(|r| r == user)
}

fn peel_vec_op(tree: &Tree, at: T, stage: Stage, len: usize, width: usize) -> Option<(T, T)> {
    let node = tree.node(at);
    if node.term != Term::Stage(stage) || node.args.len() != 2 {
        return None;
    }
    let [a, b] = [node.args[0], node.args[1]];
    let is_vec = |v: T| tree.node(v).shape == [width];
    if tree.elements(a) == len && is_vec(b) {
        Some((a, b))
    } else if tree.elements(b) == len && is_vec(a) {
        Some((b, a))
    } else {
        None
    }
}

/// An NHWC GroupNorm (+ SiLU) ending at one node.
struct GnSite {
    x: T,
    weight: T,
    bias: T,
    seqs: usize,
    pixels: usize,
    width: usize,
    groups: usize,
    eps: f32,
    flags: u32,
}

impl GnSite {
    fn tiles(&self) -> usize {
        tile_count(self.pixels)
    }

    fn stats(&self) -> Draft {
        let kernel = GroupNormStats {
            seqs: self.seqs,
            pixels: self.pixels,
            width: self.width,
            groups: self.groups,
            tiles: self.tiles(),
            flags: self.flags,
        };
        let len = self.seqs * self.tiles() * self.groups * 3;
        Draft::new(kernel, [Read::Node(self.x)], len)
    }

    fn apply(&self) -> GroupNormApply {
        GroupNormApply {
            seqs: self.seqs,
            pixels: self.pixels,
            width: self.width,
            groups: self.groups,
            tiles: self.tiles(),
            eps: self.eps,
            flags: self.flags,
        }
    }
}

fn gn_site(tree: &Tree, at: T) -> Option<GnSite> {
    let (add_t, silu) = if tree.node(at).term == Term::Stage(Stage::Act(Act::Silu)) {
        let inner = *tree.node(at).args.first()?;
        if !only_reader(tree, inner, at) {
            return None;
        }
        (inner, true)
    } else {
        (at, false)
    };
    let len = tree.elements(at);
    let width = *tree.node(at).shape.last()?;
    if len == 0 || width == 0 || !len.is_multiple_of(width) {
        return None;
    }
    let (mul_t, bias_t) = peel_vec_op(tree, add_t, Stage::Add, len, width)?;
    if !only_reader(tree, mul_t, add_t) {
        return None;
    }
    let (norm_out, weight_t) = peel_vec_op(tree, mul_t, Stage::Mul, len, width)?;
    let perm2_t = peel_reshapes(tree, norm_out);
    if tree.root(perm2_t) {
        return None;
    }
    let Term::Op(Op::View(View::Permute(ref p2))) = tree.node(perm2_t).term else {
        return None;
    };
    if p2.as_slice() != [0, 2, 1, 3] {
        return None;
    }
    let [seqs, pixels, groups, per] = *tree.node(perm2_t).shape.as_slice() else {
        return None;
    };
    if seqs == 0
        || pixels == 0
        || groups == 0
        || groups > MAX_GROUPS
        || per == 0
        || groups * per != width
        || seqs * pixels * width != len
    {
        return None;
    }
    let rms_t = peel_reshapes(tree, tree.node(perm2_t).args[0]);
    if tree.root(rms_t) {
        return None;
    }
    let Term::Stage(Stage::Rms { eps }) = tree.node(rms_t).term else {
        return None;
    };
    let center_t = tree.node(rms_t).args[0];
    if tree.root(center_t) || tree.node(center_t).term != Term::Stage(Stage::Center) {
        return None;
    }
    if tree.node(center_t).shape.last() != Some(&(pixels * per)) {
        return None;
    }
    let perm1_t = peel_reshapes(tree, tree.node(center_t).args[0]);
    if tree.root(perm1_t) {
        return None;
    }
    let Term::Op(Op::View(View::Permute(ref p1))) = tree.node(perm1_t).term else {
        return None;
    };
    if p1.as_slice() != [0, 2, 1, 3] || tree.node(perm1_t).shape != [seqs, groups, pixels, per] {
        return None;
    }
    let x_t = peel_reshapes(tree, tree.node(perm1_t).args[0]);
    if tree.elements(x_t) != len {
        return None;
    }

    let x_bf16 = form_bf16(plain(tree.node(x_t).form))?;
    let w_bf16 = form_bf16(plain(tree.node(weight_t).form))?;
    let b_bf16 = form_bf16(plain(tree.node(bias_t).form))?;
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    for v in [seqs, pixels, width, groups, tile_count(pixels)] {
        u32::try_from(v).ok()?;
    }
    let flags = (u32::from(x_bf16) * F_X_BF16)
        | (u32::from(w_bf16) * F_W_BF16)
        | (u32::from(b_bf16) * F_B_BF16)
        | (u32::from(y_bf16) * F_Y_BF16)
        | (u32::from(silu) * F_SILU);
    Some(GnSite {
        x: x_t,
        weight: weight_t,
        bias: bias_t,
        seqs,
        pixels,
        width,
        groups,
        eps,
        flags,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if GnTune::of(&tree.knobs).enable() == 0 {
        return None;
    }
    let s = gn_site(tree, at)?;
    let len = s.seqs * s.pixels * s.width;
    let vecs = s.width / 8;
    let bf16 = F_X_BF16 | F_Y_BF16;
    // BF16 rows a block splits into whole 16-byte vectors stream.
    if (s.flags & bf16) == bf16 && s.width.is_multiple_of(8) && GN_THREADS.is_multiple_of(vecs) {
        let target = Target {
            rows: (s.seqs * s.pixels) as u64,
            chip: &tree.chip,
        };
        let scale = GroupNormScale {
            seqs: s.seqs,
            pixels: s.pixels,
            width: s.width,
            flags: s.flags,
            unroll: GnTune::at(&tree.knobs, target).unroll(),
        };
        let coef = GroupNormCoef { gn: s.apply() };
        let coef_reads = [Read::Draft(0), Read::Node(s.weight), Read::Node(s.bias)];
        return Some(vec![
            s.stats(),
            Draft::new(coef, coef_reads, s.seqs * 2 * s.width),
            Draft::new(scale, [Read::Node(s.x), Read::Draft(1)], len),
        ]);
    }
    let reads = [
        Read::Node(s.x),
        Read::Draft(0),
        Read::Node(s.weight),
        Read::Node(s.bias),
    ];
    Some(vec![s.stats(), Draft::new(s.apply(), reads, len)])
}

cuda_rule!("cuda_group_norm", propose);
