//! Fused CUDA/ROCm decode conv with SiLU and per-head RMS.

use tessera_device::{Backend, cuda_prefixed, cuda_rule, f32_only, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Ops, Read, Shape,
    Source, Step, T, Term, Tree, load_key, plan_target,
};

const KERNEL: &str = include_str!("conv_fused.cu");
const MAX_HIST: usize = 16;
const WARP_THREADS: usize = 32;
const CHANNELS_PER_CTA: usize = WARP_THREADS * 4;
/// GB10: from here a tiled span conv beats the walk.
const WALK_ROWS: usize = 65;
/// Rows pass to the kernel as a `u32`.
const WALK_MOST: u64 = u32::MAX as u64;

tessera_registry::knob_table! {
    kernel "conv_silu_rms_cuda" as WalkTune;
    walk_rows = WALK_ROWS, knob 2..=WALK_MOST;
    min_blocks, knob 1..=16, unset;
    tri = 1, knob 0..=1;
}

tessera_registry::knob_table! {
    kernel "conv_silu_rms_rocm" as RocmTune;
    walk_rows = WALK_ROWS, knob 2..=WALK_MOST;
    waves_per_eu, knob 1..=16, unset;
}

fn rocm_source(waves: Option<usize>, entry: &'static str) -> Source {
    Source::rocm(
        cuda_prefixed(rocm_conv_source(), waves.map(|v| ("CF_WAVES", v))),
        entry,
    )
}

tessera_device::device_module!(
    conv_fused_source,
    conv_fused_with = Cuda("conv_fused.kernel", KERNEL)
);
tessera_device::device_module!(rocm_conv_source = Rocm("conv_fused.kernel", KERNEL));

fn pick_entry(multi: bool, commit: bool, bf16: bool, rms: bool) -> &'static str {
    match (multi, commit, rms, bf16) {
        (false, true, _, _) => "cf_row1_commit",
        (false, false, false, false) => "cf_row1_silu_f32",
        (false, false, false, true) => "cf_row1_silu_bf16",
        (false, false, true, false) => "cf_row1_rms_f32",
        (false, false, true, true) => "cf_row1_rms_bf16",
        (true, true, _, _) => "cf_rows_commit",
        (true, false, false, false) => "cf_rows_silu_f32",
        (true, false, false, true) => "cf_rows_silu_bf16",
        (true, false, true, false) => "cf_rows_rms_f32",
        (true, false, true, true) => "cf_rows_rms_bf16",
    }
}

/// Multi-row launches run one CTA row per slot.
fn multi(rows: Extent) -> bool {
    rows.most() > 1
}

/// CTA rows: one per slot when there are many rows.
fn grid_down(rows: Extent, seqs: usize) -> usize {
    if multi(rows) { seqs } else { 1 }
}

/// Each slot's CTA walks its rows. Idle slots only scan.
fn walk_load(blocks: usize, rows: Extent, seqs: usize, reads: Vec<f64>, written: f64) -> Load {
    let most = rows.most().max(1);
    let (trip, flight) = if multi(rows) {
        // Row math splits over slots. Every CTA scans each row.
        let share = 1.0 / seqs.max(1) as f64;
        let scan = most.div_ceil(WARP_THREADS) as f64 * 4.0 / most as f64;
        let trip = Ops {
            float: 48.0 * share,
            int: 16.0 * share + scan,
            special: 8.0 * share,
            // One slot may hold every row, each awaiting a load.
            loads: 1.0,
            stores: share,
            fresh: 1.0,
            width: 16.0,
            ..Ops::default()
        };
        (trip, 16.0)
    } else {
        (Ops::default(), 1024.0)
    };
    Load {
        threads: blocks * grid_down(rows, seqs) * WARP_THREADS,
        group: WARP_THREADS,
        trips: most as f64,
        trip,
        reads,
        written,
        flight,
        group_bytes: 0.0,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(match (self.rocm, self.rms_dim > 0) {
        (true, true) => "conv_silu_rms_rocm",
        (true, false) => "conv_silu_rocm",
        (false, true) => "conv_silu_rms_cuda",
        (false, false) => "conv_silu_cuda",
    }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        self.rms_dim,
    ],
    work = self.rows.most() * self.width * self.taps,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = fused_needs(self),
    accepts = fused_accepts,
    emits = f32_only,
    source = fused_source(self),
    launches = fused_launches,
    load = fused_load,
    load_key = load_key((
        self.keeping == Keeping::Commits,
        self.seqs,
        self.rows,
        self.width,
        self.taps,
        self.dilation,
        self.rms_dim,
        self.w_form.name(),
        self.rocm,
        self.bound,
    )),
    commit = fused_commit,
)]
struct ConvFused {
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    keeping: Keeping,
    w_form: &'static dyn Stored,
    rocm: bool,
    bound: Option<usize>,
}

fn fused_source(k: &ConvFused) -> Source {
    let entry = pick_entry(
        multi(k.rows),
        k.keeping == Keeping::Commits,
        k.w_form.name() == "bf16",
        k.rms_dim > 0,
    );
    if k.rocm {
        rocm_source(k.bound, entry)
    } else {
        conv_fused_with(entry, k.bound.map(|mb| ("CF_MIN_BLOCKS", mb)))
    }
}

fn fused_needs(k: &ConvFused) -> Needs {
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    needs(backend, 0, WARP_THREADS)
}

fn fused_accepts(k: &ConvFused, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn fused_commit(k: &ConvFused) -> Option<KernelRef> {
    k.keeping.twin(|keeping| ConvFused { keeping, ..*k })
}

fn fused_load(k: &ConvFused, _: usize) -> Option<Load> {
    let c_blocks = k.width.div_ceil(CHANNELS_PER_CTA);
    let hist = (k.taps - 1) * k.dilation;
    let row_bytes = (4 * k.rows.most() * k.width) as f64;
    let state_bytes = (4 * hist * k.width * k.rows.most().min(k.seqs)) as f64;
    let w_bytes = k.w_form.bytes(k.width * k.taps) as f64;
    let reads = vec![row_bytes + state_bytes, w_bytes];
    Some(walk_load(
        c_blocks,
        k.rows,
        k.seqs,
        reads,
        row_bytes + state_bytes,
    ))
}

fn fused_launches(k: &ConvFused, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let state = step.read(step.reads.len() - 1);
    let shape = Shape::grid(
        (
            k.width.div_ceil(CHANNELS_PER_CTA),
            grid_down(k.rows, k.seqs),
        ),
        WARP_THREADS,
    );
    let mut args = if k.keeping == Keeping::Commits {
        vec![
            step.read(0),
            step.read(2),
            step.read(3),
            state,
            k.keeping.keep(step),
        ]
    } else {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            state,
            step.out(),
            k.keeping.keep(step),
            Arg::value(&k.eps),
            Arg::value(&k.scale),
        ]
    };
    args.extend([Arg::size(rows), Arg::count(k.seqs), Arg::count(k.width)]);
    if k.keeping == Keeping::Commits {
        args.push(Arg::count((k.taps - 1) * k.dilation));
    } else {
        args.extend([
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::count(k.rms_dim),
        ]);
    }
    vec![Launch { args, shape }]
}

struct FusedSite {
    conv: T,
    rms_dim: usize,
    eps: f32,
    scale: f32,
}

fn match_site(tree: &Tree, at: T) -> Option<FusedSite> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    if node.term == Term::Stage(Stage::Act(Act::Silu)) {
        let [conv] = node.args[..] else {
            return None;
        };
        if matches!(tree.node(conv).term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
            return Some(FusedSite {
                conv,
                rms_dim: 0,
                eps: 0.0,
                scale: 1.0,
            });
        }
        return None;
    }
    let (scale, rms_t) = match node.term {
        Term::Stage(Stage::Scale(s)) => {
            let [inner] = node.args[..] else {
                return None;
            };
            if tree.root(inner) {
                return None;
            }
            (s, inner)
        }
        Term::Stage(Stage::Rms { .. }) => (1.0, at),
        _ => return None,
    };
    let rms_node = tree.node(rms_t);
    let Term::Stage(Stage::Rms { eps }) = rms_node.term else {
        return None;
    };
    if rms_node.form.name() != "f32" || !eps.is_finite() || eps < 0.0 || !scale.is_finite() {
        return None;
    }
    let rms_dim = *rms_node.shape.last()?;
    if !(4..=CHANNELS_PER_CTA).contains(&rms_dim) || !rms_dim.is_power_of_two() {
        return None;
    }
    let [mut mid] = rms_node.args[..] else {
        return None;
    };
    if matches!(tree.node(mid).term, Term::Op(Op::View(View::Reshape(_)))) {
        if tree.root(mid) || tree.node(mid).form.name() != "f32" {
            return None;
        }
        let [inner] = tree.node(mid).args[..] else {
            return None;
        };
        mid = inner;
    }
    let [conv] = *tree.inner(mid, &Term::Stage(Stage::Act(Act::Silu)))? else {
        return None;
    };
    if tree.node(mid).form.name() != "f32" {
        return None;
    }
    let conv_node = tree.node(conv);
    if !matches!(conv_node.term, Term::Op(Op::Conv(c)) if c.state.is_some()) {
        return None;
    }
    let width = *conv_node.shape.last()?;
    if !width.is_multiple_of(CHANNELS_PER_CTA) || tree.elements(at) != tree.elements(conv) {
        return None;
    }
    Some(FusedSite {
        conv,
        rms_dim,
        eps,
        scale,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.rocm { "conv_silu_tri_rocm" } else { "conv_silu_tri_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.widths[0] + self.widths[1] + self.widths[2],
        self.taps,
        self.dilation,
    ],
    work = self.rows.most() * (self.widths[0] + self.widths[1] + self.widths[2]) * self.taps,
    guess = GUESS * 0.18,
    order = Order::PerConfig,
    needs = needs(if self.rocm { Backend::Rocm } else { Backend::Cuda }, 0, WARP_THREADS),
    accepts = tri_accepts,
    emits = f32_only,
    emits_at = tri_emits_at,
    source = tri_source(self),
    launches = tri_launches,
    load = tri_load,
    load_key = load_key((
        self.seqs,
        self.rows,
        self.widths,
        self.taps,
        self.dilation,
        self.rms_dims,
        self.w_form.name(),
        self.rocm,
        self.bound,
    )),
)]
struct ConvTri {
    seqs: usize,
    rows: Extent,
    widths: [usize; 3],
    taps: usize,
    dilation: usize,
    rms_dims: [usize; 3],
    eps: [f32; 3],
    scales: [f32; 3],
    w_form: &'static dyn Stored,
    rocm: bool,
    bound: Option<usize>,
}

fn tri_source(k: &ConvTri) -> Source {
    let entry = match (multi(k.rows), k.w_form.name() == "bf16") {
        (false, false) => "cf_row1_tri_f32",
        (false, true) => "cf_row1_tri_bf16",
        (true, false) => "cf_rows_tri_f32",
        (true, true) => "cf_rows_tri_bf16",
    };
    if k.rocm {
        rocm_source(k.bound, entry)
    } else {
        conv_fused_with(entry, k.bound.map(|mb| ("CF_MIN_BLOCKS", mb)))
    }
}

fn tri_accepts(k: &ConvTri, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => !form.narrow(),
        3 | 6 | 9 => form.name() == k.w_form.name(),
        2 | 4 | 5 | 7 | 8 | 10 => form.name() == "f32",
        _ => false,
    }
}

fn tri_emits_at(_: &ConvTri, output: usize, form: &dyn Stored) -> bool {
    output >= 3 || form.name() == "f32"
}

fn tri_load(k: &ConvTri, _: usize) -> Option<Load> {
    let blocks: usize = k.widths.iter().map(|w| w.div_ceil(CHANNELS_PER_CTA)).sum();
    let total_w: usize = k.widths.iter().sum();
    let hist = (k.taps - 1) * k.dilation;
    let row_bytes = (4 * k.rows.most() * total_w) as f64;
    let state_bytes = (4 * hist * total_w * k.rows.most().min(k.seqs)) as f64;
    let w_bytes = k.w_form.bytes(total_w * k.taps) as f64;
    let reads = vec![row_bytes + state_bytes, w_bytes];
    Some(walk_load(
        blocks,
        k.rows,
        k.seqs,
        reads,
        row_bytes + state_bytes,
    ))
}

fn tri_launches(k: &ConvTri, step: &Step) -> Vec<Launch> {
    let b = k.widths.map(|w| w.div_ceil(CHANNELS_PER_CTA));
    let mut args: Vec<Arg> = (0..11).map(|i| step.read(i)).collect();
    args.extend([step.out(), step.out_at(1), step.out_at(2)]);
    for i in 0..3 {
        args.extend([Arg::value(&k.eps[i]), Arg::value(&k.scales[i])]);
    }
    args.extend([
        Arg::size(k.rows),
        Arg::count(k.seqs),
        Arg::count(k.taps),
        Arg::count(k.dilation),
    ]);
    args.extend(k.widths.into_iter().chain(k.rms_dims).map(Arg::count));
    args.extend([Arg::count(b[0]), Arg::count(b[1])]);
    let shape = Shape::grid(
        (b[0] + b[1] + b[2], grid_down(k.rows, k.seqs)),
        WARP_THREADS,
    );
    vec![Launch { args, shape }]
}

struct ConvInfo {
    out: T,
    x: T,
    w: T,
    slots: T,
    positions: T,
    state_idx: u32,
    seqs: usize,
    rows: Extent,
    width: usize,
    taps: usize,
    dilation: usize,
    rms_dim: usize,
    eps: f32,
    scale: f32,
    w_form: &'static dyn Stored,
}

fn match_info(tree: &Tree, at: T, rocm: bool) -> Option<ConvInfo> {
    let site = match_site(tree, at)?;
    let conv = tree.node(site.conv);
    let Term::Op(Op::Conv(c)) = conv.term else {
        return None;
    };
    let state_idx = c.state?;
    let [x, w, slots, positions] = conv.args[..] else {
        return None;
    };
    if conv.shape.len() != 2 || conv.form.name() != "f32" || tree.node(x).form.name() != "f32" {
        return None;
    }
    let rows = tree.node(x).extents[0];
    if rows.most() == 0 {
        return None;
    }
    let width = conv.shape[1];
    if !width.is_multiple_of(4) {
        return None;
    }
    let w_node = tree.node(w);
    if w_node.shape.len() != 2 || w_node.shape[0] != width {
        return None;
    }
    let w_form = plain(w_node.form);
    if !matches!(w_form.name(), "f32" | "bf16") {
        return None;
    }
    let taps = w_node.shape[1];
    let dilation = c.dilation as usize;
    let hist = taps.checked_sub(1)?.checked_mul(dilation)?;
    if hist == 0 || hist > MAX_HIST || taps > MAX_HIST {
        return None;
    }
    // The multi-row body has four taps and no dilation.
    let target = plan_target(tree, rows.most());
    let walk_rows = if rocm {
        RocmTune::at(&tree.knobs, target).walk_rows()
    } else {
        WalkTune::at(&tree.knobs, target).walk_rows()
    };
    if multi(rows) && (taps != 4 || dilation != 1 || rows.most() >= walk_rows) {
        return None;
    }
    let seqs = *tree.fixed_kept(state_idx)?.first()?;
    let c_blocks = width.div_ceil(CHANNELS_PER_CTA);
    u32::try_from(seqs).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(taps).ok()?;
    u32::try_from(dilation).ok()?;
    u32::try_from(site.rms_dim).ok()?;
    u32::try_from(c_blocks.checked_mul(CHANNELS_PER_CTA)?).ok()?;
    u32::try_from(rows.most()).ok()?;
    seqs.checked_mul(hist)?.checked_mul(width)?;
    rows.most().checked_mul(width)?;
    Some(ConvInfo {
        out: at,
        x,
        w,
        slots,
        positions,
        state_idx,
        seqs,
        rows,
        width,
        taps,
        dilation,
        rms_dim: site.rms_dim,
        eps: site.eps,
        scale: site.scale,
        w_form,
    })
}

fn feeds_post(tree: &Tree, t: T) -> bool {
    let reader = |u: T| {
        if tree.root(u) || tree.outputs.iter().any(|(o, _)| *o == u) {
            return None;
        }
        ((u.0 + 1)..tree.len() as u32)
            .map(T)
            .find(|&v| tree.node(v).args.contains(&u))
    };
    let Some(r1) = reader(t) else {
        return false;
    };
    match (&tree.node(t).term, &tree.node(r1).term) {
        (Term::Stage(Stage::Rms { .. }), Term::Stage(Stage::Scale(_))) => true,
        (Term::Stage(Stage::Act(Act::Silu)), Term::Stage(Stage::Rms { .. })) => true,
        (Term::Stage(Stage::Act(Act::Silu)), Term::Op(Op::View(View::Reshape(_)))) => reader(r1)
            .is_some_and(|r2| matches!(tree.node(r2).term, Term::Stage(Stage::Rms { .. }))),
        _ => false,
    }
}

fn find_tri(tree: &Tree, first: &ConvInfo, rocm: bool, bound: Option<usize>) -> Option<Draft> {
    if tree.keeping() != Keeping::Stores || feeds_post(tree, first.out) {
        return None;
    }
    let at = first.out;
    let floor = first
        .slots
        .0
        .max(first.positions.0)
        .max(at.0.saturating_sub(256));
    let mut sibs = Vec::with_capacity(2);
    for i in ((floor + 1)..at.0).rev() {
        let t = T(i);
        if !matches!(
            tree.node(t).term,
            Term::Stage(Stage::Act(Act::Silu) | Stage::Rms { .. } | Stage::Scale(_))
        ) {
            continue;
        }
        let Some(info) = match_info(tree, t, rocm) else {
            continue;
        };
        if info.slots != first.slots
            || info.positions != first.positions
            || info.seqs != first.seqs
            || info.taps != first.taps
            || info.dilation != first.dilation
            || info.w_form.name() != first.w_form.name()
            || info.state_idx == first.state_idx
            || sibs
                .iter()
                .any(|s: &ConvInfo| s.state_idx == info.state_idx)
            || feeds_post(tree, t)
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        sibs.push(info);
        if sibs.len() == 2 {
            break;
        }
    }
    if sibs.len() != 2 {
        return None;
    }
    let [s1, s2] = [sibs.remove(0), sibs.remove(0)];
    let kernel = ConvTri {
        seqs: first.seqs,
        rows: first.rows,
        widths: [first.width, s1.width, s2.width],
        taps: first.taps,
        dilation: first.dilation,
        rms_dims: [first.rms_dim, s1.rms_dim, s2.rms_dim],
        eps: [first.eps, s1.eps, s2.eps],
        scales: [first.scale, s1.scale, s2.scale],
        w_form: first.w_form,
        rocm,
        bound,
    };
    let reads = vec![
        Read::Node(first.slots),
        Read::Node(first.positions),
        Read::Node(first.x),
        Read::Node(first.w),
        Read::Kept(first.state_idx),
        Read::Node(s1.x),
        Read::Node(s1.w),
        Read::Kept(s1.state_idx),
        Read::Node(s2.x),
        Read::Node(s2.w),
        Read::Kept(s2.state_idx),
    ];
    let rows = first.rows.most();
    Some(
        Draft::new(kernel, reads, rows * first.width)
            .also(s1.out, rows * s1.width)
            .also(s2.out, rows * s2.width),
    )
}

fn propose_with(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let info = match_info(tree, at, rocm)?;
    let target = plan_target(tree, info.rows.most());
    let (bound, try_tri) = if rocm {
        (RocmTune::at(&tree.knobs, target).waves_per_eu(), true)
    } else {
        let tune = WalkTune::at(&tree.knobs, target);
        (tune.min_blocks(), tune.tri() > 0)
    };
    if try_tri && let Some(tri) = find_tri(tree, &info, rocm, bound) {
        return Some(vec![tri]);
    }
    let kernel = ConvFused {
        seqs: info.seqs,
        rows: info.rows,
        width: info.width,
        taps: info.taps,
        dilation: info.dilation,
        rms_dim: info.rms_dim,
        eps: info.eps,
        scale: info.scale,
        keeping: tree.keeping(),
        w_form: info.w_form,
        rocm,
        bound,
    };
    let reads = vec![
        Read::Node(info.x),
        Read::Node(info.w),
        Read::Node(info.slots),
        Read::Node(info.positions),
        Read::Kept(info.state_idx),
    ];
    Some(vec![Draft::new(
        kernel,
        reads,
        info.rows.most() * info.width,
    )])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_with(tree, at, true)
}

cuda_rule!("conv_silu_rms_cuda", propose);
rocm_rule!("conv_silu_rms_rocm", propose_rocm);
