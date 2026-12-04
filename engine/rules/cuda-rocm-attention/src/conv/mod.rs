//! Single-row fused CUDA conv with SiLU and per-head RMS.

use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, Extent, GUESS, Keeping, Kernel, KernelRef, Launch, Load, Needs, Read, Shape,
    Source, Step, T, Term, Tree, load_key,
};

const KERNEL: &str = include_str!("conv_fused.cu");
const MAX_HIST: usize = 16;
const WARP_THREADS: usize = 32;
const CHANNELS_PER_CTA: usize = WARP_THREADS * 4;

tessera_device::device_module!(
    conv_fused_source,
    conv_fused_with = Cuda("conv_fused.kernel", KERNEL)
);

fn pick_entry(commit: bool, bf16: bool, rms: bool) -> &'static str {
    if commit {
        return "cf_row1_commit";
    }
    match (rms, bf16) {
        (false, false) => "cf_row1_silu_f32",
        (false, true) => "cf_row1_silu_bf16",
        (true, false) => "cf_row1_rms_f32",
        (true, true) => "cf_row1_rms_bf16",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.rms_dim > 0 { "conv_silu_rms_cuda" } else { "conv_silu_cuda" }),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.width,
        self.taps,
        self.dilation,
        self.rms_dim,
    ],
    work = self.width * self.taps,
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
    )),
    commit = fused_commit,
)]
struct Row1ConvFused {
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
}

fn fused_source(k: &Row1ConvFused) -> Source {
    let entry = pick_entry(
        k.keeping == Keeping::Commits,
        k.w_form.name() == "bf16",
        k.rms_dim > 0,
    );
    conv_fused_with(entry, [])
}

fn fused_needs(_: &Row1ConvFused) -> Needs {
    needs(Backend::Cuda, 0, WARP_THREADS)
}

fn fused_accepts(k: &Row1ConvFused, input: usize, form: &dyn Stored) -> bool {
    k.w_form.taken(input, 1, form)
}

fn fused_commit(k: &Row1ConvFused) -> Option<KernelRef> {
    k.keeping.twin(|keeping| Row1ConvFused { keeping, ..*k })
}

fn fused_load(k: &Row1ConvFused, _: usize) -> Option<Load> {
    let c_blocks = k.width.div_ceil(CHANNELS_PER_CTA);
    let hist = (k.taps - 1) * k.dilation;
    let row_bytes = (4 * k.width) as f64;
    let state_bytes = (4 * hist * k.width) as f64;
    let w_bytes = k.w_form.bytes(k.width * k.taps) as f64;
    Some(Load {
        threads: c_blocks * WARP_THREADS,
        group: WARP_THREADS,
        trips: 1.0,
        reads: vec![row_bytes + state_bytes, w_bytes],
        written: row_bytes + state_bytes,
        flight: 1024.0,
        group_bytes: 0.0,
        ..Load::default()
    })
}

fn fused_launches(k: &Row1ConvFused, step: &Step) -> Vec<Launch> {
    let rows = k.keeping.rows(k.rows);
    let state = step.read(step.reads.len() - 1);
    let across = k.width.div_ceil(CHANNELS_PER_CTA);
    let shape = Shape::Grid {
        across,
        down: 1,
        threads: WARP_THREADS,
    };
    if k.keeping == Keeping::Commits {
        let hist = (k.taps - 1) * k.dilation;
        return vec![Launch {
            args: vec![
                step.read(0),
                step.read(2),
                step.read(3),
                state,
                k.keeping.keep(step),
                Arg::size(rows),
                Arg::count(k.seqs),
                Arg::count(k.width),
                Arg::count(hist),
            ],
            shape,
        }];
    }
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            state,
            step.out(),
            k.keeping.keep(step),
            Arg::value(&k.eps),
            Arg::value(&k.scale),
            Arg::size(rows),
            Arg::count(k.seqs),
            Arg::count(k.width),
            Arg::count(k.taps),
            Arg::count(k.dilation),
            Arg::count(k.rms_dim),
        ],
        shape,
    }]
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
    name = self.w_form.suffixed("conv_silu_tri_cuda"),
    sizes = [
        self.seqs,
        self.rows.most(),
        self.widths[0] + self.widths[1] + self.widths[2],
        self.taps,
        self.dilation,
    ],
    work = (self.widths[0] + self.widths[1] + self.widths[2]) * self.taps,
    guess = GUESS * 0.18,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, 0, WARP_THREADS),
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
    )),
)]
struct Row1ConvTri {
    seqs: usize,
    rows: Extent,
    widths: [usize; 3],
    taps: usize,
    dilation: usize,
    rms_dims: [usize; 3],
    eps: [f32; 3],
    scales: [f32; 3],
    w_form: &'static dyn Stored,
}

fn tri_source(k: &Row1ConvTri) -> Source {
    let entry = if k.w_form.name() == "bf16" {
        "cf_row1_tri_bf16"
    } else {
        "cf_row1_tri_f32"
    };
    conv_fused_with(entry, [])
}

fn tri_accepts(k: &Row1ConvTri, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => !form.narrow(),
        3 | 6 | 9 => form.name() == k.w_form.name(),
        2 | 4 | 5 | 7 | 8 | 10 => form.name() == "f32",
        _ => false,
    }
}

fn tri_emits_at(_: &Row1ConvTri, output: usize, form: &dyn Stored) -> bool {
    output >= 3 || form.name() == "f32"
}

fn tri_load(k: &Row1ConvTri, _: usize) -> Option<Load> {
    let blocks: usize = k.widths.iter().map(|w| w.div_ceil(CHANNELS_PER_CTA)).sum();
    let total_w: usize = k.widths.iter().sum();
    let hist = (k.taps - 1) * k.dilation;
    let row_bytes = (4 * total_w) as f64;
    let state_bytes = (4 * hist * total_w) as f64;
    let w_bytes = k.w_form.bytes(total_w * k.taps) as f64;
    Some(Load {
        threads: blocks * WARP_THREADS,
        group: WARP_THREADS,
        trips: 1.0,
        reads: vec![row_bytes + state_bytes, w_bytes],
        written: row_bytes + state_bytes,
        flight: 1024.0,
        group_bytes: 0.0,
        ..Load::default()
    })
}

fn tri_launches(k: &Row1ConvTri, step: &Step) -> Vec<Launch> {
    let b0 = k.widths[0].div_ceil(CHANNELS_PER_CTA);
    let b1 = k.widths[1].div_ceil(CHANNELS_PER_CTA);
    let b2 = k.widths[2].div_ceil(CHANNELS_PER_CTA);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.read(5),
        step.read(6),
        step.read(7),
        step.read(8),
        step.read(9),
        step.read(10),
        step.out(),
        step.out_at(1),
        step.out_at(2),
        Arg::value(&k.eps[0]),
        Arg::value(&k.scales[0]),
        Arg::value(&k.eps[1]),
        Arg::value(&k.scales[1]),
        Arg::value(&k.eps[2]),
        Arg::value(&k.scales[2]),
        Arg::size(k.rows),
        Arg::count(k.seqs),
        Arg::count(k.taps),
        Arg::count(k.dilation),
        Arg::count(k.widths[0]),
        Arg::count(k.widths[1]),
        Arg::count(k.widths[2]),
        Arg::count(k.rms_dims[0]),
        Arg::count(k.rms_dims[1]),
        Arg::count(k.rms_dims[2]),
        Arg::count(b0),
        Arg::count(b1),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: b0 + b1 + b2,
            down: 1,
            threads: WARP_THREADS,
        },
    }]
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

fn match_info(tree: &Tree, at: T) -> Option<ConvInfo> {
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
    if rows.most() != 1 {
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
    let seqs = *tree.fixed_kept(state_idx)?.first()?;
    let c_blocks = width.div_ceil(CHANNELS_PER_CTA);
    u32::try_from(seqs).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(taps).ok()?;
    u32::try_from(dilation).ok()?;
    u32::try_from(site.rms_dim).ok()?;
    u32::try_from(c_blocks.checked_mul(CHANNELS_PER_CTA)?).ok()?;
    seqs.checked_mul(hist)?.checked_mul(width)?;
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

fn find_tri(tree: &Tree, first: &ConvInfo) -> Option<Draft> {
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
        let Some(info) = match_info(tree, t) else {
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
    let kernel = Row1ConvTri {
        seqs: first.seqs,
        rows: first.rows,
        widths: [first.width, s1.width, s2.width],
        taps: first.taps,
        dilation: first.dilation,
        rms_dims: [first.rms_dim, s1.rms_dim, s2.rms_dim],
        eps: [first.eps, s1.eps, s2.eps],
        scales: [first.scale, s1.scale, s2.scale],
        w_form: first.w_form,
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
    Some(
        Draft::new(kernel, reads, first.width)
            .also(s1.out, s1.width)
            .also(s2.out, s2.width),
    )
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let info = match_info(tree, at)?;
    if let Some(tri) = find_tri(tree, &info) {
        return Some(vec![tri]);
    }
    let kernel = Row1ConvFused {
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
    };
    let reads = vec![
        Read::Node(info.x),
        Read::Node(info.w),
        Read::Node(info.slots),
        Read::Node(info.positions),
        Read::Kept(info.state_idx),
    ];
    Some(vec![Draft::new(kernel, reads, info.width)])
}

cuda_rule!("conv_silu_rms_cuda", propose);
