//! Warp-split-K narrow and multi-output MXFP8 CUDA decode GEMV.

use crate::{MatmulSite, match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Order, Stage};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

pub(crate) const SRC: &str = include_str!("mxfp8_narrow.cu");
const MAX_NARROW_N: usize = 512;
const MIN_NARROW_K: usize = 2048;
const MIN_MULTI_N: usize = 512;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("mxfp8_narrow.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "mxfp8_narrow" as NarrowTune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint = 0, knob 0..=2;
    unroll = 8, knob 1..=8;
    max_narrow_n = MAX_NARROW_N, knob 0..=8192;
    min_narrow_k = MIN_NARROW_K, knob 256..=16384;
}

tessera_lower::knob_table! {
    kernel "mxfp8_multi" as MultiTune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint = 0, knob 0..=2;
    unroll = 4, knob 1..=8;
}

/// Narrow (`count == 1`) or multi-output (`count == 2..=3`) MXFP8 GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.count == 1 { "cuda_gemv_mxfp8_narrow" } else { "cuda_gemv_mxfp8_multi" },
    sizes = [1, self.total_n(), self.k],
    work = self.total_n() * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    emits_at = kernel_emits_at,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((
        self.count,
        self.ns,
        self.k,
        self.x_bf16,
        self.y_bf16,
        self.warps,
        self.min_blocks,
        self.load_hint,
        self.unroll,
    )),
)]
struct Mxfp8Gemv {
    count: u8,
    ns: [usize; 3],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    warps: usize,
    min_blocks: usize,
    load_hint: usize,
    unroll: usize,
    form: &'static dyn Stored,
}

impl Mxfp8Gemv {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
}

fn kernel_needs(k: &Mxfp8Gemv) -> Needs {
    let smem = if k.count == 1 {
        k.warps * 268 * 4 + k.warps * 4
    } else {
        1024 * 4 + k.warps * 268 * 4
    };
    needs(Backend::Cuda, smem, k.warps * 32)
}

fn kernel_accepts(k: &Mxfp8Gemv, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        plain_bf16(form) == Some(k.x_bf16)
    } else if input <= k.count as usize {
        form.name() == k.form.name()
    } else {
        false
    }
}

fn kernel_emits(k: &Mxfp8Gemv, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn kernel_emits_at(k: &Mxfp8Gemv, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        plain_bf16(form) == Some(k.y_bf16)
    } else {
        true
    }
}

fn kernel_source(k: &Mxfp8Gemv) -> Source {
    let (entry, mut defs) = match k.count {
        1 => (
            "tessera_mxfp8_narrow",
            vec![
                ("MN_WARPS", k.warps),
                ("MN_BLK", k.min_blocks),
                ("MN_LOAD", k.load_hint),
                ("MN_UNROLL", k.unroll),
            ],
        ),
        c => (
            if c == 2 {
                "tessera_mxfp8_multi2"
            } else {
                "tessera_mxfp8_multi3"
            },
            vec![
                ("MM_WARPS", k.warps),
                ("MM_BLK", k.min_blocks),
                ("MN_LOAD", k.load_hint),
                ("MM_UNROLL", k.unroll),
            ],
        ),
    };
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    cuda_source_with(entry, defs)
}

fn kernel_shape(k: &Mxfp8Gemv) -> Shape {
    let grid_x = if k.count > 1 {
        k.total_n() / k.warps
    } else {
        k.ns[0]
    };
    Shape::grid((grid_x, 1), k.warps * 32)
}

fn kernel_launches(k: &Mxfp8Gemv, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(2 + 3 * c);
    args.push(step.read(0));
    for i in 0..c {
        args.push(step.read(1 + i));
    }
    for i in 0..c {
        args.push(if c == 1 { step.out() } else { step.out_at(i) });
    }
    for i in 0..c {
        args.push(Arg::count(k.ns[i]));
    }
    args.push(Arg::count(k.k));
    vec![Launch {
        args,
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Mxfp8Gemv, _: usize) -> Option<Load> {
    let c = k.count as usize;
    let total_n = k.total_n();
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let threads = k.warps * 32;
    let (groups, trips, shared, width, reads) = if c == 1 {
        (
            total_n,
            (k.k as f64 / (k.warps * 1024) as f64).max(1.0),
            2.0,
            48.0,
            vec![k.form.bytes(total_n * k.k) as f64, (k.k * x_w) as f64],
        )
    } else {
        let mut r = Vec::with_capacity(1 + c);
        r.push((k.k * x_w) as f64);
        for &n in &k.ns[..c] {
            r.push(k.form.bytes(n * k.k) as f64);
        }
        (total_n / k.warps, (k.k / 1024) as f64, 3.0, 16.0, r)
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        trip: Ops {
            float: 40.0,
            int: 48.0,
            loads: 3.0,
            width,
            fresh: 1.0,
            shared,
            e4m3: 32.0,
            ..Ops::default()
        },
        reads,
        written: (total_n * y_w) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn row1<'a>(tree: &'a Tree<'_>) -> Target<'a> {
    Target {
        rows: 1,
        chip: &tree.chip,
    }
}

fn propose_narrow(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "mxfp8", 1024)?;
    if site.m != 1 || site.n == 0 {
        return None;
    }
    let tune = NarrowTune::at(&tree.knobs, row1(tree));
    if site.n > tune.max_narrow_n() || site.k < tune.min_narrow_k() {
        return None;
    }
    let chunks = site.k / 1024;
    let kernel = Mxfp8Gemv {
        count: 1,
        ns: [site.n, 0, 0],
        k: site.k,
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        warps: tune.warps().min(chunks).max(1),
        min_blocks: tune.min_blocks(),
        load_hint: tune.load_hint(),
        unroll: tune.unroll(),
        form: site.form,
    };
    Some(vec![Draft::new(kernel, [site.x_t, site.w_t], site.n)])
}

fn feeds_epilogue(tree: &Tree, t: T) -> bool {
    if tree.root(t) {
        return false;
    }
    let mut readers = ((t.0 + 1)..tree.len() as u32)
        .map(T)
        .filter(|&u| tree.node(u).args.contains(&t));
    let (Some(u), None) = (readers.next(), readers.next()) else {
        return false;
    };
    matches!(
        tree.node(u).term,
        Term::Stage(Stage::Add | Stage::Mul | Stage::Act(_))
    )
}

type SiblingGroup = (MatmulSite, Vec<(T, T, usize)>);

fn find_siblings(tree: &Tree, at: T, warps: usize) -> Option<SiblingGroup> {
    let first = match_matmul(tree, at, "mxfp8", 1024)?;
    if first.m != 1 || first.n == 0 || !first.n.is_multiple_of(warps) || feeds_epilogue(tree, at) {
        return None;
    }
    let want_c = tree.compute_at(at);
    let mut group = Vec::with_capacity(3);
    group.push((at, first.w_t, first.n));
    for i in ((first.x_t.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(s) = match_matmul(tree, t, "mxfp8", 1024) else {
            continue;
        };
        if s.x_t == first.x_t
            && s.m == 1
            && s.k == first.k
            && s.x_bf16 == first.x_bf16
            && s.y_bf16 == first.y_bf16
            && s.n > 0
            && s.n.is_multiple_of(warps)
            && tree.compute_at(t) == want_c
            && !tree.outputs.iter().any(|(o, _)| *o == t)
            && !((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
            && !feeds_epilogue(tree, t)
        {
            group.push((t, s.w_t, s.n));
            if group.len() == 3 {
                break;
            }
        }
    }
    let total_n: usize = group.iter().map(|&(_, _, n)| n).sum();
    if group.len() < 2 || total_n < MIN_MULTI_N {
        return None;
    }
    Some((first, group))
}

pub(crate) fn has_multi_sibling(tree: &Tree, at: T) -> bool {
    let warps = MultiTune::at(&tree.knobs, row1(tree)).warps();
    let Some(first) = match_matmul(tree, at, "mxfp8", 1024) else {
        return false;
    };
    if first.m != 1 || first.n == 0 || !first.n.is_multiple_of(warps) || feeds_epilogue(tree, at) {
        return false;
    }
    let want_c = tree.compute_at(at);
    for i in (first.x_t.0 + 1)..tree.len() as u32 {
        let t = T(i);
        if t == at {
            continue;
        }
        let Some(s) = match_matmul(tree, t, "mxfp8", 1024) else {
            continue;
        };
        if s.x_t != first.x_t
            || s.m != 1
            || s.k != first.k
            || s.x_bf16 != first.x_bf16
            || s.y_bf16 != first.y_bf16
            || s.n == 0
            || !s.n.is_multiple_of(warps)
            || tree.compute_at(t) != want_c
            || feeds_epilogue(tree, t)
            || first.n + s.n < MIN_MULTI_N
        {
            continue;
        }
        let (early, late) = if at.0 < t.0 { (at, t) } else { (t, at) };
        if !tree.outputs.iter().any(|(o, _)| *o == early)
            && !((early.0 + 1)..late.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&early))
        {
            return true;
        }
    }
    false
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tune = MultiTune::at(&tree.knobs, row1(tree));
    let warps = tune.warps();
    let (first, group) = find_siblings(tree, at, warps)?;
    let mut ns = [0usize; 3];
    let mut reads = Vec::with_capacity(1 + group.len());
    reads.push(Read::Node(first.x_t));
    for (idx, &(_, w, n)) in group.iter().enumerate() {
        ns[idx] = n;
        reads.push(Read::Node(w));
    }
    let kernel = Mxfp8Gemv {
        count: group.len() as u8,
        ns,
        k: first.k,
        x_bf16: first.x_bf16,
        y_bf16: first.y_bf16,
        warps,
        min_blocks: tune.min_blocks(),
        load_hint: tune.load_hint(),
        unroll: tune.unroll(),
        form: first.form,
    };
    let mut draft = Draft::new(kernel, reads, ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, n);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_gemv_mxfp8_narrow", propose_narrow);
cuda_rule!("cuda_gemv_mxfp8_multi", propose_multi);
