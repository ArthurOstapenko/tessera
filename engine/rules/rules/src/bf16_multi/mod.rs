//! Multi-output CUDA BF16 decode GEMV sharing one activation row.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::gemv_epilogue;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("multi.cu");
const MAX_OUTS: usize = 4;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("bf16_multi.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "cuda_bf16_multi" as MultiTune;
    warps = 8, knob 1..=16;
    narrow_warps = 4, knob 1..=16;
    narrow_max_n = 512, knob 0..=1024;
    narrow_min_k = 1024, knob 256..=131072;
    min_blocks = 2, knob 1..=16;
}

/// Fused sibling BF16 decode GEMVs sharing one input.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.narrow { "cuda_bf16_multi_narrow" } else { "cuda_bf16_multi" },
    sizes = [1, self.total_n(), self.k],
    work = self.total_n() * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = multi_needs(self),
    accepts = multi_accepts,
    emits = multi_emits,
    emits_at = multi_emits_at,
    source = multi_source(self),
    launches = multi_launches,
    shape = multi_shape(self),
    load = multi_load,
    load_key = load_key((
        self.count,
        self.ns,
        self.k,
        self.narrow,
        self.x_bf16,
        self.y_mask,
        self.warps,
        self.min_blocks,
    )),
)]
struct Bf16Multi {
    count: u8,
    ns: [usize; MAX_OUTS],
    modes: [u32; MAX_OUTS],
    a: [f32; MAX_OUTS],
    b: [f32; MAX_OUTS],
    k: usize,
    narrow: bool,
    x_bf16: bool,
    y_mask: u32,
    warps: usize,
    min_blocks: usize,
}

impl Bf16Multi {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }

    fn y_bf16(self, idx: usize) -> bool {
        ((self.y_mask >> idx) & 1) != 0
    }
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    if form.name() == BF16_FORM.name() {
        Some(true)
    } else if form.name() == F32_FORM.name() {
        Some(false)
    } else {
        None
    }
}

fn multi_needs(k: &Bf16Multi) -> Needs {
    let smem = if k.narrow { k.warps * 4 } else { 0 };
    needs(Backend::Cuda, smem, k.warps * 32)
}

fn multi_accepts(k: &Bf16Multi, input: usize, form: &dyn Stored) -> bool {
    if input == 0 {
        plain_bf16(form) == Some(k.x_bf16)
    } else if input <= k.count as usize {
        form.name() == BF16_FORM.name()
    } else {
        false
    }
}

fn multi_emits(k: &Bf16Multi, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16(0))
}

fn multi_emits_at(k: &Bf16Multi, output: usize, form: &dyn Stored) -> bool {
    if output < k.count as usize {
        plain_bf16(form) == Some(k.y_bf16(output))
    } else {
        true
    }
}

fn multi_source(k: &Bf16Multi) -> Source {
    let entry = match (k.narrow, k.x_bf16) {
        (false, false) => "bm_wide_f32",
        (false, true) => "bm_wide_bf16",
        (true, false) => "bm_narrow_f32",
        (true, true) => "bm_narrow_bf16",
    };
    let w_def = if k.narrow {
        ("BM_NARROW_WARPS", k.warps)
    } else {
        ("BM_WARPS", k.warps)
    };
    cuda_source_with(entry, [w_def, ("BM_BLK", k.min_blocks)])
}

fn multi_shape(k: &Bf16Multi) -> Shape {
    let across = if k.narrow {
        k.total_n()
    } else {
        k.total_n().div_ceil(k.warps)
    };
    Shape::Grid {
        across,
        down: 1,
        threads: k.warps * 32,
    }
}

fn multi_launches(k: &Bf16Multi, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = Vec::with_capacity(3 + 6 * MAX_OUTS);
    args.push(step.read(0));
    for i in 0..MAX_OUTS {
        args.push(step.read(1 + i.min(c - 1)));
    }
    for i in 0..MAX_OUTS {
        args.push(step.out_at(i.min(c - 1)));
    }
    for i in 0..MAX_OUTS {
        args.push(Arg::count(if i < c { k.ns[i] } else { 0 }));
    }
    args.push(Arg::count(k.k));
    for i in 0..MAX_OUTS {
        args.push(Arg::count(k.modes[i] as usize));
        args.push(Arg::value(&k.a[i]));
        args.push(Arg::value(&k.b[i]));
    }
    args.push(Arg::count(k.y_mask as usize));
    vec![Launch {
        args,
        shape: multi_shape(k),
    }]
}

fn multi_load(k: &Bf16Multi, _: usize) -> Option<Load> {
    let c = k.count as usize;
    let total_n = k.total_n();
    let threads = k.warps * 32;
    let groups = if k.narrow {
        total_n
    } else {
        total_n.div_ceil(k.warps)
    };
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let mut reads = Vec::with_capacity(1 + c);
    reads.push((k.k * x_w) as f64);
    let mut written = 0.0;
    for i in 0..c {
        reads.push((2 * k.ns[i] * k.k) as f64);
        let y_w = if k.y_bf16(i) { 2 } else { 4 };
        written += (k.ns[i] * y_w) as f64;
    }
    let trips = if k.narrow {
        k.k.div_ceil(k.warps * 256) as f64
    } else {
        k.k.div_ceil(256) as f64
    };
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips,
        trip: Ops {
            float: 8.0,
            int: 8.0,
            loads: 3.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written,
        flight: 512.0,
        group_bytes: if k.narrow { (k.warps * 4) as f64 } else { 0.0 },
    })
}

struct Site {
    out: T,
    mat: T,
    x: T,
    w: T,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    mode: u32,
    a: f32,
    b: f32,
}

fn sole_reader(tree: &Tree, t: T) -> Option<T> {
    if tree.root(t) || tree.outputs.iter().any(|(o, _)| *o == t) {
        return None;
    }
    let mut it = ((t.0 + 1)..tree.len() as u32)
        .map(T)
        .filter(|&u| tree.node(u).args.contains(&t));
    let first = it.next()?;
    it.next().is_none().then_some(first)
}

fn feeds_epilogue(tree: &Tree, t: T) -> bool {
    let Some(u) = sole_reader(tree, t) else {
        return false;
    };
    match tree.node(u).term {
        Term::Stage(Stage::Act(Act::Silu | Act::Sigmoid)) => true,
        Term::Stage(Stage::Scale(_)) => {
            if matches!(tree.node(t).term, Term::Stage(Stage::Act(Act::Sigmoid))) {
                return true;
            }
            sole_reader(tree, u).is_some_and(|v| {
                matches!(
                    tree.node(v).term,
                    Term::Stage(Stage::Act(Act::Silu | Act::Sigmoid))
                )
            })
        }
        _ => false,
    }
}

fn match_site(tree: &Tree, at: T, want_x: Option<T>) -> Option<Site> {
    let y_bf16 = plain_bf16(tree.node(at).form)?;
    let (mat, mode, a, b) = gemv_epilogue(tree, at)?;
    let mnode = tree.node(mat);
    if mnode.term != Term::Op(Op::Matmul) {
        return None;
    }
    let (x, w) = (mnode.args[0], mnode.args[1]);
    if want_x.is_some_and(|wx| wx != x) {
        return None;
    }
    if !tree.leaf(w) || tree.node(w).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !k.is_multiple_of(8) || tree.elements(x) != k || tree.elements(at) != n {
        return None;
    }
    if feeds_epilogue(tree, at) {
        return None;
    }
    let mut cur = at;
    while cur != mat {
        let prev = tree.node(cur).args[0];
        if sole_reader(tree, prev) != Some(cur) {
            return None;
        }
        cur = prev;
    }
    Some(Site {
        out: at,
        mat,
        x,
        w,
        n,
        k,
        x_bf16,
        y_bf16,
        mode,
        a,
        b,
    })
}

fn find_group(tree: &Tree, at: T) -> Option<Vec<Site>> {
    let first = match_site(tree, at, None)?;
    let want_c = tree.compute_at(first.mat);
    let mut group = Vec::with_capacity(MAX_OUTS);
    let x_id = first.x;
    let k = first.k;
    let x_bf16 = first.x_bf16;
    group.push(first);
    for i in ((x_id.0 + 1)..at.0).rev() {
        let t = T(i);
        let Some(s) = match_site(tree, t, Some(x_id)) else {
            continue;
        };
        if s.k != k
            || s.x_bf16 != x_bf16
            || tree.compute_at(s.mat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            continue;
        }
        group.push(s);
        if group.len() == MAX_OUTS {
            break;
        }
    }
    (group.len() >= 2).then_some(group)
}

fn propose_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let group = find_group(tree, at)?;
    let total_n: usize = group.iter().map(|s| s.n).sum();
    let k = group[0].k;
    let target = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let tune = MultiTune::at(&tree.knobs, target);
    let narrow = total_n <= tune.narrow_max_n() && k >= tune.narrow_min_k();
    if !narrow && !k.is_multiple_of(256) {
        return None;
    }
    let (mut ns, mut modes, mut a, mut b) = (
        [0; MAX_OUTS],
        [0; MAX_OUTS],
        [1.0; MAX_OUTS],
        [1.0; MAX_OUTS],
    );
    let mut y_mask = 0u32;
    let mut reads = Vec::with_capacity(1 + group.len());
    reads.push(Read::Node(group[0].x));
    for (idx, s) in group.iter().enumerate() {
        ns[idx] = s.n;
        modes[idx] = s.mode;
        a[idx] = s.a;
        b[idx] = s.b;
        if s.y_bf16 {
            y_mask |= 1u32 << idx;
        }
        reads.push(Read::Node(s.w));
    }
    let kernel = Bf16Multi {
        count: group.len() as u8,
        ns,
        modes,
        a,
        b,
        k,
        narrow,
        x_bf16: group[0].x_bf16,
        y_mask,
        warps: if narrow {
            tune.narrow_warps()
        } else {
            tune.warps()
        },
        min_blocks: tune.min_blocks(),
    };
    let mut draft = Draft::new(kernel, reads, ns[0]);
    for s in &group[1..] {
        draft = draft.also(s.out, s.n);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_bf16_multi", propose_multi);
