//! Fused CUDA GDN decay and rate BF16 decode GEMV.

use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("gdn_ab.cu");
const MAX_N: usize = 256;

tessera_device::device_module!(
    gdn_ab_text,
    gdn_ab_source_with = Cuda("gdn_ab.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "cuda_gdn_ab" as GdnAbTune;
    warps = 4, knob 1..=16;
    min_blocks = 4, knob 1..=16;
}

const FLAG_RATE_BF16: u32 = 1;
const FLAG_DECAY_BF16: u32 = 2;
const FLAG_BIAS_BF16: u32 = 4;
const FLAG_ALOG_BF16: u32 = 8;

/// Fused GDN decay (`a`) and rate (`b`) BF16 decode GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_gdn_ab",
    sizes = [1, self.n * 2, self.k],
    work = self.n * 2 * self.k,
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = needs(Backend::Cuda, self.warps * 4, self.warps * 32),
    accepts = gab_accepts,
    emits = gab_emits,
    emits_at = gab_emits_at,
    source = gab_source(self),
    launches = gab_launches,
    shape = gab_shape(self),
    load = gab_load,
    load_key = load_key((self.n, self.k, self.x_bf16, self.flags, self.warps, self.min_blocks)),
)]
struct GdnAb {
    n: usize,
    k: usize,
    x_bf16: bool,
    flags: u32,
    decay_scale: f32,
    warps: usize,
    min_blocks: usize,
}

fn plain_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn gab_accepts(k: &GdnAb, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == BF16_FORM.name(),
        3 => plain_bf16(form) == Some((k.flags & FLAG_BIAS_BF16) != 0),
        4 => plain_bf16(form) == Some((k.flags & FLAG_ALOG_BF16) != 0),
        _ => false,
    }
}

fn gab_emits(k: &GdnAb, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some((k.flags & FLAG_RATE_BF16) != 0)
}

fn gab_emits_at(k: &GdnAb, output: usize, form: &dyn Stored) -> bool {
    match output {
        0 => plain_bf16(form) == Some((k.flags & FLAG_RATE_BF16) != 0),
        1 => plain_bf16(form) == Some((k.flags & FLAG_DECAY_BF16) != 0),
        _ => true,
    }
}

fn gab_source(k: &GdnAb) -> Source {
    let entry = if k.x_bf16 {
        "cuda_gdn_ab_bf16"
    } else {
        "cuda_gdn_ab_f32"
    };
    gdn_ab_source_with(entry, [("GAB_WARPS", k.warps), ("GAB_BLK", k.min_blocks)])
}

fn gab_shape(k: &GdnAb) -> Shape {
    Shape::Grid {
        across: k.n * 2,
        down: 1,
        threads: k.warps * 32,
    }
}

fn gab_launches(k: &GdnAb, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.read(3),
        step.read(4),
        step.out(),
        step.out_at(1),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::value(&k.decay_scale),
        Arg::count(k.flags as usize),
    ];
    vec![Launch {
        args,
        shape: gab_shape(k),
    }]
}

fn gab_load(k: &GdnAb, _: usize) -> Option<Load> {
    let threads = k.warps * 32;
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let b_w = if (k.flags & FLAG_BIAS_BF16) != 0 {
        2
    } else {
        4
    };
    let a_w = if (k.flags & FLAG_ALOG_BF16) != 0 {
        2
    } else {
        4
    };
    let r_w = if (k.flags & FLAG_RATE_BF16) != 0 {
        2
    } else {
        4
    };
    let d_w = if (k.flags & FLAG_DECAY_BF16) != 0 {
        2
    } else {
        4
    };
    let w_bytes = (2 * k.n * k.k) as f64;
    Some(Load {
        threads: k.n * 2 * threads,
        group: threads,
        trips: k.k.div_ceil(k.warps * 256) as f64,
        trip: Ops {
            float: 8.0,
            int: 8.0,
            loads: 3.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![
            (k.k * x_w) as f64,
            w_bytes,
            w_bytes,
            (k.n * b_w) as f64,
            (k.n * a_w) as f64,
        ],
        written: (k.n * (r_w + d_w)) as f64,
        flight: 32.0,
        group_bytes: (k.warps * 4) as f64,
    })
}

struct DecayMatch {
    out: T,
    mat: T,
    wa: T,
    dt_bias: T,
    a_log: T,
    scale: f32,
    decay_bf16: bool,
    bias_bf16: bool,
    alog_bf16: bool,
}

fn match_decay(tree: &Tree, at: T, want_x: T, n: usize, k: usize) -> Option<DecayMatch> {
    let Term::Stage(Stage::Scale(scale)) = tree.node(at).term else {
        return None;
    };
    let decay_bf16 = plain_bf16(tree.node(at).form)?;
    if tree.elements(at) != n || !scale.is_finite() {
        return None;
    }
    let mul_t = tree.node(at).args[0];
    if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [m0, m1] = tree.node(mul_t).args[..] else {
        return None;
    };
    let (sp_t, exp_t) = match (&tree.node(m0).term, &tree.node(m1).term) {
        (Term::Stage(Stage::Act(Act::Softplus)), Term::Stage(Stage::Act(Act::Exp))) => (m0, m1),
        (Term::Stage(Stage::Act(Act::Exp)), Term::Stage(Stage::Act(Act::Softplus))) => (m1, m0),
        _ => return None,
    };
    if tree.root(sp_t) {
        return None;
    }
    let a_log = tree.node(exp_t).args[0];
    let alog_bf16 = plain_bf16(tree.node(a_log).form)?;
    if tree.elements(a_log) != n {
        return None;
    }
    let add_t = tree.node(sp_t).args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let [a0, a1] = tree.node(add_t).args[..] else {
        return None;
    };
    let (mat, dt_bias) = match (&tree.node(a0).term, &tree.node(a1).term) {
        (Term::Op(Op::Matmul), _) => (a0, a1),
        (_, Term::Op(Op::Matmul)) => (a1, a0),
        _ => return None,
    };
    if tree.root(mat) {
        return None;
    }
    let [mx, wa] = tree.node(mat).args[..] else {
        return None;
    };
    if mx != want_x || !tree.leaf(wa) || tree.node(wa).form.name() != BF16_FORM.name() {
        return None;
    }
    let [wn, wk] = tree.node(wa).shape[..] else {
        return None;
    };
    if wn != n || wk != k || tree.elements(dt_bias) != n {
        return None;
    }
    let bias_bf16 = plain_bf16(tree.node(dt_bias).form)?;
    Some(DecayMatch {
        out: at,
        mat,
        wa,
        dt_bias,
        a_log,
        scale,
        decay_bf16,
        bias_bf16,
        alog_bf16,
    })
}

fn propose_gdn_ab(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.node(at).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let rate_bf16 = plain_bf16(tree.node(at).form)?;
    let mat_b = tree.node(at).args[0];
    if tree.root(mat_b) || tree.node(mat_b).term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, wb] = tree.node(mat_b).args[..] else {
        return None;
    };
    if !tree.leaf(wb) || tree.node(wb).form.name() != BF16_FORM.name() {
        return None;
    }
    let x_bf16 = plain_bf16(tree.node(x).form)?;
    let [n, k] = tree.node(wb).shape[..] else {
        return None;
    };
    if n == 0
        || n > MAX_N
        || k == 0
        || !k.is_multiple_of(8)
        || tree.elements(x) != k
        || tree.elements(at) != n
    {
        return None;
    }
    let want_c = tree.compute_at(mat_b);
    let decay = ((x.0 + 1)..at.0).rev().map(T).find_map(|t| {
        let d = match_decay(tree, t, x, n, k)?;
        if tree.compute_at(d.mat) != want_c
            || tree.outputs.iter().any(|(o, _)| *o == t)
            || ((t.0 + 1)..at.0)
                .map(T)
                .any(|u| tree.node(u).args.contains(&t))
        {
            return None;
        }
        Some(d)
    })?;
    let mut flags = 0u32;
    if rate_bf16 {
        flags |= FLAG_RATE_BF16;
    }
    if decay.decay_bf16 {
        flags |= FLAG_DECAY_BF16;
    }
    if decay.bias_bf16 {
        flags |= FLAG_BIAS_BF16;
    }
    if decay.alog_bf16 {
        flags |= FLAG_ALOG_BF16;
    }
    let target = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let tune = GdnAbTune::at(&tree.knobs, target);
    let kernel = GdnAb {
        n,
        k,
        x_bf16,
        flags,
        decay_scale: decay.scale,
        warps: tune.warps(),
        min_blocks: tune.min_blocks(),
    };
    let reads = vec![
        Read::Node(x),
        Read::Node(decay.wa),
        Read::Node(wb),
        Read::Node(decay.dt_bias),
        Read::Node(decay.a_log),
    ];
    Some(vec![Draft::new(kernel, reads, n).also(decay.out, n)])
}

cuda_rule!("cuda_gdn_ab", propose_gdn_ab);
