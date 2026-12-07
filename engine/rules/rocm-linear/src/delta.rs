//! Native ROCm wave32 Gated DeltaNet ragged recurrence and WY rules.

use crate::{plan_target, rocm_source};
use tessera_attention::hand::{DeltaKernels, propose_delta_with};
use tessera_device::{ROCM_LACKS, f32_only, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain};
use tessera_lower::{
    Arg, Draft, GUESS, Keeping, Kernel, KernelRef, Launch, Needs, Read, Shape, Source, Step, T,
    Term, Tree, sites,
};

const KERNEL: &str = include_str!("delta.cu");
const DELTA_LOCAL: &[(&str, &str)] = &[("delta_wy.cuh", include_str!("delta_wy.cuh"))];
const THREADS: usize = 128;
const NG_THREADS: usize = 256;
const NG_SMEM: usize = 16_676;
const WY_THREADS: usize = 256;
const WY_MIN_ROWS: usize = 32;
const WY128_SMEM: usize = 60_096;

tessera_device::device_module!(
    pub(crate) rocm_delta_source = Rocm("rocm_delta.kernel", KERNEL, DELTA_LOCAL)
);

tessera_registry::knob_table! {
    kernel "rocm_delta_rows";
    dec_max_rows = 16, knob 0..=16;
    wy_min_rows = WY_MIN_ROWS, knob 17..=65536;
    waves_per_eu, knob 1..=7, unset;
}

fn rocm_delta_waves_cap(chip: &str) -> usize {
    if chip.starts_with("gfx11") { 7 } else { 5 }
}

fn rocm_delta(entry: &'static str) -> Source {
    Source::rocm(rocm_delta_source(), entry)
}

fn rocm_delta_with(entry: &'static str, waves: Option<usize>) -> Source {
    rocm_source(rocm_delta_source(), "ROCM_DELTA_WAVES", waves, entry)
}

static ROCM_DELTA: DeltaKernels = DeltaKernels {
    name: "rocm_delta_rows",
    source: rocm_delta,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    entries: ["rocm_delta_dec_128", "rocm_delta_128", "rocm_delta_64"],
    groups: [[THREADS, 64], [THREADS, 32]],
};

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_rows",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = GUESS * 0.125,
    accepts = wy_accepts,
    emits = f32_only,
    needs = wy_needs(),
    order = Order::PerConfig,
    source = rocm_delta("rocm_delta_wy128"),
    launches = wy_launches,
    commit = wy_commit,
    no_spare,
)]
struct RocmDeltaWy {
    site: sites::Delta,
    keeping: Keeping,
}

fn wy_accepts(_: &RocmDeltaWy, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        _ => form.name() == "f32",
    }
}

fn wy_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: WY128_SMEM,
        group_threads: WY_THREADS,
        tile: true,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn wy_launches(k: &RocmDeltaWy, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let mut args = Vec::with_capacity(17);
    for idx in 0..8 {
        args.push(step.read(idx));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for dim in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(k.keeping.rows(site.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    let shape = Shape::Grid {
        across: site.seqs * site.heads * (site.width / 128),
        down: 1,
        threads: WY_THREADS,
    };
    vec![Launch { args, shape }]
}

fn wy_commit(k: &RocmDeltaWy) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaWy { keeping, ..*k })
}

fn propose_rocm_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_with(
        &ROCM_DELTA,
        tree,
        at,
        |rows| {
            let tune = Tune::at(&tree.knobs, plan_target(tree, rows));
            let waves = tune
                .waves_per_eu()
                .map(|w| w.min(rocm_delta_waves_cap(&tree.chip)));
            (tune.dec_max_rows(), waves)
        },
        Some(rocm_delta_with),
    )
}

fn propose_rocm_delta_wy(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site: sites::Delta = tree.site(at)?;
    if site.vector_decay || site.key_width != 128 || site.width == 0 || site.kv_heads == 0 {
        return None;
    }
    if !site.width.is_multiple_of(128) {
        return None;
    }
    let plan = plan_target(tree, site.rows.most());
    let wy_min = Tune::at(&tree.knobs, plan).wy_min_rows();
    if site.rows.most() < wy_min {
        return None;
    }
    let (idx, [slots, positions]) = site.state?;
    if tree.node(at).form.name() != "f32" {
        return None;
    }
    for r in site.reads {
        if tree.node(r).form.name() != "f32" {
            return None;
        }
    }
    let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
    reads.extend([Read::Node(slots), Read::Node(positions), Read::Kept(idx)]);
    let kernel = RocmDeltaWy {
        site,
        keeping: tree.keeping(),
    };
    Some(vec![Draft::new(kernel, reads, site.out())])
}

#[derive(Clone, Copy, Debug)]
struct AbFuse {
    bias_bf16: bool,
    alog_bf16: bool,
    decay_scale: f32,
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_delta_ng",
    sizes = [self.site.seqs, self.site.rows.most(), self.site.heads, self.site.width],
    work = self.site.out() * self.site.key_width * 4,
    guess = if self.ab.is_some() { GUESS * 0.10 } else { GUESS * 0.125 },
    accepts = ng_accepts,
    emits = f32_only,
    needs = ng_needs(),
    order = Order::PerConfig,
    source = rocm_delta_with("rocm_delta_ng128", self.waves),
    launches = ng_launches,
    commit = ng_commit,
    no_spare,
)]
struct RocmDeltaNg {
    site: sites::Delta,
    keeping: Keeping,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    waves: Option<usize>,
    ab: Option<AbFuse>,
}

fn ng_accepts(k: &RocmDeltaNg, input: usize, form: &dyn Stored) -> bool {
    match input {
        5 | 6 => !form.narrow(),
        7 => form.name() == if k.w_bf16 { "bf16" } else { "f32" },
        9 if k.ab.is_some() => {
            form.name()
                == if k.ab.unwrap().bias_bf16 {
                    "bf16"
                } else {
                    "f32"
                }
        }
        10 if k.ab.is_some() => {
            form.name()
                == if k.ab.unwrap().alog_bf16 {
                    "bf16"
                } else {
                    "f32"
                }
        }
        _ => form.name() == "f32",
    }
}

fn ng_needs() -> Needs {
    Needs {
        lanes: 32,
        group_bytes: NG_SMEM,
        group_threads: NG_THREADS,
        compiler: true,
        lacks: ROCM_LACKS,
        ..Needs::default()
    }
}

fn ng_launches(k: &RocmDeltaNg, step: &Step) -> Vec<Launch> {
    let site = &k.site;
    let mut args = Vec::with_capacity(24);
    for idx in 0..7 {
        args.push(step.read(idx));
    }
    let state_idx = if k.ab.is_some() { 11 } else { 9 };
    args.push(step.read(state_idx));
    args.push(step.read(7));
    args.push(step.read(8));
    if k.ab.is_some() {
        args.push(step.read(9));
        args.push(step.read(10));
    } else {
        args.push(step.read(7));
        args.push(step.read(7));
    }
    args.push(step.out());
    args.push(k.keeping.keep(step));
    args.push(Arg::value(&site.scale));
    for dim in [site.seqs, site.heads, site.kv_heads, site.width] {
        args.push(Arg::count(dim));
    }
    args.push(Arg::size(k.keeping.rows(site.rows)));
    args.push(Arg::count(usize::from(k.keeping != Keeping::Peeks)));
    args.push(Arg::value(&k.eps));
    let (decay_scale, ab_flags) = match k.ab {
        Some(ab) => (
            ab.decay_scale,
            4usize | (usize::from(ab.bias_bf16) << 3) | (usize::from(ab.alog_bf16) << 4),
        ),
        None => (0.0f32, 0usize),
    };
    args.push(Arg::value(&decay_scale));
    let flags = usize::from(k.silu) | (usize::from(k.w_bf16) << 1) | ab_flags;
    args.push(Arg::count(flags));
    let shape = Shape::Grid {
        across: site.seqs * site.heads,
        down: 1,
        threads: NG_THREADS,
    };
    vec![Launch { args, shape }]
}

fn ng_commit(k: &RocmDeltaNg) -> Option<KernelRef> {
    k.keeping.twin(|keeping| RocmDeltaNg { keeping, ..*k })
}

fn peel_reshapes(tree: &Tree, mut t: T, len: usize) -> T {
    while !tree.root(t)
        && matches!(tree.node(t).term, Term::Op(Op::View(View::Reshape(_))))
        && tree.elements(tree.node(t).args[0]) == len
    {
        t = tree.node(t).args[0];
    }
    t
}

fn peel_bcast(tree: &Tree, mut t: T) -> T {
    while !tree.root(t)
        && matches!(
            tree.node(t).term,
            Term::Op(Op::View(View::Expand { .. } | View::Reshape(_)))
        )
    {
        t = tree.node(t).args[0];
    }
    t
}

fn plain_bf16(form: &'static dyn Stored) -> Option<bool> {
    match plain(form).name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn only_use(tree: &Tree, t: T) -> bool {
    let uses = ((t.0 + 1)..tree.len() as u32)
        .filter(|&u| tree.node(T(u)).args.contains(&t))
        .count();
    uses == 1 && !tree.outputs.iter().any(|(o, _)| *o == t)
}

fn match_ab(tree: &Tree, decay_t: T, rate_t: T, heads: usize) -> Option<(T, T, T, T, AbFuse)> {
    if tree.root(decay_t)
        || tree.root(rate_t)
        || !only_use(tree, decay_t)
        || !only_use(tree, rate_t)
    {
        return None;
    }
    if tree.node(rate_t).term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let &[b_raw] = tree.node(rate_t).args.as_slice() else {
        return None;
    };
    if tree.node(b_raw).form.name() != "f32" || tree.elements(b_raw) != tree.elements(rate_t) {
        return None;
    }
    let Term::Stage(Stage::Scale(decay_scale)) = tree.node(decay_t).term else {
        return None;
    };
    if !decay_scale.is_finite() {
        return None;
    }
    let mul_t = tree.node(decay_t).args[0];
    if tree.root(mul_t) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[m0, m1] = tree.node(mul_t).args.as_slice() else {
        return None;
    };
    let (e0, e1) = (peel_bcast(tree, m0), peel_bcast(tree, m1));
    let (sp_t, exp_t) = match (&tree.node(m0).term, &tree.node(e1).term) {
        (Term::Stage(Stage::Act(Act::Softplus)), Term::Stage(Stage::Act(Act::Exp))) => (m0, e1),
        _ => match (&tree.node(m1).term, &tree.node(e0).term) {
            (Term::Stage(Stage::Act(Act::Softplus)), Term::Stage(Stage::Act(Act::Exp))) => (m1, e0),
            _ => return None,
        },
    };
    if tree.root(sp_t) {
        return None;
    }
    let a_log = peel_bcast(tree, tree.node(exp_t).args[0]);
    let alog_bf16 = plain_bf16(tree.node(a_log).form)?;
    if tree.elements(a_log) != heads {
        return None;
    }
    let add_t = tree.node(sp_t).args[0];
    if tree.root(add_t) || tree.node(add_t).term != Term::Stage(Stage::Add) {
        return None;
    }
    let &[u0, u1] = tree.node(add_t).args.as_slice() else {
        return None;
    };
    let d_len = tree.elements(decay_t);
    for (cand_a, cand_b) in [(u0, u1), (u1, u0)] {
        let dt_bias = peel_bcast(tree, cand_b);
        let Some(bias_bf16) = plain_bf16(tree.node(dt_bias).form) else {
            continue;
        };
        if tree.elements(dt_bias) == heads
            && tree.elements(cand_a) == d_len
            && tree.node(cand_a).form.name() == "f32"
        {
            return Some((
                cand_a,
                b_raw,
                dt_bias,
                a_log,
                AbFuse {
                    bias_bf16,
                    alog_bf16,
                    decay_scale,
                },
            ));
        }
    }
    None
}

fn propose_delta_ng(tree: &Tree, at: T, fuse_ab: bool) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    if a == b {
        return None;
    }
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    for (norm_t, gate_t) in [(a, b), (b, a)] {
        if tree.root(norm_t) || tree.root(gate_t) {
            continue;
        }
        let n_node = tree.node(norm_t);
        let g_node = tree.node(gate_t);
        let Term::Stage(Stage::RmsNorm { eps }) = n_node.term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 || n_node.form.name() != "f32" {
            continue;
        }
        let Term::Stage(Stage::Act(act)) = g_node.term else {
            continue;
        };
        if !matches!(act, Act::Sigmoid | Act::Silu) || g_node.form.name() != "f32" {
            continue;
        }
        let silu = act == Act::Silu;
        let &[x_raw, w] = n_node.args.as_slice() else {
            continue;
        };
        let &[z_raw] = g_node.args.as_slice() else {
            continue;
        };
        let delta_t = peel_reshapes(tree, x_raw, len);
        let delta_uses = ((delta_t.0 + 1)..tree.len() as u32)
            .filter(|&u| tree.node(T(u)).args.contains(&delta_t))
            .count();
        if delta_uses != 1
            || tree.outputs.iter().any(|(o, _)| *o == delta_t)
            || tree.node(delta_t).form.name() != "f32"
        {
            continue;
        }
        let Some(site) = tree.site::<sites::Delta>(delta_t) else {
            continue;
        };
        if site.vector_decay
            || site.key_width != 128
            || site.width != 128
            || site.kv_heads == 0
            || site.out() != len
        {
            continue;
        }
        let tune = Tune::at(&tree.knobs, plan_target(tree, site.rows.most()));
        if site.rows.most() > tune.dec_max_rows() {
            continue;
        }
        let waves = tune
            .waves_per_eu()
            .map(|w| w.min(rocm_delta_waves_cap(&tree.chip)));
        let Some((idx, [slots, positions])) = site.state else {
            continue;
        };
        if site
            .reads
            .iter()
            .any(|&r| tree.node(r).form.name() != "f32")
        {
            continue;
        }
        let w_bf16 = match plain(tree.node(w).form).name() {
            "bf16" => true,
            "f32" => false,
            _ => continue,
        };
        let z = peel_reshapes(tree, z_raw, len);
        if tree.elements(w) != 128 || tree.elements(z) != len || tree.node(z).form.name() != "f32" {
            continue;
        }
        let mut reads: Vec<Read> = site.reads.into_iter().map(Read::Node).collect();
        reads.extend([
            Read::Node(slots),
            Read::Node(positions),
            Read::Node(w),
            Read::Node(z),
            Read::Kept(idx),
        ]);
        let plain_k = RocmDeltaNg {
            site,
            keeping: tree.keeping(),
            eps,
            silu,
            w_bf16,
            waves,
            ab: None,
        };
        if fuse_ab {
            let (a_raw, b_raw, dt_bias, a_log, ab) =
                match_ab(tree, site.reads[3], site.reads[4], site.heads)?;
            reads[3] = Read::Node(a_raw);
            reads[4] = Read::Node(b_raw);
            let kept = reads.pop().unwrap();
            reads.extend([Read::Node(dt_bias), Read::Node(a_log), kept]);
            return Some(vec![Draft::new(
                RocmDeltaNg {
                    ab: Some(ab),
                    ..plain_k
                },
                reads,
                site.out(),
            )]);
        }
        return Some(vec![Draft::new(plain_k, reads, site.out())]);
    }
    None
}

fn propose_rocm_delta_ng(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_ng(tree, at, false)
}

fn propose_rocm_delta_ab(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta_ng(tree, at, true)
}

rocm_rule!("rocm_delta", propose_rocm_delta);
rocm_rule!("rocm_delta_ng", propose_rocm_delta_ng);
rocm_rule!("rocm_delta_ab", propose_rocm_delta_ab);
rocm_rule!("rocm_delta_wy", propose_rocm_delta_wy);
