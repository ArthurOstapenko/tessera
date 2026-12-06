//! Fused Metal HyperConn up-mix and down+inject decode kernels.

use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

const HC_STREAMS: usize = 4;
const THREADS: usize = 128;
const SIMDS: usize = 4;
const DI_THREADS: usize = 256;
const DI_SIMDS: usize = 8;
const MAX_ROWS: usize = 8;
const LACKS: &[Backend] = Backend::Metal.others();

crate::metal_module! {
    file = "hc_mix_metal.metal",
    rule = "metal_hc_up_mix",
    check = propose_up_mix,
    define = threads: MHCM_THREADS = 128,
}

fn is_f32(f: &dyn Stored) -> bool {
    f.name() == F32_FORM.name()
}

fn is_bf16(f: &dyn Stored) -> bool {
    f.name() == BF16_FORM.name()
}

fn entry_for_rows(prefix: &str, rows: usize) -> &'static str {
    match (prefix, rows) {
        ("up", 1) => "mhcm_up_mix_m1",
        ("up", 2) => "mhcm_up_mix_m2",
        ("up", 4) => "mhcm_up_mix_m4",
        ("up", _) => "mhcm_up_mix_gen",
        (_, 1) => "mhcm_down_inj_m1",
        (_, 2) => "mhcm_down_inj_m2",
        (_, 4) => "mhcm_down_inj_m4",
        (_, _) => "mhcm_down_inj_gen",
    }
}

struct Bf16Gemv {
    x: T,
    w: T,
    rows: usize,
    n: usize,
    k: usize,
    scale: f32,
}

fn decode_bf16_mm(tree: &Tree, mat_id: T) -> Option<Bf16Gemv> {
    let mat = tree.node(mat_id);
    if mat.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = mat.args[..] else { return None };
    if !tree.leaf(w) || !is_bf16(tree.node(w).form) || !is_f32(tree.node(x).form) {
        return None;
    }
    let [n, k] = tree.node(w).shape[..] else {
        return None;
    };
    if n == 0 || k == 0 || !k.is_multiple_of(8) || tree.node(x).shape.last() != Some(&k) {
        return None;
    }
    let x_elems = tree.elements(x);
    if x_elems == 0 || !x_elems.is_multiple_of(k) {
        return None;
    }
    let rows = x_elems / k;
    if !(1..=MAX_ROWS).contains(&rows) || tree.elements(mat_id) != rows * n {
        return None;
    }
    Some(Bf16Gemv {
        x,
        w,
        rows,
        n,
        k,
        scale: 1.0,
    })
}

fn scaled_gemv(tree: &Tree, sc_id: T) -> Option<Bf16Gemv> {
    let Term::Stage(Stage::Scale(scale)) = tree.node(sc_id).term else {
        return None;
    };
    let mat_id = tree.node(sc_id).args[0];
    if tree.root(mat_id) {
        return None;
    }
    let mut g = decode_bf16_mm(tree, mat_id)?;
    if tree.elements(sc_id) != g.rows * g.n {
        return None;
    }
    g.scale = scale;
    Some(g)
}

/// Single-launch Metal 4-stream HyperConn up-projection and stream collapse.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_up_mix",
    order = Order::PerConfig,
    guess = GUESS * 0.2,
    needs = Needs::metal(THREADS, 0),
    sizes = [self.rows, self.width, self.rank],
    work = self.rows * HC_STREAMS * self.width * self.rank,
    accepts = self.accepts_input(input, form),
    emits = is_f32(form),
    source = PORT.source(self.tune, self.entry()),
    launches = UpMixMetal::emit_launch,
    load = UpMixMetal::estimate_load,
    load_key = load_key((self.rows, self.width, self.rank, self.tune)),
)]
struct UpMixMetal {
    rows: usize,
    width: usize,
    rank: usize,
    tune: base::Tune,
}

impl UpMixMetal {
    fn entry(&self) -> &'static str {
        entry_for_rows("up", self.rows)
    }

    fn accepts_input(&self, idx: usize, form: &dyn Stored) -> bool {
        match idx {
            0 | 2 => is_f32(form),
            1 => is_bf16(form),
            _ => false,
        }
    }

    fn emit_launch(&self, step: &Step) -> Vec<Launch> {
        vec![Launch {
            args: vec![
                step.read(0),
                step.read(1),
                step.read(2),
                step.out(),
                Arg::count(self.rows),
                Arg::count(self.width),
                Arg::count(self.rank),
            ],
            shape: Shape::Grid {
                across: self.width.div_ceil(SIMDS),
                down: 1,
                threads: THREADS,
            },
        }]
    }

    fn estimate_load(&self, _: usize) -> Option<Load> {
        let groups = self.width.div_ceil(SIMDS);
        let weights = HC_STREAMS * self.width * self.rank;
        Some(Load {
            threads: groups * THREADS,
            group: THREADS,
            trips: self.rank.div_ceil(256) as f64,
            reads: vec![
                (4 * self.rows * self.rank) as f64,
                (2 * weights) as f64,
                (4 * self.rows * HC_STREAMS * self.width) as f64,
            ],
            written: (4 * self.rows * self.width) as f64,
            flight: 512.0,
            ..Load::default()
        })
    }
}

fn up_mix_arm(
    tree: &Tree,
    sig_id: T,
    hn_id: T,
    rows: usize,
    hidden: usize,
) -> Option<(T, T, usize)> {
    let sig = (!tree.root(sig_id)).then(|| tree.node(sig_id))?;
    if sig.term != Term::Stage(Stage::Act(Act::Sigmoid))
        || tree.node(hn_id).shape != sig.shape
        || !is_f32(tree.node(hn_id).form)
    {
        return None;
    }
    let mat_id = sig.args[0];
    if tree.root(mat_id) {
        return None;
    }
    let g = decode_bf16_mm(tree, mat_id)?;
    let total_hc = rows * HC_STREAMS * hidden;
    (g.rows == rows
        && g.n == HC_STREAMS * hidden
        && tree.elements(hn_id) == total_hc
        && u32::try_from(hidden).is_ok()
        && u32::try_from(g.k).is_ok())
    .then_some((g.x, g.w, g.k))
}

fn propose_up_mix(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let Term::Op(Op::Mean(axis)) = tree.node(at).term else {
        return None;
    };
    if !is_f32(tree.node(at).form) {
        return None;
    }
    let res_id = tree.node(at).args[0];
    let res = (!tree.root(res_id)).then(|| tree.node(res_id))?;
    if !matches!(res.term, Term::Op(Op::View(View::Reshape(_)))) {
        return None;
    }
    let (&hidden, prefix) = res.shape.split_last()?;
    let (&hc, _) = prefix.split_last()?;
    if axis as usize != prefix.len() - 1 || hc != HC_STREAMS || hidden == 0 {
        return None;
    }
    let mul_id = res.args[0];
    let mul = (!tree.root(mul_id)).then(|| tree.node(mul_id))?;
    let [a, b] = mul.args[..] else { return None };
    if mul.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let total_hc = tree.elements(mul_id);
    if total_hc == 0 || !total_hc.is_multiple_of(hc * hidden) {
        return None;
    }
    let rows = total_hc / (hc * hidden);
    if !(1..=MAX_ROWS).contains(&rows) || tree.elements(at) != rows * hidden {
        return None;
    }
    let (down_id, w_id, hn_id, k) = [(a, b), (b, a)]
        .into_iter()
        .find_map(|(s, h)| up_mix_arm(tree, s, h, rows, hidden).map(|(d, w, k)| (d, w, h, k)))?;
    let kernel = UpMixMetal {
        rows,
        width: hidden,
        rank: k,
        tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(
        kernel,
        [down_id, w_id, hn_id],
        rows * hidden,
    )])
}

/// Fused HyperConn down (`scale+silu`) and inject (`scale+sigmoid+scale`) GEMV.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_hc_down_inject",
    sizes = [self.rows, self.k, self.n_dn, self.n_inj],
    work = self.rows * (self.n_dn + self.n_inj) * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = di_accepts,
    emits = is_f32(form),
    emits_at = is_f32(form),
    needs = Needs::metal(DI_THREADS, di_smem(self.rows)),
    source = PORT.source(self.tune, entry_for_rows("di", self.rows)),
    launches = di_launches,
    load = di_load,
    load_key = load_key((self.rows, self.k, self.n_dn, self.n_inj, self.down_first, self.tune)),
)]
struct MetalHcDownInject {
    rows: usize,
    k: usize,
    n_dn: usize,
    n_inj: usize,
    s1_dn: f32,
    s1_inj: f32,
    s2_inj: f32,
    down_first: bool,
    tune: base::Tune,
}

fn di_smem(rows: usize) -> usize {
    let cap = match rows {
        1 | 2 | 4 => rows,
        _ => MAX_ROWS,
    };
    cap * DI_SIMDS * 4
}

fn di_accepts(_: &MetalHcDownInject, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 => is_f32(f),
        1 | 2 => is_bf16(f),
        _ => false,
    }
}

fn di_launches(k: &MetalHcDownInject, step: &Step) -> Vec<Launch> {
    let (out_inj, out_dn) = if k.down_first {
        (step.out_at(1), step.out_at(0))
    } else {
        (step.out_at(0), step.out_at(1))
    };
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        out_inj,
        out_dn,
        Arg::count(k.rows),
        Arg::count(k.k),
        Arg::count(k.n_dn),
        Arg::count(k.n_inj),
        Arg::value(&k.s1_dn),
        Arg::value(&k.s1_inj),
        Arg::value(&k.s2_inj),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.n_dn + k.n_inj,
            down: 1,
            threads: DI_THREADS,
        },
    }]
}

fn di_load(k: &MetalHcDownInject, _: usize) -> Option<Load> {
    let cols = k.n_dn + k.n_inj;
    Some(Load {
        threads: cols * DI_THREADS,
        group: DI_THREADS,
        trips: k.k.div_ceil(DI_THREADS * 8) as f64,
        reads: vec![
            (4 * k.rows * k.k) as f64,
            (2 * k.n_dn * k.k) as f64,
            (2 * k.n_inj * k.k) as f64,
        ],
        written: (4 * k.rows * cols) as f64,
        flight: 512.0,
        group_bytes: di_smem(k.rows) as f64,
        ..Load::default()
    })
}

fn peel_inject(tree: &Tree, at: T) -> Option<(Bf16Gemv, f32)> {
    let Term::Stage(Stage::Scale(s2)) = tree.node(at).term else {
        return None;
    };
    if !is_f32(tree.node(at).form) {
        return None;
    }
    let sig_id = tree.node(at).args[0];
    let sig = (!tree.root(sig_id)).then(|| tree.node(sig_id))?;
    if sig.term != Term::Stage(Stage::Act(Act::Sigmoid)) {
        return None;
    }
    let sc_id = sig.args[0];
    let g = (!tree.root(sc_id)).then(|| scaled_gemv(tree, sc_id))??;
    (tree.elements(at) == g.rows * g.n && u32::try_from(g.k).is_ok()).then_some((g, s2))
}

fn peel_down(tree: &Tree, at: T) -> Option<Bf16Gemv> {
    let dn = tree.node(at);
    if dn.term != Term::Stage(Stage::Act(Act::Silu)) || !is_f32(dn.form) {
        return None;
    }
    let sc_id = dn.args[0];
    let g = (!tree.root(sc_id)).then(|| scaled_gemv(tree, sc_id))??;
    (tree.elements(at) == g.rows * g.n && u32::try_from(g.k).is_ok()).then_some(g)
}

fn untouched_between(tree: &Tree, first: T, second: T) -> bool {
    !((first.0 + 1)..second.0)
        .map(T)
        .any(|u| tree.node(u).args.contains(&first))
}

fn build_di_draft(
    tree: &Tree,
    dn: &Bf16Gemv,
    inj: &Bf16Gemv,
    s2_inj: f32,
    down_first: bool,
    partner: T,
) -> Option<Vec<Draft>> {
    if dn.x != inj.x || dn.rows != inj.rows || dn.k != inj.k {
        return None;
    }
    u32::try_from(dn.n.checked_add(inj.n)?).ok()?;
    let (main_elems, aux_elems) = if down_first {
        (dn.rows * dn.n, inj.rows * inj.n)
    } else {
        (inj.rows * inj.n, dn.rows * dn.n)
    };
    let kernel = MetalHcDownInject {
        rows: dn.rows,
        k: dn.k,
        n_dn: dn.n,
        n_inj: inj.n,
        s1_dn: dn.scale,
        s1_inj: inj.scale,
        s2_inj,
        down_first,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, dn.rows)),
    };
    Some(vec![
        Draft::new(kernel, [dn.x, dn.w, inj.w], main_elems).also(partner, aux_elems),
    ])
}

fn propose_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if let Some((inj, s2)) = peel_inject(tree, at) {
        return ((inj.x.0 + 1)..at.0).rev().map(T).find_map(|id| {
            let dn = peel_down(tree, id)?;
            untouched_between(tree, id, at)
                .then(|| build_di_draft(tree, &dn, &inj, s2, false, id))?
        });
    }
    let dn = peel_down(tree, at)?;
    ((dn.x.0 + 1)..at.0).rev().map(T).find_map(|id| {
        let (inj, s2) = peel_inject(tree, id)?;
        untouched_between(tree, id, at).then(|| build_di_draft(tree, &dn, &inj, s2, true, id))?
    })
}

fn why(_: &Tree, _: T) -> Option<String> {
    None
}

tessera_lower::rule!(
    "metal_hc_down_inject",
    propose_down_inject,
    why = why,
    lacks = LACKS
);
