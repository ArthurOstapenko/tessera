//! Fused Metal HyperConn up-mix and down+inject decode kernels.

use crate::form_bf16;
use tessera_graph::{Act, DimExpr, Op, Order, Stage, View};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, writable};
use tessera_lower::{
    Arg, Backend, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Step, T, Term, Tree,
    load_key, plan_target,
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
}

/// Rows, width and depth of F32 `x` by BF16 `w`.
fn gemv_sizes(tree: &Tree, x: T, w: T, out: T) -> Option<[usize; 3]> {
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
    let fits = (1..=MAX_ROWS).contains(&rows) && tree.elements(out) == rows * n;
    fits.then_some([rows, n, k])
}

fn decode_bf16_mm(tree: &Tree, mat_id: T) -> Option<Bf16Gemv> {
    let mat = tree.node(mat_id);
    if mat.term != Term::Op(Op::Matmul) {
        return None;
    }
    let [x, w] = mat.args[..] else { return None };
    let [rows, n, k] = gemv_sizes(tree, x, w, mat_id)?;
    Some(Bf16Gemv { x, w, rows, n, k })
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

tessera_composites::want! {
    /// HyperConn down rows and inject gates of one input.
    const DOWN_INJECT = "metal_hc_down_inject" reads "hc_down_inject" {
        inputs: ["x", "down", "inject"],
        outputs: ["down", "inject"],
        values: ["down_scale", "inject_scale", "inject_gain"],
        bodies: [0x475b_f638_685d_629b],
    }
}

fn propose_down_inject(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let tessera_composites::Named {
        inputs: [x, w_dn, w_inj],
        outputs: [down, inject],
        values: [s1_dn, s1_inj, s2_inj],
        counts: [],
        taps: [],
        ..
    } = tessera_composites::Named::find(tree, at, &DOWN_INJECT)?;
    let [rows, n_dn, k] = gemv_sizes(tree, x, w_dn, down)?;
    let [_, n_inj, k_inj] = gemv_sizes(tree, x, w_inj, inject)?;
    let f32_out = is_f32(tree.node(down).form) && is_f32(tree.node(inject).form);
    if k != k_inj || !f32_out || u32::try_from(k).is_err() {
        return None;
    }
    u32::try_from(n_dn.checked_add(n_inj)?).ok()?;
    let down_first = down == at;
    let (main, partner, aux) = if down_first {
        (rows * n_dn, inject, rows * n_inj)
    } else {
        (rows * n_inj, down, rows * n_dn)
    };
    let kernel = MetalHcDownInject {
        rows,
        k,
        n_dn,
        n_inj,
        s1_dn,
        s1_inj,
        s2_inj,
        down_first,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![
        Draft::new(kernel, [x, w_dn, w_inj], main).also(partner, aux),
    ])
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

fn is_form(bf16: bool, f: &dyn Stored) -> bool {
    form_bf16(f) == Some(bf16)
}

fn swaps_tail(order: &[u32], rank: usize) -> bool {
    rank >= 2
        && order.len() == rank
        && order[rank - 2] as usize == rank - 1
        && order[rank - 1] as usize == rank - 2
        && order[..rank - 2]
            .iter()
            .enumerate()
            .all(|(i, &ax)| ax as usize == i)
}

fn peel_views(tree: &Tree, mut id: T, allow_expand: bool) -> T {
    while !tree.root(id) {
        match tree.node(id).term {
            Term::Op(Op::View(View::Reshape(_))) => id = tree.node(id).args[0],
            Term::Op(Op::View(View::Expand { .. })) if allow_expand => id = tree.node(id).args[0],
            _ => break,
        }
    }
    id
}

fn pack_bf16(tree: &Tree, inputs: &[T], out: T) -> Option<u32> {
    let mut mask = 0u32;
    for (idx, &t) in inputs.iter().enumerate() {
        if form_bf16(tree.node(t).form)? {
            mask |= 1u32 << idx;
        }
    }
    if form_bf16(writable(tree.node(out).form))? {
        mask |= 1u32 << inputs.len();
    }
    Some(mask)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_sinkhorn",
    sizes = [self.rows, self.iters],
    work = self.rows * 16 * self.iters,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = sinkhorn_accepts,
    emits = sinkhorn_emits,
    needs = Needs::metal(THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_sinkhorn"),
    launches = sinkhorn_launches,
    load = sinkhorn_load,
    load_key = load_key((self.rows, self.iters, self.mask, self.tune)),
)]
struct MetalSinkhorn {
    rows: usize,
    iters: usize,
    eps: f32,
    mask: u32,
    tune: base::Tune,
}

fn sinkhorn_accepts(k: &MetalSinkhorn, i: usize, f: &dyn Stored) -> bool {
    i == 0 && is_form((k.mask & 1) != 0, f)
}

fn sinkhorn_emits(k: &MetalSinkhorn, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 1) & 1) != 0, f)
}

fn sinkhorn_load(k: &MetalSinkhorn, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    let elems = (k.rows * 16) as f64;
    Some(Load {
        threads: k.rows.div_ceil(8) * THREADS,
        group: THREADS,
        trips: k.iters as f64,
        trip: Ops {
            float: 8.0,
            special: 2.0,
            ..Ops::default()
        },
        reads: vec![elems * b(0)],
        written: elems * b(1),
        flight: 16.0,
        ..Load::default()
    })
}

fn sinkhorn_launches(k: &MetalSinkhorn, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.iters),
            Arg::value(&k.eps),
            Arg::count((k.mask & 1) as usize),
            Arg::count(((k.mask >> 1) & 1) as usize),
        ],
        shape: Shape::Grid {
            across: k.rows.div_ceil(8).max(1),
            down: 1,
            threads: THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_post_mix",
    sizes = [self.rows, self.dim],
    work = self.rows * 4 * self.dim,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = post_mix_accepts,
    emits = post_mix_emits,
    needs = Needs::metal(DI_THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_post_mix"),
    launches = post_mix_launches,
    load = post_mix_load,
    load_key = load_key((self.rows, self.dim, self.mask, self.tune)),
)]
struct MetalPostMix {
    rows: usize,
    dim: usize,
    mask: u32,
    tune: base::Tune,
}

fn post_mix_accepts(k: &MetalPostMix, i: usize, f: &dyn Stored) -> bool {
    i < 4 && is_form(((k.mask >> i) & 1) != 0, f)
}

fn post_mix_emits(k: &MetalPostMix, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 4) & 1) != 0, f)
}

fn post_mix_load(k: &MetalPostMix, _: usize) -> Option<Load> {
    let b = |bit: u32| if ((k.mask >> bit) & 1) != 0 { 2.0 } else { 4.0 };
    let rd = (k.rows * 4 * k.dim) as f64 * b(0) + (k.rows * k.dim) as f64 * b(1);
    let wr = (k.rows * 4 * k.dim) as f64 * b(4);
    Some(Load {
        threads: (k.rows * (k.dim / 4)).div_ceil(DI_THREADS) * DI_THREADS,
        group: DI_THREADS,
        trips: 4.0,
        trip: Ops {
            loads: 2.0,
            stores: 1.0,
            float: 20.0,
            width: 4.0,
            ..Ops::default()
        },
        reads: vec![rd],
        written: wr,
        flight: 32.0,
        ..Load::default()
    })
}

fn post_mix_launches(k: &MetalPostMix, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.read(3),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.dim),
            Arg::count(k.mask as usize),
        ],
        shape: Shape::Grid {
            across: (k.rows * (k.dim / 4)).div_ceil(DI_THREADS).max(1),
            down: 1,
            threads: DI_THREADS,
        },
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_mhc_scale_bias",
    sizes = [self.rows, 24],
    work = self.rows * 48,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    accepts = scale_bias_accepts,
    emits = scale_bias_emits,
    needs = Needs::metal(DI_THREADS, 0),
    source = PORT.source(self.tune, "metal_mhc_scale_bias"),
    launches = scale_bias_launches,
    load = scale_bias_load,
    load_key = load_key((self.rows, self.mask, self.tune)),
)]
struct MetalScaleBias {
    rows: usize,
    mask: u32,
    tune: base::Tune,
}

fn scale_bias_accepts(k: &MetalScaleBias, i: usize, f: &dyn Stored) -> bool {
    i < 3 && is_form(((k.mask >> i) & 1) != 0, f)
}

fn scale_bias_emits(k: &MetalScaleBias, f: &dyn Stored) -> bool {
    is_form(((k.mask >> 3) & 1) != 0, f)
}

fn scale_bias_load(k: &MetalScaleBias, _: usize) -> Option<Load> {
    let total = (k.rows * 24).max(1);
    let bytes = (total * 2) as f64;
    Some(Load {
        threads: total.div_ceil(DI_THREADS) * DI_THREADS,
        group: DI_THREADS,
        trips: 1.0,
        trip: Ops {
            float: 2.0,
            ..Ops::default()
        },
        reads: vec![bytes],
        written: bytes,
        flight: 8.0,
        ..Load::default()
    })
}

fn scale_bias_launches(k: &MetalScaleBias, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.mask as usize),
        ],
        shape: Shape::Grid {
            across: (k.rows * 24).max(1).div_ceil(DI_THREADS),
            down: 1,
            threads: DI_THREADS,
        },
    }]
}

fn propose_sinkhorn(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::UnitSum) || rank < 2 || end.shape[rank - 2..] != [4, 4] {
        return None;
    }
    let (mut cur, mut steps) = (at, 0usize);
    while tree.node(cur).term == Term::Stage(Stage::UnitSum) {
        if cur != at && tree.root(cur) {
            return None;
        }
        let perm_id = tree.node(cur).args[0];
        let perm = tree.node(perm_id);
        let Term::Op(Op::View(View::Permute(ref order))) = perm.term else {
            return None;
        };
        if tree.root(perm_id) || !swaps_tail(order, rank) {
            return None;
        }
        cur = perm.args[0];
        steps += 1;
    }
    if steps == 0 || steps.is_multiple_of(2) || tree.root(cur) {
        return None;
    }
    let Term::Stage(Stage::Shift(eps)) = tree.node(cur).term else {
        return None;
    };
    let sm = tree.node(cur).args[0];
    if tree.root(sm) || tree.node(sm).term != Term::Stage(Stage::Softmax) {
        return None;
    }
    let src = peel_views(tree, tree.node(sm).args[0], false);
    let mask = pack_bf16(tree, &[src], at)?;
    let rows: usize = end.shape[..rank - 2].iter().product();
    let k = MetalSinkhorn {
        rows,
        iters: steps.div_ceil(2),
        eps,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [src], rows * 16)])
}

fn expand_along(tree: &Tree, id: T, axis_want: usize) -> Option<T> {
    let n = (!tree.root(id)).then(|| tree.node(id))?;
    match n.term {
        Term::Op(Op::View(View::Expand { axis, .. })) if axis as usize == axis_want => {
            Some(peel_views(tree, n.args[0], false))
        }
        _ => None,
    }
}

fn propose_post_mix(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 2] != 4 {
        return None;
    }
    let dim = end.shape[rank - 1];
    if dim == 0 || !dim.is_multiple_of(4) {
        return None;
    }
    let rows: usize = end.shape[..rank - 2].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (hyper, comb_t, y, post) = [(a, b), (b, a)].into_iter().find_map(|(m_id, s_id)| {
        let mn = (!tree.root(m_id)).then(|| tree.node(m_id))?;
        let sn = (!tree.root(s_id)).then(|| tree.node(s_id))?;
        if mn.term != Term::Op(Op::Matmul) || sn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [comb_t, h_id] = mn.args[..] else {
            return None;
        };
        let cs = &tree.node(comb_t).shape;
        if cs.len() != rank || cs[rank - 2..] != [4, 4] || tree.elements(comb_t) != rows * 16 {
            return None;
        }
        let hn = (!tree.root(h_id)).then(|| tree.node(h_id))?;
        let Term::Op(Op::View(View::Permute(ref order))) = hn.term else {
            return None;
        };
        if !swaps_tail(order, rank) {
            return None;
        }
        let hyper = hn.args[0];
        let hs = &tree.node(hyper).shape;
        if hs.len() != rank || hs[rank - 2..] != [4, dim] || tree.elements(hyper) != rows * 4 * dim
        {
            return None;
        }
        let [sa, sb] = sn.args[..] else { return None };
        let (y, post) = [(sa, sb), (sb, sa)].into_iter().find_map(|(yc, pc)| {
            let y = expand_along(tree, yc, rank - 2)?;
            let p = expand_along(tree, pc, rank - 1)?;
            (tree.elements(y) == rows * dim && tree.elements(p) == rows * 4).then_some((y, p))
        })?;
        Some((hyper, comb_t, y, post))
    })?;
    let mask = pack_bf16(tree, &[hyper, y, post, comb_t], at)?;
    let k = MetalPostMix {
        rows,
        dim,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(
        k,
        [hyper, y, post, comb_t],
        rows * 4 * dim,
    )])
}

fn slice_expanded_scale(tree: &Tree, id: T, want_idx: u64, want_len: usize) -> Option<T> {
    let exp = tree.node(id);
    if !matches!(exp.term, Term::Op(Op::View(View::Expand { axis: 0, .. })))
        || exp.shape != [want_len]
    {
        return None;
    }
    let sl = tree.node(exp.args[0]);
    let Term::Op(Op::View(View::Slice {
        axis: 0, ref start, ..
    })) = sl.term
    else {
        return None;
    };
    let sc = sl.args[0];
    if *start != DimExpr::Const(want_idx) || sl.shape != [1] || tree.node(sc).shape != [3] {
        return None;
    }
    let root = match tree.node(sc).term {
        Term::Stage(Stage::Scale(v)) if (v - 1.0).abs() < 1e-6 => tree.node(sc).args[0],
        _ => sc,
    };
    (tree.node(root).shape == [3]).then_some(root)
}

fn propose_scale_bias(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let end = tree.node(at);
    let rank = end.shape.len();
    if end.term != Term::Stage(Stage::Add) || rank < 2 || end.shape[rank - 1] != 24 {
        return None;
    }
    let rows: usize = end.shape[..rank - 1].iter().product();
    let [a, b] = end.args[..] else { return None };
    let (proj, scale, base) = [(a, b), (b, a)].into_iter().find_map(|(mul_id, bias_id)| {
        let base = peel_views(tree, bias_id, true);
        let mn = tree.node(mul_id);
        if tree.node(base).shape != [24] || mn.term != Term::Stage(Stage::Mul) {
            return None;
        }
        let [ma, mb] = mn.args[..] else { return None };
        let (proj, scale) = [(ma, mb), (mb, ma)].into_iter().find_map(|(p_id, s_id)| {
            let n2 = tree.node(peel_views(tree, s_id, true));
            if !matches!(n2.term, Term::Op(Op::View(View::Concat))) || n2.shape != [24] {
                return None;
            }
            let n1 = tree.node(n2.args[0]);
            if !matches!(n1.term, Term::Op(Op::View(View::Concat))) || n1.shape != [8] {
                return None;
            }
            let s0 = slice_expanded_scale(tree, n1.args[0], 0, 4)?;
            let s1 = slice_expanded_scale(tree, n1.args[1], 1, 4)?;
            let s2 = slice_expanded_scale(tree, n2.args[1], 2, 16)?;
            (s0 == s1 && s1 == s2 && tree.elements(p_id) == rows * 24).then_some((p_id, s0))
        })?;
        Some((proj, scale, base))
    })?;
    let mask = pack_bf16(tree, &[proj, scale, base], at)?;
    let k = MetalScaleBias {
        rows,
        mask,
        tune: PORT.tune(&tree.knobs, &plan_target(tree, rows)),
    };
    Some(vec![Draft::new(k, [proj, scale, base], rows * 24)])
}

fn propose_mhc(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_sinkhorn(tree, at)
        .or_else(|| propose_post_mix(tree, at))
        .or_else(|| propose_scale_bias(tree, at))
}

tessera_lower::rule!("metal_mhc", propose_mhc, why = why, lacks = LACKS);
