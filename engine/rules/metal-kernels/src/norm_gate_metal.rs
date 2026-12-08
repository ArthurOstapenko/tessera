//! Fused Metal RMSNorm with trailing SiLU or Sigmoid gate.

use crate::form_bf16;
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree, load_key,
    plan_target,
};

const LANES: usize = 32;
const SMALL_ROWS: usize = 256;

crate::metal_module! {
    file = "norm_gate_metal.metal",
    rule = "metal_norm_gate",
    check = propose,
    define = lanes: MNG_LANES = 32,
}

fn gate_silu(term: &Term) -> Option<bool> {
    match term {
        Term::Stage(Stage::Act(Act::Sigmoid)) => Some(false),
        Term::Stage(Stage::Act(Act::Silu)) => Some(true),
        _ => None,
    }
}

fn peel_view(tree: &Tree, mut id: T, len: usize) -> T {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(id).term {
        let next = tree.node(id).args[0];
        if tree.node(next).form.name() != F32_FORM.name() || tree.elements(next) != len {
            break;
        }
        id = next;
    }
    id
}

fn peel_absorb(tree: &Tree, mut id: T, len: usize) -> Option<T> {
    while let Term::Op(Op::View(View::Reshape(_))) = tree.node(id).term {
        if tree.root(id) {
            return None;
        }
        let next = tree.node(id).args[0];
        if tree.node(next).form.name() != F32_FORM.name() || tree.elements(next) != len {
            return None;
        }
        id = next;
    }
    (!tree.root(id)).then_some(id)
}

/// Zero-SMEM fused Metal grouped norm-after-gate with optional skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_gate_norm",
    sizes = [self.rows, self.groups, self.width, usize::from(self.has_d)],
    work = self.rows * self.groups * self.width,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = gn_accepts,
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = PORT.source(self.tune, if self.simds == 1 { "mng_post_w1" } else { "mng_post_w4" }),
    launches = gn_launches,
    load = gn_load,
    load_key = load_key((
        self.rows,
        self.groups,
        self.width,
        self.head_dim,
        self.simds,
        self.silu,
        self.w_bf16,
        self.has_d,
        self.d_bf16,
        self.tune,
    )),
)]
struct MetalGateNorm {
    rows: usize,
    groups: usize,
    width: usize,
    head_dim: usize,
    simds: usize,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    has_d: bool,
    d_bf16: bool,
    tune: base::Tune,
}

fn gn_accepts(k: &MetalGateNorm, i: usize, f: &dyn Stored) -> bool {
    if k.has_d {
        match i {
            0 | 1 | 3 => f.name() == F32_FORM.name(),
            2 => form_bf16(f) == Some(k.d_bf16),
            4 => form_bf16(f) == Some(k.w_bf16),
            _ => false,
        }
    } else {
        match i {
            0 | 1 => f.name() == F32_FORM.name(),
            2 => form_bf16(f) == Some(k.w_bf16),
            _ => false,
        }
    }
}

fn gn_launches(k: &MetalGateNorm, step: &Step) -> Vec<Launch> {
    let flags = u32::from(k.silu)
        | (u32::from(k.w_bf16) << 1)
        | (u32::from(k.has_d) << 2)
        | (u32::from(k.d_bf16) << 3);
    let (x_arg, d_arg, g_arg, w_arg) = if k.has_d {
        (step.read(1), step.read(2), step.read(3), step.read(4))
    } else {
        (step.read(0), step.read(2), step.read(1), step.read(2))
    };
    let args = vec![
        step.read(0),
        x_arg,
        d_arg,
        g_arg,
        w_arg,
        step.out(),
        Arg::value(&k.eps),
        Arg::count(k.rows),
        Arg::count(k.groups),
        Arg::count(k.width),
        Arg::count(k.head_dim),
        Arg::value(&flags),
    ];
    let total_groups = k.rows * k.groups;
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: total_groups.div_ceil(k.simds),
            down: 1,
            threads: k.simds * LANES,
        },
    }]
}

fn gn_load(k: &MetalGateNorm, _: usize) -> Option<Load> {
    let total_dim = k.groups * k.width;
    let elems = k.rows * total_dim;
    let wb = if k.w_bf16 { 2 } else { 4 };
    let mut reads = vec![
        (4 * elems) as f64,
        (4 * elems) as f64,
        (wb * total_dim) as f64,
    ];
    if k.has_d {
        let db = if k.d_bf16 { 2 } else { 4 };
        reads.push((4 * elems) as f64);
        reads.push((db * (total_dim / k.head_dim)) as f64);
    }
    let total_groups = k.rows * k.groups;
    Some(Load {
        threads: total_groups.div_ceil(k.simds) * k.simds * LANES,
        group: k.simds * LANES,
        trips: k.width.div_ceil(128) as f64,
        reads,
        written: (4 * elems) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

/// Zero-SMEM fused Metal `rms_norm(x, w, eps) * gate(z)`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_norm_gate",
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    accepts = ng_accepts,
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = PORT.source(self.tune, if self.simds == 1 { "mng_w1" } else { "mng_w4" }),
    launches = ng_launches,
    load = ng_load,
    load_key = load_key((self.rows, self.width, self.simds, self.silu, self.w_bf16, self.tune)),
)]
struct MetalNormGate {
    rows: usize,
    width: usize,
    simds: usize,
    eps: f32,
    silu: bool,
    w_bf16: bool,
    tune: base::Tune,
}

fn ng_accepts(k: &MetalNormGate, i: usize, f: &dyn Stored) -> bool {
    match i {
        0 | 2 => f.name() == F32_FORM.name(),
        1 => form_bf16(f) == Some(k.w_bf16),
        _ => false,
    }
}

fn ng_launches(k: &MetalNormGate, step: &Step) -> Vec<Launch> {
    let flags = u32::from(k.silu) | (u32::from(k.w_bf16) << 1);
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::value(&k.eps),
        Arg::count(k.rows),
        Arg::count(k.width),
        Arg::value(&flags),
    ];
    vec![Launch {
        args,
        shape: Shape::Grid {
            across: k.rows.div_ceil(k.simds),
            down: 1,
            threads: k.simds * LANES,
        },
    }]
}

fn ng_load(k: &MetalNormGate, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let wb = if k.w_bf16 { 2 } else { 4 };
    Some(Load {
        threads: k.rows.div_ceil(k.simds) * k.simds * LANES,
        group: k.simds * LANES,
        trips: k.width.div_ceil(128) as f64,
        reads: vec![
            (4 * elems) as f64,
            (wb * k.width) as f64,
            (4 * elems) as f64,
        ],
        written: (4 * elems) as f64,
        flight: 64.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    propose_pre(tree, at, port).or_else(|| propose_post(tree, at, port))
}

fn match_skip_d(
    tree: &Tree,
    val_raw: T,
    len: usize,
    total_dim: usize,
    width: usize,
) -> Option<(T, T, T, usize, bool)> {
    let add_id = peel_absorb(tree, val_raw, len)?;
    let an = tree.node(add_id);
    let [aa, ab] = an.args[..] else { return None };
    if an.term != Term::Stage(Stage::Add) || an.form.name() != F32_FORM.name() {
        return None;
    }
    for (scan_raw, xd_raw) in [(aa, ab), (ab, aa)] {
        let Some(xd_id) = peel_absorb(tree, xd_raw, len) else {
            continue;
        };
        let xdn = tree.node(xd_id);
        let [xa, xb] = xdn.args[..] else { continue };
        if xdn.term != Term::Stage(Stage::Mul) || xdn.form.name() != F32_FORM.name() {
            continue;
        }
        for (x_raw, d_exp_id) in [(xa, xb), (xb, xa)] {
            if tree.root(d_exp_id) {
                continue;
            }
            let dn = tree.node(d_exp_id);
            let Term::Op(Op::View(View::Expand { axis: 1, .. })) = dn.term else {
                continue;
            };
            let [heads, head_dim] = dn.shape[..] else {
                continue;
            };
            if heads == 0
                || head_dim == 0
                || !head_dim.is_multiple_of(4)
                || heads * head_dim != total_dim
                || !width.is_multiple_of(head_dim)
            {
                continue;
            }
            let xds = &xdn.shape;
            if xds.len() < 2 || xds[xds.len() - 2..] != [heads, head_dim] {
                continue;
            }
            let inner = dn.args[0];
            if tree.root(inner) || tree.node(inner).shape != [heads, 1] {
                continue;
            }
            let mut d_id = inner;
            while let Term::Op(Op::View(View::Reshape(_))) = tree.node(d_id).term {
                if tree.root(d_id) {
                    break;
                }
                let next = tree.node(d_id).args[0];
                if form_bf16(tree.node(next).form).is_none() || tree.elements(next) != heads {
                    break;
                }
                d_id = next;
            }
            let Some(d_bf16) = form_bf16(tree.node(d_id).form) else {
                continue;
            };
            if tree.elements(d_id) != heads {
                continue;
            }
            let x_id = peel_view(tree, x_raw, len);
            let scan_id = peel_view(tree, scan_raw, len);
            if tree.node(x_id).form.name() == F32_FORM.name()
                && tree.node(scan_id).form.name() == F32_FORM.name()
                && tree.elements(x_id) == len
                && tree.elements(scan_id) == len
            {
                return Some((scan_id, x_id, d_id, head_dim, d_bf16));
            }
        }
    }
    None
}

fn propose_post(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let mul = tree.node(at);
    let [a, b] = mul.args[..] else { return None };
    if mul.term != Term::Stage(Stage::Mul) || a == b || mul.form.name() != F32_FORM.name() {
        return None;
    }
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    for (rms_raw, w_id) in [(a, b), (b, a)] {
        let wn = tree.node(w_id);
        let Some(w_bf16) = form_bf16(wn.form) else {
            continue;
        };
        let total_dim = tree.elements(w_id);
        if wn.shape != [total_dim]
            || total_dim == 0
            || !len.is_multiple_of(total_dim)
            || mul.shape.last() != Some(&total_dim)
        {
            continue;
        }
        let Some(rms_id) = peel_absorb(tree, rms_raw, len) else {
            continue;
        };
        let rn = tree.node(rms_id);
        let Term::Stage(Stage::Rms { eps }) = rn.term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 || rn.form.name() != F32_FORM.name() {
            continue;
        }
        let width = *rn.shape.last()?;
        if width == 0 || !width.is_multiple_of(4) || !total_dim.is_multiple_of(width) {
            continue;
        }
        let Some(gated_id) = peel_absorb(tree, rn.args[0], len) else {
            continue;
        };
        let gn = tree.node(gated_id);
        let [ga, gb] = gn.args[..] else { continue };
        if gn.term != Term::Stage(Stage::Mul) || ga == gb || gn.form.name() != F32_FORM.name() {
            continue;
        }
        let rows = len / total_dim;
        let groups = total_dim / width;
        let total_groups = rows * groups;
        let simds = if total_groups <= SMALL_ROWS { 1 } else { 4 };
        if u32::try_from(rows).is_err()
            || u32::try_from(groups).is_err()
            || u32::try_from(width).is_err()
            || u32::try_from(total_groups).is_err()
            || u32::try_from(total_groups.div_ceil(simds)).is_err()
        {
            continue;
        }
        for (val_raw, act_raw) in [(ga, gb), (gb, ga)] {
            let Some(act_id) = peel_absorb(tree, act_raw, len) else {
                continue;
            };
            let an = tree.node(act_id);
            if an.form.name() != F32_FORM.name() {
                continue;
            }
            let Some(silu) = gate_silu(&an.term) else {
                continue;
            };
            let gate_id = peel_view(tree, an.args[0], len);
            if tree.node(gate_id).form.name() != F32_FORM.name() || tree.elements(gate_id) != len {
                continue;
            }
            let tune = port.tune(&tree.knobs, &plan_target(tree, rows));
            if let Some((scan_id, x_id, d_id, head_dim, d_bf16)) =
                match_skip_d(tree, val_raw, len, total_dim, width)
            {
                let k = MetalGateNorm {
                    rows,
                    groups,
                    width,
                    head_dim,
                    simds,
                    eps,
                    silu,
                    w_bf16,
                    has_d: true,
                    d_bf16,
                    tune,
                };
                return Some(vec![Draft::new(
                    k,
                    [scan_id, x_id, d_id, gate_id, w_id],
                    len,
                )]);
            }
            let scan_id = peel_view(tree, val_raw, len);
            if tree.node(scan_id).form.name() != F32_FORM.name() || tree.elements(scan_id) != len {
                continue;
            }
            let k = MetalGateNorm {
                rows,
                groups,
                width,
                head_dim: width,
                simds,
                eps,
                silu,
                w_bf16,
                has_d: false,
                d_bf16: false,
                tune,
            };
            return Some(vec![Draft::new(k, [scan_id, gate_id, w_id], len)]);
        }
    }
    None
}

fn propose_pre(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let mul = tree.node(at);
    let [a, b] = mul.args[..] else { return None };
    if mul.term != Term::Stage(Stage::Mul) || a == b || mul.form.name() != F32_FORM.name() {
        return None;
    }
    let len = tree.elements(at);
    if len == 0 {
        return None;
    }
    for (norm_id, gate_id) in [(a, b), (b, a)] {
        if tree.root(norm_id) || tree.root(gate_id) {
            continue;
        }
        let (nn, gn) = (tree.node(norm_id), tree.node(gate_id));
        if nn.form.name() != F32_FORM.name() || gn.form.name() != F32_FORM.name() {
            continue;
        }
        let Term::Stage(Stage::RmsNorm { eps }) = nn.term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let [x, w] = nn.args[..] else { continue };
        let Some(silu) = gate_silu(&gn.term) else {
            continue;
        };
        let [z_raw] = gn.args[..] else { continue };
        let z = peel_view(tree, z_raw, len);
        let Some(w_bf16) = form_bf16(tree.node(w).form) else {
            continue;
        };
        if tree.node(x).form.name() != F32_FORM.name()
            || tree.node(z).form.name() != F32_FORM.name()
        {
            continue;
        }
        let width = *tree.node(x).shape.last()?;
        if width == 0
            || !width.is_multiple_of(4)
            || tree.elements(x) != len
            || tree.elements(z) != len
            || !len.is_multiple_of(width)
            || tree.elements(w) != width
        {
            continue;
        }
        let rows = len / width;
        let simds = if rows <= SMALL_ROWS { 1 } else { 4 };
        if u32::try_from(rows).is_err()
            || u32::try_from(width).is_err()
            || u32::try_from(rows.div_ceil(simds)).is_err()
        {
            continue;
        }
        let k = MetalNormGate {
            rows,
            width,
            simds,
            eps,
            silu,
            w_bf16,
            tune: port.tune(&tree.knobs, &plan_target(tree, rows)),
        };
        return Some(vec![Draft::new(k, [x, w, z], len)]);
    }
    None
}
