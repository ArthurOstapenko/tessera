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

/// Zero-SMEM fused Metal grouped norm-after-gate with optional skip.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "metal_gate_norm",
    sizes = [self.spec.rows, self.spec.groups, self.spec.width, usize::from(self.spec.has_d)],
    work = self.spec.elem_count(),
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    accepts = self.spec.accepts(input, form),
    emits = form.name() == F32_FORM.name(),
    needs = Needs::metal(self.simds * LANES, 0),
    source = PORT.source(self.tune, if self.simds == 1 { "mng_post_w1" } else { "mng_post_w4" }),
    launches = vec![self.spec.launch(step, self.simds)],
    load = Some(self.spec.load(self.simds)),
    load_key = load_key((self.spec.load_key_bits(self.simds), self.tune)),
)]
struct MetalGateNorm {
    spec: tessera_composites::gate_norm::PostGateNorm,
    simds: usize,
    tune: base::Tune,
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

fn propose_post(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let spec: tessera_composites::gate_norm::PostGateNorm = tree.site(at)?;
    let simds = if spec.groups_total() <= SMALL_ROWS {
        1
    } else {
        4
    };
    let kernel = MetalGateNorm {
        spec,
        simds,
        tune: port.tune(&tree.knobs, &plan_target(tree, spec.rows)),
    };
    Some(vec![Draft::new(
        kernel,
        spec.read_slice().iter().copied(),
        spec.elem_count(),
    )])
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
