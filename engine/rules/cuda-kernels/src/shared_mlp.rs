//! Single-row fused CUDA SwiGLU GEMV and scalar-gated down+residual GEMV.

use crate::kit::{kernel_file, target};
use tessera_device::{cuda_rule, f32_only};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Step, T, Term, Tree, load_key,
};

const WARPS: usize = 2;
const THREADS: usize = WARPS * 32;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - WARPS;
pub(crate) const MAX_K: usize = (u32::MAX as usize) - 256;
const STEP_K: f64 = 256.0;

kernel_file! {
    file = "shared_mlp.cu",
    rule = "shared_swiglu_cuda",
    check = propose_swiglu,
    concrete {
        min_groups: SMLP_MIN_GROUPS = 8;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum WeightKind {
    Bf16,
    Mxfp8,
    Int4,
}

impl WeightKind {
    fn from_form(form: &dyn Stored) -> Option<Self> {
        match form.name() {
            "bf16" => Some(Self::Bf16),
            "mxfp8" => Some(Self::Mxfp8),
            "int4_g32" => Some(Self::Int4),
            _ => None,
        }
    }

    fn row_bytes(self, k: usize) -> Option<usize> {
        match self {
            Self::Bf16 => k.checked_mul(2),
            Self::Mxfp8 => (k / 32).checked_mul(33),
            Self::Int4 => (k / 32).checked_mul(18),
        }
    }

    fn trip_ops(self, dual: bool) -> Ops {
        let m = if dual { 1.5 } else { 1.0 };
        match self {
            Self::Bf16 => Ops {
                float: 8.0 * m,
                int: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Mxfp8 => Ops {
                float: 12.0 * m,
                int: 8.0 * m,
                e4m3: 8.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
            Self::Int4 => Ops {
                float: 12.0 * m,
                int: 12.0 * m,
                loads: if dual { 3.0 } else { 2.0 },
                width: 16.0,
                fresh: 1.0,
                ..Ops::default()
            },
        }
    }
}

macro_rules! smlp_entry {
    ($kind:expr, $op:literal) => {
        match $kind {
            WeightKind::Bf16 => concat!("smlp_", $op, "_bf16"),
            WeightKind::Mxfp8 => concat!("smlp_", $op, "_mxfp8"),
            WeightKind::Int4 => concat!("smlp_", $op, "_int4"),
        }
    };
}

fn smlp_load(n: usize, k: usize, kind: WeightKind, dual: bool, reads: Vec<f64>) -> Option<Load> {
    Some(Load {
        threads: n.div_ceil(WARPS) * THREADS,
        group: THREADS,
        trips: (k as f64 / STEP_K).max(1.0),
        trip: kind.trip_ops(dual),
        reads,
        written: (4 * n) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("shared_swiglu_cuda"),
    sizes = [1, self.n, self.k],
    work = 2 * self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = swiglu_accepts,
    emits = f32_only,
    source = PORT.source(self.tune, smlp_entry!(self.kind, "swiglu")),
    launches = swiglu_launches,
    shape = Shape::grid((self.n.div_ceil(WARPS), 1), THREADS),
    load = swiglu_load,
    load_key = load_key((self.n, self.k, self.kind, self.tune)),
)]
struct SharedSwigluCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn swiglu_accepts(k: &SharedSwigluCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn swiglu_load(k: &SharedSwigluCuda, _: usize) -> Option<Load> {
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let reads = vec![w_bytes, w_bytes, (4 * k.k) as f64];
    smlp_load(k.n, k.k, k.kind, true, reads)
}

fn swiglu_launches(k: &SharedSwigluCuda, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed(if self.has_residual {
        "shared_down_scaled_add_cuda"
    } else {
        "shared_down_scaled_cuda"
    }),
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = PORT.module.needs(0, THREADS),
    accepts = down_accepts,
    emits = f32_only,
    source = PORT.source(self.tune, smlp_entry!(self.kind, "down")),
    launches = down_launches,
    shape = Shape::grid((self.n.div_ceil(WARPS), 1), THREADS),
    load = down_load,
    load_key = load_key((self.n, self.k, self.kind, self.has_residual, self.tune)),
)]
struct SharedDownScaledCuda {
    n: usize,
    k: usize,
    kind: WeightKind,
    has_residual: bool,
    form: &'static dyn Stored,
    tune: base::Tune,
}

fn down_accepts(k: &SharedDownScaledCuda, input: usize, form: &dyn Stored) -> bool {
    match input {
        1 => form.name() == k.form.name(),
        0 | 2 => form.name() == "f32",
        3 if k.has_residual => form.name() == "f32",
        _ => false,
    }
}

fn down_load(k: &SharedDownScaledCuda, _: usize) -> Option<Load> {
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, (4 * k.k) as f64, 4.0];
    if k.has_residual {
        reads.push((4 * k.n) as f64);
    }
    smlp_load(k.n, k.k, k.kind, false, reads)
}

fn down_launches(k: &SharedDownScaledCuda, step: &Step) -> Vec<Launch> {
    let has_res = u32::from(k.has_residual);
    let residual = step.read(if k.has_residual { 3 } else { 0 });
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            residual,
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&has_res),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

pub(crate) fn check_single_row_bounds(kind: WeightKind, n: usize, k: usize) -> Option<()> {
    if n == 0 || k == 0 || n > MAX_ROWS || k > MAX_K || !k.is_multiple_of(32) {
        return None;
    }
    let groups = n.div_ceil(WARPS);
    u32::try_from(n).ok()?;
    u32::try_from(k).ok()?;
    u32::try_from(groups).ok()?;
    let row_bytes = kind.row_bytes(k)?;
    n.checked_mul(row_bytes)?;
    Some(())
}

/// Peels unshared views down to a 1-element `f32` scalar.
fn peel_scalar_scale(tree: &Tree, mut t: T) -> Option<T> {
    while !tree.root(t) {
        let node = tree.node(t);
        if node.form.name() != "f32" {
            return None;
        }
        match node.term {
            Term::Op(Op::View(View::Expand { .. } | View::Reshape(_))) => {
                t = *node.args.first()?;
            }
            _ => break,
        }
    }
    (tree.elements(t) == 1 && tree.node(t).form.name() == "f32").then_some(t)
}

fn propose_swiglu(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
) -> Option<Result<Vec<Draft>, String>> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) || node.form.name() != "f32" {
        return None;
    }
    let [a, b] = node.args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (silu_t, up_t) in [(a, b), (b, a)] {
        if tree.root(silu_t) || tree.root(up_t) {
            continue;
        }
        let s_node = tree.node(silu_t);
        let u_node = tree.node(up_t);
        if s_node.term != Term::Stage(Stage::Act(Act::Silu))
            || s_node.form.name() != "f32"
            || u_node.term != Term::Op(Op::Matmul)
            || u_node.form.name() != "f32"
        {
            continue;
        }
        let [gate_t] = s_node.args[..] else {
            continue;
        };
        if tree.root(gate_t) {
            continue;
        }
        let g_node = tree.node(gate_t);
        if g_node.term != Term::Op(Op::Matmul) || g_node.form.name() != "f32" {
            continue;
        }
        let [x_g, w_gate] = g_node.args[..] else {
            continue;
        };
        let [x_u, w_up] = u_node.args[..] else {
            continue;
        };
        if x_g != x_u || !tree.leaf(w_gate) || !tree.leaf(w_up) {
            continue;
        }
        if tree.node(x_g).form.name() != "f32" {
            continue;
        }
        let wg_node = tree.node(w_gate);
        let wu_node = tree.node(w_up);
        let [n, k] = wg_node.shape[..] else {
            continue;
        };
        if wu_node.shape != wg_node.shape || wg_node.form.name() != wu_node.form.name() {
            continue;
        }
        if tree.elements(x_g) != k || tree.elements(at) != n {
            continue;
        }
        let Some(kind) = WeightKind::from_form(wg_node.form) else {
            continue;
        };
        check_single_row_bounds(kind, n, k)?;
        let kernel = SharedSwigluCuda {
            n,
            k,
            kind,
            form: wg_node.form,
            tune: port.tune(&tree.knobs, &target(tree, 1)),
        };
        return Some(Ok(vec![Draft::new(kernel, [x_g, w_gate, w_up], n)]));
    }
    None
}

struct ScaledDownSite {
    x: T,
    w: T,
    scale: T,
    n: usize,
    k: usize,
    kind: WeightKind,
    form: &'static dyn Stored,
}

fn match_scaled_matmul(tree: &Tree, mul_t: T) -> Option<ScaledDownSite> {
    let m_node = tree.node(mul_t);
    if m_node.term != Term::Stage(Stage::Mul) || m_node.form.name() != "f32" {
        return None;
    }
    let [u, v] = m_node.args[..] else {
        return None;
    };
    if u == v {
        return None;
    }
    for (mat_t, scale_t) in [(u, v), (v, u)] {
        if tree.root(mat_t) {
            continue;
        }
        let mat_node = tree.node(mat_t);
        if mat_node.term != Term::Op(Op::Matmul) || mat_node.form.name() != "f32" {
            continue;
        }
        let Some(scale) = peel_scalar_scale(tree, scale_t) else {
            continue;
        };
        if scale == mat_t {
            continue;
        }
        let [x, w] = mat_node.args[..] else {
            continue;
        };
        if !tree.leaf(w) || tree.node(x).form.name() != "f32" {
            continue;
        }
        let w_node = tree.node(w);
        let [n, k] = w_node.shape[..] else {
            continue;
        };
        if tree.elements(x) != k || tree.elements(mul_t) != n {
            continue;
        }
        let Some(kind) = WeightKind::from_form(w_node.form) else {
            continue;
        };
        check_single_row_bounds(kind, n, k)?;
        return Some(ScaledDownSite {
            x,
            w,
            scale,
            n,
            k,
            kind,
            form: w_node.form,
        });
    }
    None
}

/// Matches a scaled matmul plus an `f32` residual.
fn match_down_add(tree: &Tree, at: T) -> Option<(ScaledDownSite, T)> {
    let [a, b] = tree.node(at).args[..] else {
        return None;
    };
    if a == b {
        return None;
    }
    for (mul_t, residual) in [(a, b), (b, a)] {
        if tree.root(mul_t) || tree.node(residual).form.name() != "f32" {
            continue;
        }
        let Some(site) = match_scaled_matmul(tree, mul_t) else {
            continue;
        };
        if tree.elements(residual) != site.n || tree.elements(at) != site.n {
            continue;
        }
        return Some((site, residual));
    }
    None
}

fn propose_down_scaled(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let node = tree.node(at);
    if node.form.name() != "f32" {
        return None;
    }
    let (site, residual) = match node.term {
        Term::Stage(Stage::Add) => {
            let (site, residual) = match_down_add(tree, at)?;
            (site, Some(residual))
        }
        Term::Stage(Stage::Mul) => (match_scaled_matmul(tree, at)?, None),
        _ => return None,
    };
    let kernel = SharedDownScaledCuda {
        n: site.n,
        k: site.k,
        kind: site.kind,
        has_residual: residual.is_some(),
        form: site.form,
        tune: PORT.tune(&tree.knobs, &target(tree, 1)),
    };
    let reads = [site.x, site.w, site.scale].into_iter().chain(residual);
    Some(vec![Draft::new(kernel, reads, site.n)])
}

cuda_rule!("shared_down_scaled_cuda", propose_down_scaled);
