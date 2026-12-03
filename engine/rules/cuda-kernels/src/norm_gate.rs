//! Fused CUDA RMSNorm with output activation gate.

use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const WARP_LANES: usize = 32;
pub(crate) const SMALL_ROW_LIMIT: usize = 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 128;

fn form_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "f32" => Some(false),
        "bf16" => Some(true),
        _ => None,
    }
}

fn flag_bf16(flags: u8, bit: u8) -> bool {
    (flags & (1 << bit)) != 0
}

fn flag_bytes(flags: u8, bit: u8, elems: usize) -> f64 {
    (if flag_bf16(flags, bit) { 2 } else { 4 } * elems) as f64
}

fn pick_entry(warps: usize, flags: u8) -> &'static str {
    match (warps, flags) {
        (1, 0b0000) => "ng_w1_f32",
        (1, 0b0010) => "ng_w1_wbf16",
        (1, 0b1111) => "ng_w1_bf16",
        (1, _) => "ng_w1_mixed",
        (_, 0b0000) => "ng_w4_f32",
        (_, 0b0010) => "ng_w4_wbf16",
        (_, 0b1111) => "ng_w4_bf16",
        (_, _) => "ng_w4_mixed",
    }
}

fn kernel_name(flags: u8) -> &'static str {
    match flags {
        0b0000 => "norm_gate_cuda",
        0b0010 => "norm_gate_cuda_wbf16",
        0b1111 => "norm_gate_cuda_bf16",
        _ => "norm_gate_cuda_mixed",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = kernel_name(self.flags),
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = ng_needs(self),
    accepts = ng_accepts,
    emits = ng_emits,
    source = ng_source(self),
    launches = ng_launches,
    shape = Shape::Grid {
        across: self.rows.div_ceil(self.warps),
        down: 1,
        threads: self.warps * WARP_LANES,
    },
    load = ng_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.warps,
        self.silu,
        self.flags,
        self.tune,
    )),
)]
struct NormGateCuda {
    rows: usize,
    width: usize,
    warps: usize,
    eps: f32,
    silu: bool,
    /// Bitmask: bit0=x, bit1=w, bit2=z, bit3=out BF16 flags.
    flags: u8,
    tune: base::Tune,
}

fn ng_needs(k: &NormGateCuda) -> Needs {
    PORT.module.needs(0, k.warps * WARP_LANES)
}

fn ng_accepts(k: &NormGateCuda, input: usize, form: &dyn Stored) -> bool {
    let bit = match input {
        0..=2 => input as u8,
        _ => return false,
    };
    form_bf16(form) == Some(flag_bf16(k.flags, bit))
}

fn ng_emits(k: &NormGateCuda, form: &dyn Stored) -> bool {
    form_bf16(form) == Some(flag_bf16(k.flags, 3))
}

fn ng_source(k: &NormGateCuda) -> Source {
    PORT.source(k.tune, pick_entry(k.warps, k.flags))
}

fn ng_load(k: &NormGateCuda, _: usize) -> Option<Load> {
    let elems = k.rows * k.width;
    let x_bytes = flag_bytes(k.flags, 0, elems);
    let w_bytes = flag_bytes(k.flags, 1, k.width);
    let z_bytes = flag_bytes(k.flags, 2, elems);
    let o_bytes = flag_bytes(k.flags, 3, elems);
    let trips = (k.width.div_ceil(128)) as f64;
    let reads = if k.width == 128 {
        vec![x_bytes, w_bytes, z_bytes]
    } else {
        vec![x_bytes, x_bytes, w_bytes, z_bytes]
    };
    Some(Load {
        threads: k.rows.div_ceil(k.warps) * k.warps * WARP_LANES,
        group: k.warps * WARP_LANES,
        trips,
        trip: Ops {
            float: 20.0,
            loads: 3.0,
            width: if k.flags == 0b1111 { 8.0 } else { 16.0 },
            fresh: 1.0,
            ..Ops::default()
        },
        reads,
        written: o_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn ng_launches(k: &NormGateCuda, step: &Step) -> Vec<Launch> {
    let mode = u32::from(k.silu) | (u32::from(k.flags) << 1);
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            step.out(),
            Arg::value(&k.eps),
            Arg::count(k.rows),
            Arg::count(k.width),
            Arg::value(&mode),
        ],
        shape: k.shape().expect("a grid"),
    }]
}

/// Peels unshared form-preserving reshapes off `t`.
fn peel_reshapes(tree: &Tree, mut t: T, len: usize) -> T {
    let want = tree.node(t).form.name();
    while !tree.root(t) {
        let node = tree.node(t);
        if !matches!(node.term, Term::Op(Op::View(View::Reshape(_)))) || node.form.name() != want {
            break;
        }
        let Some(&inner) = node.args.first() else {
            break;
        };
        if tree.node(inner).form.name() != want || tree.elements(inner) != len {
            break;
        }
        t = inner;
    }
    t
}

pub(crate) fn check_bounds(rows: usize, width: usize) -> Option<usize> {
    if rows == 0 || width == 0 || rows > MAX_ROWS || width > MAX_WIDTH || !width.is_multiple_of(4) {
        return None;
    }
    let warps = if rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    let groups = rows.div_ceil(warps);
    u32::try_from(rows).ok()?;
    u32::try_from(width).ok()?;
    u32::try_from(groups).ok()?;
    rows.checked_mul(width)?;
    Some(warps)
}

struct NgSite {
    x: T,
    w: T,
    z: T,
    eps: f32,
    silu: bool,
    rows: usize,
    width: usize,
    flags: u8,
}

fn match_site(tree: &Tree, at: T) -> Option<NgSite> {
    let node = tree.node(at);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let o_bf16 = form_bf16(writable(node.form))?;
    let [a, b] = node.args[..] else {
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
        if form_bf16(n_node.form).is_none() || form_bf16(g_node.form).is_none() {
            continue;
        }
        let Term::Stage(Stage::RmsNorm { eps }) = n_node.term else {
            continue;
        };
        if !eps.is_finite() || eps < 0.0 {
            continue;
        }
        let [x, w] = n_node.args[..] else {
            continue;
        };
        let silu = match g_node.term {
            Term::Stage(Stage::Act(Act::Sigmoid)) => false,
            Term::Stage(Stage::Act(Act::Silu)) => true,
            _ => continue,
        };
        let [z_raw] = g_node.args[..] else {
            continue;
        };
        let z = peel_reshapes(tree, z_raw, len);
        let x_node = tree.node(x);
        let (Some(x_bf16), Some(z_bf16), Some(w_bf16)) = (
            form_bf16(x_node.form),
            form_bf16(tree.node(z).form),
            form_bf16(plain(tree.node(w).form)),
        ) else {
            continue;
        };
        let width = *x_node.shape.last()?;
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
        if check_bounds(rows, width).is_none() {
            continue;
        }
        let flags = u8::from(x_bf16)
            | (u8::from(w_bf16) << 1)
            | (u8::from(z_bf16) << 2)
            | (u8::from(o_bf16) << 3);
        return Some(NgSite {
            x,
            w,
            z,
            eps,
            silu,
            rows,
            width,
            flags,
        });
    }
    None
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Vec<Draft>> {
    let site = match_site(tree, at)?;
    let warps = if site.rows <= SMALL_ROW_LIMIT { 1 } else { 4 };
    let target = Target {
        rows: site.rows as u64,
        chip: &tree.chip,
    };
    let kernel = NormGateCuda {
        rows: site.rows,
        width: site.width,
        warps,
        eps: site.eps,
        silu: site.silu,
        flags: site.flags,
        tune: port.tune(&tree.knobs, &target),
    };
    Some(vec![Draft::new(
        kernel,
        [site.x, site.w, site.z],
        site.rows * site.width,
    )])
}

mod base {
    use super::{Draft, T, Tree, propose};

    tessera_lower::kernel_base! {
        abstract {}
        concrete {
            w1_threads: NG_W1_THREADS = 32;
            w1_min_groups: NG_W1_MIN_GROUPS = 8;
            w4_threads: NG_W4_THREADS = 128;
            w4_min_groups: NG_W4_MIN_GROUPS = 4;
        }
    }

    const fn required(_: &Port) -> &'static [&'static str] {
        &["w1_threads", "w1_min_groups", "w4_threads", "w4_min_groups"]
    }

    pub fn check(tree: &Tree, at: T, port: &'static Port) -> Option<Result<Vec<Draft>, String>> {
        propose(tree, at, port).map(Ok)
    }
}

tessera_lower::kernel_module! {
    file = "norm_gate.cu",
    base = base,
    rule = "norm_gate_cuda",
}
