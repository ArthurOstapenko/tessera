//! Fused CUDA/ROCm RMSNorm with output activation gate.

use crate::kit::{flag_bf16, flag_bytes, form_bf16, kernel_file, plan_target};
use tessera_device::{Backend, cuda_prefixed, needs, rocm_rule};
use tessera_graph::{Act, Op, Order, Stage, View};
use tessera_lower::form::{Load as Stored, plain, writable};
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Term, Tree,
    load_key,
};

tessera_device::device_module!(
    rocm_text = Rocm("norm_gate.kernel", include_str!("norm_gate.cu"), &[])
);

tessera_lower::knob_table! {
    kernel "norm_gate_rocm" as RocmTune;
    small_row_limit = SMALL_ROW_LIMIT, knob 0..=4096;
    waves_per_eu, knob 1..=16, unset;
}

const WARP_LANES: usize = 32;
pub(crate) const SMALL_ROW_LIMIT: usize = 256;
pub(crate) const MAX_ROWS: usize = (u32::MAX as usize) - 4;
pub(crate) const MAX_WIDTH: usize = (u32::MAX as usize) - 128;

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

fn kernel_name(rocm: bool, flags: u8) -> &'static str {
    match (rocm, flags) {
        (true, 0b0000) => "norm_gate_rocm",
        (true, 0b0010) => "norm_gate_rocm_wbf16",
        (true, 0b1111) => "norm_gate_rocm_bf16",
        (true, _) => "norm_gate_rocm_mixed",
        (false, 0b0000) => "norm_gate_cuda",
        (false, 0b0010) => "norm_gate_cuda_wbf16",
        (false, 0b1111) => "norm_gate_cuda_bf16",
        (false, _) => "norm_gate_cuda_mixed",
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = kernel_name(self.rocm, self.flags),
    sizes = [self.rows, self.width, usize::from(self.silu)],
    work = self.rows * self.width,
    guess = GUESS * 0.2,
    order = Order::PerConfig,
    needs = ng_needs(self),
    accepts = ng_accepts,
    emits = ng_emits,
    source = ng_source(self),
    launches = ng_launches,
    shape = Shape::grid((self.rows.div_ceil(self.warps), 1), self.warps * WARP_LANES),
    load = ng_load,
    load_key = load_key((
        self.rows,
        self.width,
        self.warps,
        self.silu,
        self.flags,
        self.tune,
        self.rocm,
        self.rocm_waves,
    )),
    row_slice = (rows, 1, 1, 5, 0, 0), stream_io = (if self.width == 128 { 5 } else { 4 }, 0),
)]
struct NormGateCuda {
    rows: usize,
    width: usize,
    warps: usize,
    eps: f32,
    silu: bool,
    /// Bitmask: bit0=x, bit1=w, bit2=z, bit3=out BF16 flags.
    flags: u8,
    tune: Option<base::Tune>,
    rocm: bool,
    rocm_waves: Option<usize>,
}

fn ng_needs(k: &NormGateCuda) -> Needs {
    if k.rocm {
        needs(Backend::Rocm, 0, k.warps * WARP_LANES)
    } else {
        PORT.module.needs(0, k.warps * WARP_LANES)
    }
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
    let entry = pick_entry(k.warps, k.flags);
    match k.tune {
        Some(t) => PORT.source(t, entry),
        None => Source::rocm(
            cuda_prefixed(rocm_text(), k.rocm_waves.map(|v| ("NG_WAVES", v))),
            entry,
        ),
    }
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
    warps: usize,
    flags: u8,
}

fn match_site(tree: &Tree, at: T, rocm: bool) -> Option<NgSite> {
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
        let Some(base_warps) = check_bounds(rows, width) else {
            continue;
        };
        let warps = if rocm {
            let limit = RocmTune::at(&tree.knobs, plan_target(tree, rows)).small_row_limit();
            if rows <= limit { 1 } else { 4 }
        } else {
            base_warps
        };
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
            warps,
            flags,
        });
    }
    None
}

fn propose_with(
    tree: &Tree,
    at: T,
    port: &'static base::Port,
    rocm: bool,
) -> Option<Result<Vec<Draft>, String>> {
    let site = match_site(tree, at, rocm)?;
    let tgt = plan_target(tree, site.rows);
    let (tune, rocm_waves) = if rocm {
        (None, RocmTune::at(&tree.knobs, tgt).waves_per_eu())
    } else {
        (Some(port.tune(&tree.knobs, &tgt)), None)
    };
    let kernel = NormGateCuda {
        rows: site.rows,
        width: site.width,
        warps: site.warps,
        eps: site.eps,
        silu: site.silu,
        flags: site.flags,
        tune,
        rocm,
        rocm_waves,
    };
    Some(Ok(vec![Draft::new(
        kernel,
        [site.x, site.w, site.z],
        site.rows * site.width,
    )]))
}

fn propose(tree: &Tree, at: T, port: &'static base::Port) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, port, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Result<Vec<Draft>, String>> {
    propose_with(tree, at, &PORT, true)
}

kernel_file! {
    file = "norm_gate.cu",
    rule = "norm_gate_cuda",
    check = propose,
    concrete {
        w1_threads: NG_W1_THREADS = 32;
        w1_min_groups: NG_W1_MIN_GROUPS = 8, knob 1..=16;
        w4_threads: NG_W4_THREADS = 128;
        w4_min_groups: NG_W4_MIN_GROUPS = 4, knob 1..=8;
    }
}

rocm_rule!("norm_gate_rocm", check = propose_rocm);
