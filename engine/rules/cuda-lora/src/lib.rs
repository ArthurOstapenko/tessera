//! CUDA projections sharing activations with low-rank adapters.

mod expand;
use tessera_cuda_linear::{
    match_matmul_with,
    mxfp8_prefill::{check_bounds, prefill_base_load},
};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::{Op, Order, PathSeg};
use tessera_linear::io::{rs_def, tile_weight, weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Compute, Draft, Home, Kernel, Launch, Load, Needs, Shape, Step, T, Term, Tree, load_key,
};

tessera_device::device_module!(
    lora_module,
    lora_source = Cuda(
        "lora.kernel",
        include_str!("kernel.cu"),
        tessera_cuda_linear::LINEAR_UTIL
    )
);

tessera_kernel_registry::knob_table! {
    kernel "cuda_lora" as Tune;
    // 0: baseline, 1: BF16, 2: MXFP8 activations.
    projection = 0, knob 0..=2;
    group = 8, knob 1..=4294967295;
    expand = 0, knob 0..=1;
}

fn path<'a>(tree: &'a Tree, weight: T) -> Option<&'a [PathSeg]> {
    let Term::Leaf(Home::Weight(w)) = tree.node(weight).term else {
        return None;
    };
    Some(&tree.g.weights[w as usize].path)
}

fn adapter<'a>(tree: &'a Tree, weight: T, field: &str) -> Option<&'a [PathSeg]> {
    match path(tree, weight)? {
        [
            base @ ..,
            PathSeg::Field(s),
            PathSeg::Index(_),
            PathSeg::Field(part),
        ] if s == "overlay" && part == field => Some(base),
        _ => None,
    }
}

fn shared(tree: &Tree, x: T, w: T) -> bool {
    let Some(base) = path(tree, w) else {
        return false;
    };
    tree.root(x)
        && tree.readers_of(x).into_iter().any(|t| {
            let n = tree.node(t);
            n.term == Term::Op(Op::Matmul)
                && n.args[0] == x
                && adapter(tree, n.args[1], "a") == Some(base)
        })
}

/// Use native block-scaled MMA on shared LoRA inputs.
pub fn packed_input(tree: &Tree, x: T, w: T, m: usize) -> bool {
    Tune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    )
    .projection()
        == 2
        && shared(tree, x, w)
}

const THREADS: usize = 256;
const SHARED: usize = 2 * 2 * 128 * 16 * 4;

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_lora_base",
    sizes = [self.m, self.n, self.k],
    work = self.m as f64 * self.n as f64 * self.k as f64,
    accepts = weight_x_accepts(input, self.x_bf16, self.form, form),
    emits = x_accepts(self.y_bf16, form),
    order = Order::PerConfig,
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, SHARED, THREADS) },
    source = lora_source("lora_base", io_defs(
        [
            ("LORA_THREADS", THREADS),
            ("LORA_GROUP", self.group),
            ("LORA_HEAD", tessera_mem::mxfp8_tile::HEAD),
        ]
            .into_iter().chain(rs_def(self.form)),
        self.x_bf16, self.y_bf16, false,
    )),
    launches = launch,
    shape = Shape::grid((self.n/128, self.m.div_ceil(128)), THREADS),
    load = traffic,
    load_key = load_key((self.m, self.n, self.k, self.form.name(), self.x_bf16, self.y_bf16, self.group)),
    unproven,
)]
struct Base {
    m: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    group: usize,
    form: &'static dyn Stored,
}

fn launch(k: &Base, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(
        step,
        &[k.m, k.n, k.k],
        k.shape().expect("a grid"),
    )]
}

fn traffic(k: &Base, _: usize) -> Option<Load> {
    let groups = k.n / 128 * k.m.div_ceil(128);
    let bytes = |elems, half| (elems * if half { 2usize } else { 4 }) as f64;
    let reads = vec![bytes(k.m * k.k, k.x_bf16), k.form.bytes(k.n * k.k) as f64];
    let mut load = prefill_base_load(
        groups,
        THREADS,
        reads,
        ((k.k / 32) as f64, bytes(k.m * k.n, k.y_bf16), 112., 4.),
    );
    load.group_bytes = SHARED as f64;
    load.trip.bf16_flops = (2 * 128 * 128 * 32 / THREADS) as f64;
    load.trip.e4m3 = 16.;
    load.trip.float = 16.;
    Some(load)
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_matmul_with(tree, at, tile_weight, 256)?;
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: s.m as u64,
            chip: &tree.chip,
        },
    );
    if tune.projection() != 1
        || tree.compute_at(at) != Compute::Bf16
        || !s.n.is_multiple_of(128)
        || s.n == 0
        || s.m == 0
        || !shared(tree, s.x_t, s.w_t)
    {
        return None;
    }
    check_bounds(s.m, s.n, s.k, 1)?;
    let kernel = Base {
        m: s.m,
        n: s.n,
        k: s.k,
        x_bf16: s.x_bf16,
        y_bf16: s.y_bf16,
        form: s.form,
        group: tune.group().min(s.n / 128),
    };
    Some(vec![Draft::new(kernel, [s.x_t, s.w_t], s.m * s.n)])
}

cuda_rule!("cuda_lora_base", propose);
