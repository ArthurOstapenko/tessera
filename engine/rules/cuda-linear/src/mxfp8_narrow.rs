//! Warp-split-K narrow CUDA decode GEMV for `mxfp8` weights.

use crate::{match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("mxfp8_narrow.cu");
const ENTRY: &str = "tessera_mxfp8_narrow";
const MAX_N: usize = 512;
const MIN_K: usize = 2048;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("mxfp8_narrow.kernel", SRC, &[])
);

tessera_lower::knob_table! {
    kernel "mxfp8_narrow" as Tune;
    warps = 8, knob 1..=8;
    min_blocks = 2, knob 1..=8;
    load_hint = 0, knob 0..=2;
    unroll = 8, knob 1..=8;
}

/// Block-per-row warp-split-K `mxfp8` decode GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_gemv_mxfp8_narrow",
    sizes = [1, self.n, self.k],
    work = self.n * self.k,
    guess = GUESS * 0.1,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((
        self.n, self.k, self.x_bf16, self.y_bf16,
        self.warps, self.min_blocks, self.load_hint, self.unroll,
    )),
)]
struct Mxfp8Narrow {
    n: usize,
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    warps: usize,
    min_blocks: usize,
    load_hint: usize,
    unroll: usize,
    form: &'static dyn Stored,
}

fn kernel_needs(k: &Mxfp8Narrow) -> Needs {
    let smem = k.warps * 268 * 4 + k.warps * 4;
    needs(Backend::Cuda, smem, k.warps * 32)
}

fn kernel_accepts(k: &Mxfp8Narrow, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some(k.x_bf16),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &Mxfp8Narrow, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some(k.y_bf16)
}

fn kernel_source(k: &Mxfp8Narrow) -> Source {
    let mut defs = vec![
        ("MN_WARPS", k.warps),
        ("MN_BLK", k.min_blocks),
        ("MN_LOAD", k.load_hint),
        ("MN_UNROLL", k.unroll),
    ];
    if k.x_bf16 {
        defs.push(("X_BF16", 1));
    }
    if k.y_bf16 {
        defs.push(("Y_BF16", 1));
    }
    cuda_source_with(ENTRY, defs)
}

fn kernel_shape(k: &Mxfp8Narrow) -> Shape {
    Shape::Grid {
        across: k.n,
        down: 1,
        threads: k.warps * 32,
    }
}

fn kernel_launches(k: &Mxfp8Narrow, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.n),
            Arg::count(k.k),
        ],
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Mxfp8Narrow, _: usize) -> Option<Load> {
    let x_w = if k.x_bf16 { 2 } else { 4 };
    let y_w = if k.y_bf16 { 2 } else { 4 };
    let threads = k.warps * 32;
    let trips = (k.k as f64 / (k.warps * 1024) as f64).max(1.0);
    Some(Load {
        threads: k.n * threads,
        group: threads,
        trips,
        trip: Ops {
            float: 40.0,
            int: 48.0,
            loads: 3.0,
            width: 48.0,
            fresh: 1.0,
            shared: 2.0,
            e4m3: 32.0,
            ..Ops::default()
        },
        reads: vec![k.form.bytes(k.n * k.k) as f64, (k.k * x_w) as f64],
        written: (k.n * y_w) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "mxfp8", 1024)?;
    if site.m != 1 || site.n == 0 || site.n > MAX_N || site.k < MIN_K {
        return None;
    }
    let target = Target {
        rows: 1,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let chunks = site.k / 1024;
    let kernel = Mxfp8Narrow {
        n: site.n,
        k: site.k,
        x_bf16: site.x_bf16,
        y_bf16: site.y_bf16,
        warps: tune.warps().min(chunks).max(1),
        min_blocks: tune.min_blocks(),
        load_hint: tune.load_hint(),
        unroll: tune.unroll(),
        form: site.form,
    };
    Some(vec![Draft::new(kernel, [site.x_t, site.w_t], site.n)])
}

cuda_rule!("cuda_gemv_mxfp8_narrow", propose);
