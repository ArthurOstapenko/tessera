//! Streaming CUDA and ROCm decode matmul for `fp8_g128` weights.

use crate::{match_matmul, plain_bf16};
use tessera_device::{Backend, cuda_rule, needs, rocm_rule};
use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("fp8_g128.cu");
const FLAG_X_BF16: u32 = 1 << 0;
const FLAG_Y_BF16: u32 = 1 << 1;
const LUT_SMEM: usize = 256 * 4;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("fp8_g128.kernel", SRC, &[])
);
tessera_device::device_module!(rocm_text = Rocm("rocm_fp8_g128.kernel", SRC, &[]));

tessera_lower::knob_table! {
    kernel "fp8_g128_mv" as Tune;
    warps = 4, knob 1..=8;
    rn = 4, knob 1..=4;
}

fn entry_for(m: usize) -> &'static str {
    match m {
        1 => "tessera_fp8_g128_r1",
        2 => "tessera_fp8_g128_r2",
        3..=4 => "tessera_fp8_g128_r4",
        _ => "tessera_fp8_g128_r8",
    }
}

/// Coalesced warp-per-group `fp8_g128` decode matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_fp8_g128" } else { "cuda_fp8_g128" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = kernel_needs(self),
    accepts = kernel_accepts,
    emits = kernel_emits,
    source = kernel_source(self),
    launches = kernel_launches,
    shape = kernel_shape(self),
    load = kernel_load,
    load_key = load_key((self.rocm, self.m, self.n, self.k, self.flags, self.warps, self.rn)),
)]
struct Fp8G128Mv {
    rocm: bool,
    m: usize,
    n: usize,
    k: usize,
    flags: u32,
    warps: usize,
    rn: usize,
    form: &'static dyn Stored,
}

fn kernel_needs(k: &Fp8G128Mv) -> Needs {
    let backend = if k.rocm { Backend::Rocm } else { Backend::Cuda };
    needs(backend, LUT_SMEM, k.warps * 32)
}

fn kernel_accepts(k: &Fp8G128Mv, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => plain_bf16(form) == Some((k.flags & FLAG_X_BF16) != 0),
        1 => form.name() == k.form.name(),
        _ => false,
    }
}

fn kernel_emits(k: &Fp8G128Mv, form: &dyn Stored) -> bool {
    plain_bf16(form) == Some((k.flags & FLAG_Y_BF16) != 0)
}

fn kernel_source(k: &Fp8G128Mv) -> Source {
    let defs = [("FG128_WARPS", k.warps), ("FG128_RN", k.rn)];
    let entry = entry_for(k.m);
    if k.rocm {
        Source::rocm(tessera_device::cuda_prefixed(rocm_text(), defs), entry)
    } else {
        cuda_source_with(entry, defs)
    }
}

fn kernel_shape(k: &Fp8G128Mv) -> Shape {
    Shape::Grid {
        across: k.n.div_ceil(k.warps * k.rn),
        down: 1,
        threads: k.warps * 32,
    }
}

fn kernel_launches(k: &Fp8G128Mv, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.out(),
            Arg::count(k.m),
            Arg::count(k.n),
            Arg::count(k.k),
            Arg::value(&k.flags),
        ],
        shape: kernel_shape(k),
    }]
}

fn kernel_load(k: &Fp8G128Mv, _: usize) -> Option<Load> {
    let x_w = if (k.flags & FLAG_X_BF16) != 0 { 2 } else { 4 };
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let w_bytes = k.form.bytes(k.n * k.k) as f64;
    let x_bytes = (k.m * k.k * x_w) as f64;
    let y_bytes = (k.m * k.n * y_w) as f64;
    let across = k.n.div_ceil(k.warps * k.rn);
    let threads = k.warps * 32;
    Some(Load {
        threads: across * threads,
        group: threads,
        trips: (k.k / 128) as f64,
        trip: Ops {
            float: (k.m * k.rn * 4) as f64,
            int: (k.rn * 2) as f64,
            loads: 1.0,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        reads: vec![w_bytes, x_bytes],
        written: y_bytes,
        flight: 512.0,
        ..Load::default()
    })
}

fn propose(tree: &Tree, at: T, rocm: bool) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "fp8_g128", 128)?;
    if site.m == 0 || site.m > 8 {
        return None;
    }
    let mut flags = 0u32;
    if site.x_bf16 {
        flags |= FLAG_X_BF16;
    }
    if site.y_bf16 {
        flags |= FLAG_Y_BF16;
    }
    let target = Target {
        rows: site.m as u64,
        chip: &tree.chip,
    };
    let tune = Tune::at(&tree.knobs, target);
    let kernel = Fp8G128Mv {
        rocm,
        m: site.m,
        n: site.n,
        k: site.k,
        flags,
        warps: tune.warps(),
        rn: tune.rn(),
        form: site.form,
    };
    Some(vec![Draft::new(
        kernel,
        [site.x_t, site.w_t],
        site.m * site.n,
    )])
}

fn propose_cuda(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, false)
}

fn propose_rocm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, true)
}

cuda_rule!("cuda_fp8_g128", propose_cuda);
rocm_rule!("rocm_fp8_g128", propose_rocm);
