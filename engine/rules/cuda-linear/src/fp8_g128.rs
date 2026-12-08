//! Streaming CUDA and ROCm decode matmul for `fp8_g128` weights.

use crate::{flag, match_matmul};
use tessera_device::{Backend, cuda_rule, needs, rocm_rule};
use tessera_graph::Order;
use tessera_linear::io::{weight_x_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Arg, Draft, GUESS, Kernel, Launch, Load, Ops, Shape, Source, Step, T, Tree, load_key,
};

const SRC: &str = include_str!("fp8_g128.cu");
const FLAG_X_BF16: u32 = 1 << 0;
const FLAG_Y_BF16: u32 = 1 << 1;

tessera_device::device_module!(
    cuda_text,
    cuda_source_with = Cuda("fp8_g128.kernel", SRC, &[])
);
tessera_device::device_module!(rocm_text = Rocm("rocm_fp8_g128.kernel", SRC, &[]));

tessera_registry::knob_table! {
    kernel "fp8_g128_mv" as Tune;
    warps = 4, knob 1..=8;
    rn, knob 1..=4, dynamic;
}

/// Coalesced warp-per-group `fp8_g128` decode matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.rocm { "rocm_fp8_g128" } else { "cuda_fp8_g128" },
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    guess = GUESS * 0.15,
    order = Order::PerConfig,
    needs = needs(
        if self.rocm { Backend::Rocm } else { Backend::Cuda },
        if self.rocm { 256 * 4 } else { self.warps * 264 * 4 },
        self.warps * 32,
    ),
    accepts = weight_x_accepts(input, self.flags & FLAG_X_BF16 != 0, self.form, form),
    emits = x_accepts(self.flags & FLAG_Y_BF16 != 0, form),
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

fn kernel_source(k: &Fp8G128Mv) -> Source {
    let defs = [("FG128_WARPS", k.warps), ("FG128_RN", k.rn)];
    let entry = match k.m {
        1 => "tessera_fp8_g128_r1",
        2 => "tessera_fp8_g128_r2",
        3..=4 => "tessera_fp8_g128_r4",
        5..=8 => "tessera_fp8_g128_r8",
        _ => "tessera_fp8_g128_r16",
    };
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
    let mut launch = Launch::plain(step, &[k.m, k.n, k.k], kernel_shape(k));
    launch.args.push(Arg::value(&k.flags));
    vec![launch]
}

fn kernel_load(k: &Fp8G128Mv, _: usize) -> Option<Load> {
    let x_w = if (k.flags & FLAG_X_BF16) != 0 { 2 } else { 4 };
    let y_w = if (k.flags & FLAG_Y_BF16) != 0 { 2 } else { 4 };
    let (across, threads) = (k.n.div_ceil(k.warps * k.rn), k.warps * 32);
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
        reads: vec![k.form.bytes(k.n * k.k) as f64, (k.m * k.k * x_w) as f64],
        written: (k.m * k.n * y_w) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn propose<const ROCM: bool>(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let site = match_matmul(tree, at, "fp8_g128", 128)?;
    if site.m == 0 || site.m > 16 {
        return None;
    }
    let flags = flag(site.x_bf16, FLAG_X_BF16) | flag(site.y_bf16, FLAG_Y_BF16);
    let tune = Tune::at(
        &tree.knobs,
        Target {
            rows: site.m as u64,
            chip: &tree.chip,
        },
    );
    Some(vec![Draft::new(
        Fp8G128Mv {
            rocm: ROCM,
            m: site.m,
            n: site.n,
            k: site.k,
            flags,
            warps: tune.warps(),
            rn: tune.rn(|| if ROCM { 4 } else { 1 }),
            form: site.form,
        },
        [site.x_t, site.w_t],
        site.m * site.n,
    )])
}

cuda_rule!("cuda_fp8_g128", propose::<false>);
rocm_rule!("rocm_fp8_g128", propose::<true>);
