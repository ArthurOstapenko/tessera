//! Pipelined CUDA BF16 Tensor-Core 3x3 convolution over gathered neighbours.

use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD, has_bias2, has_other};
use tessera_graph::Order;
use tessera_linear::io::{THREADS, cuda_needs, epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_cuda_scaled_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::sites::Near;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Shape, Step, T, Tree};

tessera_registry::knob_table! {
    kernel "fast_mm_bf16_near" as NearTune;
    min_blocks = 2, knob 1..=8;
    swizzle = 8, knob 1..=64;
    store_cs = 1, knob 0..=1;
    min_n = 64, knob 16..=512;
    min_m = 1, knob 1..=4096;
}

const TAPS: usize = 9;
const SMEM: usize = 48 * 1024;
const MAX_MN: usize = (u32::MAX as usize) - 128;
const MAX_K: usize = (u32::MAX as usize) - 32;
const NEAR_BF16: &str = include_str!("near.cu");

tessera_device::device_module!(
    near_bf16_src,
    near_bf16_with = Cuda("near_bf16.kernel", NEAR_BF16, &[])
);

/// 3-stage pipelined BF16 Tensor-Core 3x3 conv, 128x128 per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "fast_mm_bf16_near",
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = near_accepts,
    emits = x_accepts(self.flags[0], form),
    needs = Needs { bf16_tile: true, ..cuda_needs(SMEM) },
    order = Order::PerConfig,
    source = near_source(self),
    launches = near_launches,
    shape = Shape::grid((self.dims[1].div_ceil(128), self.dims[0].div_ceil(128)), THREADS),
    load = near_load,
    load_key = tessera_lower::load_key((self.dims, self.mode, self.flags, self.cfg)),
    unproven,
)]
struct FastMmNear {
    dims: [usize; 5],
    mode: u32,
    flags: [bool; 3],
    cfg: [usize; 2],
}

fn near_accepts(k: &FastMmNear, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 1 => form.name() == "bf16",
        2 => !form.narrow(),
        _ => epi_accepts(k.mode, input, 3, k.flags[1], form),
    }
}

fn near_source(k: &FastMmNear) -> tessera_lower::Source {
    let mut defs = vec![
        ("X_BF16", 1usize),
        ("MM_NEAR_BLK", k.cfg[0]),
        ("MM_NEAR_SWIZZLE", k.cfg[1]),
        ("MM_NEAR_STORE_CS", usize::from(k.flags[2])),
    ];
    if k.flags[0] {
        defs.push(("Y_BF16", 1));
    }
    if k.flags[1] {
        defs.push(("O_BF16", 1));
    }
    near_bf16_with("tessera_mm_bf128x128_near", defs)
}

fn near_load(k: &FastMmNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, cin] = k.dims;
    let mut reads = vec![
        (2 * n * kk) as f64,
        (2 * m * cin) as f64,
        (4 * pixels * TAPS) as f64,
    ];
    push_epi_reads(&mut reads, k.mode, k.flags[1], m, n);
    let mut load = Load {
        threads: n.div_ceil(128) * m.div_ceil(128) * THREADS,
        group: THREADS,
        trips: kk as f64 / 32.0,
        reads,
        written: (if k.flags[0] { 2 } else { 4 } * m * n) as f64,
        flight: 1024.0,
        ..Load::default()
    };
    let t = &mut load.trip;
    (t.fresh, t.bf16_flops, t.loads, t.width) = (1.0, 4096.0, 4.0, 16.0);
    Some(load)
}

fn near_launches(k: &FastMmNear, step: &Step) -> Vec<Launch> {
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        pick(has_other(k.mode), 3),
        pick(has_bias2(k.mode), 4),
        step.out(),
    ];
    args.extend(k.dims.map(Arg::count));
    args.push(Arg::value(&k.mode));
    let shape = Shape::grid((k.dims[1].div_ceil(128), k.dims[0].div_ceil(128)), THREADS);
    vec![Launch { args, shape }]
}

struct NearSite {
    nodes: [T; 3],
    dims: [usize; 5],
}

impl MmDims for NearSite {
    fn dims(&self) -> (usize, usize) {
        (self.dims[0], self.dims[1])
    }
}

fn near_site(tree: &Tree, mat: T) -> Option<NearSite> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if form.name() != "bf16" || !n.is_multiple_of(16) || m > MAX_MN || n > MAX_MN || k > MAX_K {
        return None;
    }
    let near: Near = tree.site(x)?;
    if near.taps != TAPS
        || near.pixels == 0
        || near.cin == 0
        || !near.cin.is_multiple_of(32)
        || k != TAPS * near.cin
        || tree.node(near.src).form.name() != "bf16"
        || m.checked_mul(n).is_none()
        || u32::try_from(near.pixels).is_err()
        || u32::try_from(near.cin).is_err()
    {
        return None;
    }
    let tune = NearTune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    if m < tune.min_m() || n < tune.min_n() {
        return None;
    }
    Some(NearSite {
        nodes: [near.src, w, near.ids],
        dims: [m, n, k, near.pixels, near.cin],
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_scaled_site(tree, at, near_site)?;
    if epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return None;
    }
    let tune = NearTune::at(
        &tree.knobs,
        Target {
            rows: site.dims[0] as u64,
            chip: &tree.chip,
        },
    );
    let mm = FastMmNear {
        dims: site.dims,
        mode: epi.mode,
        flags: [epi.y_bf16, epi.o_bf16, tune.store_cs() != 0],
        cfg: [tune.min_blocks(), tune.swizzle()],
    };
    let reads = site.nodes.into_iter().chain(epi.other).chain(epi.bias2);
    Some(vec![Draft::new(mm, reads, site.dims[0] * site.dims[1])])
}

tessera_device::cuda_rule!("fast_mm_near", propose);
