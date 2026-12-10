//! Pipelined CUDA BF16/F16 Tensor-Core convolution over gathered neighbours.

use tessera_device::epilogue::{self, EPI_ROW_SCALE_ADD, has_bias2, has_other};
use tessera_graph::Order;
use tessera_linear::io::{THREADS, cuda_needs, epi_accepts, push_epi_reads, x_accepts};
use tessera_linear::{MmDims, check_mm_base_rows, match_cuda_scaled_site};
use tessera_lower::form::{F16_FORM, Load as Stored};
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

const SMEM: usize = 48 * 1024;
const MAX_MN: usize = (u32::MAX as usize) - 128;
const MAX_K: usize = (u32::MAX as usize) - 32;
const NEAR_BF16: &str = include_str!("near.cu");

tessera_device::device_module!(
    near_bf16_src,
    near_bf16_with = Cuda("near_bf16.kernel", NEAR_BF16, &[])
);

/// 3-stage pipelined half Tensor-Core near conv, 128x128 per block.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.flags[3] { "fast_mm_f16_near" } else { "fast_mm_bf16_near" },
    sizes = [self.dims[0], self.dims[1], self.dims[2]],
    work = self.dims[0] * self.dims[1] * self.dims[2],
    accepts = near_accepts,
    emits = x_accepts(self.flags[0], form),
    needs = Needs {
        fp16_tile: self.flags[3],
        bf16_tile: true,
        ..cuda_needs(SMEM)
    },
    order = Order::PerConfig,
    source = near_source(self),
    launches = near_launches,
    shape = near_grid(self.dims),
    load = near_load,
    load_key = tessera_lower::load_key((self.dims, self.pre_pixels, self.mode, self.flags, self.cfg)),
    unproven,
)]
struct FastMmNear {
    dims: [usize; 7],
    pre_pixels: usize,
    mode: u32,
    flags: [bool; 4],
    cfg: [usize; 2],
}

fn near_accepts(k: &FastMmNear, input: usize, form: &dyn Stored) -> bool {
    let (x_want, w_want) = if k.flags[3] {
        ("f32", F16_FORM.name())
    } else {
        ("bf16", "bf16")
    };
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    match input {
        0 => form.name() == x_want,
        1 => form.name() == w_want,
        2 => !form.narrow(),
        3 if k.pre_pixels > 0 => form.name() == x_want,
        _ => epi_accepts(k.mode, input, epi_base, k.flags[1], form),
    }
}

fn near_source(k: &FastMmNear) -> tessera_lower::Source {
    let mut defs = vec![
        ("MM_NEAR_BLK", k.cfg[0]),
        ("MM_NEAR_SWIZZLE", k.cfg[1]),
        ("MM_NEAR_STORE_CS", usize::from(k.flags[2])),
        (if k.flags[3] { "W_F16" } else { "X_BF16" }, 1),
    ];
    let opt = [
        (k.pre_pixels > 0, "HAS_PRE"),
        (k.flags[0], "Y_BF16"),
        (k.flags[1], "O_BF16"),
    ];
    defs.extend(opt.into_iter().filter(|(on, _)| *on).map(|(_, s)| (s, 1)));
    near_bf16_with("tessera_mm_bf128x128_near", defs)
}

fn near_load(k: &FastMmNear, _: usize) -> Option<Load> {
    let [m, n, kk, pixels, in_pixels, cin, taps] = k.dims;
    let x_elem = if k.flags[3] { 4 } else { 2 };
    let mut reads = vec![
        (2 * n * kk) as f64,
        (x_elem * (m / pixels) * (in_pixels - k.pre_pixels) * cin) as f64,
        (4 * pixels * taps) as f64,
    ];
    if k.pre_pixels > 0 {
        reads.push((x_elem * (m / pixels) * k.pre_pixels * cin) as f64);
    }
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
    let epi_base = 3 + usize::from(k.pre_pixels > 0);
    let pick = |ok, i| step.read(if ok { i } else { 0 });
    let mut args = vec![step.read(0), step.read(1), step.read(2)];
    if k.pre_pixels > 0 {
        args.push(step.read(3));
    }
    args.extend([
        pick(has_other(k.mode), epi_base),
        pick(has_bias2(k.mode), epi_base + 1),
        step.out(),
    ]);
    args.extend(k.dims.map(Arg::count));
    if k.pre_pixels > 0 {
        args.push(Arg::count(k.pre_pixels));
    }
    args.push(Arg::value(&k.mode));
    vec![Launch {
        args,
        shape: near_grid(k.dims),
    }]
}

/// Row tiles across, column tiles down.
fn near_grid(dims: [usize; 7]) -> Shape {
    Shape::grid((dims[0].div_ceil(128), dims[1].div_ceil(128)), THREADS)
}

struct NearSite {
    nodes: [T; 3],
    pre: Option<(T, usize)>,
    dims: [usize; 7],
    w_f16: bool,
}

impl MmDims for NearSite {
    fn dims(&self) -> (usize, usize) {
        (self.dims[0], self.dims[1])
    }
}

fn near_site(tree: &Tree, mat: T) -> Option<NearSite> {
    let base = check_mm_base_rows(tree, mat, true, false, 1)?.ok()?;
    let (x, w, m, n, k) = (base.x, base.w, base.m, base.n, base.k);
    let w_f16 = match base.form.name() {
        "bf16" => false,
        "f16" => true,
        _ => return None,
    };
    if (!w_f16 && m < 2)
        || !n.is_multiple_of(16)
        || m > MAX_MN
        || n > MAX_MN
        || m.div_ceil(128) * n.div_ceil(128) > u32::MAX as usize
        || k > MAX_K
    {
        return None;
    }
    let near: Near = tree.site(x)?;
    let x_want = if w_f16 { "f32" } else { "bf16" };
    let ids = near.pixels * near.taps;
    let ok_dims = [near.pixels, near.in_pixels, near.cin, near.taps, ids]
        .into_iter()
        .all(|v| v > 0 && u32::try_from(v).is_ok());
    if !ok_dims
        || !near.cin.is_multiple_of(32)
        || k != near.taps * near.cin
        || tree.node(near.src).form.name() != x_want
        || m.checked_mul(n).is_none()
    {
        return None;
    }
    let target = Target {
        rows: m as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    if m < tune.min_m() || n < tune.min_n() {
        return None;
    }
    let (src, pre) = match near.peel_concat(tree) {
        Some((p, body, pp)) if u32::try_from(pp).is_ok() => (body, Some((p, pp))),
        _ => (near.src, None),
    };
    Some(NearSite {
        nodes: [src, w, near.ids],
        pre,
        dims: [m, n, k, near.pixels, near.in_pixels, near.cin, near.taps],
        w_f16,
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_cuda_scaled_site(tree, at, near_site)?;
    if epilogue::code(epi.mode) == EPI_ROW_SCALE_ADD {
        return None;
    }
    let target = Target {
        rows: site.dims[0] as u64,
        chip: &tree.chip,
    };
    let tune = NearTune::at(&tree.knobs, target);
    let pre_pixels = site.pre.map_or(0, |(_, pp)| pp);
    let mm = FastMmNear {
        dims: site.dims,
        pre_pixels,
        mode: epi.mode,
        flags: [epi.y_bf16, epi.o_bf16, tune.store_cs() != 0, site.w_f16],
        cfg: [tune.min_blocks(), tune.swizzle()],
    };
    let reads = site
        .nodes
        .into_iter()
        .chain(site.pre.map(|(p, _)| p))
        .chain(epi.other)
        .chain(epi.bias2);
    Some(vec![Draft::new(mm, reads, site.dims[0] * site.dims[1])])
}

tessera_device::cuda_rule!("fast_mm_near", propose);
