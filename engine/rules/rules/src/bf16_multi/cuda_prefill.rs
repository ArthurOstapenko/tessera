//! Fused CUDA BF16 Tensor-Core SwiGLU and multi-output prefill GEMMs.

use super::site::{
    MAX_OUTS, MultiGroup, bf16_accepts, checked_group_n, find_group_for, match_swiglu_site,
    multi_draft, plain_bf16,
};
use tessera_device::{Backend, cuda_rule, needs, sm_arch};
use tessera_graph::Order;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, GUESS, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T,
    Tree, load_key,
};

const SRC: &str = include_str!("cuda_prefill.cu");
const BK: usize = 32;
const MAX_K: usize = (u32::MAX as usize) - 8192;
const MAX_N: usize = (u32::MAX as usize) - 131_072;

tessera_device::device_module!(
    cuda_pf_text,
    cuda_pf_source_with = Cuda("bf16_multi_cuda_pf.kernel", SRC, super::ACT_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_bf16_swiglu_pf" as SwigluPfTune;
    min_m = 1024, knob 17..=4096;
    min_m = 384, chip "sm_89";
    min_m = 65, chip "sm_120";
    min_m = 65, chip "sm_121";
    bm128_min_ctas = 192, knob 1..=8192;
    bm128_min_ctas = 96, chip "sm_121";
    min_blocks, knob 1..=4, unset;
}

tessera_lower::knob_table! {
    kernel "cuda_bf16_multi_pf" as MultiPfCudaTune;
    min_m = 1024, knob 17..=4096;
    min_m = 65, chip "sm_121";
    max_total_n = 512, knob 0..=65536;
    max_total_n = 4096, chip "sm_89";
    max_total_n = 4096, chip "sm_120";
    bm32_max_n = 64, knob 0..=4096;
    bn128_min_n = 192, knob 64..=4096;
    bn128_min_ctas = 192, knob 1..=8192;
    bn128_min_ctas = 128, chip "sm_89";
    bn128_min_ctas = 96, chip "sm_121";
    min_blocks, knob 1..=4, unset;
}

fn pf_source(entry: &'static str, mb: Option<usize>) -> Source {
    cuda_pf_source_with(entry, mb.map(|b| ("BMPF_BLK", b)))
}

fn has_bf16_tc(tree: &Tree) -> bool {
    sm_arch(&tree.chip).is_some_and(|v| v >= 80)
}

fn pf_load(
    tile: (usize, usize, usize, usize),
    k: usize,
    reads: Vec<f64>,
    written: f64,
    (groups, loads, flops_mul): (usize, f64, usize),
) -> Option<Load> {
    let (bm, bn, threads, _) = tile;
    Some(Load {
        threads: groups * threads,
        group: threads,
        trips: k.div_ceil(BK).max(1) as f64,
        reads,
        written,
        flight: 1024.0,
        trip: Ops {
            bf16_flops: (bm * bn * BK * 2 * flops_mul / threads) as f64,
            loads,
            width: 16.0,
            fresh: 1.0,
            ..Ops::default()
        },
        ..Load::default()
    })
}

/// Fused CUDA BF16 Tensor-Core SwiGLU prefill (`silu(x @ wg) * (x @ wu)`).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_bf16_swiglu_pf",
    sizes = [self.rows, self.n, self.k],
    work = self.rows.saturating_mul(self.n).saturating_mul(self.k).saturating_mul(2),
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, self.smem(), 256) },
    accepts = bf16_accepts(self.x_bf16, 2, input, form),
    emits = plain_bf16(form) == Some((self.y_mask & 1) != 0),
    source = pf_source(self.entry(), self.min_blocks),
    launches = swpf_launches,
    shape = Shape::grid((self.n.div_ceil(64), self.rows.div_ceil(self.bm())), 256),
    load = swpf_load,
    load_key = load_key((self.rows, self.n, self.k, self.x_bf16, self.y_mask, self.bm128, self.min_blocks)),
)]
struct CudaSwigluPf {
    rows: usize,
    n: usize,
    k: usize,
    x_bf16: bool,
    y_mask: u32,
    bm128: bool,
    min_blocks: Option<usize>,
}

impl CudaSwigluPf {
    fn bm(self) -> usize {
        if self.bm128 { 128 } else { 64 }
    }
    fn smem(self) -> usize {
        3 * (128 + self.bm()) * BK * 2
    }
    fn entry(self) -> &'static str {
        match (self.bm128, self.x_bf16) {
            (true, true) => "cuda_swpf_128x64_bf16",
            (true, false) => "cuda_swpf_128x64_f32",
            (false, true) => "cuda_swpf_64x64_bf16",
            (false, false) => "cuda_swpf_64x64_f32",
        }
    }
}

fn swpf_launches(k: &CudaSwigluPf, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.rows),
        Arg::count(k.n),
        Arg::count(k.k),
        Arg::count(k.y_mask as usize),
    ];
    let shape = Shape::grid((k.n.div_ceil(64), k.rows.div_ceil(k.bm())), 256);
    vec![Launch { args, shape }]
}

fn swpf_load(k: &CudaSwigluPf, _: usize) -> Option<Load> {
    let bm = k.bm();
    let (xe, ye) = (
        if k.x_bf16 { 2 } else { 4 },
        if (k.y_mask & 1) != 0 { 2 } else { 4 },
    );
    let wb = (2 * k.n * k.k) as f64;
    let groups = k.n.div_ceil(64) * k.rows.div_ceil(bm);
    pf_load(
        (bm, 64, 256, BK),
        k.k,
        vec![(xe * k.rows * k.k) as f64, wb, wb],
        (ye * k.rows * k.n) as f64,
        (groups, if k.bm128 { 4.0 } else { 3.0 }, 2),
    )
}

fn propose_cuda_swiglu_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !has_bf16_tc(tree) {
        return None;
    }
    let s = match_swiglu_site(tree, at, MAX_N, MAX_K)?;
    if !s.x_bf16 && tree.compute_at(s.g_mat) != Compute::Bf16 {
        return None;
    }
    let tune = SwigluPfTune::at(&tree.knobs, crate::plan_target(tree, s.rows));
    if s.rows < tune.min_m() || s.k < 16 {
        return None;
    }
    let bm128 = s.rows >= 256 && s.rows.div_ceil(128) * s.n.div_ceil(64) >= tune.bm128_min_ctas();
    let kernel = CudaSwigluPf {
        rows: s.rows,
        n: s.n,
        k: s.k,
        x_bf16: s.x_bf16,
        y_mask: s.y_mask,
        bm128,
        min_blocks: tune.min_blocks(),
    };
    let reads = vec![Read::Node(s.x), Read::Node(s.wg), Read::Node(s.wu)];
    Some(vec![Draft::new(kernel, reads, s.rows * s.n)])
}

/// Fused sibling CUDA BF16 prefill GEMMs packed contiguously across columns.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_bf16_multi_pf",
    sizes = [self.rows, self.g.total_n(), self.k],
    work = self.rows.saturating_mul(self.g.total_n()).saturating_mul(self.k),
    guess = GUESS * 0.12,
    order = Order::PerConfig,
    needs = Needs { bf16_tile: true, ..needs(Backend::Cuda, self.smem(), self.dims().2) },
    accepts = bf16_accepts(self.x_bf16, self.g.count(), input, form),
    emits = plain_bf16(form) == Some(self.g.y_bf16(0)),
    emits_at = cmpf_emits_at,
    source = pf_source(self.entry(), self.min_blocks),
    launches = cmpf_launches,
    shape = self.grid_shape(),
    load = cmpf_load,
    load_key = load_key((
        (self.rows, self.g.count, self.g.ns, self.k, self.x_bf16, self.g.y_mask),
        (self.g.modes, self.tile, self.min_blocks),
    )),
)]
struct CudaMultiPf {
    rows: usize,
    g: MultiGroup,
    k: usize,
    x_bf16: bool,
    tile: u8,
    min_blocks: Option<usize>,
}

impl CudaMultiPf {
    fn dims(self) -> (usize, usize, usize) {
        match self.tile {
            0 => (32, 64, 128),
            2 => (64, 128, 256),
            _ => (64, 64, 256),
        }
    }
    fn smem(self) -> usize {
        let (bm, bn, _) = self.dims();
        3 * (bm + bn) * BK * 2
    }
    fn grid_shape(self) -> Shape {
        let (bm, bn, th) = self.dims();
        Shape::grid((self.g.total_n().div_ceil(bn), self.rows.div_ceil(bm)), th)
    }
    fn entry(self) -> &'static str {
        match (self.tile, self.x_bf16) {
            (0, true) => "cuda_cmpf_32x64_bf16",
            (0, false) => "cuda_cmpf_32x64_f32",
            (2, true) => "cuda_cmpf_64x128_bf16",
            (2, false) => "cuda_cmpf_64x128_f32",
            (_, true) => "cuda_cmpf_64x64_bf16",
            (_, false) => "cuda_cmpf_64x64_f32",
        }
    }
}

fn cmpf_emits_at(k: &CudaMultiPf, output: usize, form: &dyn Stored) -> bool {
    k.g.emits_at(output, form)
}

fn cmpf_launches(k: &CudaMultiPf, step: &Step) -> Vec<Launch> {
    let c = k.g.count();
    let mut ord: [usize; MAX_OUTS] = std::array::from_fn(|i| i);
    ord[..c].sort_by_key(|&i| !k.g.ns[i].is_multiple_of(4));
    let mut ym = 0u32;
    let mut args = Vec::with_capacity(4 + 6 * MAX_OUTS);
    args.push(step.read(0));
    args.extend((0..MAX_OUTS).map(|j| step.read(1 + ord[j.min(c - 1)])));
    args.extend((0..MAX_OUTS).map(|j| step.out_at(ord[j.min(c - 1)])));
    args.extend((0..MAX_OUTS).map(|j| Arg::count(if j < c { k.g.ns[ord[j]] } else { 0 })));
    args.extend([Arg::count(k.rows), Arg::count(k.k)]);
    for (j, &s) in ord.iter().enumerate() {
        ym |= u32::from(j < c && k.g.y_bf16(s)) << j;
        args.extend([
            Arg::count(k.g.modes[s] as usize),
            Arg::value(&k.g.a[s]),
            Arg::value(&k.g.b[s]),
        ]);
    }
    args.push(Arg::count(ym as usize));
    vec![Launch {
        args,
        shape: k.grid_shape(),
    }]
}

fn cmpf_load(k: &CudaMultiPf, _: usize) -> Option<Load> {
    let (bm, bn, th) = k.dims();
    let mut reads = Vec::with_capacity(1 + k.g.count());
    reads.push(((if k.x_bf16 { 2 } else { 4 }) * k.rows * k.k) as f64);
    reads.extend((0..k.g.count()).map(|i| (2 * k.g.ns[i] * k.k) as f64));
    let groups = k.g.total_n().div_ceil(bn) * k.rows.div_ceil(bm);
    pf_load(
        (bm, bn, th, BK),
        k.k,
        reads,
        k.g.written(k.rows) as f64,
        (groups, if k.tile == 1 { 2.0 } else { 3.0 }, 1),
    )
}

fn propose_cuda_multi_pf(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !has_bf16_tc(tree) {
        return None;
    }
    let group = find_group_for(tree, at, BF16_FORM.name(), 8, usize::MAX, false)?;
    let (rows, k, x_bf16) = (group[0].rows, group[0].k, group[0].x_bf16);
    if group.len() < 2 || (!x_bf16 && tree.compute_at(group[0].mat) != Compute::Bf16) {
        return None;
    }
    let tune = MultiPfCudaTune::at(&tree.knobs, crate::plan_target(tree, rows));
    if rows < tune.min_m() || k < 16 {
        return None;
    }
    let total_n = checked_group_n(&group, k, tune.max_total_n().min(MAX_N), MAX_K)?;
    let bn128_ok = total_n >= tune.bn128_min_n()
        && rows >= 128
        && (total_n.is_multiple_of(128) || (total_n & 127) > 64)
        && total_n.div_ceil(128) * rows.div_ceil(64) >= tune.bn128_min_ctas();
    let tile = if total_n <= tune.bm32_max_n() {
        0
    } else if bn128_ok {
        2
    } else {
        1
    };
    let (g, reads) = MultiGroup::from_sites(&group);
    let kernel = CudaMultiPf {
        rows,
        g: g.with_epi_round(&group),
        k,
        x_bf16,
        tile,
        min_blocks: tune.min_blocks(),
    };
    Some(vec![multi_draft(kernel, reads, &group)])
}

cuda_rule!("cuda_bf16_swiglu_pf", propose_cuda_swiglu_pf);
cuda_rule!("cuda_bf16_multi_pf", propose_cuda_multi_pf);
