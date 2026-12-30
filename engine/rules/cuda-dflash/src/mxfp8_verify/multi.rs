//! Multi-output Blackwell direct-FMA MXFP8 verify matmul for M = 5..8.

use super::{
    MIN_M, VerifyTune, check_bounds, fma_smem_bytes, has_blocking_knobs, is_mx8_form,
    pick_fma_warps, verify_source_with,
};
use crate::kit::plan_target;
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_linear::mxfp8_siblings;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key,
};

const MAX_MULTI: usize = 4;
const ENTRIES: [[&str; 3]; 2] = [
    [
        "cuda_mxfp8_verify_m8_c2",
        "cuda_mxfp8_verify_m8_c3",
        "cuda_mxfp8_verify_m8_c4",
    ],
    [
        "cuda_mxfp8p_verify_m8_c2",
        "cuda_mxfp8p_verify_m8_c3",
        "cuda_mxfp8p_verify_m8_c4",
    ],
];

/// Sibling direct-FMA MXFP8 verify matmuls for `M = 5..8`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mxfp8_verify_multi",
    sizes = [self.m, self.total_n(), self.k],
    work = self.m * self.total_n() * self.k,
    accepts = if input == 0 {
        x_accepts(self.x_bf16, form)
    } else {
        form.name() == self.form.name()
    },
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= self.count as usize || x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, self.smem(), self.fma_warps * 32)
    },
    order = Order::PerConfig,
    source = vm_source(self),
    launches = vm_launches,
    shape = Shape::grid((self.total_n(), 1), self.fma_warps * 32),
    load = vm_load,
    load_key = load_key((
        (self.count, self.m, self.ns, self.k),
        (
            self.x_bf16,
            self.y_bf16,
            self.form.name(),
            self.fma_warps,
            self.evict,
            self.early,
        ),
    )),
    pdl,
    unproven,
)]
struct CudaMxfp8VerifyMulti {
    count: u8,
    m: usize,
    ns: [usize; MAX_MULTI],
    k: usize,
    x_bf16: bool,
    y_bf16: bool,
    form: &'static dyn Stored,
    fma_warps: usize,
    evict: Option<u32>,
    early: bool,
}

impl CudaMxfp8VerifyMulti {
    fn total_n(self) -> usize {
        self.ns[..self.count as usize].iter().sum()
    }
    fn smem(self) -> usize {
        fma_smem_bytes(self.m, self.fma_warps, self.form.name() == "mxfp8p")
    }
}

fn vm_source(k: &CudaMxfp8VerifyMulti) -> Source {
    let planar = k.form.name() == "mxfp8p";
    let mut defs = vec![
        ("MV_PLAIN", 1),
        ("MV_K512", 1),
        ("MV_FMA_M", k.m),
        ("MV_FMA_WARPS", k.fma_warps),
        ("MV_MULTI", k.count as usize),
    ];
    if k.early {
        defs.push(("MV_EARLY", 1));
    }
    if planar {
        defs.push(("MV_PLANAR", 1));
    }
    defs.extend(k.evict.map(|v| ("MV_EVICT", v as usize)));
    let entry = ENTRIES[usize::from(planar)][usize::from(k.count) - 2];
    verify_source_with(entry, io_defs(defs, k.x_bf16, k.y_bf16, false))
}

fn vm_launches(k: &CudaMxfp8VerifyMulti, step: &Step) -> Vec<Launch> {
    let c = k.count as usize;
    let mut args = vec![step.read(0)];
    args.extend((1..=MAX_MULTI).map(|i| step.read(i.min(c))));
    args.extend((0..MAX_MULTI).map(|i| step.out_at(i.min(c - 1))));
    args.push(Arg::count(k.m));
    args.extend(k.ns.into_iter().chain([k.k]).map(Arg::count));
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn vm_load(k: &CudaMxfp8VerifyMulti, _: usize) -> Option<Load> {
    let (m, total_n, kk) = (k.m, k.total_n(), k.k);
    let (x_e, y_e) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let mut reads: Vec<f64> = k.ns[..k.count as usize]
        .iter()
        .map(|&n| k.form.bytes(n * kk) as f64)
        .collect();
    reads.push((x_e * m * kk) as f64);
    let planar = k.form.name() == "mxfp8p";
    let threads = k.fma_warps * 32;
    let trips = (kk as f64 / (512.0 * k.fma_warps as f64)).max(0.25);
    let x_vl = 0.03125 * m as f64;
    let vl = 1.03125 + x_vl;
    let trip = Ops {
        float: (20 * m) as f64,
        int: 16.0,
        loads: vl,
        width: 16.0,
        fresh: 1.0,
        shared: if planar { 0.0 } else { 1.0 },
        held: if m <= 6 { 64.0 } else { 78.0 },
        e4m3: 16.0,
        ..Ops::default()
    };
    Some(Load {
        threads: total_n * threads,
        group: threads,
        trips,
        trip,
        reads,
        written: (y_e * m * total_n) as f64,
        flight: 256.0,
        group_bytes: k.smem() as f64,
    })
}

fn propose_verify_multi(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if tree.compute_at(at) != Compute::Bf16 {
        return None;
    }
    let (first, mut group, y_bf16) = mxfp8_siblings(tree, at, 16, 512, 0)?;
    if !(MIN_M..=8).contains(&first.m) || !is_mx8_form(first.form, first.k) {
        return None;
    }
    let split_32 = group.len() >= 5 && group.len() % 4 == 1;
    group.truncate(if split_32 { 3 } else { MAX_MULTI });
    let count = group.len();
    if count < 2 {
        return None;
    }
    let mut ns = [0usize; MAX_MULTI];
    let mut reads = Vec::with_capacity(1 + count);
    reads.push(Read::Node(first.x));
    for (i, &(_, wt, n)) in group.iter().enumerate() {
        ns[i] = n;
        reads.push(Read::Node(wt));
    }
    let total_n: usize = ns[..count].iter().sum();
    let tune = VerifyTune::at(&tree.knobs, plan_target(tree, first.m));
    let planar = first.form.name() == "mxfp8p";
    let fma_warps = pick_fma_warps(first.m, total_n, first.k, planar, &tune);
    if fma_warps == 0 || has_blocking_knobs(tree, first.m, total_n, first.k) {
        return None;
    }
    check_bounds(first.m, total_n, first.k, 1)?;
    let early = group.iter().all(|&(_, wt, _)| tree.weighed(wt));
    let evict = tune.evict().map(|v| v as u32).or(Some(2));
    let kernel = CudaMxfp8VerifyMulti {
        count: count as u8,
        m: first.m,
        ns,
        k: first.k,
        x_bf16: first.x_bf16,
        y_bf16,
        form: first.form,
        fma_warps,
        evict,
        early,
    };
    let mut draft = Draft::new(kernel, reads, first.m * ns[0]);
    for &(t, _, n) in &group[1..] {
        draft = draft.also(t, first.m * n);
    }
    Some(vec![draft])
}

cuda_rule!("cuda_mxfp8_verify_multi", propose_verify_multi);
