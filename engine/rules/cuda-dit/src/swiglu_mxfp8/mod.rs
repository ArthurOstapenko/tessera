//! Fused SwiGLU activation into Blackwell MXFP8 prefill matmul.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Act, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Term, Tree,
    load_key,
};

const SRC: &str = include_str!("kernel.cu");

tessera_device::device_module!(
    swiglu_mx_source,
    swiglu_mx_source_with = Cuda("swiglu_mxfp8.kernel", SRC)
);

fn is_bf16(form: &dyn Stored) -> Option<bool> {
    match form.name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

fn prep_grid(m: usize, k: usize) -> (usize, usize) {
    (k.div_ceil(128), m.div_ceil(128) * 4)
}

/// Streaming SwiGLU activation and MXFP8 TMA quantizer.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_swiglu_mxfp8_prep",
    sizes = [self.m, self.k],
    work = (self.m as f64) * (self.k as f64),
    accepts = prep_accepts(self, input, form),
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 128, 256)
    },
    order = Order::PerConfig,
    source = prep_source(self),
    launches = prep_launches,
    shape = Shape::grid(prep_grid(self.m, self.k), 256),
    load = prep_load,
    load_key = load_key((self.m, self.k, self.g_bf16, self.u_bf16, self.evict, self.min_blocks)),
    shared,
    unproven,
    pdl,
)]
struct CudaSwigluMxfp8Prep {
    m: usize,
    k: usize,
    g_bf16: bool,
    u_bf16: bool,
    evict: Option<u32>,
    min_blocks: Option<u32>,
}

fn prep_accepts(p: &CudaSwigluMxfp8Prep, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.g_bf16, form),
        1 => x_accepts(p.u_bf16, form),
        _ => false,
    }
}

fn prep_source(p: &CudaSwigluMxfp8Prep) -> Source {
    let mut defs = Vec::new();
    if p.g_bf16 {
        defs.push(("SW_G_BF16", 1));
    }
    if p.u_bf16 {
        defs.push(("SW_U_BF16", 1));
    }
    if let Some(v) = p.evict {
        defs.push(("SW_EVICT", v as usize));
    }
    if let Some(v) = p.min_blocks {
        defs.push(("SW_PREP_MIN_BLK", v as usize));
    }
    if pf::is_k32(p.k) {
        defs.push(("SW_K32", 1));
    }
    swiglu_mx_source_with("cuda_swiglu_mxfp8_prep", defs)
}

fn prep_launches(p: &CudaSwigluMxfp8Prep, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
    ];
    vec![Launch {
        args,
        shape: p.shape().expect("a grid"),
    }]
}

fn prep_load(p: &CudaSwigluMxfp8Prep, _: usize) -> Option<Load> {
    let (gx, gy) = prep_grid(p.m, p.k);
    let g_e = if p.g_bf16 { 2 } else { 4 };
    let u_e = if p.u_bf16 { 2 } else { 4 };
    let mut load = Load {
        threads: gx * gy * 256,
        group: 256,
        trips: 1.0,
        reads: vec![(g_e * p.m * p.k) as f64, (u_e * p.m * p.k) as f64],
        written: 0.0,
        flight: 512.0,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

struct SwigluSite {
    mat: T,
    b: MatmulBase,
    gate: T,
    up: T,
    g_bf16: bool,
    u_bf16: bool,
}

impl MmDims for SwigluSite {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

fn match_swiglu_input(tree: &Tree, x: T, len: usize) -> Option<(T, T, bool, bool)> {
    if tree.root(x) {
        return None;
    }
    let node = tree.node(x);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = node.args.as_slice() else {
        return None;
    };
    for &(cand, other) in &[(*a, *b), (*b, *a)] {
        if !tree.root(cand)
            && tree.node(cand).term == Term::Stage(Stage::Act(Act::Silu))
            && let [gate] = tree.node(cand).args.as_slice()
            && tree.elements(*gate) == len
            && tree.elements(other) == len
        {
            let g_bf16 = is_bf16(tree.node(*gate).form)?;
            let u_bf16 = is_bf16(tree.node(other).form)?;
            return Some((*gate, other, g_bf16, u_bf16));
        }
    }
    None
}

fn pick_site(tree: &Tree, mat: T) -> Option<SwigluSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if b.x_mx8 || b.form.name() != "mxfp8" {
        return None;
    }
    let (gate, up, g_bf16, u_bf16) = match_swiglu_input(tree, b.x, b.m * b.k)?;
    Some(SwigluSite {
        mat,
        b,
        gate,
        up,
        g_bf16,
        u_bf16,
    })
}

fn propose(tree: &Tree, at: T, big: bool) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let (site, epi) = match_mm_site(tree, at, pick_site)?;
    let b = &site.b;
    if b.n < if big { 256 } else { 16 } || !pf::epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let knobs = pf::prefill_knobs(tree, b.m);
    let min_rows = if big { 256 } else { knobs.min_rows_128 };
    let prep = Draft::new(
        CudaSwigluMxfp8Prep {
            m: b.m,
            k: b.k,
            g_bf16: site.g_bf16,
            u_bf16: site.u_bf16,
            evict: knobs.evict,
            min_blocks: knobs.prep_blk.min_blocks,
        },
        [Read::Node(site.gate), Read::Node(site.up)],
        pf::pre_len(b.m, b.k),
    );
    let w = pf::MmWeight {
        read: Read::Node(b.w),
        f32: false,
        form: b.form,
    };
    pf::staged_mm(vec![prep], b, &epi, (big, min_rows), &knobs, w)
}

fn propose_128(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, false)
}

fn propose_256(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, true)
}

opt_in!("cuda_swiglu_mxfp8");

cuda_rule!("cuda_swiglu_mxfp8_128", propose_128);
cuda_rule!("cuda_swiglu_mxfp8_256", propose_256);
