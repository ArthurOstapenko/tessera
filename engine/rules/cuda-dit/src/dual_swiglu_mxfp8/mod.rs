//! Fused Blackwell dual-weight SwiGLU MXFP8 GEMM rule.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::{Backend, cuda_rule, f32_only, needs};
use tessera_graph::{Act, Op, Order, Stage};
use tessera_linear::io::{mxfp8_weight, rs_def, tile_weight};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Rate, Read, Shape, Source, Step, T, Term,
    Tree, load_key,
};

const SRC: &str = include_str!("kernel.cu");
const SMEM_BYTES: usize = 37_968;

tessera_device::device_module!(
    dual_swiglu_source,
    dual_swiglu_source_with = Cuda("dual_swiglu_mxfp8.kernel", SRC)
);

/// Fused gate/up MXFP8 GEMM and SwiGLU to TMA `xpre`.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.ws.is_some() { "cuda_dual_swiglu_mxfp8_ws" } else { "cuda_dual_swiglu_mxfp8" },
    sizes = [self.m, self.n_ffn, self.k_in],
    work = 2.0 * (self.m as f64) * (self.n_ffn as f64) * (self.k_in as f64),
    accepts = dual_accepts(self, input, form),
    emits = f32_only,
    needs = match self.ws {
        Some(st) => crate::ws_mm::ws_needs(st),
        None => Needs { mxfp8_tile: true, ..needs(Backend::Cuda, SMEM_BYTES, 256) },
    },
    order = Order::PerConfig,
    source = dual_source(self),
    launches = dual_launches,
    shape = match self.ws {
        Some(_) => Shape::grid((self.n_ffn / 64, self.m.div_ceil(256)), crate::ws_mm::THREADS),
        None => Shape::grid((self.n_ffn / 64, self.m.div_ceil(128)), 256),
    },
    load = dual_load,
    load_key = load_key((self.m, self.n_ffn, self.k_in, self.form.name(), self.min_blocks, self.ws)),
    shared,
    unproven,
    pdl,
)]
struct CudaDualSwigluMxfp8 {
    m: usize,
    n_ffn: usize,
    k_in: usize,
    form: &'static dyn Stored,
    min_blocks: Option<u32>,
    /// Pipeline stages of the warp-specialized kernel, when picked.
    ws: Option<crate::ws_mm::WsCfg>,
}

fn dual_accepts(k: &CudaDualSwigluMxfp8, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 | 2 => form.name() == k.form.name(),
        _ => false,
    }
}

fn dual_source(k: &CudaDualSwigluMxfp8) -> Source {
    if let Some(st) = k.ws {
        let defs: Vec<_> = st.defs(3).into_iter().chain(rs_def(k.form)).collect();
        return crate::ws_mm::ws_source_with("cuda_mxfp8_ws_dual", defs);
    }
    let blocks = k.min_blocks.map(|v| ("DSW_MIN_BLK", v as usize));
    let defs: Vec<(&str, usize)> = blocks.into_iter().chain(rs_def(k.form)).collect();
    dual_swiglu_source_with("cuda_mxfp8_dual_swiglu_prep", defs)
}

fn dual_launches(k: &CudaDualSwigluMxfp8, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n_ffn),
        Arg::count(k.k_in),
    ];
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

fn dual_load(k: &CudaDualSwigluMxfp8, _: usize) -> Option<Load> {
    let (bm, group, smem) = match k.ws {
        Some(st) => (256, crate::ws_mm::THREADS, crate::ws_mm::smem(st)),
        None => (128, 256, SMEM_BYTES),
    };
    let m_tiles = k.m.div_ceil(bm);
    let groups = (k.n_ffn / 64) * m_tiles;
    let w_bytes = k.form.bytes(k.n_ffn * k.k_in) as f64;
    let x_bytes = (4 * pf::pre_len(k.m, k.k_in)) as f64;
    let mut reads = vec![x_bytes, w_bytes, w_bytes];
    if m_tiles > 1 {
        let w_grp = k.form.bytes(k.n_ffn.min(512) * k.k_in) as f64;
        reads.resize(
            reads.len() + k.n_ffn.div_ceil(512) * (m_tiles / 2),
            w_grp * 2.0,
        );
    }
    let out_bytes = (4 * pf::pre_len(k.m, k.n_ffn)) as f64;
    let mut load = Load {
        threads: groups * group,
        group,
        trips: (k.k_in / 32) as f64 * 0.5,
        reads,
        written: out_bytes,
        flight: 1024.0,
        group_bytes: smem as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.held = 112.0;
    load.trip.loads = 10_240.0 / (group as f64 * 16.0);
    load.trip.width = 16.0;
    load.trip.fp8_flops = (2 * bm * 128 * 64 / group) as f64;
    if let Some(cfg) = k.ws {
        load.trip.mma = Rate(f64::from(cfg.gain) / 1000.0);
    }
    Some(load)
}

struct DualSite {
    mat: T,
    w2: MatmulBase,
    x: T,
    gate_mm: T,
    up_mm: T,
    w1: T,
    w3: T,
    k_in: usize,
    x_bf16: bool,
}

impl MmDims for DualSite {
    fn dims(&self) -> (usize, usize) {
        (self.w2.m, self.w2.n)
    }
}

fn single_reader(tree: &Tree, t: T, reader: T) -> bool {
    !tree.root(t)
        && !tree.outputs.iter().any(|(o, _)| *o == t)
        && tree.readers_of(t).into_iter().all(|u| u == reader)
}

fn pick_site(tree: &Tree, mat: T) -> Option<DualSite> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let w2 = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if w2.x_mx8 || !(mxfp8_weight(w2.form) || tile_weight(w2.form)) || !w2.k.is_multiple_of(128) {
        return None;
    }
    let mul_t = w2.x;
    if !single_reader(tree, mul_t, mat) || tree.node(mul_t).term != Term::Stage(Stage::Mul) {
        return None;
    }
    let [a, b] = tree.node(mul_t).args.as_slice() else {
        return None;
    };
    let len = w2.m * w2.k;
    for &(cand, up_mm) in &[(*a, *b), (*b, *a)] {
        if !single_reader(tree, cand, mul_t)
            || tree.node(cand).term != Term::Stage(Stage::Act(Act::Silu))
        {
            continue;
        }
        let [gate_mm] = tree.node(cand).args.as_slice() else {
            continue;
        };
        let gate_mm = *gate_mm;
        if !single_reader(tree, gate_mm, cand) || !single_reader(tree, up_mm, mul_t) {
            continue;
        }
        if tree.node(gate_mm).term != Term::Op(Op::Matmul)
            || tree.node(up_mm).term != Term::Op(Op::Matmul)
            || tree.elements(gate_mm) != len
            || tree.elements(up_mm) != len
        {
            continue;
        }
        let g = check_mm_base_with(tree, gate_mm, true, false)?.ok()?;
        let u = check_mm_base_with(tree, up_mm, true, false)?.ok()?;
        if g.x != u.x
            || g.m != w2.m
            || g.n != w2.k
            || u.m != w2.m
            || u.n != w2.k
            || g.k != u.k
            || g.x_mx8
            || g.form.name() != w2.form.name()
            || u.form.name() != w2.form.name()
            || !g.k.is_multiple_of(256)
        {
            continue;
        }
        return Some(DualSite {
            mat,
            w2,
            x: g.x,
            gate_mm,
            up_mm,
            w1: g.w,
            w3: u.w,
            k_in: g.k,
            x_bf16: g.x_bf16,
        });
    }
    None
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    if !opted_in(tree) {
        return None;
    }
    let (site, epi) = match_mm_site(tree, at, pick_site)?;
    let b = &site.w2;
    if b.n < 16 || !pf::epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let knobs = pf::prefill_knobs(tree, b.m);
    let tile = tile_weight(b.form);
    if b.m < knobs.min_rows_128 && !tile {
        return None;
    }
    pf::check_bounds(b.m, b.k, site.k_in, 1)?;
    let prep_in = crate::adaln_norm::match_adaln_prep_draft(
        tree,
        at,
        site.x,
        b.m,
        site.k_in,
        &[site.gate_mm, site.up_mm],
    )
    .unwrap_or_else(|| {
        pf::prep_draft_for(
            site.x,
            b.m,
            site.k_in,
            site.x_bf16,
            knobs.evict,
            knobs.prep_blk,
        )
    });
    let ws = crate::ws_mm::pick(tree, b.m, 2 * b.k, site.k_in, b.form, true)
        .filter(|_| b.k.is_multiple_of(if tile { 128 } else { 64 }));
    if tile && ws.is_none() {
        return None;
    }
    let dual = Draft::new(
        CudaDualSwigluMxfp8 {
            m: b.m,
            n_ffn: b.k,
            k_in: site.k_in,
            form: b.form,
            min_blocks: knobs.mm_blk,
            ws,
        },
        [Read::Draft(0), Read::Node(site.w1), Read::Node(site.w3)],
        pf::pre_len(b.m, b.k),
    );
    let mut drafts = vec![prep_in, dual];
    crate::push_mxfp8_mm_drafts(tree, &mut drafts, b, &epi, &knobs)?;
    Some(drafts)
}

opt_in!("cuda_dual_swiglu_mxfp8");

cuda_rule!("cuda_dual_swiglu_mxfp8", propose);
