//! Warp-specialized Blackwell MXFP8 prefill GEMM on TMA `xpre` tiles.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::epilogue::{has_other, per_out};
use tessera_device::{Backend, cuda_rule, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, mxfp8_weight, rs_def, tile_weight, x_accepts};
use tessera_linear::{MatmulBase, MmDims, check_mm_base_with, match_mm_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{
    Compute, Draft, Kernel, Launch, Load, Needs, Rate, Shape, Source, Step, T, Tree, load_key,
    sites,
};

const SRC: &str = include_str!("kernel.cu");
/// One producer warpgroup and two MMA warpgroups.
pub(crate) const THREADS: usize = 384;

tessera_device::device_module!(
    ws_source,
    pub(crate) ws_source_with = Cuda("ws_mm.kernel", SRC, tessera_cuda_linear::PREFILL_UTIL)
);

// Off by default. GB10 takes it for tall prefill tiles.
tessera_lower::knob_table! {
    kernel "cuda_mm_mxfp8_ws" as WsTune;
    min_rows = 0, knob 0..=65536;
    stages = 3, knob 2..=3;
    // Column groups of wide, square, tall and dual weights.
    group = 6, knob 1..=4294967295;
    group_square = 6, knob 1..=4294967295;
    group_down = 6, knob 1..=4294967295;
    group_dual = 6, knob 1..=4294967295;
    // Producer registers, in 8s: dense rows pack more.
    producer_octets = 7, knob 3..=21;
    producer_octets_dense = 12, knob 3..=21;
    dense_max_k = 0, knob 0..=1048576;
    gain_dense = 1000, knob 1..=4000;
    gain_raw = 1000, knob 1..=4000;
    gain_tile = 1000, knob 1..=4000;
    // Pipelines opt in. Other models keep their `o` kernels.
    attn_out = 0, knob 0..=1;
    // Pipelines load block weights as `mxfp8_tile` for this kernel.
    tile_weights = 0, knob 0..=1;
    // Tail CTAs of at most 64 rows take two tiles.
    tail_pairs_max_k = 0, knob 0..=1048576;
    min_rows = 1024, chip "sm_121";
    // Measured on GB10 at the 1024x1024 DiT step.
    group_square = 8, rows 4160..=4224, chip "sm_121";
    group_dual = 8, rows 4160..=4224, chip "sm_121";
    // Packing loses at w2's K=12288: 144 vs 163 TFLOPS.
    dense_max_k = 8192, chip "sm_121";
    // Measured TFLOPS per 1000 of the 128-row kernel's.
    gain_dense = 1250, chip "sm_121";
    gain_raw = 1140, chip "sm_121";
    // This kernel reads tiles. Cost them as packed rows.
    gain_tile = 1250, chip "sm_121";
    tile_weights = 1, chip "sm_121";
    // Pairs lose 2.6% at w2's K=12288, gain 1-2% below.
    tail_pairs_max_k = 8192, chip "sm_121";
}

/// Pipeline stages, and whether producers pack weight rows for `ldmatrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WsCfg {
    pub stages: u32,
    pub group: u32,
    pub pregs: u32,
    pub dense: bool,
    /// Matrix rate per 1000 of other tile kernels.
    pub gain: u32,
    /// Weights in `mxfp8_tile` steps, copied whole.
    pub tile: bool,
    /// Tail CTAs pair column tiles. Tiles without row scales only.
    pub pairs: bool,
}

impl WsCfg {
    /// Defines for one entry: 1 plain, 2 epilogue, 3 dual.
    pub(crate) fn defs(self, entry: usize) -> [(&'static str, usize); 8] {
        [
            ("CWS_STAGES", self.stages as usize),
            ("CWS_GROUP", self.group as usize),
            ("CWS_PREGS", self.pregs as usize),
            ("CWS_DENSE", usize::from(self.dense)),
            ("CWS_TILE", usize::from(self.tile)),
            ("CWS_PAIRS", usize::from(self.pairs)),
            ("CWS_TILE_HEAD", tessera_mem::mxfp8_tile::HEAD),
            ("CWS_ENTRY", entry),
        ]
    }
}

/// Dynamic shared bytes: pipeline stages or the epilogue tile.
pub(crate) const fn smem(cfg: WsCfg) -> usize {
    let w = if cfg.dense || cfg.tile {
        128 * 64 + 256
    } else {
        128 * 80
    };
    let pipe = cfg.stages as usize * (256 * 64 + w + 1024 + 16);
    let out = 256 * 68 * 4;
    if pipe > out { pipe } else { out }
}

/// This kernel's configuration, any rows for tiled weights.
pub(crate) fn pick(
    tree: &Tree,
    m: usize,
    n: usize,
    k: usize,
    form: &dyn Stored,
    dual: bool,
) -> Option<WsCfg> {
    let tune = WsTune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    let tile = tile_weight(form);
    let tall = tune.min_rows() > 0 && m >= tune.min_rows();
    let on = (tile || tall) && n >= 128 && k.is_multiple_of(256);
    let dense = !tile && k <= tune.dense_max_k();
    let gain = match (tile, dense) {
        (true, _) => tune.gain_tile(),
        (false, true) => tune.gain_dense(),
        (false, false) => tune.gain_raw(),
    };
    let group = if dual {
        tune.group_dual()
    } else if n == k {
        tune.group_square()
    } else if n < k {
        tune.group_down()
    } else {
        tune.group()
    };
    let groups = n.div_ceil(128).max(1);
    let mb = m.div_ceil(256).max(1);
    on.then_some(WsCfg {
        stages: tune.stages() as u32,
        group: group.min(groups).min(u32::MAX as usize / mb) as u32,
        pregs: ([tune.producer_octets(), tune.producer_octets_dense()][usize::from(dense)] * 8)
            as u32,
        dense,
        gain: gain as u32,
        tile,
        pairs: tile && rs_def(form).is_none() && k <= tune.tail_pairs_max_k(),
    })
}

pub(crate) fn ws_needs(cfg: WsCfg) -> Needs {
    Needs {
        mxfp8_tile: true,
        dynamic_shared: smem(cfg),
        ..needs(Backend::Cuda, 0, THREADS)
    }
}

/// Warp-specialized MXFP8 prefill matmul with an optional epilogue.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_ws",
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = ws_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = ws_needs(self.cfg),
    order = Order::PerConfig,
    source = ws_mm_source(self),
    launches = ws_launches,
    shape = Shape::grid((self.n.div_ceil(128), self.m.div_ceil(256)), THREADS),
    load = ws_load,
    load_key = load_key((self.m, self.n, self.k, self.mode, self.y_bf16, self.o_bf16, self.form.name(), self.cfg)),
    row_plan = Some(tessera_lower::RowPlan { rows: self.m, align: 256, min_rows: 256, row_reads: if has_other(self.mode) && per_out(self.mode) { 4 } else { 0 }, packed_reads: 1, packed_writes: 0, stream_reads: 0, stream_writes: 0 }),
    slice_rows = pf::check_bounds(rows, self.n, self.k, 1).map(|()| (tessera_lower::KernelRef::new(Self { m: rows, ..*self }), vec![rows * self.n])),
    unproven,
    pdl,
)]
pub(crate) struct CudaWsMm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub mode: u32,
    pub y_bf16: bool,
    pub o_bf16: bool,
    pub form: &'static dyn Stored,
    pub cfg: WsCfg,
}

fn ws_mm_source(k: &CudaWsMm) -> Source {
    let (entry, id) = if k.mode == 0 {
        ("cuda_mxfp8_ws_plain", 1)
    } else {
        ("cuda_mxfp8_ws_epi", 2)
    };
    let defs = k.cfg.defs(id).into_iter().chain(rs_def(k.form));
    ws_source_with(entry, io_defs(defs, false, k.y_bf16, k.o_bf16))
}

fn ws_accepts(k: &CudaWsMm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == k.form.name(),
        _ => epi_accepts(k.mode, input, 2, k.o_bf16, form),
    }
}

fn ws_launches(k: &CudaWsMm, step: &Step) -> Vec<Launch> {
    let shape = k.shape().expect("a grid");
    pf::mm_prefill_launches(step, shape, k.m, k.n, k.k, 1, k.mode)
}

/// The 256x128 prefill kernel's traffic model with this kernel's footprint.
fn ws_load(k: &CudaWsMm, rows: usize) -> Option<Load> {
    let big = pf::CudaMxfp8Mm {
        big: true,
        m: k.m,
        n: k.n,
        k: k.k,
        ks: 1,
        strip: [256, 1],
        mode: k.mode,
        y_bf16: k.y_bf16,
        o_bf16: k.o_bf16,
        w_f32: false,
        inline_x: false,
        x_bf16: false,
        evict: None,
        form: k.form,
        min_blocks: None,
    };
    let mut load = big.load(rows)?;
    load.group_bytes = smem(k.cfg) as f64;
    load.trip.mma = Rate(f64::from(k.cfg.gain) / 1000.0);
    Some(load)
}

struct AttnOut {
    mat: T,
    b: MatmulBase,
}

impl MmDims for AttnOut {
    fn dims(&self) -> (usize, usize) {
        (self.b.m, self.b.n)
    }
}

fn pick_attn_out(tree: &Tree, mat: T) -> Option<AttnOut> {
    if tree.compute_at(mat) != Compute::Bf16 {
        return None;
    }
    let b = check_mm_base_with(tree, mat, true, false)?.ok()?;
    if b.x_mx8 || !(mxfp8_weight(b.form) || tile_weight(b.form)) {
        return None;
    }
    let tune = WsTune::at(
        &tree.knobs,
        Target {
            rows: b.m as u64,
            chip: &tree.chip,
        },
    );
    if !(tile_weight(b.form) && tessera_cuda_lora::packed_input(tree, b.x, b.w, b.m)) {
        if tune.attn_out() == 0 {
            return None;
        }
        let attn = crate::attn_o::peel_single_reshape(tree, b.x, mat)?;
        tree.site::<sites::Attend>(attn)?;
    }
    Some(AttnOut { mat, b })
}

/// Separate activation packing when the producing operation cannot fuse.
fn propose_attn_out(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_mm_site(tree, at, pick_attn_out)?;
    let b = &site.b;
    pick(tree, b.m, b.n, b.k, b.form, false)?;
    if !pf::epi_supported(tree, at, site.mat, &epi) {
        return None;
    }
    let knobs = pf::prefill_knobs(tree, b.m);
    let prep = pf::prep_draft_for(b.x, b.m, b.k, b.x_bf16, knobs.evict, knobs.prep_blk);
    let mut drafts = vec![prep];
    crate::push_mxfp8_mm_drafts(tree, &mut drafts, b, &epi, &knobs)?;
    (drafts[1].kernel.name() == "cuda_mm_mxfp8_ws").then_some(drafts)
}

cuda_rule!("cuda_mm_mxfp8_ws_o", propose_attn_out);
