//! Warp-specialized Blackwell MXFP8 prefill GEMM on TMA `xpre` tiles.

use tessera_cuda_linear::mxfp8_prefill as pf;
use tessera_device::epilogue::{has_other, per_out};
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::{epi_accepts, x_accepts};
use tessera_lower::form::Load as Stored;
use tessera_lower::module::Target;
use tessera_lower::{Kernel, Launch, Load, Needs, Shape, Source, Step, Tree, load_key};

const SRC: &str = include_str!("kernel.cu");
/// One producer warpgroup and two MMA warpgroups.
pub(crate) const THREADS: usize = 384;

tessera_device::device_module!(
    ws_source,
    pub(crate) ws_source_with = Cuda("ws_mm.kernel", SRC, tessera_cuda_linear::PREFILL_UTIL)
);

// Off by default. GB10 takes it for tall prefill tiles.
tessera_registry::knob_table! {
    kernel "cuda_mm_mxfp8_ws" as WsTune;
    min_rows = 0, knob 0..=65536;
    stages = 3, knob 2..=3;
    dense_max_k = 0, knob 0..=1048576;
    min_rows = 1024, chip "sm_121";
    dense_max_k = 8192, chip "sm_121";
}

/// Pipeline stages, and whether producers pack weight rows for `ldmatrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WsCfg {
    pub stages: u32,
    pub dense: bool,
}

impl WsCfg {
    /// Defines for one entry: 1 plain, 2 epilogue, 3 dual.
    pub(crate) fn defs(self, entry: usize) -> [(&'static str, usize); 3] {
        [
            ("CWS_STAGES", self.stages as usize),
            ("CWS_DENSE", usize::from(self.dense)),
            ("CWS_ENTRY", entry),
        ]
    }
}

/// Dynamic shared bytes: pipeline stages or the epilogue tile.
pub(crate) const fn smem(cfg: WsCfg) -> usize {
    let w = if cfg.dense { 128 * 64 + 256 } else { 128 * 80 };
    let pipe = cfg.stages as usize * (256 * 64 + w + 1024 + 16);
    let out = 256 * 68 * 4;
    if pipe > out { pipe } else { out }
}

/// The configuration when this kernel takes the GEMM.
pub(crate) fn pick(tree: &Tree, m: usize, n: usize, k: usize) -> Option<WsCfg> {
    let tune = WsTune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    let on = tune.min_rows() > 0 && m >= tune.min_rows() && n >= 128 && k.is_multiple_of(256);
    on.then_some(WsCfg {
        stages: tune.stages() as u32,
        dense: k <= tune.dense_max_k(),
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
    ws_source_with(entry, io_defs(k.cfg.defs(id), false, k.y_bf16, k.o_bf16))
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
    Some(load)
}
