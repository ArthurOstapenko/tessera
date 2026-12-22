//! Warp-specialized NVFP4 GEMM over quantized activation tiles.

use crate::Site;
use crate::quant::quant_len;
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::check_mm_base_with;
use tessera_linear::io::x_accepts;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::load_key;
use tessera_lower::module::Target;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};
use tessera_mem::form::Form;
use tessera_mem::nvfp4::NVFP4_MMA;

const SRC: &str = include_str!("mm.cu");
/// One producer warpgroup and two MMA warpgroups.
pub(crate) const THREADS: usize = 384;
/// Shared bytes of one stage: codes and scales of both.
const STAGE: usize = 256 * 72 + 128 * 72;
/// The dual's epilogue tile: 256 rows of 68 floats.
const OUT: usize = 256 * 68 * 4;
const _: () = assert!(OUT >= 128 * 132 * 4);

tessera_device::device_module!(
    mm_text,
    pub(crate) mm_text_with = Cuda("nvfp4_mm.kernel", SRC, crate::NV4_UTIL)
);

// Off by default: a recipe turns it on with `enable=1`.
tessera_lower::knob_table! {
    kernel "cuda_nvfp4_tiled" as MmTune;
    stages = 3, knob 2..=3;
    group = 8, knob 1..=64;
    enable = 0, knob 0..=1;
}

/// Pipeline stages, and column tiles per swizzle group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MmCfg {
    pub stages: u32,
    pub group: u32,
}

impl MmCfg {
    pub(crate) fn defs(self) -> [(&'static str, usize); 2] {
        [
            ("NV4M_STAGES", self.stages as usize),
            ("NV4M_GROUP", self.group as usize),
        ]
    }
}

/// The tuned configuration for `m` rows.
pub(crate) fn cfg_at(tree: &Tree, m: usize) -> MmCfg {
    let tune = MmTune::at(
        &tree.knobs,
        Target {
            rows: m as u64,
            chip: &tree.chip,
        },
    );
    MmCfg {
        stages: tune.stages() as u32,
        group: tune.group() as u32,
    }
}

pub(crate) const fn smem(cfg: MmCfg) -> usize {
    let pipe = cfg.stages as usize * (STAGE + 16);
    if pipe > OUT { pipe } else { OUT }
}

/// NVFP4 weights against quantized activation rows.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_tiled",
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = mm_accepts,
    emits = x_accepts(self.y_bf16, form),
    needs = Needs {
        mxfp8_tile: true,
        dynamic_shared: smem(self.cfg),
        ..needs(Backend::Cuda, 0, THREADS)
    },
    order = Order::PerConfig,
    source = mm_kernel_source(self),
    launches = mm_launches,
    shape = Shape::grid((self.n.div_ceil(128), self.m.div_ceil(256)), THREADS),
    load = mm_load,
    load_key = load_key((self.m, self.n, self.k, self.y_bf16, self.cfg)),
    unproven,
)]
pub(crate) struct CudaNvfp4Mm {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub y_bf16: bool,
    pub cfg: MmCfg,
}

fn mm_kernel_source(k: &CudaNvfp4Mm) -> Source {
    mm_text_with(
        "cuda_nvfp4_tiled",
        io_defs(k.cfg.defs(), false, k.y_bf16, false),
    )
}

fn mm_accepts(_: &CudaNvfp4Mm, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form.name() == "f32",
        1 => form.name() == NVFP4_MMA.name(),
        _ => false,
    }
}

fn mm_launches(k: &CudaNvfp4Mm, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
    ];
    let shape = k.shape().expect("a grid");
    vec![Launch { args, shape }]
}

/// Traffic and matrix work. FP4 runs at twice fp8 speed.
fn mm_load(k: &CudaNvfp4Mm, _: usize) -> Option<Load> {
    let groups = k.n.div_ceil(128) * k.m.div_ceil(256);
    let w = NVFP4_MMA.bytes(k.n * k.k) as f64;
    let x = (4 * quant_len(k.m, k.k)) as f64;
    // Each wave of activation tiles reads a weight group again.
    let mut reads = vec![w, x];
    let waves = k.m.div_ceil(256) / 6;
    reads.resize(
        reads.len() + waves,
        w.min(NVFP4_MMA.bytes(1024 * k.k) as f64),
    );
    let mut load = Load {
        threads: groups * THREADS,
        group: THREADS,
        trips: (k.k / 128) as f64,
        reads,
        written: ((if k.y_bf16 { 2 } else { 4 }) * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: smem(k.cfg) as f64,
        ..Load::default()
    };
    let t = &mut load.trip;
    (t.fresh, t.loads, t.width, t.shared) = (1.0, (STAGE / (THREADS * 16)) as f64, 16.0, 4.0);
    t.fp8_flops = (256 * 128 * 128 / THREADS) as f64;
    Some(load)
}

/// Whether the matmul at `at` writes bf16 rather than f32.
pub(crate) fn out_bf16(tree: &Tree, at: T) -> Option<bool> {
    match writable(tree.node(at).form).name() {
        "bf16" => Some(true),
        "f32" => Some(false),
        _ => None,
    }
}

/// Whether `[m, n, k]` fits the kernels' 32-bit counts.
pub(crate) fn fits(m: usize, n: usize, k: usize) -> bool {
    let grid_y = m.div_ceil(256) <= 65_535;
    let words = [m, n, k, m.div_ceil(128) * 128 * k / 2]
        .iter()
        .all(|&v| u32::try_from(v).is_ok());
    grid_y && words && k.is_multiple_of(128) && n.is_multiple_of(16)
}

/// The plain NVFP4 matmul at `at`.
pub fn plain_site(tree: &Tree, at: T) -> Option<Site> {
    if MmTune::of(&tree.knobs).enable() == 0 {
        return None;
    }
    let b = check_mm_base_with(tree, at, true, false)?.ok()?;
    if b.form.name() != NVFP4_MMA.name() || !fits(b.m, b.n, b.k) {
        return None;
    }
    let mm = CudaNvfp4Mm {
        m: b.m,
        n: b.n,
        k: b.k,
        y_bf16: out_bf16(tree, at)?,
        cfg: cfg_at(tree, b.m),
    };
    Some(Site {
        x: b.x,
        m: b.m,
        k: b.k,
        x_bf16: b.x_bf16,
        readers: vec![at],
        after: vec![Draft::new(mm, [Read::Draft(0), Read::Node(b.w)], b.m * b.n)],
    })
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    plain_site(tree, at).map(|s| s.quantized(tree))
}

tessera_device::cuda_rule!("cuda_nvfp4_tiled", propose);
