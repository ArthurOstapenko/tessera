//! NVFP4 activation quantizer: per-row f32 scales over e4m3 block scales.

use tessera_device::{Backend, f32_only, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::module::Target;
use tessera_lower::{Draft, Kernel, Launch, Load, Needs, Read, Shape, Step, T, Tree, load_key};

const SRC: &str = include_str!("quant.cu");
const THREADS: usize = 256;
/// Rows one group quantizes: one warp each.
const ROWS: usize = 8;

tessera_device::device_module!(
    quant_text,
    pub(crate) quant_text_with = Cuda("nvfp4_quant.kernel", SRC, crate::NV4_UTIL)
);

tessera_lower::knob_table! {
    kernel "cuda_nvfp4_quant" as QuantTune;
    search = 1, knob 0..=1;
}

/// Whether NVFP4 producers search block scales for `rows` rows.
pub fn search_at(tree: &Tree, rows: usize) -> bool {
    let at = Target {
        rows: rows as u64,
        chip: &tree.chip,
    };
    QuantTune::at(&tree.knobs, at).search() > 0
}

/// Rows of `m` padded to whole 128-row tiles.
pub(crate) fn padded(m: usize) -> usize {
    m.div_ceil(128) * 128
}

/// Blocks of 16 each thread holds, or zero past four.
fn held(k: usize) -> usize {
    let nb = k.div_ceil(16 * THREADS);
    if nb <= 4 { nb } else { 0 }
}

/// f32 elements of quantized `[m, k]`: codes, scales, row scales.
pub fn quant_len(m: usize, k: usize) -> usize {
    padded(m) * (9 * k / 64 + 1)
}

/// Quantizes `[m, k]` rows into 128-row NVFP4 MMA tiles.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_nvfp4_quant",
    sizes = [self.m, self.k],
    work = (self.m as f64) * (self.k as f64),
    accepts = x_accepts(self.x_bf16, form),
    emits = f32_only,
    needs = Needs {
        mxfp8_tile: true,
        ..needs(Backend::Cuda, 0, THREADS)
    },
    order = Order::PerConfig,
    source = quant_text_with("cuda_nvfp4_quant", io_defs([("NV4Q_NB", held(self.k)), ("NV4_SEARCH", usize::from(self.search))], self.x_bf16, false, false)),
    launches = quant_launches,
    shape = Shape::grid((padded(self.m) / if held(self.k) > 0 { 1 } else { ROWS }, 1), THREADS),
    load = quant_load,
    load_key = load_key((self.m, self.k, self.x_bf16, self.search)),
    shared,
    unproven,
)]
pub(crate) struct CudaNvfp4Quant {
    pub m: usize,
    pub k: usize,
    pub x_bf16: bool,
    pub search: bool,
}

fn quant_launches(q: &CudaNvfp4Quant, step: &Step) -> Vec<Launch> {
    vec![Launch::plain(step, &[q.m, q.k], q.shape().expect("a grid"))]
}

fn quant_load(q: &CudaNvfp4Quant, _: usize) -> Option<Load> {
    let x = (if q.x_bf16 { 2 } else { 4 } * q.m * q.k) as f64;
    let mut load = Load {
        threads: padded(q.m) * if held(q.k) > 0 { THREADS } else { 32 },
        group: THREADS,
        trips: (q.k / 512) as f64,
        reads: if held(q.k) > 0 { vec![x] } else { vec![x, x] },
        written: (4 * quant_len(q.m, q.k)) as f64,
        flight: 512.0,
        ..Load::default()
    };
    (load.trip.fresh, load.trip.loads, load.trip.width) = (1.0, 2.0, 16.0);
    Some(load)
}

/// The quantizer draft for activation rows `x`.
pub(crate) fn draft(tree: &Tree, x: T, m: usize, k: usize, x_bf16: bool) -> Draft {
    let search = search_at(tree, m);
    let q = CudaNvfp4Quant {
        m,
        k,
        x_bf16,
        search,
    };
    Draft::new(q, [Read::Node(x)], quant_len(m, k))
}
