//! Persistent Stream-K 128x128 MXFP8 prefill matmul and split-K policy.

use super::{PrefillSite, pre_len, prefill_base_load, y_bytes};
use tessera_device::{Backend, io_defs, needs};
use tessera_graph::Order;
use tessera_linear::Epi;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key};

const STREAMK_SRC: &str = include_str!("streamk.cu");
const SMEM_STREAMK: usize = 38_144;
const STREAMK_TILE_ELEMS: usize = 128 * 128;

tessera_device::device_module!(
    pub(crate) mxfp8_streamk_source,
    pub(crate) mxfp8_streamk_source_with = Cuda(
        "mxfp8_streamk.kernel",
        STREAMK_SRC,
        crate::PREFILL_UTIL
    )
);

#[allow(
    clippy::too_many_arguments,
    reason = "shared split-K sizing helper across prefill rules"
)]
pub fn pick_split_k(
    base: usize,
    min_base: usize,
    target: usize,
    chunks: usize,
    min_div: usize,
    max_ks: usize,
    m: usize,
    n: usize,
) -> usize {
    if base == 0 || base >= min_base || chunks < 4 {
        return 1;
    }
    let out_bytes = m.saturating_mul(n).saturating_mul(4).max(1);
    let by_l2 = (8 * 1024 * 1024) / out_bytes;
    let cap = (chunks / min_div).min(max_ks).min(by_l2).max(1);
    (target / base).clamp(1, cap)
}

/// Whether persistent 2-CTA/SM Stream-K avoids wave quantization on `units` SMs.
pub(super) fn can_streamk(m: usize, n: usize, k: usize, units: usize) -> bool {
    if units == 0 || k < 512 || !k.is_multiple_of(256) {
        return false;
    }
    let tiles = m.div_ceil(128).saturating_mul(n.div_ceil(128));
    let wave = units.saturating_mul(2);
    if tiles < units || wave == 0 {
        return false;
    }
    let waves = tiles.div_ceil(wave);
    waves <= 2 && tiles.saturating_mul(100) < waves.saturating_mul(wave).saturating_mul(62)
}

/// Persistent Blackwell 128x128 Stream-K MXFP8 prefill matmul (occ=2).
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "cuda_mm_mxfp8_128",
    sizes = [self.m, self.n, self.k],
    work = (self.m as f64) * (self.n as f64) * (self.k as f64),
    accepts = match input { 0 => form.name() == "f32", _ => form.name() == self.form.name() },
    emits = x_accepts(self.y_bf16, form),
    emits_at = output >= 1 || x_accepts(self.y_bf16, form),
    needs = Needs { mxfp8_tile: true, ..needs(Backend::Cuda, SMEM_STREAMK, 256) },
    order = Order::PerConfig,
    source = self.sk_source(),
    launches = sk_launches,
    shape = Shape::grid((self.ctas(), 1), 256),
    load = sk_load,
    load_key = load_key(("streamk", self.units, self.m, self.n, self.k, self.y_bf16, self.min_blocks)),
    unproven,
)]
struct CudaMxfp8StreamK {
    m: usize,
    n: usize,
    k: usize,
    units: usize,
    y_bf16: bool,
    form: &'static dyn Stored,
    min_blocks: Option<u32>,
}

impl CudaMxfp8StreamK {
    fn tiles(self) -> usize {
        self.m.div_ceil(128) * self.n.div_ceil(128)
    }

    fn ctas(self) -> usize {
        let wave = self.units * 2;
        let total_pairs = self.tiles() * (self.k / 128);
        wave.min(total_pairs).max(1)
    }

    fn sk_source(self) -> Source {
        let entry = if self.n.is_multiple_of(128) {
            "cuda_mxfp8_128_streamk_full"
        } else {
            "cuda_mxfp8_128_streamk"
        };
        let defs = self
            .min_blocks
            .map(|v| ("CMX_SK_MIN_BLK", v as usize))
            .into_iter();
        mxfp8_streamk_source_with(entry, io_defs(defs, false, self.y_bf16, false))
    }
}

fn sk_launches(k: &CudaMxfp8StreamK, step: &Step) -> Vec<Launch> {
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        step.out_at(1),
        step.out_at(2),
        Arg::count(k.m),
        Arg::count(k.n),
        Arg::count(k.k),
    ];
    vec![Launch {
        args,
        shape: Shape::grid((k.ctas(), 1), 256),
    }]
}

fn sk_load(k: &CudaMxfp8StreamK, _: usize) -> Option<Load> {
    let ctas = k.ctas();
    let tiles = k.tiles();
    let mut reads = vec![
        k.form.bytes(k.n * k.k) as f64,
        (4 * pre_len(k.m, k.k)) as f64,
    ];
    let m_tiles = k.m.div_ceil(128);
    if m_tiles > 1 {
        let w_grp = k.form.bytes(k.n.min(1024) * k.k) as f64;
        reads.resize(reads.len() + k.n.div_ceil(1024) * (m_tiles / 2), w_grp);
    }
    let trips = ((tiles * (k.k / 64)) as f64) / (ctas as f64);
    let written = (y_bytes(1, k.y_bf16) * k.m * k.n) as f64;
    let stats = (trips, written, 112.0, 10_240.0 / (256.0 * 16.0));
    let mut load = prefill_base_load(ctas, 256, reads, stats);
    load.group_bytes = SMEM_STREAMK as f64;
    load.trip.fp8_flops = (2 * 128 * 128 * 64 / 256) as f64;
    Some(load)
}

/// Builds a persistent Stream-K draft when `s` has wave quantization.
pub(super) fn maybe_streamk_draft(s: &PrefillSite, epi: &Epi, x_read: Read) -> Option<Draft> {
    if !s.stream_k
        || s.inline_x
        || s.ks != 1
        || epi.mode != 0
        || s.b.form.name() != "mxfp8"
        || !can_streamk(s.b.m, s.b.n, s.b.k, s.units)
    {
        return None;
    }
    let tiles = s.b.m.div_ceil(128).checked_mul(s.b.n.div_ceil(128))?;
    let total_pairs = tiles.checked_mul(s.b.k / 128)?;
    u32::try_from(total_pairs).ok()?;
    let k = CudaMxfp8StreamK {
        m: s.b.m,
        n: s.b.n,
        k: s.b.k,
        units: s.units,
        y_bf16: epi.y_bf16,
        form: s.b.form,
        min_blocks: s.mm_blk,
    };
    let scratch = k.ctas().checked_mul(2)?.checked_mul(STREAMK_TILE_ELEMS)?;
    let d = Draft::new(k, [x_read, Read::Node(s.b.w)], s.b.m * s.b.n)
        .scratch(scratch)
        .counters(tiles);
    Some(d)
}
