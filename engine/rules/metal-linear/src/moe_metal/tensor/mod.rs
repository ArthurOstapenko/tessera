//! Grouped Metal MoE prefill kernels.

use super::MoeTune;
use tessera_graph::Order;
use tessera_linear::trellis_form::max_tiles;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, load_key};
use tessera_metal_trellis::group_draft;

const TX_SOURCE: &str = concat!(
    include_str!("../../mxfp4.metal"),
    include_str!("moe_tensor.metal")
);
const BF16_BN: usize = 128;
const BF16_BK: usize = 64;
const BF16_STRIDE: usize = 72;
const MX4_BK: usize = 32;
const MX4_STRIDE: usize = 40;
const PF_STRIDE: usize = 36;
const GUESS: f64 = 1.0e-12;

/// Picked MoE matmul sizes, expert layout, and optional fused post-op.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct MoeTxShape {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
    pub count: usize,
    pub stride: usize,
    pub offset: usize,
    pub repeat: usize,
    pub first: usize,
    pub post: u32,
    pub cap_bits: u32,
}

impl MoeTxShape {
    /// Inputs, output, sizes, layout, and optional post-op arguments.
    pub fn args(&self, step: &Step) -> Vec<Arg> {
        let cap = f32::from_bits(self.cap_bits);
        let mut args = vec![step.read(0), step.read(1), step.read(2), step.out()];
        args.extend([self.rows, self.n, self.k, self.count].map(Arg::count));
        args.extend([self.stride, self.offset, self.repeat, self.first].map(Arg::count));
        args.extend([Arg::value(&self.post), Arg::value(&cap)]);
        args
    }
}

/// Expected active tiles under Poisson routing.
pub fn moe_active_tiles(rows: usize, count: usize, bm: usize) -> f64 {
    let c = count.max(1) as f64;
    let avg = rows as f64 / c;
    let unique = (c * (1.0 - (-avg).exp())).max(1.0);
    let passes = rows.div_ceil(count.max(1)).div_ceil(bm) as f64;
    (max_tiles(rows, count, bm) as f64).min((unique * passes).max(1.0))
}

/// Adaptive tile height for grouped MoE prefill.
pub fn pick_moe_bm(
    dims: [usize; 3],
    bounds: (usize, usize),
    forced: Option<usize>,
    lim: [usize; 3],
) -> usize {
    let [rows, count, n] = dims;
    let avg = rows / count.max(1);
    let raw = match forced {
        Some(..=8) => 8,
        Some(9..=16) => 16,
        Some(17..=32) => 32,
        Some(_) => 64,
        None if avg <= lim[0] || rows < 16 => 8,
        None if avg <= lim[1] || rows < 32 => 16,
        None if avg <= lim[2] || rows < 64 || n < 128 => 32,
        None => 64,
    };
    raw.clamp(bounds.0, bounds.1)
}

fn pick_bm(s: MoeTxShape, bounds: (usize, usize), t: MoeTune<'_>) -> usize {
    let lim = [t.bm8_max_rpe(), t.bm16_max_rpe(), t.bm32_max_rpe()];
    pick_moe_bm([s.rows, s.count, s.n], bounds, t.force_bm(), lim)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.form.suffixed("moe_metal_tx"),
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = tx_accepts,
    emits = tessera_linear::f32_only,
    needs = tx_needs(self),
    order = Order::PerConfig,
    source = Source::metal(TX_SOURCE, self.entry),
    launches = tx_launches,
    load = tx_load,
    load_key = load_key((self.shape, self.bm, self.bn, self.form.name(), self.entry)),
)]
struct MetalMoeTx {
    shape: MoeTxShape,
    bm: usize,
    bn: usize,
    bk: usize,
    threads: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn tx_accepts(k: &MetalMoeTx, input: usize, form: &dyn Stored) -> bool {
    (matches!(input, 0 | 2) && form.name() == "f32") || (input == 1 && form.name() == k.form.name())
}

fn tx_needs(k: &MetalMoeTx) -> Needs {
    let ab = match k.form.name() {
        "mxfp4" => (k.bm + k.bn) * MX4_STRIDE * 2,
        _ => k.bm * BF16_STRIDE * 2,
    };
    let smem = ab.max(k.bm.min(16) * k.bn * 4) + k.bm * 4;
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(k.threads, smem)
    }
}

/// Shared analytic load for grouped MoE kernels.
pub fn moe_grouped_load(
    dims: [usize; 5],
    tile: [usize; 5],
    scale: (f64, f64),
    form: &'static dyn Stored,
) -> Load {
    let [rows, n, k, count, repeat] = dims;
    let [bm, bn, bk, threads, splits] = tile;
    let tiles = max_tiles(rows, count, bm);
    let active = moe_active_tiles(rows, count, bm);
    let mut load = Load {
        threads: n.div_ceil(bn) * splits * tiles * threads,
        group: threads,
        trips: k.div_ceil(bk * splits) as f64,
        reads: vec![
            scale.0 * form.bytes(n * k) as f64 * active,
            (4 * (rows / repeat.max(1)) * k) as f64,
            (4 * (1 + 3 * tiles + rows)) as f64,
        ],
        written: (4 * splits * rows * n) as f64,
        flight: scale.1,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load
}

fn tx_load(k: &MetalMoeTx, _: usize) -> Option<Load> {
    let s = k.shape;
    let d = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = moe_grouped_load(d, [k.bm, k.bn, k.bk, k.threads, 1], (1.0, 1024.0), k.form);
    load.trip.tensor_flops = (2 * k.bm * k.bn * k.bk / k.threads) as f64;
    load.trip.shared = (k.bm * k.bk / 2 / k.threads) as f64;
    Some(load)
}

fn grid_launch(s: MoeTxShape, step: &Step, bm: usize, bn: usize, threads: usize) -> Vec<Launch> {
    let tiles = max_tiles(s.rows, s.count, bm);
    let shape = Shape::grid((s.n.div_ceil(bn), tiles), threads);
    vec![Launch {
        args: s.args(step),
        shape,
    }]
}

fn tx_launches(k: &MetalMoeTx, step: &Step) -> Vec<Launch> {
    grid_launch(k.shape, step, k.bm, k.bn, k.threads)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "moe_metal_pf_mxfp4",
    sizes = [self.shape.rows, self.shape.n, self.shape.k, self.shape.count],
    work = self.shape.rows * self.shape.n * self.shape.k,
    guess = GUESS,
    accepts = matches!((input, form.name()), (0 | 2, "f32") | (1, "mxfp4")),
    emits = tessera_linear::f32_only,
    needs = Needs { tile: true, ..Needs::metal(super::THREADS, (self.bm + 64) * PF_STRIDE * 4 + self.bm * 4) },
    order = Order::PerConfig,
    source = Source::metal(super::SOURCE, self.entry),
    launches = pf_launches,
    load = pf_load,
    load_key = load_key((self.shape, self.bm, self.entry)),
)]
struct MetalMoePf {
    shape: MoeTxShape,
    bm: usize,
    form: &'static dyn Stored,
    entry: &'static str,
}

fn pf_load(k: &MetalMoePf, _: usize) -> Option<Load> {
    let s = k.shape;
    let d = [s.rows, s.n, s.k, s.count, s.repeat];
    let mut load = moe_grouped_load(
        d,
        [k.bm, 64, MX4_BK, super::THREADS, 1],
        (1.0, 512.0),
        k.form,
    );
    load.trip.tile_flops = (2 * k.bm * 64 * MX4_BK / super::THREADS) as f64;
    load.trip.shared = ((k.bm + 64) * MX4_BK / super::THREADS) as f64;
    Some(load)
}

fn pf_launches(k: &MetalMoePf, step: &Step) -> Vec<Launch> {
    grid_launch(k.shape, step, k.bm, 64, super::THREADS)
}

fn grouped_ok(s: MoeTxShape, min_rows: usize, tune: MoeTune<'_>) -> bool {
    s.count > 0
        && s.rows >= min_rows
        && s.rows.saturating_mul(10) >= s.count.saturating_mul(tune.pf_min_rpe_x10(|| 10))
}

/// Grouped `MetalPickGroup` + Metal 4 `matmul2d` drafts for BF16 MoE prefill.
pub(crate) fn tensor_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    choice: usize,
) -> Vec<Draft> {
    let min_rows = if form.name() == "mxfp4" {
        tune.pf_min_rows().unwrap_or(16)
    } else {
        64
    };
    if !grouped_ok(s, min_rows, tune) {
        return Vec::new();
    }
    let (bm, bn, bk, threads, entry) = if form.name() == "mxfp4" {
        let bm = pick_bm(s, (8, 64), tune);
        match bm {
            8 => (8, 64, MX4_BK, 128, "pm_mxfp4_tx8"),
            16 => (16, 64, MX4_BK, 128, "pm_mxfp4_tx16"),
            32 => (32, 64, MX4_BK, 128, "pm_mxfp4_tx32"),
            _ => (64, 128, MX4_BK, 256, "pm_mxfp4_tx64"),
        }
    } else {
        if s.k < BF16_BK || s.n < 64 || i32::try_from(BF16_BN.saturating_mul(s.k)).is_err() {
            return Vec::new();
        }
        (64, BF16_BN, BF16_BK, 128, "pm_bf16_tx")
    };
    let tx = MetalMoeTx {
        shape: s,
        bm,
        bn,
        bk,
        threads,
        form,
        entry,
    };
    vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(tx, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(choice),
    ]
}

/// Grouped `MetalPickGroup` + Metal 3 `simdgroup_float8x8` drafts for MXFP4.
pub(crate) fn mxfp4_pf_way(
    s: MoeTxShape,
    form: &'static dyn Stored,
    reads: &[Read],
    tune: MoeTune<'_>,
    choice: usize,
) -> Vec<Draft> {
    if !grouped_ok(s, tune.pf_min_rows().unwrap_or(16), tune) {
        return Vec::new();
    }
    let bm = pick_bm(s, (8, 32), tune);
    let entry = match bm {
        8 => "pm_mxfp4_pf8",
        16 => "pm_mxfp4_pf16",
        _ => "pm_mxfp4_pf32",
    };
    let pf = MetalMoePf {
        shape: s,
        bm,
        form,
        entry,
    };
    vec![
        group_draft(s.rows, s.count, s.first, bm, reads[2]).choice(choice),
        Draft::new(pf, [reads[0], reads[1], Read::Draft(0)], s.rows * s.n).choice(choice),
    ]
}
