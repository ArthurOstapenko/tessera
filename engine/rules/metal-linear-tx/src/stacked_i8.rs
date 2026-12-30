//! Opt-in W8A8 INT8 Metal 4 stacked matmul lowering rule.

use crate::{StackedEntry, leak_source, match_stacked, tx_entry};
use std::sync::OnceLock;
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    plan_target,
};
use tessera_metal_linear::{METAL4_SRC, MX8_SRC};

const LACKS: &[Backend] = Backend::Metal.others();
const I8_QUANT_THREADS: usize = 256;
const I8_MAX_K: usize = (i32::MAX as usize) / (127 * 127);
const STACKED_I8_METAL: &str = include_str!("stacked_i8.metal");

fn i8_source() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    leak_source(&TEXT, &[METAL4_SRC, MX8_SRC, STACKED_I8_METAL])
}

tessera_lower::knob_table! {
    kernel "stacked_i8_metal" as StackedI8Tune;
    a8 = 0, knob 0..=1;
    a8_min_rows = 128, knob 1..=65536;
    a8_tile = 0, knob 0..=2;
}

fn i8_tile(mode: usize) -> StackedEntry {
    match mode {
        1 => tx_entry("st_tx_nt_i8_64x128", 128, (64 + 128) * 4, 64, 128),
        2 => tx_entry("st_tx_nt_i8_128x128", 256, (128 + 128) * 4, 128, 128),
        _ => tx_entry("st_tx_nt_i8_64x64", 128, (64 + 64) * 4, 64, 64),
    }
}

/// Quantizes strided activations into contiguous row-scaled int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "st_quant_x_i8", order = Order::PerConfig,
    sizes = [self.batches, self.rows, self.k, self.x_stride[0], self.x_stride[1]],
    work = self.batches * self.rows * self.k,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(I8_QUANT_THREADS, 32) },
    accepts = form.name() == self.x_form.name(), emits = form.name() == "f32",
    source = Source::metal(i8_source(), "st_quant_x_i8"),
    launches = i8_qx_launches, load = i8_qx_load,
    load_key = tessera_lower::load_key((self.batches, self.rows, self.k, self.x_stride, self.x_form.name())),
    shared, unproven,
)]
struct StackedQuantX {
    batches: usize,
    rows: usize,
    k: usize,
    x_stride: [usize; 2],
    x_fmt: usize,
    x_form: &'static dyn Stored,
}

fn i8_qx_load(c: &StackedQuantX, _: usize) -> Option<Load> {
    let total = c.batches * c.rows;
    let passes = if c.k <= 4096 { 1.0 } else { 2.0 };
    Some(Load {
        threads: total * I8_QUANT_THREADS,
        group: I8_QUANT_THREADS,
        trips: (c.k.div_ceil(I8_QUANT_THREADS * 4) as f64) * passes,
        reads: vec![(c.x_form.bytes(total * c.k) as f64) * passes],
        written: (total * c.k + 4 * total) as f64,
        flight: 512.0,
        group_bytes: 32.0,
        ..Load::default()
    })
}

fn i8_qx_launches(c: &StackedQuantX, step: &Step) -> Vec<Launch> {
    let mut args = vec![step.read(0), step.out()];
    args.extend(
        [
            c.batches,
            c.rows,
            c.k,
            c.x_stride[0],
            c.x_stride[1],
            c.x_fmt,
        ]
        .map(Arg::count),
    );
    let shape = Shape::grid((1, c.batches * c.rows), I8_QUANT_THREADS);
    vec![Launch { args, shape }]
}

fn i8_qw_name(w: &dyn Stored) -> &'static str {
    if w.name() == "mxfp8" {
        "st_deq_mxfp8_i8"
    } else {
        "st_quant_bf16_i8"
    }
}

/// Quantizes stacked MXFP8 or BF16 weights to row-scaled int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = i8_qw_name(self.w_form), order = Order::PerConfig,
    sizes = [self.batches, self.n, self.k, self.block, self.first, self.step],
    work = self.batches * self.n * self.k,
    needs = Needs {
        msl_bfloat: true, tensor_ops: true,
        ..Needs::metal(I8_QUANT_THREADS, if self.w_form.name() == "mxfp8" { 544 } else { 32 })
    },
    accepts = form.name() == self.w_form.name(), emits = form.name() == "f32",
    source = Source::metal(i8_source(), i8_qw_name(self.w_form)),
    launches = i8_qw_launches, load = i8_qw_load,
    load_key = tessera_lower::load_key((
        self.batches, self.n, self.k, self.block, self.first, self.step, self.w_form.name(),
    )),
    unproven,
)]
struct StackedQuantW {
    batches: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    w_form: &'static dyn Stored,
}

fn i8_qw_load(c: &StackedQuantW, _: usize) -> Option<Load> {
    let total = c.batches * c.n;
    let passes = if c.k <= 4096 { 1.0 } else { 2.0 };
    let smem = if c.w_form.name() == "mxfp8" {
        544.0
    } else {
        32.0
    };
    Some(Load {
        threads: total * I8_QUANT_THREADS,
        group: I8_QUANT_THREADS,
        trips: (c.k.div_ceil(I8_QUANT_THREADS * 4) as f64) * passes,
        reads: vec![(c.w_form.bytes(total * c.k) as f64) * passes],
        written: (total * c.k + 4 * total) as f64,
        flight: 512.0,
        group_bytes: smem,
        ..Load::default()
    })
}

fn i8_qw_launches(c: &StackedQuantW, step: &Step) -> Vec<Launch> {
    let total = c.batches * c.n;
    let mut args = vec![step.read(0), step.out()];
    if c.w_form.name() == "mxfp8" {
        args.extend([total, c.k].map(Arg::count));
    } else {
        args.extend([c.batches, c.n, c.k, c.block, c.first, c.step].map(Arg::count));
    }
    let shape = Shape::grid((1, total), I8_QUANT_THREADS);
    vec![Launch { args, shape }]
}

/// Metal 4 W8A8 INT8 stacked matmul with cooperative output store.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed("stacked_i8_metal"), order = Order::PerConfig,
    sizes = [self.batches, self.rows, self.n, self.k, self.o_stride[0], self.o_stride[1], self.tile],
    work = self.batches * self.rows * self.n * self.k,
    needs = i8_mm_needs(self), accepts = input <= 1 && form.name() == "f32",
    emits = form.name() == "f32", source = Source::metal(i8_source(), i8_tile(self.tile).name),
    launches = i8_mm_launches, load = i8_mm_load,
    load_key = tessera_lower::load_key((
        self.batches, self.rows, self.n, self.k, self.o_stride, self.tile, self.w_form.name(),
    )),
    unproven,
)]
struct StackedI8 {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    o_stride: [usize; 2],
    tile: usize,
    w_form: &'static dyn Stored,
}

fn i8_mm_needs(k: &StackedI8) -> Needs {
    let e = i8_tile(k.tile);
    Needs {
        msl_bfloat: true,
        tensor_ops: true,
        ..Needs::metal(e.threads, e.smem)
    }
}

fn i8_mm_load(k: &StackedI8, _: usize) -> Option<Load> {
    let e = i8_tile(k.tile);
    let groups = k.batches * k.rows.div_ceil(e.tile_m) * k.n.div_ceil(e.tile_n);
    let x_rows = k.batches * k.rows;
    let w_rows = k.batches * k.n;
    let mut load = Load {
        threads: groups * e.threads,
        group: e.threads,
        trips: k.k.div_ceil(64) as f64,
        reads: vec![
            (x_rows * k.k + 4 * x_rows) as f64,
            (w_rows * k.k + 4 * w_rows) as f64,
        ],
        written: (4 * k.batches * k.rows * k.n) as f64,
        flight: 512.0,
        group_bytes: e.smem as f64,
        ..Load::default()
    };
    // INT8 matmul2d runs at ~2x BF16 tensor rate.
    load.trip.tensor_flops = 0.5 * (2 * e.tile_m * e.tile_n * 64 / e.threads) as f64;
    Some(load)
}

fn i8_mm_launches(k: &StackedI8, step: &Step) -> Vec<Launch> {
    let e = i8_tile(k.tile);
    let mut args = vec![step.read(0), step.read(1), step.out()];
    args.extend([k.batches, k.rows, k.n, k.k, k.o_stride[0], k.o_stride[1]].map(Arg::count));
    let shape = Shape::grid(
        (
            k.n.div_ceil(e.tile_n),
            k.batches * k.rows.div_ceil(e.tile_m),
        ),
        e.threads,
    );
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_stacked(tree, at)?;
    let (batches, rows, n, k) = (s.batches, s.rows, s.n, s.k);
    let tune = StackedI8Tune::at(&tree.knobs, plan_target(tree, rows));
    let x_is_f32 = s.x_form.name() == F32_FORM.name();
    let x_is_bf16 = s.x_form.name() == BF16_FORM.name();
    let a8_w_ok = (s.mx && s.b_first == 0 && s.b_rows == n && s.b_width == k)
        || (!s.mx && s.w_form.name() == BF16_FORM.name());
    if tune.a8() == 0
        || !tree.tensor_ops
        || tree.compute_at(s.mm_t) != Compute::Bf16
        || rows < tune.a8_min_rows()
        || s.swapped
        || !k.is_multiple_of(32)
        || k > I8_MAX_K
        || s.out_form.name() != F32_FORM.name()
        || !(x_is_f32 || x_is_bf16)
        || !a8_w_ok
    {
        return None;
    }
    let tile = tune.a8_tile();
    let e = i8_tile(tile);
    let u32_ok = [
        batches.saturating_mul(rows),
        batches.saturating_mul(n),
        s.b_rows.saturating_mul(s.b_width),
        s.x_stride[0],
        s.x_stride[1],
        s.o_stride[0],
        s.o_stride[1],
    ]
    .into_iter()
    .all(|v| u32::try_from(v).is_ok());
    let i32_ok = i32::try_from(e.tile_m.max(e.tile_n).saturating_mul(k)).is_ok()
        && i32::try_from(e.tile_m.saturating_mul(s.o_stride[1])).is_ok();
    if !u32_ok || !i32_ok {
        return None;
    }
    let (block, first, step) = (s.b_rows * s.b_width, s.b_first * s.b_width, s.b_width);
    let qx = StackedQuantX {
        batches,
        rows,
        k,
        x_stride: s.x_stride,
        x_fmt: s.x_fmt,
        x_form: s.x_form,
    };
    let qw = StackedQuantW {
        batches,
        n,
        k,
        block,
        first,
        step,
        w_form: s.w_form,
    };
    let mm = StackedI8 {
        batches,
        rows,
        n,
        k,
        o_stride: s.o_stride,
        tile,
        w_form: s.w_form,
    };
    Some(vec![
        Draft::new(qx, [s.x], (batches * rows * k) / 4 + batches * rows).choice(0),
        Draft::new(qw, [s.b_leaf], (batches * n * k) / 4 + batches * n).choice(0),
        Draft::new(mm, [Read::Draft(0), Read::Draft(1)], s.out_len).choice(0),
    ])
}

tessera_lower::rule!("stacked_i8_metal", propose, lacks = LACKS);
