//! Metal 4 MXFP8 and wide BF16 stacked matmul lowering rules.

use crate::stacked_metal::stacked_i8_active;
use crate::{StackedEntry, leak_source, match_stacked, tx_entry};
use std::sync::OnceLock;
use tessera_graph::Order;
use tessera_lower::Backend;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::names;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree,
    plan_target,
};
use tessera_metal_linear::{
    METAL4_SRC, MX8_SRC, MX8_TENSOR_SRC, cast_draft, dequant_draft, reduce_mode_draft,
};

const LACKS: &[Backend] = Backend::Metal.others();
const MX_DIRECT_MAX_ROWS: usize = 48;
const STACKED_MX_METAL: &str = include_str!("stacked_mx.metal");

fn st_mx_tx_src() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    leak_source(
        &TEXT,
        &[METAL4_SRC, MX8_SRC, MX8_TENSOR_SRC, STACKED_MX_METAL],
    )
}

fn st_mx_src() -> &'static str {
    static TEXT: OnceLock<&'static str> = OnceLock::new();
    leak_source(&TEXT, &[MX8_SRC, MX8_TENSOR_SRC, STACKED_MX_METAL])
}

tessera_lower::knob_table! {
    kernel "stacked_mx_metal" as StackedMxTune;
    mx_direct_max_rows = MX_DIRECT_MAX_ROWS, knob 1..=256;
    mx_direct_max_rows = 8, chip "applegpu_g17d";
    mx_direct_mode, knob 0..=3, dynamic;
    mx_tx_max_rows = 0, knob 0..=256;
    mx_tx_max_rows = 96, chip "applegpu_g17d";
    mx_tx_splits, knob 1..=8, dynamic;
    mx_tx_pipe, knob 0..=3, unset;
    mx_tx_bm32, knob 0..=1, dynamic;
    tx_short_max_rows = 48, knob 1..=256;
    tx_short_max_rows = 32, chip "applegpu_g17d";
    tx_tile_mode = 0, knob 0..=2;
    tx_tile_mode = 2, chip "applegpu_g17d";
}

const ST_MX: [&str; 8] =
    names!(["st_mx_m"] "1_c2" "2_c2" "3_c2" "4_c2" "5_c2" "6_c2" "7_c2" "8_c2");
const TX_BF: [[&str; 2]; 4] = [
    ["st_tx_nt_bf16_128x128_8sg", "st_tx_t_bf16_128x128_8sg"],
    ["st_tx_nt_bf16_64x128", "st_tx_t_bf16_64x128"],
    ["st_tx_nt_bf16_32x64", "st_tx_t_bf16_32x64"],
    ["st_tx_nt_bf16", "st_tx_t_bf16"],
];

fn mx_b32_tile(rows: usize, long_k: bool, bm32: bool) -> StackedEntry {
    if bm32 && rows > 32 {
        return tx_entry("st_tx_nt_mx8_32x64_b32", 128, 10_240, 32, 64);
    }
    let (name, tm, sm) = match rows {
        ..=8 => ("st_tx_nt_mx8_8x64_b32s", 8, 11_520),
        9..=16 => ("st_tx_nt_mx8_16x64_b32s", 16, 10_240),
        17..=24 => ("st_tx_nt_mx8_24x64_b32s", 24, 11_264),
        25..=32 => ("st_tx_nt_mx8_32x64_b32", 32, 10_240),
        33..=40 if long_k => ("st_tx_nt_mx8_40x64_b32_4sg", 40, 10_240),
        33..=40 => ("st_tx_nt_mx8_40x64_b32", 40, 8_192),
        41..=48 if long_k => ("st_tx_nt_mx8_48x64_b32_4sg", 48, 10_240),
        41..=48 => ("st_tx_nt_mx8_48x64_b32", 48, 8_192),
        49..=64 => ("st_tx_nt_mx8_64x64_b32", 64, 10_240),
        65..=72 => ("st_tx_nt_mx8_72x64_b32", 72, 10_240),
        73..=80 => ("st_tx_nt_mx8_80x64_b32", 80, 10_240),
        _ => ("st_tx_nt_mx8_96x64_b32", 96, 10_240),
    };
    tx_entry(name, 128, sm, tm, 64)
}

fn tx_wide(k: &MetalStackedMx) -> bool {
    k.x_form.name() == "bf16"
        && k.rows >= 64
        && k.n >= 128
        && k.batches * k.rows.div_ceil(64) * k.n.div_ceil(128) >= 128
}

/// The F32-input tile, if full tiles alone fill the GPU.
fn tx_full(k: &MetalStackedMx) -> Option<StackedEntry> {
    let (tile_m, tile_n) = (128usize, 256usize);
    let spans = [
        tile_m.saturating_mul(k.x_stride[1]),
        tile_m.saturating_mul(k.o_stride[1]),
        tile_n.saturating_mul(k.step),
    ];
    (k.tx_tile_mode == 2
        && k.x_form.name() == "f32"
        && k.w_form.name() == "bf16"
        && !k.swapped
        && k.rows.is_multiple_of(tile_m)
        && k.n.is_multiple_of(tile_n)
        && k.batches * (k.rows / tile_m) * (k.n / tile_n) >= 128
        && spans.iter().all(|&s| i32::try_from(s).is_ok()))
    .then_some(tx_entry("st_tx_nt_f32x_128x256", 512, 0, tile_m, tile_n))
}

fn tx_wide_128(k: &MetalStackedMx) -> bool {
    k.tx_tile_mode >= 1
        && k.x_form.name() == "bf16"
        && k.rows >= 128
        && k.n >= 128
        && k.batches * k.rows.div_ceil(128) * k.n.div_ceil(128) >= 128
        && i32::try_from(128usize.saturating_mul(k.x_stride[1])).is_ok()
        && i32::try_from(128usize.saturating_mul(k.o_stride[1])).is_ok()
}

fn mx_b64_tile(rows: usize, bm32: bool) -> StackedEntry {
    if bm32 && rows > 32 {
        return tx_entry("st_tx_nt_mx8_32x32_b64s", 128, 16_384, 32, 32);
    }
    let (name, th, sm, tm) = match rows {
        ..=8 => ("st_tx_nt_mx8_8x32_b64s", 128, 10_240, 8),
        9..=16 => ("st_tx_nt_mx8_16x32_b64s", 128, 12_288, 16),
        17..=24 => ("st_tx_nt_mx8_24x32_b64s", 128, 14_336, 24),
        25..=32 => ("st_tx_nt_mx8_32x32_b64s", 128, 16_384, 32),
        33..=40 => ("st_tx_nt_mx8_40x32_b64", 64, 8_192, 40),
        41..=48 => ("st_tx_nt_mx8_48x32_b64", 64, 8_192, 48),
        49..=64 => ("st_tx_nt_mx8_64x32_b64", 64, 8_192, 64),
        65..=72 => ("st_tx_nt_mx8_72x32_b64", 64, 8_192, 72),
        73..=80 => ("st_tx_nt_mx8_80x32_b64", 64, 8_192, 80),
        _ => ("st_tx_nt_mx8_96x32_b64", 64, 8_192, 96),
    };
    tx_entry(name, th, sm, tm, 32)
}

fn pick_entry(k: &MetalStackedMx) -> StackedEntry {
    if k.w_form.name() == "mxfp8" {
        if k.tensor {
            if k.mx_tx_pipe >= 3 {
                return mx_b64_tile(k.rows, k.mx_tx_bm32);
            }
            if k.mx_tx_pipe >= 2 {
                return mx_b32_tile(k.rows, (k.k / 32).div_ceil(k.splits) > 64, k.mx_tx_bm32);
            }
            if k.mx_tx_pipe != 0 && k.splits > 1 && (33..=48).contains(&k.rows) {
                return tx_entry("st_tx_nt_mx8_48x64_ks2_se", 128, 16_384, 48, 64);
            }
            let short = k.rows <= 32;
            let name = match (short, k.splits > 1) {
                (true, true) => "st_tx_nt_mx8_32x64_ks2",
                (true, false) => "st_tx_nt_mx8_32x64",
                (false, true) => "st_tx_nt_mx8_64x64_ks2",
                (false, false) => "st_tx_nt_mx8_64x64",
            };
            return tx_entry(name, 128, 16_384, if short { 32 } else { 64 }, 64);
        }
        if k.mx_direct_mode != 0 {
            let mut e = if k.mx_direct_mode == 2 {
                tx_entry("st_mx_mma_n16", 128, 12_288, 8, 16)
            } else {
                tx_entry("st_mx_mma_n8", 128, 8_192, 8, 8)
            };
            e.tile = true;
            return e;
        }
        let mt = k.rows.min(8);
        let (name, nc) = if mt == 1 && k.batches * k.n < 2048 {
            ("st_mx_m1_c1", 1)
        } else {
            (ST_MX[mt - 1], 2)
        };
        return tx_entry(name, 128, 0, mt, 4 * nc);
    }
    if let Some(full) = tx_full(k) {
        return full;
    }
    let sw = usize::from(k.swapped);
    let (i, tm, tn, th) = if tx_wide_128(k) {
        (0, 128, 128, 256)
    } else if tx_wide(k) {
        (1, 64, 128, 128)
    } else if k.rows <= k.tx_short_max_rows {
        (2, 32, 64, 128)
    } else {
        (3, 64, 64, 128)
    };
    tx_entry(TX_BF[i][sw], th, 0, tm, tn)
}

/// Metal 4 MXFP8 and wide BF16 stacked matmul kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = self.w_form.suffixed(if self.swapped { "stacked_mx_metal_t" } else { "stacked_mx_metal" }),
    order = Order::PerConfig,
    sizes = [
        self.batches, self.rows, self.n, self.k, self.x_stride[0], self.x_stride[1],
        self.o_stride[0], self.o_stride[1], usize::from(self.tensor) + 1, self.splits,
    ],
    work = self.batches * self.rows * self.n * self.k,
    needs = pick_entry(self).needs(self.tensor),
    accepts = mx_accepts,
    emits = form.name() == self.out_form.name(),
    source = Source::metal(if self.tensor { st_mx_tx_src() } else { st_mx_src() }, pick_entry(self).name),
    launches = mx_launches, load = mx_load,
    load_key = tessera_lower::load_key((
        self.batches, self.rows, self.n, self.k, self.x_stride, self.o_stride,
        (self.swapped, self.tensor, self.raw_x_bf16, self.raw_bf16, self.tx_tile_mode, self.tx_short_max_rows, self.splits, self.mx_tx_pipe, self.mx_tx_bm32, self.mx_direct_mode),
        (self.x_form.name(), self.w_form.name(), self.out_form.name()),
    )),
    unproven,
)]
struct MetalStackedMx {
    batches: usize,
    rows: usize,
    n: usize,
    k: usize,
    block: usize,
    first: usize,
    step: usize,
    x_stride: [usize; 2],
    o_stride: [usize; 2],
    swapped: bool,
    tensor: bool,
    raw_x_bf16: bool,
    raw_bf16: bool,
    tx_tile_mode: usize,
    tx_short_max_rows: usize,
    splits: usize,
    mx_tx_pipe: usize,
    mx_tx_bm32: bool,
    mx_direct_mode: u8,
    x_fmt: usize,
    out_fmt: usize,
    x_form: &'static dyn Stored,
    w_form: &'static dyn Stored,
    out_form: &'static dyn Stored,
}

fn mx_accepts(k: &MetalStackedMx, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => (k.raw_x_bf16 && form.name() == "f32") || form.name() == k.x_form.name(),
        1 => (k.raw_bf16 && form.name() == "f32") || form.name() == k.w_form.name(),
        _ => false,
    }
}

fn mx_load(k: &MetalStackedMx, _: usize) -> Option<Load> {
    let e = pick_entry(k);
    let r_tiles = k.rows.div_ceil(e.tile_m);
    let n_tiles = k.n.div_ceil(e.tile_n);
    let groups = k.batches * r_tiles * n_tiles * k.splits;
    let mx = k.w_form.name() == "mxfp8";
    let mx_direct = mx && !k.tensor;
    let mx_mma = mx_direct && k.mx_direct_mode != 0;
    let mx_bf = mx && k.tensor && k.mx_tx_pipe >= 2;
    let k_step = match (mx_mma, mx_direct, mx_bf && k.mx_tx_pipe == 2, k.tensor) {
        (true, ..) => 128,
        (_, true, ..) => 256,
        (_, _, true, _) => 32,
        (_, _, _, true) => 64,
        _ => 32,
    };
    let w_reads = k.w_form.bytes(k.batches * k.n * k.k) * if mx_direct { r_tiles } else { 1 };
    let x_reads = if mx && k.tensor && k.raw_x_bf16 {
        2 * k.batches * k.rows * k.k
    } else {
        k.x_form.bytes(k.batches * k.rows * k.k)
    };
    let mut load = Load {
        threads: groups * e.threads,
        group: e.threads,
        trips: k.k.div_ceil(k_step).div_ceil(k.splits) as f64,
        reads: vec![x_reads as f64, w_reads as f64],
        written: k.out_form.bytes(k.batches * k.rows * k.n * k.splits) as f64,
        flight: 512.0,
        group_bytes: e.smem as f64,
        ..Load::default()
    };
    if mx_direct {
        load.trip.fresh = 1.0;
    }
    if k.tensor {
        let slow_f32 = !mx_bf && k.x_form.name() == "f32" && e.tile_n < 256;
        load.trip.tensor_flops = e.tensor_flops(k_step, slow_f32);
    } else if e.tile {
        let tk = if mx_mma { k_step } else { 32 };
        load.trip.tile_flops = (2 * e.tile_m * e.tile_n * tk / e.threads) as f64;
    }
    Some(load)
}

fn mx_launches(k: &MetalStackedMx, step: &Step) -> Vec<Launch> {
    let dims = [k.batches, k.rows, k.n, k.k, k.block, k.first, k.step];
    let flags = k.x_fmt | (k.out_fmt << 2);
    vec![pick_entry(k).launch(step, dims, flags, (k.x_stride, k.o_stride), k.splits)]
}

/// Casts strided F32 stacked activations to padded contiguous BF16.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "st_cast_bf16_pad", order = Order::PerConfig,
    sizes = [self.batches, self.rows, self.pad_m, self.k, self.x_stride[0], self.x_stride[1]],
    work = self.batches * self.pad_m * self.k,
    needs = Needs { msl_bfloat: true, tensor_ops: true, ..Needs::metal(128, 0) },
    accepts = form.name() == "f32", emits = form.name() == "f32",
    source = Source::metal(st_mx_tx_src(), "st_cast_bf16_pad"),
    launches = st_cast_launches, load = st_cast_load,
    load_key = tessera_lower::load_key((self.batches, self.rows, self.pad_m, self.k, self.x_stride)),
    shared, unproven,
)]
struct StackedCastPad {
    batches: usize,
    rows: usize,
    pad_m: usize,
    k: usize,
    x_stride: [usize; 2],
}

fn st_cast_load(c: &StackedCastPad, _: usize) -> Option<Load> {
    let rows = c.batches * c.pad_m;
    Some(Load {
        threads: c.k.div_ceil(1024).max(1) * rows * 128,
        group: 128,
        trips: 2.0,
        reads: vec![(4 * c.batches * c.rows * c.k) as f64],
        written: (2 * rows * c.k) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn st_cast_launches(c: &StackedCastPad, step: &Step) -> Vec<Launch> {
    let ([s0, s1], mut args) = (c.x_stride, vec![step.read(0), step.out()]);
    args.extend([c.batches, c.rows, c.pad_m, c.k, s0, s1].map(Arg::count));
    let shape = Shape::grid((c.k.div_ceil(1024).max(1), c.batches * c.pad_m), 128);
    vec![Launch { args, shape }]
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let s = match_stacked(tree, at)?;
    let (batches, rows, n, k) = (s.batches, s.rows, s.n, s.k);
    let dims = [batches, rows, n, k, s.b_rows, s.b_first, s.b_width];
    let forms = [s.x_form, s.leaf_form, s.out_form];
    if stacked_i8_active(
        tree,
        s.mm_t,
        dims,
        s.swapped,
        (s.x_stride, s.o_stride),
        forms,
    ) {
        return None;
    }
    let tune = StackedMxTune::at(&tree.knobs, plan_target(tree, rows));
    let x_is_f32 = s.x_form.name() == F32_FORM.name();
    let x_is_bf16 = s.x_form.name() == BF16_FORM.name();
    let g17d = tree.chip == "applegpu_g17d";
    let narrow_mx = g17d
        && n <= 256
        && (512..1024).contains(&k)
        && k.is_multiple_of(64)
        && batches.saturating_mul(n).saturating_mul(k) >= 1_048_576;
    let explicit_pipe = tune.mx_tx_pipe();
    let mx_pipe = explicit_pipe.unwrap_or(if g17d {
        if narrow_mx { 3 } else { 2 }
    } else {
        0
    });
    let mx_bm32 = tune.mx_tx_bm32(|| usize::from(narrow_mx && explicit_pipe.is_none())) != 0;
    let direct_mode = if s.mx && s.b_width.is_multiple_of(32) {
        match tune.mx_direct_mode(|| usize::from(g17d && (5..=8).contains(&rows))) {
            m @ (1 | 2) if rows >= 5 => m as u8,
            3 => 1,
            _ => 0,
        }
    } else {
        0
    };
    let kernel = MetalStackedMx {
        batches,
        rows,
        n,
        k,
        block: s.b_rows * s.b_width,
        first: s.b_first * s.b_width,
        step: s.b_width,
        x_stride: s.x_stride,
        o_stride: s.o_stride,
        swapped: s.swapped,
        tensor: false,
        raw_x_bf16: false,
        raw_bf16: false,
        tx_tile_mode: tune.tx_tile_mode(),
        tx_short_max_rows: tune.tx_short_max_rows(),
        splits: 1,
        mx_tx_pipe: mx_pipe,
        mx_tx_bm32: false,
        mx_direct_mode: direct_mode,
        x_fmt: s.x_fmt,
        out_fmt: s.out_fmt,
        x_form: s.x_form,
        w_form: s.w_form,
        out_form: s.out_form,
    };
    let x_elems = tree.elements(s.x);
    let x_rows = batches * rows;
    let x_cast_ok = x_elems.is_multiple_of(x_rows) && u32::try_from(x_elems).is_ok();
    let tx_strides = i32::try_from(96usize.saturating_mul(s.x_stride[1])).is_ok()
        && i32::try_from(k.max(128).saturating_mul(s.b_width)).is_ok()
        && i32::try_from(96usize.saturating_mul(s.o_stride[1])).is_ok();
    if s.mx {
        if s.swapped || !x_is_f32 || s.out_form.name() != "f32" || !k.is_multiple_of(32) {
            return None;
        }
        let mut drafts = Vec::new();
        let mut choice = 0usize;
        let pipe3 = mx_pipe >= 3;
        let wide_mx = batches.saturating_mul(n.div_ceil(64)) >= 4 * tree.units.max(1);
        let big_mx = mx_pipe >= 2
            && (rows <= 64 || k >= 512)
            && ((k >= if pipe3 { 512 } else { 1024 }
                && batches.saturating_mul(n).saturating_mul(k) >= 1_048_576)
                || (k >= 128 && wide_mx));
        let tx_mx_fit = rows > tune.mx_direct_max_rows()
            && rows <= tune.mx_tx_max_rows()
            && ((9..=64).contains(&rows) || big_mx)
            && tree.compute_at(s.mm_t) == Compute::Bf16
            && k.is_multiple_of(64)
            && s.b_width.is_multiple_of(32)
            && n >= 16
            && tx_strides;
        if rows <= tune.mx_direct_max_rows() || (rows <= 8 && !tx_mx_fit) {
            drafts.push(Draft::new(kernel, [s.x, s.b_leaf], s.out_len).choice(choice));
            choice += 1;
        }
        if tx_mx_fit {
            let f32s = big_mx && (rows <= if pipe3 { 32 } else { 24 } || (pipe3 && mx_bm32));
            let bf_pad = !f32s && big_mx && rows <= 96;
            let e = if pipe3 {
                mx_b64_tile(rows, mx_bm32)
            } else {
                mx_b32_tile(rows, false, mx_bm32)
            };
            let splits = if f32s || bf_pad {
                let tiles = batches * rows.div_ceil(e.tile_m) * n.div_ceil(e.tile_n);
                let (goal, t) = (512 * 128 / e.threads, tiles.max(1));
                let raw = if rows <= 8 && tiles <= 320 {
                    goal.div_ceil(t)
                } else {
                    goal / t
                };
                let (k_step, min_st) = if pipe3 { (64, 4) } else { (32, 8) };
                let def = raw.min((k / k_step) / min_st).clamp(1, 8);
                tune.mx_tx_splits(|| def).min(8).min(k / k_step).max(1)
            } else if k >= 128 {
                tune.mx_tx_splits(|| 2).min(2).min(k / 64).max(1)
            } else {
                1
            };
            let mx_tx_pipe = if f32s || bf_pad {
                mx_pipe
            } else {
                mx_pipe.min(1)
            };
            let mut tx_mx = MetalStackedMx {
                tensor: true,
                raw_x_bf16: bf_pad,
                mx_tx_pipe,
                mx_tx_bm32: mx_bm32 && (f32s || bf_pad),
                mx_direct_mode: 0,
                splits,
                ..kernel
            };
            let mm_reads = if bf_pad {
                let pad_m = rows.next_multiple_of(e.tile_m);
                let cast = StackedCastPad {
                    batches,
                    rows,
                    pad_m,
                    k,
                    x_stride: s.x_stride,
                };
                tx_mx.x_stride = [pad_m * k, k];
                drafts.push(Draft::new(cast, [s.x], (batches * pad_m * k) / 2).choice(choice));
                [Read::Draft(0), Read::Node(s.b_leaf)]
            } else {
                [Read::Node(s.x), Read::Node(s.b_leaf)]
            };
            drafts.push(Draft::new(tx_mx, mm_reads, splits * s.out_len).choice(choice));
            if splits > 1 {
                let src = Read::Draft(usize::from(bf_pad));
                let d = reduce_mode_draft([batches * rows, n, splits], src, (0, 0.0), 0, false);
                drafts.push(d.choice(choice));
            }
            choice += 1;
        }
        let fit = rows > 8
            && !tx_mx_fit
            && tree.compute_at(s.mm_t) == Compute::Bf16
            && s.b_first == 0
            && s.b_rows == n
            && s.b_width == k
            && n >= 16
            && x_cast_ok
            && tx_strides;
        if fit && let Some(deq) = dequant_draft(s.leaf_form, batches * n, k, Read::Node(s.b_leaf)) {
            let deq = deq.choice(choice);
            let tx = MetalStackedMx {
                tensor: true,
                raw_x_bf16: true,
                raw_bf16: true,
                x_fmt: 1,
                x_form: BF16_FORM,
                w_form: BF16_FORM,
                block: n * k,
                first: 0,
                step: k,
                ..kernel
            };
            let direct = MetalStackedMx {
                raw_x_bf16: false,
                x_fmt: s.x_fmt,
                x_form: s.x_form,
                ..tx
            };
            if tx_full(&direct).is_some() {
                drafts.push(deq);
                drafts.push(
                    Draft::new(direct, [Read::Node(s.x), Read::Draft(0)], s.out_len).choice(choice),
                );
                return Some(drafts);
            }
            drafts.push(cast_draft(x_rows, x_elems / x_rows, 1, Read::Node(s.x)).choice(choice));
            drafts.push(deq);
            drafts.push(Draft::new(tx, [Read::Draft(0), Read::Draft(1)], s.out_len).choice(choice));
        }
        return (!drafts.is_empty()).then_some(drafts);
    }
    let tx_ok = tree.compute_at(s.mm_t) == Compute::Bf16
        && rows >= 32
        && n >= 16
        && k >= 32
        && k.is_multiple_of(8)
        && (x_is_f32 || x_is_bf16)
        && s.w_form.name() == BF16_FORM.name()
        && s.out_form.name() == F32_FORM.name()
        && tx_strides;
    if !tx_ok {
        return None;
    }
    let tx = MetalStackedMx {
        tensor: true,
        ..kernel
    };
    let mut drafts =
        vec![Draft::new(tx, [Read::Node(s.x), Read::Node(s.b_leaf)], s.out_len).choice(0)];
    if x_is_f32 && x_cast_ok {
        let tx_bf = MetalStackedMx {
            tensor: true,
            raw_x_bf16: true,
            x_fmt: 1,
            x_form: BF16_FORM,
            ..kernel
        };
        drafts.push(cast_draft(x_rows, x_elems / x_rows, 1, Read::Node(s.x)).choice(1));
        drafts.push(Draft::new(tx_bf, [Read::Draft(0), Read::Node(s.b_leaf)], s.out_len).choice(1));
    }
    Some(drafts)
}

tessera_lower::rule!("stacked_mx_metal", propose, lacks = LACKS);
