//! RDNA 3/3.5/4 ROCm WMMA GEMM rule.

use crate::plan_target;
use tessera_device::epilogue::{has_bias2, has_other, rocm_o_bf16};
use tessera_device::{cuda_prefixed, f32_only, rocm_rule};
use tessera_device_linear::{LOCAL, mm_draft};
use tessera_graph::Order;
use tessera_linear::io::{
    RocmSource, THREADS, epi_accepts, pick_divisor, push_epi_reads, rocm_needs, weight_x_accepts,
};
use tessera_linear::{MatmulBase, MmDims, check_mm_base, match_epi_site};
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Read, Shape, Source, Step, T, Tree};

const ROCM_MM: &str = include_str!("mm.cu");
const ROCM_MM_IU8: &str = include_str!("iu8.cu");
const MM_COMMON: (&str, &str) = ("mm_common.cuh", include_str!("mm_common.cuh"));
const MM_LOCAL: &[(&str, &str)] = &[
    LOCAL[0],
    MM_COMMON,
    ("gfx12.cuh", include_str!("gfx12.cuh")),
];
const MM_IU8_LOCAL: &[(&str, &str)] = &[LOCAL[0], MM_COMMON];
const MM_THREADS: usize = 128;

tessera_device::device_module!(pub(crate) rocm_mm_source = Rocm("rocm_mm.kernel", ROCM_MM, MM_LOCAL));
tessera_device::device_module!(rocm_mm_iu8 = Rocm("rocm_mm_iu8.kernel", ROCM_MM_IU8, MM_IU8_LOCAL));

tessera_registry::knob_table! {
    kernel "rocm_mm";
    splits = 0, knob 0..=16;
    mv_max_groups = 160, knob 40..=65535;
    nt_min_elems = 0, knob 0..=67_108_864;
    wide_n_min = 8192, knob 512..=32_768;
    db_min_k = 0, knob 0..=16_384;
    waves_per_eu, knob 1..=16, unset;
    reduce_waves_per_eu, knob 1..=16, unset;
}

fn mm_text(
    base: &'static str,
    waves: Option<usize>,
    red_waves: Option<usize>,
    nt_min: Option<usize>,
) -> &'static str {
    let defs = [
        waves.map(|v| ("ROCM_MM_WAVES", v)),
        red_waves.map(|v| ("ROCM_MM_RED_WAVES", v)),
        nt_min.map(|v| ("ROCM_MM_NT_MIN_ELEMS", v)),
    ];
    cuda_prefixed(base, defs.into_iter().flatten())
}

macro_rules! mm_tile_entry {
    ($pre:literal, $bm:expr, $bn:expr, $split:expr) => {
        match ($bm, $bn, $split) {
            (16, _, false) => concat!($pre, "_r16"),
            (16, _, true) => concat!($pre, "_r16_sk"),
            (32, _, false) => concat!($pre, "_r32"),
            (32, _, true) => concat!($pre, "_r32_sk"),
            (64, 64, false) => concat!($pre, "_r64"),
            (64, 64, true) => concat!($pre, "_r64_sk"),
            (64, _, false) => concat!($pre, "_r64x128"),
            (64, _, true) => concat!($pre, "_r64x128_sk"),
            (_, _, false) => concat!($pre, "_r128"),
            (_, _, true) => concat!($pre, "_r128_sk"),
        }
    };
}

/// Double-buffered BF16 tiles: wide N and long K.
fn bf16_db(bm: usize, bn: usize, k: usize, db_min_k: usize) -> bool {
    (bm == 64 && bn > 64 && k >= 1024) || (bm >= 128 && bn == 128 && db_min_k > 0 && k >= db_min_k)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum RocmMmForm {
    Bf16,
    F32,
    Int4,
    Q4_0,
    Mxfp8,
}

impl RocmMmForm {
    fn entry(self, bm: usize, bn: usize, k: usize, db_min_k: usize, split: bool) -> &'static str {
        match self {
            RocmMmForm::Bf16 if bm == 128 && bn == 256 => {
                if split {
                    "rocm_mm_bf16_r128x256_sk"
                } else {
                    "rocm_mm_bf16_r128x256"
                }
            }
            RocmMmForm::Bf16 if bf16_db(bm, bn, k, db_min_k) => match (bm, split) {
                (64, false) => "rocm_mm_bf16_r64x128_db",
                (64, true) => "rocm_mm_bf16_r64x128_db_sk",
                (_, false) => "rocm_mm_bf16_r128_db",
                (_, true) => "rocm_mm_bf16_r128_db_sk",
            },
            RocmMmForm::Bf16 => mm_tile_entry!("rocm_mm_bf16", bm, bn, split),
            RocmMmForm::F32 => self.name(split),
            RocmMmForm::Int4 => mm_tile_entry!("rocm_mm_int4", bm, bn, split),
            RocmMmForm::Q4_0 => mm_tile_entry!("rocm_mm_q4_0", bm, bn, split),
            RocmMmForm::Mxfp8 => mm_tile_entry!("rocm_mm_mxfp8", bm, bn, split),
        }
    }

    fn name(self, split: bool) -> &'static str {
        match (self, split) {
            (RocmMmForm::Bf16, false) => "rocm_mm_bf16",
            (RocmMmForm::Bf16, true) => "rocm_mm_bf16_sk",
            (RocmMmForm::F32, false) => "rocm_mm_f32",
            (RocmMmForm::F32, true) => "rocm_mm_f32_sk",
            (RocmMmForm::Int4, false) => "rocm_mm_int4_g32",
            (RocmMmForm::Int4, true) => "rocm_mm_int4_g32_sk",
            (RocmMmForm::Q4_0, false) => "rocm_mm_q4_0",
            (RocmMmForm::Q4_0, true) => "rocm_mm_q4_0_sk",
            (RocmMmForm::Mxfp8, false) => "rocm_mm_mxfp8",
            (RocmMmForm::Mxfp8, true) => "rocm_mm_mxfp8_sk",
        }
    }

    fn smem(self, bm: usize, bn: usize, k: usize, db_min_k: usize, rdna4: bool) -> usize {
        if self == RocmMmForm::Mxfp8 && rdna4 {
            return 144 * (bm + bn);
        }
        if self == RocmMmForm::Bf16 && bm == 128 && bn == 256 {
            return 48 * 1024;
        }
        if self == RocmMmForm::Bf16 && bf16_db(bm, bn, k, db_min_k) {
            return if bm == 64 { 48 * 1024 } else { 64 * 1024 };
        }
        match (self, bm, bn) {
            (RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0, 16, _) => 20 * 1024,
            (RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0, 32, _) => 24 * 1024,
            (RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0, 64, 64) => 16 * 1024,
            (RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0, 64, _) => 24 * 1024,
            (RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0, _, _) => 32 * 1024,
            (RocmMmForm::F32, _, _) => 9 * 1024,
            (RocmMmForm::Mxfp8, 64, 128) => 18 * 1024,
            (_, 16, _) => 10 * 1024,
            (_, 64, _) => 12 * 1024,
            (_, _, _) => 22 * 1024,
        }
    }
}

fn use_iu8(rdna4: bool, kind: RocmMmForm, m: usize, k: usize) -> bool {
    rdna4 && matches!(kind, RocmMmForm::Int4 | RocmMmForm::Q4_0) && m >= 64 && k.is_multiple_of(256)
}

fn q8_buf_len(m: usize, k: usize) -> usize {
    m * (k / 4) + m * (k / 256)
}

/// Quantizes activations into planar G=256 Q8_0 blocks.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "rocm_quant_q8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = quant_q8_accepts,
    emits = f32_only,
    needs = rocm_needs(0, THREADS, true),
    order = Order::PerConfig,
    source = Source::rocm(rocm_mm_iu8(), "rocm_quant_q8"),
    launches = quant_q8_launches,
    shape = Shape::grid(
        (self.k / 256, self.m.div_ceil(8)),
        THREADS,
    ),
    load = quant_q8_load,
    load_key = tessera_lower::load_key((self.m, self.k)),
    shared,
    unproven,
)]
struct RocmQuantQ8 {
    m: usize,
    k: usize,
}

fn quant_q8_accepts(_: &RocmQuantQ8, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn quant_q8_launches(q: &RocmQuantQ8, step: &Step) -> Vec<Launch> {
    let shape = q.shape().expect("a grid");
    let args = vec![step.read(0), step.out(), Arg::count(q.m), Arg::count(q.k)];
    vec![Launch { args, shape }]
}

fn quant_q8_load(q: &RocmQuantQ8, _: usize) -> Option<Load> {
    let across = q.k / 256;
    let down = q.m.div_ceil(8);
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips: 1.0,
        reads: vec![(4 * q.m * q.k) as f64],
        written: (4 * q8_buf_len(q.m, q.k)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prepend_prep(prep: Draft, mut drafts: Vec<Draft>) -> Vec<Draft> {
    for d in &mut drafts {
        for r in &mut d.reads {
            if let Read::Draft(i) = r {
                *i += 1;
            }
        }
    }
    drafts[0].reads[0] = Read::Draft(0);
    drafts.insert(0, prep);
    drafts
}

/// RDNA 3/3.5/4 WMMA GEMM and multi-row BF16 GEMV kernel.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = mm_name(self.kind, self.m, self.ks > 1),
    sizes = [self.m, self.n, self.k],
    work = self.m * self.n * self.k,
    accepts = mm_accepts,
    emits = f32_only,
    needs = rocm_needs(
        mm_smem(self.kind, self.m, self.n, self.k, self.wide_n_min, self.db_min_k, self.iu8, self.rdna4),
        mm_threads(self.kind, self.m, self.n, self.k, self.wide_n_min),
        !is_bf16_mv(self.kind, self.m)
            && !is_bf16_narrow_n(self.kind, self.m, self.n, self.k)
            && self.kind != RocmMmForm::F32,
    ),
    order = Order::PerConfig,
    source = Source::rocm(
        mm_text(
            if self.iu8 { rocm_mm_iu8() } else { rocm_mm_source() },
            self.min_blocks,
            None,
            (self.nt_min_elems != 0).then_some(self.nt_min_elems),
        ),
        mm_entry(self.kind, self.m, self.n, self.k, self.wide_n_min, self.db_min_k, self.ks > 1, self.iu8),
    ),
    launches = mm_launches,
    shape = Shape::grid(
        mm_grid(self.kind, self.m, self.n, self.k, self.ks, self.mv_cap, self.wide_n_min),
        mm_threads(self.kind, self.m, self.n, self.k, self.wide_n_min),
    ),
    load = mm_load,
    load_key = tessera_lower::load_key((
        self.m, self.n, self.k, self.ks, self.mode, self.kind, self.form.name(),
        self.iu8, self.rdna4, self.mv_cap, self.wide_n_min, self.db_min_k,
    )),
    unproven,
)]
struct RocmMm {
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mv_cap: usize,
    nt_min_elems: usize,
    wide_n_min: usize,
    db_min_k: usize,
    mode: u32,
    kind: RocmMmForm,
    form: &'static dyn Stored,
    min_blocks: Option<usize>,
    iu8: bool,
    rdna4: bool,
}

fn is_bf16_mv(kind: RocmMmForm, m: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m <= 4
}

fn is_bf16_narrow_n(kind: RocmMmForm, m: usize, n: usize, k: usize) -> bool {
    matches!(kind, RocmMmForm::Bf16) && m > 4 && n <= 4 && k >= 256
}

/// Cooperative MV layout for `(n, k)`: `(cols_per_group, groups_per_wg, warps_per_group, threads)`.
fn mv_cfg(n: usize, k: usize) -> (usize, usize, usize, usize) {
    if k >= 2048 && n > 256 {
        (4, 1, 8, THREADS)
    } else if k >= 2048 {
        (1, 1, 8, THREADS)
    } else if k >= 1024 {
        (1, 1, 4, MM_THREADS)
    } else if k >= 512 {
        (1, 2, 2, MM_THREADS)
    } else {
        (1, 4, 1, MM_THREADS)
    }
}

macro_rules! mv_entries {
    ($pre:literal) => {
        [
            [concat!($pre, "_w1"), concat!($pre, "_w1_sk")],
            [concat!($pre, "_w2"), concat!($pre, "_w2_sk")],
            [concat!($pre, "_w4"), concat!($pre, "_w4_sk")],
            [concat!($pre, "_w8"), concat!($pre, "_w8_sk")],
            [concat!($pre, "_w8r4"), concat!($pre, "_w8r4_sk")],
        ]
    };
}

const MV_ENTRIES: [[[[&str; 2]; 5]; 1]; 3] = [
    [mv_entries!("rocm_mm_bf16_mv2")],
    [mv_entries!("rocm_mm_bf16_mv3")],
    [mv_entries!("rocm_mm_bf16_mv4")],
];

#[allow(clippy::too_many_arguments)]
fn mm_entry(
    kind: RocmMmForm,
    m: usize,
    n: usize,
    k: usize,
    wide_n_min: usize,
    db_min_k: usize,
    split: bool,
    iu8: bool,
) -> &'static str {
    if is_bf16_narrow_n(kind, m, n, k) {
        return "rocm_mm_bf16_narrow_n";
    }
    if !is_bf16_mv(kind, m) {
        let (bm, bn) = mm_tile(kind, m, n, k, wide_n_min);
        if iu8 {
            return match kind {
                RocmMmForm::Int4 => mm_tile_entry!("rocm_mm_int4_iu8", bm, bn, split),
                RocmMmForm::Q4_0 => mm_tile_entry!("rocm_mm_q4_0_iu8", bm, bn, split),
                _ => unreachable!(),
            };
        }
        return kind.entry(bm, bn, k, db_min_k, split);
    }
    let (rn, _, nw, _) = mv_cfg(n, k);
    let wi = match (nw, rn) {
        (1, _) => 0,
        (2, _) => 1,
        (4, _) => 2,
        (8, 1) => 3,
        _ => 4,
    };
    MV_ENTRIES[m.clamp(2, 4) - 2][0][wi][usize::from(split)]
}

fn mm_name(kind: RocmMmForm, m: usize, split: bool) -> &'static str {
    match (is_bf16_mv(kind, m), split) {
        (true, false) => "rocm_mm_bf16_mv",
        (true, true) => "rocm_mm_bf16_mv_sk",
        (false, _) => kind.name(split),
    }
}

#[allow(clippy::too_many_arguments)]
fn mm_smem(
    kind: RocmMmForm,
    m: usize,
    n: usize,
    k: usize,
    wide_n_min: usize,
    db_min_k: usize,
    iu8: bool,
    rdna4: bool,
) -> usize {
    if is_bf16_narrow_n(kind, m, n, k) {
        4 * 8 * 4
    } else if is_bf16_mv(kind, m) {
        let (rn, g, nw, _) = mv_cfg(n, k);
        if nw > 1 { g * rn * m * nw * 4 } else { 0 }
    } else {
        let (bm, bn) = mm_tile(kind, m, n, k, wide_n_min);
        if iu8 {
            return match (bm, bn) {
                (64, 64) => 9 * 1024,
                (64, _) => 14 * 1024,
                _ => 18 * 1024,
            };
        }
        kind.smem(bm, bn, k, db_min_k, rdna4)
    }
}

fn mm_tile(kind: RocmMmForm, m: usize, n: usize, k: usize, wide_n_min: usize) -> (usize, usize) {
    if kind == RocmMmForm::F32 {
        (32, 32)
    } else if m <= 16 {
        (16, 64)
    } else if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && m <= 32 {
        (32, 64)
    } else if matches!(kind, RocmMmForm::Bf16) {
        if m >= 1024 && n >= wide_n_min && k >= 512 {
            (128, 256)
        } else if m >= 1024 && n >= 1024 && k >= 1024 {
            (128, 128)
        } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if matches!(kind, RocmMmForm::Mxfp8) {
        if m >= 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
            (64, 128)
        } else {
            (64, 64)
        }
    } else if m >= 128 && n >= 128 && m.div_ceil(128) * n.div_ceil(128) >= 32 {
        (128, 128)
    } else if m > 64 && n >= 128 && m.div_ceil(64) * n.div_ceil(128) >= 32 {
        (64, 128)
    } else {
        (64, 64)
    }
}

fn mm_bk(kind: RocmMmForm, bm: usize, iu8: bool, rdna4: bool) -> usize {
    if iu8 {
        256
    } else if matches!(kind, RocmMmForm::Bf16 | RocmMmForm::Int4 | RocmMmForm::Q4_0) && bm <= 32 {
        128
    } else if kind == RocmMmForm::Bf16
        || (rdna4
            && matches!(
                kind,
                RocmMmForm::Int4 | RocmMmForm::Q4_0 | RocmMmForm::Mxfp8
            ))
    {
        64
    } else {
        32
    }
}

fn mm_threads(kind: RocmMmForm, m: usize, n: usize, k: usize, wide_n_min: usize) -> usize {
    if is_bf16_narrow_n(kind, m, n, k) {
        THREADS
    } else if is_bf16_mv(kind, m) {
        mv_cfg(n, k).3
    } else {
        match mm_tile(kind, m, n, k, wide_n_min).1 {
            256 => 512,
            128 => THREADS,
            _ => MM_THREADS,
        }
    }
}

fn mv_cap_for(n: usize, k: usize, mv_cap: usize) -> usize {
    let (rn, _, nw, _) = mv_cfg(n, k);
    if rn > 1 {
        mv_cap
    } else if nw == 8 {
        mv_cap.max(256)
    } else {
        2048
    }
}

fn mm_grid(
    kind: RocmMmForm,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mv_cap: usize,
    wide_n_min: usize,
) -> (usize, usize) {
    if is_bf16_narrow_n(kind, m, n, k) {
        return (m.min(mv_cap), 1);
    }
    if is_bf16_mv(kind, m) {
        let (rn, g, _, _) = mv_cfg(n, k);
        return (n.div_ceil(rn * g).min(mv_cap_for(n, k, mv_cap)) * ks, 1);
    }
    let (bm, bn) = mm_tile(kind, m, n, k, wide_n_min);
    (n.div_ceil(bn) * ks, m.div_ceil(bm))
}

fn mm_accepts(k: &RocmMm, input: usize, form: &dyn Stored) -> bool {
    if k.ks == 1 && input >= 2 {
        return epi_accepts(k.mode, input, 2, rocm_o_bf16(k.mode), form);
    }
    weight_x_accepts(input, false, k.form, form)
}

fn mm_load(k: &RocmMm, _: usize) -> Option<Load> {
    let (across, down) = mm_grid(k.kind, k.m, k.n, k.k, k.ks, k.mv_cap, k.wide_n_min);
    let threads = mm_threads(k.kind, k.m, k.n, k.k, k.wide_n_min);
    let x_bytes = if k.iu8 {
        4 * q8_buf_len(k.m, k.k)
    } else {
        4 * k.m * k.k
    };
    let mut reads = vec![k.form.bytes(k.n * k.k) as f64, x_bytes as f64];
    if k.ks == 1 {
        push_epi_reads(&mut reads, k.mode, rocm_o_bf16(k.mode), k.m, k.n);
    }
    let (step_k, passes) = if is_bf16_narrow_n(k.kind, k.m, k.n, k.k) {
        (2048, k.m.div_ceil(k.m.min(k.mv_cap)))
    } else if is_bf16_mv(k.kind, k.m) {
        let (rn, g, nw, _) = mv_cfg(k.n, k.k);
        let total = k.n.div_ceil(rn * g);
        let cap = mv_cap_for(k.n, k.k, k.mv_cap);
        (nw * 256, total.div_ceil(total.min(cap)))
    } else {
        (
            mm_bk(
                k.kind,
                mm_tile(k.kind, k.m, k.n, k.k, k.wide_n_min).0,
                k.iu8,
                k.rdna4,
            ),
            1,
        )
    };
    let mut load = Load {
        threads: across * down * threads,
        group: threads,
        trips: (k.k.div_ceil(step_k) as f64 / k.ks as f64).max(1.0) * passes as f64,
        reads,
        written: (4 * k.ks * k.m * k.n) as f64,
        flight: 1024.0,
        group_bytes: mm_smem(
            k.kind,
            k.m,
            k.n,
            k.k,
            k.wide_n_min,
            k.db_min_k,
            k.iu8,
            k.rdna4,
        ) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

fn mm_launches(k: &RocmMm, step: &Step) -> Vec<Launch> {
    let opt = |ok, idx| step.read(if k.ks == 1 && ok { idx } else { 0 });
    let mut args = vec![
        step.read(0),
        step.read(1),
        opt(has_other(k.mode), 2),
        opt(has_bias2(k.mode), 3),
        step.out(),
    ];
    args.extend([k.m, k.n, k.k].map(Arg::count));
    args.extend([Arg::value(&k.mode), Arg::count(k.ks)]);
    vec![Launch {
        args,
        shape: k.shape().expect("a grid"),
    }]
}

struct RocmSite {
    x: T,
    w: T,
    m: usize,
    n: usize,
    k: usize,
    ks: usize,
    mv_cap: usize,
    nt_min_elems: usize,
    wide_n_min: usize,
    db_min_k: usize,
    kind: RocmMmForm,
    form: &'static dyn Stored,
    min_blocks: Option<usize>,
    red_min_blocks: Option<usize>,
    iu8: bool,
    rdna4: bool,
}

impl MmDims for RocmSite {
    fn dims(&self) -> (usize, usize) {
        (self.m, self.n)
    }
}

impl RocmSite {
    fn draft(self, mode: u32, other: Option<T>, bias2: Option<T>) -> Vec<Draft> {
        let mm = RocmMm {
            m: self.m,
            n: self.n,
            k: self.k,
            ks: self.ks,
            mv_cap: self.mv_cap,
            nt_min_elems: self.nt_min_elems,
            wide_n_min: self.wide_n_min,
            db_min_k: self.db_min_k,
            mode: if self.ks > 1 { 0 } else { mode },
            kind: self.kind,
            form: self.form,
            min_blocks: self.min_blocks,
            iu8: self.iu8,
            rdna4: self.rdna4,
        };
        let drafts = mm_draft(
            mm,
            [self.m, self.n],
            [self.x, self.w],
            self.ks,
            mode,
            [other, bias2],
            RocmSource(Some(mm_text(
                rocm_mm_source(),
                None,
                self.red_min_blocks,
                None,
            ))),
        );
        if self.iu8 {
            let prep = Draft::new(
                RocmQuantQ8 {
                    m: self.m,
                    k: self.k,
                },
                [Read::Node(self.x)],
                q8_buf_len(self.m, self.k),
            );
            return prepend_prep(prep, drafts);
        }
        drafts
    }
}

fn rocm_mv_ks(n: usize, k: usize) -> usize {
    let (rn, g, nw, _) = mv_cfg(n, k);
    let k8 = k / 8;
    let base = n.div_ceil(rn * g);
    if nw >= 4 && (base >= 40 || k < 32768) {
        return 1;
    }
    if k8 < 128 || base >= 192 {
        return 1;
    }
    let cap = if base >= 64 { 4 } else { 12 }.min(k8 / 32);
    let want = 192usize.div_ceil(base).clamp(1, cap);
    pick_divisor(k8, want, cap)
}

fn rocm_mm_ks(
    kind: RocmMmForm,
    m: usize,
    n: usize,
    k: usize,
    wide_n_min: usize,
    iu8: bool,
    rdna4: bool,
) -> usize {
    if is_bf16_narrow_n(kind, m, n, k) {
        return 1;
    }
    if is_bf16_mv(kind, m) {
        return rocm_mv_ks(n, k);
    }
    let (bm, bn) = mm_tile(kind, m, n, k, wide_n_min);
    let bk = mm_bk(kind, bm, iu8, rdna4);
    let chunks = k.div_ceil(bk);
    let base = n.div_ceil(bn) * m.div_ceil(bm);
    if bk == 256 {
        if chunks < 4 || base >= 32 {
            return 1;
        }
        let cap = if base >= 16 { 4 } else { 8 }.min(chunks / 2);
        let want = 48usize.div_ceil(base).clamp(1, cap);
        return pick_divisor(chunks, want, cap);
    }
    if bk == 128 {
        let (cap, want) = if matches!(kind, RocmMmForm::Int4 | RocmMmForm::Q4_0) {
            if chunks < 8 || base >= 96 {
                return 1;
            }
            let cap = if base < 16 { 10 } else { 5 };
            (cap, 160usize)
        } else if base < 16 && chunks >= 8 {
            (8, 48)
        } else if m <= 8 && base < 64 && chunks >= 32 {
            (4, 160)
        } else {
            return 1;
        };
        let cap = cap.min(chunks / 2);
        return pick_divisor(chunks, want.div_ceil(base).clamp(1, cap), cap);
    }
    let min_chunks = if bk == 64 { 16 } else { 32 };
    let div = if bk == 64 { 2 } else { 4 };
    if matches!(kind, RocmMmForm::Mxfp8) && bm == 16 {
        if chunks < min_chunks || base >= 128 {
            return 1;
        }
        let cap = 4usize.min(chunks / div);
        let want = 160usize.div_ceil(base).clamp(1, cap);
        return pick_divisor(chunks, want, cap);
    }
    if chunks < min_chunks || base >= 32 {
        return 1;
    }
    let cap = if base >= 16 { 4 } else { 8 }.min(chunks / div);
    let want = 48usize.div_ceil(base).clamp(1, cap);
    pick_divisor(chunks, want, cap)
}

fn check_mm(tree: &Tree, mat: T) -> Option<Result<RocmSite, String>> {
    let MatmulBase {
        x,
        w,
        m,
        n,
        k,
        form,
        ..
    } = match check_mm_base(tree, mat, false)? {
        Ok(b) => b,
        Err(e) => return Some(Err(e)),
    };
    let kind = match form.name() {
        "bf16" if (m <= 32 && k.is_multiple_of(8)) || k.is_multiple_of(16) => RocmMmForm::Bf16,
        "bf16" if m <= 32 => return Some(Err(format!("k={k} is not a multiple of 8 for bf16"))),
        "bf16" => return Some(Err(format!("k={k} is not a multiple of 16 for bf16"))),
        "f32" if k.is_multiple_of(4) => RocmMmForm::F32,
        "f32" => return Some(Err(format!("k={k} is not a multiple of 4 for f32"))),
        "int4_g32" if k.is_multiple_of(32) => RocmMmForm::Int4,
        "int4_g32" => return Some(Err(format!("k={k} is not a multiple of 32 for int4_g32"))),
        "q4_0" if k.is_multiple_of(32) => RocmMmForm::Q4_0,
        "q4_0" => return Some(Err(format!("k={k} is not a multiple of 32 for q4_0"))),
        "mxfp8" if k.is_multiple_of(32) => RocmMmForm::Mxfp8,
        "mxfp8" => return Some(Err(format!("k={k} is not a multiple of 32 for mxfp8"))),
        other => {
            return Some(Err(format!(
                "weight form {other} (supports f32, bf16, int4_g32, q4_0, mxfp8)"
            )));
        }
    };
    let rdna4 = tree.chip.starts_with("gfx12");
    let iu8 = use_iu8(rdna4, kind, m, k);
    let tune = Tune::at(&tree.knobs, plan_target(tree, m));
    let wide_n_min = tune.wide_n_min();
    let splits = tune.splits();
    let ks = if splits == 0 {
        rocm_mm_ks(kind, m, n, k, wide_n_min, iu8, rdna4)
    } else if is_bf16_mv(kind, m) {
        pick_divisor(k / 8, splits, splits)
    } else {
        let bk = mm_bk(kind, mm_tile(kind, m, n, k, wide_n_min).0, iu8, rdna4);
        pick_divisor(k.div_ceil(bk), splits, splits)
    };
    Some(Ok(RocmSite {
        x,
        w,
        m,
        n,
        k,
        ks,
        mv_cap: tune.mv_max_groups(),
        nt_min_elems: tune.nt_min_elems(),
        wide_n_min,
        db_min_k: tune.db_min_k(),
        kind,
        form,
        min_blocks: tune.waves_per_eu(),
        red_min_blocks: tune.reduce_waves_per_eu(),
        iu8,
        rdna4,
    }))
}

fn mm_site(tree: &Tree, mat: T) -> Option<RocmSite> {
    check_mm(tree, mat)?.ok()
}

fn propose_rocm_mm(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let (site, epi) = match_epi_site(tree, at, mm_site)?;
    Some(site.draft(epi.mode, epi.other, epi.bias2))
}

fn why_mm(tree: &Tree, at: T) -> Option<String> {
    check_mm(tree, at)?.err()
}

rocm_rule!("rocm_mm", propose_rocm_mm, why = why_mm);
