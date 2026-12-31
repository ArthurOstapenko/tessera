//! Fused MXFP4 gate+up+SwiGLU and down+mix CUDA decode rules.

mod zskip;

use tessera_cuda_mx4::{match_mix, match_mx4_pick_any, match_swiglu_pair};
use tessera_device::trellis_form::{PickGroup, PickGroupBackend};
use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
use tessera_device_linear::picked_group::{GRP_BM, HEADER, SORT_SMEM, SORT_THREADS, tile_layout};
use tessera_graph::Order;
use tessera_lower::form::{Load as Stored, writable};
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Needs, Ops, Read, Shape, Source, Step, T, Tree,
    load_key, plan_target,
};

const KERNEL: &str = concat!(
    include_str!("picked_mx4.cu"),
    "\n",
    include_str!("picked_mx4/zskip.cuh"),
    "\n",
    include_str!("picked_mx4/gu_nar.cuh"),
);
const PMX4_LOCAL: &[(&str, &str)] = &[
    ("picked_mx4_tc.cuh", include_str!("picked_mx4_tc.cuh")),
    (
        "picked_mx4_planar.cuh",
        include_str!("picked_mx4_planar.cuh"),
    ),
    (
        "picked_mx4/grp_tc.cuh",
        include_str!("picked_mx4/grp_tc.cuh"),
    ),
    (
        "picked_mx4/compact_scales.cuh",
        include_str!("picked_mx4/compact_scales.cuh"),
    ),
    HEADER,
];
const WARPS: usize = 4;
const THREADS: usize = WARPS * 32;
const GU_TC_THREADS: usize = 64;
const GU_SMEM: usize = WARPS * 272 * 4;
const DMIX_COLS: usize = WARPS * 2;
const DMIX_SMEM: usize = WARPS * 164 * 4;
const DMIX_K32_SMEM: usize = (WARPS * 272 + WARPS * 2) * 4;
const DGRP_K32_SMEM: usize = (WARPS * 272 + 4 * 64 + 16) * 4;
const TC_BM: usize = 16;
const BF16_TC_BM: usize = 32;
const GRP_SMEM: usize = (WARPS * 272 + 4 * 16 + 16) * 4;
const GU_BF16_TC_SMEM: usize = 16 * 512 * 2 + WARPS * 16 * 8 * 16;
const GU_TC_SMEM: usize = 2 * 16 * 68 * 4 * 2 + 2 * 16 * 64 * 2 + 16 * 12;
const DGRP_BN128_THREADS: usize = 256;
const DGRP_BN128_W_SMEM: usize = 8 * 16 * 18 * 17;
const DGRP_BF16_TC_SMEM: usize = 8 * 584 * 2 + DGRP_BN128_W_SMEM + 32 * 8;
const DGRP_BF16_TC_K8_SMEM: usize = 32 * 256 * 2 + 8 * 16 * 8 * 16 + 32 * 8;
const DGRP_TC_SMEM: usize = 16 * 576 * 2 + 4908 * 4 + 16 * 8;

fn io_bytes(bf16: bool) -> usize {
    if bf16 { 2 } else { 4 }
}

fn bm_of(bf16_tc: bool, tc: bool) -> usize {
    match (bf16_tc, tc) {
        (true, _) => BF16_TC_BM,
        (_, true) => TC_BM,
        _ => GRP_BM,
    }
}

fn grouped_reads(a: T, b: T, c: T) -> [Read; 4] {
    [Read::Node(a), Read::Node(b), Read::Node(c), Read::Draft(0)]
}

fn tc_ok(tree: &Tree, at: T) -> bool {
    tree.compute_at(at) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80)
}

fn tile_meta(rows: usize, count: usize, bm: usize) -> Option<(usize, usize)> {
    let (mt, mlen) = tile_layout(rows, count, bm)?;
    (u16::try_from(mt).is_ok() && u32::try_from(mlen).is_ok()).then_some((mt, mlen))
}

fn auto_nar_warps(k: usize) -> u8 {
    let kb = k / 32;
    (4..=8)
        .rev()
        .find(|&w| kb.is_multiple_of(w * 32))
        .unwrap_or(8) as u8
}

fn gu_smem(grouped: bool, tc: bool, bf16_tc: bool, nar: u8) -> usize {
    match (nar > 0, tc, bf16_tc, grouped) {
        (true, _, _, false) if nar == 1 => GU_SMEM,
        (true, _, _, g) => usize::from(nar) * if g { 800 } else { 552 } + if g { 384 } else { 0 },
        (_, true, _, _) => GU_TC_SMEM,
        (_, _, true, _) => GU_BF16_TC_SMEM,
        (_, _, _, true) => GRP_SMEM,
        _ => GU_SMEM,
    }
}

fn dgrp_smem(x_bf16: bool, tc: bool, bn128: bool, bf16_tc: bool, k: usize, k32: bool) -> usize {
    match (tc, bf16_tc, bn128, k32) {
        (true, _, _, _) => DGRP_TC_SMEM,
        (_, true, _, _) if k <= 576 => DGRP_BF16_TC_SMEM,
        (_, true, _, _) => DGRP_BF16_TC_K8_SMEM,
        (_, _, true, _) => 4 * 576 * io_bytes(x_bf16) + DGRP_BN128_W_SMEM + 32,
        (_, _, _, true) => DGRP_K32_SMEM,
        _ => 4 * 576 * io_bytes(x_bf16) + (WARPS * 164 + 4 * 64 + 24) * 4,
    }
}

fn dmix_smem(kpar: u8, k32: bool) -> usize {
    if kpar > 0 {
        usize::from(kpar) * 1168
    } else if k32 {
        DMIX_K32_SMEM
    } else {
        DMIX_SMEM
    }
}

fn form_mx4(planar: bool) -> &'static str {
    if planar { "mxfp4p" } else { "mxfp4" }
}

tessera_device::device_module!(
    pmx4_src,
    pmx4_src_with = Cuda("ds41_picked_mx4.cu", KERNEL, PMX4_LOCAL)
);

tessera_lower::knob_table! {
    kernel "cuda_ds41_pmx4" as Pmx4Tune;
    enabled = 1, knob 0..=1;
    group_min_rows = 16, knob 1..=4096;
    gu_max_rpe = 4, knob 0..=64;
    gu_max_rpe = 6, chip "sm_120";
    gu_max_rpe = 6, chip "sm_121";
    down_mix_max_rows = 16, knob 0..=256;
    dmix_grp = 1, knob 0..=1;
    dmix_min_rows = 16, knob 1..=4096;
    dmix_max_rpe = 4, knob 0..=64;
    dmix_max_rpe = 6, chip "sm_120";
    dmix_max_rpe = 6, chip "sm_121";
    dgrp_bn128 = 1, knob 0..=1;
    bf16_tc = 1, knob 0..=1;
    bf16_tc_min_rows = 30, knob 1..=4096;
    tc = 0, knob 0..=1;
    gu_tc = 0, knob 0..=1;
    evict, knob 0..=3, unset;
    gu_min_blocks, knob 1..=8, unset;
    dmix_min_blocks, knob 1..=8, unset;
    gu_nar_max_n = 0, knob 0..=4096;
    gu_nar_max_n = 1024, chip "sm_121";
    gu_nar_warps, knob 4..=8, unset;
    grp_nar_rows = 0, knob 0..=4096;
    grp_nar_rows = 48, chip "sm_121";
    dmix_kpar = 1, knob 0..=1;
    zskip = 0, knob 0..=1;
    zskip_ks = 4, knob 1..=64;
    zskip_dgrp_ks, knob 1..=64, unset;
    zskip_max_layers = 0, knob 0..=256;
    compact_scales = 1, knob 0..=1;
}

fn mx4_ops(float: f64) -> Ops {
    Ops {
        float,
        int: 16.0,
        loads: 1.2,
        width: 16.0,
        fresh: 1.0,
        shared: 1.0,
        e2m1: 32.0,
        ..Ops::default()
    }
}

#[derive(Clone, Copy, Debug)]
struct Pmx4GroupBackend;

impl PickGroupBackend for Pmx4GroupBackend {
    const NAME: &'static str = "ds41_pmx4_group";
    const THREADS: usize = SORT_THREADS;
    const EMITS: &'static str = "u32";
    const SHARED: bool = true;
    const PDL: bool = true;

    fn shape() -> Option<Shape> {
        Some(Shape::grid((1, 1), SORT_THREADS))
    }
    fn needs() -> Needs {
        needs(Backend::Cuda, SORT_SMEM, SORT_THREADS)
    }
    fn source() -> Source {
        pmx4_src_with("ds41_pmx4_group", [("PMX4_KIND", 1)])
    }
    fn load(rows: usize, count: usize, bm: usize) -> Option<Load> {
        let (_, words) = tile_layout(rows, count, bm)?;
        Some(Load {
            threads: SORT_THREADS,
            group: SORT_THREADS,
            trips: rows.div_ceil(SORT_THREADS).max(1) as f64,
            reads: vec![(4 * rows) as f64],
            written: (4 * words) as f64,
            flight: 64.0,
            group_bytes: SORT_SMEM as f64,
            ..Load::default()
        })
    }
    fn load_key(rows: usize, count: usize, first: usize, bm: usize) -> Option<u64> {
        Some(load_key((rows, count, first, bm)))
    }
}

type Pmx4Group = PickGroup<Pmx4GroupBackend>;

const F_K32: u8 = 1;
const F_K18: u8 = 2;
const F_ALIGN16: u8 = 4;
const F_PLANAR: u8 = 8;
const F_BN128: u8 = 16;
const F_BF16_TC: u8 = 32;
const F_CS: u8 = 64;
const F_K64: u8 = 128;

fn pmx4_align16(count: usize, n: usize, k: usize) -> bool {
    count
        .checked_mul(n)
        .and_then(|v| v.checked_mul(k / 32)?.checked_mul(17))
        .is_some_and(|v| v.is_multiple_of(16))
}

fn planar_align16(n: usize, k: usize) -> bool {
    (n * (k / 32)).is_multiple_of(16)
}

fn pmx4_source(
    entry: &'static str,
    kind: usize,
    evict: u8,
    mb: Option<u32>,
    nar: u8,
    io: (bool, bool),
    flags: u8,
) -> Source {
    let bit = |f: u8| usize::from((flags & f) != 0);
    let mut base = vec![
        ("PMX4_KIND", kind),
        ("PMX4_EVICT", usize::from(evict)),
        ("PMX4_K32", bit(F_K32)),
        ("PMX4_K18", bit(F_K18)),
        ("PMX4_K64", bit(F_K64)),
        ("PMX4_ALIGN16", bit(F_ALIGN16)),
        ("PMX4_PLANAR", bit(F_PLANAR)),
        ("PMX4_DGRP_BN128", bit(F_BN128)),
        ("PMX4_BF16_TC", bit(F_BF16_TC)),
        ("PMX4_CS", bit(F_CS)),
    ];
    if nar > 0 {
        let key = if kind == 4 {
            "PMX4_DMIX_WARPS"
        } else {
            "PMX4_NAR_WARPS"
        };
        base.push((key, usize::from(nar)));
    }
    if let Some(v) = mb {
        base.push(("PMX4_BLK", v as usize));
    }
    pmx4_src_with(entry, io_defs(base, io.0, io.1, false))
}

fn down_flags(k18: bool, k32: bool, k64: bool, aln: bool, planar: bool, cs: bool) -> u8 {
    (u8::from(k18) * F_K18)
        | (u8::from(k32) * F_K32)
        | (u8::from(k64) * F_K64)
        | (u8::from(aln) * F_ALIGN16)
        | (u8::from(planar) * F_PLANAR)
        | (u8::from(cs) * F_CS)
}

fn dmix_k32(s: &DownSpec, kpar: u8) -> bool {
    !s.planar && kpar == 0 && s.k.is_multiple_of(1024)
}

fn dgrp_k32(s: &DownSpec, tc: bool) -> bool {
    !s.planar && !tc && s.k.is_multiple_of(1024)
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "ds41_pmx4_grp_tc" } else if self.grouped && self.nar > 0 { "ds41_pmx4_grp_nar" } else if self.grouped { "ds41_pmx4_grp" } else if self.nar > 0 { "ds41_pmx4_gu_nar" } else { "ds41_pmx4_gu" },
    sizes = [self.rows, self.n, self.k],
    work = self.rows * self.n * self.k * 2,
    accepts = gu_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(Backend::Cuda, gu_smem(self.grouped, self.tc, self.bf16_tc, self.nar), gu_shape(self).1),
    order = Order::PerConfig,
    source = gu_source(self),
    launches = gu_launches,
    load = gu_load,
    load_key = load_key((
        (self.grouped, self.tc, self.bf16_tc, self.planar, self.compact_scales, self.nar, self.rows, self.n, self.k, self.count),
        (self.repeat, self.first, self.max_tiles, self.x_bf16, self.y_bf16, self.lim, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4Gu {
    grouped: bool,
    tc: bool,
    bf16_tc: bool,
    planar: bool,
    compact_scales: bool,
    nar: u8,
    rows: usize,
    n: usize,
    k: usize,
    count: usize,
    repeat: usize,
    first: usize,
    max_tiles: usize,
    x_bf16: bool,
    y_bf16: bool,
    lim: u32,
    mb: Option<u32>,
    evict: u8,
}

fn gu_shape(k: &Pmx4Gu) -> (usize, usize) {
    match (k.nar > 0, k.grouped, k.tc) {
        (true, false, _) if k.nar == 1 => (WARPS, THREADS),
        (true, _, _) => (1, usize::from(k.nar) * 32),
        (_, true, true) => (16, GU_TC_THREADS),
        (_, true, false) => (16, THREADS),
        _ => (WARPS, THREADS),
    }
}

fn gu_accepts(k: &Pmx4Gu, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 | 2 => form.name() == form_mx4(k.planar),
        3 => form.name() == "u32",
        _ => false,
    }
}

fn gu_source(k: &Pmx4Gu) -> Source {
    let (entry, kind) = match (k.tc, k.grouped, k.nar > 0) {
        (true, _, _) => ("ds41_pmx4_grp_tc", 6usize),
        (_, true, true) => ("ds41_pmx4_grp_nar", 9usize),
        (_, true, false) => ("ds41_pmx4_grp", 3usize),
        (_, false, true) => ("ds41_pmx4_gu_nar", 8usize),
        _ => ("ds41_pmx4_gu", 2usize),
    };
    let aln = if k.planar {
        planar_align16(k.n, k.k)
    } else {
        k.tc && k.n.is_multiple_of(16) && k.k.is_multiple_of(512) && pmx4_align16(k.count, k.n, k.k)
    };
    let k_step = if k.nar > 1 {
        usize::from(k.nar) * 32
    } else {
        32
    };
    let k32 = !k.tc && (k.k / 32).is_multiple_of(k_step) && (!k.planar || aln);
    let flags = (u8::from(k32) * F_K32)
        | (u8::from(aln) * F_ALIGN16)
        | (u8::from(k.planar) * F_PLANAR)
        | (u8::from(k.bf16_tc) * F_BF16_TC)
        | (u8::from(k.compact_scales) * F_CS);
    let io = (k.x_bf16, k.y_bf16);
    pmx4_source(entry, kind, k.evict, k.mb, k.nar, io, flags)
}

fn gu_launches(k: &Pmx4Gu, step: &Step) -> Vec<Launch> {
    let (lim, last) = (
        f32::from_bits(k.lim),
        if k.grouped { k.max_tiles } else { k.first },
    );
    let counts = [k.n, k.k, k.count, k.n, 0, k.repeat, last];
    let mut args: Vec<Arg> = (0..4).map(|i| step.read(i)).chain([step.out()]).collect();
    args.extend(counts.map(Arg::count));
    args.push(Arg::value(&lim));
    if k.compact_scales {
        args.extend([Arg::Mx4Cs(step.reads[1]), Arg::Mx4Cs(step.reads[2])]);
    }
    let (cols, threads) = gu_shape(k);
    let gy = if k.grouped { k.max_tiles } else { k.rows };
    vec![Launch {
        args,
        shape: Shape::grid((k.n.div_ceil(cols), gy), threads),
    }]
}

fn gu_load(k: &Pmx4Gu, _: usize) -> Option<Load> {
    let (xb, yb, x_rows, active) = (
        io_bytes(k.x_bf16),
        io_bytes(k.y_bf16),
        k.rows / k.repeat,
        k.rows.min(k.count),
    );
    let bm = bm_of(k.bf16_tc, k.tc);
    let tiles = if k.grouped {
        k.rows.div_ceil(bm).max(active)
    } else {
        k.rows
    };
    let half_w = (tiles * k.n * (k.k / 32) * 17) as f64;
    let (cols, threads) = gu_shape(k);
    let k_div = if k.nar > 1 {
        1024.0 * f64::from(k.nar)
    } else {
        512.0
    };
    let (ops, g_mul) = match (k.tc || k.bf16_tc, k.nar > 1, k.grouped) {
        (true, _, _) => (8.0, 1.0),
        (_, true, _) => (24.0, 1.0),
        (_, _, true) => (32.0, 4.0),
        _ => (32.0, 1.0),
    };
    Some(Load {
        threads: k.n.div_ceil(cols) * tiles * threads,
        group: threads,
        trips: (k.k as f64 / k_div).max(1.0) * g_mul,
        trip: mx4_ops(ops),
        reads: vec![half_w, half_w, (xb * x_rows * k.k) as f64],
        written: (yb * k.rows * k.n) as f64,
        flight: 256.0,
        group_bytes: gu_smem(k.grouped, k.tc, k.bf16_tc, k.nar) as f64,
    })
}

#[derive(Clone, Copy, Debug, Hash)]
struct DownSpec {
    planar: bool,
    compact_scales: bool,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn down_load(
    s: &DownSpec,
    (tiles, active): (usize, usize),
    (cols, threads): (usize, usize),
    (trips, ops): (f64, f64),
    smem: usize,
) -> Option<Load> {
    let (xb, yb, rows) = (io_bytes(s.x_bf16), io_bytes(s.y_bf16), s.x_rows * s.top_k);
    Some(Load {
        threads: s.n.div_ceil(cols) * tiles * threads,
        group: threads,
        trips,
        trip: mx4_ops(ops),
        reads: vec![
            (active * s.n * (s.k / 32) * 17) as f64,
            (xb * rows * s.k) as f64,
            (4 * rows) as f64,
        ],
        written: (yb * s.x_rows * s.n) as f64,
        flight: 256.0,
        group_bytes: smem as f64,
    })
}

fn down_accepts(s: &DownSpec, input: usize, form: &dyn Stored, ids_slot: usize) -> bool {
    match input {
        0 => form_bf16(form) == Some(s.x_bf16),
        1 => form.name() == form_mx4(s.planar),
        i if i == ids_slot => form.name() == "u32",
        2 | 3 => form_bf16(form) == Some(s.g_bf16),
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_pmx4_dmix",
    sizes = [self.s.x_rows, self.s.n, self.s.k, self.s.top_k],
    work = self.s.x_rows * self.s.top_k * self.s.n * self.s.k,
    accepts = dmix_accepts,
    emits = form_bf16(form) == Some(self.s.y_bf16),
    needs = needs(Backend::Cuda, dmix_smem(self.kpar, dmix_k32(&self.s, self.kpar)), dmix_shape(self).1),
    order = Order::PerConfig,
    source = dmix_source(self),
    launches = dmix_launches,
    load = dmix_load,
    load_key = load_key((self.s, self.kpar, self.first)),
    pdl,
    unproven,
)]
struct Pmx4DownMix {
    s: DownSpec,
    kpar: u8,
    first: usize,
}

fn dmix_shape(k: &Pmx4DownMix) -> (usize, usize) {
    if k.kpar > 0 {
        (4, usize::from(k.kpar) * 32)
    } else if dmix_k32(&k.s, k.kpar) {
        (2, THREADS)
    } else {
        (DMIX_COLS, THREADS)
    }
}

fn dmix_accepts(k: &Pmx4DownMix, input: usize, form: &dyn Stored) -> bool {
    down_accepts(&k.s, input, form, 2)
}

fn dmix_source(k: &Pmx4DownMix) -> Source {
    let s = &k.s;
    let k18 = (s.k / 32) <= 18 && s.n.is_multiple_of(2);
    let k32 = dmix_k32(s, k.kpar);
    let k64 = s.planar && !k18 && (s.k / 32) <= 64 && s.n.is_multiple_of(2);
    let aln = if s.planar {
        planar_align16(s.n, s.k)
    } else {
        pmx4_align16(s.count, s.n, s.k)
    };
    let flags = down_flags(k18, k32, k64, aln, s.planar, s.compact_scales);
    let io = (s.x_bf16, s.y_bf16);
    pmx4_source("ds41_pmx4_dmix", 4, s.evict, s.mb, k.kpar, io, flags)
}

fn dmix_launches(k: &Pmx4DownMix, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let g = usize::from(s.g_bf16);
    let counts = [s.n, s.k, s.count, s.n, 0, s.top_k, k.first, g];
    let (cols, threads) = dmix_shape(k);
    let shape = Shape::grid((s.n.div_ceil(cols), s.x_rows), threads);
    let mut launch = Launch::plain(step, &counts, shape);
    if s.compact_scales {
        launch.args.push(Arg::Mx4Cs(step.reads[1]));
    }
    vec![launch]
}

fn dmix_load(k: &Pmx4DownMix, _: usize) -> Option<Load> {
    let s = &k.s;
    let k32 = dmix_k32(s, k.kpar);
    let trips = if k.kpar > 0 {
        (s.top_k as f64 / f64::from(k.kpar)).max(1.0) * 2.0
    } else if k32 {
        ((s.top_k * (s.k / 1024)) as f64 / WARPS as f64).max(1.0)
    } else {
        (s.top_k as f64) * (s.k as f64 / 1024.0).max(0.5)
    };
    let grid = (s.x_rows, s.x_rows * s.top_k);
    down_load(
        s,
        grid,
        dmix_shape(k),
        (trips, 20.0),
        dmix_smem(k.kpar, k32),
    )
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "ds41_pmx4_dgrp_tc" } else { "ds41_pmx4_dgrp" },
    sizes = [self.s.x_rows, self.s.n, self.s.k, self.s.top_k],
    work = self.s.x_rows * self.s.top_k * self.s.n * self.s.k,
    accepts = dgrp_accepts,
    emits = form_bf16(form) == Some(self.s.y_bf16),
    needs = needs(Backend::Cuda, dgrp_smem(self.s.x_bf16, self.tc, self.bn128, self.bf16_tc, self.s.k, dgrp_k32(&self.s, self.tc)), dgrp_shape(self).1),
    order = Order::PerConfig,
    source = dgrp_source(self),
    launches = dgrp_launches,
    load = dgrp_load,
    load_key = load_key((self.s, self.tc, self.bf16_tc, self.bn128, self.max_tiles)),
    pdl,
    unproven,
)]
struct Pmx4DownGrp {
    s: DownSpec,
    tc: bool,
    bf16_tc: bool,
    bn128: bool,
    max_tiles: usize,
}

fn dgrp_shape(k: &Pmx4DownGrp) -> (usize, usize) {
    if k.bn128 {
        (128, DGRP_BN128_THREADS)
    } else {
        (WARPS * 16, THREADS)
    }
}

fn dgrp_accepts(k: &Pmx4DownGrp, input: usize, form: &dyn Stored) -> bool {
    down_accepts(&k.s, input, form, 3)
}

fn dgrp_source(k: &Pmx4DownGrp) -> Source {
    let s = &k.s;
    let (entry, kind) = if k.tc {
        ("ds41_pmx4_dgrp_tc", 7)
    } else {
        ("ds41_pmx4_dgrp", 5)
    };
    let k18 = !k.tc && (s.k / 32) <= 18;
    let k32 = dgrp_k32(s, k.tc);
    let k64 = s.planar && !k.tc && !k18 && (s.k / 32) <= 64;
    let aln = if s.planar {
        planar_align16(s.n, s.k)
    } else {
        (!k.tc || s.n.is_multiple_of(64)) && pmx4_align16(s.count, s.n, s.k)
    };
    let flags = down_flags(k18, k32, k64, aln, s.planar, s.compact_scales)
        | (u8::from(k.bn128) * F_BN128)
        | (u8::from(k.bf16_tc) * F_BF16_TC);
    let mb = s.mb.map(|v| if k.bn128 { v.min(2) } else { v });
    pmx4_source(entry, kind, s.evict, mb, 0, (s.x_bf16, s.y_bf16), flags)
}

fn dgrp_launches(k: &Pmx4DownGrp, step: &Step) -> Vec<Launch> {
    let s = &k.s;
    let (cols, threads) = dgrp_shape(k);
    let total_v4 = (s.x_rows * s.n) >> if s.y_bf16 { 3 } else { 2 };
    let g = usize::from(s.g_bf16);
    let zc = [s.n, s.x_rows, s.count, s.n, 0, 0, k.max_tiles, g];
    let mc = [s.n, s.k, s.count, s.n, 0, s.top_k, k.max_tiles, g];
    let mk = |c: &[usize], gx, gy| {
        let mut l = Launch::plain(step, c, Shape::grid((gx, gy), threads));
        if s.compact_scales {
            l.args.push(Arg::Mx4Cs(step.reads[1]));
        }
        l
    };
    vec![
        mk(&zc, total_v4.div_ceil(threads), 1),
        mk(&mc, s.n.div_ceil(cols), k.max_tiles),
    ]
}

fn dgrp_load(k: &Pmx4DownGrp, _: usize) -> Option<Load> {
    let s = &k.s;
    let rows = s.x_rows * s.top_k;
    let active = rows.min(s.count);
    let tiles = rows.div_ceil(bm_of(k.bf16_tc, k.tc)).max(active);
    let k32 = dgrp_k32(s, k.tc);
    let (ops, mul) = match (k.tc || k.bf16_tc, k.bn128, k32) {
        (true, _, _) => (8.0, 1.0),
        (_, true, _) => (16.0, 1.0),
        (_, _, true) => (20.0, 1.0),
        _ => (24.0, 2.0),
    };
    let trips = (s.k as f64 / if k32 { 1024.0 } else { 512.0 }).max(1.0) * mul;
    let smem = dgrp_smem(s.x_bf16, k.tc, k.bn128, k.bf16_tc, s.k, k32);
    down_load(s, (tiles, active), dgrp_shape(k), (trips, ops), smem)
}

fn propose_gu(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let (gs, w_up, lim) = match_swiglu_pair(tree, at)?;
    let (count, n, k, first) = (gs.count(), gs.n(), gs.k(), gs.first());
    let tune = Pmx4Tune::at(&tree.knobs, plan_target(tree, gs.rows / gs.repeat));
    let gu_lim = count.saturating_mul(tune.gu_max_rpe()).max(32);
    if tune.enabled() == 0
        || tune.gu_max_rpe() == 0
        || gs.rows >= gu_lim
        || u32::try_from(gs.rows | n | k).is_err()
    {
        return None;
    }
    let (mb, planar) = (tune.gu_min_blocks().map(|v| v as u32), gs.planar);
    let nar_w = if n <= tune.gu_nar_max_n() && k >= 2048 {
        tune.gu_nar_warps()
            .map_or_else(|| auto_nar_warps(k), |w| w as u8)
    } else {
        0
    };
    let grp_nar = planar
        && nar_w > 0
        && gs.rows >= tune.group_min_rows()
        && gs.rows <= tune.grp_nar_rows()
        && planar_align16(n, k)
        && (k / 32) == usize::from(nar_w) * 32;
    let tc_ok = tc_ok(tree, at);
    let tc = !planar && tune.gu_tc() != 0 && tc_ok && n.is_multiple_of(16) && k.is_multiple_of(512);
    let bf16_tc = planar
        && !grp_nar
        && tune.bf16_tc() != 0
        && gs.rows >= tune.bf16_tc_min_rows()
        && tc_ok
        && n.is_multiple_of(16)
        && k.is_multiple_of(256);
    let grp_nar_bm32 =
        grp_nar && tune.bf16_tc() != 0 && gs.rows >= tune.bf16_tc_min_rows() && tc_ok;
    let bm = bm_of(bf16_tc || grp_nar_bm32, tc);
    let cs = planar && tune.compact_scales() != 0;
    let mk_gu = |grouped, tc, bf16_tc, nar, max_tiles| Pmx4Gu {
        grouped,
        tc,
        bf16_tc,
        planar,
        compact_scales: cs,
        nar,
        rows: gs.rows,
        n,
        k,
        count,
        repeat: gs.repeat,
        first,
        max_tiles,
        x_bf16: !gs.x_f32,
        y_bf16,
        lim: lim.to_bits(),
        mb,
        evict: tune.evict().unwrap_or(1) as u8,
    };
    if gs.rows >= tune.group_min_rows()
        && let Some((mt, mlen)) = tile_meta(gs.rows, count, bm)
    {
        let group = Pmx4Group::new(gs.rows, count, first, bm);
        let kern = mk_gu(true, tc, bf16_tc, if grp_nar { nar_w } else { 0 }, mt);
        let reads = grouped_reads(gs.x, gs.w, w_up);
        return Some(vec![
            Draft::new(group, [Read::Node(gs.ids)], mlen),
            Draft::new(kern, reads, gs.rows * n),
        ]);
    }
    u16::try_from(gs.rows).ok()?;
    let exact_nar = (k / 32) == usize::from(nar_w) * 32 && nar_w <= 5;
    let direct_nar = if planar
        && nar_w > 0
        && tune.gu_nar_warps().is_none()
        && n >= 256
        && gs.rows >= 4
        && !exact_nar
    {
        1
    } else {
        nar_w
    };
    Some(vec![Draft::new(
        mk_gu(false, false, false, direct_nar, 0),
        [gs.x, gs.w, w_up, gs.ids],
        gs.rows * n,
    )])
}

fn propose_down_mix(tree: &Tree, at: T, y_bf16: bool) -> Option<Vec<Draft>> {
    let m = match_mix(tree, at)?;
    let site = match_mx4_pick_any(tree, m.down, 1, None)?;
    let (count, n, k, first) = (site.count(), site.n(), site.k(), site.first());
    if site.repeat != 1
        || site.rows != m.x_rows * m.top_k
        || tree.elements(site.x) != site.rows * k
        || n != m.n
        || (site.planar && (!k.is_multiple_of(64) || !n.is_multiple_of(8)))
    {
        return None;
    }
    let tune = Pmx4Tune::at(&tree.knobs, plan_target(tree, m.x_rows));
    if tune.enabled() == 0 {
        return None;
    }
    if let Some(drafts) = zskip::propose(tree, &m, &site, &tune, y_bf16) {
        return Some(drafts);
    }
    let evict = tune.evict().unwrap_or_else(|| {
        if !site.planar && k.is_multiple_of(1024) && tree.chip.starts_with("sm_121") {
            3
        } else {
            1
        }
    }) as u8;
    let s = DownSpec {
        planar: site.planar,
        compact_scales: site.planar && tune.compact_scales() != 0,
        x_rows: m.x_rows,
        top_k: m.top_k,
        n,
        k,
        count,
        x_bf16: !site.x_f32,
        g_bf16: m.g_bf16,
        y_bf16,
        mb: tune.dmix_min_blocks().map(|v| v as u32),
        evict,
    };
    let bf16_red_ok = !y_bf16 || tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 90);
    let tc_ok = tc_ok(tree, m.down);
    let tc = tune.tc() != 0 && tc_ok && n.is_multiple_of(64) && k <= 576;
    let bf16_tc = site.planar
        && !tc
        && tune.dgrp_bn128() != 0
        && tune.bf16_tc() != 0
        && site.rows >= tune.bf16_tc_min_rows()
        && tc_ok
        && n.is_multiple_of(16);
    let bn128 = bf16_tc || (site.planar && !tc && k <= 576 && tune.dgrp_bn128() != 0);
    let bm = bm_of(bf16_tc, tc);
    let dmix_lim = count.saturating_mul(tune.dmix_max_rpe()).max(32);
    if tune.dmix_grp() != 0
        && tune.dmix_max_rpe() > 0
        && bf16_red_ok
        && n.is_multiple_of(8)
        && site.rows >= tune.dmix_min_rows()
        && site.rows < dmix_lim
        && u32::try_from(site.rows | n | k).is_ok()
        && let Some((mt, mlen)) = tile_meta(site.rows, count, bm)
    {
        let group = Pmx4Group::new(site.rows, count, first, bm);
        let kern = Pmx4DownGrp {
            s,
            tc,
            bf16_tc,
            bn128,
            max_tiles: mt,
        };
        let reads = grouped_reads(site.x, site.w, m.gates);
        return Some(vec![
            Draft::new(group, [Read::Node(site.ids)], mlen),
            Draft::new(kern, reads, m.x_rows * n),
        ]);
    }
    if m.x_rows > tune.down_mix_max_rows() || u16::try_from(m.x_rows).is_err() {
        return None;
    }
    let kpar = if site.planar
        && tune.dmix_kpar() != 0
        && (k / 32) <= 18
        && n.is_multiple_of(4)
        && (4..=8).contains(&m.top_k)
        && planar_align16(n, k)
    {
        m.top_k as u8
    } else {
        0
    };
    let kern = Pmx4DownMix { s, kpar, first };
    Some(vec![Draft::new(
        kern,
        [site.x, site.w, site.ids, m.gates],
        m.x_rows * n,
    )])
}

fn propose(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let y_bf16 = form_bf16(writable(tree.node(at).form))?;
    propose_gu(tree, at, y_bf16).or_else(|| propose_down_mix(tree, at, y_bf16))
}

cuda_rule!("cuda_ds41_pmx4", propose);
