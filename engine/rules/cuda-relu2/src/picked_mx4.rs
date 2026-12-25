//! Fused MXFP4 gate+up+SwiGLU and down+mix CUDA decode rules.

mod zskip;

use crate::picked_group::{GRP_BM, HEADER, SORT_SMEM, SORT_THREADS, tile_layout};
use tessera_cuda_int8::{match_mix, match_mx4_pick_any, match_swiglu_pair};
use tessera_device::trellis_form::{PickGroup, PickGroupBackend};
use tessera_device::{Backend, cuda_rule, form_bf16, io_defs, needs};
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
const TC_BM: usize = 16;
const BF16_TC_BM: usize = 32;
const GRP_SMEM: usize = (WARPS * 272 + 4 * 16 + 16) * 4;
const GU_BF16_TC_SMEM: usize = 16 * 512 * 2 + WARPS * 16 * 8 * 16;
const GU_TC_SMEM: usize = 2 * 16 * 68 * 4 * 2 + 2 * 16 * 64 * 2 + 16 * 12;
const DGRP_BN128_THREADS: usize = 256;
const DGRP_BN128_W_SMEM: usize = 8 * 16 * 18 * 17;
const DGRP_BF16_TC_SMEM: usize = 8 * 584 * 2 + DGRP_BN128_W_SMEM + 8 * 8;
const DGRP_TC_SMEM: usize = 16 * 576 * 2 + 4908 * 4 + 16 * 8;

fn auto_nar_warps(k: usize) -> u8 {
    let kb = k / 32;
    (4..=8)
        .rev()
        .find(|&w| kb.is_multiple_of(w * 32))
        .unwrap_or(8) as u8
}

fn gu_smem(grouped: bool, tc: bool, bf16_tc: bool, nar: u8) -> usize {
    if nar > 0 {
        usize::from(nar) * if grouped { 800 } else { 552 } + if grouped { 384 } else { 0 }
    } else if tc {
        GU_TC_SMEM
    } else if bf16_tc {
        GU_BF16_TC_SMEM
    } else if grouped {
        GRP_SMEM
    } else {
        GU_SMEM
    }
}

fn dgrp_smem(x_bf16: bool, tc: bool, bn128: bool, bf16_tc: bool) -> usize {
    if tc {
        DGRP_TC_SMEM
    } else if bf16_tc {
        DGRP_BF16_TC_SMEM
    } else {
        let x_bytes = 4 * 576 * if x_bf16 { 2 } else { 4 };
        x_bytes
            + if bn128 {
                DGRP_BN128_W_SMEM + 32
            } else {
                (WARPS * 164 + 4 * 64 + 24) * 4
            }
    }
}

fn dmix_smem(kpar: u8) -> usize {
    if kpar > 0 {
        usize::from(kpar) * (164 + 4) * 4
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
    gu_max_rpe = 6, chip "sm_121";
    down_mix_max_rows = 16, knob 0..=256;
    dmix_grp = 1, knob 0..=1;
    dmix_min_rows = 16, knob 1..=4096;
    dmix_max_rpe = 4, knob 0..=64;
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
        .and_then(|v| v.checked_mul(k / 32))
        .and_then(|v| v.checked_mul(17))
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
    let mut base = vec![
        ("PMX4_KIND", kind),
        ("PMX4_EVICT", usize::from(evict)),
        ("PMX4_K32", usize::from((flags & F_K32) != 0)),
        ("PMX4_K18", usize::from((flags & F_K18) != 0)),
        ("PMX4_K64", usize::from((flags & F_K64) != 0)),
        ("PMX4_ALIGN16", usize::from((flags & F_ALIGN16) != 0)),
        ("PMX4_PLANAR", usize::from((flags & F_PLANAR) != 0)),
        ("PMX4_DGRP_BN128", usize::from((flags & F_BN128) != 0)),
        ("PMX4_BF16_TC", usize::from((flags & F_BF16_TC) != 0)),
        ("PMX4_CS", usize::from((flags & F_CS) != 0)),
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

fn down_flags(k18: bool, aln: bool, planar: bool, cs: bool) -> u8 {
    (if k18 { F_K18 } else { 0 })
        | if aln { F_ALIGN16 } else { 0 }
        | if planar { F_PLANAR } else { 0 }
        | if cs { F_CS } else { 0 }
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
    let cols = if k.nar > 0 {
        1
    } else if k.grouped {
        16
    } else {
        WARPS
    };
    let thr = if k.nar > 0 {
        usize::from(k.nar) * 32
    } else if k.tc {
        GU_TC_THREADS
    } else {
        THREADS
    };
    (cols, thr)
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
    let (entry, kind) = if k.tc {
        ("ds41_pmx4_grp_tc", 6usize)
    } else if k.grouped && k.nar > 0 {
        ("ds41_pmx4_grp_nar", 9usize)
    } else if k.grouped {
        ("ds41_pmx4_grp", 3usize)
    } else if k.nar > 0 {
        ("ds41_pmx4_gu_nar", 8usize)
    } else {
        ("ds41_pmx4_gu", 2usize)
    };
    let aln = if k.planar {
        planar_align16(k.n, k.k)
    } else {
        k.tc && k.n.is_multiple_of(16) && k.k.is_multiple_of(512) && pmx4_align16(k.count, k.n, k.k)
    };
    let k_step = if k.nar > 0 {
        usize::from(k.nar) * 32
    } else {
        32
    };
    let k32 = !k.tc && (k.k / 32).is_multiple_of(k_step) && (!k.planar || aln);
    let flags = if k32 { F_K32 } else { 0 }
        | if aln { F_ALIGN16 } else { 0 }
        | if k.planar { F_PLANAR } else { 0 }
        | if k.bf16_tc { F_BF16_TC } else { 0 }
        | if k.compact_scales { F_CS } else { 0 };
    pmx4_source(
        entry,
        kind,
        k.evict,
        k.mb,
        k.nar,
        (k.x_bf16, k.y_bf16),
        flags,
    )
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
    let (xb, yb) = (if k.x_bf16 { 2 } else { 4 }, if k.y_bf16 { 2 } else { 4 });
    let (x_rows, active) = (k.rows / k.repeat, k.rows.min(k.count));
    let bm = if k.bf16_tc {
        BF16_TC_BM
    } else if k.tc {
        TC_BM
    } else {
        GRP_BM
    };
    let tiles = if k.grouped {
        k.rows.div_ceil(bm).max(active)
    } else {
        k.rows
    };
    let half_w = (tiles * k.n * (k.k / 32) * 17) as f64;
    let (cols, threads) = gu_shape(k);
    let k_div = if k.nar > 0 {
        1024.0 * f64::from(k.nar)
    } else {
        512.0
    };
    let g_mul = if !k.tc && !k.bf16_tc && k.grouped && k.nar == 0 {
        4.0
    } else {
        1.0
    };
    let ops = if k.tc || k.bf16_tc {
        8.0
    } else if k.nar > 0 {
        24.0
    } else {
        32.0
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

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "ds41_pmx4_dmix",
    sizes = [self.x_rows, self.n, self.k, self.top_k],
    work = self.x_rows * self.top_k * self.n * self.k,
    accepts = dmix_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(Backend::Cuda, dmix_smem(self.kpar), dmix_shape(self).1),
    order = Order::PerConfig,
    source = dmix_source(self),
    launches = dmix_launches,
    load = dmix_load,
    load_key = load_key((
        (self.planar, self.compact_scales, self.kpar, self.x_rows, self.top_k, self.n, self.k, self.count),
        (self.first, self.x_bf16, self.g_bf16, self.y_bf16, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4DownMix {
    planar: bool,
    compact_scales: bool,
    kpar: u8,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    first: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn dmix_shape(k: &Pmx4DownMix) -> (usize, usize) {
    if k.kpar > 0 {
        (4, usize::from(k.kpar) * 32)
    } else {
        (DMIX_COLS, THREADS)
    }
}

fn dmix_accepts(k: &Pmx4DownMix, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == form_mx4(k.planar),
        2 => form.name() == "u32",
        3 => form_bf16(form) == Some(k.g_bf16),
        _ => false,
    }
}

fn dmix_source(k: &Pmx4DownMix) -> Source {
    let k18 = (k.k / 32) <= 18 && k.n.is_multiple_of(2);
    let k64 = k.planar && !k18 && (k.k / 32) <= 64 && k.n.is_multiple_of(2);
    let aln = if k.planar {
        planar_align16(k.n, k.k)
    } else {
        pmx4_align16(k.count, k.n, k.k)
    };
    let flags = down_flags(k18, aln, k.planar, k.compact_scales) | if k64 { F_K64 } else { 0 };
    pmx4_source(
        "ds41_pmx4_dmix",
        4,
        k.evict,
        k.mb,
        k.kpar,
        (k.x_bf16, k.y_bf16),
        flags,
    )
}

fn dmix_launches(k: &Pmx4DownMix, step: &Step) -> Vec<Launch> {
    let counts = [
        k.n,
        k.k,
        k.count,
        k.n,
        0,
        k.top_k,
        k.first,
        usize::from(k.g_bf16),
    ];
    let (cols, threads) = dmix_shape(k);
    let mut launch = Launch::plain(
        step,
        &counts,
        Shape::grid((k.n.div_ceil(cols), k.x_rows), threads),
    );
    if k.compact_scales {
        launch.args.push(Arg::Mx4Cs(step.reads[1]));
    }
    vec![launch]
}

fn dmix_load(k: &Pmx4DownMix, _: usize) -> Option<Load> {
    let (xb, yb, rows) = (
        if k.x_bf16 { 2 } else { 4 },
        if k.y_bf16 { 2 } else { 4 },
        k.x_rows * k.top_k,
    );
    let (cols, threads) = dmix_shape(k);
    let (kd, km) = if k.kpar > 0 {
        (f64::from(k.kpar), 2.0)
    } else {
        (1.0, (k.k as f64 / 1024.0).max(0.5))
    };
    Some(Load {
        threads: k.n.div_ceil(cols) * k.x_rows * threads,
        group: threads,
        trips: (k.top_k as f64 / kd).max(1.0) * km,
        trip: mx4_ops(20.0),
        reads: vec![
            (rows * k.n * (k.k / 32) * 17) as f64,
            (xb * rows * k.k) as f64,
            (4 * rows) as f64,
        ],
        written: (yb * k.x_rows * k.n) as f64,
        flight: 256.0,
        group_bytes: dmix_smem(k.kpar) as f64,
    })
}

#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.tc { "ds41_pmx4_dgrp_tc" } else { "ds41_pmx4_dgrp" },
    sizes = [self.x_rows, self.n, self.k, self.top_k],
    work = self.x_rows * self.top_k * self.n * self.k,
    accepts = dgrp_accepts,
    emits = form_bf16(form) == Some(self.y_bf16),
    needs = needs(Backend::Cuda, dgrp_smem(self.x_bf16, self.tc, self.bn128, self.bf16_tc), dgrp_shape(self).1),
    order = Order::PerConfig,
    source = dgrp_source(self),
    launches = dgrp_launches,
    load = dgrp_load,
    load_key = load_key((
        (self.tc, self.bf16_tc, self.planar, self.compact_scales, self.bn128, self.x_rows, self.top_k, self.n, self.k, self.count),
        (self.max_tiles, self.x_bf16, self.g_bf16, self.y_bf16, self.mb, self.evict),
    )),
    pdl,
    unproven,
)]
struct Pmx4DownGrp {
    tc: bool,
    bf16_tc: bool,
    planar: bool,
    compact_scales: bool,
    bn128: bool,
    x_rows: usize,
    top_k: usize,
    n: usize,
    k: usize,
    count: usize,
    max_tiles: usize,
    x_bf16: bool,
    g_bf16: bool,
    y_bf16: bool,
    mb: Option<u32>,
    evict: u8,
}

fn dgrp_shape(k: &Pmx4DownGrp) -> (usize, usize) {
    if k.bn128 {
        (128, DGRP_BN128_THREADS)
    } else {
        (WARPS * 16, THREADS)
    }
}

fn dgrp_accepts(k: &Pmx4DownGrp, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => form_bf16(form) == Some(k.x_bf16),
        1 => form.name() == form_mx4(k.planar),
        2 => form_bf16(form) == Some(k.g_bf16),
        3 => form.name() == "u32",
        _ => false,
    }
}

fn dgrp_source(k: &Pmx4DownGrp) -> Source {
    let (entry, kind) = if k.tc {
        ("ds41_pmx4_dgrp_tc", 7)
    } else {
        ("ds41_pmx4_dgrp", 5)
    };
    let k18 = !k.tc && (k.k / 32) <= 18;
    let k64 = k.planar && !k.tc && !k18 && (k.k / 32) <= 64;
    let aln = if k.planar {
        planar_align16(k.n, k.k)
    } else {
        (!k.tc || k.n.is_multiple_of(64)) && pmx4_align16(k.count, k.n, k.k)
    };
    let flags = down_flags(k18, aln, k.planar, k.compact_scales)
        | if k.bn128 { F_BN128 } else { 0 }
        | if k.bf16_tc { F_BF16_TC } else { 0 }
        | if k64 { F_K64 } else { 0 };
    let mb = if k.bn128 {
        k.mb.map(|v| v.min(2))
    } else {
        k.mb
    };
    pmx4_source(entry, kind, k.evict, mb, 0, (k.x_bf16, k.y_bf16), flags)
}

fn dgrp_launches(k: &Pmx4DownGrp, step: &Step) -> Vec<Launch> {
    let (cols, threads) = dgrp_shape(k);
    let total_v4 = (k.x_rows * k.n) >> if k.y_bf16 { 3 } else { 2 };
    let g = usize::from(k.g_bf16);
    let zc = [k.n, k.x_rows, k.count, k.n, 0, 0, k.max_tiles, g];
    let mc = [k.n, k.k, k.count, k.n, 0, k.top_k, k.max_tiles, g];
    let mut zero = Launch::plain(
        step,
        &zc,
        Shape::grid((total_v4.div_ceil(threads), 1), threads),
    );
    let mut main = Launch::plain(
        step,
        &mc,
        Shape::grid((k.n.div_ceil(cols), k.max_tiles), threads),
    );
    if k.compact_scales {
        zero.args.push(Arg::Mx4Cs(step.reads[1]));
        main.args.push(Arg::Mx4Cs(step.reads[1]));
    }
    vec![zero, main]
}

fn dgrp_load(k: &Pmx4DownGrp, _: usize) -> Option<Load> {
    let (xb, yb, rows) = (
        if k.x_bf16 { 2 } else { 4 },
        if k.y_bf16 { 2 } else { 4 },
        k.x_rows * k.top_k,
    );
    let (cols, threads) = dgrp_shape(k);
    let active = rows.min(k.count);
    let bm = if k.bf16_tc {
        BF16_TC_BM
    } else if k.tc {
        TC_BM
    } else {
        GRP_BM
    };
    let tiles = rows.div_ceil(bm).max(active);
    let ops = if k.tc || k.bf16_tc {
        8.0
    } else if k.bn128 {
        16.0
    } else {
        24.0
    };
    Some(Load {
        threads: k.n.div_ceil(cols) * tiles * threads,
        group: threads,
        trips: (k.k as f64 / 512.0).max(1.0)
            * if k.tc || k.bf16_tc || k.bn128 {
                1.0
            } else {
                2.0
            },
        trip: mx4_ops(ops),
        reads: vec![
            (active * k.n * (k.k / 32) * 17) as f64,
            (xb * rows * k.k) as f64,
            (4 * rows) as f64,
        ],
        written: (yb * k.x_rows * k.n) as f64,
        flight: 256.0,
        group_bytes: dgrp_smem(k.x_bf16, k.tc, k.bn128, k.bf16_tc) as f64,
    })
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
    let tc_ok = tree.compute_at(at) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80);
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
    let bm = if bf16_tc || grp_nar_bm32 {
        BF16_TC_BM
    } else if tc {
        TC_BM
    } else {
        GRP_BM
    };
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
        && let Some((mt, mlen)) = tile_layout(gs.rows, count, bm)
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
    {
        let group = Pmx4Group::new(gs.rows, count, first, bm);
        let kern = mk_gu(true, tc, bf16_tc, if grp_nar { nar_w } else { 0 }, mt);
        return Some(vec![
            Draft::new(group, [Read::Node(gs.ids)], mlen),
            Draft::new(
                kern,
                [
                    Read::Node(gs.x),
                    Read::Node(gs.w),
                    Read::Node(w_up),
                    Read::Draft(0),
                ],
                gs.rows * n,
            ),
        ]);
    }
    u16::try_from(gs.rows).ok()?;
    Some(vec![Draft::new(
        mk_gu(false, false, false, nar_w, 0),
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
    let (cs, mb) = (
        site.planar && tune.compact_scales() != 0,
        tune.dmix_min_blocks().map(|v| v as u32),
    );
    let bf16_red_ok = !y_bf16 || tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 90);
    let tc_ok = tree.compute_at(m.down) == Compute::Bf16
        && tessera_device::sm_arch(&tree.chip).is_some_and(|v| v >= 80);
    let tc = tune.tc() != 0 && tc_ok && n.is_multiple_of(64) && k <= 576;
    let bn128 = site.planar && !tc && k <= 576 && tune.dgrp_bn128() != 0;
    let bf16_tc = bn128
        && tune.bf16_tc() != 0
        && site.rows >= tune.bf16_tc_min_rows()
        && tc_ok
        && n.is_multiple_of(16);
    let bm = if bf16_tc {
        BF16_TC_BM
    } else if tc {
        TC_BM
    } else {
        GRP_BM
    };
    let dmix_lim = count.saturating_mul(tune.dmix_max_rpe()).max(32);
    if tune.dmix_grp() != 0
        && tune.dmix_max_rpe() > 0
        && bf16_red_ok
        && n.is_multiple_of(8)
        && site.rows >= tune.dmix_min_rows()
        && site.rows < dmix_lim
        && u32::try_from(site.rows | n | k).is_ok()
        && let Some((mt, mlen)) = tile_layout(site.rows, count, bm)
        && u16::try_from(mt).is_ok()
        && u32::try_from(mlen).is_ok()
    {
        let group = Pmx4Group::new(site.rows, count, first, bm);
        let kern = Pmx4DownGrp {
            tc,
            bf16_tc,
            planar: site.planar,
            compact_scales: cs,
            bn128,
            x_rows: m.x_rows,
            top_k: m.top_k,
            n,
            k,
            count,
            max_tiles: mt,
            x_bf16: !site.x_f32,
            g_bf16: m.g_bf16,
            y_bf16,
            mb,
            evict: tune.evict().unwrap_or(1) as u8,
        };
        return Some(vec![
            Draft::new(group, [Read::Node(site.ids)], mlen),
            Draft::new(
                kern,
                [
                    Read::Node(site.x),
                    Read::Node(site.w),
                    Read::Node(m.gates),
                    Read::Draft(0),
                ],
                m.x_rows * n,
            ),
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
    let kern = Pmx4DownMix {
        planar: site.planar,
        compact_scales: cs,
        kpar,
        x_rows: m.x_rows,
        top_k: m.top_k,
        n,
        k,
        count,
        first,
        x_bf16: !site.x_f32,
        g_bf16: m.g_bf16,
        y_bf16,
        mb,
        evict: tune.evict().unwrap_or(1) as u8,
    };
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
