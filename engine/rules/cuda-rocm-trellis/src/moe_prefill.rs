//! Fused CUDA prefill rotated trellis MoE.

use super::moe::{BLOCK, THREADS, group_draft};
use super::{
    cast_kernel, dtr_needs, elem, is_k2_form, max_tiles, meta_len, mx8_codes, pre_len, pre_needs,
    sm120,
};
use crate::{cuda_rule, f32_only};
use tessera_graph::Order;
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Draft, Kernel, Launch, Load, Needs, Read, Shape, Source, Step, T, Tree};

const MOE_PREFILL: &str = include_str!("moe_prefill.cu");
const PF_BM_DEFAULT: usize = 64;

const PF_X_BF16: u32 = 1 << 0;
const PF_HAS_SIGNS_IN: u32 = 1 << 1;
const PF_SIGNS_IN_BF16: u32 = 1 << 2;
const PF_X_ROUND_BF16: u32 = 1 << 3;

const PF_UP_SOFTCAP: u32 = 1 << 0;
const PF_UP_Y_BF16: u32 = 1 << 1;
const PF_GATE_SOFTCAP: u32 = 1 << 2;
const PF_INNER_BF16: u32 = 1 << 3;
const PF_UP_CLAMP: u32 = 1 << 4;
const PF_GATE_CLAMP: u32 = 1 << 5;

const PF_HAS_SIGNS_OUT: u32 = 1 << 0;
const PF_SIGNS_OUT_BF16: u32 = 1 << 1;
const PF_DOWN_Y_BF16: u32 = 1 << 2;
const PF_W_BF16: u32 = 1 << 3;
const PF_ORDER: u32 = 1 << 6;
const PF_OUT_BF16: u32 = 1 << 7;
const PF_FCAST: u32 = 1 << 8;
const PF_ZERO_PHASE: u32 = 1 << 24;

tessera_device::device_module!(
    moe_prefill_source,
    moe_prefill_source_with = Cuda(
        "moe_prefill.kernel",
        MOE_PREFILL,
        &[(
            "moe_prefill_order.cuh",
            include_str!("moe_prefill_order.cuh")
        )]
    )
);

tessera_registry::knob_table! {
    kernel "picked_trellis_moe_prefill" as PrefillMoeTune;
    dual_ob, knob 0..=1, unset;
    prep_min_blocks, knob 1..=16, unset;
    fc1_min_blocks, knob 1..=8, unset;
    down_min_blocks, knob 1..=8, unset;
    dn1_min_blocks, knob 1..=8, unset;
    evict, knob 0..=1, unset;
    ordered, knob 0..=1, unset;
    fuse_prep, knob 0..=2, unset;
    ordered_max_mb = 0, knob 0..=64;
    bm, knob 16..=64, unset;
    min_rows_per_expert = 0, knob 0..=1024;
    down_swizzle = 0, knob 0..=16;
    swizzle_wide_mb = 20, knob 0..=64;
    mx8_f16 = 0, knob 0..=1;
    fused_cast = 0, knob 0..=1;
    single_ob_max_k = 0, knob 0..=4096;
    single_ob_max_mb = 0, knob 0..=64;
    single_ob_pick_mb = 8, knob 1..=64;
    bm16_max_rpe = 0, knob 0..=32;
    bm32_max_rpe = 0, knob 0..=64;
    fuse_wide_max_rpe = 0, knob 0..=32;
    min_rows_per_expert = 8, chip "sm_120";
    min_rows_per_expert = 2, chip "sm_121";
    down_swizzle = 1, chip "sm_121";
    ordered_max_mb = 11, chip "sm_121";
    fused_cast = 1, chip "sm_121";
    single_ob_max_k = 512, chip "sm_121";
    single_ob_max_mb = 10, chip "sm_121";
    bm16_max_rpe = 3, chip "sm_121";
    bm32_max_rpe = 6, chip "sm_121";
    fuse_wide_max_rpe = 6, chip "sm_121";
}

fn pf_mx8_codes(codes: &[(u32, u32)], f16: bool) -> bool {
    codes
        .iter()
        .all(|&(k2, b)| !is_k2_form(k2, b) || (f16 && b == 3 && matches!(k2, 3 | 4 | 6 | 8)))
}

#[derive(Clone, Copy, Debug)]
struct PfBase {
    rows: usize,
    count: usize,
    first: usize,
    bm: usize,
    mx8: bool,
    flags: u32,
    min_blocks: Option<u32>,
    evict: Option<u8>,
}

impl PfBase {
    fn key(self) -> ([usize; 4], bool, u32, Option<u32>, Option<u8>) {
        (
            [self.rows, self.count, self.first, self.bm],
            self.mx8,
            self.flags,
            self.min_blocks,
            self.evict,
        )
    }
    fn has(self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }
}

fn prep_smem(mx8: bool, bm: usize) -> usize {
    let nt = bm / 8;
    if mx8 {
        bm * 4 + 2 * nt.min(2) * 272 * 4 + 1024
    } else {
        bm * 4 + 2 * nt.min(4) * 512 * 4
    }
}

fn pf_smem(slot: usize, mx8: bool, bm: usize, ww: usize) -> usize {
    let (nt, tile) = (bm / 8, if mx8 { 272 } else { 512 });
    let wt_db = mx8 || nt <= 4 || (2 * nt * tile + 2 * ww) * 4 + 1024 <= 40960;
    let db = !(slot == 3 && mx8 && (2 * nt * tile + 2 * ww) * 4 > 32768) && wt_db;
    let k_bytes = (2 * nt * tile + (1 + usize::from(db)) * ww) * 4;
    if slot < 3 {
        let ep_bytes = nt * tile * 4 + 2 * (8 * if nt <= 2 { 1 } else { 2 }) * 132 * 4;
        k_bytes.max(ep_bytes) + 64
    } else {
        k_bytes.max(bm.min(32) * 132 * 4 + 2 * bm * 4) + 96 + 2 * bm * 4
    }
}

fn exp_tiles(rows: usize, count: usize, bm: usize) -> usize {
    let active = count.min(rows).max(1);
    let (q, rem) = (rows / active, rows % active);
    (rem * (q + 1).div_ceil(bm) + (active - rem) * q.div_ceil(bm)).max(1)
}

fn routed_shape(b: PfBase, ep_total: usize) -> (usize, usize, usize) {
    let local = b.rows.saturating_mul(b.count).div_ceil(ep_total.max(1));
    (
        local,
        exp_tiles(local, b.count, 8) * 8,
        exp_tiles(local, b.count, b.bm),
    )
}

fn global_experts(tree: &Tree, w: T, local: usize) -> usize {
    match tree.share(w) {
        Some(s) if s.axis == 0 => s.whole.max(local),
        Some(s) => s.outer_axis.map_or(local, |a| a[2].max(local)),
        None => local,
    }
}

fn pf_needs(mx8: bool, bytes: usize) -> Needs {
    if mx8 {
        pre_needs(bytes)
    } else {
        dtr_needs(bytes)
    }
}

fn bit(cond: bool, mask: u32) -> u32 {
    if cond { mask } else { 0 }
}

/// Rotates routed prefill inputs into interleaved gate/up slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.b.mx8 { "picked_trellis_pf_prep2" } else { "picked_trellis_pf_prep2_f16" },
    order = Order::PerConfig,
    source = pf_source(1, (if self.b.mx8 { "pf_prep2" } else { "pf_prep2_f16" }, false, 0), &[], self.b, 0, None),
    launches = prep2_launches,
    load = prep2_load,
    load_key = tessera_lower::load_key((self.b.key(), self.hidden, self.repeat)),
    needs = pf_needs(self.b.mx8, prep_smem(self.b.mx8, self.b.bm)),
    accepts = prep2_accepts,
    emits = f32_only,
    sizes = [self.b.rows, self.hidden, self.b.bm],
    work = 2 * self.b.rows * self.hidden,
    shared,
    unproven,
)]
struct PfPrep2 {
    b: PfBase,
    hidden: usize,
    repeat: usize,
    su_firsts: [usize; 2],
}

fn prep2_accepts(p: &PfPrep2, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 => x_accepts(p.b.has(PF_X_BF16), form),
        1 => form.name() == "u32",
        2 | 3 => form.name() == "f32",
        4 if p.b.has(PF_HAS_SIGNS_IN) => x_accepts(p.b.has(PF_SIGNS_IN_BF16), form),
        _ => false,
    }
}

fn prep2_launches(p: &PfPrep2, step: &Step) -> Vec<Launch> {
    let (tiles, nblk) = (max_tiles(p.b.rows, p.b.count, p.b.bm), p.hidden / BLOCK);
    let x_bytes = (p.b.rows / p.repeat) * p.hidden * elem(p.b.has(PF_X_BF16));
    let (across, down) = if x_bytes >= 16 << 20 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], p.su_firsts[0] * p.hidden),
        Arg::at(step.reads[3], p.su_firsts[1] * p.hidden),
        step.read(if p.b.has(PF_HAS_SIGNS_IN) { 4 } else { 0 }),
        step.out(),
    ];
    args.extend([p.b.rows, p.hidden, p.b.count, p.repeat, p.b.first].map(Arg::count));
    args.push(Arg::value(&p.b.flags));
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down,
            threads: THREADS,
        },
    }]
}

fn prep2_load(p: &PfPrep2, _: usize) -> Option<Load> {
    let mut reads = vec![
        (elem(p.b.has(PF_X_BF16)) * (p.b.rows / p.repeat) * p.hidden) as f64,
        (4 * meta_len(p.b.rows, p.b.count, p.b.bm)) as f64,
        (4 * p.b.count * p.hidden) as f64,
        (4 * p.b.count * p.hidden) as f64,
    ];
    if p.b.has(PF_HAS_SIGNS_IN) {
        reads.push((elem(p.b.has(PF_SIGNS_IN_BF16)) * p.hidden) as f64);
    }
    Some(Load {
        reads,
        written: (2 * if p.b.mx8 { 1 } else { 2 } * p.b.rows * p.hidden) as f64,
        threads: (p.hidden / BLOCK) * max_tiles(p.b.rows, p.b.count, p.b.bm) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: prep_smem(p.b.mx8, p.b.bm) as f64,
        ..Load::default()
    })
}

/// Hand entries by code: MX8, f16 names, weight words.
macro_rules! pf_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $ww:literal)),*) => {
        [$((($book, $k2), pf_fast!(@row $tag), $ww)),*]
    };
    (@row $tag:literal) => {
        [
            pf_fast!(@two "pf_fc1_", $tag),
            pf_fast!(@two "pf_fc1f1_", $tag),
            pf_fast!(@two "pf_fc1f2_", $tag),
            pf_fast!(@two "pf_dn1_", $tag),
            pf_fast!(@two "pf_dn2_", $tag),
        ]
    };
    (@two $pre:literal, $tag:literal) => {
        [concat!($pre, $tag), concat!($pre, $tag, "_f16")]
    };
}

type PfFast = ((u32, u32), [[&'static str; 2]; 5], usize);

const PF_FAST: [PfFast; 15] = pf_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3", 1536),
    (2, 8, "k4", 2048),
    (3, 3, "k1p5_pmul1xf", 768),
    (3, 4, "k2_pmul1xf", 1024),
    (3, 6, "k3_pmul1xf", 1536),
    (3, 8, "k4_pmul1xf", 2048),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048)
];

const PF_FALLBACK: [[[&str; 2]; 5]; 3] = [
    pf_fast!(@row "gen"),
    pf_fast!(@row "pmcgx"),
    pf_fast!(@row "mul1"),
];
const PF_K2: [[[&str; 2]; 5]; 2] = [pf_fast!(@row "k2"), pf_fast!(@row "k4p5")];

/// Entry `slot` (fc1, fc1f1, fc1f2, dn1, dn2) for `codes`.
fn pf_pick(slot: usize, codes: &[(u32, u32)], mx8: bool, bm: usize) -> (&'static str, bool, usize) {
    let pick = |pair: [&'static str; 2]| pair[usize::from(!mx8)];
    let (k2, book) = codes[0];
    let uniform = codes.iter().all(|&c| c == (k2, book));
    if !pf_mx8_codes(codes, mx8) {
        let ww = if k2 != 0 && uniform {
            256 * k2 as usize
        } else {
            2048
        };
        let names = PF_K2[usize::from((k2, book) == (9, 3))];
        return (names[slot][0], true, pf_smem(slot, false, bm, ww));
    }
    if uniform && let Some((_, names, ww)) = PF_FAST.iter().find(|f| f.0 == (book, k2)) {
        return (pick(names[slot]), false, pf_smem(slot, mx8, bm, *ww));
    }
    let pm = if codes.iter().all(|&(_, b)| b == 2) {
        1
    } else if codes.iter().all(|&(_, b)| b == 1) {
        2
    } else {
        0
    };
    (
        pick(PF_FALLBACK[pm][slot]),
        false,
        pf_smem(slot, mx8, bm, 2048),
    )
}

fn push_pf_prune(defs: &mut Vec<(&'static str, usize)>, entry: &str) {
    let base = entry.strip_suffix("_f16").unwrap_or(entry);
    let fast = PF_FAST.iter().find(|f| f.1.iter().any(|n| n[0] == base));
    let (book, k2) = match fast {
        Some(&((book, k2), ..)) => (book as usize, Some(k2 as usize)),
        None if base.ends_with("_mul1") => (1, None),
        None if base.ends_with("_pmcgx") => (2, None),
        None => (0, None),
    };
    defs.push(("PF_ONLY_BOOK", book));
    if let Some(k2) = k2 {
        defs.extend([("PF_ONLY_K2", k2), ("PF_ONLY_K", k2 / 2)]);
    }
}

fn pf_load(
    reads: Vec<f64>,
    written: f64,
    threads: usize,
    trips: usize,
    group_bytes: usize,
    flops: usize,
    fp8_cost: bool,
) -> Option<Load> {
    let mut load = Load {
        reads,
        written,
        threads,
        group: THREADS,
        trips: trips as f64,
        flight: 1024.0,
        group_bytes: group_bytes as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    if fp8_cost {
        load.trip.fp8_flops = flops as f64;
    } else {
        load.trip.bf16_flops = flops as f64;
    }
    Some(load)
}

fn pf_source(
    kind: usize,
    (entry, k2_gen, _): (&'static str, bool, usize),
    codes: &[(u32, u32)],
    b: PfBase,
    extra: u32,
    dn1_blk: Option<u32>,
) -> Source {
    let mut defs = vec![("PF_ONLY_KIND", kind)];
    let mut add = |cond: bool, k: &'static str, v: usize| {
        if cond {
            defs.push((k, v));
        }
    };
    add(!b.mx8, "PF_FORCE_FP16", 1);
    add(b.bm != PF_BM_DEFAULT, "PF_BM", b.bm);
    add(extra != 0 && kind == 2, "PF_FUSE_PREP", 1);
    add(extra >= 2 && kind == 2, "PF_FC1_DUAL", 1);
    add(extra != 0 && kind != 2, "PF_DOWN_SWIZZLE", extra as usize);
    if kind > 1 && k2_gen {
        let (k2, book) = codes[0];
        add(true, "PF_ONLY_K2_GEN", 1);
        add(codes.contains(&(9, 3)), "TRELLIS_K4P5", 1);
        add(
            codes.iter().all(|&(_, b)| b == book),
            "PF_K2_BOOK",
            book as usize,
        );
        add(
            k2 != 0 && codes.iter().all(|&(k, _)| k == k2),
            "PF_K2_BITS",
            k2 as usize,
        );
    } else if kind > 1 {
        push_pf_prune(&mut defs, entry);
    }
    if let Some(ev) = b.evict.filter(|_| kind > 1) {
        defs.push(("PF_W_EVICT", ev as usize));
    }
    if let Some(blk) = b.min_blocks {
        let name = ["PF_PREP_BLK", "PF_FC1_BLK", "PF_DOWN_BLK"][kind.min(3) - 1];
        defs.push((name, blk as usize));
    }
    let fast_dn1 = kind == 3
        && defs
            .iter()
            .any(|&(k, _)| matches!(k, "PF_ONLY_K2" | "PF_K2_BITS"));
    if let Some(blk) = dn1_blk.filter(|_| fast_dn1) {
        defs.push(("PF_DN1_BLK", blk as usize));
    }
    moe_prefill_source_with(entry, defs)
}

fn fc1_entry(k: &PfFc1) -> (&'static str, bool, usize) {
    pf_pick(k.fuse_prep as usize, &k.codes, k.b.mx8, k.b.bm)
}

fn fc1_key(k: &PfFc1) -> u64 {
    tessera_lower::load_key((
        k.b.key(),
        [k.hidden, k.ffn, k.ep_total, k.repeat],
        (k.fp8_cost, k.fuse_prep, k.prep_flags),
        (k.forms.0.name(), k.forms.1.name()),
    ))
}

/// Fused prefill gate+up matmuls, SwiGLU, and down rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_fc1",
    order = Order::PerConfig,
    source = pf_source(2, fc1_entry(self), &self.codes, self.b, self.fuse_prep as u32, None),
    launches = fc1_launches,
    load = fc1_load,
    load_key = fc1_key(self),
    needs = pf_needs(self.b.mx8, fc1_entry(self).2 + if self.fuse_prep != 0 { self.b.bm * 4 } else { 0 }),
    accepts = fc1_accepts,
    emits = f32_only,
    sizes = [self.b.rows, self.ffn, self.hidden],
    work = 2 * self.b.rows * self.ffn * self.hidden,
    unproven,
)]
struct PfFc1 {
    b: PfBase,
    forms: (&'static dyn Stored, &'static dyn Stored),
    codes: [(u32, u32); 2],
    caps: (f32, f32),
    fp8_cost: bool,
    fuse_prep: u8,
    prep_flags: u32,
    hidden: usize,
    ffn: usize,
    ep_total: usize,
    repeat: usize,
    scale_firsts: [usize; 3],
    su_firsts: [usize; 2],
}

fn fc1_accepts(k: &PfFc1, input: usize, form: &dyn Stored) -> bool {
    let fused = k.fuse_prep != 0;
    match input {
        0 if fused => x_accepts((k.prep_flags & PF_X_BF16) != 0, form),
        0 | 3 | 5 | 6 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.forms.0.name(),
        4 => form.name() == k.forms.1.name(),
        7 | 8 if fused => form.name() == "f32",
        9 if fused && (k.prep_flags & PF_HAS_SIGNS_IN) != 0 => {
            x_accepts((k.prep_flags & PF_SIGNS_IN_BF16) != 0, form)
        }
        _ => false,
    }
}

fn fc1_launches(k: &PfFc1, step: &Step) -> Vec<Launch> {
    let mut args = vec![
        step.read(0),
        step.read(1),
        step.read(2),
        Arg::at(step.reads[3], k.scale_firsts[0] * k.ffn),
        step.read(4),
        Arg::at(step.reads[5], k.scale_firsts[1] * k.ffn),
        Arg::at(step.reads[6], k.scale_firsts[2] * k.ffn),
        step.out(),
    ];
    args.extend([k.b.rows, k.hidden, k.ffn, k.b.count, k.b.first].map(Arg::count));
    let [c0, c1] = k.codes;
    args.extend([c0.0, c0.1, c1.0, c1.1, k.b.flags].iter().map(Arg::value));
    args.extend([Arg::value(&k.caps.0), Arg::value(&k.caps.1)]);
    if k.fuse_prep != 0 {
        let sg = if (k.prep_flags & PF_HAS_SIGNS_IN) != 0 {
            9
        } else {
            0
        };
        args.extend([
            Arg::at(step.reads[7], k.su_firsts[0] * k.hidden),
            Arg::at(step.reads[8], k.su_firsts[1] * k.hidden),
            step.read(sg),
            Arg::count(k.repeat),
            Arg::value(&k.prep_flags),
        ]);
    }
    let chunks = k.ffn / BLOCK;
    let across = if k.fuse_prep >= 2 {
        chunks.div_ceil(2)
    } else {
        chunks
    };
    let down = max_tiles(k.b.rows, k.b.count, k.b.bm);
    vec![Launch {
        args,
        shape: Shape::Grid {
            across,
            down,
            threads: THREADS,
        },
    }]
}

fn fc1_load(k: &PfFc1, _: usize) -> Option<Load> {
    let (_, packed_rows, tiles) = routed_shape(k.b, k.ep_total);
    let (bpe, fused) = (if k.b.mx8 { 1 } else { 2 }, k.fuse_prep != 0);
    let x_read = if fused {
        elem((k.prep_flags & PF_X_BF16) != 0) * (k.b.rows / k.repeat) * k.hidden
    } else {
        2 * bpe * packed_rows * k.hidden
    };
    let mut reads = vec![
        x_read as f64,
        (4 * meta_len(k.b.rows, k.b.count, k.b.bm)) as f64,
        k.forms.0.bytes(tiles * k.ffn * k.hidden) as f64,
        (4 * tiles * k.ffn) as f64,
        k.forms.1.bytes(tiles * k.ffn * k.hidden) as f64,
        (4 * tiles * k.ffn) as f64,
        (4 * tiles * k.ffn) as f64,
    ];
    if fused {
        let su = (4 * k.b.count * k.hidden) as f64;
        reads.extend([su, su]);
        if (k.prep_flags & PF_HAS_SIGNS_IN) != 0 {
            reads.push((elem((k.prep_flags & PF_SIGNS_IN_BF16) != 0) * k.hidden) as f64);
        }
    }
    let across = (k.ffn / BLOCK).div_ceil(1 + usize::from(k.fuse_prep >= 2));
    pf_load(
        reads,
        (bpe * packed_rows * k.ffn) as f64,
        across * tiles * THREADS,
        k.hidden / BLOCK,
        fc1_entry(k).2 + if fused { k.b.bm * 4 } else { 0 },
        if k.fuse_prep >= 2 { 8 } else { 4 } * k.b.bm * BLOCK * BLOCK / THREADS,
        k.fp8_cost,
    )
}

fn down_entry(k: &PfDown) -> (&'static str, bool, usize) {
    pf_pick(3 + usize::from(k.dual_ob), &[k.code], k.b.mx8, k.b.bm)
}

fn down_key(k: &PfDown) -> u64 {
    tessera_lower::load_key((
        k.b.key(),
        [k.out_dim, k.ffn, k.k_top, k.ep_total],
        (
            k.down_swizzle,
            k.fp8_cost,
            k.dual_ob,
            k.dn1_blk,
            k.down_form.name(),
        ),
    ))
}

/// Fused prefill down projection and Mix scatter-add.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_down",
    order = if self.b.has(PF_ORDER) { Order::PerConfig } else { Order::Any },
    source = pf_source(if self.dual_ob { 4 } else { 3 }, down_entry(self), &[self.code], self.b, self.down_swizzle, self.dn1_blk),
    launches = down_launches,
    load = down_load,
    load_key = down_key(self),
    needs = pf_needs(self.b.mx8, down_entry(self).2),
    accepts = down_accepts,
    emits = form.name() == if self.b.has(PF_OUT_BF16) { "bf16" } else { "f32" },
    sizes = [self.b.rows, self.out_dim, self.ffn],
    work = self.b.rows * self.out_dim * self.ffn,
    unproven,
)]
struct PfDown {
    b: PfBase,
    down_form: &'static dyn Stored,
    code: (u32, u32),
    down_swizzle: u32,
    dn1_blk: Option<u32>,
    fp8_cost: bool,
    dual_ob: bool,
    out_dim: usize,
    ffn: usize,
    ep_total: usize,
    k_top: usize,
    sv_first: usize,
}

fn down_accepts(k: &PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 => x_accepts(k.b.has(PF_W_BF16), form),
        5 if k.b.has(PF_HAS_SIGNS_OUT) => x_accepts(k.b.has(PF_SIGNS_OUT_BF16), form),
        _ => false,
    }
}

fn down_launches(k: &PfDown, step: &Step) -> Vec<Launch> {
    let (sg_slot, order, has_aux) = (
        if k.b.has(PF_HAS_SIGNS_OUT) { 5 } else { 0 },
        k.b.has(PF_ORDER),
        k.b.has(PF_ORDER) || k.b.has(PF_FCAST),
    );
    let args_with = |flags: u32| {
        let opt_out = |i| {
            if has_aux {
                step.out_at(i)
            } else {
                Arg::value(&0u64)
            }
        };
        let mut a = vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(sg_slot),
            step.out(),
            opt_out(1),
            opt_out(2),
        ];
        a.extend([k.b.rows, k.out_dim, k.ffn, k.b.count, k.k_top, k.b.first].map(Arg::count));
        a.extend([k.code.0, k.code.1, flags].iter().map(Arg::value));
        a
    };
    let mut launches = crate::moe_decode::down_two_phase(
        k.b.rows / k.k_top,
        k.out_dim,
        max_tiles(k.b.rows, k.b.count, k.b.bm),
        k.dual_ob,
        args_with(k.b.flags | PF_ZERO_PHASE),
        args_with(k.b.flags),
    );
    // Ordered sums and fused-cast slices initialize in L2.
    if order || k.b.has(PF_FCAST) {
        launches.remove(0);
    }
    launches
}

fn down_load(k: &PfDown, _: usize) -> Option<Load> {
    let (local_rows, packed_rows, tiles) = routed_shape(k.b, k.ep_total);
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let bpe = |mask: u32| elem(k.b.has(mask));
    let mut reads = vec![
        (if k.b.mx8 { 1 } else { 2 } * packed_rows * k.ffn) as f64,
        (4 * meta_len(k.b.rows, k.b.count, k.b.bm)) as f64,
        k.down_form.bytes(tiles * k.out_dim * k.ffn) as f64,
        (4 * tiles * k.out_dim) as f64,
        (bpe(PF_W_BF16) * local_rows) as f64,
    ];
    if k.b.has(PF_HAS_SIGNS_OUT) {
        reads.push((bpe(PF_SIGNS_OUT_BF16) * k.out_dim) as f64);
    }
    let out_bytes = if !k.b.has(PF_ORDER) && k.b.has(PF_FCAST) {
        (4 + bpe(PF_OUT_BF16)) * (k.b.rows / k.k_top) * k.out_dim
    } else {
        bpe(PF_OUT_BF16) * (k.b.rows / k.k_top) * k.out_dim
    };
    pf_load(
        reads,
        out_bytes as f64,
        across * tiles * THREADS,
        k.ffn / BLOCK,
        down_entry(k).2,
        if k.dual_ob { 4 } else { 2 } * k.b.bm * BLOCK * BLOCK / THREADS,
        k.fp8_cost,
    )
}

/// Fuses prefill rotated trellis MoE with Mix.
fn propose_moe_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = crate::moe_decode::match_moe_chain(tree, at)?;
    // Mixed wide FC1 needs local memory. Keep projections separate.
    if (m.gk2 == 9 || m.uk2 == 9) && (m.gk2, m.gbook) != (m.uk2, m.ubook) {
        return None;
    }
    let tgt = crate::plan_target(tree, m.rows);
    let tune = PrefillMoeTune::at(&tree.knobs, tgt);
    let fp8_cost = sm120(&tree.chip);
    let allow_f16 = tune.mx8_f16() != 0
        && (m.gbook != 3 && m.ubook != 3 || (m.gk2, m.gbook) == (m.uk2, m.ubook));
    let codes = [(m.gk2, m.gbook), (m.uk2, m.ubook), (m.dk2, m.dbook)];
    let mx8 = fp8_cost && pf_mx8_codes(&codes, allow_f16);
    let rpe_set = tree
        .knobs
        .lookup_at("picked_trellis_moe_prefill", "min_rows_per_expert", &tgt)
        .is_some();
    let mut rpe = tune.min_rows_per_expert();
    if !rpe_set && !mx8 && rpe == 8 {
        rpe = 2;
    }
    let mut pre_min = m.pre_min;
    if rpe > 0 && pre_min == m.down.count * 24 {
        pre_min = m.down.count * rpe;
    }
    if m.total_rows < pre_min || m.gate.rows <= m.gate.repeat {
        return None;
    }

    let mut prep_flags = bit(m.x_bf16, PF_X_BF16);
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.gate_reads[3]),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |=
            PF_HAS_SIGNS_IN | bit(sg_bf16, PF_SIGNS_IN_BF16) | bit(m.gate.x_bf16, PF_X_ROUND_BF16);
        prep_reads.push(Read::Node(vec));
    }
    let fc1_flags = match m.up.post {
        3 => PF_UP_SOFTCAP,
        6 => PF_UP_CLAMP,
        _ => 0,
    } | match m.gate.post {
        4 => PF_GATE_SOFTCAP,
        7 => PF_GATE_CLAMP,
        _ => 0,
    } | bit(m.gate.o_bf16, PF_UP_Y_BF16)
        | bit(m.down.x_bf16, PF_INNER_BF16);

    // Ordered mode sums picks in route order when L2 fits.
    let (out_len, out_bf16) = (m.rows * m.out_dim, tree.node(at).form.name() == "bf16");
    let ex = global_experts(tree, m.down_reads[1], m.down.count);
    let has_fast =
        !mx8_codes(&[(m.gk2, m.gbook)]) || PF_FAST.iter().any(|f| f.0 == (m.gbook, m.gk2));
    let can_fuse = has_fast && m.gk2 != 0 && m.gk2 <= 8 && m.gk2 == m.uk2 && m.gbook == m.ubook;
    let ffn_ok = (256..=512).contains(&m.gate.n);
    let x_bytes = (m.total_rows / m.gate.repeat) * m.gate.k * elem(m.x_bf16);
    let bm_lim = 32 + 16 * usize::from(can_fuse && ffn_ok);
    let hi = ex.saturating_mul(24);
    let mx8_f2 = mx8
        && can_fuse
        && ffn_ok
        && x_bytes <= (16 << 20)
        && m.total_rows >= ex.saturating_mul(8)
        && m.total_rows <= hi;
    let bm16_ok = mx8 && m.total_rows <= ex.saturating_mul(tune.bm16_max_rpe());
    let bm32_ok = mx8 && m.total_rows <= ex.saturating_mul(tune.bm32_max_rpe());
    let bm = match tune.bm() {
        Some(v) if v <= 16 => 16,
        Some(v) if v <= 32 => 32,
        Some(_) => 64,
        None if bm16_ok => 16,
        None if (!mx8 && m.total_rows <= ex.saturating_mul(bm_lim)) || bm32_ok || mx8_f2 => 32,
        None => PF_BM_DEFAULT,
    };
    let evict = tune.evict().map(|v| v as u8);
    let base = |flags, min_blocks, evict| PfBase {
        rows: m.total_rows,
        count: m.down.count,
        first: m.down.first,
        bm,
        mx8,
        flags,
        min_blocks,
        evict,
    };
    let (_, packed_rows, _) = routed_shape(base(0, None, None), ex);
    let down_pre = (if mx8 { 1 } else { 2 }) * packed_rows * m.down.k;
    let pick_ok = m.total_rows.saturating_mul(BLOCK * 4) <= (tune.ordered_max_mb() << 20);
    let auto_ord = mx8 && out_bf16 && down_pre < (16 << 20) && pick_ok;
    let order = tune.ordered().map_or(auto_ord, |v| v != 0);
    let mut down_flags = bit(m.down.y_bf16, PF_DOWN_Y_BF16)
        | bit(tree.node(m.w_t).form.name() == "bf16", PF_W_BF16)
        | bit(order, PF_ORDER | bit(out_bf16, PF_OUT_BF16));
    let mut down_step_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
        Read::Node(m.w_t),
    ];
    if m.down.post == 1 {
        down_flags |= PF_HAS_SIGNS_OUT | bit(m.down.o_bf16, PF_SIGNS_OUT_BF16);
        down_step_reads.push(Read::Node(m.down_reads[5]));
    }
    let sw_set = tree
        .knobs
        .lookup_at("picked_trellis_moe_prefill", "down_swizzle", &tgt)
        .is_some();
    let can_fcast = !order && tune.fused_cast() != 0;
    let single_ob_k = m.down.k <= tune.single_ob_max_k();
    let single_ob_l2 = tune.single_ob_max_mb() > 0 && down_pre <= (tune.single_ob_max_mb() << 20);
    let single_ob = can_fcast && mx8 && (single_ob_k || single_ob_l2) && tune.down_swizzle() > 0;
    let dual_ob = tune.dual_ob().map_or(!order && !single_ob, |v| v != 0);
    let d3 = (!mx8 && bm <= 32 && m.dk2 == 3).then_some(3);
    let down_min_blocks = tune.down_min_blocks().map(|v| v as u32).or(d3);
    let dn1_blk = tune.dn1_min_blocks().filter(|_| !dual_ob).map(|v| v as u32);
    let mut down_swizzle = if order { 0 } else { tune.down_swizzle() as u32 };
    let sw_mb = if !mx8 { 16 } else { tune.swizzle_wide_mb() };
    let ob_bytes = m.rows * BLOCK * 4 * (1 + usize::from(dual_ob));
    if !sw_set && down_swizzle == 1 {
        if !dual_ob && single_ob && single_ob_k {
            let want = if down_pre >= (12 << 20) { 4 } else { 2 };
            let cap = ((tune.single_ob_pick_mb() << 20) / ob_bytes.max(1)).max(1);
            down_swizzle = want.min(cap) as u32;
        } else if down_pre > (sw_mb << 20) {
            down_swizzle = if !mx8 { 7 } else { 4 };
        }
    }
    let fc_set = tree
        .knobs
        .lookup_at("picked_trellis_moe_prefill", "fused_cast", &tgt)
        .is_some();
    let fc_active = ob_bytes * (down_swizzle as usize).max(1);
    let fused_cast = can_fcast && (fc_set || (down_swizzle > 0 && fc_active <= (16 << 20)));
    if fused_cast {
        down_flags |= PF_FCAST | bit(out_bf16, PF_OUT_BF16);
    }
    let pre_bytes = 2 * pre_len(m.total_rows, m.down.count, m.gate.k, bm, mx8) * 4;
    let wide_fuse = mx8 && m.total_rows <= ex.saturating_mul(tune.fuse_wide_max_rpe());
    let can_dual_c = bm <= 32 && m.gate.n >= 256 && (m.gk2 <= 4 || (mx8 && m.gk2 <= 8));
    let fuse_ok = (m.gate.n <= 512 || wide_fuse) && x_bytes <= (16 << 20) && pre_bytes >= (4 << 20);
    let max_fuse = 1 + u8::from(can_dual_c);
    let auto_ways = if bm == 16 && mx8 { 1 } else { max_fuse };
    let auto_f = u8::from(fuse_ok && (!mx8 || m.total_rows <= hi)) * auto_ways;
    let fuse_prep =
        u8::from(can_fuse) * tune.fuse_prep().map_or(auto_f, |v| (v as u8).min(max_fuse));
    let fused = fuse_prep != 0;
    let f3 =
        (!mx8 && bm <= 32 && !fused && m.gk2 == 3 && m.uk2 == 3 && m.gbook == m.ubook).then_some(3);
    let fc1_min_blocks = tune.fc1_min_blocks().map(|v| v as u32).or(f3);
    let mut fc1_reads = vec![
        if fused {
            Read::Node(m.x_in)
        } else {
            Read::Draft(1)
        },
        Read::Draft(0),
        Read::Node(m.gate_reads[1]),
        Read::Node(m.gate_reads[4]),
        Read::Node(m.up_reads[1]),
        Read::Node(m.up_reads[4]),
        Read::Node(m.down_reads[3]),
    ];
    if fused {
        fc1_reads.extend_from_slice(&prep_reads[2..]);
    }
    down_step_reads[0] = Read::Draft(if fused { 1 } else { 2 });
    let mut drafts = vec![group_draft(tree, &m.down, m.down_reads[2], bm)];
    if !fused {
        drafts.push(Draft::new(
            PfPrep2 {
                b: base(prep_flags, tune.prep_min_blocks().map(|v| v as u32), None),
                hidden: m.gate.k,
                repeat: m.gate.repeat,
                su_firsts: [m.gate.su_first, m.up.su_first],
            },
            prep_reads,
            2 * pre_len(m.total_rows, m.down.count, m.gate.k, bm, mx8),
        ));
    }
    drafts.extend([
        Draft::new(
            PfFc1 {
                b: base(fc1_flags, fc1_min_blocks, evict),
                forms: (m.gate.form, m.up.form),
                codes: [(m.gk2, m.gbook), (m.uk2, m.ubook)],
                caps: (m.up.cap, m.gate.cap),
                fp8_cost,
                fuse_prep,
                prep_flags,
                hidden: m.gate.k,
                ffn: m.gate.n,
                ep_total: ex,
                repeat: m.gate.repeat,
                scale_firsts: [m.gate.sv_first, m.up.sv_first, m.down.su_first],
                su_firsts: [m.gate.su_first, m.up.su_first],
            },
            fc1_reads,
            pre_len(m.total_rows, m.down.count, m.down.k, bm, mx8),
        ),
        Draft::new(
            PfDown {
                b: base(down_flags, down_min_blocks, evict),
                down_form: m.down.form,
                code: (m.dk2, m.dbook),
                down_swizzle,
                dn1_blk,
                fp8_cost,
                dual_ob,
                out_dim: m.out_dim,
                ffn: m.down.k,
                ep_total: ex,
                k_top: m.k_top,
                sv_first: m.down.sv_first,
            },
            down_step_reads,
            out_len,
        ),
    ]);
    if order || fused_cast {
        let down = drafts.pop().expect("down draft");
        let (scratch, counters) = if order {
            (m.total_rows * m.out_dim, m.out_dim / BLOCK * m.rows)
        } else {
            (m.rows * m.out_dim, 2 * (m.out_dim / BLOCK))
        };
        drafts.push(down.scratch(scratch).counters(counters));
    }
    if out_bf16 && !order && !fused_cast {
        let down_idx = drafts.len() - 1;
        drafts.push(Draft::new(
            cast_kernel(tree, out_len, m.rows),
            [Read::Draft(down_idx)],
            out_len,
        ));
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_moe_prefill", propose_moe_prefill);
