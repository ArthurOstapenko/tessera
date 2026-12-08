//! Fused CUDA prefill rotated trellis MoE.

use super::moe::{BLOCK, THREADS, group_draft};
use super::{
    cast_kernel, dtr_needs, elem, max_tiles, meta_len, mx8_codes, pre_len, pre_needs, sm120,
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
    ordered, knob 0..=1, unset;
    bm, knob 16..=64, unset;
    min_rows_per_expert = 0, knob 0..=1024;
    down_swizzle = 0, knob 0..=16;
    min_rows_per_expert = 8, chip "sm_121";
    down_swizzle = 1, chip "sm_121";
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
    let nt = bm / 8;
    let tile = if mx8 { 272 } else { 512 };
    let w_bufs = if mx8 || nt <= 4 || (2 * nt * tile + 2 * ww) * 4 + 1024 <= 40960 {
        2
    } else {
        1
    };
    let k_bytes = 2 * nt * tile * 4 + w_bufs * ww * 4;
    if slot == 0 {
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

fn prep2_source(p: &PfPrep2) -> Source {
    let mut defs = vec![("PF_ONLY_KIND", 1usize)];
    if !p.mx8 {
        defs.push(("PF_FORCE_FP16", 1));
    }
    if p.bm != PF_BM_DEFAULT {
        defs.push(("PF_BM", p.bm));
    }
    if let Some(blk) = p.min_blocks {
        defs.push(("PF_PREP_BLK", blk as usize));
    }
    moe_prefill_source_with(if p.mx8 { "pf_prep2" } else { "pf_prep2_f16" }, defs)
}

/// Rotates routed prefill inputs into interleaved gate/up slots.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = if self.mx8 { "picked_trellis_pf_prep2" } else { "picked_trellis_pf_prep2_f16" },
    order = Order::PerConfig,
    source = prep2_source(self),
    launches = prep2_launches,
    load = prep2_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.hidden,
        self.count,
        self.repeat,
        self.first,
        self.bm,
        self.mx8,
        self.flags,
        self.min_blocks,
    )),
    needs = pf_needs(self.mx8, prep_smem(self.mx8, self.bm)),
    accepts = prep2_accepts,
    emits = f32_only,
    sizes = [self.rows, self.hidden, self.bm],
    work = 2 * self.rows * self.hidden,
    shared,
    unproven,
)]
struct PfPrep2 {
    rows: usize,
    hidden: usize,
    count: usize,
    repeat: usize,
    first: usize,
    su_firsts: [usize; 2],
    bm: usize,
    mx8: bool,
    flags: u32,
    min_blocks: Option<u32>,
}

fn prep2_accepts(p: &PfPrep2, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (p.flags & PF_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((p.flags & PF_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 | 3 => form.name() == "f32",
        4 if has_sg => x_accepts((p.flags & PF_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn prep2_launches(p: &PfPrep2, step: &Step) -> Vec<Launch> {
    let has_sg = (p.flags & PF_HAS_SIGNS_IN) != 0;
    let (tiles, nblk) = (max_tiles(p.rows, p.count, p.bm), p.hidden / BLOCK);
    let x_bytes = (p.rows / p.repeat) * p.hidden * elem((p.flags & PF_X_BF16) != 0);
    let (across, down) = if x_bytes >= 16 << 20 {
        (tiles, nblk)
    } else {
        (nblk, tiles)
    };
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            Arg::at(step.reads[2], p.su_firsts[0] * p.hidden),
            Arg::at(step.reads[3], p.su_firsts[1] * p.hidden),
            step.read(if has_sg { 4 } else { 0 }),
            step.out(),
            Arg::count(p.rows),
            Arg::count(p.hidden),
            Arg::count(p.count),
            Arg::count(p.repeat),
            Arg::count(p.first),
            Arg::value(&p.flags),
        ],
        shape: Shape::Grid {
            across,
            down,
            threads: THREADS,
        },
    }]
}

fn prep2_load(p: &PfPrep2, _: usize) -> Option<Load> {
    let x_elem = elem((p.flags & PF_X_BF16) != 0);
    let mut reads = vec![
        (x_elem * (p.rows / p.repeat) * p.hidden) as f64,
        (4 * meta_len(p.rows, p.count, p.bm)) as f64,
        (4 * p.count * p.hidden) as f64,
        (4 * p.count * p.hidden) as f64,
    ];
    if (p.flags & PF_HAS_SIGNS_IN) != 0 {
        let sg_elem = elem((p.flags & PF_SIGNS_IN_BF16) != 0);
        reads.push((sg_elem * p.hidden) as f64);
    }
    Some(Load {
        reads,
        written: (2 * if p.mx8 { 1 } else { 2 } * p.rows * p.hidden) as f64,
        threads: (p.hidden / BLOCK) * max_tiles(p.rows, p.count, p.bm) * THREADS,
        group: THREADS,
        trips: 1.0,
        flight: 512.0,
        group_bytes: prep_smem(p.mx8, p.bm) as f64,
        ..Load::default()
    })
}

/// Hand entries by code: MX8, f16 names, weight words.
macro_rules! pf_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $ww:literal)),*) => {
        [$((
            ($book, $k2),
            [
                pf_fast!(@two "pf_fc1_", $tag),
                pf_fast!(@two "pf_dn1_", $tag),
                pf_fast!(@two "pf_dn2_", $tag),
            ],
            $ww,
        )),*]
    };
    (@two $pre:literal, $tag:literal) => {
        [concat!($pre, $tag), concat!($pre, $tag, "_f16")]
    };
}

type PfFast = ((u32, u32), [[&'static str; 2]; 3], usize);

const PF_FAST: [PfFast; 8] = pf_fast![
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3", 1536),
    (2, 8, "k4", 2048),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048)
];

/// Entry `slot` (fc1, dn1, dn2) for `codes`.
fn pf_pick(slot: usize, codes: &[(u32, u32)], mx8: bool, bm: usize) -> (&'static str, bool, usize) {
    let pick = |pair: [&'static str; 2]| if mx8 { pair[0] } else { pair[1] };
    let (k2, book) = codes[0];
    if !mx8_codes(codes) {
        let ww = if k2 != 0 && codes.iter().all(|&c| c == (k2, book)) {
            256 * k2 as usize
        } else {
            2048
        };
        let smem = pf_smem(slot, false, bm, ww);
        let names = match (k2, book) {
            (9, 3) => ["pf_fc1_k4p5", "pf_dn1_k4p5", "pf_dn2_k4p5"],
            _ => ["pf_fc1_k2", "pf_dn1_k2", "pf_dn2_k2"],
        };
        return (names[slot], true, smem);
    }
    if codes.iter().all(|&c| c == (k2, book)) {
        for (code, names, ww) in PF_FAST {
            if code == (book, k2) {
                return (pick(names[slot]), false, pf_smem(slot, mx8, bm, ww));
            }
        }
    }
    let names = if codes.iter().all(|&(_, b)| b == 2) {
        [
            pf_fast!(@two "pf_fc1_", "pmcgx"),
            pf_fast!(@two "pf_dn1_", "pmcgx"),
            pf_fast!(@two "pf_dn2_", "pmcgx"),
        ]
    } else {
        [
            pf_fast!(@two "pf_fc1_", "gen"),
            pf_fast!(@two "pf_dn1_", "gen"),
            pf_fast!(@two "pf_dn2_", "gen"),
        ]
    };
    (pick(names[slot]), false, pf_smem(slot, mx8, bm, 2048))
}

fn fc1_entry(k: &PfFc1) -> (&'static str, bool, usize) {
    pf_pick(0, &[k.gate_code, k.up_code], k.mx8, k.bm)
}

fn push_pf_prune(defs: &mut Vec<(&'static str, usize)>, entry: &str) {
    let base = entry.strip_suffix("_f16").unwrap_or(entry);
    let fast = PF_FAST.iter().find(|f| f.1.iter().any(|n| n[0] == base));
    let (book, k2) = match fast {
        Some(&((book, k2), ..)) => (book as usize, Some(k2 as usize)),
        None if base.ends_with("_pmcgx") => (2, None),
        None => (0, None),
    };
    defs.push(("PF_ONLY_BOOK", book));
    if let Some(k2) = k2 {
        defs.push(("PF_ONLY_K2", k2));
        defs.push(("PF_ONLY_K", k2 / 2));
    }
}

#[allow(clippy::too_many_arguments)]
fn pf_source(
    kind: usize,
    entry: &'static str,
    k2_gen: bool,
    codes: &[(u32, u32)],
    mx8: bool,
    bm: usize,
    down_swizzle: u32,
    blk_def: &'static str,
    min_blocks: Option<u32>,
) -> Source {
    let mut defs = vec![("PF_ONLY_KIND", kind)];
    if !mx8 {
        defs.push(("PF_FORCE_FP16", 1));
    }
    if bm != PF_BM_DEFAULT {
        defs.push(("PF_BM", bm));
    }
    if down_swizzle != 0 {
        defs.push(("PF_DOWN_SWIZZLE", down_swizzle as usize));
    }
    if k2_gen {
        defs.push(("PF_ONLY_K2_GEN", 1));
        if codes.contains(&(9, 3)) {
            defs.push(("TRELLIS_K4P5", 1));
        }
        let (k2, book) = codes[0];
        if codes.iter().all(|&(_, b)| b == book) {
            defs.push(("PF_K2_BOOK", book as usize));
        }
        if k2 != 0 && codes.iter().all(|&(k, _)| k == k2) {
            defs.push(("PF_K2_BITS", k2 as usize));
        }
    } else {
        push_pf_prune(&mut defs, entry);
    }
    if let Some(blk) = min_blocks {
        defs.push((blk_def, blk as usize));
    }
    moe_prefill_source_with(entry, defs)
}

fn fc1_source(k: &PfFc1) -> Source {
    let codes = [k.gate_code, k.up_code];
    let (entry, k2_gen, _) = fc1_entry(k);
    pf_source(
        2,
        entry,
        k2_gen,
        &codes,
        k.mx8,
        k.bm,
        0,
        "PF_FC1_BLK",
        k.min_blocks,
    )
}

/// Fused prefill gate+up matmuls, SwiGLU, and down rotation.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_fc1",
    order = Order::PerConfig,
    source = fc1_source(self),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        (
            self.rows,
            self.hidden,
            self.ffn,
            self.count,
            self.ep_total,
            self.bm,
            self.mx8,
            self.fp8_cost,
            self.flags,
            self.min_blocks,
        ),
        (self.forms.0.name(), self.forms.1.name()),
    )),
    needs = pf_needs(self.mx8, fc1_entry(self).2),
    accepts = fc1_accepts,
    emits = f32_only,
    sizes = [self.rows, self.ffn, self.hidden],
    work = 2 * self.rows * self.ffn * self.hidden,
    unproven,
)]
struct PfFc1 {
    forms: (&'static dyn Stored, &'static dyn Stored),
    gate_code: (u32, u32),
    up_code: (u32, u32),
    caps: (f32, f32),
    bm: usize,
    mx8: bool,
    fp8_cost: bool,
    flags: u32,
    min_blocks: Option<u32>,
    rows: usize,
    hidden: usize,
    ffn: usize,
    count: usize,
    ep_total: usize,
    first: usize,
    scale_firsts: [usize; 3],
}

fn fc1_accepts(k: &PfFc1, input: usize, form: &dyn Stored) -> bool {
    match input {
        0 | 3 | 5 | 6 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.forms.0.name(),
        4 => form.name() == k.forms.1.name(),
        _ => false,
    }
}

fn fc1_launches(k: &PfFc1, step: &Step) -> Vec<Launch> {
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.scale_firsts[0] * k.ffn),
            step.read(4),
            Arg::at(step.reads[5], k.scale_firsts[1] * k.ffn),
            Arg::at(step.reads[6], k.scale_firsts[2] * k.ffn),
            step.out(),
            Arg::count(k.rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.first),
            Arg::value(&k.gate_code.0),
            Arg::value(&k.gate_code.1),
            Arg::value(&k.up_code.0),
            Arg::value(&k.up_code.1),
            Arg::value(&k.flags),
            Arg::value(&k.caps.0),
            Arg::value(&k.caps.1),
        ],
        shape: Shape::Grid {
            across: k.ffn / BLOCK,
            down: max_tiles(k.rows, k.count, k.bm),
            threads: THREADS,
        },
    }]
}

fn fc1_load(k: &PfFc1, _: usize) -> Option<Load> {
    let local_rows = k.rows.saturating_mul(k.count).div_ceil(k.ep_total.max(1));
    let packed_rows = exp_tiles(local_rows, k.count, 8) * 8;
    let tiles = exp_tiles(local_rows, k.count, k.bm);
    let elem = if k.mx8 { 1 } else { 2 };
    let mut load = Load {
        reads: vec![
            (2 * elem * packed_rows * k.hidden) as f64,
            (4 * meta_len(k.rows, k.count, k.bm)) as f64,
            k.forms.0.bytes(tiles * k.ffn * k.hidden) as f64,
            (4 * tiles * k.ffn) as f64,
            k.forms.1.bytes(tiles * k.ffn * k.hidden) as f64,
            (4 * tiles * k.ffn) as f64,
            (4 * tiles * k.ffn) as f64,
        ],
        written: (elem * packed_rows * k.ffn) as f64,
        threads: (k.ffn / BLOCK) * tiles * THREADS,
        group: THREADS,
        trips: (k.hidden / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: fc1_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let flops = (4 * k.bm * BLOCK * BLOCK / THREADS) as f64;
    if k.fp8_cost {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

fn down_entry(k: &PfDown) -> (&'static str, bool, usize) {
    pf_pick(1 + usize::from(k.dual_ob), &[(k.dk2, k.dbook)], k.mx8, k.bm)
}

fn down_source(k: &PfDown) -> Source {
    let (entry, k2_gen, _) = down_entry(k);
    pf_source(
        if k.dual_ob { 4 } else { 3 },
        entry,
        k2_gen,
        &[(k.dk2, k.dbook)],
        k.mx8,
        k.bm,
        k.down_swizzle,
        "PF_DOWN_BLK",
        k.min_blocks,
    )
}

/// Fused prefill down projection and Mix scatter-add.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_pf_down",
    order = if (self.flags & PF_ORDER) != 0 { Order::PerConfig } else { Order::Any },
    source = down_source(self),
    launches = down_launches,
    load = down_load,
    load_key = tessera_lower::load_key((
        (
            self.rows,
            self.out_dim,
            self.ffn,
            self.count,
            self.k_top,
            self.bm,
            self.mx8,
            self.down_swizzle,
            self.fp8_cost,
            self.dual_ob,
        ),
        (
            self.flags,
            self.min_blocks,
            self.ep_total,
            self.down_form.name(),
        ),
    )),
    needs = pf_needs(self.mx8, down_entry(self).2),
    accepts = down_accepts,
    emits = f32_only,
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.rows * self.out_dim * self.ffn,
    unproven,
)]
struct PfDown {
    down_form: &'static dyn Stored,
    bm: usize,
    mx8: bool,
    down_swizzle: u32,
    fp8_cost: bool,
    dual_ob: bool,
    min_blocks: Option<u32>,
    flags: u32,
    dk2: u32,
    dbook: u32,
    rows: usize,
    out_dim: usize,
    ffn: usize,
    count: usize,
    ep_total: usize,
    k_top: usize,
    first: usize,
    sv_first: usize,
}

fn down_accepts(k: &PfDown, input: usize, form: &dyn Stored) -> bool {
    let f = form.name();
    match input {
        0 | 3 => f == "f32",
        1 => f == "u32",
        2 => f == k.down_form.name(),
        4 => x_accepts((k.flags & PF_W_BF16) != 0, form),
        5 if (k.flags & PF_HAS_SIGNS_OUT) != 0 => {
            x_accepts((k.flags & PF_SIGNS_OUT_BF16) != 0, form)
        }
        _ => false,
    }
}

fn down_launches(k: &PfDown, step: &Step) -> Vec<Launch> {
    let sg_slot = if (k.flags & PF_HAS_SIGNS_OUT) != 0 {
        5
    } else {
        0
    };
    let order = (k.flags & PF_ORDER) != 0;
    let args_with = |flags: u32| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(sg_slot),
            step.out(),
            if order {
                step.out_at(1)
            } else {
                Arg::value(&0u64)
            },
            if order {
                step.out_at(2)
            } else {
                Arg::value(&0u64)
            },
            Arg::count(k.rows),
            Arg::count(k.out_dim),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.k_top),
            Arg::count(k.first),
            Arg::value(&k.dk2),
            Arg::value(&k.dbook),
            Arg::value(&flags),
        ]
    };
    let mut launches = crate::moe_decode::down_two_phase(
        k.rows / k.k_top,
        k.out_dim,
        max_tiles(k.rows, k.count, k.bm),
        k.dual_ob,
        args_with(k.flags | PF_ZERO_PHASE),
        args_with(k.flags),
    );
    // Ordered sums write every output directly.
    if order {
        launches.remove(0);
    }
    launches
}

fn down_load(k: &PfDown, _: usize) -> Option<Load> {
    let local_rows = k.rows.saturating_mul(k.count).div_ceil(k.ep_total.max(1));
    let packed_rows = exp_tiles(local_rows, k.count, 8) * 8;
    let tiles = exp_tiles(local_rows, k.count, k.bm);
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let bpe = |mask: u32| elem((k.flags & mask) != 0);
    let mut reads = vec![
        (if k.mx8 { 1 } else { 2 } * packed_rows * k.ffn) as f64,
        (4 * meta_len(k.rows, k.count, k.bm)) as f64,
        k.down_form.bytes(tiles * k.out_dim * k.ffn) as f64,
        (4 * tiles * k.out_dim) as f64,
        (bpe(PF_W_BF16) * local_rows) as f64,
    ];
    if (k.flags & PF_HAS_SIGNS_OUT) != 0 {
        reads.push((bpe(PF_SIGNS_OUT_BF16) * k.out_dim) as f64);
    }
    let out_rows = k.rows / k.k_top;
    let mut load = Load {
        reads,
        written: (4 * out_rows * k.out_dim) as f64,
        threads: across * tiles * THREADS,
        group: THREADS,
        trips: (k.ffn / BLOCK) as f64,
        flight: 1024.0,
        group_bytes: down_entry(k).2 as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    let flops = (if k.dual_ob { 4 } else { 2 } * k.bm * BLOCK * BLOCK / THREADS) as f64;
    if k.fp8_cost {
        load.trip.fp8_flops = flops;
    } else {
        load.trip.bf16_flops = flops;
    }
    Some(load)
}

/// Fuses prefill rotated trellis MoE with Mix.
fn propose_moe_prefill(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let m = crate::moe_decode::match_moe_chain(tree, at)?;
    // Mixed wide FC1 needs local memory. Keep projections separate.
    if (m.gk2 == 9 || m.uk2 == 9) && (m.gk2, m.gbook) != (m.uk2, m.ubook) {
        return None;
    }
    let tune = PrefillMoeTune::at(&tree.knobs, crate::plan_target(tree, m.rows));
    let (rpe, mut pre_min) = (tune.min_rows_per_expert(), m.pre_min);
    if rpe > 0 && pre_min == m.down.count * 24 {
        pre_min = m.down.count * rpe;
    }
    if m.total_rows < pre_min || m.gate.rows <= m.gate.repeat {
        return None;
    }
    let fp8_cost = sm120(&tree.chip);
    let mx8 = fp8_cost && mx8_codes(&[(m.gk2, m.gbook), (m.uk2, m.ubook), (m.dk2, m.dbook)]);

    let mut prep_flags = if m.x_bf16 { PF_X_BF16 } else { 0 };
    let mut prep_reads = vec![
        Read::Node(m.x_in),
        Read::Draft(0),
        Read::Node(m.gate_reads[3]),
        Read::Node(m.up_reads[3]),
    ];
    if let Some((vec, sg_bf16)) = m.signs_in {
        prep_flags |= PF_HAS_SIGNS_IN;
        if sg_bf16 {
            prep_flags |= PF_SIGNS_IN_BF16;
        }
        if m.gate.x_bf16 {
            prep_flags |= PF_X_ROUND_BF16;
        }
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
    } | (if m.gate.o_bf16 { PF_UP_Y_BF16 } else { 0 })
        | (if m.down.x_bf16 { PF_INNER_BF16 } else { 0 });

    let mut down_flags = (if m.down.y_bf16 { PF_DOWN_Y_BF16 } else { 0 })
        | (if tree.node(m.w_t).form.name() == "bf16" {
            PF_W_BF16
        } else {
            0
        });
    let mut down_step_reads = vec![
        Read::Draft(2),
        Read::Draft(0),
        Read::Node(m.down_reads[1]),
        Read::Node(m.down_reads[4]),
        Read::Node(m.w_t),
    ];
    if m.down.post == 1 {
        down_flags |= PF_HAS_SIGNS_OUT | if m.down.o_bf16 { PF_SIGNS_OUT_BF16 } else { 0 };
        down_step_reads.push(Read::Node(m.down_reads[5]));
    }

    // Ordered mode sums per-pick rows in route order.
    let order = tune.ordered() == Some(1);
    if order {
        down_flags |= PF_ORDER;
    }
    let dual_ob = tune.dual_ob().map_or(!order, |v| v != 0);
    let total_experts = global_experts(tree, m.down_reads[1], m.down.count);
    let bm = match tune.bm() {
        Some(v) if v <= 16 => 16,
        Some(v) if v <= 32 => 32,
        Some(_) => 64,
        None if !mx8 && m.total_rows <= total_experts.saturating_mul(32) => 32,
        None => PF_BM_DEFAULT,
    };
    let fc1_min_blocks = tune.fc1_min_blocks().map(|v| v as u32).or((!mx8
        && bm <= 32
        && m.gk2 == 3
        && m.uk2 == 3
        && m.gbook == m.ubook)
        .then_some(3));
    let down_min_blocks = tune
        .down_min_blocks()
        .map(|v| v as u32)
        .or((!mx8 && bm <= 32 && m.dk2 == 3).then_some(3));
    let down_swizzle = if order { 0 } else { tune.down_swizzle() as u32 };
    let out_len = m.rows * m.out_dim;
    let out_bf16 = tree.node(at).form.name() == "bf16";
    let mut drafts = vec![
        group_draft(tree, &m.down, m.down_reads[2], bm),
        Draft::new(
            PfPrep2 {
                rows: m.total_rows,
                hidden: m.gate.k,
                count: m.down.count,
                repeat: m.gate.repeat,
                first: m.down.first,
                su_firsts: [m.gate.su_first, m.up.su_first],
                bm,
                mx8,
                flags: prep_flags,
                min_blocks: tune.prep_min_blocks().map(|v| v as u32),
            },
            prep_reads,
            2 * pre_len(m.total_rows, m.down.count, m.gate.k, bm, mx8),
        ),
        Draft::new(
            PfFc1 {
                forms: (m.gate.form, m.up.form),
                gate_code: (m.gk2, m.gbook),
                up_code: (m.uk2, m.ubook),
                caps: (m.up.cap, m.gate.cap),
                bm,
                mx8,
                fp8_cost,
                flags: fc1_flags,
                min_blocks: fc1_min_blocks,
                rows: m.total_rows,
                hidden: m.gate.k,
                ffn: m.gate.n,
                count: m.down.count,
                ep_total: total_experts,
                first: m.down.first,
                scale_firsts: [m.gate.sv_first, m.up.sv_first, m.down.su_first],
            },
            [
                Read::Draft(1),
                Read::Draft(0),
                Read::Node(m.gate_reads[1]),
                Read::Node(m.gate_reads[4]),
                Read::Node(m.up_reads[1]),
                Read::Node(m.up_reads[4]),
                Read::Node(m.down_reads[3]),
            ],
            pre_len(m.total_rows, m.down.count, m.down.k, bm, mx8),
        ),
        Draft::new(
            PfDown {
                rows: m.total_rows,
                out_dim: m.out_dim,
                ffn: m.down.k,
                count: m.down.count,
                ep_total: total_experts,
                k_top: m.k_top,
                first: m.down.first,
                sv_first: m.down.sv_first,
                dk2: m.dk2,
                dbook: m.dbook,
                bm,
                mx8,
                down_swizzle,
                fp8_cost,
                dual_ob,
                flags: down_flags,
                min_blocks: down_min_blocks,
                down_form: m.down.form,
            },
            down_step_reads,
            out_len,
        ),
    ];
    if order {
        let down = drafts.pop().expect("down draft");
        let counters = m.out_dim / BLOCK * m.rows;
        drafts.push(down.scratch(m.total_rows * m.out_dim).counters(counters));
    }
    if out_bf16 {
        drafts.push(Draft::new(
            cast_kernel(tree, out_len, m.rows),
            [Read::Draft(3)],
            out_len,
        ));
    }
    Some(drafts)
}

cuda_rule!("picked_trellis_moe_prefill", propose_moe_prefill);
