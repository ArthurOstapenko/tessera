//! Fused CUDA decode rotated trellis MoE (`rows=1..8`).

use super::moe::{BLOCK, THREADS, coded_compute, parse_trellis, prefill_min_rows};
use super::moe_decode_plain::{DecodeChain, emit_decode_drafts, propose_plain_decode};
use super::{dtr_needs, elem, is_k2_form, max_tiles, meta_len};
use crate::{cuda_rule, f32_only};
use tessera_graph::{Op, Order, Stage};
use tessera_linear::io::x_accepts;
use tessera_lower::form::Load as Stored;
use tessera_lower::sites::Coded;
use tessera_lower::{
    Arg, Compute, Draft, Kernel, Launch, Load, Shape, Source, Step, T, Term, Tree,
};

const MOE_DECODE: &str = include_str!("moe_decode.cu");
const fn dec_smem(wt: usize) -> [usize; 3] {
    let down = (2 * wt + 2 * 512) * 4 + 32;
    [(2048 + 2 * wt) * 4 + 48, down, down]
}
pub(crate) const DEC_BM: usize = 8;

pub(crate) const DEC_GROUPED: u32 = 1 << 0;
pub(crate) const DEC_X_BF16: u32 = 1 << 1;
pub(crate) const DEC_HAS_SIGNS_IN: u32 = 1 << 2;
pub(crate) const DEC_SIGNS_IN_BF16: u32 = 1 << 3;
pub(crate) const DEC_X_ROUND_BF16: u32 = 1 << 4;
pub(crate) const DEC_UP_SOFTCAP: u32 = 1 << 5;
pub(crate) const DEC_UP_Y_BF16: u32 = 1 << 6;
pub(crate) const DEC_GATE_SOFTCAP: u32 = 1 << 7;
pub(crate) const DEC_INNER_BF16: u32 = 1 << 8;
pub(crate) const DEC_PLAIN_RELU2: u32 = 1 << 9;
pub(crate) const DEC_UP_CLAMP: u32 = 1 << 10;
pub(crate) const DEC_GATE_CLAMP: u32 = 1 << 11;
pub(crate) const DEC_COMPACT_ONE: u32 = 1 << 12;

pub(crate) const DEC_HAS_SIGNS_OUT: u32 = 1 << 3;
pub(crate) const DEC_SIGNS_OUT_BF16: u32 = 1 << 4;
pub(crate) const DEC_DOWN_Y_BF16: u32 = 1 << 5;
pub(crate) const DEC_W_BF16: u32 = 1 << 6;
pub(crate) const DEC_NO_MIX: u32 = 1 << 7;
pub(crate) const DEC_OUT_BF16: u32 = 1 << 8;
pub(crate) const DEC_DOWN_COMPACT_ONE: u32 = 1 << 9;
pub(crate) const DEC_FIXED_MIX: u32 = 1 << 10;
const DEC_ZERO_PHASE: u32 = 1 << 24;

tessera_device::device_module!(
    moe_decode_source,
    moe_decode_source_with = Cuda("moe_decode.kernel", MOE_DECODE)
);

tessera_registry::knob_table! {
    kernel "picked_trellis_decode" as DecodeMoeTune;
    max_rows = 8, knob 1..=32;
    max_rows_per_expert = 0, knob 0..=32;
    group_min_rows = 4, knob 2..=33;
    dual_ob_min_rows = 33, knob 1..=33;
    fc1_split_k = 0, knob 0..=8;
    fc1_split_k_wide = 0, knob 0..=8;
    atomic_mix = 0, knob 0..=1;
    compact_one = 1, knob 0..=1;
    evict, knob 0..=1, unset;
    chunk, knob 1..=4, unset;
    compact_chunk, knob 1..=8, unset;
    k3_min_blocks, knob 1..=16, unset;
    fc1_k3_min_blocks, knob 1..=16, unset;
    pmcgx_min_blocks, knob 1..=16, unset;
    gen_min_blocks, knob 1..=16, unset;
    max_rows = 32, chip "sm_121";
    max_rows_per_expert = 2, chip "sm_121";
    group_min_rows = 2, chip "sm_121";
    fc1_split_k = 8, chip "sm_121";
    fc1_split_k_wide = 6, chip "sm_121";
}

/// Decode kernel defines that knobs set.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DecKnobs {
    chunks: [Option<usize>; 2],
    evict: Option<usize>,
    k3_blk: Option<usize>,
    fc1_k3_blk: Option<usize>,
    pmcgx_blk: Option<usize>,
    gen_blk: Option<usize>,
}

impl DecKnobs {
    pub(crate) fn read(tune: &DecodeMoeTune<'_>) -> Self {
        Self {
            chunks: [tune.chunk(), tune.compact_chunk().or(tune.chunk())],
            evict: tune.evict(),
            k3_blk: tune.k3_min_blocks(),
            fc1_k3_blk: tune.fc1_k3_min_blocks(),
            pmcgx_blk: tune.pmcgx_min_blocks(),
            gen_blk: tune.gen_min_blocks(),
        }
    }

    /// The define and knob of an entry's minimum blocks.
    fn blk(self, entry: &str) -> (&'static str, Option<usize>) {
        let kind = entry
            .trim_start_matches("dec_fc1_")
            .trim_start_matches("dec_down_s_")
            .trim_start_matches("dec_down_d_");
        let fc1 = entry.starts_with("dec_fc1_");
        match (fc1, kind) {
            (true, "k4p5_pmul1x_f16_v3") => ("DEC_GEN_BLK", self.gen_blk),
            (_, k) if k.contains("gen") => ("DEC_GEN_BLK", self.gen_blk),
            (
                true,
                "k1p5_pmul1x_f16_v3" | "k2_pmul1x_f16_v3" | "k3_pmul1x_f16_v3" | "k4_pmul1x_f16_v3"
                | "k2_mcg_v3" | "k3_mcg_v3" | "k2_mul1_v3" | "k3_mul1_v3" | "k3_pmcgx_v3"
                | "k2_pmul1x_v3" | "k3_pmul1x_v3",
            ) => ("DEC_FC1_K3_BLK", self.fc1_k3_blk),
            (_, "mul1_v3") => ("DEC_PMUL1X_BLK", self.pmcgx_blk),
            (_, "pmul1x_v3") if !entry.starts_with("dec_down_s_") => {
                ("DEC_PMUL1X_BLK", self.pmcgx_blk)
            }
            (true, _) | (false, "pmcgx_v3") => ("DEC_PMCGX_BLK", self.pmcgx_blk),
            (false, _) => ("DEC_K3_BLK", self.k3_blk),
        }
    }

    /// Appends the defines `entry` reads.
    fn push(self, entry: &str, defs: &mut Vec<(&'static str, usize)>) {
        if let (def, Some(v)) = self.blk(entry) {
            defs.push((def, v));
        }
        for (def, c) in std::iter::zip(["DEC_CHUNK", "DEC_COMPACT_CHUNK"], self.chunks) {
            defs.extend(c.and_then(|c| entry.starts_with("dec_fc1_").then_some((def, c))));
        }
        if let Some(ev) = self.evict {
            defs.push(("DEC_EVICT", ev));
        }
    }
}

pub(crate) fn eff_split_k(
    tree: &Tree,
    tgt: tessera_registry::Target<'_>,
    tune: &DecodeMoeTune<'_>,
    base_ctas: usize,
) -> usize {
    if base_ctas > 800
        && tune.fc1_split_k_wide() > 0
        && tree
            .knobs
            .at("picked_trellis_decode", "fc1_split_k", &tgt)
            .is_none()
    {
        return tune.fc1_split_k_wide();
    }
    tune.fc1_split_k()
}

pub(crate) fn pick_split_k(hidden: usize, ffn: usize, max_slots: usize, knob_sk: usize) -> usize {
    let blk_per = hidden / BLOCK;
    if blk_per <= 1 {
        return 1;
    }
    let target = if knob_sk > 0 {
        knob_sk
    } else {
        match (ffn / BLOCK) * 2 * max_slots {
            ..=160 if blk_per >= 16 => 5,
            ..=800 => 4,
            801..=1600 => 2,
            _ => 1,
        }
    };
    let k_per = blk_per.div_ceil(target.min(blk_per));
    blk_per.div_ceil(k_per)
}

pub(crate) fn btab_chunk_words(grouped: bool) -> usize {
    if grouped { 512 } else { 64 }
}

/// Whether `rows` rows run grouped, and their weight slots.
pub(crate) fn decode_slots(
    tune: &DecodeMoeTune<'_>,
    rows: usize,
    total_rows: usize,
    count: usize,
) -> (bool, usize) {
    if rows >= tune.group_min_rows() {
        (true, max_tiles(total_rows, count, DEC_BM))
    } else {
        (false, total_rows)
    }
}

/// Hand entries by code: fc1, down_s, down_d names and smem.
macro_rules! dec_names {
    ($tag:literal) => {
        [
            concat!("dec_fc1_", $tag, "_v3"),
            concat!("dec_down_s_", $tag, "_v3"),
            concat!("dec_down_d_", $tag, "_v3"),
        ]
    };
}

macro_rules! dec_fast {
    ($(($book:literal, $k2:literal, $tag:literal, $wt:literal)),*) => {
        [$((($book, $k2), dec_names!($tag), dec_smem($wt))),*]
    };
}

type DecFast = ((u32, u32), [&'static str; 3], [usize; 3]);

const DEC_FAST: [DecFast; 16] = dec_fast![
    (0, 4, "k2_mcg", 1024),
    (0, 6, "k3_mcg", 1536),
    (0, 8, "k4_mcg", 2048),
    (1, 4, "k2_mul1", 1024),
    (1, 6, "k3_mul1", 1536),
    (1, 8, "k4_mul1", 2048),
    (2, 6, "k3_pmcgx", 1536),
    (2, 8, "k4_pmcgx", 2048),
    (3, 3, "k1p5_pmul1x_f16", 768),
    (3, 4, "k2_pmul1x_f16", 1024),
    (3, 6, "k3_pmul1x_f16", 1536),
    (3, 8, "k4_pmul1x_f16", 2048),
    (3, 9, "k4p5_pmul1x_f16", 2304),
    (4, 4, "k2_pmul1x", 1024),
    (4, 6, "k3_pmul1x", 1536),
    (4, 8, "k4_pmul1x", 2048)
];

const DEC_FALLBACK: [[&str; 3]; 5] = [
    dec_names!("k2_gen"),
    dec_names!("mul1"),
    dec_names!("pmcgx"),
    dec_names!("pmul1x"),
    dec_names!("gen"),
];

/// Entry `slot` (fc1, down_s, down_d) for `codes`, and its smem.
fn dec_pick(slot: usize, codes: &[(u32, u32)]) -> (&'static str, bool, usize) {
    let (k2, book) = codes[0];
    if codes.iter().all(|&c| c == (k2, book)) {
        for (code, names, smem) in DEC_FAST {
            if code == (book, k2) {
                return (names[slot], false, smem[slot]);
            }
        }
    }
    if slot == 0 && codes.contains(&(9, 3)) {
        return ("dec_fc1_k4p5_gen_v3", true, dec_smem(2304)[slot]);
    }
    let k2_gen = codes.iter().any(|&(k2, book)| is_k2_form(k2, book));
    let idx = if k2_gen {
        0
    } else if codes.iter().all(|&(_, b)| b == 1) {
        1
    } else if codes.iter().all(|&(_, b)| b == 2) {
        2
    } else if codes.iter().all(|&(_, b)| b == 4) {
        3
    } else {
        4
    };
    (DEC_FALLBACK[idx][slot], k2_gen, dec_smem(2048)[slot])
}

fn push_dec_prune(defs: &mut Vec<(&'static str, usize)>, entry: &str) {
    let fast = DEC_FAST.iter().find(|f| f.1.contains(&entry));
    let (book, k2) = match fast {
        Some(&((book, k2), ..)) => (book as usize, Some(k2 as usize)),
        None if entry.ends_with("_mul1_v3") => (1, None),
        None if entry.ends_with("_pmcgx_v3") => (2, None),
        None if entry.ends_with("_pmul1x_v3") => (4, None),
        None => (0, None),
    };
    defs.push(("DEC_ONLY_BOOK", book));
    if let Some(k2) = k2 {
        defs.push(("DEC_ONLY_K2", k2));
        if k2.is_multiple_of(2) {
            defs.push(("DEC_ONLY_K", k2 / 2));
        }
    }
}

fn fc1_entry(k: &DecFc1) -> (&'static str, bool) {
    let (entry, k2_gen, _) = dec_pick(0, &[(k.gk2, k.gbook), (k.uk2, k.ubook)]);
    (entry, k2_gen)
}

fn fc1_smem(k: &DecFc1) -> usize {
    dec_pick(0, &[(k.gk2, k.gbook), (k.uk2, k.ubook)]).2
}

fn fc1_source(k: &DecFc1) -> Source {
    let (entry, k2_gen) = fc1_entry(k);
    let mut defs = vec![("DEC_ONLY_KIND", 1usize)];
    if k2_gen && (k.gk2 == 9 || k.uk2 == 9) {
        defs.push(("TRELLIS_K4P5", 1));
    }
    if k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    } else {
        push_dec_prune(&mut defs, entry);
    }
    k.knobs.push(entry, &mut defs);
    moe_decode_source_with(entry, defs)
}

/// Fused decode split-K rotated trellis gate, up, and SwiGLU prep.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_fc1",
    order = Order::PerConfig,
    source = fc1_source(self),
    launches = fc1_launches,
    load = fc1_load,
    load_key = tessera_lower::load_key((
        self.rows,
        self.total_rows,
        self.hidden,
        self.ffn,
        self.count,
        self.repeat,
        self.max_slots,
        self.split_k,
        self.flags,
        self.gate_form.name(),
        self.up_form.name(),
    )),
    sizes = [self.rows, self.hidden, self.ffn, self.split_k],
    work = self.max_slots
        * if (self.flags & DEC_PLAIN_RELU2) != 0 { 1 } else { 2 }
        * self.hidden
        * self.ffn,
    accepts = fc1_accepts,
    emits = f32_only,
    needs = dtr_needs(fc1_smem(self)),
    unproven,
    pdl,
)]
pub(crate) struct DecFc1 {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) repeat: usize,
    pub(crate) first: usize,
    pub(crate) scale_firsts: [usize; 5],
    pub(crate) max_slots: usize,
    pub(crate) split_k: usize,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) flags: u32,
    pub(crate) up_cap: f32,
    pub(crate) gate_cap: f32,
    pub(crate) gate_form: &'static dyn Stored,
    pub(crate) up_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}

fn fc1_accepts(k: &DecFc1, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_IN) != 0;
    match input {
        0 => x_accepts((k.flags & DEC_X_BF16) != 0, form),
        1 => form.name() == "u32",
        2 => form.name() == k.gate_form.name(),
        5 => form.name() == k.up_form.name(),
        3 | 4 | 6 | 7 | 8 => form.name() == "f32",
        9 if has_sg => x_accepts((k.flags & DEC_SIGNS_IN_BF16) != 0, form),
        _ => false,
    }
}

fn fc1_launches(k: &DecFc1, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_IN) != 0;
    let chunks = k.ffn / BLOCK;
    vec![Launch {
        args: vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.scale_firsts[0] * k.hidden),
            Arg::at(step.reads[4], k.scale_firsts[1] * k.ffn),
            step.read(5),
            Arg::at(step.reads[6], k.scale_firsts[2] * k.hidden),
            Arg::at(step.reads[7], k.scale_firsts[3] * k.ffn),
            Arg::at(step.reads[8], k.scale_firsts[4] * k.ffn),
            step.read(if has_sg { 9 } else { 0 }),
            step.out(),
            step.out_at(1),
            step.out_at(2),
            Arg::count(k.total_rows),
            Arg::count(k.hidden),
            Arg::count(k.ffn),
            Arg::count(k.count),
            Arg::count(k.repeat),
            Arg::count(k.first),
            Arg::count(k.split_k),
            Arg::value(&k.gk2),
            Arg::value(&k.gbook),
            Arg::value(&k.uk2),
            Arg::value(&k.ubook),
            Arg::value(&k.flags),
            Arg::value(&k.up_cap),
            Arg::value(&k.gate_cap),
        ],
        shape: Shape::Grid {
            across: chunks
                * if (k.flags & DEC_PLAIN_RELU2) != 0 {
                    1
                } else {
                    2
                }
                * k.split_k,
            down: k.max_slots,
            threads: THREADS,
        },
    }]
}

fn fc1_load(k: &DecFc1, _: usize) -> Option<Load> {
    let x_elem = elem((k.flags & DEC_X_BF16) != 0);
    let x_rows = k.total_rows / k.repeat;
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let plain = (k.flags & DEC_PLAIN_RELU2) != 0;
    let mats = if plain { 1 } else { 2 };
    let chunks = k.ffn / BLOCK;
    let bwords = btab_chunk_words(grouped);
    let gate_bytes = k.gate_form.bytes(k.max_slots * k.hidden * k.ffn) as f64;
    let up_bytes = k.up_form.bytes(k.max_slots * k.hidden * k.ffn) as f64;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mid_bytes = (4 * mats * k.split_k * k.total_rows * k.ffn) as f64;
    let mid_dram = if plain { mid_bytes } else { 0.0 };
    let btab_bytes = (4 * k.max_slots * chunks * bwords) as f64;
    let mut reads = vec![
        gate_bytes,
        (x_elem * x_rows * k.hidden) as f64,
        ids_bytes as f64,
        (4 * mats * k.max_slots * k.hidden) as f64,
        (4 * (mats + 1) * k.max_slots * k.ffn) as f64,
        mid_dram,
    ];
    if !plain {
        reads.push(up_bytes);
    }
    if (k.flags & DEC_HAS_SIGNS_IN) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_IN_BF16) != 0);
        reads.push((sg_elem * k.hidden) as f64);
    }
    // Grouped slots merge repeated experts into fewer CTAs.
    let active_slots = if grouped {
        (k.max_slots * 2 / 3).max(1)
    } else {
        k.max_slots
    };
    let threads = chunks * mats * k.split_k * active_slots * THREADS;
    let trips = (k.hidden / BLOCK).div_ceil(k.split_k) as f64;
    let mut load = Load {
        threads,
        group: THREADS,
        trips,
        reads,
        written: btab_bytes + mid_dram,
        flight: 6.5,
        group_bytes: fc1_smem(k) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    load.trip.loads = 1.0;
    load.trip.width = 4.0 + mid_bytes / (threads as f64 * trips).max(1.0);
    load.trip.held = 64.0;
    Some(load)
}

fn down_entry(k: &DecDown) -> (&'static str, bool) {
    let (entry, k2_gen, _) = dec_pick(1 + usize::from(k.dual_ob), &[(k.dk2, k.dbook)]);
    (entry, k2_gen)
}

fn down_smem(k: &DecDown) -> usize {
    dec_pick(1 + usize::from(k.dual_ob), &[(k.dk2, k.dbook)]).2
}

fn down_source(k: &DecDown) -> Source {
    let (entry, k2_gen) = down_entry(k);
    let mut defs = vec![("DEC_ONLY_KIND", if k.dual_ob { 3usize } else { 2usize })];
    if k2_gen {
        defs.push(("DEC_ONLY_K2_GEN", 1));
    } else {
        push_dec_prune(&mut defs, entry);
    }
    k.knobs.push(entry, &mut defs);
    moe_decode_source_with(entry, defs)
}

/// Fused decode trellis down projection, rows or atomic mix.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_trellis_dec_down",
    source = down_source(self),
    order = if (self.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 { Order::PerConfig } else { Order::Any },
    launches = down_launches,
    load = down_load,
    needs = dtr_needs(down_smem(self)),
    accepts = down_accepts,
    emits = down_emits,
    sizes = [self.rows, self.out_dim, self.ffn],
    work = self.max_slots * self.out_dim * self.ffn,
    load_key = tessera_lower::load_key((
        self.rows,
        self.total_rows,
        self.out_dim,
        self.ffn,
        self.count,
        self.k_top,
        self.max_slots,
        self.dual_ob,
        self.flags,
        self.down_form.name(),
    )),
    unproven,
    pdl,
)]
pub(crate) struct DecDown {
    pub(crate) rows: usize,
    pub(crate) total_rows: usize,
    pub(crate) out_dim: usize,
    pub(crate) ffn: usize,
    pub(crate) count: usize,
    pub(crate) k_top: usize,
    pub(crate) first: usize,
    pub(crate) sv_first: usize,
    pub(crate) max_slots: usize,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) dual_ob: bool,
    pub(crate) flags: u32,
    pub(crate) down_form: &'static dyn Stored,
    pub(crate) knobs: DecKnobs,
}

fn down_emits(k: &DecDown, form: &dyn Stored) -> bool {
    let want = if (k.flags & DEC_OUT_BF16) != 0 {
        "bf16"
    } else {
        "f32"
    };
    form.name() == want
}

fn down_accepts(k: &DecDown, input: usize, form: &dyn Stored) -> bool {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    match input {
        0 | 3 => form.name() == "f32",
        1 => form.name() == "u32",
        2 => form.name() == k.down_form.name(),
        4 => x_accepts((k.flags & DEC_W_BF16) != 0, form),
        5 if has_sg => x_accepts((k.flags & DEC_SIGNS_OUT_BF16) != 0, form),
        _ => false,
    }
}

pub(crate) fn down_two_phase(
    out_rows: usize,
    out_dim: usize,
    down_grid: usize,
    dual_ob: bool,
    zero_args: Vec<Arg>,
    main_args: Vec<Arg>,
) -> Vec<Launch> {
    let n_ob = out_dim / BLOCK;
    let across = if dual_ob { n_ob.div_ceil(2) } else { n_ob };
    vec![
        Launch {
            args: zero_args,
            shape: Shape::Grid {
                across: (out_rows * out_dim / 4).div_ceil(THREADS),
                down: 1,
                threads: THREADS,
            },
        },
        Launch {
            args: main_args,
            shape: Shape::Grid {
                across,
                down: down_grid,
                threads: THREADS,
            },
        },
    ]
}

fn down_launches(k: &DecDown, step: &Step) -> Vec<Launch> {
    let has_sg = (k.flags & DEC_HAS_SIGNS_OUT) != 0;
    let fixed_mix = (k.flags & DEC_FIXED_MIX) != 0;
    let make_args = |flags: u32| {
        vec![
            step.read(0),
            step.read(1),
            step.read(2),
            Arg::at(step.reads[3], k.sv_first * k.out_dim),
            step.read(4),
            step.read(if has_sg { 5 } else { 0 }),
            step.out(),
            step.out_at(if fixed_mix { 1 } else { 0 }),
            step.out_at(if fixed_mix { 2 } else { 0 }),
            Arg::count(k.total_rows),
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
    if (k.flags & (DEC_NO_MIX | DEC_FIXED_MIX)) != 0 {
        let n_ob = k.out_dim / BLOCK;
        let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
        return vec![Launch {
            args: make_args(k.flags),
            shape: Shape::Grid {
                across,
                down: k.max_slots,
                threads: THREADS,
            },
        }];
    }
    down_two_phase(
        k.rows,
        k.out_dim,
        k.max_slots,
        k.dual_ob,
        make_args(k.flags | DEC_ZERO_PHASE),
        make_args(k.flags),
    )
}

fn down_load(k: &DecDown, _: usize) -> Option<Load> {
    let n_ob = k.out_dim / BLOCK;
    let across = if k.dual_ob { n_ob.div_ceil(2) } else { n_ob };
    let grouped = (k.flags & DEC_GROUPED) != 0;
    let no_mix = (k.flags & DEC_NO_MIX) != 0;
    let chunks = k.ffn / BLOCK;
    let ids_bytes = if grouped {
        4 * meta_len(k.total_rows, k.count, DEC_BM)
    } else {
        4 * k.total_rows
    };
    let mut reads = vec![
        k.down_form.bytes(k.max_slots * k.out_dim * k.ffn) as f64,
        (4 * k.max_slots * chunks * btab_chunk_words(grouped)) as f64,
        ids_bytes as f64,
        (4 * k.max_slots * k.out_dim) as f64,
    ];
    if !no_mix {
        reads.push((elem((k.flags & DEC_W_BF16) != 0) * k.total_rows) as f64);
    }
    if (k.flags & DEC_HAS_SIGNS_OUT) != 0 {
        let sg_elem = elem((k.flags & DEC_SIGNS_OUT_BF16) != 0);
        reads.push((sg_elem * k.out_dim) as f64);
    }
    let out_elem = elem((k.flags & DEC_OUT_BF16) != 0);
    let out_rows = if no_mix { k.total_rows } else { k.rows };
    let mut load = Load {
        threads: across * k.max_slots * THREADS,
        group: THREADS,
        trips: chunks as f64,
        reads,
        written: (out_elem * out_rows * k.out_dim) as f64,
        flight: 1024.0,
        group_bytes: down_smem(k) as f64,
        ..Load::default()
    };
    load.trip.fresh = 1.0;
    Some(load)
}

pub(crate) fn match_signs_in(tree: &Tree, x_t: T, hidden: usize) -> Option<(T, bool, T, bool)> {
    if tree.root(x_t) {
        return None;
    }
    let node = tree.node(x_t);
    if node.term != Term::Stage(Stage::Mul) {
        return None;
    }
    let &[a, b] = node.args.as_slice() else {
        return None;
    };
    for (src, vec) in [(a, b), (b, a)] {
        let vn = tree.node(vec);
        let sn = tree.node(src);
        if tree.leaf(vec)
            && vn.shape == [hidden]
            && matches!(vn.form.name(), "f32" | "bf16")
            && matches!(sn.form.name(), "f32" | "bf16")
            && tree.elements(src) == tree.elements(x_t)
        {
            return Some((src, sn.form.name() == "bf16", vec, vn.form.name() == "bf16"));
        }
    }
    None
}

pub(crate) struct MoeChain {
    /// The Mix weights. A plain chain repeats `down_reads[4]`.
    pub(crate) w_t: T,
    pub(crate) rows: usize,
    pub(crate) k_top: usize,
    pub(crate) out_dim: usize,
    pub(crate) total_rows: usize,
    pub(crate) down: Coded,
    pub(crate) down_reads: Vec<T>,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) gate: Coded,
    pub(crate) gate_reads: Vec<T>,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) up: Coded,
    pub(crate) up_reads: Vec<T>,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    pub(crate) x_in: T,
    pub(crate) x_bf16: bool,
    pub(crate) signs_in: Option<(T, bool)>,
    pub(crate) pre_min: usize,
}

/// Coded down, gate and up of a gated MoE chain.
pub(crate) struct CodedChain {
    pub(crate) down: Coded,
    pub(crate) down_reads: Vec<T>,
    pub(crate) dk2: u32,
    pub(crate) dbook: u32,
    pub(crate) gate: Coded,
    pub(crate) gate_reads: Vec<T>,
    pub(crate) gk2: u32,
    pub(crate) gbook: u32,
    pub(crate) up: Coded,
    pub(crate) up_reads: Vec<T>,
    pub(crate) uk2: u32,
    pub(crate) ubook: u32,
    /// The compute all three projections share.
    pub(crate) compute: Compute,
}

/// Walks the rotated trellis down, gate and up below `down_at`.
pub(crate) fn walk_chain(tree: &Tree, down_at: T) -> Option<CodedChain> {
    let (down, down_reads) = Coded::find_capped(tree, down_at, BLOCK)?;
    let (dk2, dbook) = parse_trellis(&down)?;
    if !down.turned || !matches!(down.post, 0 | 1) || down.repeat != 1 {
        return None;
    }

    let gate_t = down_reads[0];
    let (gate, gate_reads) = (!tree.root(gate_t))
        .then(|| Coded::find_capped(tree, gate_t, BLOCK))
        .flatten()?;
    let (gk2, gbook) = parse_trellis(&gate)?;
    let gate_ok = gate.turned
        && matches!(gate.post, 2 | 4 | 7)
        && (gate.rows, gate.n, gate.count, gate.first, gate_reads[2])
            == (down.rows, down.k, down.count, down.first, down_reads[2]);
    if !gate_ok {
        return None;
    }

    let up_t = *gate_reads.get(5)?;
    let (up, up_reads) = (!tree.root(up_t))
        .then(|| Coded::find_capped(tree, up_t, BLOCK))
        .flatten()?;
    let (uk2, ubook) = parse_trellis(&up)?;
    let up_ok = up.turned
        && matches!(up.post, 0 | 3 | 6)
        && (
            up.rows,
            up.n,
            up.k,
            up.count,
            up.first,
            up.repeat,
            up_reads[0],
            up_reads[2],
        ) == (
            gate.rows,
            gate.n,
            gate.k,
            gate.count,
            gate.first,
            gate.repeat,
            gate_reads[0],
            gate_reads[2],
        );
    if !up_ok {
        return None;
    }

    let compute = coded_compute(tree, down_at, down_reads.get(5).copied())?;
    let shared = [(gate_t, Some(up_t)), (up_t, None)]
        .into_iter()
        .all(|(node_t, skip)| coded_compute(tree, node_t, skip) == Some(compute));
    shared.then_some(CodedChain {
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        compute,
    })
}

/// A Mix over the top-k axis of down rows.
pub struct MixSite {
    pub down_at: T,
    pub w_t: T,
    pub rows: usize,
    pub k_top: usize,
    pub out_dim: usize,
    pub w_bf16: bool,
    pub out_bf16: bool,
}

pub fn match_mix(tree: &Tree, at: T) -> Option<MixSite> {
    let node = tree.node(at);
    let Term::Op(Op::Mix(axis)) = node.term else {
        return None;
    };
    if !matches!(node.form.name(), "f32" | "bf16") {
        return None;
    }
    let &[down_at, w_t] = node.args.as_slice() else {
        return None;
    };
    if tree.root(down_at) || !matches!(tree.node(w_t).form.name(), "f32" | "bf16") {
        return None;
    }
    let ax = axis as usize;
    let xs = &tree.node(down_at).shape;
    if xs.len() < 2 || ax + 2 != xs.len() {
        return None;
    }
    let k_top = xs[ax];
    let rows: usize = xs[..ax].iter().product();
    let out_dim = xs[ax + 1];
    if rows == 0
        || k_top <= 1
        || u16::try_from(k_top).is_err()
        || tree.elements(w_t) != rows * k_top
        || tree.elements(at) != rows * out_dim
    {
        return None;
    }
    Some(MixSite {
        down_at,
        w_t,
        rows,
        k_top,
        out_dim,
        w_bf16: tree.node(w_t).form.name() == "bf16",
        out_bf16: node.form.name() == "bf16",
    })
}

pub(crate) fn match_moe_chain(tree: &Tree, at: T) -> Option<MoeChain> {
    let MixSite {
        down_at,
        w_t,
        rows,
        k_top,
        out_dim,
        ..
    } = match_mix(tree, at)?;
    let total_rows = rows * k_top;
    let CodedChain {
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        compute,
    } = walk_chain(tree, down_at)?;
    if compute != Compute::Bf16 || (down.n, down.rows) != (out_dim, total_rows) {
        return None;
    }
    let pre_min = prefill_min_rows(tree, rows, down.count);
    let (x_in, x_bf16, signs_in) = match match_signs_in(tree, gate_reads[0], gate.k) {
        Some((src, src_bf16, vec, vec_bf16)) => (src, src_bf16, Some((vec, vec_bf16))),
        None => (gate_reads[0], gate.x_bf16, None),
    };
    Some(MoeChain {
        w_t,
        rows,
        k_top,
        out_dim,
        total_rows,
        down,
        down_reads,
        dk2,
        dbook,
        gate,
        gate_reads,
        gk2,
        gbook,
        up,
        up_reads,
        uk2,
        ubook,
        x_in,
        x_bf16,
        signs_in,
        pre_min,
    })
}

/// Fuses decode rotated trellis MoE stages through Mix.
fn propose_decode(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    let Some(m) = match_moe_chain(tree, at) else {
        return propose_plain_decode(tree, at);
    };
    let tgt = crate::plan_target(tree, m.rows);
    let tune = DecodeMoeTune::at(&tree.knobs, tgt);
    let max_rpe = tune.max_rows_per_expert();
    let rpe_cap = (m.rows > 8 && max_rpe > 0).then(|| m.down.count.saturating_mul(max_rpe));
    if m.rows > tune.max_rows()
        || m.total_rows >= m.pre_min
        || rpe_cap.is_some_and(|cap| m.total_rows >= cap)
    {
        return None;
    }
    let (grouped, max_slots) = decode_slots(&tune, m.rows, m.total_rows, m.down.count);
    let knob_sk = eff_split_k(tree, tgt, &tune, (m.gate.n / BLOCK) * 2 * max_slots);
    let split_k = pick_split_k(m.gate.k, m.gate.n, max_slots, knob_sk);
    let sk_ways: Vec<usize> = if knob_sk > 0 || split_k == 1 {
        vec![split_k]
    } else {
        vec![1, split_k]
    };
    let w_bf16 = tree.node(m.w_t).form.name() == "bf16";
    let out_bf16 = tree.node(at).form.name() == "bf16";
    let chain = DecodeChain {
        chain: m,
        mix: Some((w_bf16, out_bf16)),
        grouped,
        max_slots,
        sk_ways,
    };
    Some(emit_decode_drafts(tree, chain, &tune))
}

cuda_rule!("picked_trellis_decode", propose_decode);
