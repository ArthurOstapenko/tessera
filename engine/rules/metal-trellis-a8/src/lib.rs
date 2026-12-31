//! Int8 activation prefill for rotated f16 books on Metal.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

/// Kernel text, placed after the trellis and tensor-op text.
pub const A8_METAL: &str = include_str!("a8.metal");

/// The pmul1x-f16 and mul1-f16 codebook indices.
const PMUL1X_F16: u32 = 3;
const MUL1_F16: u32 = 5;

/// Inputs of one rotation block.
const BLOCK: usize = 128;

/// Rows of one tensor-op tile, as `TM_TX_ROWS`.
const ROWS: usize = 64;

/// Rows of one block-scaled A8 tile, halving accumulator registers.
const BLK_ROWS: usize = 32;

const THREADS: usize = 256;

/// Matmul group bytes: two int8 tiles and staged row scales.
pub const SMEM: usize = 2 * 128 * 72 + ROWS * 4;

/// Group memory for dense A8 matmul of height `bm`.
pub fn dense_smem(bm: usize, mode: u32) -> usize {
    if mode == 1 {
        2 * 128 * 32 + bm * 4
    } else {
        SMEM
    }
}

/// Matmul tile rows for A8 `mode`.
pub fn tile_rows(mode: u32) -> usize {
    if mode == 2 { BLK_ROWS } else { ROWS }
}

/// The largest int8 product, weights and activations both.
const MAX_PRODUCT: usize = 127 * 127;

/// A8 mode: 0 off, 1 row scales, 2 block scales.
pub fn mode([on, block]: [usize; 2], [k2, book]: [u32; 2], turned: bool, k: usize) -> u32 {
    // Row scales hold one int32 sum over all of `k`.
    let fits = block != 0 || k.saturating_mul(MAX_PRODUCT) <= i32::MAX as usize;
    let form = (book == PMUL1X_F16 && matches!(k2, 3..=6 | 8 | 9))
        || (book == MUL1_F16 && matches!(k2, 4 | 6 | 8 | 10 | 12));
    if on == 0 || !turned || !form || !fits {
        return 0;
    }
    1 + u32::from(block != 0)
}

macro_rules! a8_dense_row {
    ($kn:literal) => {
        [
            concat!("tm_densetx16_a8tok_", $kn),
            concat!("tm_densetx32_a8tok_", $kn),
            concat!("tm_densetx48_a8tok_", $kn),
            concat!("tm_densetx_a8tok_", $kn),
            concat!("tm_densetx128_a8tok_", $kn),
        ]
    };
}

macro_rules! a8_tok_row {
    ($pfx:literal, $kn:literal) => {
        [
            concat!("tm_", $pfx, "16_a8tok_", $kn),
            concat!("tm_", $pfx, "32_a8tok_", $kn),
            concat!("tm_", $pfx, "_a8tok_", $kn),
            concat!("tm_", $pfx, "128_a8tok_", $kn),
        ]
    };
}

macro_rules! a8_blk_row {
    ($kn:literal) => {
        [
            concat!("tm_picktx16_a8blk_", $kn),
            concat!("tm_picktx32_a8blk_", $kn),
        ]
    };
}

fn dense_tok_tier(bm: usize) -> usize {
    match bm {
        16 => 0,
        32 => 1,
        48 => 2,
        64 => 3,
        128 => 4,
        _ => panic!("unsupported dense A8 token bm {bm}"),
    }
}

fn tok_tier(bm: usize) -> usize {
    match bm {
        16 => 0,
        32 => 1,
        64 => 2,
        128 => 3,
        _ => panic!("unsupported A8 token bm {bm}"),
    }
}

/// Dense matmul entry for tile height, book, width, and `mode`.
pub fn dense_entry(bm: usize, book: u32, bits: u32, mode: u32) -> &'static str {
    const FIXED: &[(u32, u32, [&str; 5])] = &[
        (PMUL1X_F16, 4, a8_dense_row!("k2")),
        (PMUL1X_F16, 5, a8_dense_row!("k2p5")),
        (PMUL1X_F16, 6, a8_dense_row!("k3")),
        (PMUL1X_F16, 8, a8_dense_row!("k4")),
        (PMUL1X_F16, 9, a8_dense_row!("k4p5")),
        (MUL1_F16, 10, a8_dense_row!("m1f_k5")),
        (MUL1_F16, 12, a8_dense_row!("m1f_k6")),
    ];
    match mode {
        2 => match book {
            MUL1_F16 => "tm_densetx_a8_m1f_blk",
            _ => "tm_densetx_a8_blk",
        },
        1 => {
            let tier = dense_tok_tier(bm);
            if let Some((_, _, row)) = FIXED.iter().find(|&&(bk, k, _)| bk == book && k == bits) {
                return row[tier];
            }
            if book == MUL1_F16 {
                [
                    "tm_densetx16_a8_m1f_tok",
                    "tm_densetx32_a8_m1f_tok",
                    "tm_densetx48_a8_m1f_tok",
                    "tm_densetx_a8_m1f_tok",
                    "tm_densetx128_a8_m1f_tok",
                ][tier]
            } else {
                [
                    "tm_densetx16_a8_tok",
                    "tm_densetx32_a8_tok",
                    "tm_densetx48_a8_tok",
                    "tm_densetx_a8_tok",
                    "tm_densetx128_a8_tok",
                ][tier]
            }
        }
        _ => panic!("no A8 entry for mode {mode}"),
    }
}

/// Prep words: int8 rows padded to `pad`-row tiles, then scales.
pub fn prep_words(m: usize, k: usize, mode: u32, pad: usize) -> usize {
    let rows = m.next_multiple_of(pad.max(1));
    let scales = if mode == 2 { rows * (k / BLOCK) } else { rows };
    rows * k / 4 + scales
}

/// Maximum picked A8 tile height for `mode`.
pub fn pick_max_bm(mode: u32) -> usize {
    match mode {
        1 => 128,
        2 => BLK_ROWS,
        _ => ROWS,
    }
}

/// Group memory for picked A8 matmul of height `bm`.
pub fn pick_smem(bm: usize, mode: u32) -> usize {
    if mode == 1 {
        return 2 * 128 * 32 + bm * 4 + bm * 4;
    }
    let rs = if mode == 2 { 2 * bm * 4 } else { bm * 4 };
    2 * 128 * 72 + rs + bm * 4
}

/// Picked A8 prep words: tiled int8 rows, then scales.
pub fn pick_prep_words(tiles: usize, bm: usize, k: usize, mode: u32) -> usize {
    let rows = tiles * bm;
    let scales = if mode == 2 { rows * (k / BLOCK) } else { rows };
    rows * k / 4 + scales
}

/// Picked matmul entry for tile height, book, width, and `mode`.
pub fn pick_entry(bm: usize, book: u32, bits: u32, mode: u32) -> &'static str {
    const TOK_FIXED: &[(u32, u32, [&str; 4])] = &[
        (PMUL1X_F16, 4, a8_tok_row!("picktx", "k2")),
        (PMUL1X_F16, 5, a8_tok_row!("picktx", "k2p5")),
        (PMUL1X_F16, 6, a8_tok_row!("picktx", "k3")),
        (PMUL1X_F16, 8, a8_tok_row!("picktx", "k4")),
        (PMUL1X_F16, 9, a8_tok_row!("picktx", "k4p5")),
        (MUL1_F16, 10, a8_tok_row!("picktx", "m1f_k5")),
        (MUL1_F16, 12, a8_tok_row!("picktx", "m1f_k6")),
    ];
    const BLK_FIXED: &[(u32, u32, [&str; 2])] = &[
        (PMUL1X_F16, 4, a8_blk_row!("k2")),
        (PMUL1X_F16, 5, a8_blk_row!("k2p5")),
        (PMUL1X_F16, 6, a8_blk_row!("k3")),
        (PMUL1X_F16, 8, a8_blk_row!("k4")),
        (PMUL1X_F16, 9, a8_blk_row!("k4p5")),
        (MUL1_F16, 10, a8_blk_row!("m1f_k5")),
        (MUL1_F16, 12, a8_blk_row!("m1f_k6")),
    ];
    if mode == 2 {
        let tier = match bm {
            16 => 0,
            32 => 1,
            _ => panic!("unsupported picked A8 bm {bm} mode {mode}"),
        };
        if let Some((_, _, row)) = BLK_FIXED
            .iter()
            .find(|&&(bk, k, _)| bk == book && k == bits)
        {
            return row[tier];
        }
        return if book == MUL1_F16 {
            ["tm_picktx16_a8_m1f_blk", "tm_picktx32_a8_m1f_blk"][tier]
        } else {
            ["tm_picktx16_a8_blk", "tm_picktx32_a8_blk"][tier]
        };
    }
    let tier = tok_tier(bm);
    if let Some((_, _, row)) = TOK_FIXED
        .iter()
        .find(|&&(bk, k, _)| bk == book && k == bits)
    {
        return row[tier];
    }
    if book == MUL1_F16 {
        [
            "tm_picktx16_a8_m1f_tok",
            "tm_picktx32_a8_m1f_tok",
            "tm_picktx_a8_m1f_tok",
            "tm_picktx128_a8_m1f_tok",
        ][tier]
    } else {
        [
            "tm_picktx16_a8_tok",
            "tm_picktx32_a8_tok",
            "tm_picktx_a8_tok",
            "tm_picktx128_a8_tok",
        ][tier]
    }
}

/// Rotates picked tile rows and quantizes them to int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_prep_a8",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm, self.mode as usize],
    work = self.rows * self.k,
    accepts = pick_prep_accepts,
    emits = f32_only,
    needs = Needs::metal(THREADS, if self.mode == 2 { 0 } else { (THREADS / 32) * 8 }),
    order = Order::PerConfig,
    source = Source::metal(self.text, if self.mode == 2 { "tm_picka8_prep_blk" } else { "tm_picka8_prep_tok" }),
    launches = pick_prep_launches,
    load = pick_prep_load,
    shared,
)]
pub struct PickA8Prep {
    pub rows: usize,
    pub k: usize,
    pub count: usize,
    pub repeat: usize,
    pub bm: usize,
    pub tiles: usize,
    pub su_first: usize,
    pub su_code: u32,
    pub su_form: &'static str,
    pub su_bytes_per_elem: usize,
    pub mode: u32,
    /// Byte offset of indirect grid in `ids`, if used.
    pub indirect_offset: Option<usize>,
    pub text: &'static str,
}

fn pick_prep_accepts(p: &PickA8Prep, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        form.name() == p.su_form
    } else {
        form.name() == "f32"
    }
}

fn pick_prep_across(p: &PickA8Prep) -> usize {
    if p.mode == 2 {
        p.k / BLOCK
    } else {
        p.bm.div_ceil((p.bm / 4).max(1))
    }
}

fn pick_prep_load(p: &PickA8Prep, _: usize) -> Option<Load> {
    let kb = p.k / BLOCK;
    let passes = if p.mode == 1 && kb > 48 { 2.0 } else { 1.0 };
    let across = pick_prep_across(p);
    let rpt = if p.mode == 2 { 1 } else { (p.bm / 4).max(1) };
    let su_bytes = if p.su_code == 2 {
        (2 * p.count * kb) as f64
    } else {
        (p.su_bytes_per_elem * p.count * p.k) as f64
    };
    Some(Load {
        threads: across * p.tiles * THREADS,
        group: THREADS,
        trips: if p.mode == 2 {
            1.0
        } else {
            (kb.div_ceil(THREADS / 32) * rpt) as f64 * passes
        },
        reads: vec![
            (4 * (p.rows / p.repeat) * p.k) as f64 * passes,
            (4 * (1 + 3 * p.tiles + p.rows)) as f64,
            su_bytes * passes,
        ],
        written: (4 * pick_prep_words(p.tiles, p.bm, p.k, p.mode)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn pick_prep_launches(p: &PickA8Prep, step: &Step) -> Vec<Launch> {
    let across = pick_prep_across(p);
    let mut args = vec![
        step.read(0),
        step.read(1),
        Arg::at(step.reads[2], p.su_first * p.k),
        step.out(),
    ];
    for c in [p.rows, p.k, p.count, p.repeat, p.bm] {
        args.push(Arg::count(c));
    }
    args.push(Arg::value(&p.su_code));
    let shape = match p.indirect_offset {
        Some(off) => Shape::indirect(step.reads[1], off, THREADS),
        None => Shape::grid((across, p.tiles), THREADS),
    };
    vec![Launch { args, shape }]
}

/// Rotates rows and quantizes them to int8 with their scales.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "trellis_prep_a8",
    sizes = [self.m, self.k],
    work = self.m * self.k,
    accepts = f32_reads,
    emits = f32_only,
    // Group memory: one row amax per simdgroup for token-scale mode.
    needs = Needs::metal(THREADS, if self.mode == 2 { 0 } else { (THREADS / 32) * 4 }),
    order = Order::PerConfig,
    source = Source::metal(self.text, prep_entry(self.k, self.mode)),
    launches = prep_launches,
    load = prep_load,
    load_key = tessera_lower::load_key((self.m, self.k, self.pad, self.mode)),
)]
pub struct A8Prep {
    pub m: usize,
    pub k: usize,
    pub pad: usize,
    pub mode: u32,
    /// The library text that holds `A8_METAL`.
    pub text: &'static str,
}

fn f32_reads(_: &A8Prep, _: usize, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn f32_only<T>(_: &T, form: &dyn Stored) -> bool {
    form.name() == "f32"
}

fn prep_entry(k: usize, mode: u32) -> &'static str {
    if mode == 2 {
        "tm_a8_prep_blk"
    } else if k / BLOCK <= 8 {
        "tm_a8_prep_tok8"
    } else {
        "tm_a8_prep"
    }
}

fn prep_grid(m: usize, k: usize, mode: u32, pad: usize) -> (usize, usize) {
    let rows = m.next_multiple_of(pad.max(1));
    let kb = k / BLOCK;
    if mode == 2 {
        (kb, rows.div_ceil(8))
    } else {
        let sh = if kb <= 1 {
            0
        } else if kb <= 2 {
            1
        } else if kb <= 4 {
            2
        } else {
            3
        };
        let rpt = 8 >> sh;
        (1, rows.div_ceil(rpt))
    }
}

fn prep_load(p: &A8Prep, _: usize) -> Option<Load> {
    let kb = p.k / BLOCK;
    let passes = if p.mode == 1 && kb > 56 { 2.0 } else { 1.0 };
    let (across, down) = prep_grid(p.m, p.k, p.mode, p.pad);
    let trips = if p.mode == 2 {
        1.0
    } else {
        kb.div_ceil(THREADS / 32) as f64 * passes
    };
    Some(Load {
        threads: across * down * THREADS,
        group: THREADS,
        trips,
        reads: vec![(4 * p.m * p.k) as f64 * passes, (4 * p.k) as f64 * passes],
        written: (4 * prep_words(p.m, p.k, p.mode, p.pad)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let (across, down) = prep_grid(p.m, p.k, p.mode, p.pad);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
        Arg::count(p.pad),
    ];
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}
