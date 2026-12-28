//! Int8 activation prefill for rotated pmul1x-f16 on Metal tensor ops.

use tessera_graph::Order;
use tessera_lower::form::Load as Stored;
use tessera_lower::{Arg, Kernel, Launch, Load, Needs, Shape, Source, Step};

/// Kernel text, placed after the trellis and tensor-op text.
pub const A8_METAL: &str = include_str!("a8.metal");

/// The pmul1x-f16 codebook index.
const PMUL1X_F16: u32 = 3;

/// Inputs of one rotation block.
const BLOCK: usize = 128;

/// Rows of one tensor-op tile, as `TM_TX_ROWS`.
const ROWS: usize = 64;

/// Rows of one block-scaled A8 tile, halving accumulator registers.
const BLK_ROWS: usize = 32;

const THREADS: usize = 256;

/// Matmul group bytes: two int8 tiles and staged row scales.
pub const SMEM: usize = 2 * 128 * 72 + ROWS * 4;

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
    let form = book == PMUL1X_F16 && matches!(k2, 3..=6 | 8);
    if on == 0 || !turned || !form || !fits {
        return 0;
    }
    1 + u32::from(block != 0)
}

/// The matmul entry of a nonzero `mode`.
pub fn entry(mode: u32) -> &'static str {
    match mode {
        1 => "tm_densetx_a8_tok",
        2 => "tm_densetx_a8_blk",
        _ => panic!("no A8 entry for mode {mode}"),
    }
}

/// Prep words: int8 rows padded to tiles, then scales.
pub fn prep_words(m: usize, k: usize, mode: u32) -> usize {
    let rows = m.next_multiple_of(ROWS);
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

/// Picked matmul entry for tile height, `bits`, and `mode`.
pub fn pick_entry(bm: usize, bits: u32, mode: u32) -> &'static str {
    let tier = match bm {
        16 => 0,
        32 => 1,
        64 if mode == 1 => 2,
        128 if mode == 1 => 3,
        _ => panic!("unsupported picked A8 bm {bm} mode {mode}"),
    };
    const TOK_FIXED: &[(u32, [&str; 4])] = &[
        (
            4,
            [
                "tm_picktx16_a8tok_k2",
                "tm_picktx32_a8tok_k2",
                "tm_picktx_a8tok_k2",
                "tm_picktx128_a8tok_k2",
            ],
        ),
        (
            5,
            [
                "tm_picktx16_a8tok_k2p5",
                "tm_picktx32_a8tok_k2p5",
                "tm_picktx_a8tok_k2p5",
                "tm_picktx128_a8tok_k2p5",
            ],
        ),
        (
            6,
            [
                "tm_picktx16_a8tok_k3",
                "tm_picktx32_a8tok_k3",
                "tm_picktx_a8tok_k3",
                "tm_picktx128_a8tok_k3",
            ],
        ),
        (
            8,
            [
                "tm_picktx16_a8tok_k4",
                "tm_picktx32_a8tok_k4",
                "tm_picktx_a8tok_k4",
                "tm_picktx128_a8tok_k4",
            ],
        ),
    ];
    const BLK_FIXED: &[(u32, [&str; 2])] = &[
        (4, ["tm_picktx16_a8blk_k2", "tm_picktx32_a8blk_k2"]),
        (5, ["tm_picktx16_a8blk_k2p5", "tm_picktx32_a8blk_k2p5"]),
        (6, ["tm_picktx16_a8blk_k3", "tm_picktx32_a8blk_k3"]),
        (8, ["tm_picktx16_a8blk_k4", "tm_picktx32_a8blk_k4"]),
    ];
    if mode == 2 {
        if let Some((_, row)) = BLK_FIXED.iter().find(|&&(b, _)| b == bits) {
            return row[tier];
        }
        return ["tm_picktx16_a8_blk", "tm_picktx32_a8_blk"][tier];
    }
    if let Some((_, row)) = TOK_FIXED.iter().find(|&&(b, _)| b == bits) {
        return row[tier];
    }
    [
        "tm_picktx16_a8_tok",
        "tm_picktx32_a8_tok",
        "tm_picktx_a8_tok",
        "tm_picktx128_a8_tok",
    ][tier]
}

/// Rotates picked tile rows and quantizes them to int8.
#[derive(Clone, Copy, Debug, Kernel)]
#[launch(
    name = "picked_metal_prep_a8",
    sizes = [self.rows, self.k, self.count, self.repeat, self.bm, self.mode as usize],
    work = self.rows * self.k,
    accepts = pick_prep_accepts,
    emits = f32_only,
    needs = Needs::metal(THREADS, if self.mode == 2 { 0 } else { 2 * (THREADS / 32) * 4 }),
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
    pub text: &'static str,
}

fn pick_prep_accepts(p: &PickA8Prep, input: usize, form: &dyn Stored) -> bool {
    if input == 2 {
        form.name() == p.su_form
    } else {
        form.name() == "f32"
    }
}

fn pick_prep_load(p: &PickA8Prep, _: usize) -> Option<Load> {
    let kb = p.k / BLOCK;
    let passes = if p.mode == 1 && kb > 32 { 2.0 } else { 1.0 };
    let across = if p.mode == 2 { kb } else { 4 };
    let rpt = (p.bm / 4).max(1);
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
            (rpt * kb.div_ceil(THREADS / 32)) as f64 * passes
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
    let across = if p.mode == 2 { p.k / BLOCK } else { 4 };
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
    let shape = Shape::grid((across, p.tiles), THREADS);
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
    load_key = tessera_lower::load_key((self.m, self.k, self.mode)),
)]
pub struct A8Prep {
    pub m: usize,
    pub k: usize,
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

fn prep_grid(m: usize, k: usize, mode: u32) -> (usize, usize) {
    let rows = m.next_multiple_of(ROWS);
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
    let passes = if p.mode == 1 && kb > 16 { 2.0 } else { 1.0 };
    let (across, down) = prep_grid(p.m, p.k, p.mode);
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
        written: (4 * prep_words(p.m, p.k, p.mode)) as f64,
        flight: 512.0,
        ..Load::default()
    })
}

fn prep_launches(p: &A8Prep, step: &Step) -> Vec<Launch> {
    let (across, down) = prep_grid(p.m, p.k, p.mode);
    let args = vec![
        step.read(0),
        step.read(1),
        step.out(),
        Arg::count(p.m),
        Arg::count(p.k),
    ];
    let shape = Shape::Grid {
        across,
        down,
        threads: THREADS,
    };
    vec![Launch { args, shape }]
}
