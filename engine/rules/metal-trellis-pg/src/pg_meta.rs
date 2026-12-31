//! Entry names and layouts for grouped Metal 4 decode.

use crate::pg_rule::PgTune;
use tessera_linear::io::{BLOCK, THREADS};
use tessera_lower::Tree;

/// Group memory for double-buffered `KC=32, WS=32` decode.
const DB32_SMEM: usize = 2 * 128 * 32 * 2;
/// Group memory for single-buffered `KC=32, WS=40` decode.
const DENSE_FAST_SMEM: usize = 128 * 40 * 2;
/// Group memory for double-buffered `KC=16, WS=24` decode.
const KC16_SMEM: usize = 2 * 128 * 24 * 2;
/// Group memory for hybrid grouped tensor-op decode (`BM=16`).
const PG16_TX_SMEM: usize = (16 * 128 + 128 * 32) * 2;
/// Group memory for hybrid grouped tensor-op decode (`BM=32`).
const PG32_TX_SMEM: usize = (32 * 128 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=8`).
const PG8_S10_SMEM: usize = (8 * 32 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=16`).
const PG16_S10_SMEM: usize = (16 * 32 + 128 * 32) * 2;
/// Group memory for 10 KB hybrid grouped decode (`BM=32`).
const PG32_S10_SMEM: usize = (32 * 32 + 128 * 32) * 2;
/// Group memory for double-buffered hybrid grouped decode (`BM=32`).
const PG32_DB_SMEM: usize = 2 * PG32_S10_SMEM;
/// Output staging bytes for scalar `nr <= 3` non-split decode.
pub(crate) const PG_SWIZ_TX_SMEM: usize = 3 * BLOCK * 4;

/// Row-aware `pg_ws32` default on `g17d` (`w40` below `pg_ws32_max_rows`).
pub(crate) fn pg_ws32_for(tune: PgTune<'_>, tree: &Tree, rows: usize) -> u8 {
    let lim = tune.pg_ws32_max_rows();
    tune.pg_ws32(|| {
        if tree.chip == "applegpu_g17d" && rows < lim {
            4
        } else {
            tune.pg_ws32_hi().unwrap_or(1)
        }
    }) as u8
}

/// Active `pg_tx_bm` with optional high-row `BM = 64` promotion.
pub(crate) fn pg_bm_for(tune: PgTune<'_>, rows: usize, bits: u32) -> Option<usize> {
    let raw = tune.pg_tx_bm();
    let bm = if raw == 32
        && tune.pg_bm64_min_rows() > 0
        && rows >= tune.pg_bm64_min_rows()
        && bits == 6
        && tune.pg_tx_s10() == 5
    {
        64
    } else {
        raw
    };
    match bm {
        8 => Some(8),
        16 => Some(16),
        32 => Some(32),
        64 if bits == 6 && tune.pg_tx_s10() == 5 => Some(64),
        64 => Some(32),
        _ => None,
    }
}

/// Whether split-nr dual-PSO decode applies for `(bm, s10, swiz4)`.
pub(crate) fn pg_split_on(bm: usize, s10: u8, swiz4: bool, on: bool) -> bool {
    on && matches!(bm, 16 | 32 | 64) && s10 == 5 && !swiz4
}

/// Grouping order for split-nr (`5` lpt4, `6` adaptive lpts).
pub(crate) fn pg_split_order(lpt: usize) -> u8 {
    if lpt == 3 { 6 } else { 5 }
}

/// Normalized `pg_tx_s10` mode for tile height `bm` and width `bits`.
pub(crate) fn pg_tx_mode(bm: usize, bits: u32, s10: u8) -> u8 {
    match (bm, bits, s10) {
        (32, 6, 4..=5) => s10,
        (16 | 64, 6, 5) => 5,
        (_, _, 4..) => 1,
        (8, ..) => s10.clamp(1, 3),
        _ => s10.min(1),
    }
}

/// Whether `nr == 4` scalar swiz applies for `(bm, s10, ws32)`.
pub(crate) fn pg_swiz4_on(bm: usize, s10: u8, ws32: u8, on: bool) -> bool {
    on && bm == 32 && s10 == 5 && matches!(ws32, 5 | 6)
}

/// Threadgroup width for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_threads(bm: usize, split: bool, ws32: u8) -> usize {
    if (split && matches!(ws32, 3 | 7 | 9 | 11)) || (!split && ws32 == 7 && bm <= 32) {
        128
    } else {
        THREADS
    }
}

/// Output columns per threadgroup for `s10 = 5` grouped k3 decode.
pub(crate) fn pg_sg_nblk(split: bool, ws32: u8) -> usize {
    if split && matches!(ws32, 3 | 7 | 9 | 11) {
        64
    } else {
        BLOCK
    }
}

fn pg_ws_row(ws32: u8, swiz4: bool) -> usize {
    match (ws32, swiz4) {
        (5, true) => 12,
        (6, true) => 13,
        (w, _) if w <= 11 => w as usize,
        _ => 4,
    }
}

/// Kernel name base for `s10 = 5` `ws32` variants.
pub(crate) fn pg_ws_name(ws32: u8, swiz4: bool, kind: u8) -> &'static str {
    #[rustfmt::skip]
    const TABLE: [[&str; 4]; 14] = [
        ["picked_metal_gusk_t", "picked_metal_pgtx_sk_t", "picked_metal_pgtx_t", "picked_metal_pgtx_rot_t"],
        ["picked_metal_gusk_s16_t", "picked_metal_pgtx_sk_s16_t", "picked_metal_pgtx_s16_t", "picked_metal_pgtx_rot_s16_t"],
        ["picked_metal_gusk_s10_t", "picked_metal_pgtx_sk_s10_t", "picked_metal_pgtx_s10_t", "picked_metal_pgtx_rot_s10_t"],
        ["picked_metal_gusk_bn64_t", "picked_metal_pgtx_sk_bn64_t", "picked_metal_pgtx_s10_t", "picked_metal_pgtx_rot_s10_t"],
        ["picked_metal_gusk_w40_t", "picked_metal_pgtx_sk_w40_t", "picked_metal_pgtx_w40_t", "picked_metal_pgtx_rot_w40_t"],
        ["picked_metal_gusk_s16p_t", "picked_metal_pgtx_sk_s16p_t", "picked_metal_pgtx_s16p_t", "picked_metal_pgtx_rot_s16p_t"],
        ["picked_metal_gusk_w40p_t", "picked_metal_pgtx_sk_w40p_t", "picked_metal_pgtx_w40p_t", "picked_metal_pgtx_rot_w40p_t"],
        ["picked_metal_gusk_bn64p_t", "picked_metal_pgtx_sk_bn64p_t", "picked_metal_pgtx_sg4w40_t", "picked_metal_pgtx_rot_sg4w40_t"],
        ["picked_metal_gusk_kc16_t", "picked_metal_pgtx_sk_kc16_t", "picked_metal_pgtx_kc16_t", "picked_metal_pgtx_rot_kc16_t"],
        ["picked_metal_gusk_bn64p_t", "picked_metal_pgtx_sk_bn64p_t", "picked_metal_pgtx_w40p_t", "picked_metal_pgtx_rot_w40p_t"],
        ["picked_metal_gusk_s10p_t", "picked_metal_pgtx_sk_s10p_t", "picked_metal_pgtx_s10p_t", "picked_metal_pgtx_rot_s10p_t"],
        ["picked_metal_gusk_bn64r_t", "picked_metal_pgtx_sk_bn64r_t", "picked_metal_pgtx_s10p_t", "picked_metal_pgtx_rot_s10p_t"],
        ["picked_metal_gusk_s16p4_t", "picked_metal_pgtx_sk_s16p4_t", "picked_metal_pgtx_s16p4_t", "picked_metal_pgtx_rot_s16p4_t"],
        ["picked_metal_gusk_w40p4_t", "picked_metal_pgtx_sk_w40p4_t", "picked_metal_pgtx_w40p4_t", "picked_metal_pgtx_rot_w40p4_t"],
    ];
    TABLE[pg_ws_row(ws32, swiz4)][kind as usize]
}

/// Group memory for a normalized `pg_tx_mode`.
pub(crate) fn pg_tx_smem(bm: usize, s10: u8, ws32: u8, split: bool) -> usize {
    match (bm, s10) {
        (8, _) => PG8_S10_SMEM,
        (16, 0) => PG16_TX_SMEM,
        (32, 0) => PG32_TX_SMEM,
        (64, 5) => match ws32 {
            1 | 2 | 5 | 8 => DB32_SMEM,
            10 | 11 => DENSE_FAST_SMEM,
            3 | 7 | 9 if split => DENSE_FAST_SMEM,
            3 | 7 => DB32_SMEM,
            _ => PG32_DB_SMEM,
        },
        (16 | 32, 5) => match ws32 {
            1 | 5 => DB32_SMEM,
            2 | 3 | 7 | 10 | 11 => DENSE_FAST_SMEM,
            9 if split => DENSE_FAST_SMEM,
            8 => KC16_SMEM,
            _ => PG32_DB_SMEM,
        },
        (32, 4) => PG32_DB_SMEM,
        (16, _) => PG16_S10_SMEM,
        _ => PG32_S10_SMEM,
    }
}

macro_rules! pg_row {
    ($bm:literal, $g:literal, $t:literal, $nax:literal) => {
        [
            concat!("tm_pg", $bm, "gusk", $g, $nax, "_k3_t"),
            concat!("tm_pg", $bm, "sksg", $g, $nax, "_k3_t"),
            concat!("tm_pg", $bm, "txsg", $t, $nax, "_k3_t"),
            concat!("tm_pg", $bm, "txrot", $t, $nax, "_k3_t"),
        ]
    };
}

macro_rules! pg_base_rows {
    ($bm:literal, $nax:literal, $r11g:literal $(, ($eg:literal, $et:literal))*) => {
        [
            pg_row!($bm, "", "", $nax),
            pg_row!($bm, "_s16", "_s16", $nax),
            pg_row!($bm, "_s10", "_s10", $nax),
            pg_row!($bm, "_bn64", "_s10", $nax),
            pg_row!($bm, "_w40", "_w40", $nax),
            pg_row!($bm, "_s16p", "_s16p", $nax),
            pg_row!($bm, "_w40p", "_w40p", $nax),
            pg_row!($bm, "_bn64p", "_sg4w40", $nax),
            pg_row!($bm, "_kc16", "_kc16", $nax),
            pg_row!($bm, "_bn64p", "_w40p", $nax),
            pg_row!($bm, "_s10p", "_s10p", $nax),
            pg_row!($bm, $r11g, "_s10p", $nax),
            $(pg_row!($bm, $eg, $et, $nax),)*
        ]
    };
}

macro_rules! pg64_rows {
    ($nax:literal, $r5g:literal) => {
        [
            pg_row!("64", "_s16p", "_s16p", $nax),
            pg_row!("64", "_bn64p", "_s16p", $nax),
            pg_row!("64", "_w40p", "_w40p", $nax),
            pg_row!("64", "_bn64p", "_w40p", $nax),
            pg_row!("64", "_s10p", "_s10p", $nax),
            pg_row!("64", $r5g, "_s10p", $nax),
        ]
    };
}

fn pg64_row(ws32: u8) -> usize {
    match ws32 {
        1 | 2 | 5 | 8 => 0,
        3 | 7 => 1,
        9 => 3,
        10 => 4,
        11 => 5,
        _ => 2,
    }
}

// Per-variant `s10 = 5` entries: `[gusk, sksg, txsg, txrot]`.
const PG16_K3: [[&str; 4]; 12] = pg_base_rows!("16", "", "_bn64r");
const PG32_K3: [[&str; 4]; 14] = pg_base_rows!(
    "32",
    "",
    "_bn64r",
    ("_s16p4", "_s16p4"),
    ("_w40p4", "_w40p4")
);
const PG64_K3: [[&str; 4]; 6] = pg64_rows!("", "_bn64r");

fn pg_s10_k3(bm: usize, ws32: u8, swiz4: bool, kind: usize) -> &'static str {
    match bm {
        16 => PG16_K3[pg_ws_row(ws32, false)][kind],
        64 => PG64_K3[pg64_row(ws32)][kind],
        _ => PG32_K3[pg_ws_row(ws32, swiz4)][kind],
    }
}

/// Kernel name base for pure-NAX `nr >= 4` `ws32` variants.
pub(crate) fn pg_nax_name(ws32: u8, kind: u8) -> &'static str {
    #[rustfmt::skip]
    const TABLE: [[&str; 4]; 12] = [
        ["picked_metal_gusk_nax_t", "picked_metal_pgtx_sk_nax_t", "picked_metal_pgtx_nax_t", "picked_metal_pgtx_rot_nax_t"],
        ["picked_metal_gusk_s16_nax_t", "picked_metal_pgtx_sk_s16_nax_t", "picked_metal_pgtx_s16_nax_t", "picked_metal_pgtx_rot_s16_nax_t"],
        ["picked_metal_gusk_s10_nax_t", "picked_metal_pgtx_sk_s10_nax_t", "picked_metal_pgtx_s10_nax_t", "picked_metal_pgtx_rot_s10_nax_t"],
        ["picked_metal_gusk_bn64_nax_t", "picked_metal_pgtx_sk_bn64_nax_t", "picked_metal_pgtx_s10_nax_t", "picked_metal_pgtx_rot_s10_nax_t"],
        ["picked_metal_gusk_w40_nax_t", "picked_metal_pgtx_sk_w40_nax_t", "picked_metal_pgtx_w40_nax_t", "picked_metal_pgtx_rot_w40_nax_t"],
        ["picked_metal_gusk_s16p_nax_t", "picked_metal_pgtx_sk_s16p_nax_t", "picked_metal_pgtx_s16p_nax_t", "picked_metal_pgtx_rot_s16p_nax_t"],
        ["picked_metal_gusk_w40p_nax_t", "picked_metal_pgtx_sk_w40p_nax_t", "picked_metal_pgtx_w40p_nax_t", "picked_metal_pgtx_rot_w40p_nax_t"],
        ["picked_metal_gusk_bn64p_nax_t", "picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_sg4w40_nax_t", "picked_metal_pgtx_rot_sg4w40_nax_t"],
        ["picked_metal_gusk_kc16_nax_t", "picked_metal_pgtx_sk_kc16_nax_t", "picked_metal_pgtx_kc16_nax_t", "picked_metal_pgtx_rot_kc16_nax_t"],
        ["picked_metal_gusk_bn64p_nax_t", "picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_w40p_nax_t", "picked_metal_pgtx_rot_w40p_nax_t"],
        ["picked_metal_gusk_s10p_nax_t", "picked_metal_pgtx_sk_s10p_nax_t", "picked_metal_pgtx_s10p_nax_t", "picked_metal_pgtx_rot_s10p_nax_t"],
        ["picked_metal_gusk_bn64p_nax_t", "picked_metal_pgtx_sk_bn64p_nax_t", "picked_metal_pgtx_s10p_nax_t", "picked_metal_pgtx_rot_s10p_nax_t"],
    ];
    TABLE[pg_ws_row(ws32, false)][kind as usize]
}

/// Kernel name base for scalar `nr <= 3` split-nr variants.
pub(crate) fn pg_swiz_name(bm: usize, ws32: u8, kind: u8) -> &'static str {
    match kind {
        0 if matches!(ws32, 3 | 7 | 9 | 11) => "picked_metal_gusk_swiz_bn64_t",
        0 => "picked_metal_gusk_swiz_t",
        1 if matches!(ws32, 3 | 7 | 9 | 11) => "picked_metal_pgtx_sk_swiz_bn64_t",
        1 => "picked_metal_pgtx_sk_swiz_t",
        2 if ws32 == 7 && bm <= 32 => "picked_metal_pgtx_swiz_sg4_t",
        2 => "picked_metal_pgtx_swiz_t",
        _ if ws32 == 7 && bm <= 32 => "picked_metal_pgtx_rot_swiz_sg4_t",
        _ => "picked_metal_pgtx_rot_swiz_t",
    }
}

/// Entry name for pure-NAX `nr >= 4` grouped k3 decode.
pub(crate) fn pg_nax_entry(bm: usize, ws32: u8, kind: usize) -> &'static str {
    const PG16_NAX: [[&str; 4]; 12] = pg_base_rows!("16", "_nax", "_bn64p");
    const PG32_NAX: [[&str; 4]; 12] = pg_base_rows!("32", "_nax", "_bn64p");
    const PG64_NAX: [[&str; 4]; 6] = pg64_rows!("_nax", "_bn64p");
    match bm {
        16 => PG16_NAX[pg_ws_row(ws32, false)][kind],
        64 => PG64_NAX[pg64_row(ws32)][kind],
        _ => PG32_NAX[pg_ws_row(ws32, false)][kind],
    }
}

/// Entry name for scalar `nr <= 3` grouped k3 decode.
pub(crate) fn pg_swiz_entry(bm: usize, ws32: u8, kind: usize) -> &'static str {
    let narrow = if kind <= 1 {
        matches!(ws32, 3 | 7 | 9 | 11)
    } else {
        ws32 == 7 && bm <= 32
    };
    #[rustfmt::skip]
    const PG16: [[&str; 4]; 2] = [
        ["tm_pg16gusk_swiz_k3_t", "tm_pg16sksg_swiz_k3_t", "tm_pg16txsg_swiz_k3_t", "tm_pg16txrot_swiz_k3_t"],
        ["tm_pg16gusk_swiz_bn64_k3_t", "tm_pg16sksg_swiz_bn64_k3_t", "tm_pg16txsg_swiz_sg4_k3_t", "tm_pg16txrot_swiz_sg4_k3_t"],
    ];
    #[rustfmt::skip]
    const PG32: [[&str; 4]; 2] = [
        ["tm_pg32gusk_swiz_k3_t", "tm_pg32sksg_swiz_k3_t", "tm_pg32txsg_swiz_k3_t", "tm_pg32txrot_swiz_k3_t"],
        ["tm_pg32gusk_swiz_bn64_k3_t", "tm_pg32sksg_swiz_bn64_k3_t", "tm_pg32txsg_swiz_sg4_k3_t", "tm_pg32txrot_swiz_sg4_k3_t"],
    ];
    #[rustfmt::skip]
    const PG64: [[&str; 4]; 2] = [
        ["tm_pg64gusk_swiz_k3_t", "tm_pg64sksg_swiz_k3_t", "tm_pg64txsg_swiz_k3_t", "tm_pg64txrot_swiz_k3_t"],
        ["tm_pg64gusk_swiz_bn64_k3_t", "tm_pg64sksg_swiz_bn64_k3_t", "tm_pg64txsg_swiz_k3_t", "tm_pg64txrot_swiz_k3_t"],
    ];
    let row = usize::from(narrow);
    match bm {
        16 => PG16[row][kind],
        64 => PG64[row][kind],
        _ => PG32[row][kind],
    }
}

/// Entry name for fused gate+up grouped split-K `s10 = 5` decode.
pub(crate) fn pg_gusk_entry(bm: usize, ws32: u8, swiz4: bool) -> &'static str {
    pg_s10_k3(bm, ws32, swiz4, 0)
}

/// Entry name for rotated-output `s10 = 5` decode (`gate` -> `down_xh`).
pub(crate) fn pg_rot_entry(bm: usize, ws32: u8, swiz4: bool) -> &'static str {
    pg_s10_k3(bm, ws32, swiz4, 3)
}

/// Kernel name base for fused inline `ks = 1` gate+up+act decode.
pub(crate) fn pg_guact_name(ws32: u8) -> &'static str {
    if ws32 == 4 {
        "picked_metal_guact_w40_t"
    } else {
        "picked_metal_guact_s16_t"
    }
}

/// Entry name for fused inline `ks = 1` gate+up+act decode.
pub(crate) fn pg_guact_entry(ws32: u8) -> &'static str {
    if ws32 == 4 {
        "tm_pg32guact_w40_k3_t"
    } else {
        "tm_pg32guact_s16_k3_t"
    }
}

/// Entry name for hybrid grouped tensor-op decode.
pub(crate) fn pg_tx_entry(
    bm: usize,
    bits: u32,
    split: bool,
    s10: u8,
    ws32: u8,
    swiz4: bool,
) -> &'static str {
    match (bm, bits, split, pg_tx_mode(bm, bits, s10)) {
        (16, 6, false, 0) => "tm_pg16tx_k3_t",
        (32, 6, false, 0) => "tm_pg32tx_k3_t",
        (16, 6, true, 0) => "tm_pg16sk_k3_t",
        (32, 6, true, 0) => "tm_pg32sk_k3_t",
        (16, 8, false, 0) => "tm_pg16tx_k4_t",
        (32, 8, false, 0) => "tm_pg32tx_k4_t",
        (16, 8, true, 0) => "tm_pg16sk_k4_t",
        (32, 8, true, 0) => "tm_pg32sk_k4_t",
        (8, 6, false, 1) => "tm_pg8tx10_k3_t",
        (16, 6, false, 1) => "tm_pg16tx10_k3_t",
        (32, 6, false, 1) => "tm_pg32tx10_k3_t",
        (8, 6, true, 1) => "tm_pg8sk10_k3_t",
        (16, 6, true, 1) => "tm_pg16sk10_k3_t",
        (32, 6, true, 1) => "tm_pg32sk10_k3_t",
        (8, 8, false, 1) => "tm_pg8tx10_k4_t",
        (16, 8, false, 1) => "tm_pg16tx10_k4_t",
        (32, 8, false, 1) => "tm_pg32tx10_k4_t",
        (8, 8, true, 1) => "tm_pg8sk10_k4_t",
        (16, 8, true, 1) => "tm_pg16sk10_k4_t",
        (32, 8, true, 1) => "tm_pg32sk10_k4_t",
        (8, 6, false, 2) => "tm_pg8tx10_m2_k3_t",
        (8, 6, true, 2) => "tm_pg8sk10_m2_k3_t",
        (8, 8, false, 2 | 3) => "tm_pg8tx10_m2_k4_t",
        (8, 8, true, 2 | 3) => "tm_pg8sk10_m2_k4_t",
        (8, 6, false, 3) => "tm_pg8tx10_m2p4_k3_t",
        (8, 6, true, 3) => "tm_pg8sk10_m2p4_k3_t",
        (32, 6, false, 4) => "tm_pg32tx_db_k3_t",
        (32, 6, true, 4) => "tm_pg32sk_db_k3_t",
        (16 | 32 | 64, 6, sp, 5) => pg_s10_k3(bm, ws32, swiz4, if sp { 1 } else { 2 }),
        _ => panic!("unsupported pg_tx bm={bm} bits={bits} split={split} s10={s10}"),
    }
}
