//! Opt-in low-M fused Metal mHC helpers.

use super::{DI_THREADS, THREADS};
use tessera_lower::{Needs, Shape};

const PRP_1L_SMEM: usize = 2_320;
const PRP_SKF_SMEM: usize = 6_144;
const PRP_V4_SMEM: usize = 8_960;
pub(super) const PRP_FAST_MAX_ROWS: usize = 64;

pub(super) fn prp_1l_rm(rows: usize) -> usize {
    match rows {
        ..=1 => 1,
        2..=4 => 4,
        5..=8 => 8,
        _ => 16,
    }
}

fn prp_fin_bx(rows: usize, dim: usize) -> usize {
    let max_bx = (dim / 8).div_ceil(THREADS).max(1);
    if rows <= 16 {
        max_bx
    } else {
        max_bx.min(80usize.div_ceil(rows).max(2))
    }
}

pub(super) fn prp_fast_p2(prp_fast: u8, rows: usize, dim: usize) -> Shape {
    if prp_fast == 4 {
        let max_bx = (dim / 8).div_ceil(DI_THREADS).max(1);
        let bx = if rows <= 32 {
            max_bx
        } else if rows <= 80 {
            max_bx.min(2)
        } else {
            1
        };
        Shape::grid((bx, rows.max(1)), DI_THREADS)
    } else {
        Shape::grid((prp_fin_bx(rows, dim), rows.max(1)), THREADS)
    }
}

pub(super) fn prp_fast_plan(
    prp_fast: u8,
    rows: usize,
    dim: usize,
    units: usize,
    split_k: Option<usize>,
) -> (bool, usize, usize) {
    match prp_fast {
        1 => (false, prp_1l_rm(rows), 0),
        2 => {
            let cw = if dim.is_multiple_of(128) { 128 } else { 64 };
            let chunks = (dim / cw).max(1);
            let ks = split_k.map_or(chunks.clamp(1, 64), |v| v.clamp(1, chunks));
            (false, ks, 6 * ks * (rows * 8).div_ceil(32) * 32)
        }
        4 => {
            let chunks = (dim / 64).max(1);
            let rtiles = rows.div_ceil(8).max(1);
            let goal = units.max(1).saturating_mul(4);
            let raw = goal.div_ceil(rtiles).clamp(1, chunks);
            let trips = chunks.div_ceil(raw);
            let auto = chunks.div_ceil(trips).clamp(1, chunks);
            let ks = split_k.map_or(auto, |v| v.clamp(1, chunks));
            (false, ks, rows * ks * 32)
        }
        _ => {
            let chunks = (dim / 32).max(1);
            let ks = split_k.map_or(chunks.clamp(1, 160), |v| v.clamp(1, chunks));
            (true, ks, rows * ks * 32)
        }
    }
}

pub(super) fn prp_fast_name(prp_fast: u8, rows: usize, w_bf16: bool) -> &'static str {
    match prp_fast {
        1 => "mhcm_prp_1l",
        2 => "mhcm_prp_skf",
        4 => "mhcm_prp_v4",
        _ => match (rows, w_bf16) {
            (..=16, false) => "mhcm_prp_n16f",
            (..=16, true) => "mhcm_prp_n16b",
            (17..=32, false) => "mhcm_prp_n32f",
            (17..=32, true) => "mhcm_prp_n32b",
            (_, false) => "mhcm_prp_n64f",
            (_, true) => "mhcm_prp_n64b",
        },
    }
}

pub(super) fn prp_fast_smem(prp_fast: u8, rows: usize, w_bf16: bool) -> usize {
    match prp_fast {
        1 => PRP_1L_SMEM,
        2 => PRP_SKF_SMEM,
        4 => PRP_V4_SMEM,
        _ => match (rows, w_bf16) {
            (..=16, false) => 7_936,
            (..=16, true) => 4_096,
            (17..=32, false) => 12_032,
            (17..=32, true) => 8_192,
            (_, false) => 15_104,
            (_, true) => 11_264,
        },
    }
}

pub(super) fn prp_fast_needs(prp_fast: u8, smem: usize) -> Needs {
    match prp_fast {
        1 | 4 => Needs::metal(DI_THREADS, smem),
        2 => Needs::metal(THREADS, smem),
        _ => Needs {
            msl_bfloat: true,
            tensor_ops: true,
            ..Needs::metal(THREADS, smem)
        },
    }
}

pub(super) fn prp_fast_p1(prp_fast: u8, rows: usize, ks: usize) -> Shape {
    match prp_fast {
        1 => Shape::grid((rows + 24 * rows.div_ceil(ks).max(1), 1), DI_THREADS),
        2 => Shape::grid((ks, 6), THREADS),
        4 => Shape::grid((ks, rows.div_ceil(8).max(1)), DI_THREADS),
        _ => Shape::grid((ks, 1), THREADS),
    }
}

pub(super) fn prp_fast_load(
    prp_fast: u8,
    rows: usize,
    dim: usize,
    ks: usize,
) -> (usize, usize, usize) {
    match prp_fast {
        1 => {
            let rtiles = rows.div_ceil(ks).max(1);
            let step = if ks <= 8 { 4 } else { 2 };
            (
                rows + 24 * rtiles,
                DI_THREADS,
                (dim / step).div_ceil(DI_THREADS).max(1),
            )
        }
        2 => {
            let cw = if dim.is_multiple_of(128) { 128 } else { 64 };
            (
                ks * 6,
                THREADS,
                (dim / cw).div_ceil(ks).max(1) * rows.max(1),
            )
        }
        4 => (
            ks * rows.div_ceil(8).max(1),
            DI_THREADS,
            (dim / 64).div_ceil(ks).max(1) * 4,
        ),
        _ => (ks, THREADS, (dim / 32).div_ceil(ks).max(1) * 4),
    }
}
