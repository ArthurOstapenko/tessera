//! Allocation-free u32 loop-wrap boundary tests.

use crate::kimi_attn_res::{
    MAX_ROWS as KAR_MAX_ROWS, MAX_WIDTH as KAR_MAX_WIDTH, check_bounds as check_kar_bounds,
};
use crate::kit::{MAX_GRID_X as MG, MAX_WIDTH as MW, check_bridge_bounds as ok};

#[test]
fn dflash_bounds_reject() {
    assert!(!ok(1, 0, &[1]) && !ok(1, 6, &[1]) && !ok(1, 0xffff_ffe0, &[1]));
    assert!(!ok(1, MW + 1, &[1]) && !ok(0, 128, &[1]) && !ok(MG + 1, 128, &[1]));
    assert!(!ok(1, 128, &[u32::MAX as usize + 1]));
    assert!(ok(1, MW & !3, &[u32::MAX as usize]) && ok(MG, 128, &[1]));
}

#[test]
fn kar_bounds_reject() {
    assert!(check_kar_bounds(0, 1, 128).is_none());
    assert!(check_kar_bounds(1, 0, 128).is_none());
    assert!(check_kar_bounds(1, 32, 128).is_none());
    assert!(check_kar_bounds(1, 1, 0).is_none());
    assert!(check_kar_bounds(1, 1, 6).is_none());
    assert!(check_kar_bounds(1, 1, KAR_MAX_WIDTH + 4).is_none());
    assert!(check_kar_bounds(KAR_MAX_ROWS + 1, 1, 7168).is_none());
    assert!(check_kar_bounds(1024, 8, 7168).is_some());
    assert!(check_kar_bounds(KAR_MAX_ROWS, 1, 128).is_some());
    assert!(check_kar_bounds(1, 1, KAR_MAX_WIDTH & !3).is_some());
}
