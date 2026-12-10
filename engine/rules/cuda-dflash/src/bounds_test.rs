//! Allocation-free u32 loop-wrap boundary tests.

use crate::kimi_attn_res::{
    MAX_ROWS as KAR_MAX_ROWS, MAX_WIDTH as KAR_MAX_WIDTH, check_bounds as check_kar_bounds,
};
use crate::kit::{check_bridge_bounds as ok, max_grid_x as mg, max_width as mw};

#[test]
fn dflash_bounds_reject() {
    for th in [32, 128, 1024] {
        assert!(!ok(1, 0, th, &[1]) && !ok(1, 6, th, &[1]) && !ok(1, 0xffff_ffe0, th, &[1]));
        assert!(!ok(1, mw(th) + 1, th, &[1]) && !ok(0, 128, th, &[1]));
        assert!(!ok(mg(th) + 1, 128, th, &[1]) && !ok(1, 128, th, &[u32::MAX as usize + 1]));
        assert!(ok(1, mw(th) & !3, th, &[u32::MAX as usize]) && ok(mg(th), 128, th, &[1]));
    }
    assert!(!ok(1, 128, 0, &[1]) && !ok(1, 128, 33, &[1]) && !ok(1, 128, 1056, &[1]));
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
