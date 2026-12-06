//! Allocation-free u32 loop-wrap boundary tests.

use crate::kit::{MAX_GRID_X as MG, MAX_WIDTH as MW, check_bridge_bounds as ok};

#[test]
fn dflash_bounds_reject() {
    assert!(!ok(1, 0, &[1]) && !ok(1, 6, &[1]) && !ok(1, 0xffff_ffe0, &[1]));
    assert!(!ok(1, MW + 1, &[1]) && !ok(0, 128, &[1]) && !ok(MG + 1, 128, &[1]));
    assert!(!ok(1, 128, &[u32::MAX as usize + 1]));
    assert!(ok(1, MW & !3, &[u32::MAX as usize]) && ok(MG, 128, &[1]));
}
