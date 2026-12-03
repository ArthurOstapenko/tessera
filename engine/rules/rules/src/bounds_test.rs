//! Allocation-free bounds tests for `tessera-rules` CUDA kernels.

use crate::resid_gate_small::{MAX_ROWS, MAX_WIDTH, MIN_WIDTH, check_bounds};

#[test]
fn rgn_small_bounds() {
    assert!(!check_bounds(0, 8192));
    assert!(!check_bounds(MAX_ROWS + 1, 8192));
    assert!(!check_bounds(1, 0));
    assert!(!check_bounds(1, MIN_WIDTH - 8));
    assert!(!check_bounds(1, 8192 + 4));
    assert!(!check_bounds(1, MAX_WIDTH + 8));
    assert!(check_bounds(1, MIN_WIDTH));
    assert!(check_bounds(1, 6144));
    assert!(check_bounds(1, 8192));
    assert!(check_bounds(4, 8192));
    assert!(check_bounds(MAX_ROWS, 8192));
    assert!(check_bounds(2, 12288));
    assert!(check_bounds(4, 16384));
    assert!(check_bounds(1, 24576));
    assert!(check_bounds(MAX_ROWS, MAX_WIDTH));
}
