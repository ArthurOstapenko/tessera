//! Allocation-free bounds tests for `tessera-rules` CUDA kernels.

use crate::resid_gate_norm as rgn_pf;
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

#[test]
fn rgn_pf_bounds() {
    assert!(rgn_pf::check_bounds(0, 8192).is_none());
    assert!(rgn_pf::check_bounds(rgn_pf::MIN_ROWS - 1, 8192).is_none());
    assert!(rgn_pf::check_bounds(rgn_pf::MAX_ROWS + 1, 8192).is_none());
    assert!(rgn_pf::check_bounds(16, 0).is_none());
    assert!(rgn_pf::check_bounds(16, 12).is_none());
    assert!(rgn_pf::check_bounds(16, rgn_pf::MAX_WIDTH + 8).is_none());
    assert!(rgn_pf::check_bounds(usize::MAX / 4, 8192).is_none());
    assert_eq!(rgn_pf::check_bounds(rgn_pf::MIN_ROWS, 8), Some(1));
    assert_eq!(rgn_pf::check_bounds(16, 2560), Some(1));
    assert_eq!(rgn_pf::check_bounds(16, 4096), Some(1));
    assert_eq!(rgn_pf::check_bounds(16, 6144), Some(2));
    assert_eq!(rgn_pf::check_bounds(64, 8192), Some(2));
    assert_eq!(
        rgn_pf::check_bounds(rgn_pf::MAX_ROWS, rgn_pf::MAX_WIDTH),
        Some(2)
    );
}
