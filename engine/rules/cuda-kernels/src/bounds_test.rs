//! Allocation-free u32 loop-wrap boundary tests.

use crate::delta_tree_wy::{MAX_ROWS as TWY_R, MAX_WIDTH as TWY_W, check_twy_bounds};
use crate::norm_gate::{
    MAX_ROWS as NG_MAX_ROWS, MAX_WIDTH as NG_MAX_WIDTH, SMALL_ROW_LIMIT, check_bounds,
};
use crate::shared_mlp::{
    MAX_K as SMLP_MAX_K, MAX_ROWS as SMLP_MAX_ROWS, MAX_SITU_M, WeightKind,
    check_single_row_bounds, check_situ_bounds, situ_work,
};

#[test]
fn smlp_bounds_reject_wrap() {
    for kind in [WeightKind::Bf16, WeightKind::Mxfp8, WeightKind::Int4] {
        assert!(check_single_row_bounds(kind, 1, 0xffff_ffe0).is_none());
        assert!(check_single_row_bounds(kind, 1, 0xffff_ff00).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K + 1).is_none());
        assert!(check_single_row_bounds(kind, u32::MAX as usize, 32).is_none());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS + 1, 32).is_none());
        assert!(check_single_row_bounds(kind, 0, 32).is_none());
        assert!(check_single_row_bounds(kind, 1, 0).is_none());
        assert!(check_single_row_bounds(kind, 1, 33).is_none());
        assert!(check_single_row_bounds(kind, 1, SMLP_MAX_K & !31).is_some());
        assert!(check_single_row_bounds(kind, SMLP_MAX_ROWS, 32).is_some());
        assert!(check_situ_bounds(kind, 0, 32, 32).is_none());
        assert!(check_situ_bounds(kind, MAX_SITU_M + 1, 32, 32).is_none());
        assert!(check_situ_bounds(kind, MAX_SITU_M, 32, 32).is_some());
    }
    assert!(check_situ_bounds(WeightKind::Mxfp8, 8, 1 << 31, 1 << 30).is_some());
    assert!(situ_work(8, 1 << 31, 1 << 30).is_finite());
}

#[test]
fn norm_bounds_reject_wrap() {
    assert!(check_bounds(1, 0xffff_fffc).is_none());
    assert!(check_bounds(1, 0xffff_ff80).is_none());
    assert!(check_bounds(1, NG_MAX_WIDTH + 1).is_none());
    assert!(check_bounds(u32::MAX as usize, 128).is_none());
    assert!(check_bounds(NG_MAX_ROWS + 1, 128).is_none());
    assert!(check_bounds(0, 128).is_none());
    assert!(check_bounds(1, 0).is_none());
    assert!(check_bounds(1, 6).is_none());
    assert_eq!(check_bounds(1, NG_MAX_WIDTH & !3), Some(1));
    assert_eq!(check_bounds(SMALL_ROW_LIMIT, 128), Some(1));
    assert_eq!(check_bounds(NG_MAX_ROWS, 128), Some(4));
}

#[test]
fn twy_bounds_reject_wrap() {
    let (q, b, m) = ([32, 16, 128, 128], [2, 0], [32, 16, 128, TWY_W]);
    let ok = |s, d, r, o| check_twy_bounds(s, d, r, o);
    assert!(ok(0, q, 16, b).is_none() && ok(1, [32, 12, 128, 128], 16, b).is_none());
    assert!(ok(1, [32, 16, 128, TWY_W + 8], 16, b).is_none() && ok(1, q, 1, b).is_none());
    assert!(ok(1, q, 33, [2, 32]).is_none() && ok(1, q, TWY_R + 1, b).is_none());
    assert!(ok(u32::MAX as usize, q, 16, b).is_none());
    assert_eq!(
        (ok(1, q, 16, [4, 0]), ok(1, m, TWY_R, [4, 0])),
        (Some(256), Some(TWY_W * 2))
    );
}
