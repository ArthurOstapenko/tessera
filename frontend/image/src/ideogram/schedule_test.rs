use super::schedule::*;

#[test]
fn schedule_increases() {
    let sched = LogitNormalSchedule::for_resolution(1024, 1024, TURBO_MU, TURBO_STD, TURBO_ALPHA);
    let ts = sched.timesteps(TURBO_STEPS);
    assert_eq!(ts.len(), 13);
    assert!((ts[0] - 0.000_123_394_58).abs() < 1e-6);
    assert!((ts[12] - 0.999_447_2).abs() < 1e-5);
    for pair in ts.windows(2) {
        assert!(pair[1] > pair[0], "expected strictly increasing {pair:?}");
    }
}

#[test]
fn ref_positions_anchor() {
    let pos = reference_position_ids(&[(2, 3), (2, 2)], 10);
    assert_eq!(pos.len(), 10);
    assert_eq!(pos[0], [10, 10, 10]);
    assert_eq!(pos[5], [10, 11, 12]);
    // Second image starts 1 + max(2, 3) past first.
    assert_eq!(pos[6], [14, 14, 14]);
    assert_eq!(pos[9], [14, 15, 15]);
}
