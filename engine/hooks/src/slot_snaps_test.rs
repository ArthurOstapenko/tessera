use crate::kept::Kept;

/// Exact tails the pool evicts drop out with their snapshots.
#[test]
fn evicted_tail_releases() {
    let mut kept = Kept::paged(2, 64, 4, 16);
    let a = kept.admit_exact_snap(&[1; 40], 0).unwrap();
    kept.grow(a.slot, 40).unwrap();
    kept.finish_exact_snaps(a.slot, vec![1; 40], vec![(20, 6)], 40);
    assert_eq!((kept.snap_ids(a.slot), kept.take_gone()), (vec![6], vec![]));
    let b = kept.admit_exact_snap(&[2; 60], 0).unwrap();
    kept.grow(b.slot, 60).unwrap();
    assert_eq!((b.slot != a.slot, kept.take_gone()), (true, vec![a.slot]));
    assert!(kept.snap_ids(a.slot).is_empty());
}
