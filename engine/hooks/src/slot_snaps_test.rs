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

/// Kept 40-row tail with a chunk snapshot at row 6.
fn long_tail(kept: &mut Kept) -> u32 {
    let long: Vec<u32> = [7; 8].into_iter().chain([1; 32]).collect();
    let a = kept.admit_exact_snap(&long, 39).unwrap();
    kept.finish_exact_snaps(a.slot, long, vec![(6, 0)], 40);
    a.slot
}

/// Under marks, short matches spare tails while pages stay free.
#[test]
fn marks_spare_tails() {
    let short = |x| [7; 8].into_iter().chain([x; 10]).collect::<Vec<u32>>();
    let (mut kept, mut plain) = (Kept::new(3, 64), Kept::new(3, 64));
    kept.hold_evicted();
    let (a, p) = (long_tail(&mut kept), long_tail(&mut plain));
    let c = kept.admit_exact_snap(&short(3), 17).unwrap();
    let gone = kept.take_evicted();
    assert_eq!((c.skip, kept.snap_ids(a), gone), (0, vec![0], None));
    kept.admit_exact_snap(&[5; 20], 19).unwrap();
    let d = kept.admit_exact_snap(&short(4), 17).unwrap();
    assert_eq!((d.slot, d.skip, d.restored), (a, 6, Some(0)));
    let gone = kept.take_evicted().map(|(s, t)| (s, t.len()));
    assert_eq!(gone, Some((a, 40)));
    assert_eq!(plain.admit_exact_snap(&short(3), 17).unwrap().slot, p);
}
