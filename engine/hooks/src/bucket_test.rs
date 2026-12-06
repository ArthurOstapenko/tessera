use super::admit::{Admit, Ask, Headroom};
use super::mode::{Flight, Lone, Mode};
use super::{context_bucket, row_bucket};

#[test]
fn lone_runs_solo() {
    let mode = Lone::default();
    let flight = |active, prefilling| Flight { active, prefilling };
    assert!(mode.solo(flight(0, 0), 1));
    assert!(!mode.solo(flight(0, 0), 2) && !mode.solo(flight(1, 0), 1));
    assert!(mode.promote(flight(1, 0), 8));
    assert!(!mode.promote(flight(1, 0), 7) && !mode.promote(flight(1, 1), 8));
    assert!(mode.tail(2) && !mode.tail(3));
}

#[test]
fn headroom_holds_rows() {
    let mut policy = Headroom::default();
    let ask = |busy, free| Ask {
        busy,
        free,
        prompt: 100,
    };
    assert!(policy.admit(ask(false, 0)));
    assert!(!policy.admit(ask(true, 2147)));
    assert!(policy.admit(ask(true, 2148)));
}

#[test]
fn bucket_floor_2048() {
    assert_eq!(context_bucket(1, 2048), 2048);
    assert_eq!(context_bucket(256, 2048), 2048);
    assert_eq!(context_bucket(2048, 2048), 2048);
    assert_eq!(context_bucket(1, 1024), 256);
    assert_eq!(context_bucket(300, 1024), 512);
}

#[test]
fn row_bucket_compact_nine() {
    assert_eq!(row_bucket(0), 1);
    for n in 1..=9 {
        assert_eq!(row_bucket(n), n);
    }
    assert_eq!(row_bucket(10), 12);
    assert_eq!(row_bucket(12), 12);
    assert_eq!(row_bucket(13), 16);
}

#[test]
fn row_bucket_verify_rows() {
    // 32 slots of MTP-2 verify plan 96 rows, not 128.
    assert_eq!(row_bucket(64), 64);
    assert_eq!(row_bucket(65), 96);
    assert_eq!(row_bucket(96), 96);
    assert_eq!(row_bucket(97), 128);
    assert_eq!(row_bucket(250), 256);
    assert_eq!(row_bucket(257), 512);
}
