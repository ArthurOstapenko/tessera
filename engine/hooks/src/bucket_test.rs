use super::{context_bucket, row_bucket};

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
