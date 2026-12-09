//! Verifies row-batching eligibility for CUDA BF16 picked decode.

use super::{PickKind, batch_rm};

#[test]
fn batch_rm_schedule() {
    let cases = [
        (false, PickKind::Plain, 1, 2, 1024, 2),
        (false, PickKind::Plain, 1, 4, 1024, 4),
        (false, PickKind::Plain, 1, 8, 2048, 8),
        (false, PickKind::Plain, 1, 16, 1024, 8),
        (false, PickKind::Plain, 1, 8, 512, 1),
        (false, PickKind::Plain, 1, 1, 1024, 1),
        (false, PickKind::Plain, 1, 17, 1024, 1),
        (false, PickKind::Plain, 4, 8, 1024, 1),
        (true, PickKind::Plain, 1, 8, 1024, 1),
        (false, PickKind::Swiglu, 1, 8, 1024, 1),
    ];
    for (mx, kind, rep, rows, n, want) in cases {
        assert_eq!(batch_rm(mx, kind, rep, rows, n), want);
    }
}
