#[test]
fn snap_at_in_bounds() {
    assert_eq!(crate::kv::snap_at(16, 8, 8), 24);
}

#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "past allocation")]
fn snap_span_overflow_panics() {
    crate::paged::bound("dev snap", usize::MAX, 1, 8);
}

#[test]
#[should_panic(expected = "past allocation")]
fn snap_span_oob_panics() {
    crate::paged::bound("host snap slot", 9, 4, 12);
}

#[test]
fn snap_span_within_alloc() {
    crate::paged::bound("host snap buf", 4, 4, 8);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_oob_panics() {
    crate::paged::bound("kv upload", 2048, 2049, 2048);
}

#[test]
#[should_panic(expected = "page host past allocation")]
fn page_host_oob_panics() {
    crate::paged::bound("page host", 0, 9, 8);
}

#[test]
#[should_panic(expected = "host snap slot past allocation")]
fn snap_slot_oob_panics() {
    crate::paged::bound("host snap slot", 6, 4, 8);
}

#[test]
#[should_panic(expected = "host snap buf past allocation")]
fn snap_buf_overflow_panics() {
    crate::paged::bound("host snap buf", usize::MAX - 2, 4, 64);
}
