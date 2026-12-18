#[test]
fn shared_memory_sums() {
    let gb10 = tessera_platform::Platform::preset("cuda", "sm_121");
    let gb10 = gb10.unwrap().lower();
    let mut needs = crate::kernel::Needs::NONE;
    (needs.group_bytes, needs.dynamic_shared) = (1152, gb10.limits.dynamic_group_bytes - 1152);
    assert!(needs.fits(&gb10) && needs.mismatch(&gb10).is_none());
    needs.dynamic_shared += 1;
    assert!(!needs.fits(&gb10) && needs.mismatch(&gb10).is_some());
}
