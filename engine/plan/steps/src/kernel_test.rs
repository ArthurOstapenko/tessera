use crate::kernel::Needs;
use tessera_platform::Platform;

/// Static and dynamic shared memory share one limit per block.
#[test]
fn shared_memory_sums() {
    let gb10 = Platform::preset("cuda", "sm_121").unwrap().lower();
    let max = gb10.limits.dynamic_group_bytes;
    let needs = |dynamic_shared| Needs {
        group_bytes: 1152,
        dynamic_shared,
        ..Needs::NONE
    };
    assert!(needs(max - 1152).fits(&gb10));
    assert_eq!(needs(max - 1152).mismatch(&gb10), None);
    assert!(!needs(max - 1151).fits(&gb10));
    let why = needs(max - 1151).mismatch(&gb10).unwrap();
    assert!(why.starts_with("static 1152 B and dynamic"), "{why}");
}
