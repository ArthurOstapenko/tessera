use crate::held::Held;
use tessera_lower::Plan;
use tessera_mem::{Buffer, Host};

#[test]
fn drop_scratch_before_grow() {
    let mut held = Held::default();
    let small = Plan {
        buffers: vec![1 << 20],
        ..Plan::default()
    };
    let mut retired = Vec::new();
    held.bind_sized(
        &small,
        |_, _| None,
        &mut retired,
        |z, bytes, _| Ok(Buffer::new(z, Host::new(bytes))),
    )
    .unwrap();
    assert!(!held.grows_large_scratch(&small));

    let big = Plan {
        buffers: vec![512 << 20],
        ..Plan::default()
    };
    assert!(held.grows_large_scratch(&big));
    assert_eq!(held.bind_bytes(&[&big]), [512 << 20, 1 << 20]);
    held.drop_scratch(&mut retired);
    assert_eq!(retired.len(), 1);
    assert!(!held.grows_large_scratch(&big));
}
