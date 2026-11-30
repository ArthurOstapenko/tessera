use crate::held::{Held, scratch_size};
use tessera_lower::Plan;
use tessera_mem::{Buffer, Host};

#[test]
fn scratch_rounds_in_steps() {
    assert_eq!(scratch_size(1 << 20), 1 << 20);
    assert_eq!(scratch_size(256 << 20), 256 << 20);
    assert_eq!(scratch_size((256 << 20) + 1), 320 << 20);
    assert_eq!(
        scratch_size((4 << 30) + (300 << 20)),
        (4 << 30) + (320 << 20)
    );
}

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
    held.drop_scratch(&mut retired);
    assert_eq!(retired.len(), 1);
    assert!(!held.grows_large_scratch(&big));
}
