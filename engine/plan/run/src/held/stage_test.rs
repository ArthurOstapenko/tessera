use crate::held::Held;
use crate::testing::loaded;
use tessera_lower::{Plan, Slot};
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

#[test]
fn zero_gaps_keeps_loads() {
    let place = |weight, offset| {
        let slot = Slot {
            offset,
            ..Slot::floats(0, 10)
        };
        loaded(weight, slot)
    };
    let plan = Plan {
        buffers: vec![768],
        weights: vec![place(0, 0), place(1, 256), place(2, 512)],
        ..Plan::default()
    };
    let dirty = |z, b, _| {
        let mut buf = Buffer::new(z, Host::new(b));
        buf.backing_mut().mapped_mut().unwrap().fill(0xAA);
        Ok(buf)
    };
    let mut held = Held::default();
    held.zero_lazily(true);
    held.bind_sized(&plan, |_, _| None, &mut Vec::new(), dirty)
        .unwrap();
    // Whole, short, and after-launch loads keep their bytes.
    let slot = |at: usize| plan.weights[at].slot;
    held.upload(slot(0), &[0x11; 40]).unwrap();
    held.upload(slot(1), &[0x22; 20]).unwrap();
    held.zero_gaps().unwrap();
    held.upload(slot(2), &[0x33; 40]).unwrap();
    held.zero_gaps().unwrap();
    let mut want = vec![0u8; 768];
    want[..40].fill(0x11);
    want[256..276].fill(0x22);
    want[512..552].fill(0x33);
    assert_eq!(held.bytes(Slot::floats(0, 192)).unwrap(), want);
    // The new arena copies weight 0, weight 3 reads zero.
    let moved = Plan {
        buffers: vec![512],
        weights: vec![place(0, 0), place(3, 256)],
        ..Plan::default()
    };
    held.bind_sized(&moved, |_, _| None, &mut Vec::new(), dirty)
        .unwrap();
    held.zero_gaps().unwrap();
    want.truncate(512);
    want[256..].fill(0);
    assert_eq!(held.bytes(Slot::floats(0, 128)).unwrap(), want);
}
