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

#[test]
fn release_subset_weights() {
    use crate::sizer::stage_plan_delta;
    use tessera_lower::{Loaded, Slot};

    let wt = |weight, buffer, offset, len| Loaded {
        weight,
        slot: Slot {
            offset,
            ..Slot::floats(buffer, len)
        },
        share: None,
        part: None,
        bytes: None,
    };
    let base = Plan {
        buffers: vec![4096, 8192],
        zones: vec![0, 0],
        weights: vec![wt(0, 0, 0, 1024), wt(1, 1, 0, 2048)],
        ..Plan::default()
    };
    // Owned plan expands buffer 0 with extra weight 2.
    let owned = Plan {
        buffers: vec![12288, 8192],
        zones: vec![0, 0],
        weights: vec![wt(0, 0, 0, 1024), wt(2, 0, 4096, 2048), wt(1, 1, 0, 2048)],
        ..Plan::default()
    };
    let mut held = Held::default();
    let mut retired = Vec::new();
    held.bind_sized(
        &base,
        |_, _| None,
        &mut retired,
        |z, bytes, _| Ok(Buffer::new(z, Host::new(bytes))),
    )
    .unwrap();
    assert_eq!(held.total(), 4096 + 8192);
    assert_eq!(held.stage_delta(&owned), 8192);
    assert_eq!(stage_plan_delta(&base, &owned), 8192);

    // Unloaded subset arena 0 retires before allocating 12288.
    held.release_subset_weights(&owned, &mut retired);
    assert_eq!(retired.len(), 1);
    assert_eq!(retired[0].bytes(), 4096);
    assert_eq!(held.total(), 8192);

    held.stage_weights(&owned, |z, bytes, _| Ok(Buffer::new(z, Host::new(bytes))))
        .unwrap();
    assert_eq!(held.total(), 12288 + 8192);

    // Once loaded, release_subset_weights leaves live buffers untouched.
    held.mark_weights_loaded();
    let bigger = Plan {
        buffers: vec![16384, 8192],
        zones: vec![0, 0],
        weights: vec![
            wt(0, 0, 0, 1024),
            wt(2, 0, 4096, 2048),
            wt(3, 0, 12288, 1024),
            wt(1, 1, 0, 2048),
        ],
        ..Plan::default()
    };
    assert_eq!(held.stage_delta(&bigger), 16384);
    retired.clear();
    held.release_subset_weights(&bigger, &mut retired);
    assert!(retired.is_empty());

    // Direct upload preserves bytes and OverBudget keeps bindings intact.
    let s = tessera_lower::Settings {
        backend: tessera_lower::Pick::Host,
        ..Default::default()
    };
    let mut runner = crate::open(base.clone(), &s).unwrap();
    let raw = vec![0x4bu8; 4096];
    runner
        .held_mut()
        .mapped_slot(Slot::floats(0, 1024))
        .unwrap()
        .copy_from_slice(&raw);
    runner.stage_weights(&owned).unwrap();
    assert_eq!(runner.held().bytes(Slot::floats(0, 1024)).unwrap(), raw);
    runner.drop_extra_weights(&base).unwrap();
    assert_eq!(runner.held().bytes(Slot::floats(0, 1024)).unwrap(), raw);
    assert_eq!(runner.held().total(), 4096 + 8192);

    let tight = tessera_lower::Settings {
        backend: tessera_lower::Pick::Host,
        memory: tessera_engine_settings::Memory::Bytes(12288),
        ..Default::default()
    };
    let mut tight_runner = crate::open(base, &tight).unwrap();
    assert!(tight_runner.stage_weights(&owned).is_err());
    assert_eq!(
        tight_runner
            .held()
            .bytes(Slot::floats(0, 1024))
            .unwrap()
            .len(),
        4096
    );
}
