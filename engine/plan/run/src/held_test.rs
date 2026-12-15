use crate::held::{Held, scratch_size};
use tessera_lower::{Loaded, Plan, Slot};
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

fn bind_scratch(held: &mut Held, bytes: usize) {
    let plan = Plan {
        buffers: vec![bytes],
        ..Plan::default()
    };
    let mut retired = Vec::new();
    held.bind_sized(
        &plan,
        |_, _| None,
        &mut retired,
        |z, b, _| Ok(Buffer::new(z, Host::new(b))),
    )
    .unwrap();
}

#[test]
#[should_panic(expected = "upload_at past slot")]
fn upload_at_oob_panics() {
    let mut held = Held::default();
    bind_scratch(&mut held, 256);
    let _ = held.upload_at(Slot::floats(0, 8), 8, &[0u8; 64]);
}

#[test]
#[should_panic(expected = "upload_held past buffer")]
fn upload_held_oob_panics() {
    let mut held = Held::default();
    let plan = Plan {
        buffers: vec![64],
        weights: vec![Loaded {
            weight: 7,
            slot: Slot {
                offset: 128,
                ..Slot::floats(0, 64)
            },
            share: None,
            part: None,
            bytes: None,
        }],
        ..Plan::default()
    };
    let mut retired = Vec::new();
    held.bind_sized(
        &plan,
        |_, _| None,
        &mut retired,
        |z, b, _| Ok(Buffer::new(z, Host::new(b))),
    )
    .unwrap();
    let _ = held.upload_held(7, None, 256, &vec![0u8; 256]);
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
    assert_eq!(held.bind_bytes(&[&big]), [512 << 20, 1 << 20]);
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

#[test]
fn stage_var_disjoint() {
    let ec = tessera_lower::form::named("ec_mxfp8").unwrap();
    let mut comp = tessera_lower::Slot::floats(0, 64 * 512);
    (comp.form, comp.dims, comp.shape) = (ec, 2, [64, 512, 0, 0]);
    let mut plain = tessera_lower::Slot::floats(0, 4);
    plain.offset = comp.bytes().next_multiple_of(256);
    let mk = |weight, slot| tessera_lower::Loaded {
        weight,
        slot,
        share: None,
        part: None,
        bytes: None,
    };
    let mixed = Plan {
        weights: vec![mk(0, comp), mk(1, plain)],
        buffers: vec![plain.offset + 256],
        ..Plan::default()
    };
    let mut held = Held::default();
    let alloc = |z, b, _| Ok(Buffer::new(z, Host::new(b)));
    held.stage_weights(&mixed, alloc).unwrap();
    let split = held.split_var_weights(&mixed, false);
    let reuse = held.reuse_weights(split.as_ref(), |_, _| None).into_owned();
    held.bind(&reuse, alloc).unwrap();
    let [sa, sb] = [reuse.weights[0].slot, reuse.weights[1].slot];
    assert_ne!(
        held.bound_indices()[sa.buffer as usize],
        held.bound_indices()[sb.buffer as usize]
    );
    let small = tessera_mem::ec_mxfp8::pack_matrix(&vec![1.0; 64 * 512], 64, 512);
    let buf = Buffer::new(0, Host::new(small.len()));
    held.replace_var_weight(0, sa, buf, &small).unwrap();
    assert_eq!(held.span(sa), small.len());
    held.upload(sb, &[0u8; 16]).unwrap();

    // Staged whole weight must not overwrite active shard.
    let mut whole = tessera_lower::Slot::floats(0, 128 * 512);
    (whole.form, whole.dims, whole.shape) = (ec, 2, [128, 512, 0, 0]);
    let extra = Plan {
        weights: vec![mk(0, whole)],
        buffers: vec![whole.bytes()],
        ..Plan::default()
    };
    held.stage_weights(&extra, alloc).unwrap();
    let big = tessera_mem::ec_mxfp8::pack_matrix(&vec![2.0; 128 * 512], 128, 512);
    held.replace_var_places(0, whole.bytes(), &big, |z, n| {
        Ok(Buffer::new(z, Host::new(n)))
    })
    .unwrap();
    assert_eq!(held.bytes(sa).unwrap(), small);
}

#[test]
fn zero_gaps_keeps_loads() {
    let place = |weight, offset| Loaded {
        weight,
        slot: Slot {
            offset,
            ..Slot::floats(0, 10)
        },
        share: None,
        part: None,
        bytes: None,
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

#[test]
fn sizer_scoped_thread() {
    let off = crate::sizer::Scopes::current();
    assert!(
        !std::thread::spawn(move || off.run(crate::sizer::counting))
            .join()
            .unwrap()
    );
    let _g = crate::sizer::sizing();
    let on = crate::sizer::Scopes::current();
    assert!(
        std::thread::spawn(move || on.run(crate::sizer::counting))
            .join()
            .unwrap()
    );
}

#[test]
fn passive_sizing_io() {
    let slot = tessera_lower::Slot::floats(1, 4);
    let plan = Plan {
        inputs: vec![slot],
        buffers: vec![16, 16],
        ..Plan::default()
    };
    let _g = crate::sizer::sizing();
    let mut run = crate::sizer::Sizer::open(&plan, &tessera_engine_settings::Settings::default())
        .expect("sizing runner");
    assert!(run.upload_weight(0, slot, &[0u8; 16]).is_ok());
    assert!(
        run.upload_held_weight(0, None, slot, 16, &[0u8; 16])
            .is_ok()
    );
    assert!(run.load_packed(0, &[0u8; 16]).is_ok());
    let input = tessera_lower::Tensor::f32(vec![4], vec![0.0; 4]);
    assert!(matches!(
        run.write(slot, input.view()),
        Err(crate::Error::Sizing)
    ));
    assert!(matches!(
        run.feed(&[input.view()]),
        Err(crate::Error::Sizing)
    ));
    assert!(matches!(run.read(slot), Err(crate::Error::Sizing)));
    assert!(matches!(run.ids(slot), Err(crate::Error::Sizing)));
}
