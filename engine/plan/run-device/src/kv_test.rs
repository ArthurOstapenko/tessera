#[test]
#[should_panic(expected = "dev snap past snap")]
fn snap_at_overflow_panics() {
    crate::kv::snap_at(u64::MAX - 8, 8, 16);
}

#[test]
#[should_panic(expected = "kv upload past allocation")]
fn kv_upload_overflow_panics() {
    // Wrapping `off + len` passes a plain check in release.
    crate::paged::bound("kv upload", usize::MAX, 1, usize::MAX);
}

#[test]
fn metal_no_zero() {
    use tessera_gpukit::backend::Backend::{Cuda, Intel, Metal, Rocm};
    use tessera_run::held::Holds::{Control, Kept, Other, Weights};
    for h in [Weights, Kept, Control, Other] {
        assert!(!crate::kv::should_zero_alloc(Metal, h));
        assert!(
            [Cuda, Rocm, Intel]
                .into_iter()
                .all(|b| crate::kv::should_zero_alloc(b, h))
        );
    }
}
#[test]
fn kept_resize_drops() {
    use crate::tiny_test::{TinyDevice, kept_info, lock_ctx};
    use std::sync::Arc;
    use tessera_lower::{Plan, Slot};
    use tessera_run::Run;
    let (_g, ctx) = lock_ctx();
    (ctx.state().unified, ctx.state().mapped) = (true, true);
    let mk = |k, s| {
        Arc::new(Plan {
            id: Plan::fresh(),
            zones: vec![0, 0],
            buffers: vec![k, s],
            kept: vec![(0, Slot::floats(0, k / 4))],
            kept_info: vec![kept_info(1, (k / 16) as u32, 4, 16)],
            ..Plan::default()
        })
    };
    let (decode, warm, grown) = (mk(4096, 1024), mk(4096, 2 << 20), mk(8192, 1024));
    let mut r =
        crate::device::Runner::<TinyDevice>::new((*decode).clone(), &Default::default()).unwrap();
    let data = vec![0x5au8; 4096];
    r.held_mut().upload(decode.kept[0].1, &data).unwrap();
    r.replan_shared(Arc::clone(&warm)).unwrap();
    r.replan_shared(Arc::clone(&decode)).unwrap();
    assert_eq!(r.held().scratch_bytes(), 2 << 20);
    let c0 = ctx.state().compiles;
    r.trim_scratch().unwrap();
    assert_eq!((r.held().scratch_bytes(), ctx.state().compiles), (1024, c0));
    assert_eq!(r.held().bytes(decode.kept[0].1).unwrap(), data);
    r.replan_shared(warm).unwrap();
    assert_eq!(r.held().scratch_bytes(), 2 << 20);
    r.replan_shared(Arc::clone(&grown)).unwrap();
    assert_eq!(r.held().scratch_bytes(), 1024);
    assert_eq!(&r.held().bytes(grown.kept[0].1).unwrap()[..4096], &data[..]);
}
