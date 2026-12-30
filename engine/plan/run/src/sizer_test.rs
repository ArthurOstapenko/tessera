use crate::sizer;
use crate::testing::{host, kept_info, loaded};
use std::marker::PhantomData;
use tessera_engine_settings::Memory::Device;
use tessera_engine_settings::{Backend, Pick, Settings};
use tessera_lower::{Plan, Slot};

/// A plan of `buffers` with no steps.
fn bare(buffers: Vec<usize>) -> Plan {
    let zones = vec![0; buffers.len()];
    Plan {
        id: Plan::fresh(),
        zones,
        buffers,
        ..Plan::default()
    }
}

#[test]
fn sizer_stage_fits_reserve() {
    let mut pl = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    let a = 1u64 << 30;
    (pl.memory, pl.integrated) = (1u64 << 60, true);
    let mut r = crate::sizer::passive(&Plan::default(), pl.clone(), "test", |_| {});
    let bm = r.base_mut();
    (bm.budget, bm.device_memory) = (crate::run::Base::new(Device, &pl).budget, true);
    bm.record_reserve(a, a / 2, 0, a);
    let sf = |x, av| {
        crate::run::budget::stage_fits_res(r.as_ref(), (x, 0), ([0; 5], 0), ((a, 0), av)).ok()
    };
    assert!(sf(a / 4, Some(a)) == Some(a / 4 + a / 2) && sf(a * 3 / 5, Some(a)).is_none());
    assert!(sf(1, Some(0)).is_none() && sf(a, None) == Some(0));
}

#[test]
fn sizer_guard_order() {
    trait NotSend {
        const IS_SEND: bool = false;
    }
    struct Check<T: ?Sized>(PhantomData<T>);
    impl<T: ?Sized> NotSend for Check<T> {}
    impl<T: Send + ?Sized> Check<T> {
        const IS_SEND: bool = true;
    }
    const { assert!(!Check::<sizer::SizerGuard>::IS_SEND && Check::<sizer::Scope>::IS_SEND) };
    // Out-of-order drop: dropping outer never clobbers or resurrects.
    let (outer, inner) = (sizer::sizing(), sizer::sizing());
    assert!(crate::open(bare(vec![2048]), &host()).is_ok());
    assert!(inner.sized().scratch >= 2048 && outer.sized().scratch == 0);
    drop(outer);
    assert!(sizer::counting() && crate::open(bare(vec![4096]), &host()).is_ok());
    assert!(inner.sized().scratch >= 4096);
    drop(inner);
    assert!(!sizer::counting());
}

/// Dry-run sizing counts the state stage on GPUs only.
#[test]
fn sizer_stage_gpu_only() {
    let kept = |s: &Settings| {
        let mut plan = bare(vec![256, 512]);
        plan.kept = vec![(0, Slot::floats(1, 128))];
        plan.kept_info = vec![kept_info(2, 1, 64, 0)];
        let g = sizer::sizing();
        assert!(crate::open(plan, s).is_ok());
        g.sized().kept
    };
    let mut gpu = host();
    gpu.backend = Pick::Gpu(Backend::Cuda);
    assert_eq!(kept(&gpu), kept(&host()) + 256);
}

#[test]
fn sizer_load_run_peaks() {
    let weighted = |w: usize, s: usize| {
        let mut p = bare(vec![w, s]);
        p.weights = vec![loaded(0, Slot::floats(0, w / 4))];
        p
    };
    let (w, init_s, warm_s, ple) = (4096, 512, 8192, 2048);
    // Run-dominated: post-load warm scratch exceeds init scratch + load_copy.
    let g = sizer::sizing();
    let mut r = crate::open(weighted(w, init_s), &host()).unwrap();
    let _ple = sizer::track_ple(ple as u64);
    r.mark_weights_loaded();
    r.replan(&weighted(w, warm_s)).unwrap();
    let s = g.sized();
    assert_eq!(s.need(true), (w + warm_s + ple) as u64);
    assert_eq!(s.need(false), (w + warm_s) as u64);
    assert_eq!((s.largest, s.max_buffer), (w as u64, warm_s as u64));
    drop((_ple, r, g));

    // Load-dominated: largest weight copy exceeds warm scratch growth.
    let g = sizer::sizing();
    let mut r = crate::open(weighted(w, init_s), &host()).unwrap();
    let _ple = sizer::track_ple(ple as u64);
    r.mark_weights_loaded();
    r.replan(&weighted(w, init_s * 2)).unwrap();
    let s = g.sized();
    assert_eq!(s.need(true), (w + init_s + w + ple) as u64);
    assert_eq!(s.need(false), (w + init_s * 2) as u64);
    drop((_ple, r, g));

    // Co-resident second runner loading alongside an already-warmed first runner.
    let g = sizer::sizing();
    let mut r1 = crate::open(weighted(w, init_s), &host()).unwrap();
    r1.mark_weights_loaded();
    r1.replan(&weighted(w, warm_s)).unwrap();
    let mut r2 = crate::open(weighted(2048, init_s), &host()).unwrap();
    r2.mark_weights_loaded();
    let s = g.sized();
    assert_eq!(s.need(true), (w + warm_s + 2048 + init_s + 2048) as u64);
    assert_eq!(s.need(false), (w + warm_s + 2048 + init_s) as u64);
    drop((r2, r1, g));
}

#[test]
fn sizes_starting_pool() {
    assert!(!sizer::counting_full_pool());
    let _full = sizer::sizing();
    assert!(sizer::counting_full_pool());
    let _start = sizer::sizing().starting_pool();
    let worker = sizer::current_scope().unwrap();
    let seen =
        std::thread::spawn(|| worker.run(|| (sizer::counting(), sizer::counting_full_pool())));
    assert_eq!(seen.join().unwrap(), (true, false));

    let mut tight = host();
    tight.memory = tessera_engine_settings::Memory::Bytes(4096);
    let mut r = crate::open(bare(vec![8192, 4096]), &tight).unwrap();
    r.set_host_pool(2048).unwrap();
    assert_eq!(r.base().host_pool, 2048);
    assert_eq!(r.base().reserved_bytes(), 0);
}

/// A limit on a parent cgroup bounds its children.
#[cfg(target_os = "linux")]
#[test]
fn cgroup_parent_limit() {
    let root = tessera_testkit::Scratch::new("cgroup");
    let own = root.join("parent/own");
    std::fs::create_dir_all(&own).unwrap();
    std::fs::write(root.join("parent/memory.max"), "8589934592").unwrap();
    std::fs::write(root.join("parent/memory.current"), "1073741824").unwrap();
    std::fs::write(own.join("memory.max"), "max").unwrap();
    let got = tessera_gpukit::platform::cgroup_limits(&root, own);
    assert_eq!(got, [[8 << 30, 1 << 30, 0]]);
}

#[test]
fn sizer_kept_grow_overlap() {
    let mib = 1usize << 20;
    let mut base = bare(vec![10 * mib, 10 * mib, 10 * mib, 10 * mib]);
    base.kept = (0..4)
        .map(|i| (i, Slot::floats(i, (10 * mib) / 4)))
        .collect();
    // Dedicated growing buffers replace in place, overlapping only max_ded.
    let mut full = bare(vec![100 * mib, 200 * mib, 400 * mib, 10 * mib]);
    full.kept = (0..4)
        .map(|i| (i, Slot::floats(i, full.buffers[i as usize] / 4)))
        .collect();
    assert_eq!(sizer::kept_grow_overlap(&base, &full), (400 * mib) as u64);
    // Dedicated shrinking buffers hold old buffer alongside smaller replacement.
    assert_eq!(sizer::kept_grow_overlap(&full, &base), (400 * mib) as u64);
    // Shared buffers stay live until compact, overlapping full shared size.
    let mut shared = bare(vec![300 * mib]);
    shared.kept = vec![
        (0, Slot::floats(0, (100 * mib) / 4)),
        (1, {
            let mut s = Slot::floats(0, (200 * mib) / 4);
            s.offset = 100 * mib;
            s
        }),
    ];
    assert_eq!(sizer::kept_grow_overlap(&base, &shared), (300 * mib) as u64);
    // Splitting a shared base buffer keeps it live.
    let mut split_full = bare(vec![200 * mib, 400 * mib]);
    split_full.kept = vec![
        (0, Slot::floats(0, (200 * mib) / 4)),
        (1, Slot::floats(1, (400 * mib) / 4)),
    ];
    assert_eq!(
        sizer::kept_grow_overlap(&shared, &split_full),
        (700 * mib) as u64
    );
    // Budget between (fk + max_ded) and 2*fk admits exact overlap only.
    let mut pl = tessera_gpukit::Platform::preset("cuda", "sm_120").unwrap();
    (pl.memory, pl.integrated) = (2000 * mib as u64, false);
    let mut r = crate::sizer::passive(&base, pl, "test", |_| {});
    r.base_mut().budget = Some((1200 * mib) as u64);
    let pp = sizer::plan_parts(&full);
    let hi = [pp[1], pp[2], pp[3], pp[4], pp[5]];
    let ov = sizer::kept_grow_overlap(&base, &full);
    assert!(sizer::stage_fits(r.as_ref(), (50 * mib as u64, 0), hi, (0, 0)).is_none());
    assert!(sizer::stage_fit_check(r.as_ref(), (50 * mib as u64, 0), hi, ov, (0, 0)).is_ok());
}

#[test]
fn sizer_20m_uma_owned() {
    let gib = 1usize << 30;
    let mib = 1usize << 20;
    let mut pl = tessera_gpukit::Platform::preset("cuda", "sm_121").unwrap();
    (pl.memory, pl.integrated) = (132_913_758_208, true);
    let live_avail = Some(123_659_520u64 * 1024);
    // 4x128 GiB GB10 UMA: 73 GiB weights, 32K KV.
    let mut base = bare(vec![
        73 * gib,
        5 * mib,
        2 * mib,
        5 * mib,
        2 * mib,
        5 * mib,
        2 * mib,
        10 * mib,
        3 * mib,
        64 * mib,
    ]);
    base.weights = vec![loaded(0, Slot::floats(0, (73 * gib) / 4))];
    base.kept = (0..8u32)
        .map(|i| (i, Slot::floats(i + 1, base.buffers[(i + 1) as usize] / 4)))
        .collect();
    base.kept_pool_caps = (0..8usize).map(|i| (i, 1_310_720)).collect();
    // 20M NVFP4 KV across four kv_sources.
    let comp_r2 = 3_019_898_880usize;
    let idx_r2 = 754_974_720usize;
    let comp_r1 = 6_039_797_760usize;
    let idx_r1 = 1_509_949_440usize;
    let scratch = 13_790_871_552usize;
    let mut full = bare(vec![
        73 * gib,
        comp_r2,
        idx_r2,
        comp_r2,
        idx_r2,
        comp_r2,
        idx_r2,
        comp_r1,
        idx_r1,
        scratch,
    ]);
    full.weights = vec![loaded(0, Slot::floats(0, (73 * gib) / 4))];
    full.kept = (0..8u32)
        .map(|i| (i, Slot::floats(i + 1, full.buffers[(i + 1) as usize] / 4)))
        .collect();
    let pp = sizer::plan_parts(&full);
    let hi = [pp[1], pp[2], pp[3], pp[4], pp[5]];
    let ov = sizer::kept_grow_overlap(&base, &full);
    assert_eq!(ov, comp_r1 as u64);
    let extra = (3_500 * mib as u64, 1_323_827_200u64);
    let reserve = (4 * gib as u64, 0u64);
    // Rejects shared-arena 2*fk overlap without dynamic layout.
    let mut static_base = base.clone();
    static_base.kept_pool_caps.clear();
    let mut rs = crate::sizer::passive(&static_base, pl.clone(), "test", |_| {});
    let bm = rs.base_mut();
    (bm.budget, bm.device_memory) = (crate::run::Base::new(Device, &pl).budget, true);
    let err =
        crate::run::budget::stage_fits_res(rs.as_ref(), extra, (hi, hi[0]), (reserve, live_avail))
            .unwrap_err();
    assert!(err.projected > err.cap && err.delta == extra.0 && err.largest == extra.1);
    assert_eq!(
        (err.high, err.kept_ov, err.total, err.live_avail),
        (hi, hi[0], reserve.0, live_avail)
    );
    // Admits owned-attention with and without attic headroom.
    for attic in [0u64, 16 * gib as u64] {
        let mut r = crate::sizer::passive(&base, pl.clone(), "test", |_| {});
        let bm = r.base_mut();
        (bm.budget, bm.device_memory) = (crate::run::Base::new(Device, &pl).budget, true);
        bm.extend_budget(attic);
        assert!(
            crate::run::budget::stage_fits_res(r.as_ref(), extra, (hi, ov), (reserve, live_avail))
                .is_ok()
        );
    }
}
