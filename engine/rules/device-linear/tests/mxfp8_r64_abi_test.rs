//! Admission, occupancy, and override ABI tests for MXFP8 r64.

mod common;

use common::multi_linear_graph;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pins, Platform, lower};
use tessera_run::overrides::{Overrides, Pending, apply_launch, entry as override_entry};
use tessera_testkit::graphs::linear;

#[test]
fn r64_smem_override_contract() {
    const MX64_SMEM: usize = (64 * 140 + 64 * 36 + 64) * 4;
    const MX64_DBUF_SMEM: usize = (2 * 64 * 68 + 2 * 64 * 36 + 2 * 64) * 4;
    let rows = [Dim::bounded(Rows, 64)];
    let form = named("mxfp8").expect("mxfp8 form");
    let make_plat = |arch: &str, dyn_bytes: usize| {
        let mut p = Platform {
            backend: "cuda".into(),
            arch: arch.into(),
            units: 48,
            bandwidth: 273e9,
            ..Platform::host(Limits {
                group_bytes: 48 * 1024,
                dynamic_group_bytes: dyn_bytes,
                ..Limits::assumed()
            })
        };
        if arch.starts_with("sm_12") {
            p.row.as_mut().unwrap().mxfp8_tile = Some([16, 8, 32]);
        }
        p
    };

    // 48 KB-only sm_121 rejects dbuf and uses static fallback.
    let small_dev = Device::default()
        .on(make_plat("sm_121", 0))
        .pinned(Pins::all(form));
    for (k, n, m, want, want_smem) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64", MX64_SMEM),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_sk", MX64_SMEM + 16),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &small_dev.clone().favoring("fast_mm_r64_fallback"),
        )
        .expect("48 KB device lowers via static fallback");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        assert_eq!(override_entry(&src), want);
        assert_eq!(step.kernel.needs().group_bytes, want_smem);
        assert_eq!(step.kernel.needs().dynamic_shared, 0);
    }

    // sm_100 uses static layout without dynamic smem.
    let sm100 = Device::default()
        .on(make_plat("sm_100", 228 * 1024))
        .pinned(Pins::all(form));
    for (k, n, m, want, want_smem) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64", MX64_SMEM),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_sk", MX64_SMEM + 16),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &sm100.clone().favoring("fast_mm_r64_fallback"),
        )
        .expect("sm_100 lowers");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        assert_eq!(override_entry(&src), want);
        assert_eq!(step.kernel.needs().group_bytes, want_smem);
        assert_eq!(step.kernel.needs().dynamic_shared, 0);
        let (_, smem) = apply_launch(
            step.kernel.shape().unwrap(),
            step.kernel.needs().dynamic_shared as u32,
            None,
        );
        assert_eq!(smem, 0);
    }

    // Natural unfavored sm_100 lowering never reserves 53,760 B.
    let p100_nat = lower(&linear(&rows, 768, 10240), 0, &[(Rows, 48)], &sm100)
        .expect("unfavored sm_100 lowers");
    assert_eq!(
        override_entry(&p100_nat.steps[0].kernel.source()),
        "tessera_mm_mxfp8_r64"
    );
    assert_eq!(p100_nat.steps[0].kernel.needs().dynamic_shared, 0);
    assert_eq!(p100_nat.steps[0].kernel.needs().group_bytes, MX64_SMEM);

    // sm_121 with 99 KB admits all 6 versioned dbuf keys.
    let sm121 = Device::default()
        .on(make_plat("sm_121", 99 * 1024))
        .pinned(Pins::all(form));
    let p121_nat = lower(&linear(&rows, 768, 10240), 0, &[(Rows, 48)], &sm121)
        .expect("unfavored sm_121 lowers");
    assert_eq!(
        override_entry(&p121_nat.steps[0].kernel.source()),
        "tessera_mm_mxfp8_r64_dbuf"
    );
    assert_eq!(
        p121_nat.steps[0].kernel.needs().dynamic_shared,
        MX64_DBUF_SMEM
    );
    let mut dbuf_keys = Vec::new();
    for (k, n, m, want) in [
        (768u64, 10240u64, 48u64, "tessera_mm_mxfp8_r64_dbuf"),
        (4608, 64, 48, "tessera_mm_mxfp8_r64_dbuf_sk"),
    ] {
        let plan = lower(
            &linear(&rows, k, n),
            0,
            &[(Rows, m)],
            &sm121.clone().favoring("fast_mm"),
        )
        .expect("sm_121 direct lowers");
        let step = &plan.steps[0];
        let src = step.kernel.source();
        let key = override_entry(&src).to_string();
        assert_eq!(key, want);
        assert_eq!(step.kernel.needs().group_bytes, 0);
        assert_eq!(step.kernel.needs().dynamic_shared, MX64_DBUF_SMEM);
        assert!(step.kernel.needs().mxfp8_tile);
        let (_, smem) = apply_launch(
            step.kernel.shape().unwrap(),
            step.kernel.needs().dynamic_shared as u32,
            None,
        );
        assert_eq!(smem as usize, MX64_DBUF_SMEM);
        dbuf_keys.push(key);
    }

    for (count, n, split_pad, want_dbuf, want_legacy) in [
        (
            2u32,
            2048u64,
            0usize,
            "tessera_mm_mxfp8_r64_dbuf_m2",
            "tessera_mm_mxfp8_r64_m2",
        ),
        (
            3,
            2048,
            0,
            "tessera_mm_mxfp8_r64_dbuf_m3",
            "tessera_mm_mxfp8_r64_m3",
        ),
        (
            2,
            1024,
            16,
            "tessera_mm_mxfp8_r64_dbuf_m2_sk",
            "tessera_mm_mxfp8_r64_m2_sk",
        ),
        (
            3,
            512,
            16,
            "tessera_mm_mxfp8_r64_dbuf_m3_sk",
            "tessera_mm_mxfp8_r64_m3_sk",
        ),
    ] {
        let g = multi_linear_graph(&rows, 2304, n, count);
        let p121 = lower(
            &g,
            0,
            &[(Rows, 48)],
            &sm121.clone().favoring("fast_mm_multi"),
        )
        .expect("sm_121 multi lowers");
        let s121 = p121
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
            .expect("expected sm_121 multi");
        let src121 = s121.kernel.source();
        let key = override_entry(&src121).to_string();
        assert_eq!(key, want_dbuf);
        assert_eq!(s121.kernel.needs().group_bytes, split_pad);
        assert_eq!(s121.kernel.needs().dynamic_shared, MX64_DBUF_SMEM);
        dbuf_keys.push(key);

        for dev in [&sm100, &small_dev] {
            let p_fb = lower(
                &g,
                0,
                &[(Rows, 48)],
                &dev.clone().favoring("fast_mm_multi_fallback"),
            )
            .expect("fallback multi lowers");
            let s_fb = p_fb
                .steps
                .iter()
                .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
                .expect("expected fallback multi");
            let src_fb = s_fb.kernel.source();
            assert_eq!(override_entry(&src_fb), want_legacy);
            assert_eq!(s_fb.kernel.needs().group_bytes, MX64_SMEM + split_pad);
            assert_eq!(s_fb.kernel.needs().dynamic_shared, 0);
        }
    }

    // Small split multi reserves 16-byte padded static smem.
    for (k, mult) in [(2304u64, 1usize), (2560u64, 2usize)] {
        let g_sm = multi_linear_graph(&rows, k, 512, 3);
        let p_sm = lower(
            &g_sm,
            0,
            &[(Rows, 8)],
            &sm121.clone().favoring("fast_mm_multi"),
        )
        .expect("small split multi lowers");
        let s_sm = p_sm
            .steps
            .iter()
            .find(|s| s.kernel.name() == "fast_mm_mxfp8_multi")
            .expect("expected small split multi");
        assert_eq!(
            override_entry(&s_sm.kernel.source()),
            "tessera_mm_mxfp8_r8_m3_sk"
        );
        assert_eq!(s_sm.kernel.needs().group_bytes, mult * 16 * 140 * 4 + 16);
        assert_eq!(s_sm.kernel.needs().dynamic_shared, 0);
    }

    // Legacy override file does not match dynamic dbuf key.
    let dir = tessera_testkit::scratch(&format!("r64-dbuf-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let files: Overrides<String> = Overrides::new(dir.clone(), Backend::Cuda);
    let legacy_key = "tessera_mm_mxfp8_r64";
    std::fs::write(files.path(legacy_key), "// legacy static override").unwrap();
    for key in &dbuf_keys {
        assert_ne!(files.path(key), files.path(legacy_key));
        assert!(
            files.scan(key, false, || "planned".to_string()).is_none(),
            "legacy file must not match {key}"
        );
    }
    let dbuf_key = "tessera_mm_mxfp8_r64_dbuf";
    std::fs::write(files.path(dbuf_key), "// dynamic override").unwrap();
    assert!(matches!(
        files.scan(dbuf_key, false, || "planned".to_string()),
        Some(Pending::Compile { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
