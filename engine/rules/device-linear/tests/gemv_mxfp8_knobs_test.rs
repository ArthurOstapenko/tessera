//! Lowering and CUDA parity tests for fast_gemv_mxfp8 tunable decode knobs.

mod common;

use common::{
    cuda_plat, cuda_platform as live_cuda, device_run, fixed_meta, packed_weight, parity, same,
    tuned,
};
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Dim, Graph};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored, named};
use tessera_lower::{Device, Pins, Plan, Platform, Shape, Weight, lower};
use tessera_run::overrides::{Overrides, Pending, entry as override_entry};
use tessera_testkit::graphs::{linear, with_bf16_x};
use tessera_testkit::{Noise, max_abs_diff, x_pair, x_pair_of};

fn mxfp8_dev(platform: Platform) -> Device {
    Device::default()
        .on(platform)
        .pinned(Pins::default().pin("w", named("mxfp8").unwrap()))
}

fn cuda_platform() -> Platform {
    let mut p = cuda_plat("sm_121a", 48, 273e9, 99 * 1024);
    p.row.as_mut().unwrap().mxfp8_tile = None;
    p.name = "NVIDIA GB10".into();
    p
}

#[test]
fn mxfp8_knobs_lower() {
    let mut dev = mxfp8_dev(cuda_platform());
    let g_wide = linear(&[Dim::bounded(Rows, 64)], 2304, 3072);
    let grid = |across, threads| Some(Shape::grid((across, 1), threads));
    let gemv = |g: &Graph, dev: &Device, entry: &str, shape| {
        let plan = lower(g, 0, &[(Rows, 1)], dev).unwrap();
        let step = &plan.steps[0];
        let (e, pre) = fixed_meta(step);
        assert_eq!((step.kernel.name(), e), ("fast_gemv_mxfp8", entry));
        assert_eq!(step.kernel.shape(), shape);
        pre.to_owned()
    };
    let p_def = gemv(&g_wide, &dev, "tessera_gemv_mxfp8", grid(3072 / 8, 256));
    for name in ["WARPS", "PREFETCH", "LOAD", "UNROLL"] {
        assert!(
            !p_def.contains(&format!("GEMV_MXFP8_{name}")),
            "got: {p_def}"
        );
    }
    for spec in [
        "warps=4",
        "narrow_max_n=1024",
        "narrow_warps=2",
        "prefetch=0",
        "load_hint=1",
        "unroll=4",
        "min_blocks=4",
    ] {
        dev.knobs.parse(&format!("fast_gemv_mxfp8:{spec}")).unwrap();
    }
    let w4 = "tessera_gemv_mxfp8_w4_f32_f32";
    let pw = gemv(&g_wide, &dev, w4, grid(3072 / 4, 128));
    for (k, v) in [
        ("WARPS", 4),
        ("PREFETCH", 0),
        ("LOAD", 1),
        ("UNROLL", 4),
        ("BLK", 4),
    ] {
        assert!(
            pw.contains(&format!("#define GEMV_MXFP8_{k} {v}")),
            "got: {pw}"
        );
    }
    let g_narrow = linear(&[Dim::bounded(Rows, 64)], 2304, 384);
    let w2 = "tessera_gemv_mxfp8_w2_f32_f32";
    let pn = gemv(&g_narrow, &dev, w2, grid(384 / 2, 64));
    assert!(pn.contains("#define GEMV_MXFP8_WARPS 2"));

    let mut dev8 = mxfp8_dev(cuda_platform());
    dev8.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let pre8 = gemv(&g_wide, &dev8, "tessera_gemv_mxfp8", grid(3072 / 8, 256));
    assert!(!pre8.contains("GEMV_MXFP8_WARPS"));

    let g_kv = linear(&[Dim::bounded(Rows, 64)], 8192, 256);
    assert_eq!(
        lower(&g_kv, 0, &[(Rows, 1)], &dev8).unwrap().steps[0]
            .kernel
            .name(),
        "fast_gemv_mxfp8"
    );
    let g_pre = linear(&[Dim::bounded(Rows, 2048)], 2304, 3072);
    assert!(
        lower(&g_pre, 0, &[(Rows, 2048)], &dev)
            .unwrap()
            .steps
            .iter()
            .all(|s| s.kernel.name() != "fast_gemv_mxfp8")
    );

    let mut sm120 = cuda_plat("sm_120", 188, 1792e9, 99 * 1024);
    sm120.row.as_mut().unwrap().mxfp8_tile = None;
    let mut bdev = Device::default().on(sm120).pinned(Pins::all(BF16_FORM));
    assert_eq!(
        fixed_meta(&lower(&g_kv, 0, &[(Rows, 1)], &bdev).unwrap().steps[0]).0,
        "tessera_gemv_bf16_narrow"
    );
    bdev.knobs.parse("fast_gemv_bf16:narrow_max_n=64").unwrap();
    assert_eq!(
        fixed_meta(&lower(&g_kv, 0, &[(Rows, 1)], &bdev).unwrap().steps[0]).0,
        "tessera_gemv_bf16"
    );
}

fn gemv_plan(
    plat: &Platform,
    form: &'static dyn Stored,
    knobs: &[&str],
    dims: (u64, u64),
    bf16: (bool, bool),
) -> (Graph, Plan) {
    let mut pins = Pins::default().pin("w", form);
    if bf16.1 {
        pins = pins.outputs(BF16_FORM);
    }
    let base = Device::default().on(plat.clone()).pinned(pins);
    let dev = tuned(base.favoring("fast_gemv"), knobs);
    let g = linear(&[Dim::bounded(Rows, 64)], dims.0, dims.1);
    let g = if bf16.0 { with_bf16_x(g) } else { g };
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    (g, plan)
}

#[test]
fn gemv_override_abi_isolation() {
    let plat = cuda_platform();
    let root = tessera_testkit::scratch(&format!("gemv-abi-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    let ov: Overrides<String> = Overrides::new(root.clone(), Backend::Cuda);

    for (form_name, legacy, def) in [
        ("mxfp8", "tessera_gemv_mxfp8", "GEMV_MXFP8"),
        ("int4_g32", "tessera_gemv_int4", "GEMV_INT4"),
    ] {
        let form = named(form_name).unwrap();
        let rule = format!("fast_gemv_{form_name}");
        let prefix = format!("{legacy}_w4");
        let f32_w4 = format!("{prefix}_f32_f32");
        std::fs::write(ov.path(legacy), "// legacy w8 override").unwrap();
        std::fs::write(ov.path(&f32_w4), "// f32/f32 w4 override").unwrap();

        let w8 = format!("{rule}:warps=8");
        let (_, p8) = gemv_plan(&plat, form, &[&w8], (1024, 256), (false, false));
        let src8 = p8.steps[0].kernel.source();
        let k8 = override_entry(&src8);
        assert_eq!(k8, legacy);
        assert!(matches!(
            ov.scan(k8, false, || String::from("stock")),
            Some(Pending::Compile { .. })
        ));

        let w4 = format!("{rule}:warps=4");
        for (x_bf16, y_bf16, tag) in [
            (false, false, "f32_f32"),
            (false, true, "f32_bf16"),
            (true, false, "bf16_f32"),
            (true, true, "bf16_bf16"),
        ] {
            let (_, plan) = gemv_plan(&plat, form, &[&w4], (1024, 256), (x_bf16, y_bf16));
            let pre = fixed_meta(&plan.steps[0]).1;
            assert!(
                pre.contains(&format!("#define {def}_WARPS 4")),
                "got: {pre}"
            );
            let src = plan.steps[0].kernel.source();
            let key = override_entry(&src);
            assert_eq!(key, format!("{prefix}_{tag}"));
            assert_ne!(ov.path(key), ov.path(legacy));
            let hit = ov.scan(key, false, || String::from("stock"));
            assert_eq!(
                matches!(hit, Some(Pending::Compile { .. })),
                !x_bf16 && !y_bf16
            );
        }
    }
    // Non-1024 INT4 launches isolate from legacy k%1024 overrides.
    let int4 = named("int4_g32").unwrap();
    std::fs::write(
        ov.path("tessera_gemv_int4_k256_w8_f32_f32"),
        "// k256 w8 override",
    )
    .unwrap();
    for (warps, x_bf16, y_bf16, tag) in [
        (8u64, false, false, "f32_f32"),
        (8, false, true, "f32_bf16"),
        (8, true, false, "bf16_f32"),
        (8, true, true, "bf16_bf16"),
        (4, false, false, "f32_f32"),
    ] {
        let spec = format!("fast_gemv_int4_g32:warps={warps}");
        let (_, plan) = gemv_plan(&plat, int4, &[&spec], (2560, 256), (x_bf16, y_bf16));
        let src = plan.steps[0].kernel.source();
        let key = override_entry(&src);
        assert_eq!(key, format!("tessera_gemv_int4_k256_w{warps}_{tag}"));
        assert_ne!(ov.path(key), ov.path("tessera_gemv_int4"));
        assert_ne!(ov.path(key), ov.path("tessera_gemv_int4_w4_f32_f32"));
        assert_eq!(
            ov.scan(key, false, || String::from("stock")).is_some(),
            warps == 8 && !x_bf16 && !y_bf16
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn mxfp8_knobs_parity() {
    let Some((settings, plat)) = live_cuda() else {
        return;
    };
    let mxfp8 = named("mxfp8").expect("mxfp8 form registered");
    let mut rng = Noise(0x5EED_F808);
    let cases = [
        (2304u64, 384u64, false, false, 1u64, 0u64, 1u64, 2u64),
        (2304, 384, true, false, 2, 0, 2, 4),
        (2304, 1024, true, true, 4, 0, 1, 1),
        (3072, 1024, false, false, 8, 1, 2, 8),
        (1792, 512, true, false, 16, 0, 0, 4),
        (768, 256, false, true, 1, 1, 1, 8),
        (256, 128, true, true, 4, 0, 2, 2),
        (1024, 256, false, true, 4, 0, 1, 4),
        (128, 37, false, false, 4, 1, 2, 4),
        (384, 37, true, false, 1, 0, 1, 2),
        (896, 37, false, true, 2, 1, 0, 4),
        (2688, 257, true, true, 8, 1, 2, 4),
    ];
    for (k, n, x_bf16, y_bf16, warps, pf, lh, unroll) in cases {
        let specs = [
            format!("fast_gemv_mxfp8:warps={warps}"),
            format!("fast_gemv_mxfp8:prefetch={pf}"),
            format!("fast_gemv_mxfp8:load_hint={lh}"),
            format!("fast_gemv_mxfp8:unroll={unroll}"),
        ];
        let refs: Vec<&str> = specs.iter().map(String::as_str).collect();
        let (_, plan) = gemv_plan(&plat, mxfp8, &refs, (k, n), (x_bf16, y_bf16));
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_mxfp8");
        let w = packed_weight(mxfp8, vec![n as usize, k as usize], &mut rng);
        let x = x_pair(1, k as usize, x_bf16, &mut rng);
        let g = linear(&[Dim::bounded(Rows, 64)], k, n);
        let (cos, diff) = parity(&settings, plan, &g, &[w], &[x], y_bf16);
        assert!(
            cos > 0.9999 && diff < 0.05,
            "k={k} n={n} x_bf16={x_bf16} y_bf16={y_bf16} w={warps} pf={pf} lh={lh} u={unroll}: cos={cos} max_abs={diff}"
        );
    }
}

#[test]
fn int4_warps_parity() {
    let int4 = named("int4_g32").unwrap();
    let plat = cuda_platform();
    for k in [256u64, 512, 768, 1280] {
        let (_, p) = gemv_plan(
            &plat,
            int4,
            &["fast_gemv_int4_g32:warps=4"],
            (k, 256),
            (false, false),
        );
        assert_eq!(p.steps[0].kernel.name(), "fast_gemv_int4_g32");
    }

    let Some((settings, gpu_plat)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x1474_0A19);
    for (k, warps, y_bf16) in [
        (1024u64, 1u64, false),
        (1024, 4, false),
        (1024, 4, true),
        (1024, 8, false),
        (1024, 16, false),
        (256, 8, false),
        (512, 8, false),
        (768, 4, true),
        (1280, 8, false),
        (1536, 8, false),
        (1792, 4, false),
    ] {
        let spec = format!("fast_gemv_int4_g32:warps={warps}");
        let (g, plan) = gemv_plan(&gpu_plat, int4, &[&spec], (k, 256), (false, y_bf16));
        assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
        let (entry, _) = fixed_meta(&plan.steps[0]);
        let io = if y_bf16 { "f32_bf16" } else { "f32_f32" };
        let want_entry = if !k.is_multiple_of(1024) {
            format!("tessera_gemv_int4_k256_w{warps}_{io}")
        } else if warps == 8 {
            "tessera_gemv_int4".to_string()
        } else {
            format!("tessera_gemv_int4_w{warps}_{io}")
        };
        assert_eq!(entry, want_entry);
        let ku = k as usize;
        let w = packed_weight(int4, vec![256, ku], &mut rng);
        let x = same(vec![1, ku], 0.5, &mut rng);
        let (cos, diff) = parity(&settings, plan, &g, &[w], &[x], y_bf16);
        assert!(
            cos > 0.9999 && diff < 0.05,
            "int4 k={k} warps={warps} y_bf16={y_bf16}: cos={cos} max_abs={diff}"
        );
    }
    // Preserve F32/BF16 range across full chunks and tails.
    let sub_f16 = f32::from_bits(0x3300_0000);
    for (k, x_bf16) in [
        (1024usize, false),
        (256, false),
        (1280, true),
        (2560, false),
    ] {
        let mut w_raw = vec![0x88u8; 32 * (k / 32) * 18];
        for r in 0..32 {
            for blk in 0..(k / 32) {
                let off = (r * (k / 32) + blk) * 18;
                w_raw[off..off + 2].copy_from_slice(&0x3000u16.to_le_bytes());
                if blk == 0 || blk == (k / 32) - 1 {
                    w_raw[off + 2] = 0x8C;
                }
            }
        }
        let ref_w = [Tensor::f32(vec![32, k], int4.unpack_all(&w_raw))];
        let ref_g = linear(&[Dim::bounded(Rows, 64)], k as u64, 32);
        for val in [131072.0f32, sub_f16, 1.0e38] {
            let (_, plan) = gemv_plan(&gpu_plat, int4, &[], (k as u64, 32), (x_bf16, false));
            assert_eq!(plan.steps[0].kernel.name(), "fast_gemv_int4_g32");
            let mut x_f32 = vec![0.0f32; k];
            (x_f32[0], x_f32[k - 32]) = (val, val);
            let (ref_x, x_in) = x_pair_of(vec![1, k], x_f32, x_bf16);
            let want = run(&ref_g, &ref_w, 0, &[ref_x]).unwrap();
            let w = Weight::Packed(int4, w_raw.clone());
            let got = device_run(&settings, plan, &[&w], &[&x_in]);
            let (got_f, want_f) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            assert!(
                got_f.iter().all(|v| v.is_finite() && *v != 0.0),
                "range k={k} val={val}"
            );
            let rel = max_abs_diff(got_f, want_f) / want_f[0].abs();
            assert!(
                rel < 1e-6,
                "range k={k} bf16={x_bf16} val={val}: got={} want={}",
                got_f[0],
                want_f[0]
            );
        }
    }
}
