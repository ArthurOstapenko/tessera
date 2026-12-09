//! ROCm epilogue and BF16 WMMA selection and parity tests.

use crate::rocm_test::{
    check_epi_gpu, check_epi_scaled, check_trellis_case, fixed_rocm, gpu_env, rdna3_platform,
    run_close, with_bias_weight,
};
use tessera_gpukit::Platform;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, Op, Stage};
use tessera_lower::form::{BF16_FORM, F16_FORM, named};
use tessera_lower::{Device, Pins, Settings, Shape, Source, explain, lower};
use tessera_testkit::graphs::{linear, with_bf16_x, with_stage};

/// `k`, `n`, `m`, activation, gated, and first kernel.
type Case = (u64, u64, u64, Act, bool, &'static str);

/// `act(x w^T)`, times another input when `mul`.
fn epi_graph(k: u64, n: u64, act: Act, mul: bool) -> Graph {
    let rows = [Dim::bounded(Rows, 2048)];
    let g = with_stage(linear(&rows, k, n), Stage::Act(act), None);
    if !mul {
        return g;
    }
    let ty = g.nodes[g.entries[0].outputs[0].node.0 as usize].ty.clone();
    with_stage(g, Stage::Mul, Some(ty))
}

fn bf16_pins() -> Pins {
    Pins::default().pin("w", BF16_FORM)
}

fn rdna3_dev() -> Device {
    Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(bf16_pins())
}

fn first_kernel(g: &Graph, m: u64, dev: &Device) -> String {
    let plan = lower(g, 0, &[(Rows, m)], dev).unwrap();
    plan.steps[0].kernel.name().to_string()
}

/// Checks that a fused ROCm kernel comes first.
fn check_select(dev: &Device, (k, n, m, act, mul, want): Case) -> Graph {
    let g = epi_graph(k, n, act, mul);
    let plan = lower(&g, 0, &[(Rows, m)], dev).unwrap();
    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
    let case = format!("k={k} n={n} m={m} act={act:?} mul={mul}");
    assert!(
        names[0].starts_with(want),
        "{case}: want {want}, got {names:?}"
    );
    assert!(
        !names
            .iter()
            .any(|nm| nm.starts_with("tiled") || nm.starts_with("map")),
        "{case}: unfused {names:?}"
    );
    g
}

#[test]
fn rocm_epi_selection() {
    let dev = rdna3_dev();
    for case in [
        // Attention gate: sigmoid(x w^T) * other.
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 3072, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        // Router: sigmoid(x w^T) at m=1, m=4, and prefill.
        (2304, 128, 1, Act::Sigmoid, false, "rocm_gemv_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        // SwiGLU gated projection: silu(x w^T) * other.
        (2048, 512, 1, Act::Silu, true, "rocm_gemv_bf16"),
        // Cross-pass gates: tanh and tanh(x w^T) * other.
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 2304, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        check_select(&dev, case);
    }
}

#[test]
fn rocm_bf16_decode_grid() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want_entry, want_across) in [
        (2304u64, 1024u64, 1u64, "rocm_gemv_bf16_r4", 80usize),
        (3072, 2304, 1, "rocm_gemv_bf16_r4", 80),
        (2304, 3072, 1, "rocm_gemv_bf16_r4", 80),
        (2304, 201024, 1, "rocm_gemv_bf16_r4", 80),
        (2304, 128, 1, "rocm_gemv_bf16_narrow", 128),
        (3072, 2304, 4, "rocm_mm_bf16_mv4_w8r4", 160),
        (2304, 3072, 4, "rocm_mm_bf16_mv4_w8r4", 160),
        (2304, 1024, 4, "rocm_mm_bf16_mv4_w8r4", 160),
        (2304, 201024, 4, "rocm_mm_bf16_mv4_w8r4", 160),
        (3072, 2304, 8, "rocm_mm_bf16_r16", 36),
        (2304, 201024, 8, "rocm_mm_bf16_r16", 3141),
        (3072, 2304, 32, "rocm_mm_bf16_r32", 36),
        (2304, 201024, 32, "rocm_mm_bf16_r32", 3141),
        (2304, 3072, 64, "rocm_mm_bf16_r64", 48),
        (2304, 3072, 256, "rocm_mm_bf16_r64x128_db", 24),
        (3072, 2304, 916, "rocm_mm_bf16_r64x128_db", 18),
        (2304, 3072, 2048, "rocm_mm_bf16_r128", 24),
        (2048, 8192, 2048, "rocm_mm_bf16_r128x256", 32),
    ] {
        let plan = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let kernel = &plan.steps[0].kernel;
        let Source::Fixed { entry, .. } = kernel.source() else {
            panic!("k={k} n={n} m={m}: not a fixed source");
        };
        let Some(Shape::Grid { across, .. }) = kernel.shape() else {
            panic!("k={k} n={n} m={m}: not a grid");
        };
        assert_eq!(
            (entry, across),
            (want_entry, want_across),
            "k={k} n={n} m={m}"
        );
    }
}

#[test]
fn rocm_epi_gpu_parity() {
    let Some(mut env) = gpu_env(0xE110_516A) else {
        return;
    };
    let platform = env.platform.clone();
    let dev = Device::default().on(platform.clone()).pinned(bf16_pins());
    for case in [
        (2304, 3072, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 128, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (1024, 64, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (264, 1025, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (512, 2305, 1, Act::Sigmoid, true, "rocm_gemv_bf16"),
        (2304, 3072, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (2304, 128, 4, Act::Sigmoid, true, "rocm_mm_bf16_mv"),
        (256, 512, 64, Act::Sigmoid, true, "rocm_mm_bf16"),
        (2304, 128, 4, Act::Sigmoid, false, "rocm_mm_bf16_mv"),
        (2048, 512, 1, Act::Silu, true, "rocm_gemv_bf16"),
        (2304, 128, 64, Act::Sigmoid, false, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, true, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, true, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, true, "rocm_mm_bf16"),
        (64, 2304, 1, Act::Tanh, false, "rocm_gemv_bf16"),
        (64, 2304, 4, Act::Tanh, false, "rocm_mm_bf16_mv"),
        (64, 256, 64, Act::Tanh, false, "rocm_mm_bf16"),
    ] {
        let g = check_select(&dev, case);
        let (k, n, m, _, mul, _) = case;
        check_epi_gpu(&g, bf16_pins(), [m, k, n], mul, 0.99999, &mut env);
    }
    if platform.arch.starts_with("gfx11") || platform.arch.starts_with("gfx12") {
        let mxfp8 = Pins::all(named("mxfp8").unwrap());
        let dev_mx = Device::default().on(platform.clone()).pinned(mxfp8.clone());
        for (k, n, mul) in [
            (2048u64, 128u64, true),
            (1056, 300, true),
            (1024, 512, false),
            (1024, 4096, true),
        ] {
            let g = check_select(&dev_mx, (k, n, 1, Act::Sigmoid, mul, "rocm_gemv_mxfp8"));
            check_epi_gpu(&g, mxfp8.clone(), [1, k, n], mul, 0.999, &mut env);
        }
    }
}

#[test]
fn rocm_bf16_wmma_selection() {
    let dev = rdna3_dev();
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in [
        (48u64, 128u64, 16u64, "rocm_mm_bf16"),
        (2304, 128, 16, "rocm_mm_bf16_sk"),
        (2304, 3072, 16, "rocm_mm_bf16"),
        (2304, 3072, 64, "rocm_mm_bf16"),
        (2304, 3072, 256, "rocm_mm_bf16"),
        (2304, 201024, 128, "rocm_mm_bf16"),
        (2560, 6144, 1, "rocm_gemv_bf16"),
        (6144, 2560, 4, "rocm_mm_bf16_mv"),
        (6144, 2560, 8, "rocm_mm_bf16_sk"),
    ] {
        let got = first_kernel(&linear(&rows, k, n), m, &dev);
        assert_eq!(got, want, "k={k} n={n} m={m}");
    }
    let int4 = tessera_lower::form::named("int4_g32").unwrap();
    let int4_dev = dev.pinned(Pins::default().pin("w", int4));
    for (k, n, m, want_entry) in [
        (2304u64, 2304u64, 1u64, "rocm_g12_int4_r4"),
        (2304, 2304, 8, "rocm_mm_int4_r16_sk"),
        (2304, 3072, 32, "rocm_mm_int4_r32_sk"),
        (2304, 200058, 32, "rocm_mm_int4_r32"),
    ] {
        let g = match m {
            1 => epi_graph(k, n, Act::Sigmoid, true),
            _ => linear(&rows, k, n),
        };
        let plan = lower(&g, 0, &[(Rows, m)], &int4_dev).unwrap();
        let entry = fixed_rocm(plan.steps[0].kernel.source()).0;
        assert_eq!(entry, want_entry, "int4 k={k} n={n} m={m}");
    }
}

#[test]
fn rocm_bf16_wmma_parity() {
    let Some(mut env) = gpu_env(0xBF16_77AA) else {
        return;
    };
    let dev = Device::default()
        .on(env.platform.clone())
        .pinned(bf16_pins());
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, scale, gated) in [
        (40u64, 100u64, 8u64, 1.0f32, false),
        (2304, 128, 8, 1.0, false),
        (3072, 2304, 8, 1.0, true),
        (48, 100, 16, 1.0, false),
        (2304, 128, 16, 1.0, false),
        (3072, 2304, 32, 1.0, false),
        (256, 300, 47, 1.0, false),
        (2304, 128, 64, 1.0, false),
        (512, 512, 192, 1.0, false),
        (256, 512, 128, 1.0e5, false),
        (256, 512, 64, 1.0, true),
        (256, 512, 192, 1.0, true),
        (144, 1024, 300, 1.0, false),
        (144, 3072, 1536, 1.0, true),
        (2048, 4, 64, 1.0, false),
        (2048, 4, 64, 1.0, true),
    ] {
        let g = if gated {
            epi_graph(k, n, Act::Sigmoid, true)
        } else {
            linear(&rows, k, n)
        };
        let got = first_kernel(&g, m, &dev);
        assert!(got.starts_with("rocm_mm_bf16"), "k={k} n={n} m={m}: {got}");
        check_epi_scaled(&g, bf16_pins(), [m, k, n], gated, scale, 0.99995, &mut env);
    }
    let wide = linear(&rows, 512, 512);
    let mut wide_dev = dev;
    wide_dev.knobs.set("rocm_mm:wide_n_min", 512).unwrap();
    wide_dev.knobs.set("rocm_mm:nt_min_elems", 1024).unwrap();
    let plan = lower(&wide, 0, &[(Rows, 1024)], &wide_dev).unwrap();
    let entry = fixed_rocm(plan.steps[0].kernel.source()).0;
    assert_eq!(entry, "rocm_mm_bf16_r128x256");
    let x = env.draws.tensor(vec![1024, 512]);
    let w = (0..512 * 512).map(|_| env.draws.draw() * 0.5).collect();
    let w = tessera_interp::Tensor::f32(vec![512, 512], w);
    let want =
        tessera_interp::run(&wide, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
    let mut run = tessera_run::open(plan, &env.settings).unwrap();
    run.load(0, w.view()).unwrap();
    run_close(&mut *run, &[x], &want[0], [0.99995, f32::INFINITY], entry);
}

pub(crate) fn rdna4_platform() -> Platform {
    let mut p = rdna3_platform();
    p.arch = "gfx1201".into();
    p.name = "AMD Radeon AI PRO R9700".into();
    p.units = 64;
    p.bandwidth = 644.1e9;
    p.integrated = false;
    p.memory = 32 << 30;
    p
}

#[test]
fn rocm_rdna4_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna4 = rdna4_platform();
    assert_eq!(rdna4.lower().tile(), Some([16, 16, 16]));
    for (fname, k, n) in [
        ("bf16", 1152u64, 4304u64),
        ("bf16", 4304, 1152),
        ("f32", 2304, 32),
        ("f32", 128, 160),
        ("int4_g32", 1024, 512),
        ("int4_g32", 512, 2048),
        ("q4_0", 512, 256),
        ("mxfp8", 1024, 512),
    ] {
        let dev = Device::default()
            .on(rdna4.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        let g = linear(&rows, k, n);
        for m in [1u64, 16, 64, 256] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|nm| nm.contains("rocm_")),
                "{fname} {k}x{n} m={m} picked {names:?}"
            );
        }
    }
    for plat in [rdna4.clone(), rdna3_platform()] {
        for (fname, k, n, want) in [
            ("int4_g32", 4096u64, 128u64, "rocm_g12_int4_narrow"),
            ("int4_g32", 5120, 2048, "rocm_g12_int4_r2"),
            ("int4_g32", 5120, 12288, "rocm_g12_int4_r4"),
            ("int4_g32", 17408, 5120, "rocm_g12_int4"),
            ("q4_0", 4096, 2048, "rocm_g12_q40_r2"),
            ("mxfp8", 4096, 128, "rocm_g12_mxfp8_narrow"),
            ("mxfp8", 5120, 2048, "rocm_g12_mxfp8_r2"),
            ("mxfp8", 4096, 4096, "rocm_g12_mxfp8_r4"),
            ("mxfp8", 17408, 5120, "rocm_g12_mxfp8"),
        ] {
            let dev = Device::default()
                .on(plat.clone())
                .pinned(Pins::all(named(fname).unwrap()));
            let plan = lower(&linear(&rows, k, n), 0, &[(Rows, 1)], &dev).unwrap();
            let kernel = &plan.steps[0].kernel;
            assert_eq!(fixed_rocm(kernel.source()).0, want, "{fname} {k}x{n}");
            let load = kernel.load(0).expect("gemv load");
            assert_eq!(load.trip.special, 0.0, "{fname} {k}x{n} special ops");
            assert_eq!(load.trip.loads, 1.0, "{fname} {k}x{n} load ops");
            assert!(load.trip.shared > 0.0, "{fname} {k}x{n} shared ops");
            if fname == "mxfp8" {
                assert!(load.trip.e4m3 > 0.0, "{fname} {k}x{n} e4m3 ops");
            }
        }
    }
    let mxfp8 = named("mxfp8").unwrap();
    let dev_mx = Device::default()
        .on(rdna4.clone())
        .pinned(Pins::default().pin("w", mxfp8));
    check_select(
        &dev_mx,
        (2048, 128, 1, Act::Sigmoid, true, "rocm_gemv_mxfp8"),
    );
    check_select(
        &dev_mx,
        (4096, 4096, 1, Act::Sigmoid, true, "rocm_gemv_mxfp8"),
    );
    let mut g_bf = linear(&rows, 512, 256);
    g_bf.entries[0].inputs[0].ty.dtype = DType::Bf16;
    for node in &mut g_bf.nodes {
        if !matches!(node.op, Op::Weight(_)) {
            node.ty.dtype = DType::Bf16;
        }
    }
    let why = explain(&g_bf, 0, &[(Rows, 1)], &dev_mx).unwrap().format(10);
    assert!(
        why.contains("rocm_gemv_g12") && why.contains("requires f32 io and leaf weight"),
        "missing rocm_gemv_g12 why: {why}"
    );
    let dev_i4 = Device::default()
        .on(rdna4.clone())
        .pinned(Pins::all(named("int4_g32").unwrap()));
    let p_iu8 = lower(&linear(&rows, 512, 2048), 0, &[(Rows, 256)], &dev_i4).unwrap();
    assert_eq!(p_iu8.steps[0].kernel.name(), "rocm_quant_q8");
    let entry = fixed_rocm(p_iu8.steps[1].kernel.source()).0;
    assert!(entry.starts_with("rocm_mm_int4_iu8_"), "got {entry}");
    let dev_r3 = Device::default()
        .on(rdna3_platform())
        .pinned(Pins::all(named("int4_g32").unwrap()));
    let p_r3 = lower(&linear(&rows, 512, 2048), 0, &[(Rows, 256)], &dev_r3).unwrap();
    assert_ne!(p_r3.steps[0].kernel.name(), "rocm_quant_q8");

    let g_i4_160 = linear(&rows, 160, 2048);
    let l_i4_r4 = lower(&g_i4_160, 0, &[(Rows, 64)], &dev_i4).unwrap().steps[0]
        .kernel
        .load(0)
        .unwrap();
    let l_i4_r3 = lower(&g_i4_160, 0, &[(Rows, 64)], &dev_r3).unwrap().steps[0]
        .kernel
        .load(0)
        .unwrap();
    assert_eq!((l_i4_r4.trips, l_i4_r4.group_bytes), (3.0, 16_384.0));
    assert_eq!((l_i4_r3.trips, l_i4_r3.group_bytes), (5.0, 16_384.0));

    let mxfp8_pins = Pins::all(mxfp8);
    let dev_mx_r4 = Device::default().on(rdna4).pinned(mxfp8_pins.clone());
    let dev_mx_r3 = Device::default().on(rdna3_platform()).pinned(mxfp8_pins);
    for (m, n, want_r4, want_r3) in [
        (16u64, 4096u64, (11_520usize, 4.0), (10_240usize, 4.0)),
        (16, 8192, (11_520, 16.0), (10_240, 16.0)),
        (64, 512, (18_432, 2.0), (16_384, 2.0)),
        (64, 2048, (18_432, 16.0), (16_384, 16.0)),
        (256, 4096, (27_648, 16.0), (24_576, 16.0)),
    ] {
        let g = linear(&rows, 1024, n);
        let k4 = &lower(&g, 0, &[(Rows, m)], &dev_mx_r4).unwrap().steps[0].kernel;
        let k3 = &lower(&g, 0, &[(Rows, m)], &dev_mx_r3).unwrap().steps[0].kernel;
        let l4 = k4.load(0).unwrap();
        let l3 = k3.load(0).unwrap();
        assert_eq!(
            (k4.needs().group_bytes, l4.group_bytes as usize, l4.trips),
            (want_r4.0, want_r4.0, want_r4.1),
            "r4 m={m} n={n}"
        );
        assert_eq!(
            (k3.needs().group_bytes, l3.group_bytes as usize, l3.trips),
            (want_r3.0, want_r3.0, want_r3.1),
            "r3 m={m} n={n}"
        );
    }
}

fn plan_entries(g: &Graph, m: u64, dev: &Device) -> Vec<&'static str> {
    lower(g, 0, &[(Rows, m)], dev)
        .unwrap()
        .steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

#[test]
fn rocm_mul1_trellis_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let rdna = rdna3_platform();
    let dev_of = |b, sfx| {
        let f = named(&format!("trellis_k{b}{sfx}_rot")).unwrap();
        Device::default().on(rdna.clone()).pinned(Pins::all(f))
    };
    for sfx in ["_mul1", "_pmcgx"] {
        for (b, k, n, m, suf) in [
            (4, 512, 512, 1, "k4{s}_v1s"),
            (4, 3712, 2688, 1, "k4{s}_v1s"),
            (4, 512, 512, 3, "k4{s}_v3s"),
            (4, 512, 512, 4, "k4{s}_n1s"),
            (4, 512, 512, 8, "k4{s}_n2s"),
            (4, 512, 512, 16, "k4{s}_t1s"),
            (4, 512, 512, 24, "k4{s}_t2"),
            (3, 512, 512, 1, "k3{s}_v1s"),
            (2, 512, 512, 4, "k2{s}_n1s"),
            (3, 512, 512, 24, "gen2"),
            (4, 512, 512, 64, "pre_k4{s}_t4"),
            (4, 1024, 512, 64, "pre_k4{s}_t4s"),
            (4, 256, 1280, 130, "pre_k4{s}_t8"),
            (4, 256, 2560, 512, "pre_k4{s}_t16"),
            (3, 256, 2560, 512, "pre_k3{s}_t16"),
            (2, 256, 2560, 512, "pre_k2{s}_t16"),
        ] {
            let want = format!("rocm_dtr_{}", suf.replace("{s}", sfx));
            let got = plan_entries(&linear(&rows, k, n), m, &dev_of(b, sfx));
            assert!(
                got.contains(&want.as_str()),
                "k{b}{sfx} {k}x{n} m={m} got {got:?}"
            );
        }
        let mut g_ch = with_stage(linear(&rows, 512, 512), Stage::Act(Act::Relu), None);
        let r = g_ch.entries[0].outputs[0].node;
        let ty = g_ch.nodes[r.0 as usize].ty.clone();
        let sq = crate::rocm_test::row_stage(&mut g_ch, Stage::Mul, vec![r, r], ty.clone());
        let w2 = crate::rocm_test::add_weight(&mut g_ch, "w2", vec![512.into(), 512.into()]);
        g_ch.entries[0].outputs[0].node =
            tessera_testkit::graphs::push_node(&mut g_ch, Op::Matmul, vec![sq, w2], ty);
        let want = format!("rocm_dtr_pre_k4{sfx}_t8r");
        let got = plan_entries(&g_ch, 256, &dev_of(4, sfx));
        assert!(got.contains(&want.as_str()), "chain{sfx} got {got:?}");
    }
}

#[test]
fn rocm_mul1_trellis_parity() {
    let Some(mut env) = gpu_env(99) else {
        return;
    };
    for sfx in ["_mul1", "_pmcgx"] {
        for (b, dims, m) in [
            (4, [512, 512], 1),
            (4, [3712, 256], 1),
            (4, [3712, 256], 4),
            (4, [512, 512], 3),
            (4, [512, 512], 8),
            (4, [512, 512], 16),
            (4, [512, 512], 24),
            (4, [1024, 512], 64),
            (4, [256, 1280], 130),
            (4, [256, 2560], 512),
            (3, [512, 512], 1),
            (3, [512, 512], 4),
            (3, [256, 2560], 512),
            (2, [512, 512], 1),
            (2, [512, 512], 8),
            (2, [256, 2560], 512),
        ] {
            check_trellis_case((b, sfx, true, 1), dims, m, &mut env);
        }
    }
}

#[test]
fn rocm_f16_parity() {
    let dev = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(Pins::default().pin("w", F16_FORM));
    let rows = [Dim::bounded(Rows, 2048)];
    for (k, n, m, want) in [
        (1024, 3072, 1, "rocm_mm_f16_r16"),
        (96, 96, 4, "rocm_mm_f16_r16"),
        (192, 192, 32, "rocm_mm_f16_r32"),
        (96, 96, 64, "rocm_mm_f16_r64"),
        (384, 2048, 128, "rocm_mm_f16_r64x128"),
        (1024, 4096, 128, "rocm_mm_f16_r64x128_db"),
        (1024, 1024, 1024, "rocm_mm_f16_r128"),
    ] {
        let plan = lower(&linear(&rows, k, n), 0, &[(Rows, m)], &dev).unwrap();
        let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
            panic!("fixed source");
        };
        assert_eq!(
            (plan.steps[0].kernel.name(), entry, plan.steps.len()),
            ("rocm_mm_f16", want, 1)
        );
    }
    let Some(mut env) = gpu_env(77) else {
        return;
    };
    for (k, n, m, act) in [
        (1024, 256, 1, None),
        (1024, 1024, 4, Some(Act::Gelu)),
        (192, 192, 32, None),
        (96, 96, 64, None),
        (384, 384, 128, Some(Act::Silu)),
        (1024, 256, 128, None),
    ] {
        let g = match act {
            Some(Act::Gelu) => with_stage(
                with_bias_weight(linear(&rows, k, n), "b"),
                Stage::Act(Act::Gelu),
                None,
            ),
            Some(a) => with_stage(linear(&rows, k, n), Stage::Act(a), None),
            None => linear(&rows, k, n),
        };
        check_epi_gpu(
            &g,
            Pins::default().pin("w", F16_FORM),
            [m, k, n],
            false,
            0.99995,
            &mut env,
        );
    }
}

#[test]
fn rocm_bf16_io_parity() {
    let pins = Pins::default()
        .pin("w", BF16_FORM)
        .pin("b", BF16_FORM)
        .activations(BF16_FORM)
        .outputs(BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .on(rdna3_platform())
        .pinned(pins.clone());
    let rows = [Dim::bounded(Rows, 2048)];
    let mk = |k: u64, n: u64, mode: u8| {
        let base = with_bf16_x(linear(&rows, k, n));
        if mode == 0 {
            return base;
        }
        let b = with_bias_weight(base, "b");
        let mut ty = b.nodes[b.entries[0].outputs[0].node.0 as usize].ty.clone();
        ty.dtype = DType::Bf16;
        match mode {
            1 => with_stage(b, Stage::Act(Act::Gelu), None),
            _ => with_stage(b, Stage::Add, Some(ty)),
        }
    };
    let cases = [
        (128u64, 144u64, 137u64, 1u8),
        (128, 128, 384, 2),
        (1024, 256, 70, 0),
        (128, 64, 3, 2),
        (1024, 64, 16, 2),
        (256, 3, 12, 1),
    ];
    let mut env = gpu_env(91);
    for (k, n, m, mode) in cases {
        let g = mk(k, n, mode);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        let (ms, os) = (
            fixed_rocm(plan.steps[0].kernel.source()).1,
            fixed_rocm(plan.steps.last().unwrap().kernel.source()).1,
        );
        assert!(ms.contains("#define ROCM_MM_X_BF16 1") && os.contains("#define ROCM_MM_Y_BF16 1"));
        assert_eq!(os.contains("#define ROCM_MM_O_BF16 1"), mode == 2);
        if let Some(env) = env.as_mut() {
            check_epi_gpu(&g, pins.clone(), [m, k, n], mode == 2, 0.999, env);
        }
    }
}
