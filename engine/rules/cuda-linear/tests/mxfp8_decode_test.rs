//! CPU lowering and ABI verification for `cuda_mxfp8_decode` and `cuda_mxfp8_decode_narrow`.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins, Platform, Shape, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

fn gb10_platform() -> Platform {
    let mut plat = Platform::host(Limits {
        group_bytes: 48 * 1024,
        dynamic_group_bytes: 99 * 1024,
        ..Limits::assumed()
    });
    plat.backend = "cuda".into();
    plat.arch = "sm_121a".into();
    plat.name = "NVIDIA GB10".into();
    plat.units = 48;
    plat.bandwidth = 273e9;
    let row = plat.row.as_mut().unwrap();
    row.bf16_tile = Some([16, 8, 16]);
    row.mxfp8_tile = Some([16, 8, 32]);
    plat
}

fn mxfp8_dev(gb10: &Platform, bf16: bool) -> Device {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let form = if bf16 { BF16_FORM } else { F32_FORM };
    let pins = Pins::default()
        .pin("w", mx8)
        .activations(form)
        .outputs(form);
    Device::default().on(gb10.clone()).pinned(pins)
}

fn linear_graph(n: u64, k: u64, bf16_in: bool, relu2: bool) -> Graph {
    let dt = if bf16_in { DType::Bf16 } else { DType::F32 };
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty: TensorType::new(vec![rows, k.into()], dt),
        }],
    );
    let out = x.matmul(&w);
    if relu2 {
        let r = out.act(Act::Relu);
        let sq = r.mul(&r);
        m.finish([(Role::Logits, &sq)])
    } else {
        m.finish([(Role::Logits, &out)])
    }
}

fn step_entry(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

#[test]
fn mxfp8_decode_wins_gb10() {
    let gb10 = gb10_platform();

    // Wide decode (C=1..4): Q, O, L0, and head.
    let wide_cases = [
        (1u64, 2048u64, 8192u64, "cuda_mxfp8_dec_wide_m1", 512usize),
        (1, 8192, 2048, "cuda_mxfp8_dec_wide_m1", 2048),
        (1, 8192, 8192, "cuda_mxfp8_dec_wide_m1", 2048),
        (2, 2048, 8192, "cuda_mxfp8_dec_wide_m2", 512),
        (3, 2048, 8192, "cuda_mxfp8_dec_wide_m3", 512),
        (4, 2048, 8192, "cuda_mxfp8_dec_wide_m4", 512),
        (4, 8192, 2048, "cuda_mxfp8_dec_wide_m4", 2048),
        (4, 8192, 8192, "cuda_mxfp8_dec_wide_m4", 2048),
        (4, 65536, 8192, "cuda_mxfp8_dec_wide_m4", 16384),
    ];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16);
        for (rows, n, k, want_entry, want_across) in wide_cases {
            let g = linear_graph(n, k, bf16, false);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), "cuda_mxfp8_decode");
            assert_eq!(step_entry(step), want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: want_across,
                    down: 1,
                    threads: 128,
                })
            );
            let launches = step.kernel.launches(step);
            assert_eq!(launches.len(), 1);
            assert_eq!(launches[0].args.len(), 7);
        }
    }

    // Narrow decode (C=2..4, n<=512, k>=2048): K/V and small N.
    let narrow_cases = [
        (2u64, 256u64, 8192u64, "cuda_mxfp8_dec_nar8_m2", 256usize),
        (3, 256, 8192, "cuda_mxfp8_dec_nar8_m3", 256),
        (4, 256, 8192, "cuda_mxfp8_dec_nar8_m4", 256),
        (4, 256, 4096, "cuda_mxfp8_dec_nar8_m4", 256),
        (4, 256, 2048, "cuda_mxfp8_dec_nar4_m4", 128),
        (4, 128, 8192, "cuda_mxfp8_dec_nar8_m4", 256),
    ];
    for bf16 in [false, true] {
        let dev = mxfp8_dev(&gb10, bf16);
        for (rows, n, k, want_entry, want_threads) in narrow_cases {
            let g = linear_graph(n, k, bf16, false);
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).expect("lowers");
            assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
            let step = &plan.steps[0];
            assert_eq!(step.kernel.name(), "cuda_mxfp8_decode_narrow");
            assert_eq!(step_entry(step), want_entry);
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::Grid {
                    across: n as usize,
                    down: 1,
                    threads: want_threads,
                })
            );
        }
    }
}

#[test]
fn mxfp8_decode_keeps_rules() {
    let gb10 = gb10_platform();
    let dev = mxfp8_dev(&gb10, false);

    // m=1 narrow (64x8192) keeps cuda_gemv_mxfp8_narrow, and 256x8192 stays off cuda_mxfp8_decode.
    let g_thin = linear_graph(64, 8192, false, false);
    let p_thin = lower(&g_thin, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(p_thin.steps[0].kernel.name(), "cuda_gemv_mxfp8_narrow");
    let g_nar = linear_graph(256, 8192, false, false);
    let p_nar = lower(&g_nar, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert!(
        p_nar
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mxfp8_decode"))
    );

    // m=1 ReLU^2 (8192x8192) keeps fast_gemv_mxfp8_relu2.
    let g_r2 = linear_graph(8192, 8192, false, true);
    let p_r2 = lower(&g_r2, 0, &[(Rows, 1)], &dev).expect("lowers");
    assert_eq!(p_r2.steps[0].kernel.name(), "fast_gemv_mxfp8_relu2");

    // Prefill (m=256) never selects cuda_mxfp8_decode.
    let g_pre = linear_graph(2048, 8192, false, false);
    let p_pre = lower(&g_pre, 0, &[(Rows, 256)], &dev).expect("lowers");
    assert!(
        p_pre
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mxfp8_decode"))
    );

    // Explicit fast_gemv_mxfp8 knob yields back to fast_gemv_mxfp8.
    let mut dev_k1 = dev.clone();
    dev_k1.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    let g_q = linear_graph(2048, 8192, false, false);
    let p_k1 = lower(&g_q, 0, &[(Rows, 1)], &dev_k1).expect("lowers");
    assert_eq!(p_k1.steps[0].kernel.name(), "fast_gemv_mxfp8");

    // Explicit fast_mm_mxfp8 knob yields back from cuda_mxfp8_decode on m=4.
    let mut dev_k4 = dev;
    dev_k4.knobs.parse("fast_mm_mxfp8_sk:splits=4").unwrap();
    let p_k4 = lower(&g_q, 0, &[(Rows, 4)], &dev_k4).expect("lowers");
    assert!(
        p_k4.steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mxfp8_decode"))
    );
}

#[test]
fn decode_rejects_bf16_mid() {
    let gb10 = gb10_platform();
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let bf16_mid = Pins::default()
        .pin("w", mx8)
        .activations(BF16_FORM)
        .outputs(F32_FORM);
    let f32_mid = Pins::default()
        .pin("w", mx8)
        .activations(F32_FORM)
        .outputs(BF16_FORM);

    for (n, want_rule) in [
        (2048u64, "cuda_mxfp8_decode"),
        (256, "cuda_mxfp8_decode_narrow"),
    ] {
        // Pinned BF16 intermediates must stay unfused.
        let g_mid = linear_graph(n, 8192, true, true);
        let dev_mid = Device::default()
            .on(gb10.clone())
            .pinned(bf16_mid.clone())
            .favoring(want_rule);
        let p_mid = lower(&g_mid, 0, &[(Rows, 2)], &dev_mid).expect("lowers");
        assert!(
            p_mid.steps.len() > 1,
            "n={n} must keep BF16 intermediate unfused, got {:?}",
            p_mid
                .steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>()
        );

        // F32 intermediates with BF16 output fuse cleanly.
        let g_f32 = linear_graph(n, 8192, false, true);
        let dev_f32 = Device::default()
            .on(gb10.clone())
            .pinned(f32_mid.clone())
            .favoring(want_rule);
        let p_f32 = lower(&g_f32, 0, &[(Rows, 2)], &dev_f32).expect("lowers");
        assert_eq!(p_f32.steps.len(), 1, "n={n} F32 mid should fuse");
        assert_eq!(p_f32.steps[0].kernel.name(), want_rule);
    }
}

type Case = (usize, usize, usize, &'static str, &'static str);

fn cuda_run_case(bf16: bool, c: Case, w_t: &Tensor, x_raw: &[f32]) -> Option<Vec<f32>> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    let settings = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Backend::Cuda))?;
    let (rows, n, k, rule, entry) = c;
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(&settings)
        .pinned(Pins::default().pin("w", mx8).activations(act).outputs(act))
        .favoring(rule);
    let g = linear_graph(n as u64, k as u64, bf16, false);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).expect("lower");
    assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
    assert_eq!(step_entry(&plan.steps[0]), entry);
    let x_in = if bf16 {
        Tensor::from_bytes(vec![rows, k], DType::Bf16, &BF16_FORM.pack(x_raw))
    } else {
        Tensor::f32(vec![rows, k], act.roundtrip(x_raw))
    };
    let mut rt = open(plan, &settings).expect("open");
    rt.load(0, w_t.view()).expect("load w");
    Some(
        rt.run(&[x_in.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32"),
    )
}

#[test]
fn mxfp8_decode_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let cases: [Case; 10] = [
        (1, 1024, 2048, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m1"),
        (2, 1024, 1280, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m2"),
        (3, 1024, 2048, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m3"),
        (4, 1024, 2048, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m4"),
        (
            2,
            256,
            2304,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar4_m2",
        ),
        (
            3,
            256,
            2048,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar4_m3",
        ),
        (
            4,
            256,
            2048,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar4_m4",
        ),
        (
            2,
            256,
            4096,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar8_m2",
        ),
        (
            3,
            256,
            4096,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar8_m3",
        ),
        (
            4,
            256,
            4352,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar8_m4",
        ),
    ];
    for bf16 in [false, true] {
        let act = if bf16 { BF16_FORM } else { F32_FORM };
        for c in cases {
            let (rows, n, k, _, entry) = c;
            let mut rng = Noise(9000 + rows as u64 + n as u64 + k as u64);
            let w_raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
            let x_raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
            let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&w_raw));
            let x_ref = Tensor::f32(vec![rows, k], act.roundtrip(&x_raw));

            let ref_g = linear_graph(n as u64, k as u64, false, false);
            let expected = run(
                &ref_g,
                std::slice::from_ref(&w_t),
                0,
                std::slice::from_ref(&x_ref),
            )
            .expect("interp")
            .remove(0)
            .floats()
            .expect("f32")
            .to_vec();

            let Some(got) = cuda_run_case(bf16, c, &w_t, &x_raw) else {
                return;
            };
            assert!(
                got.iter().all(|v| v.is_finite()),
                "non-finite output for {entry} bf16={bf16}"
            );
            let cos = cosine_f32(&expected, &got);
            let diff = max_abs_diff(&expected, &got);
            let tol = if bf16 { 0.15 } else { 1e-3 };
            assert!(
                cos > 0.9999 && diff <= tol,
                "{entry} bf16={bf16}: cos={cos:.6} diff={diff:e}"
            );
        }
    }
}

#[test]
fn decode_knobs() {
    let gb10 = gb10_platform();
    let run = |m, n, k, fav: Option<&str>, kvs: &[&str]| {
        let mut d = mxfp8_dev(&gb10, true);
        if let Some(r) = fav {
            d = d.favoring(r);
        }
        for s in kvs {
            d.knobs.parse(&format!("cuda_mxfp8_decode:{s}")).unwrap();
        }
        lower(&linear_graph(n, k, true, false), 0, &[(Rows, m)], &d).unwrap()
    };
    let head = |p: &tessera_lower::Plan| match p.steps[0].kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda]
            .split("// High-occupancy")
            .next()
            .unwrap(),
        _ => panic!(),
    };
    let p0 = run(1, 2048, 8192, None, &[]);
    let p1 = run(1, 2048, 8192, None, &["evict=0", "wide_m1_min_blocks=12"]);
    assert!(!head(&p0).contains("MXD_EVICT") && !head(&p0).contains("MXD_WIDE_"));
    assert!(head(&p1).contains("#define MXD_EVICT 0"));
    assert!(head(&p1).contains("#define MXD_WIDE_M1_BLK 12"));
    assert_ne!(p0.steps[0].kernel.load_key(), p1.steps[0].kernel.load_key());
    let w8 = &["wide_warps=8", "wide_m1_min_blocks=12"];
    let pw8 = run(1, 2048, 8192, None, w8);
    assert!(head(&pw8).contains("#define MXD_WIDE_WARPS 8"));
    assert!(head(&pw8).contains("#define MXD_WIDE_M1_BLK 6"));
    assert_eq!(
        pw8.steps[0].kernel.shape(),
        Some(Shape::grid((256, 1), 256))
    );
    let c =
        |n, k, kvs, d| assert!(head(&run(2, n, k, None, kvs)).contains(&format!("#define {d}")));
    c(2048, 8192, &["wide_mn_min_blocks=7"], "MXD_WIDE_MN_BLK 7");
    let w8mn = &["wide_warps=8", "wide_mn_min_blocks=7"];
    c(2048, 8192, w8mn, "MXD_WIDE_MN_BLK 3");
    c(256, 2048, &["nar4_min_blocks=8"], "MXD_NAR4_BLK 8");
    c(256, 8192, &["nar8_min_blocks=4"], "MXD_NAR8_BLK 4");
    for (k, kv) in [(8192, "narrow_max_n=0"), (2048, "narrow_min_k=8192")] {
        let p = run(2, 256, k, Some("cuda_mxfp8_decode"), &[kv]);
        assert_eq!(p.steps[0].kernel.name(), "cuda_mxfp8_decode");
    }
    let g = linear_graph(2048, 8192, true, false);
    let rep = tessera_lower::explain(&g, 0, &[(Rows, 1)], &mxfp8_dev(&gb10, true)).unwrap();
    assert!(rep.knobs.iter().any(|k| k.kernel == "cuda_mxfp8_decode"));
}

#[test]
fn mxfp8_decode_scale_finite() {
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let w_val = 2.0f32.powi(-96);
    let x_val = 2.0f32.powi(125);
    let want = 2.0f32.powi(29);
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(mx8.roundtrip(&[w_val; 32])[0], w_val);
    let cases: [Case; 4] = [
        (1, 1024, 2048, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m1"),
        (2, 1024, 2048, "cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m2"),
        (
            2,
            256,
            2048,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar4_m2",
        ),
        (
            2,
            256,
            4096,
            "cuda_mxfp8_decode_narrow",
            "cuda_mxfp8_dec_nar8_m2",
        ),
    ];
    for bf16 in [false, true] {
        for c in cases {
            let (rows, n, k, _, entry) = c;
            let mut w_raw = vec![0.0f32; n * k];
            w_raw[0] = w_val;
            let mut x_raw = vec![0.0f32; rows * k];
            for r in 0..rows {
                x_raw[r * k] = x_val;
            }
            let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&w_raw));
            let Some(got) = cuda_run_case(bf16, c, &w_t, &x_raw) else {
                return;
            };
            for r in 0..rows {
                assert_eq!(
                    got[r * n],
                    want,
                    "{entry} bf16={bf16} row={r}: got={}",
                    got[r * n]
                );
            }
        }
    }
}
