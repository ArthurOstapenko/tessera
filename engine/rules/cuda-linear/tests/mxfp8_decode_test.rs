//! CPU lowering and ABI verification for `cuda_mxfp8_decode` and `cuda_mxfp8_decode_narrow`.

mod common;

use tessera_cuda_linear as _;

use tessera_device_linear as _;

use common::{act_in, assert_close, avoids, cuda_gb10, cuda_settings, cuda_sized, gpu_out, names};
use common::{rand_tensor, ref_out, step_entry, step_text, with_knobs};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Pins, Platform, Settings, Shape, lower};
use tessera_testkit::Noise;
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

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

#[test]
fn mxfp8_decode_wins_gb10() {
    let gb10 = cuda_gb10("sm_121a");
    let sm120 = cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true));

    // GB10 M=1 picks fast_gemv_mxfp8 while sm_120 keeps cuda_mxfp8_decode.
    for bf16 in [false, true] {
        let (dev_gb10, dev_120) = (mxfp8_dev(&gb10, bf16), mxfp8_dev(&sm120, bf16));
        for (n, k) in [(2048u64, 8192u64), (8192, 2048), (8192, 8192)] {
            let g = linear_graph(n, k, bf16, false);
            let p_gb10 = lower(&g, 0, &[(Rows, 1)], &dev_gb10).expect("lowers");
            assert_eq!(p_gb10.steps[0].kernel.name(), "fast_gemv_mxfp8");
            let p_120 = lower(&g, 0, &[(Rows, 1)], &dev_120).expect("lowers");
            assert_eq!(
                (p_120.steps[0].kernel.name(), step_entry(&p_120.steps[0])),
                ("cuda_mxfp8_decode", "cuda_mxfp8_dec_wide_m1")
            );
        }
    }

    // Wide decode (C=2..4) keeps cuda_mxfp8_decode on GB10.
    let wide_cases = [
        (2u64, 2048u64, 8192u64, "cuda_mxfp8_dec_wide_m2", 512usize),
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
            assert_eq!(
                (step.kernel.name(), step_entry(step)),
                ("cuda_mxfp8_decode", want_entry)
            );
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::grid((want_across, 1), 128))
            );
            let launches = step.kernel.launches(step);
            assert_eq!((launches.len(), launches[0].args.len()), (1, 7));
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
            assert_eq!(
                (step.kernel.name(), step_entry(step)),
                ("cuda_mxfp8_decode_narrow", want_entry)
            );
            assert_eq!(
                step.kernel.shape(),
                Some(Shape::grid((n as usize, 1), want_threads))
            );
        }
    }
}

#[test]
fn mxfp8_decode_keeps_rules() {
    let dev = mxfp8_dev(&cuda_gb10("sm_121a"), false);
    let run = |m, n, k, r2, d: &Device| {
        lower(&linear_graph(n, k, false, r2), 0, &[(Rows, m)], d).expect("lowers")
    };
    let name = |m, n, k, r2, d: &Device| run(m, n, k, r2, d).steps[0].kernel.name();
    let off = |m, n, d: &Device| assert!(avoids(&run(m, n, 8192, false, d), "cuda_mxfp8_decode"));
    assert_eq!(name(1, 64, 8192, false, &dev), "cuda_gemv_mxfp8_narrow");
    off(1, 256, &dev);
    assert_eq!(name(1, 8192, 8192, true, &dev), "fast_gemv_mxfp8_relu2");
    off(256, 2048, &dev);
    // Explicit fast_gemv_mxfp8 knob yields back on sm_120.
    let mut dev_k1 = mxfp8_dev(
        &cuda_sized("sm_120", "NVIDIA RTX 5090", 170, 1792e9, Some(true)),
        false,
    );
    dev_k1.knobs.parse("fast_gemv_mxfp8:warps=8").unwrap();
    assert_eq!(name(1, 2048, 8192, false, &dev_k1), "fast_gemv_mxfp8");
    // Explicit fast_mm_mxfp8 knob yields back on m=4.
    let mut dev_k4 = dev;
    dev_k4.knobs.parse("fast_mm_mxfp8_sk:splits=4").unwrap();
    off(4, 2048, &dev_k4);
}

#[test]
fn decode_rejects_bf16_mid() {
    let (gb10, mx8) = (cuda_gb10("sm_121a"), named("mxfp8").expect("mxfp8 form"));
    let pins = |a, o| Pins::default().pin("w", mx8).activations(a).outputs(o);
    let (bf16_mid, f32_mid) = (pins(BF16_FORM, F32_FORM), pins(F32_FORM, BF16_FORM));
    let plan = |n, bf, p: &Pins, rule| {
        let dev = Device::default()
            .on(gb10.clone())
            .pinned(p.clone())
            .favoring(rule);
        lower(&linear_graph(n, 8192, bf, true), 0, &[(Rows, 2)], &dev).expect("lowers")
    };
    for (n, want_rule) in [
        (2048u64, "cuda_mxfp8_decode"),
        (256, "cuda_mxfp8_decode_narrow"),
    ] {
        let p_mid = plan(n, true, &bf16_mid, want_rule);
        assert!(p_mid.steps.len() > 1, "n={n} got {:?}", names(&p_mid));
        let p_f32 = plan(n, false, &f32_mid, want_rule);
        assert_eq!(
            (p_f32.steps.len(), p_f32.steps[0].kernel.name()),
            (1, want_rule)
        );
    }
}

type Case = (usize, usize, usize, &'static str);

fn case_rule(entry: &str) -> &'static str {
    if entry.contains("_nar") {
        "cuda_mxfp8_decode_narrow"
    } else {
        "cuda_mxfp8_decode"
    }
}

fn cuda_run_case(settings: &Settings, bf16: bool, c: Case, w_t: &Tensor, x: &[f32]) -> Vec<f32> {
    let (rows, n, k, entry) = c;
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let act = if bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(settings)
        .pinned(Pins::default().pin("w", mx8).activations(act).outputs(act))
        .favoring(case_rule(entry));
    let g = linear_graph(n as u64, k as u64, bf16, false);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).expect("lower");
    assert_eq!(plan.steps.len(), 1, "bf16={bf16} {rows}x{n}x{k}");
    assert_eq!(step_entry(&plan.steps[0]), entry);
    gpu_out(plan, settings, &[w_t], &[act_in(vec![rows, k], x, bf16)])
}

#[test]
fn mxfp8_decode_cuda_parity() {
    let Some(settings) = cuda_settings() else {
        return;
    };
    let mx8 = named("mxfp8").expect("mxfp8 form");
    let cases: [Case; 10] = [
        (1, 1024, 2048, "cuda_mxfp8_dec_wide_m1"),
        (2, 1024, 1280, "cuda_mxfp8_dec_wide_m2"),
        (3, 1024, 2048, "cuda_mxfp8_dec_wide_m3"),
        (4, 1024, 2048, "cuda_mxfp8_dec_wide_m4"),
        (2, 256, 2304, "cuda_mxfp8_dec_nar4_m2"),
        (3, 256, 2048, "cuda_mxfp8_dec_nar4_m3"),
        (4, 256, 2048, "cuda_mxfp8_dec_nar4_m4"),
        (2, 256, 4096, "cuda_mxfp8_dec_nar8_m2"),
        (3, 256, 4096, "cuda_mxfp8_dec_nar8_m3"),
        (4, 256, 4352, "cuda_mxfp8_dec_nar8_m4"),
    ];
    for bf16 in [false, true] {
        let act = if bf16 { BF16_FORM } else { F32_FORM };
        for c in cases {
            let (rows, n, k, entry) = c;
            let mut rng = Noise(9000 + rows as u64 + n as u64 + k as u64);
            let w_t = rand_tensor(&mut rng, vec![n, k], 0.25, mx8);
            let x_raw: Vec<f32> = (0..rows * k).map(|_| rng.draw() * 0.5).collect();
            let x_ref = Tensor::f32(vec![rows, k], act.roundtrip(&x_raw));
            let ref_g = linear_graph(n as u64, k as u64, false, false);
            let expected = ref_out(&ref_g, std::slice::from_ref(&w_t), &[x_ref]);
            let got = cuda_run_case(&settings, bf16, c, &w_t, &x_raw);
            let tol = if bf16 { 0.15 } else { 1e-3 };
            assert_close(
                &expected,
                &got,
                0.9999,
                tol,
                &format!("{entry} bf16={bf16}"),
            );
        }
    }
}

#[test]
fn decode_knobs() {
    let gb10 = cuda_gb10("sm_121a");
    let run = |m, n, k, fav: Option<&str>, kvs: &[&str]| {
        let mut d = mxfp8_dev(&gb10, true);
        if let Some(r) = fav {
            d = d.favoring(r);
        }
        let d = with_knobs(d, "cuda_mxfp8_decode", kvs);
        lower(&linear_graph(n, k, true, false), 0, &[(Rows, m)], &d).unwrap()
    };
    let head = |p: &tessera_lower::Plan| {
        step_text(&p.steps[0])
            .split("// High-occupancy")
            .next()
            .unwrap()
    };
    let fav = Some("cuda_mxfp8_decode");
    let p0 = run(1, 2048, 8192, fav, &[]);
    let p1 = run(1, 2048, 8192, fav, &["evict=0", "wide_m1_min_blocks=12"]);
    assert!(!head(&p0).contains("MXD_EVICT") && !head(&p0).contains("MXD_WIDE_"));
    assert!(head(&p1).contains("#define MXD_EVICT 0"));
    assert!(head(&p1).contains("#define MXD_WIDE_M1_BLK 12"));
    assert_ne!(p0.steps[0].kernel.load_key(), p1.steps[0].kernel.load_key());
    let w8 = &["wide_warps=8", "wide_m1_min_blocks=12"];
    let pw8 = run(1, 2048, 8192, fav, w8);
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
    let (w_val, x_val, want) = (2.0f32.powi(-96), 2.0f32.powi(125), 2.0f32.powi(29));
    // Tiny weight times huge activation stays finite when pre-scaled.
    assert_eq!(mx8.roundtrip(&[w_val; 32])[0], w_val);
    let Some(settings) = cuda_settings() else {
        return;
    };
    for bf16 in [false, true] {
        for c in [
            (1, 1024, 2048, "cuda_mxfp8_dec_wide_m1"),
            (2, 1024, 2048, "cuda_mxfp8_dec_wide_m2"),
            (2, 256, 2048, "cuda_mxfp8_dec_nar4_m2"),
            (2, 256, 4096, "cuda_mxfp8_dec_nar8_m2"),
        ] {
            let (rows, n, k, entry) = c;
            let (mut w_raw, mut x_raw) = (vec![0.0f32; n * k], vec![0.0f32; rows * k]);
            w_raw[0] = w_val;
            (0..rows).for_each(|r| x_raw[r * k] = x_val);
            let w_t = Tensor::f32(vec![n, k], mx8.roundtrip(&w_raw));
            let got = cuda_run_case(&settings, bf16, c, &w_t, &x_raw);
            (0..rows).for_each(|r| assert_eq!(got[r * n], want, "{entry} bf16={bf16} row={r}"));
        }
    }
}
