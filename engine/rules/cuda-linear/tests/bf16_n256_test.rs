//! Lowering, guard, and CUDA parity tests for `cuda_mm_bf16_n256`.

use tessera_cuda_linear as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Composite, DType, Dim, DimExpr, Graph, NodeId, Op, PathSeg, Region, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Compute, Device, Limits, Pins, Platform, Recipe, Scoped, Settings, Shape, Site, Source,
    explain, lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

#[derive(Clone, Copy)]
enum EpiMode {
    Plain,
    Sigmoid,
    Add,
    SigMul,
}

fn cuda_plat(arch: &str, name: &str, dyn_smem: usize) -> Platform {
    let mut p = Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: name.into(),
        units: 48,
        bandwidth: 273e9,
        integrated: arch.starts_with("sm_121"),
        memory: 128 << 30,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            dynamic_group_bytes: dyn_smem,
            ..Limits::assumed()
        })
    };
    if let Some(row) = p.row.as_mut() {
        row.bf16_tile = Some([16, 8, 16]);
    }
    p
}

fn gb10() -> Platform {
    cuda_plat("sm_121", "NVIDIA GB10", 99 * 1024)
}

fn bf_graph(n: u64, k: u64, epi: EpiMode, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 8192)]);
    let rows: DimExpr = Rows.into();
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    match epi {
        EpiMode::Plain | EpiMode::Sigmoid => {
            let [x] = m.entry(
                EntryKind::Forward,
                [Port {
                    role: Role::Logits,
                    ty: TensorType::new(vec![rows, k.into()], dt),
                }],
            );
            let mm = x.matmul(&w);
            let y = if matches!(epi, EpiMode::Sigmoid) {
                mm.act(Act::Sigmoid)
            } else {
                mm
            };
            m.finish([(Role::Logits, &y)])
        }
        EpiMode::Add | EpiMode::SigMul => {
            let [x, other] = m.entry(
                EntryKind::Forward,
                [
                    Port {
                        role: Role::Logits,
                        ty: TensorType::new(vec![rows.clone(), k.into()], dt),
                    },
                    Port {
                        role: Role::Logits,
                        ty: TensorType::new(vec![rows, n.into()], dt),
                    },
                ],
            );
            let mm = x.matmul(&w);
            let y = if matches!(epi, EpiMode::Add) {
                mm.add(&other)
            } else {
                mm.act(Act::Sigmoid).mul(&other)
            };
            m.finish([(Role::Logits, &y)])
        }
    }
}

fn pins_bf(act: &'static dyn Stored, out: &'static dyn Stored) -> Pins {
    Pins::default()
        .pin("w", BF16_FORM)
        .activations(act)
        .outputs(out)
}

fn step_entry(step: &tessera_lower::Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

fn check_selection() {
    let settings = Settings::default();
    let plat = gb10();
    let sk_cases = [
        (2048u64, 256u64, 8192u64, 3usize),
        (1536, 256, 8192, 4),
        (512, 256, 8192, 12),
    ];
    let configs = [
        (F32_FORM, DType::F32, Compute::Bf16, true),
        (BF16_FORM, DType::Bf16, Compute::Bf16, false),
        (BF16_FORM, DType::Bf16, Compute::Exact, false),
    ];
    for (act, dt, compute, allow_epi) in configs {
        let dev = Device::guess(&settings)
            .on(plat.clone())
            .pinned(pins_bf(act, act))
            .with_compute(compute);
        let epis: &[EpiMode] = if allow_epi {
            &[EpiMode::Plain, EpiMode::Sigmoid, EpiMode::Add]
        } else {
            &[EpiMode::Plain]
        };
        for &(m, n, k, want_ks) in &sk_cases {
            for &epi in epis {
                let g = bf_graph(n, k, epi, dt);
                let plan = lower(&g, 0, &[(Rows, m)], &dev).expect("lower sk");
                let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert_eq!(
                    names,
                    vec!["cuda_mm_bf16_n256_sk", "cuda_mm_bf16_n256_reduce"],
                    "m={m} n={n} k={k} act={} compute={compute:?}: {}",
                    act.name(),
                    explain(&g, 0, &[(Rows, m)], &dev).unwrap().format(10)
                );
                assert_eq!(
                    plan.steps[0].kernel.shape(),
                    Some(Shape::Grid {
                        across: want_ks,
                        down: (m as usize).div_ceil(128),
                        threads: 512,
                    })
                );
            }
        }
        let g_big = bf_graph(
            256,
            8192,
            if allow_epi {
                EpiMode::Sigmoid
            } else {
                EpiMode::Plain
            },
            dt,
        );
        let plan_big = lower(&g_big, 0, &[(Rows, 6144)], &dev).expect("lower direct");
        let names_big: Vec<_> = plan_big.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(
            names_big,
            vec!["cuda_mm_bf16_n256"],
            "m=6144 act={} compute={compute:?}: {}",
            act.name(),
            explain(&g_big, 0, &[(Rows, 6144)], &dev)
                .unwrap()
                .format(10)
        );
    }
}

fn check_guards() {
    let settings = Settings::default();
    let sm90 = cuda_plat("sm_90", "NVIDIA H100", 227 * 1024);
    let dev_sm90 = Device::guess(&settings)
        .on(sm90)
        .pinned(pins_bf(BF16_FORM, BF16_FORM))
        .with_compute(Compute::Bf16);
    let plan_sm90 = lower(
        &bf_graph(256, 8192, EpiMode::Plain, DType::Bf16),
        0,
        &[(Rows, 2048)],
        &dev_sm90,
    )
    .expect("sm_90 lowers");
    assert_eq!(
        plan_sm90
            .steps
            .iter()
            .map(|s| s.kernel.name())
            .collect::<Vec<_>>(),
        vec!["cuda_mm_bf16_n256_sk", "cuda_mm_bf16_n256_reduce"]
    );

    let small_smem = cuda_plat("sm_121", "NVIDIA GB10", 48 * 1024);
    let mut no_bf16 = cuda_plat("sm_75", "NVIDIA T4", 99 * 1024);
    if let Some(row) = no_bf16.row.as_mut() {
        row.bf16_tile = None;
    }
    for unsupported in [small_smem, no_bf16] {
        let dev_bad = Device::guess(&settings)
            .on(unsupported)
            .pinned(pins_bf(BF16_FORM, BF16_FORM))
            .with_compute(Compute::Bf16)
            .favoring("cuda_mm_bf16_n256");
        let plan_bad = lower(
            &bf_graph(256, 8192, EpiMode::Plain, DType::Bf16),
            0,
            &[(Rows, 2048)],
            &dev_bad,
        )
        .expect("unsupported device lowers via fallback");
        assert!(
            plan_bad
                .steps
                .iter()
                .all(|s| !s.kernel.name().starts_with("cuda_mm_bf16_n256"))
        );
    }

    // Compute::Exact rejects F32 activation (device-wide and scoped).
    let plat = gb10();
    let dev_exact_f32 = Device::guess(&settings)
        .on(plat.clone())
        .pinned(pins_bf(F32_FORM, F32_FORM))
        .with_compute(Compute::Exact)
        .favoring("cuda_mm_bf16_n256");
    let mut g_f32 = bf_graph(256, 8192, EpiMode::Plain, DType::F32);
    let p_exact = lower(&g_f32, 0, &[(Rows, 2048)], &dev_exact_f32).expect("exact f32 lowers");
    assert!(
        p_exact
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mm_bf16_n256"))
    );

    let mm_idx = g_f32
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("matmul");
    g_f32.regions.push(Region {
        kind: Composite::Layer,
        start: NodeId(mm_idx as u32),
        end: NodeId(mm_idx as u32 + 1),
        inputs: g_f32.nodes[mm_idx].args.clone(),
        outputs: vec![NodeId(mm_idx as u32)],
    });
    let scoped = Recipe {
        pins: pins_bf(F32_FORM, F32_FORM),
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let dev_scoped = Device::guess(&settings)
        .on(plat.clone())
        .with(&scoped)
        .favoring("cuda_mm_bf16_n256");
    let p_scoped = lower(&g_f32, 0, &[(Rows, 2048)], &dev_scoped).expect("scoped exact lowers");
    assert!(
        p_scoped
            .steps
            .iter()
            .all(|s| !s.kernel.name().starts_with("cuda_mm_bf16_n256"))
    );

    // Pinned BF16 intermediates must decline epilogue fusion.
    let dev_bf_mid = Device::guess(&settings)
        .on(plat.clone())
        .pinned(pins_bf(BF16_FORM, F32_FORM))
        .with_compute(Compute::Bf16)
        .favoring("cuda_mm_bf16_n256");
    let p_add = lower(
        &bf_graph(256, 8192, EpiMode::Add, DType::Bf16),
        0,
        &[(Rows, 2048)],
        &dev_bf_mid,
    )
    .expect("bf16 mid add lowers");
    assert!(p_add.steps.len() > 2, "must not fuse bf16 mid");

    let dev_sig_mid = Device::guess(&settings)
        .on(plat)
        .pinned(pins_bf(BF16_FORM, F32_FORM).site(Site::Matmul, F32_FORM))
        .with_compute(Compute::Bf16)
        .favoring("cuda_mm_bf16_n256");
    let p_sig_mul = lower(
        &bf_graph(256, 8192, EpiMode::SigMul, DType::F32),
        0,
        &[(Rows, 2048)],
        &dev_sig_mid,
    )
    .expect("bf16 mid sig mul lowers");
    assert!(p_sig_mul.steps.len() > 2, "must not fuse bf16 sigmoid");
}

type ParitySpec = (usize, usize, usize, EpiMode, bool, &'static [&'static str]);

fn run_parity_case(settings: &Settings, spec: ParitySpec) {
    let (m, n, k, epi, x_bf16, want_entries) = spec;
    let dt = if x_bf16 { DType::Bf16 } else { DType::F32 };
    let compute = if x_bf16 {
        Compute::Exact
    } else {
        Compute::Bf16
    };
    let x_form = if x_bf16 { BF16_FORM } else { F32_FORM };
    let dev = Device::guess(settings)
        .pinned(pins_bf(x_form, F32_FORM))
        .with_compute(compute)
        .favoring("cuda_mm_bf16_n256");
    let g = bf_graph(n as u64, k as u64, epi, dt);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &dev).expect("lower parity");
    let got_entries: Vec<_> = plan.steps.iter().map(step_entry).collect();
    assert_eq!(got_entries, want_entries, "m={m} n={n} k={k}");

    let mut rng = Noise(7100 + m as u64 + n as u64 + k as u64);
    let w_raw: Vec<f32> = (0..n * k).map(|_| rng.draw() * 0.25).collect();
    let x_raw: Vec<f32> = (0..m * k).map(|_| rng.draw() * 0.5).collect();
    let w_t = Tensor::f32(vec![n, k], BF16_FORM.roundtrip(&w_raw));
    let x_ref = Tensor::f32(vec![m, k], BF16_FORM.roundtrip(&x_raw));
    let x_in = if x_bf16 {
        Tensor::from_bytes(vec![m, k], DType::Bf16, &BF16_FORM.pack(&x_raw))
    } else {
        Tensor::f32(vec![m, k], x_raw)
    };

    let ref_g = bf_graph(n as u64, k as u64, epi, DType::F32);
    let mut rt = open(plan, settings).expect("open");
    rt.load(0, w_t.view()).expect("load w");
    let (expected, got) = if matches!(epi, EpiMode::Add) {
        let r_raw: Vec<f32> = (0..m * n).map(|_| rng.draw() * 0.5).collect();
        let r_t = Tensor::f32(vec![m, n], r_raw);
        let exp = run(&ref_g, &[w_t], 0, &[x_ref, r_t.clone()])
            .expect("interp")
            .remove(0)
            .floats()
            .expect("f32")
            .to_vec();
        let out = rt
            .run(&[x_in.view(), r_t.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32");
        (exp, out)
    } else {
        let exp = run(&ref_g, &[w_t], 0, &[x_ref])
            .expect("interp")
            .remove(0)
            .floats()
            .expect("f32")
            .to_vec();
        let out = rt
            .run(&[x_in.view()])
            .expect("run")
            .remove(0)
            .view()
            .to_f32()
            .expect("to_f32");
        (exp, out)
    };

    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    let cos = cosine_f32(&expected, &got);
    let diff = max_abs_diff(&expected, &got);
    assert!(
        cos > 0.9999 && diff < 1e-2,
        "{want_entries:?} m={m} n={n} k={k} bf16={x_bf16}: cos={cos:.6} diff={diff:e}"
    );
}

#[test]
fn bf16_n256_lowering() {
    check_selection();
    check_guards();
    let mut rtx3090 = cuda_plat("sm_86", "NVIDIA GeForce RTX 3090", 99 * 1024);
    (rtx3090.units, rtx3090.bandwidth) = (82, 936e9);
    let dev = Device::guess(&Settings::default())
        .on(rtx3090)
        .pinned(pins_bf(F32_FORM, F32_FORM))
        .with_compute(Compute::Bf16);
    let plan = lower(
        &bf_graph(256, 8192, EpiMode::Plain, DType::F32),
        0,
        &[(Rows, 2048)],
        &dev,
    )
    .expect("lower 3090 sk");
    assert_eq!(step_entry(&plan.steps[0]), "cuda_bf16_n256_sk");
    assert_eq!(
        plan.steps[0].kernel.shape().expect("grid"),
        Shape::grid((5, 16), 512)
    );
}

#[test]
fn bf16_knobs() {
    let run = |m, n, k, kvs: &[&str]| {
        let mut d = Device::default()
            .on(gb10())
            .pinned(pins_bf(F32_FORM, F32_FORM))
            .with_compute(Compute::Bf16)
            .favoring("cuda_mm_bf16_n256");
        for s in kvs {
            d.knobs.parse(&format!("cuda_mm_bf16_n256:{s}")).unwrap();
        }
        let g = bf_graph(n, k, EpiMode::Plain, DType::F32);
        lower(&g, 0, &[(Rows, m)], &d).unwrap()
    };
    let l0 = |s: &tessera_lower::Step| match s.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda].lines().next().unwrap_or(""),
        _ => panic!(),
    };
    let p0 = run(260, 256, 512, &[]);
    let p1 = run(260, 256, 512, &["evict=0", "red_min_blocks=6"]);
    assert!(p0.steps.len() == 2 && p0.steps.iter().all(|s| !l0(s).contains("CBF_")));
    let defs = (l0(&p1.steps[0]), l0(&p1.steps[1]));
    assert_eq!(defs, ("#define CBF_EVICT 0", "#define CBF_RED_MIN_BLK 6"));
    let diff = |(a, b): (&tessera_lower::Step, &tessera_lower::Step)| {
        a.kernel.load_key() != b.kernel.load_key()
    };
    assert!(p0.steps.iter().zip(&p1.steps).all(diff));
    assert_eq!(run(260, 256, 512, &["target_groups=1"]).steps.len(), 1);
    let has = |m, n, kvs| {
        run(m, n, 96, kvs)
            .steps
            .iter()
            .any(|s| s.kernel.name() == "cuda_mm_bf16_n256")
    };
    assert!(!has(64, 256, &[]) && has(64, 256, &["min_rows=64"]));
    assert!(has(260, 128, &["min_n=128"]) && !has(260, 256, &["max_n_tile=192"]));
}

#[test]
fn bf16_n256_cuda_parity() {
    if picked() != Some(Backend::Cuda) {
        return;
    }
    let Some(settings) = runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)) else {
        return;
    };
    let probe = lower(
        &bf_graph(32, 32, EpiMode::Plain, DType::F32),
        0,
        &[(Rows, 1)],
        &Device::guess(&settings),
    )
    .expect("lower cuda probe");
    let platform = open(probe, &settings).expect("open cuda probe").platform();
    let supports_n256 =
        platform.bf16_tile().is_some() && platform.limits.dynamic_group_bytes >= 73_728;
    if !supports_n256 {
        let dev = Device::guess(&settings)
            .pinned(pins_bf(F32_FORM, F32_FORM))
            .with_compute(Compute::Bf16)
            .favoring("cuda_mm_bf16_n256");
        let plan = lower(
            &bf_graph(256, 96, EpiMode::Plain, DType::F32),
            0,
            &[(Rows, 260)],
            &dev,
        )
        .expect("fallback lowers on unsupported CUDA GPU");
        assert!(
            plan.steps
                .iter()
                .all(|s| !step_entry(s).starts_with("cuda_bf16_n256")),
            "unsupported CUDA GPU must not pick bf16_n256: {:?}",
            plan.steps.iter().map(step_entry).collect::<Vec<_>>()
        );
        return;
    }
    let direct: &[&[&str]] = &[
        &["cuda_bf16_n256_plain"],
        &["cuda_bf16_n256_plain"],
        &["cuda_bf16_n256_sig"],
        &["cuda_bf16_n256_epi"],
    ];
    let split: &[&[&str]] = &[
        &["cuda_bf16_n256_sk", "cuda_bf16_red_plain"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_plain"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_sig"],
        &["cuda_bf16_n256_sk", "cuda_bf16_red_epi"],
    ];
    let variants = [
        (256, EpiMode::Plain, false),
        (192, EpiMode::Plain, true),
        (256, EpiMode::Sigmoid, false),
        (192, EpiMode::Add, false),
    ];
    for &(k, entries) in &[(96usize, direct), (512, split)] {
        for (&(n, epi, x_bf16), &want) in variants.iter().zip(entries) {
            run_parity_case(&settings, (260, n, k, epi, x_bf16, want));
        }
    }
}
