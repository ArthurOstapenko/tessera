//! Where the Metal bf16 matmul takes dense prefill.

use tessera_kernels as _;
use tessera_linear as _;
use tessera_metal_linear as _;

use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{Act, Composite};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{
    Compute, Device, Limits, Pins, Plan, Platform, Recipe, Scoped, Shape, Source, lower,
};
use tessera_run::open;
use tessera_run::testing::{host, runs};
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Weights};

const RULE: &str = "tiled_metal";

/// Dense prefill products as rows, outputs and inputs.
const PREFILL: [(u64, u64, u64); 4] = [
    (2048, 3072, 2304),
    (1472, 3072, 2304),
    (2048, 2304, 3072),
    (2048, 1024, 2304),
];

#[derive(Weights)]
struct Layer {
    #[shape(Hidden, Ffn)]
    w: Linear,
}

/// `k` inputs to `n` outputs, over prefill rows.
fn dense(k: u64, n: u64) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    m.finish([(Role::Logits, &x.matmul(&w.w))])
}

/// `k` inputs to `n` outputs with a fused post-op (`1..=4`).
fn dense_post(k: u64, n: u64, post: u32) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let o_ty = TensorType::new([Rows, Ffn], DType::F32);
    let out = if post >= 3 {
        let [x, other] = m.entry(
            EntryKind::Forward,
            [
                Port {
                    role: Role::Logits,
                    ty: x_ty,
                },
                Port {
                    role: Role::Logits,
                    ty: o_ty,
                },
            ],
        );
        let act = if post == 4 { Act::Tanh } else { Act::Sigmoid };
        x.matmul(&w.w).act(act).mul(&other)
    } else {
        let [x] = m.entry(
            EntryKind::Forward,
            [Port {
                role: Role::Logits,
                ty: x_ty,
            }],
        );
        let act = if post == 1 { Act::Tanh } else { Act::Sigmoid };
        x.matmul(&w.w).act(act)
    };
    m.finish([(Role::Logits, &out)])
}

/// `sigmoid(other) * matmul(x, w)` with activation on `other`.
fn reversed_gate(k: u64, n: u64) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let o_ty = TensorType::new([Rows, Ffn], DType::F32);
    let [x, other] = m.entry(
        EntryKind::Forward,
        [
            Port {
                role: Role::Logits,
                ty: x_ty,
            },
            Port {
                role: Role::Logits,
                ty: o_ty,
            },
        ],
    );
    let out = other.act(Act::Sigmoid).mul(&x.matmul(&w.w));
    m.finish([(Role::Logits, &out)])
}

/// Matmul inside `layer.0` followed by sigmoid in `tail`.
fn scoped_sigmoid(k: u64, n: u64) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let ty = TensorType::new([Rows, Hidden], DType::F32);
    let [x] = m.entry(
        EntryKind::Forward,
        [Port {
            role: Role::Logits,
            ty,
        }],
    );
    let [mm] = m.composite(Composite::Layer, || [x.matmul(&w.w)]);
    m.finish([(Role::Logits, &mm.act(Act::Sigmoid))])
}

fn platform(backend: &str, arch: &str, name: &str) -> Platform {
    Platform {
        backend: backend.into(),
        arch: arch.into(),
        name: name.into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    }
}

fn device(on: Platform) -> Device {
    Device::guess(&host())
        .on(on)
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Bf16)
}

fn plan(on: Platform, (m, n, k): (u64, u64, u64)) -> Plan {
    lower(&dense(k, n), 0, &[(Rows, m)], &device(on)).unwrap()
}

fn m4_pro() -> Platform {
    let mut p = platform("metal", "apple9", "Apple M4 Pro");
    p.limits.msl_bfloat = true;
    p
}

fn rules(plan: &Plan) -> Vec<&str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

fn entries(plan: &Plan) -> Vec<&'static str> {
    plan.steps
        .iter()
        .filter_map(|s| match s.kernel.source() {
            Source::Fixed { entry, .. } => Some(entry),
            Source::Made(_) => None,
        })
        .collect()
}

#[test]
fn prefill_wins_unfavored() {
    for shape in PREFILL {
        let plan = plan(m4_pro(), shape);
        assert_eq!(rules(&plan), [RULE], "{shape:?}");
        assert_eq!(plan.steps[0].kernel.name(), "tiled_metal_bf16");
    }
}

#[test]
fn post_ops_win_unfavored() {
    let dev = device(m4_pro());
    for post in 1..=4 {
        let p = lower(&dense_post(2304, 1024, post), 0, &[(Rows, 2048)], &dev).unwrap();
        assert_eq!(rules(&p), [RULE], "post={post}");
        let want = if post >= 3 {
            "tiled_metal_bf16_64x64_gate"
        } else {
            "tiled_metal_bf16_64x64"
        };
        assert_eq!(entries(&p), [want], "post={post}");
    }
    let rev = lower(
        &reversed_gate(64, 64),
        0,
        &[(Rows, 64)],
        &dev.favoring(RULE),
    )
    .unwrap();
    assert!(
        !entries(&rev).iter().any(|e| e.ends_with("_gate")),
        "sigmoid(other) * mm must not fuse as mm-gated: {:?}",
        entries(&rev)
    );
}

#[test]
fn launch_covers_tiles() {
    let plan = plan(m4_pro(), (1472, 1000, 2304));
    let step = &plan.steps[0];
    assert_eq!(step.rule, RULE);
    assert_eq!(entries(&plan), ["tiled_metal_bf16_64x64"]);
    let launch = step.kernel.launches(step).remove(0);
    let counts: Vec<_> = launch.args[3..].iter().map(|a| a.u32()).collect();
    assert_eq!(counts, [Some(1472), Some(1000), Some(2304), Some(0)]);
    let Shape::Grid {
        across,
        down,
        threads,
    } = launch.shape
    else {
        panic!("a grid launch");
    };
    assert_eq!((across, down, threads), (23 * 16, 1, 128));
    assert_eq!(step.kernel.needs().group_bytes, 10_240);
}

#[test]
fn tile_variants() {
    let cases = [
        (
            (64, 32, 64),
            0u32,
            "tiled_metal_bf16_32x32",
            32 * (4 * 32 + 2 * 32),
        ),
        (
            (512, 96, 64),
            0,
            "tiled_metal_bf16_64x32",
            32 * (4 * 64 + 2 * 32),
        ),
        ((64, 128, 64), 0, "tiled_metal_bf16", 32 * (4 * 32 + 2 * 64)),
        (
            (1024, 1024, 64),
            0,
            "tiled_metal_bf16_64x64",
            32 * (4 * 64 + 2 * 64),
        ),
        (
            (64, 32, 64),
            3,
            "tiled_metal_bf16_32x32_gate",
            32 * (4 * 32 + 2 * 32),
        ),
        (
            (512, 96, 64),
            4,
            "tiled_metal_bf16_64x32_gate",
            32 * (4 * 64 + 2 * 32),
        ),
        (
            (64, 128, 64),
            4,
            "tiled_metal_bf16_gate",
            32 * (4 * 32 + 2 * 64),
        ),
        (
            (1024, 1024, 64),
            3,
            "tiled_metal_bf16_64x64_gate",
            32 * (4 * 64 + 2 * 64),
        ),
    ];
    let dev = device(m4_pro()).favoring(RULE);
    for ((m, n, k), post, want, want_bytes) in cases {
        let g = if post == 0 {
            dense(k, n)
        } else {
            dense_post(k, n, post)
        };
        let p = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        assert_eq!(rules(&p), [RULE], "{m}x{n}x{k} post={post}");
        assert_eq!(entries(&p), [want], "{m}x{n}x{k} post={post}");
        let load = p.steps[0].kernel.load(0).unwrap();
        assert_eq!(load.trip.width, 16.0, "{want}");
        assert_eq!(
            (load.trip.loads * load.trip.width) as usize * load.group,
            want_bytes,
            "{want}"
        );
        if post >= 3 {
            assert_eq!(
                load.reads.last().copied(),
                Some((4 * m * n) as f64),
                "{want}: other read bytes"
            );
        }
    }
}

#[test]
fn exact_skips_bf16() {
    let exact = Device::guess(&host())
        .on(m4_pro())
        .pinned(Pins::all(BF16_FORM))
        .with_compute(Compute::Exact)
        .favoring(RULE);
    let plain = lower(&dense(64, 64), 0, &[(Rows, 64)], &exact).unwrap();
    assert!(!rules(&plain).contains(&RULE), "all-exact matmul");

    let recipe = Recipe {
        pins: Pins::all(BF16_FORM),
        compute: Compute::Bf16,
        favor: Some(RULE.into()),
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    };
    let scoped = Device::guess(&host()).on(m4_pro()).with(&recipe);
    let p = lower(&scoped_sigmoid(64, 64), 0, &[(Rows, 64)], &scoped).unwrap();
    assert!(
        !rules(&p).contains(&RULE),
        "layer.0 Exact matmul with tail Bf16 sigmoid must skip bf16: {:?}",
        rules(&p)
    );
}

#[test]
fn other_backends_skip() {
    for (backend, arch) in [("cuda", "sm_121"), ("rocm", "gfx1151")] {
        let plan = plan(platform(backend, arch, arch), PREFILL[0]);
        assert!(!rules(&plan).contains(&RULE), "{backend}");
    }
    let mut old_msl = m4_pro();
    old_msl.limits.msl_bfloat = false;
    let fallback = plan(old_msl, PREFILL[0]);
    assert!(!rules(&fallback).contains(&RULE), "needs MSL 3.1 bfloat");
}

#[test]
fn few_rows_skip() {
    for rows in [1, 8, 31] {
        let plan = plan(m4_pro(), (rows, 3072, 2304));
        assert!(!rules(&plan).contains(&RULE), "{rows} rows");
    }
    let odd = plan(m4_pro(), (2048, 3072, 2300));
    assert!(!rules(&odd).contains(&RULE));
    let least = plan(m4_pro(), (32, 3072, 2304));
    let mut favored = device(m4_pro()).favoring(RULE);
    favored = favored.requiring_favored(true);
    let forced = lower(&dense(2304, 3072), 0, &[(Rows, 32)], &favored);
    assert!(forced.is_ok(), "32 rows match: {:?}", rules(&least));
}

fn fill(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

fn check_metal_cases(seed: u64, form: &'static dyn Stored, cases: &[(u64, u64, u64, u32, &str)]) {
    let Some(settings) = runs().into_iter().find(|s| s.gpu().is_some()) else {
        return;
    };
    let mut draws = Noise(seed);
    for &(m, n, k, post, want_entry) in cases {
        let g = if post == 0 {
            dense(k, n)
        } else {
            dense_post(k, n, post)
        };
        let w = fill(vec![n as usize, k as usize], &mut draws);
        let w_data = if form.name() == BF16_FORM.name() {
            BF16_FORM.roundtrip(w.floats().unwrap())
        } else {
            w.floats().unwrap().to_vec()
        };
        let weights = [Tensor::f32(w.shape.clone(), w_data)];
        let x = fill(vec![m as usize, k as usize], &mut draws);
        let inputs = if post >= 3 {
            vec![x, fill(vec![m as usize, n as usize], &mut draws)]
        } else {
            vec![x]
        };
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let compute = if form.name() == BF16_FORM.name() {
            Compute::Bf16
        } else {
            Compute::Exact
        };
        let dev = Device::guess(&settings)
            .favoring(RULE)
            .pinned(Pins::all(form))
            .with_compute(compute);
        let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
        if dev.platform.backend == "metal" && dev.platform.limits.msl_bfloat {
            assert_eq!(rules(&plan), [RULE], "{m}x{n}x{k} post={post}");
            assert_eq!(entries(&plan), [want_entry], "{m}x{n}x{k} post={post}");
        }
        let mut runner = open(plan, &settings).unwrap();
        runner.load(0, weights[0].view()).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let got_f = got.floats().unwrap();
        assert!(
            got_f.iter().all(|v| v.is_finite()),
            "{want_entry} post={post}: non-finite"
        );
        let cos = cosine_f32(got_f, want[0].floats().unwrap());
        assert!(
            cos > 0.9995,
            "{want_entry} {m}x{n}x{k} post={post}: cos {cos}"
        );
    }
}

#[test]
fn thin_variants_unfavored() {
    let f32_dev = Device::guess(&host())
        .on(m4_pro())
        .pinned(Pins::all(F32_FORM))
        .with_compute(Compute::Exact);
    let bf16_dev = device(m4_pro());
    for (dev, form, cases) in [
        (
            &f32_dev,
            F32_FORM as &'static dyn Stored,
            [
                (1u64, "thin_metal_f32_n1"),
                (2, "thin_metal_f32_n2"),
                (3, "thin_metal_f32_n3"),
                (4, "thin_metal_f32_n4"),
            ],
        ),
        (
            &bf16_dev,
            BF16_FORM as &'static dyn Stored,
            [
                (1u64, "thin_metal_bf16_n1"),
                (3, "thin_metal_bf16_n3"),
                (5, "thin_metal_bf16_n5"),
                (8, "thin_metal_bf16_n8"),
            ],
        ),
    ] {
        for (n, want) in cases {
            let p = lower(&dense(2304, n), 0, &[(Rows, 2048)], dev).unwrap();
            assert_eq!(rules(&p), [RULE], "{want}");
            assert_eq!(entries(&p), [want], "{want}");
            let load = p.steps[0].kernel.load(0).unwrap();
            let want_bytes = 64 + (n as usize) * form.bytes(4);
            assert_eq!(
                (load.trip.loads * load.trip.width).round() as usize,
                want_bytes,
                "{want}"
            );
        }
    }
    let gated = lower(&dense_post(2304, 4, 2), 0, &[(Rows, 64)], &bf16_dev).unwrap();
    assert!(
        gated.steps.len() > 1,
        "thin_metal must not fuse post-ops: {:?}",
        rules(&gated)
    );
    let narrow_m = lower(&dense(2304, 1), 0, &[(Rows, 15)], &f32_dev).unwrap();
    assert!(!rules(&narrow_m).contains(&RULE), "m < 16 skips thin");
    let wide_f32 = lower(&dense(2304, 5), 0, &[(Rows, 2048)], &f32_dev).unwrap();
    assert!(!rules(&wide_f32).contains(&RULE), "f32 n > 4 skips thin");
    let wide_bf16 = lower(&dense(2304, 9), 0, &[(Rows, 2048)], &bf16_dev).unwrap();
    assert_eq!(entries(&wide_bf16), ["tiled_metal_bf16_32x32"]);
}

#[test]
fn metal_tiled_matches_cpu() {
    check_metal_cases(
        97,
        BF16_FORM,
        &[
            (64, 32, 64, 0, "tiled_metal_bf16_32x32"),
            (512, 96, 64, 0, "tiled_metal_bf16_64x32"),
            (64, 128, 64, 0, "tiled_metal_bf16"),
            (512, 512, 64, 0, "tiled_metal_bf16_64x64"),
            (37, 100, 40, 0, "tiled_metal_bf16"),
            (95, 70, 72, 0, "tiled_metal_bf16"),
        ],
    );
}

#[test]
fn metal_post_matches_cpu() {
    check_metal_cases(
        197,
        BF16_FORM,
        &[
            (64, 32, 64, 1, "tiled_metal_bf16_32x32"),
            (512, 96, 64, 2, "tiled_metal_bf16_64x32"),
            (64, 128, 64, 1, "tiled_metal_bf16"),
            (512, 512, 64, 2, "tiled_metal_bf16_64x64"),
            (64, 32, 64, 3, "tiled_metal_bf16_32x32_gate"),
            (512, 96, 64, 4, "tiled_metal_bf16_64x32_gate"),
            (64, 128, 64, 4, "tiled_metal_bf16_gate"),
            (512, 512, 64, 3, "tiled_metal_bf16_64x64_gate"),
            (37, 67, 40, 1, "tiled_metal_bf16"),
            (37, 67, 40, 3, "tiled_metal_bf16_gate"),
            (35, 35, 40, 4, "tiled_metal_bf16_gate"),
        ],
    );
}

#[test]
fn metal_thin_matches_cpu() {
    check_metal_cases(
        173,
        F32_FORM,
        &[
            (67, 1, 132, 0, "thin_metal_f32_n1"),
            (64, 3, 256, 0, "thin_metal_f32_n3"),
            (37, 2, 132, 0, "thin_metal_f32_n2"),
            (1030, 4, 256, 0, "thin_metal_f32_n4"),
        ],
    );
    check_metal_cases(
        273,
        BF16_FORM,
        &[
            (67, 1, 132, 0, "thin_metal_bf16_n1"),
            (64, 3, 256, 0, "thin_metal_bf16_n3"),
            (37, 5, 132, 0, "thin_metal_bf16_n5"),
            (1030, 8, 256, 0, "thin_metal_bf16_n8"),
        ],
    );
}
