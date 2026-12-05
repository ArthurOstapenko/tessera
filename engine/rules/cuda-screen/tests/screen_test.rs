//! Screened greedy head lowering, and CUDA ids against gemv.

use tessera_cuda_screen as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, Op, PathSeg, Shape, TWIN, TensorType, Weight};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Limits, Pins, Plan, Settings, Source, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::push_node;
use tessera_trace::{EntryKind, Linear, Model, Port, Role};

/// The most activation rows the screen takes by default.
const ROWS: usize = 8;
const N: usize = 9001;
const K: usize = 768;
const CHAIN: [&str; 3] = ["cuda_screen_absum", "cuda_screen_bound", "cuda_screen_pick"];

/// The head over `x`: greedy or logits, twin or not.
fn head_graph(greedy: bool, twin: bool) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(Hidden, K as u64),
        Dim::fixed(Ffn, N as u64),
    ]);
    let ty = TensorType::new([Ffn, Hidden], DType::F32);
    let head = Linear::of(m.weight(&[PathSeg::Field("head".into())], ty.clone()));
    let port = Port {
        role: Role::Logits,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [port]);
    let logits = x.matmul(&head);
    let mut g = if greedy {
        m.finish([(Role::Tokens, &logits.top_k(1u64))])
    } else {
        m.finish([(Role::Logits, &logits)])
    };
    if twin {
        // The bundle adds the twin after tracing, as here.
        let at = g.weights.len() as u32;
        let path = vec![PathSeg::Field("head".into()), PathSeg::Field(TWIN.into())];
        g.weights.push(Weight {
            path,
            ty: ty.clone(),
        });
        push_node(&mut g, Op::Weight(at), Vec::new(), ty);
    }
    g
}

fn device(settings: &Settings) -> Device {
    let pins = Pins::default().pin("head", BF16_FORM).pin(
        &format!("head.{TWIN}"),
        named("q8_0").expect("q8_0 is a form"),
    );
    Device::guess(settings)
        .pinned(pins)
        .with_compute(Compute::Exact)
}

/// A GB10 for the planner alone, without a device.
fn gb10() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    Platform::new(Asked {
        backend: "cuda",
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        memory: 128 << 30,
    })
}

fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// Settings for this build's CUDA device, when it has one.
fn cuda() -> Option<Settings> {
    if picked() != Some(Backend::Cuda) {
        return None;
    }
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda))
}

/// Random rows, a zero row and a row with NaN.
fn activations() -> Vec<f32> {
    let mut noise = Noise(9);
    let mut x: Vec<f32> = (0..ROWS * K).map(|_| noise.draw()).collect();
    x[K..2 * K].fill(0.0);
    x[3 * K + 5] = f32::NAN;
    x
}

/// Random bf16 head rows, a three-way tie, a NaN row.
fn head(x: &[f32]) -> Vec<f32> {
    let mut noise = Noise(5);
    let mut w: Vec<f32> = (0..N * K).map(|_| noise.draw() * 0.25).collect();
    for at in 0..K {
        // Rows 17, 4321 and 8000 tie as row 0's best.
        for row in [17, 4321, 8000] {
            w[row * K + at] = 0.5 * x[at].signum();
        }
        // Row 123 leads row 2 on its twin alone.
        w[123 * K + at] = 0.9 * x[2 * K + at].signum();
    }
    w[123 * K] = f32::NAN;
    BF16_FORM.roundtrip(&w)
}

/// The first best id, with NaN and -inf aside.
fn best(row: &[f32]) -> usize {
    let mut at = row.len();
    for (i, &v) in row.iter().enumerate() {
        if v > f32::NEG_INFINITY && (at == row.len() || v > row[at]) {
            at = i;
        }
    }
    at
}

/// Each row's best id over its `tessera_gemv_bf16` logits.
fn gemv_ids(settings: &Settings, w: &Tensor, x: &[f32]) -> Vec<usize> {
    let dev = device(settings).favoring("fast_gemv");
    let plan = lower(&head_graph(false, false), 0, &[(Rows, 1)], &dev).expect("lowers");
    let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
        panic!("gemv has a fixed text");
    };
    assert_eq!(entry, "tessera_gemv_bf16");
    let mut rt = open(plan, settings).expect("opens");
    rt.load(0, w.view()).expect("loads");
    let mut ids = Vec::new();
    for row in x.chunks(K) {
        let input = Tensor::f32(vec![1, K], row.to_vec());
        let logits = rt.run(&[input.view()]).expect("runs").remove(0);
        ids.push(best(&logits.view().to_f32().expect("floats")));
    }
    ids
}

/// Screened ids for the first `rows` rows of `x`.
fn screened_ids(settings: &Settings, w: &Tensor, x: &[f32], rows: usize) -> Vec<usize> {
    let dev = device(settings).favoring("cuda_screened_head");
    let g = head_graph(true, true);
    let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).expect("lowers");
    assert_eq!(names(&plan), CHAIN, "rows={rows}");
    let mut rt = open(plan, settings).expect("opens");
    for at in 0..2u32 {
        rt.load(at, w.view()).expect("loads");
    }
    let input = Tensor::f32(vec![rows, K], x[..rows * K].to_vec());
    let ids = rt.run(&[input.view()]).expect("runs").remove(0);
    ids.indices().expect("ids")
}

#[test]
fn screen_lowering() {
    let dev = device(&Settings::default())
        .on(gb10())
        .favoring("cuda_screened_head");
    let lowered = |g: &Graph, rows: usize| {
        let plan = lower(g, 0, &[(Rows, rows as u64)], &dev).expect("lowers");
        names(&plan)
    };
    let screened = head_graph(true, true);
    for rows in [1, ROWS] {
        assert_eq!(lowered(&screened, rows), CHAIN, "rows={rows}");
    }
    for plain in [
        lowered(&screened, ROWS + 1),
        lowered(&head_graph(true, false), 1),
    ] {
        assert!(!plain.contains(&CHAIN[2]), "{plain:?}");
    }
    // Lowering skips unread weights other than twins.
    let mut spare = head_graph(true, false);
    let at = spare.weights.len() as u32;
    let ty = TensorType::new(
        Shape(vec![DimExpr::Const(2), DimExpr::Const(33)]),
        DType::F32,
    );
    let path = vec![PathSeg::Field("spare".into())];
    spare.weights.push(Weight {
        path,
        ty: ty.clone(),
    });
    push_node(&mut spare, Op::Weight(at), Vec::new(), ty);
    let q8 = dev
        .clone()
        .pinned(dev.pins.clone().pin("spare", named("q8_0").expect("q8_0")));
    let plan = lower(&spare, 0, &[(Rows, 1)], &q8).expect("lowers");
    assert!(
        plan.weights.iter().all(|l| l.weight != at),
        "{:?}",
        names(&plan)
    );
}

#[test]
fn screen_cuda_ids() {
    let Some(settings) = cuda() else {
        return;
    };
    let x = activations();
    let w = Tensor::f32(vec![N, K], head(&x));
    let want = gemv_ids(&settings, &w, &x);
    for rows in [1, 3, ROWS] {
        let got = screened_ids(&settings, &w, &x, rows);
        assert_eq!(got, want[..rows], "rows={rows}");
    }
}
