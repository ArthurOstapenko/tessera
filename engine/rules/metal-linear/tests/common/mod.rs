//! Shared Metal test platforms, graphs, runs and plan lookups.
#![allow(dead_code)]

use tessera_gpukit::platform::Asked;
use tessera_graph::DimName::{self, Ffn, Hidden, Rows};
use tessera_graph::{Act, Composite};
use tessera_interp::Tensor;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::form::Load as Stored;
use tessera_lower::{
    Backend, Compute, Limits, Pins, Plan, Platform, Recipe, Scoped, Settings, Source, Weight,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, cosine_f32};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Port, Role, TensorType, Weights};

/// The first GPU run, if any.
pub fn gpu() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu().is_some())
}

/// The first Metal GPU run, if any.
pub fn metal() -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(Backend::Metal))
}

/// A mock platform with 20 units and 273 GB/s.
pub fn platform(backend: &str, arch: &str, name: &str) -> Platform {
    Platform {
        backend: backend.into(),
        arch: arch.into(),
        name: name.into(),
        units: 20,
        bandwidth: 273e9,
        ..Platform::assumed(Limits::assumed())
    }
}

/// An Apple M4 Pro, maybe with MSL bfloat tiles.
pub fn m4_pro(msl_bfloat: bool) -> Platform {
    let mut p = platform("metal", "apple9", "Apple M4 Pro");
    p.limits.msl_bfloat = msl_bfloat;
    p
}

/// An Apple M5 Max with Metal 4 tensor ops.
pub fn m5_max() -> Platform {
    Platform::new(Asked {
        backend: "metal",
        arch: "applegpu_g17s".into(),
        name: "Apple M5 Max".into(),
        driver: String::new(),
        limits: Limits {
            tensor_ops: true,
            ..Limits::assumed()
        },
        units: 40,
        bandwidth: 614e9,
        integrated: true,
        memory: 0,
    })
}

/// A platform named for `arch`, without units or bandwidth.
pub fn asked(backend: &'static str, arch: &str) -> Platform {
    Platform::new(Asked {
        backend,
        arch: arch.into(),
        name: arch.into(),
        driver: String::new(),
        limits: Limits::assumed(),
        units: 0,
        bandwidth: 0.0,
        integrated: true,
        memory: 0,
    })
}

/// Noise of `shape`.
pub fn noise(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| draws.draw()).collect();
    Tensor::f32(shape, data)
}

/// Random code bytes for `len` bytes.
pub fn codes(len: usize, draws: &mut Noise) -> Vec<u8> {
    (0..len).map(|_| (draws.draw() * 256.0) as u8).collect()
}

/// `t` rounded through `form`.
pub fn rounded(form: &dyn Stored, t: &Tensor) -> Tensor {
    Tensor::f32(t.shape.clone(), form.roundtrip(t.floats().unwrap()))
}

/// The rule of each step.
pub fn rules(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

/// The kernel name of each step.
pub fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// The entry of each fixed kernel.
pub fn entries(plan: &Plan) -> Vec<&'static str> {
    let mut out = Vec::new();
    for s in &plan.steps {
        if let Source::Fixed { entry, .. } = s.kernel.source() {
            out.push(entry);
        }
    }
    out
}

/// The entry of each fixed kernel that `rule` took.
pub fn rule_entries(plan: &Plan, rule: &str) -> Vec<&'static str> {
    let mut out = Vec::new();
    for s in &plan.steps {
        if let Source::Fixed { entry, .. } = s.kernel.source()
            && s.rule == rule
        {
            out.push(entry);
        }
    }
    out
}

/// The first output of `plan` with `weights` loaded.
pub fn run_on(plan: Plan, settings: &Settings, weights: &[Weight], inputs: &[Tensor]) -> Tensor {
    let mut runner = open(plan, settings).unwrap();
    for (at, w) in weights.iter().enumerate() {
        runner.load_weight(at as u32, w).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    runner.run(&views).unwrap().remove(0)
}

/// `run_on` with float weights.
pub fn run_floats(
    plan: Plan,
    settings: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
) -> Tensor {
    let floats: Vec<Weight> = weights.iter().cloned().map(Weight::Floats).collect();
    run_on(plan, settings, &floats, inputs)
}

/// `got` is finite, with cosine to `want` above `min`.
pub fn assert_cos(got: &[f32], want: &[f32], min: f32, case: &str) {
    assert_eq!(got.len(), want.len(), "{case}: length");
    assert!(got.iter().all(|v| v.is_finite()), "{case}: non-finite");
    let cos = cosine_f32(got, want);
    assert!(cos > min, "{case}: cos {cos}");
}

/// A rows port of `ty`.
pub fn logits(ty: TensorType) -> Port {
    Port {
        role: Role::Logits,
        ty,
    }
}

#[derive(Weights)]
pub struct Layer {
    #[shape(Hidden, Ffn)]
    pub w: Linear,
}

/// A `k` to `n` matmul, then post-op `post`.
pub fn dense(k: u64, n: u64, post: u32) -> Graph {
    let rows = Dim::bounded(Rows, 4096);
    let m = Model::new(vec![rows, Dim::fixed(Hidden, k), Dim::fixed(Ffn, n)]);
    let w: Layer = tessera_trace::declare(&m);
    let x_ty = TensorType::new([Rows, Hidden], DType::F32);
    let o_ty = TensorType::new([Rows, Ffn], DType::F32);
    let out = match post {
        0..=2 | 5 | 6 => {
            let [x] = m.entry(EntryKind::Forward, [logits(x_ty)]);
            let prod = x.matmul(&w.w);
            match post {
                1 => prod.act(Act::Tanh),
                2 => prod.act(Act::Sigmoid),
                5 => prod.scale(0.25).act(Act::Silu),
                6 => prod.scale(0.5).act(Act::Sigmoid).scale(2.0),
                _ => prod,
            }
        }
        3 | 4 | 7..=10 => {
            let [x, other] = m.entry(EntryKind::Forward, [logits(x_ty), logits(o_ty)]);
            let prod = x.matmul(&w.w);
            match post {
                10 => other.act(Act::Sigmoid).mul(&prod),
                3 => prod.act(Act::Sigmoid).mul(&other),
                4 => prod.act(Act::Tanh).mul(&other),
                7 => prod.act(Act::Silu).mul(&other),
                8 => other.add(&prod),
                _ => prod.mul(&other),
            }
        }
        _ => unreachable!(),
    };
    m.finish([(Role::Logits, &out)])
}

/// Whether `dense` with `post` takes a second input.
pub fn two_inputs(post: u32) -> bool {
    matches!(post, 3 | 4 | 7..=10)
}

/// Matmul inside `layer.0` followed by a sigmoid outside it.
pub fn layer_then_sigmoid(max_rows: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w: Layer = tessera_trace::declare(&m);
    let [x] = m.entry(
        EntryKind::Forward,
        [logits(TensorType::new([Rows, Hidden], DType::F32))],
    );
    let [mm] = m.composite(Composite::Layer, || [x.matmul(&w.w)]);
    m.finish([(Role::Logits, &mm.act(Act::Sigmoid))])
}

/// Two sides joined along K, maybe normed, into a matmul.
pub fn concat_k(
    max_rows: u64,
    [ka, kb, n]: [u64; 3],
    slots: u64,
    rms: Option<f32>,
    act: Option<Act>,
) -> Graph {
    let (left, right) = (DimName::named("Left"), DimName::named("Right"));
    let slot = DimName::named("Slots");
    let mut dims = vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(left, ka),
        Dim::fixed(right, kb),
        Dim::fixed(Hidden, ka + kb),
        Dim::fixed(Ffn, n),
    ];
    if slots > 1 {
        dims.push(Dim::fixed(slot, slots));
    }
    let m = Model::new(dims);
    let w: Layer = tessera_trace::declare(&m);
    let [a, b] = if slots > 1 {
        let ty = |d| logits(TensorType::new([Rows, slot, d], DType::F32));
        let [sa, sb] = m.entry(EntryKind::Forward, [ty(left), ty(right)]);
        [
            sa.slice(1, 0u64, 1u64).reshape([Rows, left]),
            sb.slice(1, 1u64, 1u64).reshape([Rows, right]),
        ]
    } else {
        let ty = |d| logits(TensorType::new([Rows, d], DType::F32));
        m.entry(EntryKind::Forward, [ty(left), ty(right)])
    };
    let joined = match rms {
        Some(eps) => a.rms(eps).concat(&b.rms(eps)),
        None => a.concat(&b),
    };
    let mm = joined.reshape([Rows, Hidden]).matmul(&w.w);
    let out = match act {
        Some(kind) => mm.act(kind),
        None => mm,
    };
    m.finish([(Role::Logits, &out)])
}

/// A bf16 recipe favoring `rule`, with `layer.0` on `inner`.
pub fn layered(rule: &str, compute: Compute, inner: Compute) -> Recipe {
    Recipe {
        pins: Pins::all(BF16_FORM),
        compute,
        favor: Some(rule.into()),
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(inner),
            ..Scoped::default()
        }],
        ..Recipe::default()
    }
}
