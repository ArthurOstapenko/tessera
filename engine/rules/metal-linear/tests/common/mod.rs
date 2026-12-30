//! Shared dense Metal test graphs and plan lookups.
#![allow(dead_code)]

use tessera_graph::DimName::{self, Ffn, Hidden, Rows};
use tessera_graph::{Act, Composite};
use tessera_interp::Tensor;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Recipe, Scoped};
#[allow(unused_imports)]
pub use tessera_rule_cases::testing::{
    any_gpu, asked, assert_cos, gpu_runs, grid, linear::dev_on, logits, m4_pro, m5_max,
    mock_platform, names, rounded, run_floats, trellis::low, tuned,
};
use tessera_trace::{DType, Dim, EntryKind, Graph, Linear, Model, Role, TensorType, Weights};

/// The rule of each step.
pub fn rules(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.rule).collect()
}

/// The entry of each fixed kernel.
pub fn entries(plan: &Plan) -> Vec<&'static str> {
    tessera_rule_cases::testing::trellis::entries(plan, |_| true)
}

#[derive(Weights)]
pub struct Layer {
    #[shape(Hidden, Ffn)]
    pub w: Linear,
}

/// A `plat` device with bf16 weights and bf16 compute.
pub fn bf16_on(plat: Platform) -> Device {
    dev_on(plat, Pins::all(BF16_FORM), Compute::Bf16)
}

/// An M5 Max with MSL bfloat.
pub fn m5_bf16() -> Platform {
    let mut p = m5_max();
    p.limits.msl_bfloat = true;
    p
}

/// `base` as an `applegpu_g17d` M5 Ultra.
pub fn g17d_plat(base: &Platform) -> Platform {
    Platform {
        arch: "applegpu_g17d".into(),
        name: "Apple M5 Ultra".into(),
        units: 80,
        bandwidth: 1228e9,
        ..base.clone()
    }
}

/// A `k` to `n` matmul, then post-op `post`.
pub fn dense(k: u64, n: u64, post: u32) -> Graph {
    tessera_testkit::graphs::dense(4096, k, n, post)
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

/// Cat-rms inputs and weights whose raw dot overflows f32.
pub fn overflow_dot(rows: usize) -> ([Tensor; 2], [Tensor; 1]) {
    let av = Tensor::f32(vec![rows, 64], vec![2.0f32.powi(32); rows * 64]);
    let bv = Tensor::f32(vec![rows, 64], vec![0.0f32; rows * 64]);
    let wv = Tensor::f32(vec![64, 128], vec![2.0f32.powi(92); 64 * 128]);
    ([av, bv], [wv])
}

/// `got` is finite and within 1e-2 of `want`, relative.
pub fn assert_rel(got: &Tensor, want: &Tensor) {
    for (g, w) in got.floats().unwrap().iter().zip(want.floats().unwrap()) {
        assert!(g.is_finite(), "cat_rms overflowed");
        let rel = (g - w).abs() / w.abs().max(1.0);
        assert!(rel < 1e-2, "got={g} want={w} rel={rel}");
    }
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
