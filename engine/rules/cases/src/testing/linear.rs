//! Matmul graphs, devices and plan checks for linear rule tests.

use crate::testing::logits;
use tessera_graph::DimName::Rows;
use tessera_graph::{Composite, DType, Dim, Graph, NodeId, Op, PathSeg, Region, TensorType};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Compute, Device, Pins, Plan, Platform, Recipe, Scoped, Settings};
use tessera_testkit::Noise;
use tessera_trace::{Act, EntryKind, Linear, Model, Role};

/// Epilogue after the matmul in `lin_graph`.
#[derive(Clone, Copy, Debug)]
pub enum Epi {
    Plain,
    Sigmoid,
    Relu2,
    Add,
    AddRms,
    SigMul,
    SiluMul,
}

/// Matmul with `w` `[n, k]`, bounded rows, then `epi`.
pub fn lin_graph(bound: u64, n: u64, k: u64, dt: DType, epi: Epi) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, bound)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let pt = |d: u64| logits(TensorType::new(vec![Rows.into(), d.into()], dt));
    if matches!(epi, Epi::Add | Epi::AddRms | Epi::SigMul | Epi::SiluMul) {
        let [x, r] = m.entry(EntryKind::Forward, [pt(k), pt(n)]);
        let mm = x.matmul(&w);
        return match epi {
            Epi::Add => m.finish([(Role::Logits, &mm.add(&r))]),
            Epi::AddRms => {
                let h = mm.add(&r);
                m.finish([(Role::Logits, &h.rms(1e-5)), (Role::Logits, &h)])
            }
            Epi::SiluMul => m.finish([(Role::Logits, &mm.act(Act::Silu).mul(&r))]),
            _ => m.finish([(Role::Logits, &mm.act(Act::Sigmoid).mul(&r))]),
        };
    }
    let [x] = m.entry(EntryKind::Forward, [pt(k)]);
    let mm = x.matmul(&w);
    let y = match epi {
        Epi::Sigmoid => mm.act(Act::Sigmoid),
        Epi::Relu2 => {
            let r = mm.act(Act::Relu);
            r.mul(&r)
        }
        _ => mm,
    };
    m.finish([(Role::Logits, &y)])
}

/// The activation form and dtype for `bf16`.
pub fn act_form(bf16: bool) -> (&'static dyn Stored, DType) {
    [(F32_FORM, DType::F32), (BF16_FORM, DType::Bf16)][usize::from(bf16)]
}

/// A host-guessed device on `plat` with `pins` and `compute`.
pub fn dev_on(plat: Platform, pins: Pins, compute: Compute) -> Device {
    Device::guess(&Settings::default())
        .on(plat)
        .pinned(pins)
        .with_compute(compute)
}

/// True when no step's kernel name starts with `prefix`.
pub fn avoids(plan: &Plan, prefix: &str) -> bool {
    plan.steps
        .iter()
        .all(|s| !s.kernel.name().starts_with(prefix))
}

/// Wraps the first matmul in a `layer.0` region.
pub fn with_matmul_layer(mut g: Graph) -> Graph {
    let mm_idx = g
        .nodes
        .iter()
        .position(|n| n.op == Op::Matmul)
        .expect("missing Matmul");
    let id = NodeId(mm_idx as u32);
    g.regions.push(Region {
        kind: Composite::Layer,
        start: id,
        end: NodeId(id.0 + 1),
        inputs: g.nodes[mm_idx].args.clone(),
        outputs: vec![id],
        named: None,
    });
    g
}

/// BF16 compute with `Compute::Exact` scoped to `layer.0`.
pub fn exact_layer0(pins: Pins) -> Recipe {
    Recipe {
        pins,
        compute: Compute::Bf16,
        scoped: vec![Scoped {
            at: "layer.0".into(),
            compute: Some(Compute::Exact),
            ..Scoped::default()
        }],
        ..Recipe::default()
    }
}

/// A noise tensor of `shape`, rounded through `form`.
pub fn rand_tensor(rng: &mut Noise, shape: Vec<usize>, scale: f32, form: &dyn Stored) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    Tensor::f32(shape, form.roundtrip(&raw))
}
