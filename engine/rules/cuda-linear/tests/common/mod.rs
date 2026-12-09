//! Shared CUDA test platforms, runners, graphs and step helpers.
#![allow(dead_code)]

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::DimName::Rows;
use tessera_graph::{
    Composite, DType, Dim, Graph, NodeId, Op, PathSeg, Region, Row, Stage, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, Load as Stored};
use tessera_lower::{
    Compute, Device, Limits, Pins, Plan, Recipe, Scoped, Settings, Source, Step, lower,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{linear, push_node, with_bf16_x};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};
use tessera_trace::{Act, EntryKind, Linear, Model, Port, Role};

/// Epilogue after the matmul in `lin_graph`.
#[derive(Clone, Copy, Debug)]
pub enum Epi {
    Plain,
    Sigmoid,
    Relu2,
    Add,
    AddRms,
    SigMul,
}

/// Matmul with `w` `[n, k]`, bounded rows, then `epi`.
pub fn lin_graph(bound: u64, n: u64, k: u64, dt: DType, epi: Epi) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, bound)]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![n.into(), k.into()], dt),
    ));
    let pt = |d: u64| Port {
        role: Role::Logits,
        ty: TensorType::new(vec![Rows.into(), d.into()], dt),
    };
    if matches!(epi, Epi::Add | Epi::AddRms | Epi::SigMul) {
        let [x, r] = m.entry(EntryKind::Forward, [pt(k), pt(n)]);
        let mm = x.matmul(&w);
        return match epi {
            Epi::Add => m.finish([(Role::Logits, &mm.add(&r))]),
            Epi::AddRms => {
                let h = mm.add(&r);
                m.finish([(Role::Logits, &h.rms(1e-5)), (Role::Logits, &h)])
            }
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

/// Pushes `relu(x)^2` as two row nodes of type `ty`.
pub fn push_relu2(g: &mut Graph, x: NodeId, ty: TensorType) -> NodeId {
    let relu = Op::Row(Row(vec![Stage::Act(tessera_graph::Act::Relu)]));
    let r = push_node(g, relu, vec![x], ty.clone());
    push_node(g, Op::Row(Row(vec![Stage::Mul])), vec![r, r], ty)
}

pub fn cuda_host(
    arch: &str,
    name: &str,
    dyn_smem: usize,
    bf16: bool,
    mx8: Option<bool>,
) -> Platform {
    let lim = Limits {
        lanes: 32,
        group_bytes: 48 * 1024,
        dynamic_group_bytes: dyn_smem,
        ..Limits::assumed()
    };
    let mut p = Platform::host(lim);
    (p.backend, p.arch, p.name) = ("cuda".into(), arch.into(), name.into());
    (p.units, p.bandwidth, p.integrated, p.memory) =
        (48, 273e9, arch.starts_with("sm_121"), 128 << 30);
    if let Some(row) = p.row.as_mut() {
        if bf16 {
            row.bf16_tile = Some([16, 8, 16]);
            row.fp16_tile = Some([16, 8, 16]);
        }
        if let Some(has_mx8) = mx8 {
            row.mxfp8_tile = has_mx8.then_some([16, 8, 32]);
        }
    }
    p
}

pub fn cuda_sized(arch: &str, name: &str, units: usize, bw: f64, mx8: Option<bool>) -> Platform {
    let mut p = cuda_host(arch, name, 99 * 1024, false, mx8);
    (p.units, p.bandwidth) = (units, bw);
    p
}

pub fn cuda_gb10(arch: &str) -> Platform {
    cuda_host(arch, "NVIDIA GB10", 99 * 1024, true, Some(true))
}

pub fn cuda_asked(arch: &str, name: &str, group_bytes: usize, bw: f64, intg: bool) -> Platform {
    let limits = Limits {
        lanes: 32,
        group_bytes,
        ..Limits::assumed()
    };
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits,
        units: 48,
        bandwidth: bw,
        integrated: intg,
        memory: 128 << 30,
    })
}

pub fn step_entry(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

pub fn step_text(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        _ => panic!("expected fixed source for {}", step.kernel.name()),
    }
}

pub fn cuda_settings() -> Option<Settings> {
    tessera_gpukit::testing::require_gpu();
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

pub fn cuda_settings_strict() -> Option<Settings> {
    let set = cuda_settings();
    assert!(set.is_some() || picked() != Some(Backend::Cuda), "cuda");
    set
}

pub fn cuda_runner() -> Option<(Settings, Platform)> {
    let set = cuda_settings()?;
    let g = linear(&[Dim::bounded(Rows, 256)], 64, 64);
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&set)).unwrap();
    let platform = open(plan, &set).unwrap().platform();
    Some((set, platform))
}

pub fn with_knobs(mut dev: Device, kernel: &str, kvs: &[&str]) -> Device {
    for kv in kvs {
        dev.knobs.parse(&format!("{kernel}:{kv}")).unwrap();
    }
    dev
}

pub fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// True when no step's kernel name starts with `prefix`.
pub fn avoids(plan: &Plan, prefix: &str) -> bool {
    plan.steps
        .iter()
        .all(|s| !s.kernel.name().starts_with(prefix))
}

pub fn find_step<'a>(plan: &'a Plan, name: &str) -> &'a Step {
    plan.steps
        .iter()
        .find(|s| s.kernel.name() == name)
        .unwrap_or_else(|| panic!("missing step {name}"))
}

pub fn rule_steps<'a>(plan: &'a Plan, rule: &str) -> Vec<&'a Step> {
    plan.steps.iter().filter(|s| s.rule == rule).collect()
}

/// Lowers again without each kernel named `prefix*`.
pub fn without_prefix(g: &Graph, rows: u64, dev: &Device, prefix: &str) -> Plan {
    let mut dev = dev.clone();
    loop {
        let p = lower(g, 0, &[(Rows, rows)], &dev).unwrap();
        let mut hit = Vec::new();
        for s in &p.steps {
            if s.kernel.name().starts_with(prefix) {
                hit.push(s.kernel.name().to_string());
            }
        }
        if hit.is_empty() {
            return p;
        }
        for name in hit {
            dev = dev.without(&name);
        }
    }
}

pub fn opt_bf16_x(g: Graph, bf16: bool) -> Graph {
    if bf16 { with_bf16_x(g) } else { g }
}

pub fn push_f32_weight(g: &mut Graph, path: &[&str], dims: Vec<tessera_graph::DimExpr>) -> NodeId {
    push_weight(g, path, TensorType::new(dims, DType::F32))
}

pub fn push_weight(g: &mut Graph, path: &[&str], ty: TensorType) -> NodeId {
    let idx = g.weights.len() as u32;
    g.weights.push(tessera_graph::Weight {
        path: path.iter().map(|s| PathSeg::Field((*s).into())).collect(),
        ty: ty.clone(),
    });
    push_node(g, Op::Weight(idx), Vec::new(), ty)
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

/// `vals` as BF16 bytes when `bf16`, else as f32.
pub fn act_in(shape: Vec<usize>, vals: &[f32], bf16: bool) -> Tensor {
    if bf16 {
        Tensor::from_bytes(shape, DType::Bf16, &BF16_FORM.pack(vals))
    } else {
        Tensor::f32(shape, vals.to_vec())
    }
}

pub fn rand_tensor(rng: &mut Noise, shape: Vec<usize>, scale: f32, form: &dyn Stored) -> Tensor {
    let n: usize = shape.iter().product();
    let raw: Vec<f32> = (0..n).map(|_| rng.draw() * scale).collect();
    Tensor::f32(shape, form.roundtrip(&raw))
}

/// First interpreter output of entry 0.
pub fn ref_out(g: &Graph, weights: &[Tensor], ins: &[Tensor]) -> Vec<f32> {
    run(g, weights, 0, ins)
        .expect("interp")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}

/// Runs `plan` with `weights` and returns the first output.
pub fn gpu_out(plan: Plan, set: &Settings, weights: &[&Tensor], ins: &[Tensor]) -> Vec<f32> {
    let mut rt = open(plan, set).expect("open");
    for (i, w) in weights.iter().enumerate() {
        rt.load(i as u32, w.view()).expect("load weight");
    }
    let views: Vec<_> = ins.iter().map(Tensor::view).collect();
    rt.run(&views)
        .expect("run")
        .remove(0)
        .view()
        .to_f32()
        .expect("to_f32")
}

pub fn assert_close(want: &[f32], got: &[f32], cos_min: f32, tol: f32, label: &str) {
    assert!(got.iter().all(|v| v.is_finite()), "{label}: non-finite");
    let (cos, diff) = (cosine_f32(want, got), max_abs_diff(want, got));
    assert!(
        cos >= cos_min && diff <= tol,
        "{label}: cos={cos:.6} diff={diff:e}"
    );
}
