//! Helpers the kernel tests share.

use std::borrow::Borrow;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{
    Bf16, DType, Dim, DimExpr, DimName, Entry, EntryKind, Graph, NodeId, Op, Output, Port, Role,
    Shape, TensorType,
};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, Limits, Plan, Settings, Source, Step};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::push_node;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

/// `dev` with each `kernel:knob=value` of `knobs`.
#[allow(dead_code)]
pub fn tuned(dev: &Device, knobs: &[impl AsRef<str>]) -> Device {
    let mut dev = dev.clone();
    for knob in knobs {
        dev.knobs.parse(knob.as_ref()).unwrap();
    }
    dev
}

/// The run settings of `backend`, when this build has them.
#[allow(dead_code)]
pub fn gpu_runs(backend: Backend) -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// `gpu_runs`, when `backend` is also the picked backend.
#[allow(dead_code)]
pub fn live_runs(backend: Backend) -> Option<Settings> {
    if picked() != Some(backend) {
        return None;
    }
    gpu_runs(backend)
}

/// The live `backend` device. Panics when `probe` cannot open.
#[allow(dead_code)]
pub fn live_platform(
    backend: Backend,
    probe: impl FnOnce(&Settings) -> Plan,
) -> Option<(Settings, Platform)> {
    let settings = live_runs(backend)?;
    let platform = open(probe(&settings), &settings).unwrap().platform();
    Some((settings, platform))
}

/// `live_platform`, as a guessed device on that platform.
#[allow(dead_code)]
pub fn live_device(
    backend: Backend,
    probe: impl FnOnce(&Settings) -> Plan,
) -> Option<(Settings, Device)> {
    let (settings, platform) = live_platform(backend, probe)?;
    let dev = Device::guess(&settings).on(platform);
    Some((settings, dev))
}

/// Opens `plan`, loads `weights` in order and runs `inputs`.
#[allow(dead_code)]
pub fn exec<T: Borrow<Tensor>>(
    plan: Plan,
    weights: &[Tensor],
    inputs: &[T],
    settings: &Settings,
) -> Vec<Tensor> {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(|t| t.borrow().view()).collect();
    runner.run(&views).unwrap()
}

/// Max abs difference and cosine of `got` against `want`.
#[allow(dead_code)]
pub fn diff_cos(got: &[f32], want: &[f32]) -> (f32, f32) {
    (max_abs_diff(got, want), cosine_f32(got, want))
}

/// Checks `outs`: the fused, parent and F32 outputs.
#[allow(dead_code)]
pub fn assert_fused(label: &str, outs: [&Tensor; 3], tol: [f32; 2], min_cos: f32) {
    let [got, parent, want] = outs;
    let (gv, pv, wv) = (to_f32(got), to_f32(parent), want.floats().unwrap());
    let (d_fp, c_fp) = diff_cos(&gv, wv);
    let (d_par, c_par) = diff_cos(&gv, &pv);
    let gaps = format!(
        "vs_parent(max_abs={d_par:.6e}, cos={c_par:.7}) vs_fp32(max_abs={d_fp:.6e}, cos={c_fp:.7})"
    );
    eprintln!("{label}: {gaps}");
    assert!(
        d_fp <= tol[0] && c_fp >= min_cos && d_par <= tol[1] && c_par >= min_cos,
        "{label}: {gaps}"
    );
}

/// Outputs of the fused plan, its parent and `g_ref`.
#[allow(dead_code)]
pub fn run_three(
    plans: [Plan; 2],
    g_ref: &Graph,
    weights: &[Tensor],
    inputs: &[Tensor],
    settings: &Settings,
) -> [Vec<Tensor>; 3] {
    let wide = |ts: &[Tensor]| -> Vec<Tensor> { ts.iter().map(widen).collect() };
    let want = run(g_ref, &wide(weights), 0, &wide(inputs)).unwrap();
    let [plan, parent] = plans;
    let got = exec(plan, weights, inputs, settings);
    let got_par = exec(parent, weights, inputs, settings);
    [got, got_par, want]
}

/// The floats of an F32 or BF16 tensor.
#[allow(dead_code)]
pub fn to_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// `t` as an F32 tensor of the same shape.
#[allow(dead_code)]
pub fn widen(t: &Tensor) -> Tensor {
    Tensor::f32(t.shape.to_vec(), to_f32(t))
}

/// A tensor of `vals`, rounded to BF16 when `dt` asks.
#[allow(dead_code)]
pub fn typed(shape: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    if dt != DType::Bf16 {
        return Tensor::f32(shape, vals);
    }
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        bytes.extend(Bf16::from(v).0.to_le_bytes());
    }
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

/// A `dt` tensor of noise scaled by `amp`.
#[allow(dead_code)]
pub fn fill_typed(shape: Vec<usize>, dt: DType, amp: f32, rng: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    let vals = (0..n).map(|_| rng.draw() * amp).collect();
    typed(shape, dt, vals)
}

/// A tensor of noise scaled by `amp`.
#[allow(dead_code)]
pub fn fill_f32(shape: Vec<usize>, amp: f32, rng: &mut Noise) -> Tensor {
    fill_typed(shape, DType::F32, amp, rng)
}

/// Limits with `kb` KiB of group memory.
#[allow(dead_code)]
pub fn group_kb(kb: usize) -> Limits {
    Limits {
        group_bytes: kb * 1024,
        ..Limits::assumed()
    }
}

/// A mock CUDA GPU. `ids` is arch and name.
#[allow(dead_code)]
pub fn cuda_plat(ids: [&str; 2], limits: Limits, units: usize, bandwidth: f64) -> Platform {
    let [arch, name] = ids;
    Platform::new(Asked {
        backend: "cuda",
        arch: arch.into(),
        name: name.into(),
        driver: String::new(),
        limits,
        units,
        bandwidth,
        integrated: arch.starts_with("sm_121"),
        memory: 32 << 30,
    })
}

/// A mock GB10 on the host platform.
#[allow(dead_code)]
pub fn gb10_host() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_121".into(),
        name: "NVIDIA GB10".into(),
        units: 48,
        bandwidth: 273e9,
        integrated: true,
        ..Platform::host(Limits {
            lanes: 32,
            group_bytes: 48 * 1024,
            ..Limits::assumed()
        })
    }
}

/// Pushes a node typed by `dims` and `dt`.
#[allow(dead_code)]
pub fn push_dims(
    g: &mut Graph,
    op: Op,
    args: Vec<NodeId>,
    dims: Vec<DimExpr>,
    dt: DType,
) -> NodeId {
    push_node(g, op, args, TensorType::new(dims, dt))
}

/// Pushes the input node of `port` of entry 0.
#[allow(dead_code)]
pub fn push_input(g: &mut Graph, port: u32, dims: &[DimExpr], dt: DType) -> NodeId {
    push_dims(g, Op::Input { entry: 0, port }, vec![], dims.to_vec(), dt)
}

/// Adds a forward entry: token inputs, logit outputs.
#[allow(dead_code)]
pub fn finish(mut g: Graph, ins: Vec<(Vec<DimExpr>, DType)>, outs: &[NodeId]) -> Graph {
    let mut inputs = Vec::new();
    for (dims, dt) in ins {
        inputs.push(tok_port(dims, dt));
    }
    let mut outputs = Vec::new();
    for &node in outs {
        outputs.push(Output {
            role: Role::Logits,
            node,
        });
    }
    g.entries.push(Entry {
        kind: EntryKind::Forward,
        inputs,
        outputs,
    });
    g
}

/// A token port of shape `dims`.
#[allow(dead_code)]
pub fn tok_port(dims: impl Into<Shape>, dt: DType) -> Port {
    Port {
        role: Role::Tokens,
        ty: TensorType::new(dims, dt),
    }
}

/// The fixed entry of `step`. Panics on a made source.
#[allow(dead_code)]
pub fn step_entry(step: &Step) -> &'static str {
    let Source::Fixed { entry, .. } = step.kernel.source() else {
        panic!("expected fixed source");
    };
    entry
}

/// Asserts that `src` holds each of `entries`.
#[allow(dead_code)]
pub fn assert_entries(src: &str, entries: &[&str]) {
    for entry in entries {
        assert!(src.contains(entry), "missing {entry}");
    }
}

/// Rows, hidden, then each `more` dim with a nonzero size.
#[allow(dead_code)]
pub fn step_dims(width: u64, more: &[(DimName, u64)]) -> Vec<Dim> {
    let mut dims = vec![
        Dim::bounded(DimName::Rows, 4096),
        Dim::fixed(DimName::Hidden, width),
    ];
    for &(name, size) in more {
        if size > 0 {
            dims.push(Dim::fixed(name, size));
        }
    }
    dims
}
