//! Helpers the kernel tests share.
#![allow(dead_code)]

use std::borrow::Borrow;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::Platform;
use tessera_graph::{Act, Bf16, DType, Graph, Op};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Limits, Pins, Plan, Settings, Source, Step};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{MlpPart, NormGate, SharedMlp, norm_gate, shared_mlp};
use tessera_testkit::{cosine_f32, max_abs_diff};

/// `dev` with each `kernel:knob=value` of `knobs`.
pub fn tuned(dev: &Device, knobs: &[impl AsRef<str>]) -> Device {
    let mut dev = dev.clone();
    for knob in knobs {
        dev.knobs.parse(knob.as_ref()).unwrap();
    }
    dev
}

/// The run settings of `backend`, when this build has them.
pub fn gpu_runs(backend: Backend) -> Option<Settings> {
    runs().into_iter().find(|s| s.gpu() == Some(backend))
}

/// `gpu_runs`, when `backend` is also the picked backend.
pub fn live_runs(backend: Backend) -> Option<Settings> {
    picked().filter(|&b| b == backend).and_then(gpu_runs)
}

/// The live `backend` device. Panics when `probe` cannot open.
pub fn live_platform(
    backend: Backend,
    probe: impl FnOnce(&Settings) -> Plan,
) -> Option<(Settings, Platform)> {
    let s = live_runs(backend)?;
    Some((s.clone(), open(probe(&s), &s).unwrap().platform()))
}

/// Opens `plan`, loads `weights` in order and runs `inputs`.
pub fn exec<T: Borrow<Tensor>>(p: Plan, ws: &[Tensor], xs: &[T], s: &Settings) -> Vec<Tensor> {
    let mut r = open(p, s).unwrap();
    ws.iter()
        .enumerate()
        .for_each(|(i, w)| r.load(i as u32, w.view()).unwrap());
    r.run(&xs.iter().map(|t| t.borrow().view()).collect::<Vec<_>>())
        .unwrap()
}

/// The floats of an F32 or BF16 tensor.
pub fn to_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// A tensor of `vals`, rounded to BF16 when `dt` asks.
pub fn typed(shape: Vec<usize>, dt: DType, vals: Vec<f32>) -> Tensor {
    if dt != DType::Bf16 {
        return Tensor::f32(shape, vals);
    }
    let b: Vec<u8> = vals
        .into_iter()
        .flat_map(|v| Bf16::from(v).0.to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &b)
}

/// `p` with BF16 activations and outputs.
pub fn bf16_io(p: Pins) -> Pins {
    p.activations(BF16_FORM).outputs(BF16_FORM)
}

/// Relative-error check. NaN and inf must match.
pub fn assert_close(got: &[f32], want: &[f32], tol: f32, tag: &str) {
    assert_eq!(got.len(), want.len(), "{tag}");
    for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
        if b.is_nan() {
            assert!(a.is_nan(), "{tag}[{i}]: {a}");
        } else if b.is_infinite() {
            assert_eq!(a, b, "{tag}[{i}]");
        } else {
            let err = (a - b).abs() / b.abs().max(1.0);
            assert!(a.is_finite() && err <= tol, "{tag}[{i}]: {a} vs {b}");
        }
    }
}

/// A mock GB10 on the host platform.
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

/// `(max_abs_diff, cosine)` between `got` and `want`.
pub fn diff_cos(got: &[f32], want: &[f32]) -> (f32, f32) {
    (max_abs_diff(got, want), cosine_f32(got, want))
}

/// Asserts finite `got` near `want` with cosine above `cos`.
pub fn close(got: &[f32], want: &[f32], lim: f32, cos: f32, tag: &str) {
    let (off, c) = diff_cos(got, want);
    let ok = got.len() == want.len() && got.iter().all(|x| x.is_finite());
    assert!(ok && off < lim && c > cos, "{tag}: {off:.3e}");
}

/// The bits of each float.
pub fn bits(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

/// A plain shared MLP `part` of 64 rows.
pub fn smlp(part: MlpPart, k: u64, n: u64, residual: bool) -> Graph {
    shared_mlp(&SharedMlp {
        part,
        k,
        n,
        swap_mul: false,
        residual,
        swap_add: false,
        expose: false,
        max_rows: 64,
    })
}

/// A sigmoid F32 norm gate.
pub fn sig_gate(heads: u64, width: u64, eps: f32, max_rows: u64) -> Graph {
    norm_gate(&NormGate {
        heads,
        width,
        act: Act::Sigmoid,
        eps,
        bf16: false,
        expose_norm: false,
        max_rows,
    })
}

/// Fixed entry of `step`. Panics on a made source.
pub fn step_entry(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        Source::Made(_) => panic!("expected fixed source"),
    }
}

/// Fixed source of `step` for `backend`, or empty if made.
pub fn step_text_for(step: &Step, backend: Backend) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[backend],
        Source::Made(_) => "",
    }
}

/// Fixed CUDA source of `step`, or empty if made.
pub fn step_text(step: &Step) -> &'static str {
    step_text_for(step, Backend::Cuda)
}

/// First five inputs as `dt`, other floats as `out`.
pub fn retyped(mut g: Graph, dt: DType, out: DType) -> Graph {
    g.entries[0].inputs[..5]
        .iter_mut()
        .for_each(|p| p.ty.dtype = dt);
    for n in g.nodes.iter_mut().filter(|n| n.ty.dtype == DType::F32) {
        n.ty.dtype = [out, dt][usize::from(matches!(n.op, Op::Input { .. }))];
    }
    g
}
