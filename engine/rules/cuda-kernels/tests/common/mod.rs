//! Helpers the kernel tests share.
#![allow(dead_code)]

use std::borrow::Borrow;

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::{Bf16, DType};
use tessera_interp::Tensor;
use tessera_lower::{Device, Limits, Plan, Settings, Source, Step};
use tessera_run::open;
use tessera_run_device::testing::runs;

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
    (picked() == Some(backend))
        .then(|| gpu_runs(backend))
        .flatten()
}

/// The live `backend` device. Panics when `probe` cannot open.
pub fn live_platform(
    backend: Backend,
    probe: impl FnOnce(&Settings) -> Plan,
) -> Option<(Settings, Platform)> {
    let settings = live_runs(backend)?;
    let platform = open(probe(&settings), &settings).unwrap().platform();
    Some((settings, platform))
}

/// Opens `plan`, loads `weights` in order and runs `inputs`.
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

/// The floats of an F32 or BF16 tensor.
pub fn to_f32(t: &Tensor) -> Vec<f32> {
    t.view().to_f32().unwrap()
}

/// A tensor of `vals`, rounded to BF16 when `dt` asks.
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

/// A mock CUDA GPU. `ids` is arch and name.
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

/// Fixed CUDA source of `step`, or empty if made.
pub fn step_text(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[Backend::Cuda],
        Source::Made(_) => "",
    }
}
