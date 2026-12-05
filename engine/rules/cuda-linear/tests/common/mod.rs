//! Shared CUDA test platforms, runners, and step helpers.
#![allow(dead_code)]

use tessera_gpukit::backend::{Backend, picked};
use tessera_gpukit::platform::{Asked, Platform};
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_lower::{Device, Limits, Settings, Source, Step, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::linear;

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
    (picked() == Some(Backend::Cuda))
        .then(|| runs().into_iter().find(|s| s.gpu() == Some(Backend::Cuda)))
        .flatten()
}

pub fn cuda_settings_strict() -> Option<Settings> {
    (picked() == Some(Backend::Cuda)).then(|| cuda_settings().expect("cuda"))
}

fn probe_cuda_runner(strict: bool) -> Option<(Settings, Platform)> {
    let set = cuda_settings()?;
    let g = linear(&[Dim::bounded(Rows, 256)], 64, 64);
    let plan = lower(&g, 0, &[(Rows, 1)], &Device::guess(&set));
    let opened = if strict {
        open(plan.unwrap(), &set).unwrap()
    } else {
        open(plan.ok()?, &set).ok()?
    };
    Some((set, opened.platform()))
}

pub fn cuda_runner() -> Option<(Settings, Platform)> {
    probe_cuda_runner(true)
}

pub fn try_cuda_runner() -> Option<(Settings, Platform)> {
    probe_cuda_runner(false)
}

pub fn with_knobs(mut dev: Device, kernel: &str, kvs: &[&str]) -> Device {
    for kv in kvs {
        dev.knobs.parse(&format!("{kernel}:{kv}")).unwrap();
    }
    dev
}
