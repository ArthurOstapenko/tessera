//! Regression tests: `pmul1x-f16` never selects legacy GPU trellis decoders.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pins, Platform, Source, lower};
use tessera_testkit::graphs::{linear, picked_trellis};

fn cuda_sm120() -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: "sm_120".into(),
        name: "NVIDIA sm_120".into(),
        units: 188,
        bandwidth: 1792e9,
        ..Platform::host(Limits {
            group_bytes: 48 * 1024,
            dynamic_group_bytes: 99 * 1024,
            ..Limits::assumed()
        })
    }
}

#[test]
fn dense_pmul1x_falls_back() {
    let g = linear(&[Dim::bounded(Rows, 64)], 256, 256);
    let form = named("trellis_k3_pmul1x_f16").unwrap();
    let dev = Device::default()
        .on(cuda_sm120())
        .pinned(Pins::default().pin("w", form));
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    for step in &plan.steps {
        assert_ne!(step.rule, "trellis_mma");
        assert_ne!(step.rule, "trellis_turned");
        if let Source::Fixed { entry, .. } = step.kernel.source() {
            assert!(!entry.starts_with("dtr_"), "legacy decoder {entry}");
        }
    }
}

#[test]
fn picked_pmul1x_falls_back() {
    let cuda = cuda_sm120();
    for fname in ["trellis_k3_pmul1x_f16", "trellis_mix_pmul1x_f16"] {
        let g = picked_trellis([128, 8, 256, 256], true, true, 0);
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
        for step in &plan.steps {
            assert_ne!(step.rule, "picked_trellis", "{fname} hit legacy rule");
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(!entry.starts_with("ptr_"), "{fname} hit {entry}");
            }
        }
    }
}
