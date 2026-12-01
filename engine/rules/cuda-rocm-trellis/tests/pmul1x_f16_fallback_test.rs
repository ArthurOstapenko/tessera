//! Regression tests: `pmul1x-f16` never selects legacy GPU trellis decoders.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::Dim;
use tessera_graph::DimName::Rows;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{Weight, named};
use tessera_lower::{Compute, Device, Limits, Pick, Pins, Platform, Settings, Source, lower};
use tessera_mem::trellis::{Codebook, form_for_half, packed};
use tessera_run::open;
use tessera_run_device::testing::{host, runs};
use tessera_testkit::graphs::{linear, picked_trellis};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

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

fn assert_falls_back(g: &tessera_graph::Graph, fnames: &[&str], rules: &[&str], prefix: &str) {
    let cuda = cuda_sm120();
    for fname in fnames {
        let form = named(fname).unwrap();
        let dev = Device::default()
            .on(cuda.clone())
            .pinned(Pins::default().pin("w", form));
        let plan = lower(g, 0, &[(Rows, 1)], &dev).unwrap();
        for step in &plan.steps {
            for rule in rules {
                assert_ne!(step.rule, *rule, "{fname} hit legacy rule");
            }
            if let Source::Fixed { entry, .. } = step.kernel.source() {
                assert!(!entry.starts_with(prefix), "{fname} hit {entry}");
            }
        }
    }
}

#[test]
fn dense_pmul1x_falls_back() {
    let g = linear(&[Dim::bounded(Rows, 64)], 256, 256);
    assert_falls_back(
        &g,
        &[
            "trellis_k3_pmul1x_f16",
            "trellis_k1p5_pmul1x_f16",
            "trellis_k2p5_pmul1x_f16",
            "trellis_k1p5_pmcgx",
            "trellis_k2p5_pmcgx",
        ],
        &["trellis_mma", "trellis_turned"],
        "dtr_",
    );
}

#[test]
fn picked_pmul1x_falls_back() {
    let g = picked_trellis([128, 8, 256, 256], true, true, 0);
    assert_falls_back(
        &g,
        &[
            "trellis_k3_pmul1x_f16",
            "trellis_mix_pmul1x_f16",
            "trellis_k1p5_pmul1x_f16",
            "trellis_k2p5_pmul1x_f16",
            "trellis_k1p5_pmcgx",
            "trellis_k2p5_pmcgx",
        ],
        &["picked_trellis"],
        "ptr_",
    );
}

#[test]
fn half_width_codegen_parity() {
    let g = linear(&[Dim::bounded(Rows, 16)], 128, 128);
    let mut draws = Noise(17);
    let x = Tensor::f32(vec![4, 128], (0..4 * 128).map(|_| draws.draw()).collect());
    let native = Settings {
        backend: Pick::Cpu,
        ..host()
    };
    for (k2, book) in [
        (3u32, Codebook::Pmcgx),
        (5, Codebook::Pmcgx),
        (3, Codebook::Pmul1xF16),
        (5, Codebook::Pmul1xF16),
    ] {
        let form = form_for_half(k2, book).unwrap();
        let load = named(form.name()).unwrap();
        let mut s = 13u32 + k2 * 31;
        let codes: Vec<u8> = (0..128 * 128 * k2 as usize / 16)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (s >> 16) as u8
            })
            .collect();
        let bytes = packed(128, 128, 1, &codes);
        let w_f32 = form.unpack_all(&bytes);
        let xf = x.floats().unwrap();
        let mut want = vec![0.0f32; 4 * 128];
        for r in 0..4 {
            for c in 0..128 {
                let mut acc = 0.0f32;
                for i in 0..128 {
                    acc += xf[r * 128 + i] * w_f32[c * 128 + i];
                }
                want[r * 128 + c] = acc;
            }
        }
        assert!(want.iter().all(|v| v.is_finite()));
        let weight = Weight::Packed(load, bytes);
        for target in runs().into_iter().chain([native.clone()]) {
            let mut dev = Device::guess(&target)
                .with_compute(Compute::Exact)
                .pinned(Pins::default().pin("w", load));
            // Keep coded weights on host instead of widening to bf16.
            if dev.platform.backend == Platform::HOST {
                dev.platform.memory = 0;
            }
            let plan = lower(&g, 0, &[(Rows, 4)], &dev).unwrap();
            assert_eq!(plan.weights[0].slot.form.name(), form.name());
            let mut runner = open(plan, &target).unwrap();
            runner.load_weight(0, &weight).unwrap();
            let got = runner
                .run(&[x.view()])
                .unwrap()
                .remove(0)
                .floats()
                .unwrap()
                .to_vec();
            assert_eq!(got.len(), want.len());
            assert!(
                got.iter().all(|v| v.is_finite()),
                "{} {:?}: non-finite",
                form.name(),
                target.backend
            );
            let off = max_abs_diff(&got, &want);
            let cos = cosine_f32(&got, &want);
            assert!(
                off < 1e-4,
                "{} {:?}: off={off:e}",
                form.name(),
                target.backend
            );
            assert!(
                cos > 0.999999,
                "{} {:?}: cos={cos}",
                form.name(),
                target.backend
            );
        }
    }
}
