//! Selection and parity tests for narrow F32 GEMV/MM.

mod common;

use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use common::{cuda_plat, cuda_platform, floats_weight, parity, same, with_rms_x};
use tessera_graph::DimName::Rows;
use tessera_graph::{DType, Dim, Graph};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_testkit::Noise;
use tessera_testkit::graphs::linear;

fn f32_mm_graph(n: u64, k: u64, rms: Option<f32>) -> Graph {
    let mut g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    for node in &mut g.nodes {
        node.ty.dtype = DType::F32;
    }
    g.weights[0].ty.dtype = DType::F32;
    g.entries[0].inputs[0].ty.dtype = DType::F32;
    match rms {
        Some(eps) => with_rms_x(g, eps),
        None => g,
    }
}

fn cuda_sm120() -> Device {
    Device::default()
        .on(cuda_plat("sm_120", 188, 1792e9, 0))
        .pinned(Pins::all(F32_FORM))
}

#[test]
fn f32_narrow_selection() {
    let dev = cuda_sm120();
    for rms in [None, Some(1e-5)] {
        let g = f32_mm_graph(8, 12288, rms);
        for (rows, want) in [
            (1u64, "fast_gemv_f32"),
            (64, "fast_mm_f32"),
            (2048, "fast_mm_f32"),
        ] {
            let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), want);
        }
    }
}

fn run_cuda_cases(rms: Option<f32>, seed: u64, cases: &[(usize, usize, usize, &str)]) {
    let Some((cfg, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(seed);
    for &(rows, n, k, want) in cases {
        let g = f32_mm_graph(n as u64, k as u64, rms);
        let dev = Device::guess(&cfg)
            .on(plat.clone())
            .pinned(Pins::all(F32_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), want);
        let w = floats_weight(F32_FORM, vec![n, k], 0.1, &mut rng);
        let scale = if rms.is_some() { 0.2 } else { 0.1 };
        let x = same(vec![rows, k], scale, &mut rng);
        let (_, diff) = parity(&cfg, plan, &g, &[w], &[x], false);
        assert!(
            diff < 1e-4,
            "{want} rms={rms:?} {rows}x{n}x{k}: diff={diff:.3e}"
        );
        if rms.is_none() {
            let mut pins_bf = Pins::all(F32_FORM);
            pins_bf.activations = BF16_FORM;
            let dev_bf = Device::guess(&cfg).on(plat.clone()).pinned(pins_bf);
            let plan_bf = lower(&g, 0, &[(Rows, rows as u64)], &dev_bf).unwrap();
            assert!(plan_bf.steps.iter().any(|s| s.kernel.name() == want));
        }
    }
}

#[test]
fn f32_narrow_cuda_parity() {
    let (gemv, mm) = ("fast_gemv_f32", "fast_mm_f32");
    let plain = [(1, 8, 12288, gemv), (64, 8, 12288, mm), (16, 12, 1024, mm)];
    run_cuda_cases(None, 2026, &plain);
    run_cuda_cases(Some(1e-5), 3031, &plain[..2]);
}

#[test]
fn narrow_bad_eps() {
    for eps in [f32::NAN, f32::INFINITY] {
        let plan = lower(
            &f32_mm_graph(8, 12288, Some(eps)),
            0,
            &[(Rows, 1)],
            &cuda_sm120(),
        );
        assert_eq!(plan.unwrap().steps.len(), 2, "eps {eps} fused");
    }
}

fn bf16_mm_graph(n: u64, k: u64, rms: Option<f32>) -> Graph {
    let g = linear(&[Dim::bounded(Rows, 2048)], k, n);
    match rms {
        Some(eps) => with_rms_x(g, eps),
        None => g,
    }
}

#[test]
fn bf16_rms_selection() {
    let dev = Device::default()
        .on(cuda_plat("sm_120", 188, 1792e9, 0))
        .pinned(Pins::all(BF16_FORM));
    let g = bf16_mm_graph(24, 16384, Some(1e-6));
    for (rows, want) in [
        (1u64, "fast_gemv_bf16"),
        (2, "fast_mm_bf16"),
        (6, "fast_mm_bf16"),
        (16, "fast_mm_bf16"),
        (32, "fast_mm_bf16"),
    ] {
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(
            plan.steps.len(),
            1,
            "rows={rows} steps={}",
            plan.steps.len()
        );
        assert_eq!(plan.steps[0].kernel.name(), want);
    }
    // Prefill rows stay on Tensor-Core path (unfused RMS + BF16 MM).
    let pre = lower(&g, 0, &[(Rows, 128)], &dev).unwrap();
    assert!(pre.steps.len() >= 2);
    for eps in [f32::NAN, f32::INFINITY] {
        let bad = lower(&bf16_mm_graph(24, 16384, Some(eps)), 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(bad.steps.len(), 2, "bf16 eps {eps} fused");
    }
}

#[test]
fn bf16_rms_cuda_parity() {
    let Some((cfg, plat)) = cuda_platform() else {
        return;
    };
    let mut rng = Noise(4049);
    for (rows, n, k, want) in [
        (1usize, 24usize, 16384usize, "fast_gemv_bf16"),
        (6, 24, 16384, "fast_mm_bf16"),
        (16, 24, 1024, "fast_mm_bf16"),
    ] {
        let g = bf16_mm_graph(n as u64, k as u64, Some(1e-6));
        let dev = Device::guess(&cfg)
            .on(plat.clone())
            .pinned(Pins::all(BF16_FORM));
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), want);
        let w = floats_weight(BF16_FORM, vec![n, k], 0.1, &mut rng);
        let x = same(vec![rows, k], 0.2, &mut rng);
        let (_, diff) = parity(&cfg, plan, &g, &[w], &[x], false);
        assert!(
            diff < 2e-2,
            "{want} bf16 rms {rows}x{n}x{k}: diff={diff:.3e}"
        );
    }
}
