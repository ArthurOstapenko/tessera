//! Intel Xe2 DPAS matmul lowering and parity tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_gpukit::testing;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Dim, Stage};
use tessera_intel_linear as _;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Limits, Pick, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device as _;
use tessera_testkit::graphs::{linear, with_stage};
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn b70_platform() -> Platform {
    let mut limits = Limits::assumed();
    limits.lanes = 32;
    limits.group_bytes = 128 * 1024;
    Platform::new(Asked {
        backend: "intel",
        arch: "0xe223".into(),
        name: "Intel(R) Arc(TM) Pro B70 Graphics".into(),
        driver: String::new(),
        limits,
        units: 32,
        bandwidth: 608e9,
        integrated: false,
        memory: 30 << 30,
    })
}

fn check_linear_parity(
    plat: &tessera_gpukit::LowerPlatform,
    settings: &Settings,
    prefix: &str,
    forms: &[(&str, f32)],
    shapes: &[(u64, usize, usize)],
    seed: u64,
    max_rows: u64,
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &(fname, tol) in forms {
        let form = named(fname).unwrap();
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix)),
                "{fname} {m}x{n}x{k} got {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            let x = Tensor::f32(
                vec![m as usize, k],
                (0..m as usize * k).map(|_| draws.draw()).collect(),
            );
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(
                cos >= tol,
                "{prefix} {fname} {m}x{n}x{k}: cos={cos} max_abs={diff}"
            );
        }
    }
}

#[test]
fn xe2_selection() {
    let rows = [Dim::bounded(Rows, 2048)];
    let plat = b70_platform();
    let g = linear(&rows, 256, 256);
    for fname in ["bf16", "f16", "fp8", "int4_g32", "q4_0", "q8_0", "mxfp8"] {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        for m in [16u64, 32, 128] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(
                names.iter().any(|n| n.starts_with("intel_mm_")),
                "{fname} m={m} got {names:?}"
            );
        }
    }
}

#[test]
fn dpas_hardware_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let forms = [
        ("bf16", 0.9999f32),
        ("f16", 0.9999),
        ("fp8", 0.9999),
        ("int4_g32", 0.9999),
        ("q4_0", 0.9999),
        ("q8_0", 0.9999),
        ("mxfp8", 0.9999),
    ];
    let shapes = [
        (13u64, 73usize, 128usize),
        (29, 96, 128),
        (128, 256, 256),
        (256, 2048, 96),
    ];
    check_linear_parity(&plat, &settings, "intel_mm_", &forms, &shapes, 42, 512);
    // Check SiLU*mul epilogue fusion on bf16.
    let rows = [Dim::bounded(Rows, 512)];
    let mut draws = Noise(77);
    let form = named("bf16").unwrap();
    let base = linear(&rows, 128, 128);
    let out_ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let g = with_stage(
        with_stage(base, Stage::Act(Act::Silu), None),
        Stage::Mul,
        Some(out_ty),
    );
    let dev = Device::default().on(plat).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused epilogue");
    let x = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let o = Tensor::f32(vec![64, 128], (0..64 * 128).map(|_| draws.draw()).collect());
    let raw: Vec<f32> = (0..128 * 128).map(|_| draws.draw() * 0.5).collect();
    let w = Tensor::f32(vec![128, 128], form.roundtrip(&raw));
    let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), o.clone()]).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, w.view()).unwrap();
    let got = runner.run(&[x.view(), o.view()]).unwrap().remove(0);
    let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
    assert!(cos >= 0.9999, "silu_mul cos={cos}");
}

#[test]
fn gemv_hardware_parity() {
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    let plat = Device::guess(&settings).platform;
    let forms = [
        ("bf16", 0.99999f32),
        ("f16", 0.99999),
        ("fp8", 0.99999),
        ("f32", 0.99999),
        ("int4_g32", 0.99999),
        ("q4_0", 0.99999),
        ("q8_0", 0.99999),
        ("mxfp8", 0.99999),
    ];
    let shapes = [
        (1u64, 64usize, 512usize),
        (1, 700, 128),
        (1, 4096, 512),
        (2, 128, 256),
    ];
    check_linear_parity(&plat, &settings, "intel_gemv_", &forms, &shapes, 99, 64);
}
