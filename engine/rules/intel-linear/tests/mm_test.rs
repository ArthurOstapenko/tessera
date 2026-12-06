//! Intel Xe2 DPAS matmul lowering and parity tests.

use tessera_gpukit::backend::Backend;
use tessera_gpukit::platform::{Asked, Platform};
use tessera_gpukit::testing;
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_intel_linear as _;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Compute, Device, Limits, Pick, Pins, Settings, lower};
use tessera_run::open;
use tessera_run_device as _;
use tessera_testkit::graphs::{gqa_attend_rows, linear, with_stage};
use tessera_testkit::{Noise, cosine_f32, freeze_local_rows, max_abs_diff};

const FORMS: &[&str] = &["bf16", "f16", "fp8", "int4_g32", "q4_0", "q8_0", "mxfp8"];

fn b70_platform() -> Platform {
    let mut limits = Limits::assumed();
    (limits.lanes, limits.group_bytes) = (32, 128 * 1024);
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

fn intel_device() -> Option<(tessera_gpukit::LowerPlatform, Settings)> {
    if !testing::intel_requested() {
        return None;
    }
    testing::require_gpu();
    let settings = Settings {
        backend: Pick::Gpu(Backend::Intel),
        ..Settings::default()
    };
    Some((Device::guess(&settings).platform, settings))
}

fn has_prefix(g: &Graph, dims: &[(DimName, u64)], dev: &Device, pfx: &str) -> bool {
    let p = lower(g, 0, dims, dev).unwrap();
    p.steps.iter().any(|s| s.kernel.name().starts_with(pfx))
}

fn check_linear_parity(
    dev: &Device,
    settings: &Settings,
    prefix: &str,
    forms: &[&str],
    tol: f32,
    shapes: &[(u64, usize, usize)],
    (seed, max_rows): (u64, u64),
) {
    let (rows, mut draws) = ([Dim::bounded(Rows, max_rows)], Noise(seed));
    for &fname in forms {
        let form = named(fname).unwrap();
        let dev = dev.clone().pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with(prefix))
            );
            let xv: Vec<f32> = (0..m as usize * k).map(|_| draws.draw()).collect();
            let x = Tensor::f32(vec![m as usize, k], xv);
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut r = open(plan, settings).unwrap();
            r.load(0, w.view()).unwrap();
            let got = r.run(&[x.view()]).unwrap().remove(0);
            let (g0, w0) = (got.floats().unwrap(), want[0].floats().unwrap());
            let (cos, diff) = (cosine_f32(g0, w0), max_abs_diff(g0, w0));
            assert!(cos >= tol, "{prefix} {fname}: cos={cos} diff={diff:.3e}");
        }
    }
}

#[test]
fn xe2_selection() {
    let plat = b70_platform();
    let g = linear(&[Dim::bounded(Rows, 2048)], 256, 256);
    for fname in FORMS {
        let pins = Pins::all(named(fname).unwrap());
        let dev = Device::default().on(plat.clone()).pinned(pins);
        let bf16 = dev.clone().with_compute(Compute::Bf16);
        for m in [16u64, 32, 128] {
            assert!(has_prefix(&g, &[(Rows, m)], &bf16, "intel_mm_"));
        }
        let ex = dev.with_compute(Compute::Exact);
        assert!(!has_prefix(&g, &[(Rows, 64)], &ex, "intel_mm_"), "{fname}");
    }
}

#[test]
fn xe2_plan_rows_scope() {
    let plat = b70_platform();
    let pins = Pins::all(named("bf16").unwrap());
    let bf16 = Device::default()
        .on(plat.clone())
        .pinned(pins)
        .with_compute(Compute::Bf16);
    let attn = Device::default().on(plat);
    let check = |g: &Graph, d: &[(DimName, u64)], b: &Device, spec: &str, pfx: &str| {
        let mut dev = b.clone();
        dev.knobs.parse(spec).unwrap();
        has_prefix(g, d, &dev, pfx)
    };
    let g_mm = freeze_local_rows(linear(&[Dim::bounded(Rows, 128)], 256, 256), 16);
    let (r64, r16) = (&[(Rows, 64)], &[(Rows, 16)]);
    for (r, want) in [(64, false), (16, true)] {
        let s = format!("intel_mm:min_m=32,rows={r},chip=0xe223");
        assert_eq!(check(&g_mm, r64, &bf16, &s, "intel_mm_"), want);
    }
    let g_gemv = freeze_local_rows(linear(&[Dim::bounded(Rows, 64)], 256, 256), 2);
    for (r, want) in [(16, false), (2, true)] {
        let s = format!("intel_gemv:max_m=1,rows={r},chip=0xe223");
        assert_eq!(check(&g_gemv, r16, &bf16, &s, "intel_gemv_"), want);
    }
    let g_attn = freeze_local_rows(
        gqa_attend_rows(&[Dim::bounded(Rows, 64)], [8, 2, 64], 512, 2),
        2,
    );
    let ad = [(Seqs, 2), (Rows, 16), (Context, 512), (Segments, 1)];
    for (r, pfx) in [(16, "intel_attn_pf"), (2, "intel_attn_dec")] {
        let s = format!("intel_attn:prefill_min_rows=2,rows={r},chip=0xe223");
        assert!(check(&g_attn, &ad, &attn, &s, pfx));
    }
}

#[test]
fn dpas_hardware_parity() {
    let Some((plat, settings)) = intel_device() else {
        return;
    };
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
    let s = [
        (13, 73, 128),
        (29, 96, 128),
        (128, 256, 256),
        (256, 2048, 96),
    ];
    check_linear_parity(&dev, &settings, "intel_mm_", FORMS, 0.9999, &s, (42, 512));
    // Check SiLU*mul epilogue fusion on bf16.
    let (mut draws, form) = (Noise(77), named("bf16").unwrap());
    let base = linear(&[Dim::bounded(Rows, 512)], 128, 128);
    let out = base.entries[0].outputs[0].node.0 as usize;
    let ty = base.nodes[out].ty.clone();
    let g = with_stage(
        with_stage(base, Stage::Act(Act::Silu), None),
        Stage::Mul,
        Some(ty),
    );
    let plan = lower(&g, 0, &[(Rows, 64)], &dev.pinned(Pins::all(form))).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused epilogue");
    let x = Tensor::f32(vec![64, 128], (0..8192).map(|_| draws.draw()).collect());
    let o = Tensor::f32(vec![64, 128], (0..8192).map(|_| draws.draw()).collect());
    let raw: Vec<f32> = (0..16384).map(|_| draws.draw() * 0.5).collect();
    let w = Tensor::f32(vec![128, 128], form.roundtrip(&raw));
    let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), o.clone()]).unwrap();
    let mut r = open(plan, &settings).unwrap();
    r.load(0, w.view()).unwrap();
    let got = r.run(&[x.view(), o.view()]).unwrap().remove(0);
    assert!(cosine_f32(got.floats().unwrap(), want[0].floats().unwrap()) >= 0.9999);
}

#[test]
fn gemv_hardware_parity() {
    let Some((plat, settings)) = intel_device() else {
        return;
    };
    let dev = Device::default().on(plat);
    let f = [
        "bf16", "f16", "fp8", "f32", "int4_g32", "q4_0", "q8_0", "mxfp8",
    ];
    let s = [(1, 64, 512), (1, 700, 128), (1, 4096, 512), (2, 128, 256)];
    check_linear_parity(&dev, &settings, "intel_gemv_", &f, 0.99999, &s, (99, 64));
}
