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
use tessera_lower::{Device, Limits, Pick, Pins, Settings, lower};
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

fn rand_tensor(shape: Vec<usize>, draws: &mut Noise) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::f32(shape, (0..n).map(|_| draws.draw()).collect())
}

fn check_linear_parity(
    plat: &tessera_gpukit::LowerPlatform,
    settings: &Settings,
    prefix: &str,
    forms: &[&str],
    tol: f32,
    shapes: &[(u64, usize, usize)],
    (seed, max_rows): (u64, u64),
) {
    let rows = [Dim::bounded(Rows, max_rows)];
    let mut draws = Noise(seed);
    for &fname in forms {
        let form = named(fname).unwrap();
        let dev = Device::default().on(plat.clone()).pinned(Pins::all(form));
        for &(m, n, k) in shapes {
            let g = linear(&rows, k as u64, n as u64);
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            let names: Vec<_> = plan.steps.iter().map(|s| s.kernel.name()).collect();
            assert!(names.iter().any(|s| s.starts_with(prefix)), "{names:?}");
            let x = rand_tensor(vec![m as usize, k], &mut draws);
            let raw: Vec<f32> = (0..n * k).map(|_| draws.draw() * 0.5).collect();
            let w = Tensor::f32(vec![n, k], form.roundtrip(&raw));
            let want = run(&g, std::slice::from_ref(&w), 0, std::slice::from_ref(&x)).unwrap();
            let mut runner = open(plan, settings).unwrap();
            runner.load(0, w.view()).unwrap();
            let got = runner.run(&[x.view()]).unwrap().remove(0);
            let cos = cosine_f32(got.floats().unwrap(), want[0].floats().unwrap());
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            println!("{prefix} {fname:9} {m:3}x{n:4}x{k:3} cos={cos:.6} max_abs={diff:.3e}");
            assert!(cos >= tol, "{prefix} {fname} {m}x{n}x{k}: cos={cos}");
        }
    }
}

#[test]
fn xe2_selection() {
    let plat = b70_platform();
    let g = linear(&[Dim::bounded(Rows, 2048)], 256, 256);
    for fname in FORMS {
        let dev = Device::default()
            .on(plat.clone())
            .pinned(Pins::all(named(fname).unwrap()));
        for m in [16u64, 32, 128] {
            let plan = lower(&g, 0, &[(Rows, m)], &dev).unwrap();
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name().starts_with("intel_mm_"))
            );
        }
    }
}

#[test]
fn xe2_plan_rows_scope() {
    let plat = b70_platform();
    let bf16 = Device::default()
        .on(plat.clone())
        .pinned(Pins::all(named("bf16").unwrap()));
    let attn = Device::default().on(plat);
    let check = |g: &Graph, dims: &[(DimName, u64)], base: &Device, spec: &str, pfx: &str| {
        let mut d = base.clone();
        d.knobs.parse(spec).unwrap();
        let p = lower(g, 0, dims, &d).unwrap();
        p.steps.iter().any(|s| s.kernel.name().starts_with(pfx))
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
    let s = [
        (13, 73, 128),
        (29, 96, 128),
        (128, 256, 256),
        (256, 2048, 96),
    ];
    check_linear_parity(&plat, &settings, "intel_mm_", FORMS, 0.9999, &s, (42, 512));
    // Check SiLU*mul epilogue fusion on bf16.
    let (mut draws, form) = (Noise(77), named("bf16").unwrap());
    let base = linear(&[Dim::bounded(Rows, 512)], 128, 128);
    let ty = base.nodes[base.entries[0].outputs[0].node.0 as usize]
        .ty
        .clone();
    let g = with_stage(
        with_stage(base, Stage::Act(Act::Silu), None),
        Stage::Mul,
        Some(ty),
    );
    let dev = Device::default().on(plat).pinned(Pins::all(form));
    let plan = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
    assert_eq!(plan.steps.len(), 1, "expected fused epilogue");
    let x = rand_tensor(vec![64, 128], &mut draws);
    let o = rand_tensor(vec![64, 128], &mut draws);
    let raw: Vec<f32> = (0..128 * 128).map(|_| draws.draw() * 0.5).collect();
    let w = Tensor::f32(vec![128, 128], form.roundtrip(&raw));
    let want = run(&g, std::slice::from_ref(&w), 0, &[x.clone(), o.clone()]).unwrap();
    let mut runner = open(plan, &settings).unwrap();
    runner.load(0, w.view()).unwrap();
    let got = runner.run(&[x.view(), o.view()]).unwrap().remove(0);
    assert!(cosine_f32(got.floats().unwrap(), want[0].floats().unwrap()) >= 0.9999);
}

#[test]
fn gemv_hardware_parity() {
    let Some((plat, settings)) = intel_device() else {
        return;
    };
    let f = [
        "bf16", "f16", "fp8", "f32", "int4_g32", "q4_0", "q8_0", "mxfp8",
    ];
    let s = [(1, 64, 512), (1, 700, 128), (1, 4096, 512), (2, 128, 256)];
    check_linear_parity(&plat, &settings, "intel_gemv_", &f, 0.99999, &s, (99, 64));
}
