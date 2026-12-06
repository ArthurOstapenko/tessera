//! Intel Xe2 DPAS matmul lowering and parity tests.

use tessera_gpukit::testing;
use tessera_graph::DimName::{self, Context, Rows, Segments, Seqs};
use tessera_graph::{Act, Dim, Graph, Stage};
use tessera_intel_linear as _;
use tessera_intel_linear::testutil::{
    Device, Noise, Pins, b70_platform, check_linear_parity, intel_gpu, linear, named, with_stage,
};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Compute, lower};
use tessera_run::open;
use tessera_run_device as _;
use tessera_testkit::graphs::gqa_attend_rows;
use tessera_testkit::{cosine_f32, freeze_local_rows};

const FORMS: &[&str] = &["bf16", "f16", "fp8", "int4_g32", "q4_0", "q8_0", "mxfp8"];

fn has_prefix(g: &Graph, dims: &[(DimName, u64)], dev: &Device, pfx: &str) -> bool {
    let p = lower(g, 0, dims, dev).unwrap();
    p.steps.iter().any(|s| s.kernel.name().starts_with(pfx))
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
    if !testing::intel_requested() {
        return;
    }
    testing::require_gpu();
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat).with_compute(Compute::Bf16);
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
    check_linear_parity(&dev, &settings, "intel_mm_", &forms, &shapes, 42, 512);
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
    let plan = lower(&g, 0, &[(Rows, 64)], &dev.pinned(Pins::all(form))).unwrap();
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
    let (settings, plat) = intel_gpu();
    let dev = Device::default().on(plat);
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
    check_linear_parity(&dev, &settings, "intel_gemv_", &forms, &shapes, 99, 64);
}
