//! Selection and live ROCm parity for `rocm_fp8_g128`.

use tessera_attention as _;
use tessera_rocm_kernels as _;

use tessera_gpukit::platform::Platform;
use tessera_graph::DimName::{Ffn, Hidden, Rows};
use tessera_graph::{DType, Dim, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Device, Limits, Pins};
use tessera_rule_cases::cases;
use tessera_rule_cases::testing::live::bf16_io;
use tessera_rule_cases::testing::rocm::{dev_on, fixed_rocm, rocm_gpu_setup};
use tessera_rule_cases::testing::trellis::low;
use tessera_rule_cases::testing::tuned;
use tessera_run::{Run, open};
use tessera_trace::{Linear, Model, Weights, declare};

fn fp8_graph(max_rows: u64, k: u64, n: u64) -> Graph {
    #[derive(Weights)]
    struct W {
        #[shape(Hidden, Ffn)]
        w: Linear,
    }
    let m = Model::new(vec![
        Dim::bounded(Rows, max_rows),
        Dim::fixed(Hidden, k),
        Dim::fixed(Ffn, n),
    ]);
    let w: W = declare(&m);
    let p = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let [x] = m.entry(EntryKind::Forward, [p]);
    let y = x.matmul(&w.w);
    m.finish([(Role::Logits, &y)])
}

fn entry_of(plan: &tessera_lower::Plan) -> &'static str {
    fixed_rocm(plan.steps[0].kernel.source()).0
}

fn lcg_vec(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((*seed >> 33) as f32) / (u32::MAX as f32) - 0.5) * scale
        })
        .collect()
}

fn check_close(label: &str, got: &[f32], want: &[f32], rel: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    let (mut dot, mut ng, mut nw, mut max_abs, mut peak) = (0.0f64, 0.0f64, 0.0f64, 0.0f32, 0.0f32);
    for (&g, &w) in got.iter().zip(want) {
        assert!(g.is_finite(), "{label}: non-finite output {g}");
        dot += f64::from(g) * f64::from(w);
        ng += f64::from(g) * f64::from(g);
        nw += f64::from(w) * f64::from(w);
        max_abs = max_abs.max((g - w).abs());
        peak = peak.max(w.abs());
    }
    let cos = if ng > 0.0 && nw > 0.0 {
        dot / (ng.sqrt() * nw.sqrt())
    } else {
        1.0
    };
    let tol = (peak * rel).max(1e-3);
    assert!(
        cos >= 0.99995 && max_abs <= tol,
        "{label}: cos={cos:.8} max_abs={max_abs:.6} peak={peak:.4} (tol={tol:.6})"
    );
}

#[test]
fn fp8_g128_rocm_selection() {
    assert!(tessera_lower::knob_faults().is_empty());
    let form = named("fp8_g128").expect("fp8_g128 form");
    let g512 = fp8_graph(16, 2048, 256);
    for arch in ["gfx1151", "gfx1100", "gfx1201"] {
        let dev = Device::default()
            .on(Platform::preset("rocm", arch).unwrap())
            .pinned(Pins::all(form));
        for (rows, want_entry) in [
            (1u64, "rocm_fp8_g128_r1"),
            (2, "rocm_fp8_g128_r2"),
            (4, "rocm_fp8_g128_r4"),
            (5, "rocm_fp8_g128_wmma"),
            (8, "rocm_fp8_g128_wmma"),
            (16, "rocm_fp8_g128_wmma"),
        ] {
            let plan = low(&g512, rows, &dev);
            assert_eq!(plan.steps[0].kernel.name(), "rocm_fp8_g128");
            assert_eq!(entry_of(&plan), want_entry, "{arch} rows={rows}");
        }
        for (k, n) in [(1024u64, 72_512u64), (2048, 252_288)] {
            let plan = low(&fp8_graph(1, k, n), 1, &dev);
            let name = plan.steps[0].kernel.name();
            assert_eq!(name, "rocm_fp8_g128", "{arch} {n}x{k}");
            assert_eq!(entry_of(&plan), "rocm_fp8_g128_r1", "{arch} {n}x{k}");
        }
    }

    // Unaligned k=256 and assumed ROCm pick scalar entries.
    let g256 = fp8_graph(16, 256, 64);
    let assumed = Platform {
        backend: "rocm".into(),
        ..Platform::assumed(Limits::assumed())
    };
    for plat in [Platform::preset("rocm", "gfx1151").unwrap(), assumed] {
        let dev = dev_on(&plat, Pins::all(form));
        for (rows, want) in [
            (1u64, "rocm_fp8_g128_r1"),
            (2, "rocm_fp8_g128_r2"),
            (8, "rocm_fp8_g128_r8"),
            (12, "rocm_fp8_g128_r16"),
            (16, "rocm_fp8_g128_r16"),
        ] {
            let plan = low(&g256, rows, &dev);
            assert_eq!(plan.steps[0].kernel.name(), "rocm_fp8_g128");
            assert_eq!(entry_of(&plan), want, "rows={rows}");
        }
    }
}

#[test]
fn fp8_g128_rocm_parity() {
    let Some((settings, platform)) = rocm_gpu_setup() else {
        return;
    };
    let form = named("fp8_g128").expect("fp8_g128 form");
    const NONE: &[&str] = &[];
    const NT0: &[&str] = &["fp8_g128:nt_min_mib=0"];
    const NT1: &[&str] = &["fp8_g128:nt_min_mib=1"];
    // Cover scalar cached, 8-group NT, WMMA, fallback, and BF16.
    let cases = cases![
        ("m1_k1024_cached", 1, 131, 1024, false, NT0);
        ("m1_k2048_nt", 1, 1024, 2048, false, NT1);
        ("m1_k1024_nt_tail", 1, 1027, 1024, false, NT1);
        ("m2_k1024_cached", 2, 131, 1024, false, NONE);
        ("m4_k1024_bf16", 4, 131, 1024, true, NONE);
        ("m5_k512_wmma", 5, 131, 512, false, NONE);
        ("m8_k2048_wmma_f32", 8, 131, 2048, false, NONE);
        ("m8_k2048_wmma_bf16", 8, 131, 2048, true, NONE);
        ("m16_k2048_wmma_nt", 16, 1024, 2048, false, NT1);
        ("m8_k256_fallback", 8, 73, 256, false, NONE);
        ("m16_k256_fallback", 16, 73, 256, true, NONE);
    ];

    let mut seed = 0x5EED_F980_1234_5678u64;
    for (label, m, n, k, bf16, specs) in cases {
        let g = fp8_graph(16, k as u64, n as u64);
        let pins = if bf16 {
            bf16_io(Pins::all(form))
        } else {
            Pins::all(form).activations(F32_FORM).outputs(F32_FORM)
        };
        let dev = tuned(&dev_on(&platform, pins), specs);
        let plan = low(&g, m as u64, &dev);
        assert_eq!(plan.steps[0].kernel.name(), "rocm_fp8_g128", "{label}");

        let x_data = lcg_vec(m * k, &mut seed, 1.5);
        let w_data = lcg_vec(n * k, &mut seed, 0.8);
        let w_ref_t = Tensor::f32(vec![n, k], form.roundtrip(&w_data));
        let x_ref = if bf16 {
            BF16_FORM.roundtrip(&x_data)
        } else {
            x_data.clone()
        };
        let x_tensor = Tensor::f32(vec![m, k], x_data);
        let x_ref_t = Tensor::f32(vec![m, k], x_ref);
        let w_raw = Tensor::f32(vec![n, k], w_data);
        let ref_out = run(&g, &[w_ref_t], 0, std::slice::from_ref(&x_ref_t)).unwrap();
        let want = ref_out[0].floats().unwrap();

        let out_slot = plan.outputs[0].slot;
        let mut runner: Box<dyn Run> = open(plan, &settings).unwrap();
        runner.load(0, w_raw.view()).unwrap();
        runner.feed(&[x_tensor.view()]).unwrap();
        runner.submit(0..1).unwrap();
        let got_t = runner.read(out_slot).unwrap();
        let got = got_t.floats().unwrap();
        let rel = if bf16 { 0.01 } else { 0.002 };
        check_close(label, got, want, rel);
    }
}
