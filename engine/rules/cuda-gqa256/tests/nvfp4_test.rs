//! Packed NVFP4 group and row tails.

use tessera_cuda_gqa256 as _;
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{
    assert_close, cuda_gb10, cuda_settings_strict, gpu_out, opt_bf16_x, ref_out, step_text,
    with_knobs,
};
use tessera_rule_cases::testing::linear::{prefix_def, rand_tensor};
use tessera_rule_cases::testing::picked::act_in;
use tessera_testkit::{Noise, graphs::linear};

#[test]
fn packed_rows() {
    exercise(257, 528, None, "cuda_nvfp4_mm");
    exercise(267, 576, Some(0.002), "cuda_nvfp4_pack");
}

#[test]
fn calibration_opt_in() {
    let mut pins = Pins::default().pin("w", named("nvfp4").unwrap());
    let device = Device::default()
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    for (arch, k, scale, enable) in [
        ("sm_121", 64, 0.1, false),
        ("sm_121", 64, 0.0, true),
        ("sm_121", 64, f32::NAN, true),
        ("sm_121", 48, 0.1, true),
        ("sm_90", 64, 0.1, true),
    ] {
        let g = linear(&[Dim::bounded(Rows, 4)], k, 16);
        std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), scale);
        let mut d = device.clone().on(cuda_gb10(arch)).pinned(pins.clone());
        if enable {
            d.knobs.parse("nvfp4:a4=1").unwrap();
        }
        let plan = lower(&g, 0, &[(Rows, 4)], &d).unwrap();
        assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_mm");
    }
}

fn live_cuda(a4: bool) -> Option<tessera_lower::Settings> {
    cuda_settings_strict().filter(|set| {
        let p = tessera_run::sizer::platform(set);
        let cuda = tessera_gpukit::backend::Backend::Cuda;
        assert!(p.backend == cuda.name() || !tessera_gpukit::testing::gpu_required(cuda));
        p.backend == cuda.name()
            && p.bf16_tile().is_some()
            && (!a4 || matches!(p.arch.as_str(), "sm_120" | "sm_121" | "sm_120a" | "sm_121a"))
    })
}

fn exercise(n: usize, k: usize, scale: Option<f32>, first: &str) {
    let nv = named("nvfp4").unwrap();
    let device = Device::default().on(cuda_gb10("sm_121"));
    let live = live_cuda(scale.is_some());
    let mut rng = Noise(349);
    let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
    let reference = linear(&[Dim::bounded(Rows, 129)], k as u64, n as u64);
    for bf in [false, true] {
        let g = opt_bf16_x(reference.clone(), bf);
        let mut pins = Pins::default().pin("w", nv);
        if bf {
            pins = pins.outputs(BF16_FORM);
        }
        if let Some(v) = scale {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), v);
        }
        let mut d = device.clone().pinned(pins).favoring("cuda_nvfp4_mm");
        d.knobs.parse("nvfp4:a4=1").unwrap();
        let exact = lower(&g, 0, &[(Rows, 16)], &d).unwrap();
        assert_eq!(exact.steps[0].kernel.name(), "cuda_nvfp4_mm");
        if scale.is_some() {
            d = d.with_compute(Compute::Bf16);
        }
        for m in [1, 2, 3, 4, 5, 7, 16, 33, 129] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.name(), first);
            if let Some(set) = &live {
                let mut vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
                vals[..16].fill(0.0);
                let xs = [act_in(vec![m, k], &vals, bf)];
                let mut x = if bf { BF16_FORM.roundtrip(&vals) } else { vals };
                if let Some(v) = scale {
                    let blocks = named("nvfp4_g16").unwrap();
                    x.iter_mut().for_each(|a| *a /= v);
                    x = blocks.roundtrip(&x);
                    x.iter_mut().for_each(|a| *a *= v);
                }
                let f32_input = act_in(vec![m, k], &x, false);
                let want = ref_out(&reference, std::slice::from_ref(&w), &[f32_input]);
                let got = gpu_out(plan, set, &[&w], &xs);
                assert_close(&want, &got, 0.9999, if bf { 0.025 } else { 1e-4 }, "nvfp4");
            }
        }
    }
}

#[test]
fn grouped_projections() {
    use tessera_lower::form::F32_FORM;
    use tessera_rule_cases::testing::linear::{pin_projs, proj_graph};
    let nv = named("nvfp4").unwrap();
    let mut rng = Noise(79);
    let live = live_cuda(true);
    let mut device = Device::default()
        .on(cuda_gb10("sm_121"))
        .favoring("cuda_nvfp4_mm")
        .with_compute(Compute::Bf16);
    device.knobs.parse("nvfp4:a4=1").unwrap();
    for (ns, scales, siblings) in [
        (&[256, 64, 64, 256][..], &[0.; 4][..], 3),
        (&[256, 256], &[0.002, 0.002], 1),
        (&[256, 256], &[0.002, 0.003], 0),
        (&[255, 256], &[0., 0.], 0),
    ] {
        let g = proj_graph(ns, 256, 0);
        let mut pins = pin_projs(ns.len(), F32_FORM, nv);
        for (i, &v) in scales.iter().enumerate() {
            if v > 0. {
                std::sync::Arc::make_mut(&mut pins.input_scales).insert(format!("proj_{i}"), v);
            }
        }
        let base = device.clone().pinned(pins);
        let multi = with_knobs(base.clone(), "nvfp4", &["multi=1"]);
        let weights: Vec<_> = ns
            .iter()
            .map(|&n| rand_tensor(&mut rng, vec![n as usize, 256], 0.125, nv))
            .collect();
        for m in [1, 4, 16, 33] {
            let at = [(Rows, m)];
            let p = lower(&g, 0, &at, &multi).unwrap();
            let mm = p
                .steps
                .iter()
                .filter(|s| s.kernel.name() == "cuda_nvfp4_mm");
            assert_eq!(mm.clone().count(), ns.len() - siblings);
            assert_eq!(mm.map(|s| s.also.len()).sum::<usize>(), siblings);
            if let Some(set) = &live {
                let input = [rand_tensor(&mut rng, vec![m as usize, 256], 1.0, F32_FORM)];
                let ws: Vec<_> = weights.iter().collect();
                let a = gpu_out(lower(&g, 0, &at, &base).unwrap(), set, &ws, &input);
                assert_eq!(gpu_out(p, set, &ws, &input), a);
            }
        }
    }
}

#[test]
fn blackwell_routes() {
    let nv = named("nvfp4").unwrap();
    let pins = Pins::default().pin("w", nv).outputs(BF16_FORM);
    for (arch, n_sk, n_wide) in [("sm_121", 128u64, 4096u64), ("sm_120", 256u64, 4096u64)] {
        let dev = Device::default()
            .on(cuda_gb10(arch))
            .pinned(pins.clone())
            .favoring("cuda_nvfp4_mm")
            .with_compute(Compute::Bf16);
        let g_sk = opt_bf16_x(linear(&[Dim::bounded(Rows, 4)], 4096, n_sk), true);
        let p_def = lower(&g_sk, 0, &[(Rows, 1)], &dev).unwrap();
        assert_eq!(p_def.steps[0].kernel.name(), "cuda_nvfp4_mm");
        let sk_knob = if arch == "sm_121" {
            "sk_target=192"
        } else {
            "sk_target=680"
        };
        let sk_dev = with_knobs(dev.clone(), "nvfp4_route", &[sk_knob]);
        let p_sk = lower(&g_sk, 0, &[(Rows, 1)], &sk_dev).unwrap();
        assert_eq!(p_sk.steps[0].kernel.name(), "cuda_nvfp4_sk");
        assert_eq!(p_sk.steps[0].kernel.source().entry(), "tessera_nvfp4_sk");
        assert_eq!(p_sk.steps[1].kernel.name(), "cuda_nvfp4_sk_red");
        assert_eq!(p_sk.steps[1].kernel.source().entry(), "tessera_nvfp4_red");
        let g_wide = opt_bf16_x(linear(&[Dim::bounded(Rows, 128)], 4096, n_wide), true);
        let def = |p: &tessera_lower::Plan, k| prefix_def(step_text(&p.steps[0]), k);
        let sm121 = arch == "sm_121";
        let m4_entry = if sm121 {
            "tessera_nvfp4_mma"
        } else {
            "tessera_nvfp4_mm"
        };
        for (m, want) in [
            (1, "tessera_nvfp4_mm"),
            (2, m4_entry),
            (4, m4_entry),
            (5, "tessera_nvfp4_mma"),
            (64, "tessera_nvfp4_mma"),
            (65, "tessera_nvfp4_mma"),
            (128, "tessera_nvfp4_mma"),
        ] {
            let p = lower(&g_wide, 0, &[(Rows, m)], &dev).unwrap();
            assert_eq!(p.steps[0].kernel.name(), "cuda_nvfp4_mm");
            assert_eq!(p.steps[0].kernel.source().entry(), want);
            assert_eq!(
                def(&p, "NV4_EVICT").as_deref(),
                Some(if sm121 && m == 1 { "1" } else { "0" })
            );
            assert_eq!(
                def(&p, "NV4_KWARPS").as_deref(),
                Some(if sm121 && m == 1 { "4" } else { "1" })
            );
            assert_eq!(
                def(&p, "NV4_NTILES").as_deref(),
                Some(if sm121 && m >= 5 { "2" } else { "1" })
            );
            if m >= 65 {
                assert_eq!(
                    def(&p, "NV4_TILES").as_deref(),
                    Some(if sm121 { "4" } else { "8" })
                );
            }
        }
        let g_exact = linear(&[Dim::bounded(Rows, 16)], 4096, n_wide);
        let dev_ex = Device::default()
            .on(cuda_gb10(arch))
            .pinned(Pins::default().pin("w", nv))
            .favoring("cuda_nvfp4_mm")
            .with_compute(Compute::Exact);
        for m in [2u64, 16] {
            let p_ex = lower(&g_exact, 0, &[(Rows, m)], &dev_ex).unwrap();
            assert_eq!(p_ex.steps[0].kernel.source().entry(), "tessera_nvfp4_mm");
            assert_eq!(def(&p_ex, "NV4_EVICT").as_deref(), Some("0"));
            assert_eq!(def(&p_ex, "NV4_KWARPS").as_deref(), Some("1"));
        }
        // Exact keeps single K-warp on K=576.
        let g_ex_k = linear(&[Dim::bounded(Rows, 4)], 576, 128);
        let p_ex_k = lower(&g_ex_k, 0, &[(Rows, 1)], &dev_ex).unwrap();
        assert_eq!(p_ex_k.steps[0].kernel.name(), "cuda_nvfp4_mm");
        assert_eq!(p_ex_k.steps[0].kernel.needs().group_bytes, 0);
        assert_eq!(def(&p_ex_k, "NV4_KWARPS").as_deref(), Some("1"));
        assert_eq!(
            def(&p_ex_k, "NV4_EVICT").as_deref(),
            Some(if sm121 { "1" } else { "0" })
        );
        // BF16 input on Exact stays on tessera_nvfp4_mm.
        let g_exact_bf = opt_bf16_x(linear(&[Dim::bounded(Rows, 16)], 4096, n_wide), true);
        let dev_ex_bf = Device::default()
            .on(cuda_gb10(arch))
            .pinned(pins.clone())
            .favoring("cuda_nvfp4_mm")
            .with_compute(Compute::Exact);
        let p_ex_bf = lower(&g_exact_bf, 0, &[(Rows, 16)], &dev_ex_bf).unwrap();
        assert_eq!(p_ex_bf.steps[0].kernel.source().entry(), "tessera_nvfp4_mm");
        // Tail MMA still charges static shared memory.
        let g_tail = opt_bf16_x(linear(&[Dim::bounded(Rows, 16)], 80, n_wide), true);
        let p_tail = lower(&g_tail, 0, &[(Rows, 16)], &dev).unwrap();
        assert_eq!(p_tail.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
        assert!(p_tail.steps[0].kernel.needs().group_bytes > 0);
    }
}

#[test]
fn bf16_mma_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(false);
    let mut rng = Noise(919);
    for k in [64usize, 80] {
        let w = rand_tensor(&mut rng, vec![17, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, 65)], k as u64, 17);
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            let d = Device::default()
                .on(cuda_gb10("sm_121"))
                .pinned(pins)
                .favoring("cuda_nvfp4_mm")
                .with_compute(Compute::Bf16);
            for m in [2usize, 4, 65] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
                assert_eq!(plan.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
                let Some(set) = &live else { continue };
                let vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
                let xs = [act_in(vec![m, k], &vals, bf)];
                let x = if bf { BF16_FORM.roundtrip(&vals) } else { vals };
                let want = ref_out(
                    &reference,
                    std::slice::from_ref(&w),
                    &[act_in(vec![m, k], &x, false)],
                );
                let got = gpu_out(plan, set, &[&w], &xs);
                assert_close(&want, &got, 0.9999, 0.025, "nvfp4_mma_bf16");
            }
        }
    }
    // Pre-head overflow regression: x=2^120, w=21/32 -> finite 0x1.5p119.
    let mut w_raw = vec![0.0f32; 8 * 64];
    for c in 0..8 {
        w_raw[c * 64] = 21.0 / 32.0;
    }
    let w_ov = Tensor::f32(vec![8, 64], nv.roundtrip(&w_raw));
    let ref_ov = linear(&[Dim::bounded(Rows, 65)], 64, 8);
    let expect = (21.0f32 / 32.0) * 2.0f32.powi(120);
    for bf in [true, false] {
        let g = opt_bf16_x(ref_ov.clone(), bf);
        let mut pins = Pins::default().pin("w", nv);
        if bf {
            pins = pins.outputs(BF16_FORM);
        }
        let d = Device::default()
            .on(cuda_gb10("sm_121"))
            .pinned(pins)
            .favoring("cuda_nvfp4_mm")
            .with_compute(Compute::Bf16);
        for m in [2usize, 65] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
            let Some(set) = &live else { continue };
            let mut x_raw = vec![0.0f32; m * 64];
            for r in 0..m {
                x_raw[r * 64] = 2.0f32.powi(120);
            }
            let got = gpu_out(plan, set, &[&w_ov], &[act_in(vec![m, 64], &x_raw, bf)]);
            assert_eq!(got.len(), m * 8);
            assert!(got.iter().all(|v| v.is_finite() && *v == expect));
        }
    }
}
