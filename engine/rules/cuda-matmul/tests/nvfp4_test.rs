//! Packed NVFP4 group and row tails.

mod common;

use common::{check_multi_projs, edge_rows, live_cuda, quant_dyn_rows, quant_static};
use tessera_cuda_matmul as _;
use tessera_device_linear as _;
use tessera_graph::{Dim, DimName::Rows};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Pins, lower};
use tessera_rule_cases::testing::cuda::{
    assert_close, cuda_gb10, gpu_out, opt_bf16_x, ref_out, step_text, with_knobs,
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
    let mut rng = Noise(79);
    let live = live_cuda(true);
    for (ns, scales, siblings) in [
        (&[256u64, 64, 64, 256][..], &[0.0f32; 4][..], 3),
        (&[256, 256], &[0.002, 0.002], 1),
        (&[256, 256], &[0.002, 0.003], 0),
        (&[255, 256], &[0.0, 0.0], 0),
    ] {
        check_multi_projs(
            ns,
            256,
            &[1, 4, 16, 33],
            "1",
            scales,
            siblings,
            &live,
            &mut rng,
        );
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

#[allow(clippy::too_many_arguments)]
fn check_live_parity(
    plan: tessera_lower::Plan,
    reference: &tessera_graph::Graph,
    w: &Tensor,
    m: usize,
    k: usize,
    bf: bool,
    scale: Option<f32>,
    tol: f32,
    tag: &str,
    live: &Option<tessera_lower::Settings>,
    rng: &mut Noise,
) {
    let Some(set) = live else { return };
    let vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
    let xs = [act_in(vec![m, k], &vals, bf)];
    let x = match scale {
        Some(sc) => quant_static(&vals, sc, bf),
        None if bf => BF16_FORM.roundtrip(&vals),
        None => vals,
    };
    let want = ref_out(
        reference,
        std::slice::from_ref(w),
        &[act_in(vec![m, k], &x, false)],
    );
    let got = gpu_out(plan, set, &[w], &xs);
    assert_close(&want, &got, 0.9999, tol, tag);
}

fn check_prefill_multi(ms: &[u64], live: &Option<tessera_lower::Settings>, rng: &mut Noise) {
    check_multi_projs(&[256, 128, 128, 256], 192, ms, "1", &[0.0; 4], 3, live, rng);
    check_multi_projs(&[256, 256], 192, ms, "1", &[0.002, 0.002], 1, live, rng);
}

#[test]
fn sm121_fast_paths() {
    for src in [
        include_str!("../src/nvfp4.cu"),
        include_str!("../src/nvfp4_common.cuh"),
        include_str!("../src/nvfp4_mma.cuh"),
        include_str!("../src/nvfp4_pack.cuh"),
        include_str!("../src/nvfp4_a4.cuh"),
    ] {
        assert_eq!(
            tessera_lower::module::bare_bounds(src, tessera_device::Backend::Cuda),
            0
        );
    }
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(1217);
    // Exercise sm_121a BF16-TC MMA modes with a4=1 enabled.
    for (n, k) in [(17usize, 64usize), (267, 576)] {
        let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, 129)], k as u64, n as u64);
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            let mut d = common::make_dev("sm_121", pins, "1", false);
            d.knobs.parse("nvfp4_route:mma_rows=1").unwrap();
            for m in [1usize, 16, 17, 48, 49, 64, 65, 129] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
                assert_eq!(plan.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
                check_live_parity(
                    plan,
                    &reference,
                    &w,
                    m,
                    k,
                    bf,
                    None,
                    0.025,
                    "nvfp4_sm121_mma",
                    &live,
                    &mut rng,
                );
            }
        }
    }
    // Single-chunk K=64 and odd N=267 across small-M and prefill.
    {
        let (n, k) = (267usize, 64usize);
        let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, 256)], k as u64, n as u64);
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), 0.002);
            let d = common::make_dev("sm_121", pins, "1", false);
            for m in [16usize, 33, 64, 129, 256] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
                assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_pack");
                check_live_parity(
                    plan,
                    &reference,
                    &w,
                    m,
                    k,
                    bf,
                    Some(0.002),
                    if bf { 0.025 } else { 1e-4 },
                    "nvfp4_sm121_a4",
                    &live,
                    &mut rng,
                );
            }
        }
    }
    // Bit-exact multi=1 vs multi=0 at M=64 and M=128.
    check_prefill_multi(&[64, 128], &live, &mut rng);
}

#[test]
fn sm121_w2a_prefill() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(202612);

    // A4M64, A4Pf, MmaM64, and MmaPfTiled parity on odd N=267.
    for k in [192usize, 576] {
        let n = 267usize;
        let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, 260)], k as u64, n as u64);
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins_mma = Pins::default().pin("w", nv);
            if bf {
                pins_mma = pins_mma.outputs(BF16_FORM);
            }
            let mut pins_a4 = pins_mma.clone();
            std::sync::Arc::make_mut(&mut pins_a4.input_scales).insert("w".into(), 0.002);
            let d_a4 = common::make_dev("sm_121", pins_a4, "1", false);
            for m in [1usize, 16, 33, 48, 64, 65, 128, 256, 260] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d_a4).unwrap();
                assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_pack");
                let want_pack = if m <= 64 {
                    "tessera_nvfp4_pack"
                } else {
                    "tessera_nvfp4_pack_tiled"
                };
                assert_eq!(plan.steps[0].kernel.source().entry(), want_pack);
                assert_eq!(plan.steps[1].kernel.source().entry(), "tessera_nvfp4_a4");
                if m > 64 {
                    assert_eq!(plan.steps[1].kernel.needs().dynamic_shared, 84_096);
                }
                check_live_parity(
                    plan,
                    &reference,
                    &w,
                    m,
                    k,
                    bf,
                    Some(0.002),
                    if bf { 0.025 } else { 1e-4 },
                    "nvfp4_w2a_a4",
                    &live,
                    &mut rng,
                );
            }
            let d_mma = common::make_dev("sm_121", pins_mma, "1", false);
            for m in [33usize, 48, 64, 256, 260] {
                let plan = lower(&g, 0, &[(Rows, m as u64)], &d_mma).unwrap();
                if m >= 256 {
                    assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_pack");
                    assert_eq!(
                        plan.steps[0].kernel.source().entry(),
                        "tessera_nvfp4_pack_bf16"
                    );
                    assert_eq!(plan.steps[1].kernel.source().entry(), "tessera_nvfp4_mma");
                } else {
                    assert_eq!(plan.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
                }
                check_live_parity(
                    plan,
                    &reference,
                    &w,
                    m,
                    k,
                    bf,
                    None,
                    0.025,
                    "nvfp4_w2a_mma_tiled",
                    &live,
                    &mut rng,
                );
            }
        }
    }

    // Bit-exact multi=1 vs multi=0 at M=260.
    check_prefill_multi(&[260], &live, &mut rng);
}

#[test]
fn sm121_dyn_a4() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(90210);

    // a4=2 activates on Blackwell uncalibrated M >= 65.
    let g_route = linear(&[Dim::bounded(Rows, 260)], 192, 256);
    let pins_uncal = Pins::default().pin("w", nv);
    for (arch, a4, rows, want0, want1) in [
        ("sm_121", "2", 64u64, "tessera_nvfp4_mma", None),
        (
            "sm_121",
            "2",
            128,
            "tessera_nvfp4_pack_dyn",
            Some("tessera_nvfp4_a4"),
        ),
        ("sm_121", "1", 256, "tessera_nvfp4_pack_bf16", None),
        ("sm_120", "2", 64, "tessera_nvfp4_mma", None),
        (
            "sm_120",
            "2",
            256,
            "tessera_nvfp4_pack_dyn",
            Some("tessera_nvfp4_a4"),
        ),
        ("sm_90", "2", 256, "tessera_nvfp4_mma", None),
    ] {
        let dev = common::make_dev(arch, pins_uncal.clone(), a4, false);
        let plan = lower(&g_route, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps[0].kernel.source().entry(), want0);
        if let Some(w1) = want1 {
            assert_eq!(plan.steps[1].kernel.source().entry(), w1);
        }
    }

    // Live parity on 1-pass SMEM and 2-pass K=8256 fallback.
    for (m, n, k) in [
        (128usize, 267usize, 192usize),
        (260, 267, 192),
        (130, 144, 8256),
    ] {
        let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, m as u64)], k as u64, n as u64);
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            let mut d = Device::default()
                .on(cuda_gb10("sm_121"))
                .pinned(pins)
                .favoring("cuda_nvfp4_mm")
                .with_compute(Compute::Bf16);
            d.knobs.parse("nvfp4:a4=2").unwrap();
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(
                plan.steps[0].kernel.source().entry(),
                "tessera_nvfp4_pack_dyn"
            );
            assert_eq!(plan.steps[1].kernel.source().entry(), "tessera_nvfp4_a4");
            let Some(set) = &live else { continue };
            let vals = edge_rows(&mut rng, m, k);
            let xs = [act_in(vec![m, k], &vals, bf)];
            let x_in = if bf { BF16_FORM.roundtrip(&vals) } else { vals };
            let x_q = quant_dyn_rows(&x_in, m, k, false);
            let want_q = ref_out(
                &reference,
                std::slice::from_ref(&w),
                &[act_in(vec![m, k], &x_q, false)],
            );
            let want_exact = ref_out(
                &reference,
                std::slice::from_ref(&w),
                &[act_in(vec![m, k], &x_in, false)],
            );
            let got = gpu_out(plan, set, &[&w], &xs);
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(got[0..n].iter().all(|&v| v == 0.0));
            assert!(got[n..2 * n].iter().all(|&v| v == 0.0));
            assert_close(
                &want_q,
                &got,
                0.9999,
                if bf { 0.5 } else { 5e-3 },
                "nvfp4_w2a_dyn_a4_quant",
            );
            assert_close(&want_exact, &got, 0.99, 25.0, "nvfp4_w2a_dyn_a4_exact");
        }
    }

    // Bit-exact multi=1 vs multi=0 for dyn A4 at M=260.
    check_multi_projs(
        &[256, 128, 128, 256],
        192,
        &[260],
        "2",
        &[0.0; 4],
        3,
        &live,
        &mut rng,
    );
}

#[test]
fn sm121_w3b_parity() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(0x73B1_4A09);

    for (m, n, k, want_a4_mode, want_a4_smem) in [
        (1usize, 17usize, 64usize, "#define NV4_MODE 1", 28_160usize),
        (16, 33, 1088, "#define NV4_MODE 1", 28_160),
        (17, 33, 192, "#define NV4_MODE 2", 28_160),
        (24, 65, 1088, "#define NV4_MODE 2", 28_160),
        (32, 33, 1088, "#define NV4_MODE 2", 28_160),
        (33, 65, 576, "#define NV4_MODE 6", 37_888),
        (64, 65, 192, "#define NV4_MODE 6", 37_888),
    ] {
        let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, m as u64)], k as u64, n as u64);
        let vals: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
        for bf in [false, true] {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            let scale = 0.002f32;
            let mut pins_a4 = pins.clone();
            std::sync::Arc::make_mut(&mut pins_a4.input_scales).insert("w".into(), scale);
            let mut d = Device::default()
                .on(cuda_gb10("sm_121"))
                .pinned(pins_a4)
                .favoring("cuda_nvfp4_mm")
                .with_compute(Compute::Bf16);
            d.knobs.parse("nvfp4:a4=1").unwrap();
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            let a4_step = plan
                .steps
                .iter()
                .find(|s| s.kernel.source().entry() == "tessera_nvfp4_a4")
                .expect("expected tessera_nvfp4_a4");
            assert!(
                step_text(a4_step).contains(want_a4_mode),
                "m={m} missing {want_a4_mode}"
            );
            assert_eq!(a4_step.kernel.needs().group_bytes, want_a4_smem);
            if let Some(set) = &live {
                let xs = [act_in(vec![m, k], &vals, bf)];
                let x_q = quant_static(&vals, scale, bf);
                let want = ref_out(
                    &reference,
                    std::slice::from_ref(&w),
                    &[act_in(vec![m, k], &x_q, false)],
                );
                let got = gpu_out(plan, set, &[&w], &xs);
                assert_close(
                    &want,
                    &got,
                    0.9999,
                    if bf { 0.5 } else { 5e-3 },
                    "w3b_a4_parity",
                );
            }

            let mut dm = Device::default()
                .on(cuda_gb10("sm_121"))
                .pinned(pins)
                .favoring("cuda_nvfp4_mm")
                .with_compute(Compute::Bf16);
            dm.knobs.parse("nvfp4_route:mma_rows=1").unwrap();
            let plan_m = lower(&g, 0, &[(Rows, m as u64)], &dm).unwrap();
            assert_eq!(plan_m.steps[0].kernel.source().entry(), "tessera_nvfp4_mma");
            if let Some(set) = &live {
                let xs = [act_in(vec![m, k], &vals, bf)];
                let x_in = if bf {
                    BF16_FORM.roundtrip(&vals)
                } else {
                    vals.clone()
                };
                let want = ref_out(
                    &reference,
                    std::slice::from_ref(&w),
                    &[act_in(vec![m, k], &x_in, false)],
                );
                let got = gpu_out(plan_m, set, &[&w], &xs);
                assert_close(
                    &want,
                    &got,
                    0.9999,
                    if bf { 0.5 } else { 0.1 },
                    "w3b_mma_parity",
                );
            }
        }
    }

    check_multi_projs(
        &[64, 96, 32],
        1088,
        &[16, 24, 48],
        "1",
        &[0.002; 3],
        2,
        &live,
        &mut rng,
    );
}

#[test]
fn sm120_fast_modes() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(0x5120_4A09);

    for arch in ["sm_120", "sm_120a"] {
        let g = opt_bf16_x(linear(&[Dim::bounded(Rows, 260)], 192, 267), true);
        let mut pins_a4 = Pins::default().pin("w", nv).outputs(BF16_FORM);
        std::sync::Arc::make_mut(&mut pins_a4.input_scales).insert("w".into(), 0.002);
        let d_a4 = common::make_dev(arch, pins_a4, "1", false);
        for (m, want_pack, want_mode, want_smem, want_dyn) in [
            (
                1usize,
                "tessera_nvfp4_pack",
                "#define NV4_MODE 1",
                28_160usize,
                0usize,
            ),
            (16, "tessera_nvfp4_pack", "#define NV4_MODE 1", 28_160, 0),
            (32, "tessera_nvfp4_pack", "#define NV4_MODE 2", 28_160, 0),
            (64, "tessera_nvfp4_pack", "#define NV4_MODE 6", 37_888, 0),
            (
                128,
                "tessera_nvfp4_pack_tiled",
                "#define NV4_MODE 3",
                0,
                84_096,
            ),
        ] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d_a4).unwrap();
            assert_eq!(plan.steps[0].kernel.source().entry(), want_pack);
            assert_eq!(plan.steps[1].kernel.source().entry(), "tessera_nvfp4_a4");
            assert!(step_text(&plan.steps[1]).contains(want_mode));
            assert_eq!(plan.steps[1].kernel.needs().group_bytes, want_smem);
            assert_eq!(plan.steps[1].kernel.needs().dynamic_shared, want_dyn);
        }

        let pins_uncal = Pins::default().pin("w", nv).outputs(BF16_FORM);
        let mut d_mma = common::make_dev(arch, pins_uncal.clone(), "1", false);
        d_mma.knobs.parse("nvfp4_route:mma_rows=1").unwrap();
        for (m, want_mode, tiled_bf16) in [
            (1usize, "#define NV4_MODE 1", false),
            (16, "#define NV4_MODE 1", false),
            (32, "#define NV4_MODE 2", false),
            (64, "#define NV4_MODE 3", false),
            (128, "#define NV4_MODE 4", false),
            (256, "#define NV4_MODE 5", true),
        ] {
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d_mma).unwrap();
            let mm_step = if tiled_bf16 {
                assert_eq!(
                    plan.steps[0].kernel.source().entry(),
                    "tessera_nvfp4_pack_bf16"
                );
                &plan.steps[1]
            } else {
                &plan.steps[0]
            };
            assert_eq!(mm_step.kernel.source().entry(), "tessera_nvfp4_mma");
            assert!(step_text(mm_step).contains(want_mode));
        }

        let d_dyn = common::make_dev(arch, pins_uncal, "2", false);
        let p_dyn = lower(&g, 0, &[(Rows, 128)], &d_dyn).unwrap();
        assert_eq!(
            p_dyn.steps[0].kernel.source().entry(),
            "tessera_nvfp4_pack_dyn"
        );
        assert_eq!(p_dyn.steps[1].kernel.source().entry(), "tessera_nvfp4_a4");
        assert!(step_text(&p_dyn.steps[1]).contains("#define NV4_MODE 3"));
    }

    // Live parity on sm_120 across A4, MMA, and dyn A4.
    let (n, k) = (267usize, 192usize);
    let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);
    let reference = linear(&[Dim::bounded(Rows, 260)], k as u64, n as u64);
    let g = opt_bf16_x(reference.clone(), true);
    let mut pins_a4 = Pins::default().pin("w", nv).outputs(BF16_FORM);
    std::sync::Arc::make_mut(&mut pins_a4.input_scales).insert("w".into(), 0.002);
    let d_a4 = common::make_dev("sm_120", pins_a4, "1", false);
    for m in [16usize, 32, 64, 128] {
        let plan = lower(&g, 0, &[(Rows, m as u64)], &d_a4).unwrap();
        check_live_parity(
            plan,
            &reference,
            &w,
            m,
            k,
            true,
            Some(0.002),
            0.25,
            "sm120_a4",
            &live,
            &mut rng,
        );
    }
    let pins_uncal = Pins::default().pin("w", nv).outputs(BF16_FORM);
    let mut d_mma = common::make_dev("sm_120", pins_uncal, "1", false);
    d_mma.knobs.parse("nvfp4_route:mma_rows=1").unwrap();
    for m in [16usize, 64, 256] {
        let plan = lower(&g, 0, &[(Rows, m as u64)], &d_mma).unwrap();
        check_live_parity(
            plan,
            &reference,
            &w,
            m,
            k,
            true,
            None,
            0.25,
            "sm120_mma",
            &live,
            &mut rng,
        );
    }
}
