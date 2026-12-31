//! Persistent warp-specialized Blackwell NVFP4 large-M GEMM tests.

mod common;

use common::{
    edge_rows, live_cuda, logits_port, make_dev, quant_dyn_rows, quant_static, run_plan,
    set_bf16_inputs,
};
use tessera_cuda_matmul as _;
use tessera_device_linear as _;
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::Rows, Graph, PathSeg, TensorType};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, named};
use tessera_lower::{Pins, Settings, lower};
use tessera_rule_cases::testing::cuda::{
    assert_close, gpu_out, opt_bf16_x, ref_out, step_text, with_knobs,
};
use tessera_rule_cases::testing::linear::{pin_projs, prefix_def, proj_graph, rand_tensor};
use tessera_rule_cases::testing::picked::act_in;
use tessera_testkit::{Noise, graphs::linear};
use tessera_trace::{EntryKind, Linear, Model, Role};

fn glu_mm_graph(max_m: u64, k: u64, n: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let g_port = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k.into()],
        DType::F32,
    ));
    let v_port = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k.into()],
        DType::F32,
    ));
    let [gate, val] = m.entry(EntryKind::Forward, [g_port, v_port]);
    let w = Linear::of(m.weight(
        &[PathSeg::Field("w".into())],
        TensorType::new(vec![DimExpr::from(n), k.into()], DType::F32),
    ));
    let y = val.mul(&gate.act(Act::Silu)).matmul(&w);
    m.finish([(Role::Logits, &y)])
}

#[test]
fn arch_routing() {
    let nv = named("nvfp4").unwrap();
    let mut pins_cal = Pins::default().pin("w", nv).outputs(BF16_FORM);
    std::sync::Arc::make_mut(&mut pins_cal.input_scales).insert("w".into(), 0.002);
    let pins_uncal = Pins::default().pin("w", nv).outputs(BF16_FORM);

    // Verify tail (65..=256) vs large-M (>256) selection on sm_121.
    let g_std = opt_bf16_x(linear(&[Dim::bounded(Rows, 2048)], 6656, 2048), true);
    for (a4, pins, want_pack) in [
        ("1", pins_cal.clone(), "tessera_nvfp4_pack_tiled"),
        ("2", pins_uncal.clone(), "tessera_nvfp4_pack_dyn"),
    ] {
        let d = make_dev("sm_121", pins, a4, false);
        for (m, want_entry, want_smem, want_sw) in [
            (65u64, "tessera_nvfp4_tail_128x64", 47_232usize, "1"),
            (126, "tessera_nvfp4_tail_128x64", 47_232, "1"),
            (128, "tessera_nvfp4_tail_128x64", 47_232, "1"),
            (256, "tessera_nvfp4_tail_128x64", 47_232, "1"),
            (2048, "tessera_nvfp4_large_m", 90_752, "0"),
        ] {
            let p = lower(&g_std, 0, &[(Rows, m)], &d).unwrap();
            assert_eq!(p.steps[0].kernel.source().entry(), want_pack);
            assert_eq!(p.steps[1].kernel.name(), "cuda_nvfp4_large_m");
            assert_eq!(p.steps[1].kernel.source().entry(), want_entry);
            assert_eq!(p.steps[1].kernel.needs().dynamic_shared, want_smem);
            assert_eq!(
                prefix_def(step_text(&p.steps[1]), "NV4LM_STREAM_W").as_deref(),
                Some(want_sw)
            );
        }
        // M=64 stays off large-M.
        let p64 = lower(&g_std, 0, &[(Rows, 64)], &d).unwrap();
        assert!(
            p64.steps
                .iter()
                .all(|s| s.kernel.name() != "cuda_nvfp4_large_m")
        );
    }

    // Small-L2 streaming selects STREAM_W=1 at M<=2048 and 0 at M=4096.
    let g_down = opt_bf16_x(linear(&[Dim::bounded(Rows, 4096)], 19968, 2048), true);
    let d121 = make_dev("sm_121", pins_cal.clone(), "1", false);
    let p2048 = lower(&g_down, 0, &[(Rows, 2048)], &d121).unwrap();
    assert_eq!(p2048.steps[1].kernel.name(), "cuda_nvfp4_large_m");
    assert_eq!(p2048.steps[1].kernel.needs().dynamic_shared, 94_336);
    assert_eq!(
        prefix_def(step_text(&p2048.steps[1]), "NV4LM_STREAM_W").as_deref(),
        Some("1")
    );
    let p4096 = lower(&g_down, 0, &[(Rows, 4096)], &d121).unwrap();
    assert_eq!(p4096.steps[1].kernel.name(), "cuda_nvfp4_large_m");
    assert_eq!(p4096.steps[1].kernel.needs().dynamic_shared, 90_752);
    assert_eq!(
        prefix_def(step_text(&p4096.steps[1]), "NV4LM_STREAM_W").as_deref(),
        Some("0")
    );

    // Both calibrated (a4=1) and dyn_a4 (a4=2) activate large-M on sm_120.
    let d120_cal = make_dev("sm_120", pins_cal.clone(), "1", false);
    let p120 = lower(&g_std, 0, &[(Rows, 2048)], &d120_cal).unwrap();
    assert_eq!(
        p120.steps[0].kernel.source().entry(),
        "tessera_nvfp4_pack_tiled"
    );
    assert_eq!(p120.steps[1].kernel.name(), "cuda_nvfp4_large_m");
    assert_eq!(
        p120.steps[1].kernel.source().entry(),
        "tessera_nvfp4_large_m"
    );

    let d120_uncal = make_dev("sm_120", pins_uncal.clone(), "2", false);
    let p120_u = lower(&g_std, 0, &[(Rows, 2048)], &d120_uncal).unwrap();
    assert_eq!(
        p120_u.steps[0].kernel.source().entry(),
        "tessera_nvfp4_pack_dyn"
    );
    assert_eq!(p120_u.steps[1].kernel.name(), "cuda_nvfp4_large_m");
    assert_eq!(
        p120_u.steps[1].kernel.source().entry(),
        "tessera_nvfp4_large_m"
    );
    let p120_tail = lower(&g_std, 0, &[(Rows, 128)], &d120_uncal).unwrap();
    assert_eq!(
        p120_tail.steps[0].kernel.source().entry(),
        "tessera_nvfp4_pack_dyn"
    );
    assert_eq!(
        p120_tail.steps[1].kernel.source().entry(),
        "tessera_nvfp4_tail_128x64"
    );

    // Non-Blackwell (sm_90) never selects cuda_nvfp4_large_m.
    for (pins, a4) in [(pins_cal, "1"), (pins_uncal, "2")] {
        let d90 = make_dev("sm_90", pins, a4, false);
        let p90 = lower(&g_std, 0, &[(Rows, 2048)], &d90).unwrap();
        assert!(
            p90.steps
                .iter()
                .all(|s| s.kernel.name() != "cuda_nvfp4_large_m")
        );
    }
}

fn check_lm_parity(
    cases: &[(usize, usize, usize, &str)],
    static_scale: Option<f32>,
    live: &Option<Settings>,
    rng: &mut Noise,
) {
    let nv = named("nvfp4").unwrap();
    let (a4, want_pack) = if static_scale.is_some() {
        ("1", "tessera_nvfp4_pack_tiled")
    } else {
        ("2", "tessera_nvfp4_pack_dyn")
    };
    for &(m, n, k, expect_stream) in cases {
        let w = rand_tensor(rng, vec![n, k], 0.125, nv);
        let reference = linear(&[Dim::bounded(Rows, m as u64)], k as u64, n as u64);
        let bfs: &[bool] = if k >= 12288 { &[true] } else { &[false, true] };
        for &bf in bfs {
            let g = opt_bf16_x(reference.clone(), bf);
            let mut pins = Pins::default().pin("w", nv);
            if bf {
                pins = pins.outputs(BF16_FORM);
            }
            if let Some(sc) = static_scale {
                std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), sc);
            }
            let d = make_dev("sm_121", pins, a4, false);
            let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
            assert_eq!(plan.steps[0].kernel.source().entry(), want_pack);
            assert_eq!(plan.steps[1].kernel.name(), "cuda_nvfp4_large_m");
            assert_eq!(
                prefix_def(step_text(&plan.steps[1]), "NV4LM_STREAM_W").as_deref(),
                Some(expect_stream)
            );
            let Some(set) = live else { continue };
            let vals = if static_scale.is_some() {
                (0..m * k).map(|_| rng.draw()).collect()
            } else {
                edge_rows(rng, m, k)
            };
            let xs = [act_in(vec![m, k], &vals, bf)];
            let x_q = match static_scale {
                Some(sc) => quant_static(&vals, sc, bf),
                None => quant_dyn_rows(&vals, m, k, bf),
            };
            let want = ref_out(
                &reference,
                std::slice::from_ref(&w),
                &[act_in(vec![m, k], &x_q, false)],
            );
            let got = gpu_out(plan, set, &[&w], &xs);
            assert!(got.iter().all(|v| v.is_finite()));
            if static_scale.is_some() {
                assert_close(
                    &want,
                    &got,
                    0.9999,
                    if bf { 0.25 } else { 1e-4 },
                    "lm_static",
                );
            } else {
                assert!(got[0..n].iter().all(|&v| v == 0.0));
                assert!(got[n..2 * n].iter().all(|&v| v == 0.0));
                assert_close(
                    &want[3 * n..],
                    &got[3 * n..],
                    0.9999,
                    if bf { 0.5 } else { 5e-3 },
                    "lm_dyn_norm",
                );
                assert_close(
                    &want,
                    &got,
                    if bf { 0.9995 } else { 0.9999 },
                    if bf { 1.0 } else { 5e-3 },
                    "lm_dyn_all",
                );
            }
        }
    }
}

#[test]
fn static_a4_parity() {
    let live = live_cuda(true);
    let mut rng = Noise(4041);
    // Odd M/N, K=64/192 tails, BF16/F32 outputs, and STREAM_W=1.
    check_lm_parity(
        &[
            (126, 2055, 192, "1"),
            (130, 2055, 64, "1"),
            (260, 2055, 192, "0"),
            (512, 2048, 512, "0"),
            (260, 2048, 12288, "1"),
        ],
        Some(0.002),
        &live,
        &mut rng,
    );
}

#[test]
fn dyn_a4_parity() {
    let live = live_cuda(true);
    let mut rng = Noise(4042);
    check_lm_parity(
        &[
            (130, 2055, 192, "1"),
            (260, 2048, 512, "0"),
            (128, 2048, 12288, "1"),
            (126, 2055, 192, "1"),
        ],
        None,
        &live,
        &mut rng,
    );
}

#[test]
fn multi_proj_exact() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(4043);

    for (ns, k, m, a4, scales, out_form) in [
        (
            &[1024u64, 1024][..],
            192usize,
            260usize,
            "1",
            &[0.002, 0.002][..],
            BF16_FORM,
        ),
        (&[1024, 1024], 192, 260, "1", &[0.002, 0.002], F32_FORM),
        (&[512, 512, 512, 512], 192, 260, "2", &[0.0; 4], BF16_FORM),
        (&[1024, 1024], 12288, 130, "1", &[0.002, 0.002], BF16_FORM),
    ] {
        let g = proj_graph(ns, k as u64, 0);
        let mut pins = pin_projs(ns.len(), out_form, nv);
        for (i, &v) in scales.iter().enumerate() {
            if v > 0.0 {
                std::sync::Arc::make_mut(&mut pins.input_scales).insert(format!("proj_{i}"), v);
            }
        }
        let base = make_dev("sm_121", pins, a4, false);
        let multi = with_knobs(base.clone(), "nvfp4", &["multi=1"]);
        let at = [(Rows, m as u64)];
        let p_multi = lower(&g, 0, &at, &multi).unwrap();
        let lm: Vec<_> = p_multi
            .steps
            .iter()
            .filter(|s| s.kernel.name() == "cuda_nvfp4_large_m")
            .collect();
        assert_eq!(lm.len(), 1);
        assert_eq!(lm[0].also.len(), ns.len() - 1);
        assert_eq!(
            prefix_def(step_text(lm[0]), "NV4LM_MULTI").as_deref(),
            Some("1")
        );
        let Some(set) = &live else { continue };
        let weights: Vec<_> = ns
            .iter()
            .map(|&n| rand_tensor(&mut rng, vec![n as usize, k], 0.125, nv))
            .collect();
        let input = [rand_tensor(&mut rng, vec![m, k], 1.0, F32_FORM)];
        let ws: Vec<_> = weights.iter().collect();
        let a = gpu_out(lower(&g, 0, &at, &base).unwrap(), set, &ws, &input);
        let b = gpu_out(p_multi, set, &ws, &input);
        assert_eq!(b, a, "multi=1 must be bit-exact with multi=0");
    }
}

#[test]
fn fused_glu_feeds() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(4044);
    let (m, k, n) = (256usize, 256usize, 2048usize);
    let g_ref = glu_mm_graph(m as u64, k as u64, n as u64);
    let g = set_bf16_inputs(g_ref, &[0, 1]);
    let w = rand_tensor(&mut rng, vec![n, k], 0.125, nv);

    for (a4, scale, want_pack) in [
        ("1", Some(0.002f32), "cuda_nvfp4_pack_glu_tiled"),
        ("2", None, "cuda_nvfp4_pack_glu_dyn"),
    ] {
        let mut pins = Pins::default().pin("w", nv).outputs(BF16_FORM);
        if let Some(s) = scale {
            std::sync::Arc::make_mut(&mut pins.input_scales).insert("w".into(), s);
        }
        let d = make_dev("sm_121", pins, a4, false);
        let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
        assert_eq!(plan.steps.len(), 2);
        assert_eq!(plan.steps[0].kernel.name(), want_pack);
        assert_eq!(plan.steps[1].kernel.name(), "cuda_nvfp4_large_m");

        let Some(set) = &live else { continue };
        let gate_v: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
        let val_v: Vec<_> = (0..m * k).map(|_| rng.draw()).collect();
        let xs = [
            act_in(vec![m, k], &gate_v, true),
            act_in(vec![m, k], &val_v, true),
        ];
        let unfused = lower(&g, 0, &[(Rows, m as u64)], &d.clone().without(want_pack)).unwrap();
        assert!(
            unfused
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_nvfp4_pack")
        );
        assert_eq!(
            unfused.steps.last().unwrap().kernel.name(),
            "cuda_nvfp4_large_m"
        );
        let got = gpu_out(plan, set, &[&w], &xs);
        let want = gpu_out(unfused, set, &[&w], &xs);
        assert!(got.iter().all(|v| v.is_finite()));
        assert_close(&want, &got, 0.9999, 0.25, "nvfp4_large_m_fused_glu");
    }
}

fn mlp_glu_graph(
    max_m: u64,
    k_in: u64,
    n_mid: u64,
    n_out: u64,
    sigmoid: bool,
    tap_gate: bool,
) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let x_port = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k_in.into()],
        DType::F32,
    ));
    let [x] = m.entry(EntryKind::Forward, [x_port]);
    let wg = Linear::of(m.weight(
        &[PathSeg::Field("w_gate".into())],
        TensorType::new(vec![DimExpr::from(n_mid), k_in.into()], DType::F32),
    ));
    let wu = Linear::of(m.weight(
        &[PathSeg::Field("w_up".into())],
        TensorType::new(vec![DimExpr::from(n_mid), k_in.into()], DType::F32),
    ));
    let wd = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![DimExpr::from(n_out), n_mid.into()], DType::F32),
    ));
    let g = x.matmul(&wg);
    let u = x.matmul(&wu);
    let act = g.act(if sigmoid { Act::Sigmoid } else { Act::Silu });
    let y = u.mul(&act).matmul(&wd);
    let g_out = if tap_gate {
        m.finish([(Role::Logits, &y), (Role::Logits, &g)])
    } else {
        m.finish([(Role::Logits, &y)])
    };
    set_bf16_inputs(g_out, &[0])
}

fn pna_mlp_glu_graph(max_m: u64, k_in: u64, n_mid: u64, n_out: u64) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, max_m)]);
    let br_p = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k_in.into()],
        DType::F32,
    ));
    let res_p = logits_port(TensorType::new(
        vec![DimExpr::from(Rows), k_in.into()],
        DType::F32,
    ));
    let [branch, resid] = m.entry(EntryKind::Forward, [br_p, res_p]);
    let pw = m.weight(
        &[PathSeg::Field("post_w".into())],
        TensorType::new(vec![k_in.into()], DType::F32),
    );
    let nw = m.weight(
        &[PathSeg::Field("next_w".into())],
        TensorType::new(vec![k_in.into()], DType::F32),
    );
    let wg = Linear::of(m.weight(
        &[PathSeg::Field("w_gate".into())],
        TensorType::new(vec![DimExpr::from(n_mid), k_in.into()], DType::F32),
    ));
    let wu = Linear::of(m.weight(
        &[PathSeg::Field("w_up".into())],
        TensorType::new(vec![DimExpr::from(n_mid), k_in.into()], DType::F32),
    ));
    let wd = Linear::of(m.weight(
        &[PathSeg::Field("w_down".into())],
        TensorType::new(vec![DimExpr::from(n_out), n_mid.into()], DType::F32),
    ));
    let r1 = branch.rms(1e-6);
    let out_res = resid.add(&r1.add(&r1.mul(&pw)));
    let r2 = out_res.rms(1e-6);
    let h = r2.add(&r2.mul(&nw));
    let g = h.matmul(&wg);
    let u = h.matmul(&wu);
    let y = u.mul(&g.act(Act::Silu)).matmul(&wd);
    set_bf16_inputs(
        m.finish([(Role::Logits, &y), (Role::Logits, &out_res)]),
        &[0],
    )
}

#[test]
fn glu_pack_tails() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(4045);

    // Static scale, odd K/N tails, and batch invariance.
    let (k_in, n_mid, n_out) = (192usize, 1088usize, 2048usize);
    let g = mlp_glu_graph(512, k_in as u64, n_mid as u64, n_out as u64, false, false);
    let mut pins = Pins::default()
        .pin("w_gate", nv)
        .pin("w_up", nv)
        .pin("w_down", nv)
        .outputs(BF16_FORM);
    {
        let sc = std::sync::Arc::make_mut(&mut pins.input_scales);
        sc.insert("w_gate".into(), 0.002);
        sc.insert("w_up".into(), 0.002);
        sc.insert("w_down".into(), 0.002);
    }
    let d = make_dev("sm_121", pins, "1", true);
    let p260 = lower(&g, 0, &[(Rows, 260)], &d).unwrap();
    assert_eq!(p260.steps.len(), 3);
    assert_eq!(p260.steps[0].kernel.name(), "cuda_nvfp4_pack");
    assert_eq!(p260.steps[1].kernel.name(), "cuda_nvfp4_large_m_glu_pack");
    assert_eq!(p260.steps[1].kernel.needs().dynamic_shared, 99_456);
    assert_eq!(p260.steps[2].kernel.name(), "cuda_nvfp4_large_m");

    // Multi-reader negative guard: tapping gate must NOT fire glu_pack.
    let g_tap = mlp_glu_graph(512, k_in as u64, n_mid as u64, n_out as u64, false, true);
    let p_tap = lower(&g_tap, 0, &[(Rows, 260)], &d).unwrap();
    assert!(
        p_tap
            .steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_nvfp4_large_m_glu_pack")
    );

    if let Some(set) = &live {
        let wg = rand_tensor(&mut rng, vec![n_mid, k_in], 0.125, nv);
        let wu = rand_tensor(&mut rng, vec![n_mid, k_in], 0.125, nv);
        let wd = rand_tensor(&mut rng, vec![n_out, n_mid], 0.125, nv);
        let x260_v: Vec<_> = (0..260 * k_in).map(|_| rng.draw()).collect();
        let x260 = [act_in(vec![260, k_in], &x260_v, true)];
        let x133 = [act_in(vec![133, k_in], &x260_v[..133 * k_in], true)];
        let unfused = lower(
            &g,
            0,
            &[(Rows, 260)],
            &d.clone().without("cuda_nvfp4_large_m_glu_pack"),
        )
        .unwrap();
        assert!(
            unfused
                .steps
                .iter()
                .any(|s| s.kernel.name() == "cuda_nvfp4_pack_glu_tiled")
        );
        let got260 = gpu_out(p260, set, &[&wg, &wu, &wd], &x260);
        let want260 = gpu_out(unfused, set, &[&wg, &wu, &wd], &x260);
        assert!(got260.iter().all(|v| v.is_finite()));
        assert_close(&want260, &got260, 0.9999, 0.25, "glu_pack_static_odd_tail");

        let p133 = lower(&g, 0, &[(Rows, 133)], &d).unwrap();
        assert_eq!(p133.steps[1].kernel.name(), "cuda_nvfp4_large_m_glu_pack");
        let got133 = gpu_out(p133, set, &[&wg, &wu, &wd], &x133);
        assert_eq!(&got260[..133 * n_out], &got133[..]);
    }

    // Dynamic in_scale (a4=2), static out_scale, and Sigmoid.
    let g_sig = mlp_glu_graph(512, 256, 1024, 512, true, false);
    let mut pins_dyn = Pins::default()
        .pin("w_gate", nv)
        .pin("w_up", nv)
        .pin("w_down", nv)
        .outputs(BF16_FORM);
    std::sync::Arc::make_mut(&mut pins_dyn.input_scales).insert("w_down".into(), 0.002);
    let d_dyn = make_dev("sm_121", pins_dyn, "2", true);
    let p_dyn = lower(&g_sig, 0, &[(Rows, 260)], &d_dyn).unwrap();
    assert_eq!(p_dyn.steps.len(), 3);
    assert_eq!(
        p_dyn.steps[0].kernel.source().entry(),
        "tessera_nvfp4_pack_dyn"
    );
    assert_eq!(p_dyn.steps[1].kernel.name(), "cuda_nvfp4_large_m_glu_pack");
    if let Some(set) = &live {
        let wg = rand_tensor(&mut rng, vec![1024, 256], 0.125, nv);
        let wu = rand_tensor(&mut rng, vec![1024, 256], 0.125, nv);
        let wd = rand_tensor(&mut rng, vec![512, 1024], 0.125, nv);
        let xv: Vec<_> = (0..260 * 256).map(|_| rng.draw()).collect();
        let xs = [act_in(vec![260, 256], &xv, true)];
        let unfused = lower(
            &g_sig,
            0,
            &[(Rows, 260)],
            &d_dyn.clone().without("cuda_nvfp4_large_m_glu_pack"),
        )
        .unwrap();
        let got = gpu_out(p_dyn, set, &[&wg, &wu, &wd], &xs);
        let want = gpu_out(unfused, set, &[&wg, &wu, &wd], &xs);
        assert!(got.iter().all(|v| v.is_finite()));
        assert_close(&want, &got, 0.9999, 0.25, "glu_pack_dyn_sigmoid");
    }
}

#[test]
fn pna_glu_resid() {
    let nv = named("nvfp4").unwrap();
    let live = live_cuda(true);
    let mut rng = Noise(4046);
    let (m, k_in, n_mid, n_out) = (260usize, 256usize, 1024usize, 1024usize);
    let g = pna_mlp_glu_graph(512, k_in as u64, n_mid as u64, n_out as u64);
    let mut pins = Pins::default()
        .pin("post_w", BF16_FORM)
        .pin("next_w", BF16_FORM)
        .pin("w_gate", nv)
        .pin("w_up", nv)
        .pin("w_down", nv)
        .outputs(BF16_FORM);
    {
        let sc = std::sync::Arc::make_mut(&mut pins.input_scales);
        sc.insert("w_gate".into(), 0.002);
        sc.insert("w_up".into(), 0.002);
        sc.insert("w_down".into(), 0.002);
    }
    let d = make_dev("sm_121", pins, "1", true);
    let plan = lower(&g, 0, &[(Rows, m as u64)], &d).unwrap();
    assert_eq!(plan.steps.len(), 3);
    assert_eq!(plan.steps[0].kernel.name(), "cuda_nvfp4_pack_pna_tiled");
    assert_eq!(plan.steps[0].also.len(), 1);
    assert_eq!(plan.steps[1].kernel.name(), "cuda_nvfp4_large_m_glu_pack");
    assert_eq!(plan.steps[2].kernel.name(), "cuda_nvfp4_large_m");

    let Some(set) = &live else { return };
    let pw = rand_tensor(&mut rng, vec![k_in], 0.25, BF16_FORM);
    let nw = rand_tensor(&mut rng, vec![k_in], 0.25, BF16_FORM);
    let wg = rand_tensor(&mut rng, vec![n_mid, k_in], 0.125, nv);
    let wu = rand_tensor(&mut rng, vec![n_mid, k_in], 0.125, nv);
    let wd = rand_tensor(&mut rng, vec![n_out, n_mid], 0.125, nv);
    let br_v: Vec<_> = (0..m * k_in).map(|_| rng.draw()).collect();
    let res_v: Vec<_> = (0..m * k_in).map(|_| rng.draw()).collect();
    let ins = [
        act_in(vec![m, k_in], &br_v, true),
        act_in(vec![m, k_in], &res_v, false),
    ];
    let unfused = lower(
        &g,
        0,
        &[(Rows, m as u64)],
        &d.clone().without("cuda_nvfp4_large_m_glu_pack"),
    )
    .unwrap();
    let got = run_plan(plan, set, &[&pw, &nw, &wg, &wu, &wd], &ins);
    let want = run_plan(unfused, set, &[&pw, &nw, &wg, &wu, &wd], &ins);
    assert_eq!(got[1], want[1], "preserved residual must be bit-exact");
    assert!(got[0].iter().all(|v| v.is_finite()));
    assert_close(&want[0], &got[0], 0.9999, 0.25, "pna_glu_pack_down");
}
