//! High-batch sm_121 dispatch and multi-tile keep_l2 CUDA parity tests.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Compute, Device, Plan};
use tessera_rule_cases::testing::trellis::{
    MoeFix, entries, fill_f32, first_out, gb10, live_cuda, low, moe_dev, moe_graph, moe_spec,
};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32};

fn plan_entries(plan: &Plan) -> Vec<&'static str> {
    entries(plan, |rule| rule == "picked_trellis_decode")
}

fn set_dec(d: &mut Device, ks: &[(&str, u64)]) {
    for &(k, v) in ks {
        d.knobs
            .set(&format!("picked_trellis_decode:{k}"), v)
            .unwrap();
    }
}

#[test]
fn sm121_high_batch_dispatch() {
    let plat = gb10();
    let has = |p: &Plan, r| p.steps.iter().any(|s| s.rule == r);
    let (pf, dec) = ("picked_trellis_moe_prefill", "picked_trellis_decode");
    let g_hi = moe_graph(
        moe_spec([384, 6, 5120, 1152], [true, true], None, true),
        None,
    );
    let d_hi = moe_dev(&plat, Compute::Bf16, "trellis_k3_pmul1x_f16", true);
    assert!(plan_entries(&low(&g_hi, 32, &d_hi)).contains(&"dec_fc1_k3_pmul1x_f16_v3"));
    assert!(plan_entries(&low(&g_hi, 48, &d_hi)).contains(&"dec_fc1_gu_k3_pmul1x_f16_v3"));
    assert!(has(&low(&g_hi, 127, &d_hi), dec) && !has(&low(&g_hi, 127, &d_hi), pf));
    assert!(has(&low(&g_hi, 128, &d_hi), pf) && !has(&low(&g_hi, 128, &d_hi), dec));
}

#[test]
fn decode_batch_l2_cuda() {
    // Skewed rows>32 batch checks L2 hint, TMA, and fused_gu.
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(0x4EE9_12C4);
    let cfg = moe_spec([32, 4, 512, 384], [true, true], None, true);
    let g = moe_graph(cfg, None);
    let weights = MoeFix::make(cfg, "trellis_k3_pmul1x_f16", 2, false, [0.5; 3], &mut rng);
    let m = 40usize;
    let x = fill_f32(vec![m, cfg.hidden], 0.5, &mut rng);
    let ids: Vec<u32> = (0..m * 4)
        .map(|i| {
            if i % 4 < 3 {
                ((i / 4 + i % 4) % 4) as u32
            } else {
                (4 + (i / 4) % 28) as u32
            }
        })
        .collect();
    let wts: Vec<f32> = (0..m * 4).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
    let inputs = [
        x,
        Tensor::u32(vec![m, 4], ids),
        Tensor::f32(vec![m, 4], wts),
    ];
    let want = run(&g, &weights.ref_w, 0, &inputs).unwrap()[0]
        .floats()
        .unwrap()
        .to_vec();
    let run_cfg = |ks: &[(&str, u64)]| {
        let mut dev = moe_dev(&platform, Compute::Bf16, "trellis_k3_pmul1x_f16", true);
        dev.knobs.set("picked_trellis:pre_min_rows", 4096).unwrap();
        set_dec(&mut dev, &[("max_rows", 64), ("max_rows_per_expert", 0)]);
        set_dec(&mut dev, ks);
        let plan = low(&g, m as u64, &dev);
        assert!(!plan_entries(&plan).is_empty(), "ks={ks:?}");
        let mut runner = open(plan, &settings).unwrap();
        weights.load_into(&mut *runner);
        first_out(&mut *runner, &inputs)
    };
    let sk1 = run_cfg(&[("fc1_split_k", 1), ("fused_gu_books", 0)]);
    let ev0 = run_cfg(&[("fc1_split_k", 1), ("fused_gu_books", 0), ("evict", 0)]);
    let tma0 = run_cfg(&[("fc1_split_k", 1), ("fused_gu_books", 0), ("tma", 0)]);
    let sk2 = run_cfg(&[("fc1_split_k", 2), ("fused_gu_books", 0)]);
    let gu = run_cfg(&[
        ("fc1_split_k", 1),
        ("fused_gu_books", 1),
        ("fused_gu_min_rows", 1),
        ("fused_gu_min_ctas", 0),
    ]);
    assert_eq!(sk1, ev0, "auto keep_l2 vs evict=0 must be bit-exact");
    for (tag, got) in [("sk1", &sk1), ("tma0", &tma0), ("sk2", &sk2), ("gu", &gu)] {
        assert!(cosine_f32(got, &want) >= 0.999, "{tag} vs ref");
        assert!(cosine_f32(got, &sk1) >= 0.99995, "{tag} vs sk1");
    }
}
