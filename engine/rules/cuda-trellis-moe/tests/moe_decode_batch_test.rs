//! High-batch sm_121 dispatch and multi-tile keep_l2 CUDA parity tests.

mod common;

use common::{plan_entries, set_dec};
use tessera_cuda_trellis_moe as _;
use tessera_interp::{Tensor, run};
use tessera_lower::{Compute, Plan};
use tessera_rule_cases::testing::trellis::{
    MoeFix, fill_f32, first_out, gb10, has_def, live_cuda, low, moe_dev, moe_graph, moe_spec, sm120,
};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32};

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

#[test]
fn sm121_k4p5_tma_rpe() {
    let (p121, p120) = (gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9));
    let g = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    let form = "trellis_k4p5_pmul1x_f16";
    let dev = moe_dev(&p121, Compute::Bf16, form, true);
    let has = |p: &Plan, r| p.steps.iter().any(|s| s.rule == r);
    let (pf, dec) = ("picked_trellis_moe_prefill", "picked_trellis_decode");
    // bm=64 k4p5 on sm_121 uses static half-block 1D TMA.
    let p_big = low(&g, 4096, &dev);
    for (entry, step) in [
        ("pf_fc1_k4p5", "picked_trellis_pf_fc1"),
        ("pf_dn2_k4p5", "picked_trellis_pf_down"),
    ] {
        assert!(has_def(&p_big, entry, "#define PF_W_TMA 1"), "{entry}");
        assert!(!has_def(&p_big, entry, "#define PF_DYN_SMEM 1"), "{entry}");
        let n = p_big
            .steps
            .iter()
            .find(|s| s.kernel.name() == step)
            .unwrap()
            .kernel
            .needs();
        assert_eq!(n.dynamic_shared, 0);
        assert!(n.group_bytes <= 49_152, "{step} smem={}", n.group_bytes);
    }
    let mut d_off = dev.clone();
    d_off
        .knobs
        .set("picked_trellis_moe_prefill:w_tma", 0)
        .unwrap();
    let p_off = low(&g, 4096, &d_off);
    assert!(!has_def(&p_off, "pf_fc1_k4p5", "#define PF_W_TMA 1"));
    assert!(!has_def(&p_off, "pf_dn2_k4p5", "#define PF_W_TMA 1"));
    let mut d120 = moe_dev(&p120, Compute::Bf16, form, true);
    d120.knobs
        .set("picked_trellis_moe_prefill:w_tma", 1)
        .unwrap();
    let p120_on = low(&g, 4096, &d120);
    assert!(has_def(&p120_on, "pf_fc1_k4p5", "#define PF_W_TMA 1"));
    assert!(!has_def(&p120_on, "pf_fc1_k4p5", "#define PF_DYN_SMEM 1"));
    // Default rpe=2 switches at rows=64 with 3-CTA bm=16 prefill.
    assert!(plan_entries(&low(&g, 63, &dev)).contains(&"dec_fc1_gu_k4p5_pmul1x_f16_v3"));
    let p64 = low(&g, 64, &dev);
    assert!(has(&p64, pf) && !has(&p64, dec));
    assert!(has_def(&p64, "pf_fc1_k4p5", "#define PF_FC1_BLK 3"));
    assert!(has_def(&p64, "pf_dn2_k4p5", "#define PF_DOWN_BLK 3"));
    // Raising min_rows_per_expert_f16 extends decode without a dead zone.
    let mut d_rpe4 = dev.clone();
    d_rpe4
        .knobs
        .set("picked_trellis_moe_prefill:min_rows_per_expert_f16", 4)
        .unwrap();
    for m in [64u64, 127] {
        let p = low(&g, m, &d_rpe4);
        assert!(has(&p, dec) && !has(&p, pf), "m={m}");
    }
    assert!(has(&low(&g, 128, &d_rpe4), pf));
    // MX8 chains ignore the F16-only decode and prefill rpe knobs.
    let mut d_mx8 = moe_dev(&p121, Compute::Bf16, "trellis_k4_mul1", true);
    d_mx8
        .knobs
        .set("picked_trellis_moe_prefill:min_rows_per_expert_f16", 4)
        .unwrap();
    d_mx8
        .knobs
        .set("picked_trellis_decode:max_rows_per_expert_f16", 4)
        .unwrap();
    assert!(has(&low(&g, 64, &d_mx8), pf) && !has(&low(&g, 64, &d_mx8), dec));
}

#[test]
fn sm121_k4_prefill_tma() {
    use tessera_lower::Arg;
    let (p121, p120) = (gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9));
    let g = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    let prep_keep_l2 = |p: &Plan| -> bool {
        let s = p
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_pf_prep2_f16")
            .unwrap();
        let launches = s.kernel.launches(s);
        match launches[0].args.last().unwrap() {
            Arg::Value(b) => (u32::from_le_bytes(b[..4].try_into().unwrap()) & (1 << 8)) != 0,
            _ => panic!("expected flags Arg::Value"),
        }
    };
    for (form, book) in [
        ("trellis_k4_pmul1x_f16", 3usize),
        ("trellis_k4_mul1_f16", 5usize),
    ] {
        let d121 = moe_dev(&p121, Compute::Bf16, form, true);
        let d120 = moe_dev(&p120, Compute::Bf16, form, true);
        // Small rows keep L2 prep on sm_121.
        let p64 = low(&g, 64, &d121);
        assert!(has_def(
            &p64,
            "pf_fc1_k2",
            &format!("#define PF_K2_BOOK {book}")
        ));
        assert!(has_def(&p64, "pf_fc1_k2", "#define PF_K2_BITS 8"));
        assert!(has_def(&p64, "pf_fc1_k2", "#define PF_W_TMA 1"));
        assert!(has_def(&p64, "pf_fc1_k2", "#define PF_BM 16"));
        assert!(has_def(&p64, "pf_fc1_k2", "#define PF_FC1_BLK 3"));
        assert!(has_def(&p64, "pf_dn2_k2", "#define PF_DOWN_BLK 3"));
        assert!(prep_keep_l2(&p64), "{form} sm_121 rows=64 keep_l2");
        assert!(!prep_keep_l2(&low(&g, 64, &d120)), "{form} sm_120 keep_l2");
        // Larger rows stream prep and switch to bm=32/64 TMA.
        let p512 = low(&g, 512, &d121);
        assert!(has_def(&p512, "pf_fc1_k2", "#define PF_BM 32"));
        assert!(has_def(&p512, "pf_fc1_k2", "#define PF_W_TMA 1"));
        assert!(!prep_keep_l2(&p512), "{form} sm_121 rows=512 stream");
        let p2k = low(&g, 2048, &d121);
        assert!(has_def(&p2k, "pf_fc1_k2", "#define PF_DYN_SMEM 1"));
        assert!(!prep_keep_l2(&p2k), "{form} sm_121 rows=2048 stream");
        let fc1_n = p2k
            .steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_pf_fc1")
            .unwrap()
            .kernel
            .needs();
        assert_eq!(fc1_n.dynamic_shared, 49_168);
        assert!(fc1_n.group_bytes + fc1_n.dynamic_shared <= 50_688);
    }
}
