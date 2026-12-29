//! Selection and CUDA parity for mixed pmul1x_f16 and reg_fc1.

mod common;

use common::{plan_entries, set_dec};
use tessera_cuda_trellis_moe as _;
use tessera_interp::{Tensor, run};
use tessera_lower::{Compute, Plan, Source};
use tessera_rule_cases::testing::trellis::{
    MoeFix, fill_f32, first_out, gb10, has_def, live_cuda, low, moe_dev, moe_graph, moe_spec, sm120,
};
use tessera_run::open;
use tessera_testkit::{Noise, cosine_f32, max_abs_diff};

fn smem_of(p: &Plan, e: &str) -> Option<usize> {
    p.steps.iter().find_map(|s| {
        matches!(s.kernel.source(), Source::Fixed { entry, .. } if entry == e)
            .then(|| s.kernel.needs().group_bytes)
    })
}

#[test]
fn mix_pmul1x_selection() {
    let p6000 = sm120("NVIDIA sm_120", 170, 1792e9);
    let g = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    let fc1 = "dec_fc1_pmul1x_f16_v3";
    let chk_fc1 = |p: &Plan, reg: bool, smem: usize, tag: &str| {
        assert_eq!(has_def(p, fc1, "#define DEC_REG_FC1 1"), reg, "{tag}");
        assert_eq!(smem_of(p, fc1), Some(smem), "{tag}");
    };
    let d_def = moe_dev(&p6000, Compute::Bf16, "trellis_mix_pmul1x_f16", true);
    for m in [1u64, 16, 32] {
        let p = low(&g, m, &d_def);
        let want: &[&str] = if m == 1 {
            &[fc1, "dec_down_s_pmul1x_f16_v3"]
        } else {
            &["ptr_group", fc1, "dec_down_s_pmul1x_f16_v3"]
        };
        assert_eq!(plan_entries(&p), want, "m={m}");
        chk_fc1(&p, true, 8_192, &format!("sm120 m={m}"));
        assert_eq!(smem_of(&p, "dec_down_s_pmul1x_f16_v3"), Some(20_480));
    }
    let mut d_off = d_def.clone();
    set_dec(&mut d_off, &[("reg_fc1", 0)]);
    chk_fc1(&low(&g, 1, &d_off), false, 24_576, "sm120 off");
    let mut d121 = d_def.clone();
    d121.platform.arch = "sm_121".into();
    chk_fc1(&low(&g, 1, &d121), true, 8_192, "sm121 m=1");
    for m in [4u64, 8, 16] {
        let p121 = low(&g, m, &d121);
        chk_fc1(&p121, false, 24_592, &format!("sm121 grouped m={m}"));
        assert!(has_def(&p121, fc1, "#define DEC_TMA 1"), "m={m}");
    }
    set_dec(&mut d121, &[("reg_fc1", 1)]);
    chk_fc1(&low(&g, 4, &d121), true, 8_192, "sm121 override");
    let mut d90 = d_def.clone();
    d90.platform.arch = "sm_90".into();
    chk_fc1(&low(&g, 1, &d90), false, 24_576, "sm90");
    // Uniform k4: reg_fc1=2 opt-in, sm_121 reg8 down.
    let mut d_k4 = moe_dev(&p6000, Compute::Bf16, "trellis_k4_pmul1x_f16", true);
    assert_eq!(
        smem_of(&low(&g, 1, &d_k4), "dec_fc1_k4_pmul1x_f16_v3"),
        Some(24_576)
    );
    let mut d_k4_121 = d_k4.clone();
    d_k4_121.platform.arch = "sm_121".into();
    for m in [1u64, 4, 8, 16] {
        let pk4 = low(&g, m, &d_k4_121);
        assert!(
            has_def(&pk4, "dec_down_s_k4_pmul1x_f16_v3", "#define DEC_REG8 1"),
            "sm_121 k4 reg8 m={m}"
        );
        assert_eq!(smem_of(&pk4, "dec_down_s_k4_pmul1x_f16_v3"), Some(8_192));
    }
    set_dec(&mut d_k4, &[("reg_fc1", 2)]);
    assert_eq!(
        smem_of(&low(&g, 1, &d_k4), "dec_fc1_k4_pmul1x_f16_v3"),
        Some(8_192)
    );
}

fn run_cases(
    seed: u64,
    dims: [usize; 4],
    fnames: &[&str],
    ms: &[usize],
    modes: &[&[(&str, u64)]],
    check_extra: bool,
) {
    let Some((settings, platform)) = live_cuda() else {
        return;
    };
    let mut rng = Noise(seed);
    let cfg = moe_spec(dims, [true, true], None, true);
    let g = moe_graph(cfg, None);
    let base_ks = [("max_rows", 64), ("max_rows_per_expert", 0)];
    for &fname in fnames {
        let fix = MoeFix::make(cfg, fname, 1, false, [0.5; 3], &mut rng);
        let eval = |m: usize, inputs: &[Tensor], ks: &[(&str, u64)]| {
            let mut dev = moe_dev(&platform, Compute::Bf16, fname, true);
            dev.knobs.set("picked_trellis:pre_min_rows", 4096).unwrap();
            set_dec(&mut dev, &base_ks);
            set_dec(&mut dev, ks);
            let plan = low(&g, m as u64, &dev);
            assert!(!plan_entries(&plan).is_empty(), "{fname} m={m} ks={ks:?}");
            let mut runner = open(plan, &settings).unwrap();
            fix.load_into(&mut *runner);
            let out = first_out(&mut *runner, inputs);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{fname} m={m} non-finite"
            );
            out
        };
        let sm0 = [
            ("reg_fc1", 0),
            ("fc1_split_k", 1),
            ("fused_gu_min_rows", 999),
        ];
        for &m in ms {
            let k = dims[1];
            let ids: Vec<u32> = (0..m * k).map(|i| ((i * 5 + m) % dims[0]) as u32).collect();
            let wts: Vec<f32> = (0..m * k).map(|i| 0.12 + 0.04 * (i % 5) as f32).collect();
            let inputs = [
                fill_f32(vec![m, cfg.hidden], 0.5, &mut rng),
                Tensor::u32(vec![m, k], ids),
                Tensor::f32(vec![m, k], wts),
            ];
            let want = run(&g, &fix.ref_w, 0, &inputs).unwrap()[0]
                .floats()
                .unwrap()
                .to_vec();
            let smem = eval(m, &inputs, &sm0);
            assert!(cosine_f32(&smem, &want) >= 0.999, "{fname} m={m} smem");
            for &ks in modes {
                let got = eval(m, &inputs, ks);
                assert!(
                    cosine_f32(&got, &want) >= 0.999 && cosine_f32(&got, &smem) >= 0.99995,
                    "{fname} m={m} {ks:?}"
                );
            }
            if check_extra && m == 8 {
                let a = eval(m, &inputs, modes[0]);
                let b = eval(
                    m,
                    &inputs,
                    &[
                        ("reg_fc1", 1),
                        ("fc1_split_k", 1),
                        ("fused_gu_min_rows", 999),
                        ("evict", 0),
                    ],
                );
                assert_eq!(a, b, "{fname} evict=0 vs auto");
            }
        }
        if check_extra {
            let x4 = fill_f32(vec![4, cfg.hidden], 0.5, &mut rng);
            let x1 = Tensor::f32(
                vec![1, cfg.hidden],
                x4.floats().unwrap()[..cfg.hidden].to_vec(),
            );
            let ids4 = [0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 0, 2, 4, 6];
            let wts4: Vec<f32> = (0..16).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
            let in1 = [
                x1,
                Tensor::u32(vec![1, 4], ids4[..4].to_vec()),
                Tensor::f32(vec![1, 4], wts4[..4].to_vec()),
            ];
            let in4 = [
                x4,
                Tensor::u32(vec![4, 4], ids4.to_vec()),
                Tensor::f32(vec![4, 4], wts4),
            ];
            let o1 = eval(1, &in1, modes[0]);
            let o4 = eval(4, &in4, modes[0]);
            assert!(
                max_abs_diff(&o1, &o4[..cfg.hidden]) <= 1e-4,
                "{fname} batch invariance"
            );
        }
    }
}

#[test]
fn mix_pmul1x_reg_cuda() {
    let fnames = [
        "trellis_mix_pmul1x_f16",
        "trellis_k2_pmul1x_f16+trellis_k3_pmul1x_f16",
        "trellis_k3_pmul1x_f16+trellis_k4_pmul1x_f16",
        "trellis_k4_pmul1x_f16+trellis_k2_pmul1x_f16",
    ];
    let c1 = [
        ("reg_fc1", 1),
        ("fc1_split_k", 1),
        ("fused_gu_min_rows", 999),
        ("compact_one", 1),
    ];
    let c0 = [
        ("reg_fc1", 1),
        ("fc1_split_k", 1),
        ("fused_gu_min_rows", 999),
        ("compact_one", 0),
    ];
    let sk2 = [
        ("reg_fc1", 1),
        ("fc1_split_k", 2),
        ("fused_gu_min_rows", 999),
    ];
    run_cases(
        0xB173_50F1,
        [12, 4, 512, 384],
        &fnames,
        &[1, 4, 8, 40],
        &[&c1, &c0, &sk2],
        true,
    );
}

#[test]
fn reg_gu_k4_selection() {
    let (p121, p120) = (
        tessera_rule_cases::testing::trellis::gb10(),
        sm120("NVIDIA RTX PRO 6000", 188, 1792e9),
    );
    let g = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    for (form, entry) in [
        ("trellis_k4_pmul1x_f16", "dec_fc1_gu_k4_pmul1x_f16_v3"),
        ("trellis_k4_mul1_f16", "dec_fc1_gu_k4_mul1_f16_v3"),
    ] {
        let mut d121 = moe_dev(&p121, Compute::Bf16, form, true);
        let p_tma = low(&g, 16, &d121);
        assert!(has_def(&p_tma, entry, "#define DEC_TMA 1"), "{form}");
        assert!(!has_def(&p_tma, entry, "#define DEC_REG_GU 1"), "{form}");
        assert_eq!(smem_of(&p_tma, entry), Some(20_496), "{form}");
        assert!(
            d121.knobs.set("picked_trellis_decode:reg_gu", 2).is_err(),
            "{form}"
        );
        set_dec(&mut d121, &[("reg_gu", 1), ("fc1_gu_min_blocks", 4)]);
        let p_reg = low(&g, 16, &d121);
        assert!(has_def(&p_reg, entry, "#define DEC_REG_GU 1"), "{form}");
        assert!(!has_def(&p_reg, entry, "#define DEC_TMA 1"), "{form}");
        assert!(
            has_def(&p_reg, entry, "#define DEC_FC1_GU_WIDE_BLK 4"),
            "{form}"
        );
        assert_eq!(smem_of(&p_reg, entry), Some(8_256), "{form}");
        let mut d120 = moe_dev(&p120, Compute::Bf16, form, true);
        set_dec(&mut d120, &[("reg_gu", 1)]);
        let p120_reg = low(&g, 16, &d120);
        assert!(has_def(&p120_reg, entry, "#define DEC_REG_GU 1"), "{form}");
        assert_eq!(smem_of(&p120_reg, entry), Some(8_256), "{form}");
    }
    // Non-K2=8 widths ignore reg_gu and stay on TMA.
    for (form, entry) in [
        ("trellis_k3_pmul1x_f16", "dec_fc1_gu_k3_pmul1x_f16_v3"),
        ("trellis_k4p5_pmul1x_f16", "dec_fc1_gu_k4p5_pmul1x_f16_v3"),
    ] {
        let mut d = moe_dev(&p121, Compute::Bf16, form, true);
        set_dec(&mut d, &[("reg_gu", 1)]);
        let p = low(&g, 16, &d);
        assert!(has_def(&p, entry, "#define DEC_TMA 1"), "{form}");
        assert!(!has_def(&p, entry, "#define DEC_REG_GU 1"), "{form}");
        let want_smem = if form.contains("k4p5") {
            22_544
        } else {
            20_496
        };
        assert_eq!(smem_of(&p, entry), Some(want_smem), "{form}");
    }
}

#[test]
fn sm121_k4_dispatch() {
    let p121 = tessera_rule_cases::testing::trellis::gb10();
    let g = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    let dev = moe_dev(&p121, Compute::Bf16, "trellis_k4_pmul1x_f16", true);
    let (fc1, gu, dn) = (
        "dec_fc1_k4_pmul1x_f16_v3",
        "dec_fc1_gu_k4_pmul1x_f16_v3",
        "dec_down_s_k4_pmul1x_f16_v3",
    );
    // rows=1..8 use chunk=3 FC1 and 5-CTA reg8 down.
    for m in [1u64, 5, 8] {
        let p = low(&g, m, &dev);
        assert!(plan_entries(&p).contains(&fc1), "m={m}");
        assert!(has_def(&p, fc1, "#define DEC_TMA 1"), "m={m}");
        assert!(has_def(&p, fc1, "#define DEC_CHUNK 3"), "m={m}");
        assert!(!has_def(&p, fc1, "FC1_K3_BLK 2"), "m={m}");
        assert_eq!(smem_of(&p, fc1), Some(22_544), "m={m}");
        assert!(has_def(&p, dn, "#define DEC_REG8 1"), "m={m}");
        assert!(has_def(&p, dn, "#define DEC_REG_DOWN_BLK 5"), "m={m}");
        assert_eq!(smem_of(&p, dn), Some(8_192), "m={m}");
    }
    // rows>=9 hit exp_gu_ctas>=1500 and use 4-CTA fused GU.
    for m in [9u64, 24] {
        let p = low(&g, m, &dev);
        assert!(plan_entries(&p).contains(&gu), "m={m}");
        assert!(has_def(&p, gu, "#define DEC_TMA 1"), "m={m}");
        assert!(!has_def(&p, gu, "#define DEC_REG_GU 1"), "m={m}");
        assert_eq!(smem_of(&p, gu), Some(20_496), "m={m}");
        assert!(has_def(&p, dn, "#define DEC_REG_DOWN_BLK 5"), "m={m}");
    }
    // reg8=0 TMA down omits wide_min_blocks=2 and stays <=24 KiB.
    let mut d_tma_dn = dev;
    set_dec(&mut d_tma_dn, &[("reg8", 0)]);
    let p_dn = low(&g, 9, &d_tma_dn);
    assert!(has_def(&p_dn, dn, "#define DEC_TMA 1"));
    assert!(!has_def(&p_dn, dn, "K3_BLK 2"));
    assert_eq!(smem_of(&p_dn, dn), Some(20_496));
}

#[test]
fn reg_gu_k4_cuda() {
    let fnames = ["trellis_k4_pmul1x_f16", "trellis_k4_mul1_f16"];
    let gu_tma = [
        ("fc1_split_k", 1),
        ("fused_gu_books", 1),
        ("fused_gu_min_rows", 1),
        ("fused_gu_min_ctas", 0),
        ("tma", 1),
        ("reg_gu", 0),
    ];
    let gu_reg = [
        ("fc1_split_k", 1),
        ("fused_gu_books", 1),
        ("fused_gu_min_rows", 1),
        ("fused_gu_min_ctas", 0),
        ("reg_gu", 1),
    ];
    let r2 = [
        ("reg_fc1", 2),
        ("fc1_split_k", 1),
        ("fused_gu_min_rows", 999),
    ];
    run_cases(
        0x7E60_4416,
        [8, 4, 512, 384],
        &fnames,
        &[1, 4, 16],
        &[&gu_tma, &gu_reg, &r2],
        false,
    );
}

#[test]
fn uniform_reg_fc1_cuda() {
    let fnames = [
        "trellis_k2_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_k3_mul1",
        "trellis_k4_pmul1x",
        "trellis_mix_mul1",
        "trellis_mix_pmcgx",
        "trellis_mix_pmul1x",
    ];
    let r2 = [
        ("reg_fc1", 2),
        ("fc1_split_k", 1),
        ("fused_gu_min_rows", 999),
    ];
    run_cases(
        0x0F1F_0432,
        [8, 4, 512, 384],
        &fnames,
        &[1, 4, 16],
        &[&r2],
        false,
    );
}

#[test]
fn sm121_narrow_dispatch() {
    let fc1 = "dec_fc1_pmul1x_f16_v3";
    let sk_of = |p: &Plan| {
        p.steps
            .iter()
            .find(|s| s.kernel.name() == "picked_trellis_dec_fc1")
            .map(|s| s.kernel.sizes()[3])
    };
    let g = moe_graph(
        moe_spec([256, 8, 2048, 512], [true, true], None, true),
        None,
    );
    let d121 = moe_dev(&gb10(), Compute::Bf16, "trellis_mix_pmul1x_f16", true);
    for (m, want) in [
        (1u64, 4usize),
        (2, 4),
        (3, 2),
        (4, 2),
        (8, 2),
        (12, 2),
        (16, 2),
        (24, 2),
        (32, 1),
    ] {
        let p = low(&g, m, &d121);
        assert!(!has_def(&p, fc1, "#define DEC_REG_FC1 1"), "m={m}");
        assert!(has_def(&p, fc1, "#define DEC_TMA 1"), "m={m}");
        assert_eq!(
            (smem_of(&p, fc1), sk_of(&p)),
            (Some(24_592), Some(want)),
            "m={m}"
        );
    }
    let mut d_reg = d121.clone();
    set_dec(&mut d_reg, &[("reg_fc1", 1)]);
    let p_reg = low(&g, 1, &d_reg);
    assert!(has_def(&p_reg, fc1, "#define DEC_REG_FC1 1"));
    assert_eq!(
        (smem_of(&p_reg, fc1), sk_of(&p_reg)),
        (Some(8_192), Some(8))
    );
    let mut d_sk8 = d121.clone();
    set_dec(&mut d_sk8, &[("fc1_split_k", 8)]);
    let p_sk8 = low(&g, 1, &d_sk8);
    assert!(has_def(&p_sk8, fc1, "#define DEC_TMA 1") && sk_of(&p_sk8) == Some(8));
    let g_wide = moe_graph(
        moe_spec([512, 16, 1536, 1536], [true, true], None, true),
        None,
    );
    let p_wide = low(&g_wide, 1, &d121);
    assert!(has_def(&p_wide, fc1, "#define DEC_REG_FC1 1"));
    assert_eq!(
        (smem_of(&p_wide, fc1), sk_of(&p_wide)),
        (Some(8_192), Some(6))
    );
    let d120 = moe_dev(
        &sm120("NVIDIA sm_120", 170, 1792e9),
        Compute::Bf16,
        "trellis_mix_pmul1x_f16",
        true,
    );
    let p120 = low(&g, 1, &d120);
    assert!(has_def(&p120, fc1, "#define DEC_REG_FC1 1") && smem_of(&p120, fc1) == Some(8_192));
}

#[test]
fn sm121_tma_sk_cuda() {
    let sk4 = [
        ("tma", 1),
        ("reg_fc1", 0),
        ("fc1_split_k", 4),
        ("fused_gu_min_rows", 999),
    ];
    let sk2 = [
        ("tma", 1),
        ("reg_fc1", 0),
        ("fc1_split_k", 2),
        ("fused_gu_min_rows", 999),
    ];
    run_cases(
        0x5A12_7E41,
        [16, 8, 1024, 256],
        &["trellis_mix_pmul1x_f16"],
        &[1, 2, 12],
        &[&sk4, &sk2],
        false,
    );
}
