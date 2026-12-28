//! Selection, override isolation, and parity tests for token-level INT8 prep.

use tessera_cuda_rocm_trellis as _;
use tessera_cuda_trellis_moe as _;
use tessera_device_linear as _;
use tessera_gpukit::backend::Backend;
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::{B128_F16_FORM, F16_FORM};
use tessera_lower::{Compute, Device, Platform, Weight};
use tessera_rule_cases::testing::trellis::{
    MoeFix, MoeSpec, assert_entries, assert_parity, entries, fill_f32, gb10, has_def,
    live_fp16_cuda, low, moe_dev, moe_graph, set_knobs as apply_knobs, sm86, sm120,
};
use tessera_rule_cases::testing::{check_compact_parity, compact_scale_pins};
use tessera_run::open;
use tessera_run::overrides::{Overrides, Pending};
use tessera_testkit::{Noise, Scratch};

const MOE_PF: &str = "picked_trellis_moe_prefill";

fn spec_dims(experts: usize, top_k: usize, hidden: usize, ffn: usize, out_dim: usize) -> MoeSpec {
    let mut s = MoeSpec::default();
    (s.experts, s.top_k, s.hidden, s.ffn, s.out_dim) = (experts, top_k, hidden, ffn, out_dim);
    s
}

fn compact_pins(fname: &str, bf16: bool) -> tessera_lower::Pins {
    let (up, gate) = fname.split_once('+').unwrap_or((fname, fname));
    let pins = compact_scale_pins(up, bf16);
    if gate != up {
        pins.pin("w.gate", tessera_lower::form::named(gate).unwrap())
    } else {
        pins
    }
}

fn compact_dev(plat: &Platform, fname: &str, bf16: bool, ks: &[&str]) -> Device {
    let mut d = Device::default()
        .on(plat.clone())
        .with_compute(Compute::Bf16)
        .pinned(compact_pins(fname, bf16));
    apply_knobs(&mut d, MOE_PF, ks.iter().copied());
    d
}

fn live_mxfp8_cuda() -> Option<(tessera_lower::Settings, Platform)> {
    live_fp16_cuda().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
}

fn pack_compact_scales(fix: &mut MoeFix, pack_su: bool) {
    let b128: &[usize] = if pack_su { &[1, 4, 8] } else { &[8] };
    for &slot in b128 {
        let b = B128_F16_FORM.pack(fix.ref_w[slot].floats().unwrap());
        fix.ref_w[slot] = Tensor::f32(fix.ref_w[slot].shape.clone(), B128_F16_FORM.unpack_all(&b));
        fix.loads[slot] = Weight::Packed(B128_F16_FORM, b);
    }
    for slot in [2usize, 5, 7] {
        let b = F16_FORM.pack(fix.ref_w[slot].floats().unwrap());
        fix.ref_w[slot] = Tensor::f32(fix.ref_w[slot].shape.clone(), F16_FORM.unpack_all(&b));
        fix.loads[slot] = Weight::Packed(F16_FORM, b);
    }
}

fn check_tok_parity(
    ctx: &(tessera_lower::Settings, Platform),
    sp: MoeSpec,
    fix: &MoeFix,
    inputs: &[Tensor; 3],
    fname: &str,
    cases: &[(&str, &[&str], &[&str])],
) {
    let g = moe_graph(sp, None);
    let take = |mut v: Vec<Tensor>| v.remove(0).floats().unwrap().to_vec();
    let want = take(run(&g, &fix.ref_w, 0, inputs).unwrap());
    let views = [inputs[0].view(), inputs[1].view(), inputs[2].view()];
    let rows = inputs[0].shape[0] as u64;
    for &(tag, knobs, want_ents) in cases {
        let dev = compact_dev(&ctx.1, fname, sp.bf16_io, knobs);
        let plan = low(&g, rows, &dev);
        assert_entries(tag, &plan, want_ents);
        let mut runner = open(plan, &ctx.0).unwrap();
        fix.load_into(&mut *runner);
        let got = take(runner.run(&views).unwrap());
        assert_parity(tag, &got, &want, 0.998);
    }
}

#[test]
fn pf_s8_tok_select() {
    let g = moe_graph(spec_dims(16, 4, 512, 512, 512), None);
    let plats = [gb10(), sm120("NVIDIA RTX PRO 6000", 188, 1792e9)];
    for plat in &plats {
        for (fname, fc1t, fc1) in [
            (
                "trellis_k6_mul1_f16",
                "pf_fc1t_k6_mul1f_s8",
                "pf_fc1_k6_mul1f_s8",
            ),
            (
                "trellis_k4_pmul1x_f16",
                "pf_fc1t_k4_pmul1xf_s8",
                "pf_fc1_k4_pmul1xf_s8",
            ),
            (
                "trellis_k1p5_pmul1x_f16",
                "pf_fc1t_k1p5_pmul1xf_s8",
                "pf_fc1_k1p5_pmul1xf_s8",
            ),
        ] {
            // Compact b128_f16 su scales pick token-level prep for bm=16/32/64/128.
            for (bm, rows) in [
                ("bm=16", 256),
                ("bm=32", 256),
                ("bm=64", 256),
                ("bm=128", 512),
            ] {
                let d = compact_dev(plat, fname, true, &["int8_f16=1", bm]);
                let p = low(&g, rows, &d);
                assert_entries("tok_prep", &p, &["pf_prept_s8", fc1t]);
                assert!(has_def(&p, "pf_prept_s8", "#define PF_TOK_PREP 1"));
                assert!(has_def(&p, fc1t, "#define PF_TOK_PREP 1"));
                assert!(!has_def(&p, fc1t, "#define PF_FUSE_PREP 1"));
                assert!(p.steps.iter().all(|s| s.kernel.name() != "widen"));
            }
            // Expanded F32 su scales stay on pf_prep2_s8 + pf_fc1_*_s8 (including bm=128).
            for (bm, rows) in [("bm=64", 256), ("bm=128", 512)] {
                let mut d_f32 = moe_dev(plat, Compute::Bf16, fname, true);
                apply_knobs(&mut d_f32, MOE_PF, ["int8_f16=1", bm]);
                let p_f32 = low(&g, rows, &d_f32);
                assert_entries("f32_scales", &p_f32, &["pf_prep2_s8", fc1]);
                assert!(!has_def(&p_f32, fc1, "#define PF_TOK_PREP 1"));
            }
            // Explicit fuse_prep=1 overrides token-level prep.
            let d_fp1 = compact_dev(plat, fname, true, &["int8_f16=1", "bm=32", "fuse_prep=1"]);
            let p_fp1 = low(&g, 256, &d_fp1);
            let f1_ent = fc1.replace("pf_fc1_", "pf_fc1f1_");
            assert_entries("explicit_fuse1", &p_fp1, &[&f1_ent]);
            assert!(!entries(&p_fp1, |_| true).contains(&"pf_prept_s8"));
        }
    }
    // sm_120 selects bm=128 at rpe>=64, sm_121 at rpe>=32.
    let p120 = &plats[1];
    let g_lo = low(
        &g,
        128,
        &compact_dev(p120, "trellis_k6_mul1_f16", true, &["int8_f16=1"]),
    );
    let g_hi = low(
        &g,
        256,
        &compact_dev(p120, "trellis_k6_mul1_f16", true, &["int8_f16=1"]),
    );
    let g_off = low(
        &g,
        256,
        &compact_dev(
            p120,
            "trellis_k6_mul1_f16",
            true,
            &["int8_f16=1", "bm128_min_rpe=0"],
        ),
    );
    let g_sp_lo = low(
        &g,
        64,
        &compact_dev(&plats[0], "trellis_k6_mul1_f16", true, &["int8_f16=1"]),
    );
    let g_sp_hi = low(
        &g,
        128,
        &compact_dev(&plats[0], "trellis_k6_mul1_f16", true, &["int8_f16=1"]),
    );
    let g_sp_off = low(
        &g,
        128,
        &compact_dev(
            &plats[0],
            "trellis_k6_mul1_f16",
            true,
            &["int8_f16=1", "bm128_min_rpe=0"],
        ),
    );
    assert!(!has_def(&g_lo, "pf_fc1t_k6_mul1f_s8", "#define PF_BM 128"));
    assert!(has_def(&g_hi, "pf_fc1t_k6_mul1f_s8", "#define PF_BM 128"));
    assert!(has_def(
        &g_hi,
        "pf_fc1t_k6_mul1f_s8",
        "#define PF_THREADS 512"
    ));
    assert!(!has_def(&g_off, "pf_fc1t_k6_mul1f_s8", "#define PF_BM 128"));
    assert!(!has_def(
        &g_sp_lo,
        "pf_fc1t_k6_mul1f_s8",
        "#define PF_BM 128"
    ));
    assert!(has_def(
        &g_sp_hi,
        "pf_fc1t_k6_mul1f_s8",
        "#define PF_BM 128"
    ));
    assert!(!has_def(
        &g_sp_off,
        "pf_fc1t_k6_mul1f_s8",
        "#define PF_BM 128"
    ));
    // Monotonic single-OB swizzle when down_pre exceeds 2/3 of L2.
    {
        let g384 = moe_graph(spec_dims(384, 6, 5120, 1152, 5120), None);
        let mut d384 = compact_dev(&plats[0], "trellis_k3_pmul1x_f16", true, &[]);
        d384.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
        for rows in [2048u64, 3072, 4096] {
            let p = low(&g384, rows, &d384);
            assert!(
                has_def(&p, "pf_fc1t_k3_pmul1xf_s8", "#define PF_BM 128"),
                "rows={rows}"
            );
            assert!(
                has_def(&p, "pf_dn1_k3_pmul1xf_s8", "#define PF_DOWN_SWIZZLE 4"),
                "rows={rows}"
            );
        }
    }
    // ActDtype::Int8 activates at rpe>=2 on sm_121 and rpe>=64 on sm_120.
    {
        let mut d121 = compact_dev(&plats[0], "trellis_k3_pmul1x_f16", true, &[]);
        d121.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
        let p4 = low(&g, 16, &d121);
        assert_entries(
            "sm121_act_rpe4_s8",
            &p4,
            &["pf_prept_s8", "pf_fc1t_k3_pmul1xf_s8"],
        );
        assert!(has_def(&p4, "pf_fc1t_k3_pmul1xf_s8", "#define PF_W_TMA 1"));
        assert!(has_def(&p4, "pf_dn1_k3_pmul1xf_s8", "#define PF_W_TMA 1"));
        let mut d121_notma = compact_dev(&plats[0], "trellis_k3_pmul1x_f16", true, &["w_tma=0"]);
        d121_notma.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
        let p4_notma = low(&g, 16, &d121_notma);
        assert!(!has_def(
            &p4_notma,
            "pf_fc1t_k3_pmul1xf_s8",
            "#define PF_W_TMA 1"
        ));
        let mut d120 = compact_dev(&plats[1], "trellis_k3_pmul1x_f16", true, &[]);
        d120.pins.act_dtypes.moe = tessera_lower::form::ActDtype::Int8;
        assert_entries("sm120_act_rpe8_f16", &low(&g, 32, &d120), &["pf_fc1_k2"]);
        assert_entries("sm120_act_rpe63_f16", &low(&g, 252, &d120), &["pf_fc1_k2"]);
        assert_entries(
            "sm120_act_rpe64_s8",
            &low(&g, 256, &d120),
            &["pf_prept_s8", "pf_fc1t_k3_pmul1xf_s8"],
        );
    }
    // INT8 bm caps sm_121 at (3, 15).
    let p121 = &plats[0];
    let chk_bm = |plat: &Platform, rows: u64, ks: &[&str], bm_def: Option<&str>| {
        let p = low(
            &g,
            rows,
            &compact_dev(plat, "trellis_k3_pmul1x_f16", true, ks),
        );
        for d in ["#define PF_BM 16", "#define PF_BM 32", "#define PF_BM 128"] {
            assert_eq!(
                has_def(&p, "pf_fc1t_k3_pmul1xf_s8", d),
                bm_def == Some(d),
                "rows={rows} ks={ks:?} def={d}"
            );
        }
    };
    chk_bm(p121, 12, &["int8_f16=1"], Some("#define PF_BM 16"));
    chk_bm(p121, 32, &["int8_f16=1"], Some("#define PF_BM 32"));
    chk_bm(p121, 64, &["int8_f16=1"], None);
    chk_bm(p121, 112, &["int8_f16=1"], None);
    chk_bm(p120, 64, &["int8_f16=1"], None);
    chk_bm(
        p121,
        32,
        &["int8_f16=1", "bm16_max_rpe=11"],
        Some("#define PF_BM 16"),
    );
    chk_bm(
        p121,
        112,
        &["int8_f16=1", "bm32_max_rpe=28"],
        Some("#define PF_BM 32"),
    );
    // Versioned entry names isolate override files between pf_fc1_*_s8 and pf_fc1t_*_s8.
    let dir = Scratch::new("moe-pf-s8-tok-abi");
    let ov = Overrides::<()>::new(dir.to_path_buf(), Backend::Cuda);
    let keys = ["pf_fc1_k6_mul1f_s8", "pf_fc1t_k6_mul1f_s8", "pf_prept_s8"];
    for &k in &keys {
        let path = dir.join(format!("{k}.cu"));
        std::fs::write(&path, "INVALID;").unwrap();
        assert!(matches!(
            ov.scan(k, false, String::new),
            Some(Pending::Compile { .. })
        ));
        assert!(
            keys.iter()
                .all(|&o| o == k || ov.scan(o, false, String::new).is_none())
        );
        std::fs::remove_file(&path).unwrap();
    }
}

#[test]
fn pf_s8_tok_parity() {
    let Some(ctx) = live_mxfp8_cuda() else {
        return;
    };
    // Exact compact-vs-expanded F32 scale parity across narrow/wide formats and bm=16/32/64.
    let spec = spec_dims(8, 4, 256, 256, 384);
    for fname in [
        "trellis_k1p5_pmul1x_f16",
        "trellis_k3_pmul1x_f16",
        "trellis_k4_pmul1x_f16",
        "trellis_k4p5_pmul1x_f16",
        "trellis_k4_mul1_f16",
        "trellis_k5_mul1_f16",
        "trellis_k6_mul1_f16",
    ] {
        let cases: &[(_, _, &[&str])] = &[
            (263, MOE_PF, &["int8_f16=1", "bm=128", "ordered=1"]),
            (263, MOE_PF, &["int8_f16=1", "bm=128", "ordered=0"]),
            (131, MOE_PF, &["int8_f16=1", "bm=64", "ordered=1"]),
            (131, MOE_PF, &["int8_f16=1", "bm=32", "ordered=1"]),
            (73, MOE_PF, &["int8_f16=1", "bm=16", "ordered=1"]),
            (131, MOE_PF, &["int8_f16=1", "bm=64", "ordered=0"]),
        ];
        check_compact_parity(&ctx, spec, fname, cases);
    }
    // Skewed routing, odd tails, and negative/zero block scales.
    for (idx, (signs_in, bf16_io, fname)) in [
        (true, true, "trellis_k6_mul1_f16"),
        (false, true, "trellis_k6_mul1_f16"),
        (true, false, "trellis_k4_pmul1x_f16"),
        (false, false, "trellis_k4_mul1_f16"),
    ]
    .into_iter()
    .enumerate()
    {
        let mut sp = spec_dims(6, 3, 256, 256, 384);
        (sp.signs_in, sp.signs_out, sp.bf16_io, sp.bf16_w) = (signs_in, signs_in, bf16_io, false);
        let mut rng = Noise(0x5870_0001 + idx as u64);
        let mut fix = MoeFix::make(sp, fname, 1, true, [1.0, 0.25, 1.0], &mut rng);
        // Inject negative and zero scales in gate_su and up_su.
        for slot in [1usize, 4] {
            let mut vals = fix.ref_w[slot].floats().unwrap().to_vec();
            for (e, chunk) in vals.chunks_exact_mut(sp.hidden).enumerate() {
                for (b, blk) in chunk.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                    let s = match (e + b) % 4 {
                        0 => -0.75f32,
                        1 => 0.0f32,
                        2 => 1.25f32,
                        _ => -0.5f32,
                    };
                    blk.fill(s);
                }
            }
            let b = B128_F16_FORM.pack(&vals);
            fix.ref_w[slot] =
                Tensor::f32(fix.ref_w[slot].shape.clone(), B128_F16_FORM.unpack_all(&b));
            fix.loads[slot] = Weight::Packed(B128_F16_FORM, b);
        }
        pack_compact_scales(&mut fix, false);
        let rows = 73usize;
        let picks: Vec<u32> = (0..rows)
            .flat_map(|r| [0u32, (1 + (r % 3)) as u32, if r % 11 == 0 { 5 } else { 2 }])
            .collect();
        let wts: Vec<f32> = (0..rows * 3).map(|i| 0.2 + 0.1 * (i % 5) as f32).collect();
        let inputs = [
            fill_f32(vec![rows, sp.hidden], 0.5, &mut rng),
            Tensor::u32(vec![rows, sp.top_k], picks),
            Tensor::f32(vec![rows, sp.top_k], wts),
        ];
        let tag = format!("tok_neg_zero_{idx}_{fname}");
        check_tok_parity(
            &ctx,
            sp,
            &fix,
            &inputs,
            fname,
            &[(&tag, &["int8_f16=1", "bm=64"], &["pf_prept_s8"])],
        );
    }
}

#[test]
fn mixed_f16_prefill() {
    let g = moe_graph(spec_dims(16, 4, 512, 512, 512), None);
    for (gate, up, gk, uk, mx_bytes, s8_bytes) in [
        ("k1p5", "k3", 3, 6, 29_760, 29_248),
        ("k3", "k1p5", 6, 3, 29_760, 29_248),
        ("k2", "k4", 4, 8, 33_856, 33_344),
        ("k4", "k2", 8, 4, 33_856, 33_344),
        ("k2p5", "k3", 5, 6, 29_760, 29_248),
        ("k3", "k2p5", 6, 5, 29_760, 29_248),
        ("k2", "k2p5", 4, 5, 27_712, 27_200),
        ("k2p5", "k2", 5, 4, 27_712, 27_200),
        ("k3", "k4", 6, 8, 33_856, 33_344),
        ("k4", "k3", 8, 6, 33_856, 33_344),
    ] {
        let u = format!("trellis_{up}_pmul1x_f16");
        let w = format!("trellis_{gate}_pmul1x_f16");
        let pair = format!("{u}+{w}");
        for (knob, suffix, bytes) in [("mx8_f16=1", "", mx_bytes), ("int8_f16=1", "_s8", s8_bytes)]
        {
            let mut dev = moe_dev(&gb10(), Compute::Bf16, &pair, true);
            apply_knobs(
                &mut dev,
                MOE_PF,
                [knob, "bm=64", "ordered=1", "fuse_prep=0"],
            );
            let p = low(&g, 256, &dev);
            let fc = format!("pf_fc1_{gate}_{up}_pmul1xf{suffix}");
            let down = format!("pf_dn1_{up}_pmul1xf{suffix}");
            assert_entries(&pair, &p, &[&format!("pf_prep2{suffix}"), &fc, &down]);
            for (key, val) in [("BOOK", 3), ("K2", gk), ("UK2", uk)] {
                assert!(has_def(&p, &fc, &format!("#define PF_ONLY_{key} {val}")));
            }
            let step = p
                .steps
                .iter()
                .find(|s| s.kernel.name() == "picked_trellis_pf_fc1")
                .unwrap();
            assert_eq!(step.kernel.needs().group_bytes, bytes);
            for (fuse, prefix) in [("fuse_prep=1", "pf_fc1f1"), ("fuse_prep=2", "pf_fc1f2")] {
                let mut fused = moe_dev(&gb10(), Compute::Bf16, &pair, true);
                apply_knobs(&mut fused, MOE_PF, [knob, "bm=32", fuse]);
                let p = low(&g, 256, &fused);
                let name = format!("{prefix}_{gate}_{up}_pmul1xf{suffix}");
                assert_entries(&pair, &p, &[&name]);
                assert!(has_def(&p, &name, "#define PF_FUSE_PREP 1"));
                assert_eq!(
                    has_def(&p, &name, "#define PF_FC1_DUAL 1"),
                    prefix == "pf_fc1f2"
                );
            }
            let mut wg2 = moe_dev(&gb10(), Compute::Bf16, &pair, true);
            apply_knobs(&mut wg2, MOE_PF, [knob, "bm=128"]);
            let p = low(&g, 512, &wg2);
            assert_entries(&pair, &p, &[&format!("pf_prep2{suffix}"), &fc]);
            assert!(has_def(&p, &fc, "#define PF_THREADS 512"));
            assert!(!has_def(&p, &fc, "#define PF_TOK_PREP 1"));
            apply_knobs(&mut dev, MOE_PF, ["mixed_f16=0"]);
            assert_entries(
                &pair,
                &low(&g, 256, &dev),
                &["pf_prep2_f16", "pf_fc1_k2", "pf_dn1_k2"],
            );
        }
        let dev = compact_dev(
            &gb10(),
            &pair,
            true,
            &["int8_f16=1", "bm=128", "mixed_f16=1"],
        );
        let p = low(&g, 512, &dev);
        let tok = format!("pf_fc1t_{gate}_{up}_pmul1xf_s8");
        assert_entries(&pair, &p, &["pf_prept_s8", &tok]);
        assert!(has_def(&p, &tok, "#define PF_THREADS 512"));
    }
    // Excluded pairs fall back to the generic kernel.
    for pair in [
        "trellis_k4_pmul1x_f16+trellis_k1p5_pmul1x_f16",
        "trellis_k1p5_pmul1x_f16+trellis_k4_pmul1x_f16",
    ] {
        let mut dev = moe_dev(&gb10(), Compute::Bf16, pair, true);
        apply_knobs(&mut dev, MOE_PF, ["int8_f16=1", "bm=64", "mixed_f16=1"]);
        assert_entries(pair, &low(&g, 256, &dev), &["pf_prep2_f16", "pf_fc1_k2"]);
    }
    let Some(ctx) = live_mxfp8_cuda() else {
        return;
    };
    let spec = spec_dims(8, 4, 256, 256, 384);
    for (gate, up) in [("k4", "k3"), ("k3", "k4"), ("k1p5", "k3"), ("k3", "k1p5")] {
        let pair = format!("trellis_{up}_pmul1x_f16+trellis_{gate}_pmul1x_f16");
        let mut rng = Noise(0x5871_0000 ^ (gate.len() as u64) << 8 ^ up.len() as u64);
        let mut fix = MoeFix::make(spec, &pair, 1, true, [1.0, 0.25, 1.0], &mut rng);
        pack_compact_scales(&mut fix, true);
        let rows = 263usize;
        let picks: Vec<u32> = (0..rows * spec.top_k)
            .map(|i| ((i * 5 + 1) % spec.experts) as u32)
            .collect();
        let wts: Vec<f32> = (0..rows * spec.top_k)
            .map(|i| 0.15 + 0.1 * (i % 5) as f32)
            .collect();
        let inputs = [
            fill_f32(vec![rows, spec.hidden], 0.5, &mut rng),
            Tensor::u32(vec![rows, spec.top_k], picks),
            Tensor::f32(vec![rows, spec.top_k], wts),
        ];
        let ent = format!("pf_fc1t_{gate}_{up}_pmul1xf_s8");
        let t64 = format!("mixed_{gate}_{up}_bm=64");
        let t128 = format!("mixed_{gate}_{up}_bm=128");
        check_tok_parity(
            &ctx,
            spec,
            &fix,
            &inputs,
            &pair,
            &[
                (
                    &t64,
                    &["int8_f16=1", "bm=64", "mixed_f16=1"],
                    &["pf_prept_s8", &ent],
                ),
                (
                    &t128,
                    &["int8_f16=1", "bm=128", "mixed_f16=1"],
                    &["pf_prept_s8", &ent],
                ),
            ],
        );
    }
}

#[test]
fn bm128_dn1_s8() {
    let sp = spec_dims(4, 2, 256, 256, 256);
    let g = moe_graph(sp, None);
    let d1 = compact_dev(
        &gb10(),
        "trellis_k3_pmul1x_f16",
        true,
        &["int8_f16=1", "bm=128", "dual_ob=0"],
    );
    let p1 = low(&g, 256, &d1);
    assert_entries(
        "bm128_dn1",
        &p1,
        &["pf_fc1t_k3_pmul1xf_s8", "pf_dn1_k3_pmul1xf_s8"],
    );
    assert!(has_def(
        &p1,
        "pf_fc1t_k3_pmul1xf_s8",
        "#define PF_THREADS 512"
    ));
    assert!(!has_def(
        &p1,
        "pf_dn1_k3_pmul1xf_s8",
        "#define PF_THREADS 512"
    ));
    let dn1 = p1
        .steps
        .iter()
        .find(|s| s.kernel.name() == "picked_trellis_pf_down")
        .unwrap();
    assert_eq!(dn1.kernel.needs().dynamic_shared, 46_096);
    assert_eq!(dn1.kernel.needs().group_threads, 256);

    let d2 = compact_dev(
        &gb10(),
        "trellis_k3_pmul1x_f16",
        true,
        &["int8_f16=1", "bm=128", "dual_ob=1"],
    );
    let p2 = low(&g, 256, &d2);
    assert_entries(
        "bm128_dn2",
        &p2,
        &["pf_fc1t_k3_pmul1xf_s8", "pf_dn2_k3_pmul1xf_s8"],
    );
    assert!(has_def(
        &p2,
        "pf_dn2_k3_pmul1xf_s8",
        "#define PF_THREADS 512"
    ));

    let Some(ctx) = live_mx8_cuda() else {
        return;
    };
    let spec = spec_dims(4, 2, 256, 256, 384);
    let cases: &[(_, _, &[&str])] = &[
        (
            263,
            MOE_PF,
            &[
                "int8_f16=1",
                "bm=128",
                "dual_ob=0",
                "w_tma=1",
                "ordered=0",
                "down_swizzle=4",
                "fused_cast=1",
            ],
        ),
        (
            263,
            MOE_PF,
            &[
                "int8_f16=1",
                "bm=128",
                "dual_ob=0",
                "w_tma=0",
                "ordered=0",
                "down_swizzle=4",
                "fused_cast=1",
            ],
        ),
        (
            263,
            MOE_PF,
            &["int8_f16=1", "bm=128", "dual_ob=0", "w_tma=1", "ordered=1"],
        ),
    ];
    check_compact_parity(&ctx, spec, "trellis_k3_pmul1x_f16", cases);
}

fn live_mx8_cuda() -> Option<(tessera_lower::Settings, Platform)> {
    live_fp16_cuda().filter(|c| c.1.row.as_ref().is_some_and(|r| r.mxfp8_tile.is_some()))
}

#[test]
fn prefill_weight_tma() {
    let g = moe_graph(spec_dims(16, 4, 512, 512, 512), None);
    let pair = "trellis_k3_pmul1x_f16+trellis_k2p5_pmul1x_f16";
    let fc = "pf_fc1t_k2p5_k3_pmul1xf_s8";
    let dn = "pf_dn1_k3_pmul1xf_s8";
    let p120 = sm120("NVIDIA RTX PRO 6000", 188, 1792e9);
    let p121 = gb10();
    for (plat, bm, knob, enabled) in [
        (&p120, "bm=64", None, false),
        (&p120, "bm=64", Some("w_tma=0"), false),
        (&p120, "bm=64", Some("w_tma=1"), true),
        (&p121, "bm=64", None, true),
        (&p121, "bm=64", Some("w_tma=0"), false),
        (&p121, "bm=64", Some("w_tma=1"), true),
        (&p121, "bm=32", Some("w_tma=1"), true),
        (&p121, "bm=128", Some("w_tma=1"), true),
    ] {
        let mut ks = vec!["int8_f16=1", "ordered=1", bm];
        ks.extend(knob);
        let rows = if bm == "bm=128" { 512 } else { 256 };
        let p = low(&g, rows, &compact_dev(plat, pair, true, &ks));
        assert_entries(pair, &p, &["pf_prept_s8", fc, dn]);
        for name in [fc, dn] {
            assert_eq!(has_def(&p, name, "#define PF_W_TMA 1"), enabled);
        }
        assert!(!has_def(&p, "pf_prept_s8", "#define PF_W_TMA 1"));
        if bm == "bm=64" {
            let bytes = |name| {
                let step = p.steps.iter().find(|s| s.kernel.name() == name).unwrap();
                step.kernel.needs().group_bytes
            };
            assert_eq!(bytes("picked_trellis_pf_fc1"), 30_016);
            assert_eq!(
                bytes("picked_trellis_pf_down"),
                if enabled { 29_808 } else { 29_792 }
            );
        }
    }
    let wide = "trellis_k4p5_pmul1x_f16";
    let mul = "trellis_k6_mul1_f16";
    for (form, opt, entry) in [
        (pair, "dual_ob=1", "pf_dn2_k3_pmul1xf_s8"),
        (wide, "dn1_min_blocks=2", "pf_dn1_k4p5_pmul1xf_s8"),
        (mul, "dual_ob=0", "pf_dn1_k6_mul1f_s8"),
        (mul, "dual_ob=0", "pf_fc1t_k6_mul1f_s8"),
    ] {
        let ks = ["int8_f16=1", "ordered=1", "bm=64", "w_tma=1", opt];
        let p = low(&g, 256, &compact_dev(&gb10(), form, true, &ks));
        assert_entries(form, &p, &[entry]);
        assert!(has_def(&p, entry, "#define PF_W_TMA 1"));
    }
    for (w_tma, down_w_tma, want_fc, want_dn) in [
        ("w_tma=0", "down_w_tma=1", false, true),
        ("w_tma=1", "down_w_tma=0", true, false),
    ] {
        let ks = ["int8_f16=1", "ordered=1", "bm=64", w_tma, down_w_tma];
        let p = low(&g, 256, &compact_dev(&p120, pair, true, &ks));
        assert_entries(pair, &p, &["pf_prept_s8", fc, dn]);
        assert_eq!(has_def(&p, fc, "#define PF_W_TMA 1"), want_fc);
        assert_eq!(has_def(&p, dn, "#define PF_W_TMA 1"), want_dn);
    }
    let Some(ctx) = live_mx8_cuda() else {
        return;
    };
    let spec = spec_dims(4, 2, 256, 256, 384);
    let live: &[(_, _, &[&str])] = &[(
        263,
        MOE_PF,
        &[
            "int8_f16=1",
            "bm=128",
            "ordered=1",
            "w_tma=0",
            "down_w_tma=1",
            "dual_ob=1",
        ],
    )];
    check_compact_parity(&ctx, spec, "trellis_k4_pmul1x_f16", live);
}

#[test]
fn prefill_f16_tma_select() {
    let g = moe_graph(spec_dims(16, 4, 512, 512, 512), None);
    let p120 = sm120("NVIDIA RTX PRO 6000", 188, 1792e9);
    let (p121, p86) = (gb10(), sm86(&p120));
    let (mix, wide) = ("trellis_mix_pmul1x_f16", "trellis_k4p5_pmul1x_f16");
    let check = |plat,
                 form,
                 ks: &[&str],
                 entries: (&str, &str),
                 tma: (bool, bool),
                 dyn_s: (usize, usize)| {
        let p = low(&g, 256, &compact_dev(plat, form, false, ks));
        assert_entries(form, &p, &["pf_prep2_f16", entries.0, entries.1]);
        assert_eq!(has_def(&p, entries.0, "#define PF_W_TMA 1"), tma.0);
        assert_eq!(has_def(&p, entries.1, "#define PF_W_TMA 1"), tma.1);
        assert_eq!(has_def(&p, entries.0, "#define PF_DYN_SMEM 1"), dyn_s.0 > 0);
        assert_eq!(has_def(&p, entries.1, "#define PF_DYN_SMEM 1"), dyn_s.1 > 0);
        for (step, want_dyn, want_grp) in [
            ("picked_trellis_pf_fc1", dyn_s.0, 256),
            ("picked_trellis_pf_down", dyn_s.1, 640),
        ] {
            let needs = p
                .steps
                .iter()
                .find(|s| s.kernel.name() == step)
                .unwrap()
                .kernel
                .needs();
            assert_eq!(needs.dynamic_shared, want_dyn);
            if want_dyn > 0 {
                assert_eq!(needs.group_bytes, want_grp);
            }
        }
    };
    let (k2, k45) = (("pf_fc1_k2", "pf_dn2_k2"), ("pf_fc1_k4p5", "pf_dn2_k4p5"));
    check(&p120, mix, &["bm=64"], k2, (true, true), (49_168, 49_168));
    check(&p121, mix, &["bm=64"], k2, (true, true), (49_168, 49_168));
    check(&p120, mix, &["bm=32"], k2, (true, true), (0, 0));
    check(&p120, wide, &["bm=64"], k45, (false, false), (0, 0));
    check(&p120, wide, &["bm=32"], k45, (true, true), (0, 0));
    check(
        &p120,
        mix,
        &["bm=64", "w_tma=0"],
        k2,
        (false, false),
        (0, 0),
    );
    check(
        &p120,
        mix,
        &["bm=64", "down_w_tma=0"],
        k2,
        (true, false),
        (49_168, 0),
    );
    check(&p86, mix, &["bm=64"], k2, (false, false), (0, 0));
}
