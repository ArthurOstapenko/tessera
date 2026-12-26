//! TP=1 and TP=2 parity tests for resident grouped MXFP4.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_gpukit::backend::Backend;
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins, named};
use tessera_lower::{Compute, Device, L2Policy, Launching, Plan, Weight, lower};
use tessera_rule_cases::testing::{
    cuda::{mx_dev, pack_wt},
    mx4::{self, attach_down_mix, has_entry},
    run_on,
};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_testkit::graphs::{picked_ffn, push_node, push_relu2};

fn relu2_moe_graph(max_rows: u64, dims: [u64; 4], clamp: f32) -> Graph {
    let mut g = picked_ffn(max_rows, dims, false, false);
    let up = g.entries[0].outputs[0].node;
    let ty = g.nodes[up.0 as usize].ty.clone();
    let mut act_in = up;
    if clamp > 0.0 {
        let s0 = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp.recip())])),
            vec![up],
            ty.clone(),
        );
        let th = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Act(Act::Tanh)])),
            vec![s0],
            ty.clone(),
        );
        act_in = push_node(
            &mut g,
            Op::Row(Row(vec![Stage::Scale(clamp)])),
            vec![th],
            ty.clone(),
        );
    }
    g.entries[0].outputs[0].node = push_relu2(&mut g, act_in, ty);
    attach_down_mix(g, dims)
}

#[test]
fn dm256_tp_parity() {
    let mx4 = named("mxfp4").unwrap();
    let mut gpu = runs().into_iter().find(|s| {
        s.gpu() == Some(Backend::Cuda)
            && tessera_run::sizer::platform(s).backend == Backend::Cuda.name()
    });
    let mut plat = mx_dev("sm_121", mx4, Compute::Bf16).platform;
    if let Some(s) = &gpu {
        let probe_g = relu2_moe_graph(2, [2, 2, 512, 2048], 0.0);
        let p = lower(&probe_g, 0, &[(Rows, 2)], &Device::guess(s)).unwrap();
        let live = open(p, s).unwrap().platform();
        if live.mxfp8_tile().is_none() {
            gpu = None;
        } else {
            plat = live.into();
        }
    }
    let mk_dev = |bn: u64| {
        let mut d = Device::default()
            .on(plat.clone())
            .with_compute(Compute::Bf16)
            .pinned(Pins::all(mx4).activations(BF16_FORM).outputs(F32_FORM));
        d.knobs.set("cuda_grouped_mx4:bm", 64).unwrap();
        d.knobs.set("cuda_grouped_mx4:dmix_bn256", bn).unwrap();
        d
    };
    let mut rng = Noise(0x5450_3132);
    // TP=2 and TP=1 parity plus K=768 up reference.
    for (hid, ffn, n_rows) in [
        (512u64, 2048u64, 24usize),
        (512, 2048, 80),
        (512, 4096, 24),
        (512, 4096, 80),
        (768, 2048, 24),
    ] {
        let mut g = relu2_moe_graph(n_rows as u64, [2, 2, hid, ffn], 16.0);
        let p0 = lower(&g, 0, &[(Rows, n_rows as u64)], &mk_dev(0)).unwrap();
        let p2 = lower(&g, 0, &[(Rows, n_rows as u64)], &mk_dev(2)).unwrap();
        assert!(has_entry(&p0, "ds41_mx4_r2q_bm64") && !has_entry(&p0, "ds41_mx4_dm256_sqm64_f32"));
        assert!(has_entry(&p2, "ds41_mx4_r2q_bm64") && has_entry(&p2, "ds41_mx4_dm256_sqm64_f32"));
        let Some(s) = &gpu else { continue };
        if plat.mxfp8_tile().is_none() {
            continue;
        }
        let ws = [
            [2, ffn as usize, hid as usize],
            [2, hid as usize, ffn as usize],
        ]
        .map(|sh| pack_wt(mx4, sh.to_vec(), &mut rng).1);
        let x: Vec<_> = (0..n_rows * hid as usize)
            .map(|_| rng.draw() * 0.25)
            .collect();
        let ins = [
            Tensor::f32(vec![n_rows, hid as usize], BF16_FORM.roundtrip(&x)),
            Tensor::u32(vec![n_rows, 2], [0, 1].repeat(n_rows)),
            Tensor::f32(vec![n_rows, 2], [0.75, 0.25].repeat(n_rows)),
        ];
        let (a, b) = (run_on(p0, s, &ws, &ins), run_on(p2, s, &ws, &ins));
        let (af, bf) = (a.floats().unwrap(), b.floats().unwrap());
        assert!(
            tessera_testkit::cosine_f32(af, bf) > 0.99999
                && tessera_testkit::max_abs_diff(af, bf) < 1e-2
        );
        if hid == 768 {
            let db = mk_dev(0).pinned(Pins::all(mx4).activations(BF16_FORM).outputs(BF16_FORM));
            let pf = lower(&g, 0, &[(Rows, n_rows as u64)], &db).unwrap();
            assert!(has_entry(&pf, "ds41_mx4_r2q_bm64"));
            let mut tap = g.entries[0].outputs[0].clone();
            tap.node = tessera_graph::NodeId(
                g.nodes.iter().position(|n| n.op == Op::Matmul).unwrap() as u32,
            );
            g.entries[0].outputs.push(tap);
            let p_ref = lower(&g, 0, &[(Rows, n_rows as u64)], &db).unwrap();
            assert!(
                !has_entry(&p_ref, "ds41_mx4_r2q_bm64")
                    && p_ref.steps.iter().any(|st| st
                        .kernel
                        .source()
                        .entry()
                        .starts_with("ds41_mx4_gemm"))
            );
            let rf = run_on(p_ref, s, &ws, &ins);
            let ff = run_on(pf, s, &ws, &ins);
            assert_eq!(
                tessera_testkit::max_abs_diff(rf.floats().unwrap(), ff.floats().unwrap()),
                0.0
            );
        }
    }
    // 64/65-row boundary cancellation at both K=2048 (TP=2) and K=4096 (TP=1).
    for ffn in [2048usize, 4096] {
        let kb = ffn / 32;
        let g = relu2_moe_graph(65, [2, 2, 512, ffn as u64], 0.0);
        let d2 = mk_dev(2);
        let (mut wu, mut wd) = (vec![0u8; 2 * ffn * 16 * 17], vec![0u8; 2 * 512 * kb * 17]);
        for r in 0..2 * ffn {
            (wu[r * 16 * 17], wu[r * 16 * 17 + 1]) = (127, 0x02);
        }
        for col in 0..512 {
            for &(b, c) in &[
                (0, 0x0A),
                (1, 0x0A),
                (32, 0x02),
                (33, 0x02),
                (34, 0x02),
                (35, 0x02),
            ] {
                let off = (col * kb + b) * 17;
                (wd[off], wd[off + 1]) = (253, c);
            }
        }
        let ws = [Weight::Packed(mx4, wu), Weight::Packed(mx4, wd)];
        for n_rows in [64usize, 65] {
            let p = lower(&g, 0, &[(Rows, n_rows as u64)], &d2).unwrap();
            assert!(has_entry(&p, "ds41_mx4_dm256_sqm64_f32"));
            let Some(s) = &gpu else { continue };
            if plat.mxfp8_tile().is_none() {
                continue;
            }
            let mut x = vec![0.0f32; n_rows * 512];
            for r in 0..n_rows {
                x[r * 512] = 1.0;
            }
            let ins = [
                Tensor::f32(vec![n_rows, 512], x),
                Tensor::u32(vec![n_rows, 2], [0, 1].repeat(n_rows)),
                Tensor::f32(vec![n_rows, 2], [0.5, 0.0].repeat(n_rows)),
            ];
            let out = run_on(p, s, &ws, &ins);
            let want = 2.0f32.powi(126);
            assert!(
                out.floats()
                    .unwrap()
                    .iter()
                    .all(|v| v.to_bits() == want.to_bits()),
                "ffn={ffn} n_rows={n_rows}"
            );
        }
    }
}

fn has_def(p: &Plan, def: &str) -> bool {
    p.steps.iter().any(|s| {
        matches!(
            s.kernel.source(),
            tessera_lower::Source::Fixed { text, .. } if text[Backend::Cuda].contains(def)
        )
    })
}

fn moe_cfg(dims: [usize; 5], add_b: bool, hot: bool) -> mx4::MoeParity {
    mx4::MoeParity {
        dims,
        bf16: true,
        add_b,
        hot,
        min_cos: 0.998,
    }
}

#[test]
#[rustfmt::skip]
fn planar_dmhq_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins, pins_wd) = (Noise(0x9664_1281), mx4::io_pins(mx4p, true), mx4::io_pins(mx4, true).pin("wd", mx4p));
        for (r, h, hot, ab, rt, bm, gn, ev, ent) in [
            (40u64, 512u64, true, false, 1u32, 64u32, 0u32, 0u32, "ds41_mx4_dmhq64p_sq"),
            (120, 1024, false, true, 1, 64, 2, 0, "ds41_mx4_dmhq64p_sq"),
            (120, 1024, true, true, 1, 128, 0, 2, "ds41_mx4_dmhq64p_sq"),
            (40, 512, true, false, 0, 64, 0, 0, "ds41_mx4_dmhq64p_bf16"),
            (120, 1024, false, true, 0, 128, 2, 2, "ds41_mx4_dmhq64p_bf16"),
        ] {
            let b = mx4::moe_down_graph(r, [8, 6, h, 576], 10.0);
            let gx = if ab { mx4::with_bias_out(b, h) } else { b };
            let ks = [format!("cuda_grouped_mx4:routed_ffn={rt}"), format!("cuda_grouped_mx4:bm={bm}"), format!("cuda_grouped_mx4:dmix_gn={gn}"), format!("cuda_grouped_mx4:dmix_evict={ev}")];
            let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
            let plan = lower(&gx, 0, &[(Rows, r)], &mx4::mx4_dev(&cp, if rt == 0 { pins_wd.clone() } else { pins.clone() }, &refs)).unwrap();
            assert!(has_entry(&plan, ent) && has_def(&plan, "DS41_MX4_DMHQ_SPLIT 1") == (bm == 128), "dmhq {ent}");
            mx4::check_moe_parity(&gx, run_p(plan), mx4, &mut rng, moe_cfg([r as usize, 8, 6, h as usize, 576], ab, hot), &format!("hq {ent} r={r} bm={bm}"));
        }
    });
}

#[test]
#[rustfmt::skip]
fn planar_dmr_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins, pins_wd) = (Noise(0x9664_1282), mx4::io_pins(mx4p, true), mx4::io_pins(mx4, true).pin("wd", mx4p));
        let g64 = mx4::moe_down_graph(128, [24, 6, 512, 576], 10.0);
        let ks64: &[&str] = if cp.arch.starts_with("sm_121") { &[] } else { &["cuda_grouped_mx4:dmhq_max_rpe=0", "cuda_grouped_mx4:bm128_rpe=49", "cuda_grouped_mx4:dmix_gn=1"] };
        let p64 = lower(&g64, 0, &[(Rows, 128)], &mx4::mx4_dev(&cp, pins.clone(), ks64)).unwrap();
        assert!(has_entry(&p64, "ds41_mx4_dmr256p_sq") && has_def(&p64, "DS41_MX4_DMR_BM 64") && has_def(&p64, "DS41_MX4_DMIX_GN 1"));
        mx4::check_moe_parity(&g64, run_p(p64), mx4, &mut rng, moe_cfg([128, 24, 6, 512, 576], false, false), "dmr256p_bm64_gn1");
        for (res, rt, ent) in [(2u32, 1u32, "ds41_mx4_dmr256p_sq"), (3, 1, "ds41_mx4_dmr128p_sq"), (3, 0, "ds41_mx4_dmr128p_bf16")] {
            let ks = [format!("cuda_grouped_mx4:routed_ffn={rt}"), "cuda_grouped_mx4:dmhq_max_rpe=0".into(), format!("cuda_grouped_mx4:dmix_res={res}"), "cuda_grouped_mx4:bm=128".into(), "cuda_grouped_mx4:dmix_evict=1".into()];
            let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
            let pd = lower(&g64, 0, &[(Rows, 128)], &mx4::mx4_dev(&cp, if rt == 0 { pins_wd.clone() } else { pins.clone() }, &refs)).unwrap();
            assert!(has_entry(&pd, ent) && !has_def(&pd, "DS41_MX4_DMR_BM 64") && has_def(&pd, "DS41_MX4_DMIX_EVICT 1"), "missing {ent}");
            mx4::check_moe_parity(&g64, run_p(pd), mx4, &mut rng, moe_cfg([128, 24, 6, 512, 576], false, true), ent);
        }
        // Multi-m0 (>256 rows/expert) covers cross-m0 prefetch and epilogue.
        let g_hi = mx4::moe_down_graph(200, [8, 6, 512, 576], 10.0);
        for (rt, ent) in [(1u32, "ds41_mx4_dmr256p_sq"), (0, "ds41_mx4_dmr256p_bf16")] {
            let ks = [format!("cuda_grouped_mx4:routed_ffn={rt}"), "cuda_grouped_mx4:dmhq_max_rpe=0".into(), "cuda_grouped_mx4:dmix_res=2".into(), "cuda_grouped_mx4:bm=128".into(), "cuda_grouped_mx4:dmix_evict=1".into()];
            let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
            let pd = lower(&g_hi, 0, &[(Rows, 200)], &mx4::mx4_dev(&cp, if rt == 0 { pins_wd.clone() } else { pins.clone() }, &refs)).unwrap();
            assert!(has_entry(&pd, ent) && !has_def(&pd, "DS41_MX4_DMR_BM 64") && has_def(&pd, "DS41_MX4_DMIX_EVICT 1"), "missing {ent} m300");
            mx4::check_moe_parity(&g_hi, run_p(pd), mx4, &mut rng, moe_cfg([200, 8, 6, 512, 576], false, true), &format!("{ent}_m300"));
        }
    });
}

fn check_guq_bn128(bm: u32) {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let g = mx4::moe_down_graph(140, [8, 4, 512, 256], 10.0);
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0xB128_5454 ^ u64::from(bm));
        let p_pk = mx4::io_pins(mx4, false);
        let p_pl = p_pk.clone().pin("gate", mx4p).pin("up", mx4p);
        let bm_k = format!("cuda_grouped_mx4:bm={bm}");
        let ks = ["cuda_grouped_mx4:gu_bn128=1", bm_k.as_str()];
        for (planar, ent) in [(false, "ds41_mx4_guq_bn128"), (true, "ds41_mx4_guq_bn128p")] {
            let pins = if planar { p_pl.clone() } else { p_pk.clone() };
            let plan = lower(&g, 0, &[(Rows, 140)], &mx4::mx4_dev(&cp, pins, &ks)).unwrap();
            assert!(has_entry(&plan, ent) && has_def(&plan, "DS41_MX4_GU_BM 64") == (bm == 64));
            let mut cfg = moe_cfg([140, 8, 4, 512, 256], false, true);
            cfg.bf16 = false;
            mx4::check_moe_parity(&g, run_p(plan), mx4, &mut rng, cfg, &format!("{ent}_{bm}"));
        }
    });
}

#[test]
fn guq_bn128_parity() {
    let mx4 = named("mxfp4").unwrap();
    let g = mx4::moe_down_graph(140, [8, 4, 512, 256], 10.0);
    let dev = mx_dev("sm_121", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, false));
    let p_def = lower(&g, 0, &[(Rows, 140)], &dev).unwrap();
    assert!(has_entry(&p_def, "ds41_mx4_guq_bn128") && has_def(&p_def, "DS41_MX4_GM 6"));
    let dev_off = mx4::with_knobs(dev, &["cuda_grouped_mx4:gu_bn128=0"]);
    assert!(has_entry(
        &lower(&g, 0, &[(Rows, 140)], &dev_off).unwrap(),
        "ds41_mx4_gu_q"
    ));
    check_guq_bn128(128);
}

#[test]
fn guq_bn128_m64_parity() {
    check_guq_bn128(64);
}

#[test]
fn dmr_f32_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let g_lo = mx4::moe_down_graph(64, [8, 6, 512, 576], 10.0);
    let d120_f32 = mx_dev("sm_120", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, false));
    let p120_f32 = lower(&g_lo, 0, &[(Rows, 64)], &d120_f32).unwrap();
    assert!(has_entry(&p120_f32, "ds41_mx4_dmr256p_sq_f32"));
    let g = mx4::moe_down_graph(128, [8, 8, 512, 256], 10.0);
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0xD256_F320);
        let p_pk = mx4::io_pins(mx4, false);
        let p_pl = p_pk.clone().pin("wd", mx4p);
        for (res, bm, planar, ent) in [
            (2u32, 128u32, false, "ds41_mx4_dmr256_sq_f32"),
            (2, 64, false, "ds41_mx4_dmr256_sq_f32"),
            (3, 128, false, "ds41_mx4_dmr128_sq_f32"),
            (2, 128, true, "ds41_mx4_dmr256p_sq_f32"),
        ] {
            let kr = format!("cuda_grouped_mx4:dmix_res={res}");
            let kb = format!("cuda_grouped_mx4:bm={bm}");
            let ks = [
                kr.as_str(),
                kb.as_str(),
                "cuda_grouped_mx4:dmix_gn=1",
                "cuda_grouped_mx4:dmix_evict=0",
            ];
            let pins = if planar { p_pl.clone() } else { p_pk.clone() };
            let plan = lower(&g, 0, &[(Rows, 128)], &mx4::mx4_dev(&cp, pins, &ks)).unwrap();
            assert!(has_entry(&plan, ent) && has_def(&plan, "DS41_MX4_DMR_BM 64") == (bm == 64));
            let mut cfg = moe_cfg([128, 8, 8, 512, 256], false, true);
            cfg.bf16 = false;
            mx4::check_moe_parity(&g, run_p(plan), mx4, &mut rng, cfg, &format!("{ent}_{bm}"));
        }
    });
}

#[test]
#[rustfmt::skip]
fn dmr_slab_l2_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let g_big = mx4::moe_down_graph(8192, [8, 6, 5120, 576], 10.0);
    let d_121 = mx_dev("sm_121", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, true));
    let p_121 = lower(&g_big, 0, &[(Rows, 8192)], &d_121).unwrap();
    let s_121 = p_121.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_dmr256p_sq").unwrap();
    let ls_121 = s_121.launches();
    assert!(s_121.kernel.l2_bytes(s_121) > 0 && ls_121.len() > 2);
    assert_eq!(s_121.kernel.l2_window(s_121, 0).unwrap().2, L2Policy::Persist);
    assert_eq!(s_121.kernel.l2_window(s_121, ls_121.len() - 1).unwrap().2, L2Policy::Streaming);
    // 2D sub-chunking keeps L2 <= 12 MiB on sm_121.
    let d_f32 = mx_dev("sm_121", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, false));
    for (m, bf16, want_l) in [(8192u64, true, 15usize), (16_384, true, 21), (24_576, false, 81), (32_768, true, 41), (32_768, false, 121)] {
        let gm = mx4::moe_down_graph(m, [384, 6, 5120, 576], 10.0);
        let pm = lower(&gm, 0, &[(Rows, m)], if bf16 { &d_121 } else { &d_f32 }).unwrap();
        let entry = if bf16 { "ds41_mx4_dmr256p_sq" } else { "ds41_mx4_dmr256p_sq_f32" };
        let sm = pm.steps.iter().find(|s| s.kernel.source().entry() == entry).unwrap();
        assert!(sm.kernel.l2_bytes(sm) <= 12 * 1024 * 1024 && sm.launches().len() == want_l, "m={m} bf16={bf16} l={}", sm.launches().len());
    }
    let g_e1 = mx4::moe_down_graph(10_000, [1, 1, 5120, 576], 10.0);
    let p_e1 = lower(&g_e1, 0, &[(Rows, 10_000)], &mx4::with_knobs(d_f32, &["cuda_grouped_mx4:dmix_l2_mib=8"])).unwrap();
    let s_e1 = p_e1.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_dmr256p_sq_f32").unwrap();
    assert_eq!(s_e1.launches().len(), 57);
    let p_120 = lower(&g_big, 0, &[(Rows, 8192)], &mx_dev("sm_120", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, true))).unwrap();
    let s_120 = p_120.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_dmr256p_sq").unwrap();
    assert!(s_120.kernel.l2_bytes(s_120) == 0 && s_120.launches().len() == 2);
    let cases = [
        (512u64, 256u32, 0u32, 2u32, true, false, 1u32, 1u32, false),
        (1536, 1024, 0, 2, true, true, 1, 1, true),
        (2048, 768, 64, 2, true, true, 1, 1, true),
        (512, 256, 64, 2, true, true, 2, 1, true),
        (512, 256, 64, 2, false, true, 1, 1, true),
        (512, 128, 0, 3, true, false, 1, 0, false),
    ];
    let make_case = |(h, slab, cm, res, bf16, ab, fa, rt, _): (u64, u32, u32, u32, bool, bool, u32, u32, bool)| {
        let base = mx4::moe_down_graph(128, [8, 6, h, 576], 10.0);
        let gx = if ab {
            let mut gb = mx4::with_bias_out(base, h);
            if fa == 2 {
                let add = gb.entries[0].outputs[0].node;
                let (mix, b_id) = (gb.nodes[add.0 as usize].args[0], gb.nodes[add.0 as usize].args[1]);
                let ty = gb.nodes[b_id.0 as usize].ty.clone();
                let sc = push_node(&mut gb, Op::Row(Row(vec![Stage::Act(Act::Silu)])), vec![b_id], ty.clone());
                gb.entries[0].outputs[0].node = push_node(&mut gb, Op::Row(Row(vec![Stage::Add])), vec![mix, sc], ty);
            }
            gb
        } else { base };
        let pins = if rt == 0 { mx4::io_pins(mx4, bf16).pin("wd", mx4p) } else { mx4::io_pins(mx4p, bf16) };
        let ks = [
            format!("cuda_grouped_mx4:routed_ffn={rt}"), "cuda_grouped_mx4:dmhq_max_rpe=0".into(),
            format!("cuda_grouped_mx4:dmix_res={res}"), format!("cuda_grouped_mx4:dmix_slab_n={slab}"),
            format!("cuda_grouped_mx4:dmix_chunk_m={cm}"),
            "cuda_grouped_mx4:dmix_l2_mib=12".into(), format!("cuda_grouped_mx4:fuse_add={fa}"),
        ];
        (gx, pins, ks)
    };
    for c in cases {
        let (gx, pins, ks) = make_case(c);
        let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
        let dev = mx4::with_knobs(mx_dev("sm_121", mx4p, Compute::Bf16).pinned(pins), &refs);
        let plan = lower(&gx, 0, &[(Rows, 128)], &dev).unwrap();
        let st = plan.steps.iter().find(|s| s.kernel.l2_bytes(s) > 0).expect("slab step");
        assert_eq!(st.kernel.overwrites(), c.5 && c.6 == 2);
    }
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0x51AB_1210);
        for c in cases {
            let (h, slab, cm, _, bf16, ab, fa, _, graphs) = c;
            let (gx, pins, ks) = make_case(c);
            let refs: Vec<&str> = ks.iter().map(String::as_str).collect();
            let plan = lower(&gx, 0, &[(Rows, 128)], &mx4::mx4_dev(&cp, pins, &refs)).unwrap();
            let st = plan.steps.iter().find(|s| s.kernel.l2_bytes(s) > 0).expect("slab step");
            assert_eq!(st.kernel.overwrites(), ab && fa == 2);
            let mut exe = run_p(plan);
            exe.launching(Launching { graphs, pdl: false });
            let mut cfg = moe_cfg([128, 8, 6, h as usize, 576], ab, true);
            cfg.bf16 = bf16;
            mx4::check_moe_parity(&gx, exe, mx4, &mut rng, cfg, &format!("slab h={h} s={slab} cm={cm} f={fa}"));
        }
    });
}

#[test]
#[rustfmt::skip]
fn guq_tma_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let (mut rng, pins) = (Noise(0x746D_6133), mx4::io_pins(mx4p, true));
        let ks = ["cuda_grouped_mx4:gu_tma=1", "cuda_grouped_mx4:gu_tma_rows=0", "cuda_grouped_mx4:gu_tma_rpe=0", "cuda_grouped_mx4:gu_bm64_rpe=0"];
        for (r, h, lim, hot, graphs) in [(52u64, 512u64, 10.0f32, false, false), (193, 1536, 10.0, true, false), (512, 1024, 0.0, true, true)] {
            let tk = if graphs { 1u64 } else { 6 };
            let g = mx4::moe_down_graph(r, [8, tk, h, 576], lim);
            let plan = lower(&g, 0, &[(Rows, r)], &mx4::mx4_dev(&cp, pins.clone(), &ks)).unwrap();
            assert!(has_entry(&plan, "ds41_mx4_guq_tma") && has_def(&plan, "DS41_MX4_GM 6"));
            let mut exe = run_p(plan);
            exe.launching(Launching { graphs, pdl: false });
            if graphs {
                let ws = [[8, 576, h as usize], [8, 576, h as usize], [8, h as usize, 576]].map(|s| pack_wt(mx4, s.into(), &mut rng).1);
                for (i, w) in ws.iter().enumerate() { exe.load_weight(i as u32, w).unwrap(); }
                let p_ref = lower(&g, 0, &[(Rows, r)], &mx4::mx4_dev(&cp, pins.clone(), &["cuda_grouped_mx4:gu_tma=0", "cuda_grouped_mx4:gu_bm64_rpe=0"])).unwrap();
                let mut ref_exe = run_p(p_ref);
                for (i, w) in ws.iter().enumerate() { ref_exe.load_weight(i as u32, w).unwrap(); }
                for rep in 0..3u32 {
                    let x: Vec<f32> = (0..r as usize * h as usize).map(|_| rng.draw() * 0.25).collect();
                    let ids: Vec<u32> = (0..r as usize).map(|i| ((i * 5 + rep as usize) % 3) as u32).collect();
                    let gs: Vec<f32> = (0..r as usize).map(|i| 0.1 + 0.03 * ((i + rep as usize) % 7) as f32).collect();
                    let ins = [Tensor::f32(vec![r as usize, h as usize], BF16_FORM.roundtrip(&x)), Tensor::u32(vec![r as usize, 1], ids), Tensor::f32(vec![r as usize, 1], gs)];
                    let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
                    assert_eq!(exe.run(&vs).unwrap()[0].bytes(), ref_exe.run(&vs).unwrap()[0].bytes(), "tma graph replay={rep}");
                }
            } else {
                mx4::check_moe_parity(&g, exe, mx4, &mut rng, moe_cfg([r as usize, 8, 6, h as usize, 576], false, hot), &format!("tma r={r} h={h}"));
            }
        }
    });
}
