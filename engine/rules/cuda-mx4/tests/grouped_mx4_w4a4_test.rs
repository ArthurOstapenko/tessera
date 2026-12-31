//! Lowering and Blackwell CUDA parity tests for W4A4 grouped MXFP4.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_cuda_mx4 as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Graph, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, lower};
use tessera_rule_cases::testing::{
    cuda::{mx_dev, pack_wt},
    fixed_src,
    mx4::{self, attach_down_mix, has_entry},
};
use tessera_testkit::{
    Noise, cosine_f32,
    graphs::{picked_ffn, push_node, push_relu2},
    max_abs_diff,
};

fn moe_cfg(dims: [usize; 5], bf16: bool, add_b: bool, hot: bool, min_cos: f32) -> mx4::MoeParity {
    mx4::MoeParity {
        dims,
        bf16,
        add_b,
        hot,
        min_cos,
    }
}

#[test]
fn w4a4_lowering_gates() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let g576 = mx4::moe_down_graph(128, [8, 6, 512, 576], 10.0);
    let d0 = mx_dev("sm_120", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, true));
    let p0 = lower(&g576, 0, &[(Rows, 128)], &d0).unwrap();
    assert!(!has_entry(&p0, "ds41_mx4_quant4_bf16") && !has_entry(&p0, "ds41_mx4_gu4_bn96p_q4"));
    let d1 = mx4::with_knobs(d0.clone(), &["cuda_grouped_mx4:w4a4=1"]);
    for (r, dims, gu, dm) in [
        (
            128u64,
            [8u64, 6, 512, 576],
            "ds41_mx4_gu4_bn96p_q4",
            "ds41_mx4_dm4_256p_sq_bf16",
        ),
        (
            256,
            [16, 6, 5120, 2304],
            "ds41_mx4_gu4_bn96p_q4",
            "ds41_mx4_dm4_256p_sq_bf16",
        ),
        (
            128,
            [8, 6, 384, 256],
            "ds41_mx4_gu4_bn128p_q4",
            "ds41_mx4_dm4_128p_sq_bf16",
        ),
        (
            128,
            [8, 6, 512, 64],
            "ds41_mx4_gu4_bn64p_q4",
            "ds41_mx4_dm4_256p_sq_bf16",
        ),
    ] {
        let g = mx4::moe_down_graph(r, dims, 10.0);
        let p = lower(&g, 0, &[(Rows, r)], &d1).unwrap();
        assert!(has_entry(&p, "ds41_mx4_quant4_bf16") && has_entry(&p, gu) && has_entry(&p, dm));
    }
    let d1_pk = mx4::with_knobs(
        mx_dev("sm_120", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true)),
        &["cuda_grouped_mx4:w4a4=1"],
    );
    let p1_pk = lower(&g576, 0, &[(Rows, 128)], &d1_pk).unwrap();
    assert!(
        has_entry(&p1_pk, "ds41_mx4_gu4_bn96_q4") && has_entry(&p1_pk, "ds41_mx4_dm4_256_sq_bf16")
    );
    let d1_dm = mx4::with_knobs(
        mx_dev("sm_120", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true).pin("wd", mx4p)),
        &["cuda_grouped_mx4:w4a4=1", "cuda_grouped_mx4:routed_ffn=0"],
    );
    let p_dm = lower(&g576, 0, &[(Rows, 128)], &d1_dm).unwrap();
    assert!(has_entry(&p_dm, "ds41_mx4_dm4_256p_bf16"));
    let d2 = mx4::with_knobs(d0, &["cuda_grouped_mx4:w4a4=2"]);
    let p2 = lower(&g576, 0, &[(Rows, 128)], &d2).unwrap();
    assert!(
        has_entry(&p2, "ds41_mx4_gu4_bn96p_q8") && !has_entry(&p2, "ds41_mx4_dm4_256p_sq_bf16")
    );
    let mut gb = mx4::with_bias_out(g576, 512);
    let add = gb.entries[0].outputs[0].node;
    let (mix, b_id) = (
        gb.nodes[add.0 as usize].args[0],
        gb.nodes[add.0 as usize].args[1],
    );
    let ty = gb.nodes[b_id.0 as usize].ty.clone();
    let sc = push_node(
        &mut gb,
        Op::Row(Row(vec![Stage::Act(Act::Silu)])),
        vec![b_id],
        ty.clone(),
    );
    gb.entries[0].outputs[0].node =
        push_node(&mut gb, Op::Row(Row(vec![Stage::Add])), vec![mix, sc], ty);
    let p_ip = lower(
        &gb,
        0,
        &[(Rows, 128)],
        &mx4::with_knobs(d1, &["cuda_grouped_mx4:fuse_add=2"]),
    )
    .unwrap();
    let dm = p_ip
        .steps
        .iter()
        .find(|s| s.kernel.source().entry() == "ds41_mx4_dm4_256p_sq_bf16")
        .unwrap();
    assert!(dm.kernel.overwrites());
}

#[test]
#[rustfmt::skip]
fn w4a4_exact_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0xF4A4_1200);
        // Varying power-of-2 scales lock in `scale_vec::2X` `bid`/`tid` mapping.
        let lut = [-1.0f32, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, -2.0];
        for (h, ffn, bm, planar) in [
            (512usize, 576usize, 128u32, true),
            (512, 576, 64, false),
            (384, 256, 128, true),
            (512, 64, 64, true),
        ] {
            let r = 80usize;
            let g = mx4::moe_down_graph(r as u64, [8, 6, h as u64, ffn as u64], 10.0);
            let form = if planar { mx4p } else { mx4 };
            let pins = if ffn == 576 && h == 512 {
                mx4::io_pins(form, false)
            } else {
                mx4::io_pins(mx4, false).pin("gate", form).pin("up", form)
            };
            let kb = format!("cuda_grouped_mx4:bm={bm}");
            let p2 = lower(&g, 0, &[(Rows, r as u64)], &mx4::mx4_dev(&cp, pins, &["cuda_grouped_mx4:w4a4=2", kb.as_str()])).unwrap();
            let ws_r = [[8, ffn, h], [8, ffn, h], [8, h, ffn]].map(|s| pack_wt(mx4, s.into(), &mut rng));
            let mut x = vec![0.0f32; r * h];
            for row in 0..r {
                for kb_i in 0..(h / 32) {
                    let sc = 2.0f32.powi(((row + 3 * kb_i) % 5) as i32 - 4);
                    for j in 0..32 {
                        x[row * h + kb_i * 32 + j] = sc * lut[(row + kb_i + j) & 7];
                    }
                }
            }
            let ids: Vec<u32> = (0..r * 6).map(|i| ((i * 5 + 1) % 8) as u32).collect();
            let gs: Vec<f32> = (0..r * 6).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect();
            let ins = [Tensor::f32(vec![r, h], x), Tensor::u32(vec![r, 6], ids), Tensor::f32(vec![r, 6], gs)];
            let ref_ws: Vec<_> = ws_r.iter().map(|(wr, _)| wr.clone()).collect();
            let want = tessera_interp::run(&g, &ref_ws, 0, &ins).unwrap()[0].floats().unwrap().to_vec();
            let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
            let mut e2 = run_p(p2);
            for (i, (_, w)) in ws_r.iter().enumerate() {
                e2.load_weight(i as u32, w).unwrap();
            }
            let got = e2.run(&vs).unwrap()[0].floats().unwrap().to_vec();
            let d = max_abs_diff(&want, &got);
            let cos = cosine_f32(&got, &want);
            assert!(cos > 0.999, "exact gu4 h={h} ffn={ffn} bm={bm} p={planar} d={d} cos={cos}");
        }
    });
}

#[test]
#[rustfmt::skip]
fn w4a4_routed_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0xF4A4_1201);
        // Full W4A4 and hybrid routed MoE parity checks.
        for (r, h, ffn, bm, planar, bf16, add_b, w4, ent_gu, ent_dm) in [
            (96usize, 512usize, 576usize, 128u32, true, true, false, 1u32, "ds41_mx4_gu4_bn96p_q4", "ds41_mx4_dm4_256p_sq_bf16"),
            (96, 512, 576, 64, true, false, true, 1, "ds41_mx4_gu4_bn96p_q4", "ds41_mx4_dm4_256p_sq_f32"),
            (96, 512, 576, 128, false, true, true, 1, "ds41_mx4_gu4_bn96_q4", "ds41_mx4_dm4_256_sq_bf16"),
            (96, 384, 256, 128, true, true, false, 1, "ds41_mx4_gu4_bn128p_q4", "ds41_mx4_dm4_128p_sq_bf16"),
            (64, 512, 64, 64, false, false, false, 1, "ds41_mx4_gu4_bn64_q4", "ds41_mx4_dm4_256_sq_f32"),
            (96, 512, 576, 128, true, true, false, 2, "ds41_mx4_gu4_bn96p_q8", "ds41_mx4_dmhq64p_sq"),
        ] {
            let b = mx4::moe_down_graph(r as u64, [8, 6, h as u64, ffn as u64], 10.0);
            let gx = if add_b { mx4::with_bias_out(b, h as u64) } else { b };
            let form = if planar { mx4p } else { mx4 };
            let kw = format!("cuda_grouped_mx4:w4a4={w4}");
            let kb = format!("cuda_grouped_mx4:bm={bm}");
            let plan = lower(&gx, 0, &[(Rows, r as u64)], &mx4::mx4_dev(&cp, mx4::io_pins(form, bf16), &[kw.as_str(), kb.as_str()])).unwrap();
            assert!(has_entry(&plan, ent_gu) && has_entry(&plan, ent_dm), "missing {ent_gu}/{ent_dm}");
            let min_cos = if w4 == 1 { 0.96 } else { 0.985 };
            mx4::check_moe_parity(&gx, run_p(plan), mx4, &mut rng, moe_cfg([r, 8, 6, h, ffn], bf16, add_b, true, min_cos), &format!("w4={w4} h={h} ffn={ffn} bm={bm} p={planar}"));
        }
        // Standalone down-mix (`routed_ffn=0`, unsorted X) parity.
        let gdm = mx4::moe_down_graph(64, [8, 6, 512, 576], 10.0);
        let pdm = lower(&gdm, 0, &[(Rows, 64)], &mx4::mx4_dev(&cp, mx4::io_pins(mx4, true).pin("wd", mx4p), &["cuda_grouped_mx4:w4a4=1", "cuda_grouped_mx4:routed_ffn=0", "cuda_grouped_mx4:bm=64"])).unwrap();
        assert!(has_entry(&pdm, "ds41_mx4_dm4_256p_bf16"));
        mx4::check_moe_parity(&gdm, run_p(pdm), mx4, &mut rng, moe_cfg([64, 8, 6, 512, 576], true, false, false, 0.97), "dm4_unsorted");
    });
}

fn r2_moe(rows: u64, dims: [u64; 4], cap: f32) -> Graph {
    let mut g = picked_ffn(rows, dims, false, false);
    let up = g.entries[0].outputs[0].node;
    let ty = g.nodes[up.0 as usize].ty.clone();
    let mut x = up;
    if cap > 0.0 {
        for st in [
            Stage::Scale(cap.recip()),
            Stage::Act(Act::Tanh),
            Stage::Scale(cap),
        ] {
            x = push_node(&mut g, Op::Row(Row(vec![st])), vec![x], ty.clone());
        }
    }
    g.entries[0].outputs[0].node = push_relu2(&mut g, x, ty);
    attach_down_mix(g, dims)
}

type R2Case = ([usize; 3], u32, [bool; 2], f32, u32, [&'static str; 2]);

#[rustfmt::skip]
const R2_CASES: &[R2Case] = &[
    ([96, 768, 512], 128, [false, true], 16.0, 1, ["ds41_mx4_r24_bn256_q4", "ds41_mx4_dm4_256_sq_bf16"]),
    ([96, 768, 512], 64, [false, false], 16.0, 1, ["ds41_mx4_r24_bn256_q4", "ds41_mx4_dm4_256_sq_f32"]),
    ([96, 768, 512], 128, [true, true], 16.0, 1, ["ds41_mx4_r24_bn256p_q4", "ds41_mx4_dm4_256p_sq_bf16"]),
    ([96, 384, 192], 64, [true, true], 0.0, 1, ["ds41_mx4_r24_bn192p_q4", "ds41_mx4_dm4_128p_sq_bf16"]),
    ([96, 768, 512], 128, [false, true], 16.0, 2, ["ds41_mx4_r24_bn256_q8", "ds41_mx4_dm256_sq_bf16"]),
    ([96, 768, 512], 64, [false, true], 16.0, 3, ["ds41_mx4_r2w256_m64_q4", "ds41_mx4_dm4_256_sq_bf16"]),
    ([96, 768, 512], 128, [false, false], 16.0, 3, ["ds41_mx4_r2w256_m128_q4", "ds41_mx4_dm4_256_sq_f32"]),
    ([96, 768, 512], 128, [false, true], 16.0, 4, ["ds41_mx4_r24_bn256_cp_q4", "ds41_mx4_dm4_256_sq_bf16"]),
    ([96, 768, 512], 64, [false, false], 16.0, 4, ["ds41_mx4_r24_bn256_cp_q4", "ds41_mx4_dm4_256_sq_f32"]),
    ([256, 768, 512], 128, [false, true], 16.0, 5, ["ds41_mx4_r24_bn256_cp_ml_q4", "ds41_mx4_dm4_256_ml_sq_bf16"]),
    ([256, 384, 192], 64, [false, false], 0.0, 5, ["ds41_mx4_r24_bn192_cp_ml_q4", "ds41_mx4_dm4_128_ml_sq_f32"]),
    ([256, 768, 512], 128, [true, true], 16.0, 5, ["ds41_mx4_r24_bn256p_ml_q4", "ds41_mx4_dm4_256p_ml_sq_bf16"]),
    ([256, 768, 512], 128, [false, true], 16.0, 6, ["ds41_mx4_r2w256_m128_ml_q4", "ds41_mx4_dm4_256_ml_sq_bf16"]),
    ([256, 768, 512], 64, [false, false], 16.0, 6, ["ds41_mx4_r2w256_m64_ml_q4", "ds41_mx4_dm4_256_ml_sq_f32"]),
];

#[rustfmt::skip]
fn r2_knobs(w4: u32, bm: u32) -> Vec<String> {
    let mut ks = vec![format!("cuda_grouped_mx4:w4a4={w4}"), format!("cuda_grouped_mx4:bm={bm}")];
    if w4 == 2 {
        ks.extend(["cuda_grouped_mx4:dmix_res=0", "cuda_grouped_mx4:w4a8_wide=0", "cuda_grouped_mx4:dmix_bn256=2"].map(str::to_string));
    }
    ks
}

#[test]
#[rustfmt::skip]
fn w4a4_relu2_lowering() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    let g_lat = r2_moe(4096, [512, 10, 768, 4096], 16.0);
    let dev_pk = mx_dev("sm_121", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true));
    let p0 = lower(&g_lat, 0, &[(Rows, 4096)], &dev_pk).unwrap();
    assert!(!has_entry(&p0, "ds41_mx4_r24_bn256_q4") && !has_entry(&p0, "ds41_mx4_dm4_256_sq_bf16"));
    // Full W4A4 (`w4a4=1`) on BM=128 and BM=64.
    let d1 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=1"]);
    let p1_128 = lower(&g_lat, 0, &[(Rows, 4096)], &d1).unwrap();
    let u1 = p1_128.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_q4").unwrap();
    assert!(has_entry(&p1_128, "ds41_mx4_quant4_bf16") && has_entry(&p1_128, "ds41_mx4_dm4_256_sq_bf16"));
    assert_eq!((u1.kernel.needs().dynamic_shared, u1.kernel.needs().group_threads), (79_104, 512));
    assert_eq!(u1.kernel.launches(u1)[0].args.len(), 15);
    let p1_64 = lower(&g_lat, 0, &[(Rows, 2048)], &d1).unwrap();
    let u64 = p1_64.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_q4").unwrap();
    assert_eq!((u64.kernel.needs().dynamic_shared, u64.kernel.needs().group_threads), (44_032, 256));
    assert!(fixed_src(u64.kernel.source(), tessera_gpukit::backend::Backend::Cuda).contains("DS41_MX4_W4A4_BM 64"));
    // Hybrid `w4a4=2`: W4A4 up (`OUT_MX8`) + W4A8 down.
    let d2 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=2"]);
    let p2_128 = lower(&g_lat, 0, &[(Rows, 4096)], &d2).unwrap();
    let u2 = p2_128.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_q8").unwrap();
    assert!(has_entry(&p2_128, "ds41_mx4_quant4_bf16") && has_entry(&p2_128, "ds41_mx4_dm256ks_bf16"));
    let p2_64 = lower(&g_lat, 0, &[(Rows, 2048)], &d2).unwrap();
    assert!(has_entry(&p2_64, "ds41_mx4_r24_bn256_q8") && has_entry(&p2_64, "ds41_mx4_dm384sq_bf16"));
    assert!(u1.kernel.load(0).unwrap().written * 1.9 < u2.kernel.load(0).unwrap().written);
    // Hybrid `w4a4=3`: W4A8 up (`OUT_MX4`) + W4A4 down.
    let d3 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=3"]);
    let p3_128 = lower(&g_lat, 0, &[(Rows, 4096)], &d3).unwrap();
    assert!(has_entry(&p3_128, "ds41_mx4_quant_bf16") && has_entry(&p3_128, "ds41_mx4_r2w256_m128_q4") && has_entry(&p3_128, "ds41_mx4_dm4_256_sq_bf16"));
    let p3_64 = lower(&g_lat, 0, &[(Rows, 2048)], &d3).unwrap();
    assert!(has_entry(&p3_64, "ds41_mx4_r2w256_m64_q4") && has_entry(&p3_64, "ds41_mx4_dm4_256_sq_bf16"));
    // Check parity cases across sm_120/sm_121, tiles, and fallback.
    for chip in ["sm_120", "sm_121"] {
        for &([r, h, ffn], bm, [planar, bf16], cap, w4, [up, dn]) in R2_CASES {
            let form = if planar { mx4p } else { mx4 };
            let ks = r2_knobs(w4, bm);
            let kr: Vec<&str> = ks.iter().map(String::as_str).collect();
            let dev = mx4::with_knobs(mx_dev(chip, form, Compute::Bf16).pinned(mx4::io_pins(form, bf16)), &kr);
            let p = lower(&r2_moe(r as u64, [8, 6, h as u64, ffn as u64], cap), 0, &[(Rows, r as u64)], &dev).unwrap();
            assert!(has_entry(&p, up) && has_entry(&p, dn), "{chip} missing {up}/{dn}");
        }
    }
    let d1_pl = mx4::with_knobs(mx_dev("sm_120", mx4p, Compute::Bf16).pinned(mx4::io_pins(mx4p, true)), &["cuda_grouped_mx4:w4a4=1"]);
    for (dev, dims, up, dn) in [
        (&d1, [8u64, 6, 768, 576], "ds41_mx4_r24_bn192_q4", "ds41_mx4_dm4_256_sq_bf16"),
        (&d1, [8, 6, 384, 128], "ds41_mx4_r24_bn128_q4", "ds41_mx4_dm4_128_sq_bf16"),
        (&d1_pl, [16, 4, 768, 4096], "ds41_mx4_r24_bn256p_q4", "ds41_mx4_dm4_256p_sq_bf16"),
        (&d1_pl, [8, 4, 768, 576], "ds41_mx4_r24_bn192p_q4", "ds41_mx4_dm4_256p_sq_bf16"),
    ] {
        let p = lower(&r2_moe(128, dims, 16.0), 0, &[(Rows, 128)], dev).unwrap();
        assert!(has_entry(&p, up) && has_entry(&p, dn), "missing {up}/{dn}");
    }
    let p_sw3 = lower(&mx4::moe_down_graph(128, [8, 6, 512, 576], 10.0), 0, &[(Rows, 128)], &d3).unwrap();
    assert!(!has_entry(&p_sw3, "ds41_mx4_r2w256_m64_q4") && !has_entry(&p_sw3, "ds41_mx4_gu4_bn96_q4"));
    // Async W4A4 up (4) and M-loop modes (5, 6).
    let g8k = r2_moe(8192, [512, 10, 768, 4096], 16.0);
    let d4 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=4"]);
    let p4 = lower(&g8k, 0, &[(Rows, 8192)], &d4).unwrap();
    let u4 = p4.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_cp_q4").unwrap();
    assert_eq!((u4.kernel.needs().dynamic_shared, u4.kernel.needs().group_threads), (75_776, 512));
    let p4_64 = lower(&g_lat, 0, &[(Rows, 2048)], &d4).unwrap();
    let u4_64 = p4_64.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_cp_q4").unwrap();
    assert_eq!((u4_64.kernel.needs().dynamic_shared, u4_64.kernel.needs().group_threads), (66_560, 256));
    let d5 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=5", "cuda_grouped_mx4:dmix_evict=1"]);
    let p5 = lower(&g8k, 0, &[(Rows, 8192)], &d5).unwrap();
    let u5 = p5.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_r24_bn256_cp_ml_q4").unwrap();
    let dm5 = p5.steps.iter().find(|s| s.kernel.source().entry() == "ds41_mx4_dm4_256_ml_sq_bf16").unwrap();
    let s5u = fixed_src(u5.kernel.source(), tessera_gpukit::backend::Backend::Cuda);
    let s5d = fixed_src(dm5.kernel.source(), tessera_gpukit::backend::Backend::Cuda);
    assert!(s5u.contains("DS41_MX4_W4A4_CP 1") && s5u.contains("DS41_MX4_W4A4_ML 1") && s5u.contains("DS41_MX4_DMIX_EVICT 1") && s5d.contains("DS41_MX4_DMIX_EVICT 1"));
    assert_eq!(u5.kernel.launches(u5)[0].shape, tessera_lower::Shape::grid((16, 592), 512));
    assert_eq!(dm5.kernel.launches(dm5)[1].shape, tessera_lower::Shape::grid((3, 592), 512));
    assert!(u5.kernel.load(0).unwrap().reads[0] < u4.kernel.load(0).unwrap().reads[0] * 0.6);
    let d6 = mx4::with_knobs(dev_pk.clone(), &["cuda_grouped_mx4:w4a4=6"]);
    let p6 = lower(&g8k, 0, &[(Rows, 8192)], &d6).unwrap();
    assert!(has_entry(&p6, "ds41_mx4_quant_bf16") && has_entry(&p6, "ds41_mx4_r2w256_m128_ml_q4") && has_entry(&p6, "ds41_mx4_dm4_256_ml_sq_bf16"));
    let p_sw5 = lower(&mx4::moe_down_graph(256, [8, 6, 512, 576], 10.0), 0, &[(Rows, 256)], &d5).unwrap();
    assert!(has_entry(&p_sw5, "ds41_mx4_gu4_bn96_cp_ml_q4") && has_entry(&p_sw5, "ds41_mx4_dm4_256_ml_sq_bf16"));
    let d120 = mx_dev("sm_120", mx4, Compute::Bf16).pinned(mx4::io_pins(mx4, true));
    let p_255 = lower(&r2_moe(255, [512, 10, 768, 4096], 16.0), 0, &[(Rows, 255)], &d120).unwrap();
    let p_256 = lower(&r2_moe(256, [512, 10, 768, 4096], 16.0), 0, &[(Rows, 256)], &d120).unwrap();
    assert!(!has_entry(&p_255, "ds41_mx4_dm256ks_bf16") && has_entry(&p_256, "ds41_mx4_dm256ks_bf16"));
    let d5_dm = mx4::with_knobs(dev_pk, &["cuda_grouped_mx4:w4a4=5", "cuda_grouped_mx4:routed_ffn=0"]);
    let p_dm5 = lower(&mx4::moe_down_graph(256, [8, 6, 512, 576], 10.0), 0, &[(Rows, 256)], &d5_dm).unwrap();
    assert!(has_entry(&p_dm5, "ds41_mx4_dm4_256_ml_bf16"));
}

#[test]
#[rustfmt::skip]
fn w4a4_relu2_error() {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let q_mx4 = |xs: &[f32]| -> (Vec<f32>, Vec<u8>) {
        let (mut out, mut scs) = (vec![0.0f32; xs.len()], Vec::with_capacity(xs.len() / 32));
        for (bi, blk) in xs.as_chunks::<32>().0.iter().enumerate() {
            let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            if amax == 0.0 { scs.push(0); continue; }
            let u = (amax * 0.16666667f32).to_bits();
            let e = (((u >> 23) as i32) - 127 + i32::from((u & 0x7FFFFF) != 0)).clamp(-126, 127);
            let (sc, inv) = (f32::from_bits(((e + 127) as u32) << 23), f32::from_bits(((127 - e) as u32) << 23));
            scs.push((e + 127) as u8);
            for (j, &v) in blk.iter().enumerate() {
                let av = (v * inv).abs();
                let best = E2M1.iter().copied().min_by(|a, b| (av - a).abs().total_cmp(&(av - b).abs())).unwrap();
                out[bi * 32 + j] = best.copysign(v) * sc;
            }
        }
        (out, scs)
    };
    let mut rng = Noise(0x2E10_4096);
    let (m, k, n) = (8usize, 256usize, 512usize);
    let wu = q_mx4(&(0..n * k).map(|_| rng.draw() * (k as f32).sqrt().recip()).collect::<Vec<_>>()).0;
    let wd = q_mx4(&(0..k * n).map(|_| rng.draw() * (n as f32).sqrt().recip()).collect::<Vec<_>>()).0;
    let r2 = |y: f32| { let v = 16.0 * (y / 16.0).clamp(-8.0, 8.0).tanh(); v.max(0.0).powi(2) };
    let mm = |x: &[f32], w: &[f32], rows: usize, cols: usize, kk: usize| -> Vec<f32> {
        (0..rows * cols).map(|i| { let (r, c) = (i / cols, i % cols); (0..kk).map(|j| x[r * kk + j] * w[c * kk + j]).sum() }).collect()
    };
    let x: Vec<f32> = (0..m * k).map(|_| rng.draw()).collect();
    let (x4, _) = q_mx4(&x);
    // Negative shift yields ~90% exact zeros after ReLU^2.
    let h_ref: Vec<f32> = mm(&x, &wu, m, n, k).into_iter().map(|v| r2(v - 0.72)).collect();
    let h_u4: Vec<f32> = mm(&x4, &wu, m, n, k).into_iter().map(|v| r2(v - 0.72)).collect();
    let (h_q4, sc_ref) = q_mx4(&h_ref);
    let (h_u4q4, _) = q_mx4(&h_u4);
    assert!(sc_ref.contains(&0) && sc_ref.iter().all(|&s| s <= 254), "zero sentinel collision");
    let o_ref = mm(&h_ref, &wd, m, k, n);
    let (c1, c2, c3) = (
        cosine_f32(&mm(&h_u4q4, &wd, m, k, n), &o_ref),
        cosine_f32(&mm(&h_u4, &wd, m, k, n), &o_ref),
        cosine_f32(&mm(&h_q4, &wd, m, k, n), &o_ref),
    );
    assert!(cosine_f32(&h_q4, &h_ref) > 0.985, "sparse relu2 OUT_MX4 cos too low");
    assert!(c1 > 0.94 && c2 > 0.96 && c3 > 0.985 && c3 > c2, "c1={c1} c2={c2} c3={c3}");
}

#[test]
#[rustfmt::skip]
fn w4a4_relu2_parity() {
    let (mx4, mx4p) = (named("mxfp4").unwrap(), named("mxfp4p").unwrap());
    mx4::with_cuda(|cp, run_p| {
        let mut rng = Noise(0xF4A4_2E10);
        for &([r, h, ffn], bm, [planar, bf16], cap, w4, [ent_u, ent_d]) in R2_CASES {
            let g = r2_moe(r as u64, [8, 6, h as u64, ffn as u64], cap);
            let form = if planar { mx4p } else { mx4 };
            let ks = r2_knobs(w4, bm);
            let kr: Vec<&str> = ks.iter().map(String::as_str).collect();
            let plan = lower(&g, 0, &[(Rows, r as u64)], &mx4::mx4_dev(&cp, mx4::io_pins(form, bf16), &kr)).unwrap();
            assert!(has_entry(&plan, ent_u) && has_entry(&plan, ent_d), "missing {ent_u}/{ent_d}");
            let ws = [[8, ffn, h], [8, h, ffn]].map(|s| pack_wt(mx4, s.into(), &mut rng));
            let mut x: Vec<f32> = (0..r * h).map(|_| rng.draw() * 0.5).collect();
            // Zero first two rows to exercise zero-block skipping.
            x[..2 * h].fill(0.0);
            let ins = [
                Tensor::f32(vec![r, h], if bf16 { BF16_FORM.roundtrip(&x) } else { x }),
                Tensor::u32(vec![r, 6], (0..r * 6).map(|i| ((i * 5 + 1) % 8) as u32).collect()),
                Tensor::f32(vec![r, 6], (0..r * 6).map(|i| 0.1 + 0.05 * (i % 4) as f32).collect()),
            ];
            let ref_ws: Vec<_> = ws.iter().map(|(wr, _)| wr.clone()).collect();
            let want = tessera_interp::run(&g, &ref_ws, 0, &ins).unwrap()[0].floats().unwrap().to_vec();
            let mut exe = run_p(plan);
            for (i, (_, w)) in ws.iter().enumerate() { exe.load_weight(i as u32, w).unwrap(); }
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = exe.run(&views).unwrap()[0].floats().unwrap().to_vec();
            assert!(got[..2 * h].iter().all(|&v| v == 0.0), "zero rows must stay exact zero");
            let cos = cosine_f32(&got, &want);
            let min_cos = match w4 { 3 | 6 => 0.985, 2 => 0.97, _ => 0.94 };
            assert!(cos > min_cos, "r2 w4={w4} h={h} ffn={ffn} bm={bm} p={planar} cos={cos}");
        }
    });
}
