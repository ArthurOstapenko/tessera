//! Lowering and Blackwell CUDA parity tests for W4A4 grouped MXFP4.

use tessera_cuda_int8 as _;
use tessera_cuda_linear as _;
use tessera_cuda_mx4 as _;
use tessera_kernels as _;
use tessera_linear as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{Act, Op, Row, Stage};
use tessera_interp::Tensor;
use tessera_lower::form::named;
use tessera_lower::{Compute, lower};
use tessera_rule_cases::testing::{
    cuda::{mx_dev, pack_wt},
    mx4::{self, has_entry},
};
use tessera_testkit::{Noise, cosine_f32, graphs::push_node, max_abs_diff};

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
