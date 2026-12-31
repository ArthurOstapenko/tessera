//! Clamped ReLU^2 zskip and K32 down-mix tests.

use tessera_cuda_relu2 as _;
use tessera_graph::{Act, DimName::Rows, Graph, Op, Row, Stage};
use tessera_interp::{Tensor, run as interp_run};
use tessera_lower::form::{BF16_FORM, named};
use tessera_lower::{Compute, Device, Plan, Shape, Weight, lower};
use tessera_rule_cases::testing::{cuda as tc, mx4 as tm, run_on};
use tessera_testkit::{Noise, cosine_f32, graphs::picked_ffn, graphs::push_node};

fn lo(g: &Graph, r: u64, d: &Device) -> Plan {
    lower(g, 0, &[(Rows, r)], d).unwrap()
}

fn moe(dims: [u64; 4], ops: &[Stage]) -> Graph {
    let mut g = picked_ffn(128, dims, false, false);
    let x0 = g.entries[0].outputs[0].node;
    let ty = g.nodes[x0.0 as usize].ty.clone();
    g.entries[0].outputs[0].node = ops.iter().fold(x0, |x, s| {
        let a = vec![x; 1 + usize::from(*s == Stage::Mul)];
        push_node(&mut g, Op::Row(Row(vec![s.clone()])), a, ty.clone())
    });
    tm::attach_down_mix(g, dims)
}

#[test]
fn clamped_zskip() {
    use Stage::{Act as A, Min, Mul, Scale};
    let (mx4, h) = (named("mxfp4").unwrap(), tm::has_entry);
    let (r, th, s0, s1) = (A(Act::Relu), A(Act::Tanh), Scale(1.0 / 16.0), Scale(16.0));
    let base = tc::mx_dev("sm_121", mx4, Compute::Bf16);
    let on = tm::with_knobs(base.clone(), &["cuda_ds41_pmx4:zskip=1"]);
    #[rustfmt::skip]
    let ms: &[&[Stage]] = &[&[s0.clone(), th.clone(), s1.clone(), r.clone(), Mul],
        &[r.clone(), Mul, s0.clone(), th.clone(), s1.clone()],
        &[r.clone(), Min(16.0), Mul], &[r.clone(), Min(-1.0)], &[s0, th, s1]];
    let g = moe([512, 10, 768, 4096], ms[0]);
    for (rows, nm, sm) in [(1, "ds41_pmx4_dmix", 4384), (8, "ds41_pmx4_dgrp", 5440)] {
        let st = lo(&g, rows, &base).steps.pop().unwrap();
        let txt = tc::step_text(&st);
        assert_eq!((st.kernel.name(), st.kernel.needs().group_bytes), (nm, sm));
        assert!(txt.contains("#define PMX4_K32 1") && txt.contains("#define PMX4_EVICT 3"));
        assert!(rows != 1 || st.launches()[0].shape == Shape::grid((384, 1), 128));
    }
    for (i, ops) in ms.iter().enumerate() {
        let [p1, p8] = [1, 8].map(|r| lo(&moe([512, 10, 768, 4096], ops), r, &on));
        let ok = h(&p1, "ds41_pmx4_dmix_zskip_w4") && h(&p8, "ds41_pmx4_dgrp_zskip_w4");
        assert_eq!(ok && h(&p8, "ds41_pmx4_zskip_red_w4"), i < 3);
    }
    let ks2 = tm::with_knobs(on.clone(), &["cuda_ds41_pmx4:zskip_dgrp_ks=2"]);
    assert!(lo(&g, 8, &ks2).steps.pop().unwrap().launches()[0].args[11].u32() == Some(2));
    let mut pp = tm::io_pins(mx4, true);
    pp.named.push(("wd".into(), named("mxfp4p").unwrap()));
    assert!(h(&lo(&g, 1, &on.pinned(pp)), "ds41_pmx4_dmix"));
    if let Some((plat, s)) = tm::cuda_env() {
        let (gp, cp, mut rng) = (moe([16, 10, 768, 4096], ms[0]), plat.into(), Noise(77));
        let wf: Vec<_> = (0..16 * 4096 * 768).map(|_| rng.draw() - 0.025).collect();
        let (dr, dw) = tc::pack_wt(mx4, vec![16, 768, 4096], &mut rng);
        let refs = [Tensor::f32(vec![16, 4096, 768], mx4.roundtrip(&wf)), dr];
        let wts = [Weight::Packed(mx4, mx4.pack(&wf)), dw];
        for (r, k) in [(1usize, "ds41_pmx4_dmix"), (8, "ds41_pmx4_dgrp")] {
            let xr: Vec<_> = (0..r * 768).map(|_| 0.5 + 0.25 * rng.draw()).collect();
            let it = Tensor::u32(vec![r, 10], [0, 3, 7, 11, 15].repeat(r * 2));
            let gt = Tensor::f32(vec![r, 10], [0.1, 0.25].repeat(r * 5));
            let xb = BF16_FORM.roundtrip(&xr);
            for (bf16, mc, xv) in [(true, 0.998, xb), (false, 0.99999, xr)] {
                let ins = [Tensor::f32(vec![r, 768], xv), it.clone(), gt.clone()];
                let d0 = tm::mx4_dev(&cp, tm::io_pins(mx4, bf16), &[]);
                let d1 = tm::with_knobs(d0.clone(), &["cuda_ds41_pmx4:zskip=1"]);
                let [p0, p1] = [&d0, &d1].map(|d| lo(&gp, r as u64, d));
                assert!(h(&p0, k) && h(&p1, &format!("{k}_zskip_w4")));
                let [y0, y1] = [p0, p1].map(|p| run_on(p, &s, &wts, &ins));
                let w = interp_run(&gp, &refs, 0, &ins).unwrap();
                let [a, b, w] = [&y0, &y1, &w[0]].map(|t| t.floats().unwrap());
                assert!(cosine_f32(a, w) > mc && cosine_f32(b, w) > mc && cosine_f32(a, b) > mc);
            }
        }
    }
}
