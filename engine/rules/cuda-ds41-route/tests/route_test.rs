//! Lowering and CUDA parity tests for `cuda_ds41_route`.

use tessera_cuda_ds41_route as _;
use tessera_cuda_linear as _;
use tessera_graph::DimName::{Experts, Rows, TopK};
use tessera_graph::{DType, Dim, Graph, Op, Role, Stage};
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, Pins};
use tessera_lower::{Device, Step, lower};
use tessera_rule_cases::testing::cuda::{cuda_gb10, cuda_runner};
use tessera_rule_cases::testing::ds41_route::{
    B, Case, check_route_lowers, check_route_parity, dev, route_core, route_graph,
};
use tessera_run::open;
use tessera_run_device::testing::runs;

#[test]
fn route_lowers() {
    check_route_lowers(cuda_gb10("sm_121").into(), "cuda_ds41_route");
}

#[test]
fn route_parity() {
    let Some((set, _)) = cuda_runner() else {
        return;
    };
    let cases: Vec<_> = [
        (384usize, 6usize, true, true, 1.0f32, false, 1usize, None),
        (384, 6, true, true, 1.0, false, 4, Some(0u32)),
        (384, 6, true, true, 1.0, true, 4, Some(0u32)),
        (384, 6, false, true, 1.0, false, 4, Some(5u32)),
        (384, 6, false, true, 1.0, true, 4, Some(256u32)),
        (384, 6, true, true, 1.0, false, 32, None),
        (384, 6, true, true, 1.0, false, 40, Some(0u32)),
        (300, 6, true, true, 1.0, false, 4, None),
        (128, 3, false, true, 1.0, false, 5, None),
        (384, 6, true, false, 0.7, false, 4, None),
    ]
    .into_iter()
    .map(|(e, k, vl, norm, temp, bf16, rows, bos)| Case {
        e,
        k,
        vl,
        norm,
        temp,
        rows,
        bos,
        bf16,
        tie: rows == 32,
    })
    .collect();
    check_route_parity(&set, "cuda_ds41_route", &cases);
}

#[test]
fn route_bos_tie() {
    let cpu = runs().into_iter().find(|s| s.gpu().is_none()).unwrap();
    let dev = Device::guess(&cpu).pinned(Pins::default().activations(BF16_FORM).outputs(BF16_FORM));
    let run_ids = |g: &Graph, ins: &[Tensor]| -> Vec<u32> {
        let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
        let p = lower(g, 0, &[(Rows, 2)], &dev).unwrap();
        let out = open(p, &cpu).unwrap().run(&vs).unwrap();
        out[1].view().as_u32().unwrap().to_vec()
    };
    let (e, k) = (16usize, 6usize);
    let (mut bias, raw, mut gd) = (vec![0.0f32; e], vec![0.0f32; 2 * e], vec![0.0f32; e]);
    bias[..4].fill(5.0);
    // Experts 5 and 6 tie in BF16.
    (bias[5], bias[6], bias[10], gd[10]) = (129.0 / 512.0, 130.0 / 512.0, 50.0, -1.0e9);
    let tf = |s: &[usize], v: Vec<f32>| Tensor::f32(s.into(), v);
    let ek = (e as u64, k as u64);
    let rg = |vl, f, bos: Option<u32>| route_graph(ek, (vl, f, true), 1.0, bos.map(|id| (id, 0)));
    for (vl, f, mk) in [
        (false, false, 1.0f32),
        (true, false, 1.0),
        (true, false, 0.0),
        (true, true, 1.0),
        (true, true, 0.0),
    ] {
        let mut bi = vec![tf(&[2, e], raw.clone()), tf(&[e], bias.clone())];
        if vl {
            bi.extend([tf(&[e], bias.clone()), tf(&[2, 1], vec![mk, mk])]);
        }
        let mut gi = bi.clone();
        gi.extend([tf(&[e], gd.clone()), Tensor::u32(vec![2], vec![0, 7])]);
        let b_ids = run_ids(&rg(vl, f, None), &bi);
        let g_ids = run_ids(&rg(vl, f, Some(0)), &gi);
        assert_eq!(&g_ids[..k], &b_ids[..k], "vl={vl} f={f} mk={mk}");
        assert!(g_ids[..k].contains(&10) && g_ids[..k].contains(&6) && !g_ids[..k].contains(&5));
        assert!(!g_ids[k..].contains(&10), "vl={vl} f={f} mk={mk}");
    }
    // Separate nonzero-BOS check: token 257 must not round to 256.
    let t256 = Tensor::u32(vec![2], vec![256, 257]);
    let nz = [tf(&[2, e], raw), tf(&[e], bias), tf(&[e], gd), t256];
    let nz_ids = run_ids(&rg(false, false, Some(256)), &nz);
    assert!(nz_ids[..k].contains(&10) && !nz_ids[k..].contains(&10));
}

#[test]
fn route_side_lane() {
    let named = tessera_graph::DimName::named;
    let (h, sd) = (named("H"), named("S"));
    let dims = vec![
        Dim::bounded(Rows, 64),
        Dim::fixed(h, 128),
        Dim::fixed(sd, 512),
        Dim::fixed(Experts, 384),
        Dim::fixed(TopK, 6),
    ];
    let mut b = B::new(dims);
    let (re, r1) = ([Rows.into(), Experts.into()], [Rows.into(), 1u64.into()]);
    let rk = [Rows.into(), TopK.into()];
    let f = DType::F32;
    let x = b.port(&[Rows.into(), h.into()], f);
    let wr = b.port(&[Experts.into(), h.into()], f);
    let (bt, bv) = (b.port(&[Experts.into()], f), b.port(&[Experts.into()], f));
    let mk = b.port(&r1, f);
    let wu = b.port(&[sd.into(), h.into()], f);
    let wd = b.port(&[TopK.into(), sd.into()], f);
    let raw = b.f(Op::Matmul, vec![x, wr], &re);
    let (gates, ids) = route_core(&mut b, raw, bt, Some((bv, mk)), None, (false, true, 1.0));
    let sh = b.f(Op::Matmul, vec![x, wu], &[Rows.into(), sd.into()]);
    let down = b.f(Op::Matmul, vec![sh, wd], &rk);
    let out = b.r(Stage::Add, vec![down, gates], &rk);
    let g = b.finish(&[(Role::Logits, out), (Role::Tokens, ids)]);
    let dev = dev(cuda_gb10("sm_121").into(), false);
    let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
    let st = &plan.steps;
    let is_rt = |s: &Step| s.kernel.name() == "cuda_ds41_route";
    let rt = st.iter().position(is_rt).unwrap();
    let made = |s: &Step| s.write == st[rt].reads[0];
    let prod = st[..rt].iter().rposition(made).unwrap();
    let mut outs = vec![(st[rt].write.buffer, st[rt].write.offset)];
    outs.extend(st[rt].also.iter().map(|s| (s.buffer, s.offset)));
    let reads_rt = |s: &Step| s.reads.iter().any(|r| outs.contains(&(r.buffer, r.offset)));
    let join = rt + 1 + st[rt + 1..].iter().position(reads_rt).unwrap();
    assert_eq!((st[rt].lane, st[prod].lane), (3, 3));
    assert!(st[rt + 1..join].iter().any(|s| s.lane == 0));
    let rest = |(i, s): (usize, &Step)| i == rt || i == prod || s.lane == 0;
    assert!(st.iter().enumerate().all(rest));
}
