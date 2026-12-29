//! Lowering and CUDA parity tests for DeepSeek-V4.1 Engram gating.

use tessera_cuda_ds41_route as _;
use tessera_cuda_linear as _;
use tessera_hca as _;
use tessera_kernels as _;

use tessera_graph::DimName::Rows;
use tessera_graph::{
    Act, DType, Dim, DimExpr, Entry, EntryKind, Graph, Op, Output, Role, Row, Stage, TensorType,
    View,
};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::{
    assert_close, cuda_runs, find_step, gb10_dev, gpu_out, ref_out, step_entry, with_knobs,
};
use tessera_testkit::graphs::{push_input, push_node};
use tessera_testkit::{Noise, x_pair_of};

fn engram_graph(
    hc: u64,
    hid: u64,
    dt: DType,
    w_dt: DType,
    mask: bool,
    msl: Option<(u64, u64)>,
) -> Graph {
    let (c, r) = (DimExpr::Const, DimExpr::from(Rows));
    let (ft, wt) = (|ds| TensorType::new(ds, dt), |ds| TensorType::new(ds, w_dt));
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 6144)]), Vec::new());
    let mut inp = |ty| push_input(&mut g, &mut ins, ty, Role::Tokens);
    let (hch, rhc) = (vec![r.clone(), c(hc), c(hid)], vec![r.clone(), c(hc)]);
    let (rh, rkh) = (vec![r.clone(), c(hid)], vec![r.clone(), c(hc * hid)]);
    let (h, kv) = (
        inp(ft(hch.clone())),
        inp(ft(vec![r.clone(), c((hc + 1) * hid)])),
    );
    let (qw, kw) = (inp(wt(vec![c(hc), c(hid)])), inp(wt(vec![c(hc), c(hid)])));
    let lead = msl.map_or_else(|| r.clone(), |(w, _)| c(w));
    let mk = mask.then(|| inp(wt(vec![lead.clone(), c(1)])));
    let mut op = |o, a, s| push_node(&mut g, o, a, ft(s));
    let sl = |axis, start, len| Op::View(View::Slice { axis, start, len });
    let rsh = |s: &[DimExpr]| Op::View(View::Reshape(s.to_vec().into()));
    let exp = |axis, to| Op::View(View::Expand { axis, to: c(to) });
    let rw = |s| Op::Row(Row(s));
    let ksl = op(sl(1, c(0), c(hc * hid)), vec![kv], rkh);
    let keys = op(rsh(&hch), vec![ksl], hch.clone());
    let vsl = op(sl(1, c(hc * hid), c(hid)), vec![kv], rh);
    let r1h = vec![r.clone(), c(1), c(hid)];
    let vr = op(rsh(&r1h), vec![vsl], r1h);
    let val = op(exp(1, hc), vec![vr], hch.clone());
    let rms = rw(vec![Stage::Rms { eps: 1e-20 }]);
    let (hr, kr) = (
        op(rms.clone(), vec![h], hch.clone()),
        op(rms, vec![keys], hch.clone()),
    );
    let qn = op(rw(vec![Stage::Mul]), vec![hr, qw], hch.clone());
    let kn = op(rw(vec![Stage::Mul]), vec![kr, kw], hch.clone());
    let prod = op(rw(vec![Stage::Mul]), vec![qn, kn], hch.clone());
    let mn = op(Op::Mean(2), vec![prod], rhc.clone());
    let st = vec![
        Stage::Scale((hid as f32).sqrt()),
        Stage::Act(Act::SignedSqrt),
        Stage::Act(Act::Sigmoid),
    ];
    let sc = op(rw(st), vec![mn], rhc.clone());
    let ghc = match mk {
        Some(m) => {
            let mut me = op(exp(1, hc), vec![m], vec![lead, c(hc)]);
            if let Some((_, s0)) = msl {
                me = op(sl(0, c(s0), r.clone()), vec![me], rhc.clone());
            }
            op(rw(vec![Stage::Mul]), vec![sc, me], rhc)
        }
        None => sc,
    };
    let rh1 = vec![r, c(hc), c(1)];
    let gr = op(rsh(&rh1), vec![ghc], rh1);
    let gate = op(exp(2, hid), vec![gr], hch.clone());
    let vg = op(rw(vec![Stage::Mul]), vec![val, gate], hch.clone());
    let node = op(rw(vec![Stage::Add]), vec![h, vg], hch);
    let outputs = vec![Output {
        role: Role::Logits,
        node,
    }];
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs,
    });
    g
}

#[test]
fn ds41_engram_parity() {
    let (k, fast, generic) = (
        "cuda_ds41_engram",
        "tessera_ds41_engram_bf16_s2",
        "tessera_ds41_engram_generic",
    );
    let dev = gb10_dev(BF16_FORM).pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    for (mask, msl) in [(false, None), (true, Some((24576u64, 6144u64)))] {
        let g = engram_graph(4, 5120, DType::Bf16, DType::F32, mask, msl);
        let p = lower(&g, 0, &[(Rows, 6144)], &dev).unwrap();
        assert_eq!((p.steps.len(), step_entry(find_step(&p, k))), (1, fast));
    }
    let g_gen = engram_graph(4, 130, DType::Bf16, DType::F32, false, None);
    assert_eq!(
        step_entry(find_step(&lower(&g_gen, 0, &[(Rows, 8)], &dev).unwrap(), k)),
        generic
    );
    let g_bf = engram_graph(4, 5120, DType::Bf16, DType::F32, false, None);
    let p_off = lower(
        &g_bf,
        0,
        &[(Rows, 6144)],
        &with_knobs(dev, k, &["enabled=0"]),
    )
    .unwrap();
    assert!(p_off.steps.iter().all(|s| s.kernel.name() != k));

    for s in cuda_runs() {
        let base = Device::guess(&s);
        for (rows, hid, bf16, w_bf16, mask, msl) in [
            (7usize, 5120usize, true, false, false, None),
            (64, 5120, true, false, true, None),
            (72, 5120, true, false, true, None),
            (6, 5120, true, false, true, Some((24u64, 6u64))),
            (5, 256, true, true, true, None),
            (5, 130, true, false, false, None),
            (6, 5120, false, false, true, None),
        ] {
            let dt = if bf16 { DType::Bf16 } else { DType::F32 };
            let w_dt = if w_bf16 { DType::Bf16 } else { DType::F32 };
            let g = engram_graph(4, hid as u64, dt, w_dt, mask, msl);
            let g_ref = engram_graph(4, hid as u64, DType::F32, DType::F32, mask, msl);
            let form = if bf16 { BF16_FORM } else { F32_FORM };
            let ps = Pins::all(form).activations(form).outputs(form);
            let pl = lower(&g, 0, &[(Rows, rows as u64)], &base.clone().pinned(ps)).unwrap();
            let want_entry = if bf16 && hid.is_multiple_of(8) && hid <= 5120 {
                fast
            } else {
                generic
            };
            assert_eq!(step_entry(find_step(&pl, k)), want_entry);
            let mut rng = Noise(0xE19A_0001 ^ (rows as u64) ^ ((hid as u64) << 8));
            let mut mk = |sh: Vec<usize>, sc: f32, b: bool| {
                let v: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * sc).collect();
                x_pair_of(sh, v, b)
            };
            let ((hr, hd), (kr, kd)) = (
                mk(vec![rows, 4, hid], 0.5, bf16),
                mk(vec![rows, 5 * hid], 0.4, bf16),
            );
            let ((qr, qd), (wr, wd)) =
                (mk(vec![4, hid], 0.6, w_bf16), mk(vec![4, hid], 0.6, w_bf16));
            let (mut ref_in, mut dev_in) = (vec![hr, kr, qr, wr], vec![hd, kd, qd, wd]);
            if mask {
                let ml = msl.map_or(rows, |(w, _)| w as usize);
                let mv: Vec<f32> = (0..ml)
                    .map(|i| f32::from(!((i % 3 == 0) ^ (6..10).contains(&i))))
                    .collect();
                let (mr, md) = x_pair_of(vec![ml, 1], mv, w_bf16);
                ref_in.push(mr);
                dev_in.push(md);
            }
            let want = ref_out(&g_ref, &[], &ref_in);
            let got = gpu_out(pl, &s, &[], &dev_in);
            assert_close(
                &want,
                &got,
                0.9998,
                0.03,
                &format!("r={rows} d={hid} bf={bf16}"),
            );
        }
    }
}
