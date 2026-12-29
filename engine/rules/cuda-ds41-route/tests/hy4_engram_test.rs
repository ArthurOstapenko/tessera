//! Tests for fused Hy4 Engram lowering and CUDA parity.

use tessera_cuda_ds41_route as _;
use tessera_kernels as _;

use tessera_graph::{DType, DimName::Rows, Graph};
use tessera_lower::form::{BF16_FORM, F32_FORM, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::{find_step, gb10_dev};
use tessera_testkit::{Noise, cosine_f32, x_pair_of};

#[derive(Clone, Copy)]
struct Case {
    hc: u64,
    hid: u64,
    dt: DType,
    w_dt: DType,
    has_vb: bool,
    has_kb: bool,
    mask_mode: u8,
}

fn hy4_graph(c: Case) -> Graph {
    use tessera_graph::{
        Act, Dim, DimExpr, Entry, EntryKind, Op, Output, Role, Row, Stage, TensorType, View,
    };
    use tessera_testkit::graphs::{push_input, push_node};
    let (co, r) = (DimExpr::Const, DimExpr::from(Rows));
    let (ft, wt) = (
        |ds| TensorType::new(ds, c.dt),
        |ds| TensorType::new(ds, c.w_dt),
    );
    let (mut g, mut ins) = (Graph::new(vec![Dim::bounded(Rows, 4096)]), Vec::new());
    let mut add_in = |ty: TensorType| push_input(&mut g, &mut ins, ty, Role::Tokens);
    let (rh, hch) = (
        vec![r.clone(), co(c.hid)],
        vec![r.clone(), co(c.hc), co(c.hid)],
    );
    let h = add_in(ft(hch.clone()));
    let v_in = add_in(ft(rh.clone()));
    let k_in = add_in(ft(vec![r.clone(), co(c.hc * c.hid)]));
    let pg = add_in(wt(vec![co(c.hid)]));
    let nk = add_in(wt(vec![co(c.hc), co(c.hid)]));
    let nq = add_in(wt(vec![co(c.hc), co(c.hid)]));
    let hs = add_in(wt(vec![co(c.hc), co(c.hid)]));
    let vb = c.has_vb.then(|| add_in(wt(vec![co(c.hid)])));
    let kb = c.has_kb.then(|| add_in(wt(vec![co(c.hc), co(c.hid)])));
    let mk = match c.mask_mode {
        1 => Some(add_in(wt(vec![r.clone(), co(1)]))),
        2 => Some(add_in(wt(rh.clone()))),
        _ => None,
    };
    let mut node = |o, a, s| push_node(&mut g, o, a, ft(s));
    let rsh = |s: &[DimExpr]| Op::View(View::Reshape(s.to_vec().into()));
    let exp = |axis, to| Op::View(View::Expand { axis, to: co(to) });
    let st = |s| Op::Row(Row(s));
    let rms = st(vec![Stage::Rms { eps: f32::EPSILON }]);

    let val = vb.map_or(v_in, |b| {
        node(st(vec![Stage::Add]), vec![v_in, b], rh.clone())
    });
    let vr = node(rms.clone(), vec![val], rh.clone());
    let ms = node(st(vec![Stage::Mul]), vec![vr, pg], rh.clone());

    let krsh = node(rsh(&hch), vec![k_in], hch.clone());
    let key = kb.map_or(krsh, |b| {
        node(st(vec![Stage::Add]), vec![krsh, b], hch.clone())
    });
    let kr = node(rms.clone(), vec![key], hch.clone());
    let kn = node(st(vec![Stage::Mul]), vec![kr, nk], hch.clone());
    let hr = node(rms, vec![h], hch.clone());
    let qn = node(st(vec![Stage::Mul]), vec![hr, nq], hch.clone());
    let prod = node(st(vec![Stage::Mul]), vec![kn, qn], hch.clone());
    let mn = node(Op::Mean(2), vec![prod], vec![r.clone(), co(c.hc)]);
    let g_hc = node(
        st(vec![
            Stage::Scale((c.hid as f32).sqrt()),
            Stage::Act(Act::SignedSqrt),
            Stage::Act(Act::Sigmoid),
        ]),
        vec![mn],
        vec![r.clone(), co(c.hc)],
    );
    let gr = node(
        rsh(&[r.clone(), co(c.hc), co(1)]),
        vec![g_hc],
        vec![r.clone(), co(c.hc), co(1)],
    );
    let gate = node(exp(2, c.hid), vec![gr], hch.clone());
    let mr = node(
        rsh(&[r.clone(), co(1), co(c.hid)]),
        vec![ms],
        vec![r.clone(), co(1), co(c.hid)],
    );
    let mexp = node(exp(1, c.hc), vec![mr], hch.clone());
    let branch = node(st(vec![Stage::Mul]), vec![mexp, hs], hch.clone());
    let mg = node(st(vec![Stage::Mul]), vec![mexp, gate], hch.clone());
    let delta = node(st(vec![Stage::Add]), vec![mg, branch], hch.clone());
    let eff = match mk {
        Some(m) => {
            let mh = if c.mask_mode == 1 {
                node(exp(1, c.hid), vec![m], rh)
            } else {
                m
            };
            let mkr = node(
                rsh(&[r.clone(), co(1), co(c.hid)]),
                vec![mh],
                vec![r, co(1), co(c.hid)],
            );
            let mke = node(exp(1, c.hc), vec![mkr], hch.clone());
            node(st(vec![Stage::Mul]), vec![delta, mke], hch.clone())
        }
        None => delta,
    };
    let out = node(st(vec![Stage::Add]), vec![h, eff], hch);
    g.entries.push(Entry {
        kind: EntryKind::Step,
        inputs: ins,
        outputs: vec![Output {
            role: Role::Logits,
            node: out,
        }],
    });
    g
}

fn check_lower(dev: &Device) {
    for rows in [1u64, 4, 64, 4096] {
        for mask_mode in [0u8, 1, 2] {
            let c = Case {
                hc: 4,
                hid: 3072,
                dt: DType::Bf16,
                w_dt: DType::F32,
                has_vb: true,
                has_kb: true,
                mask_mode,
            };
            let p = lower(&hy4_graph(c), 0, &[(Rows, rows)], dev).unwrap();
            let st = find_step(&p, "cuda_hy4_engram");
            assert_eq!(
                (p.steps.len(), st.kernel.source().entry()),
                (1, "tessera_hy4_engram_bf16")
            );
        }
    }
    for (hid, dt) in [
        (130u64, DType::Bf16),
        (4096, DType::Bf16),
        (3072, DType::F32),
    ] {
        let c = Case {
            hc: 4,
            hid,
            dt,
            w_dt: DType::F32,
            has_vb: true,
            has_kb: true,
            mask_mode: 1,
        };
        let p = lower(&hy4_graph(c), 0, &[(Rows, 4)], dev).unwrap();
        assert_eq!(
            find_step(&p, "cuda_hy4_engram").kernel.source().entry(),
            "tessera_hy4_engram_generic"
        );
    }
    let mut off = dev.clone();
    off.knobs.parse("cuda_hy4_engram:enabled=0").unwrap();
    let g = hy4_graph(Case {
        hc: 4,
        hid: 3072,
        dt: DType::Bf16,
        w_dt: DType::F32,
        has_vb: true,
        has_kb: true,
        mask_mode: 0,
    });
    let p_off = lower(&g, 0, &[(Rows, 64)], &off).unwrap();
    assert!(
        p_off
            .steps
            .iter()
            .all(|s| s.kernel.name() != "cuda_hy4_engram")
    );
    let mut cs = dev.clone();
    cs.knobs.parse("cuda_hy4_engram:out_cs=16").unwrap();
    let p_cs = lower(&g, 0, &[(Rows, 64)], &cs).unwrap();
    assert_eq!(p_cs.steps.len(), 1);
    assert_eq!(
        find_step(&p_cs, "cuda_hy4_engram").kernel.name(),
        "cuda_hy4_engram"
    );
}

#[test]
fn hy4_engram_parity() {
    use tessera_interp::{Tensor, run};
    use tessera_run::open;
    use tessera_run_device::testing::runs;
    let dev = gb10_dev(BF16_FORM).pinned(
        Pins::all(BF16_FORM)
            .activations(BF16_FORM)
            .outputs(BF16_FORM),
    );
    check_lower(&dev);
    for s in runs() {
        let base = Device::guess(&s);
        if base.platform.backend != "cuda" {
            continue;
        }
        for (rows, hid, bf16, w_bf16, has_vb, has_kb, mask_mode) in [
            (1usize, 3072usize, true, false, true, true, 0u8),
            (4, 3072, true, false, true, true, 1),
            (64, 3072, true, false, true, true, 0),
            (72, 3072, true, false, true, true, 1),
            (5, 3072, true, true, true, true, 2),
            (6, 3072, true, false, false, false, 0),
            (5, 130, true, false, true, true, 1),
            (4, 4096, true, false, true, true, 0),
            (6, 3072, false, false, true, true, 1),
        ] {
            let (dt, w_dt) = (
                if bf16 { DType::Bf16 } else { DType::F32 },
                if w_bf16 { DType::Bf16 } else { DType::F32 },
            );
            let c = Case {
                hc: 4,
                hid: hid as u64,
                dt,
                w_dt,
                has_vb,
                has_kb,
                mask_mode,
            };
            let c_ref = Case {
                dt: DType::F32,
                w_dt: DType::F32,
                ..c
            };
            let form = if bf16 { BF16_FORM } else { F32_FORM };
            let pl = lower(
                &hy4_graph(c),
                0,
                &[(Rows, rows as u64)],
                &base
                    .clone()
                    .pinned(Pins::all(form).activations(form).outputs(form)),
            )
            .unwrap();
            let want_e = if bf16 && hid.is_multiple_of(8) && hid <= 3072 {
                "tessera_hy4_engram_bf16"
            } else {
                "tessera_hy4_engram_generic"
            };
            assert_eq!(
                find_step(&pl, "cuda_hy4_engram").kernel.source().entry(),
                want_e
            );
            let mut rng =
                Noise(0x41E9_0001 ^ (rows as u64) ^ ((hid as u64) << 8) ^ (mask_mode as u64));
            let mut mk = |sh: Vec<usize>, sc: f32, b: bool| {
                let v: Vec<f32> = (0..sh.iter().product()).map(|_| rng.draw() * sc).collect();
                x_pair_of(sh, v, b)
            };
            let (mut ref_in, mut dev_in) = (Vec::new(), Vec::new());
            let mut push = |(ri, di)| {
                ref_in.push(ri);
                dev_in.push(di);
            };
            for (sh, sc, b) in [
                (vec![rows, 4, hid], 0.5, bf16),
                (vec![rows, hid], 0.4, bf16),
                (vec![rows, 4 * hid], 0.4, bf16),
                (vec![hid], 0.6, w_bf16),
                (vec![4, hid], 0.6, w_bf16),
                (vec![4, hid], 0.6, w_bf16),
                (vec![4, hid], 0.3, w_bf16),
            ] {
                push(mk(sh, sc, b));
            }
            if has_vb {
                push(mk(vec![hid], 0.2, w_bf16));
            }
            if has_kb {
                push(mk(vec![4, hid], 0.2, w_bf16));
            }
            if mask_mode > 0 {
                let sh = if mask_mode == 1 {
                    vec![rows, 1]
                } else {
                    vec![rows, hid]
                };
                let mv: Vec<f32> = (0..sh.iter().product())
                    .map(|i| f32::from(i % 3 != 0))
                    .collect();
                push(x_pair_of(sh, mv, w_bf16));
            }
            let want = run(&hy4_graph(c_ref), &[], 0, &ref_in).unwrap()[0]
                .view()
                .to_f32()
                .unwrap();
            let mut rt = open(pl, &s).unwrap();
            let vs: Vec<_> = dev_in.iter().map(Tensor::view).collect();
            let got = rt.run(&vs).unwrap()[0].view().to_f32().unwrap();
            let cos = cosine_f32(&want, &got);
            let max_d = want
                .iter()
                .zip(&got)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                cos >= 0.9998 && max_d <= if bf16 { 0.03 } else { 1e-4 },
                "r={rows} d={hid} bf={bf16} m={mask_mode}: {cos},{max_d}"
            );
            if rows == 4 && hid == 3072 && bf16 && mask_mode == 1 {
                let p1 = lower(
                    &hy4_graph(c),
                    0,
                    &[(Rows, 1)],
                    &base
                        .clone()
                        .pinned(Pins::all(form).activations(form).outputs(form)),
                )
                .unwrap();
                let mut d1 = dev_in.clone();
                let (h0, v0, k0, m0) = (
                    d1[0].view().to_f32().unwrap()[..4 * hid].to_vec(),
                    d1[1].view().to_f32().unwrap()[..hid].to_vec(),
                    d1[2].view().to_f32().unwrap()[..4 * hid].to_vec(),
                    d1[9].view().to_f32().unwrap()[..1].to_vec(),
                );
                d1[0] = x_pair_of(vec![1, 4, hid], h0, bf16).1;
                d1[1] = x_pair_of(vec![1, hid], v0, bf16).1;
                d1[2] = x_pair_of(vec![1, 4 * hid], k0, bf16).1;
                d1[9] = x_pair_of(vec![1, 1], m0, w_bf16).1;
                let v1: Vec<_> = d1.iter().map(Tensor::view).collect();
                let g1 = open(p1, &s).unwrap().run(&v1).unwrap()[0]
                    .view()
                    .to_f32()
                    .unwrap();
                assert_eq!(&got[..4 * hid], &g1[..], "rows=1 vs rows=4 row-0 mismatch");
            }
        }
    }
}
