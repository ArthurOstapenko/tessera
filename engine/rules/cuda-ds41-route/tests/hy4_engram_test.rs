//! Tests for fused Hy4 Engram lowering and CUDA parity.

use tessera_cuda_ds41_route as _;
use tessera_kernels as _;

use tessera_graph::{DType, DimName::Rows, Graph};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored, Pins};
use tessera_lower::{Device, lower};
use tessera_rule_cases::testing::cuda::{
    assert_close, cuda_runs, find_step, gb10_dev, gpu_out, ref_out, step_entry, with_knobs,
};
use tessera_testkit::{Noise, x_pair_of};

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

fn mk_case(hid: u64, dt: DType, w_dt: DType, vb: bool, kb: bool, mask_mode: u8) -> Case {
    Case {
        hc: 4,
        hid,
        dt,
        w_dt,
        has_vb: vb,
        has_kb: kb,
        mask_mode,
    }
}

fn io_pins(f: &'static dyn Stored) -> Pins {
    Pins::all(f).activations(f).outputs(f)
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
    let mut add_in = |ty| push_input(&mut g, &mut ins, ty, Role::Tokens);
    let (rh, hch) = (
        vec![r.clone(), co(c.hid)],
        vec![r.clone(), co(c.hc), co(c.hid)],
    );
    let wh = vec![co(c.hc), co(c.hid)];
    let (h, v_in) = (add_in(ft(hch.clone())), add_in(ft(rh.clone())));
    let k_in = add_in(ft(vec![r.clone(), co(c.hc * c.hid)]));
    let (pg, nk) = (add_in(wt(vec![co(c.hid)])), add_in(wt(wh.clone())));
    let (nq, hs) = (add_in(wt(wh.clone())), add_in(wt(wh.clone())));
    let vb = c.has_vb.then(|| add_in(wt(vec![co(c.hid)])));
    let kb = c.has_kb.then(|| add_in(wt(wh)));
    let mk = match c.mask_mode {
        1 => Some(add_in(wt(vec![r.clone(), co(1)]))),
        2 => Some(add_in(wt(rh.clone()))),
        _ => None,
    };
    let mut nd = |o, a, s| push_node(&mut g, o, a, ft(s));
    let rsh = |s: &[DimExpr]| Op::View(View::Reshape(s.to_vec().into()));
    let exp = |axis, to| Op::View(View::Expand { axis, to: co(to) });
    let st = |s| Op::Row(Row(s));
    let rms = st(vec![Stage::Rms { eps: f32::EPSILON }]);
    let val = vb.map_or(v_in, |b| {
        nd(st(vec![Stage::Add]), vec![v_in, b], rh.clone())
    });
    let vr = nd(rms.clone(), vec![val], rh.clone());
    let ms = nd(st(vec![Stage::Mul]), vec![vr, pg], rh.clone());
    let krsh = nd(rsh(&hch), vec![k_in], hch.clone());
    let key = kb.map_or(krsh, |b| {
        nd(st(vec![Stage::Add]), vec![krsh, b], hch.clone())
    });
    let kr = nd(rms.clone(), vec![key], hch.clone());
    let kn = nd(st(vec![Stage::Mul]), vec![kr, nk], hch.clone());
    let hr = nd(rms, vec![h], hch.clone());
    let qn = nd(st(vec![Stage::Mul]), vec![hr, nq], hch.clone());
    let prod = nd(st(vec![Stage::Mul]), vec![kn, qn], hch.clone());
    let rhc = vec![r.clone(), co(c.hc)];
    let mn = nd(Op::Mean(2), vec![prod], rhc.clone());
    let gs = vec![
        Stage::Scale((c.hid as f32).sqrt()),
        Stage::Act(Act::SignedSqrt),
        Stage::Act(Act::Sigmoid),
    ];
    let g_hc = nd(st(gs), vec![mn], rhc);
    let rh1 = vec![r.clone(), co(c.hc), co(1)];
    let gr = nd(rsh(&rh1), vec![g_hc], rh1);
    let gate = nd(exp(2, c.hid), vec![gr], hch.clone());
    let r1h = vec![r, co(1), co(c.hid)];
    let mr = nd(rsh(&r1h), vec![ms], r1h.clone());
    let mexp = nd(exp(1, c.hc), vec![mr], hch.clone());
    let branch = nd(st(vec![Stage::Mul]), vec![mexp, hs], hch.clone());
    let mg = nd(st(vec![Stage::Mul]), vec![mexp, gate], hch.clone());
    let delta = nd(st(vec![Stage::Add]), vec![mg, branch], hch.clone());
    let eff = match mk {
        Some(m) => {
            let mh = if c.mask_mode == 1 {
                nd(exp(1, c.hid), vec![m], rh)
            } else {
                m
            };
            let mkr = nd(rsh(&r1h), vec![mh], r1h);
            let mke = nd(exp(1, c.hc), vec![mkr], hch.clone());
            nd(st(vec![Stage::Mul]), vec![delta, mke], hch.clone())
        }
        None => delta,
    };
    let node = nd(st(vec![Stage::Add]), vec![h, eff], hch);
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

fn check_lower(dev: &Device) {
    let (k, fast, generic) = (
        "cuda_hy4_engram",
        "tessera_hy4_engram_bf16",
        "tessera_hy4_engram_generic",
    );
    for rows in [1u64, 4, 64, 4096] {
        for mask_mode in [0u8, 1, 2] {
            let c = mk_case(3072, DType::Bf16, DType::F32, true, true, mask_mode);
            let p = lower(&hy4_graph(c), 0, &[(Rows, rows)], dev).unwrap();
            assert_eq!((p.steps.len(), step_entry(find_step(&p, k))), (1, fast));
        }
    }
    for (hid, dt) in [
        (130u64, DType::Bf16),
        (4096, DType::Bf16),
        (3072, DType::F32),
    ] {
        let c = mk_case(hid, dt, DType::F32, true, true, 1);
        let p = lower(&hy4_graph(c), 0, &[(Rows, 4)], dev).unwrap();
        assert_eq!(step_entry(find_step(&p, k)), generic);
    }
    let g = hy4_graph(mk_case(3072, DType::Bf16, DType::F32, true, true, 0));
    let p_off = lower(
        &g,
        0,
        &[(Rows, 64)],
        &with_knobs(dev.clone(), k, &["enabled=0"]),
    )
    .unwrap();
    assert!(p_off.steps.iter().all(|s| s.kernel.name() != k));
    let p_cs = lower(
        &g,
        0,
        &[(Rows, 64)],
        &with_knobs(dev.clone(), k, &["out_cs=16"]),
    )
    .unwrap();
    assert_eq!(
        (p_cs.steps.len(), find_step(&p_cs, k).kernel.name()),
        (1, k)
    );
}

#[test]
fn hy4_engram_parity() {
    let dev = gb10_dev(BF16_FORM).pinned(io_pins(BF16_FORM));
    check_lower(&dev);
    for s in cuda_runs() {
        let base = Device::guess(&s);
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
            let dt = if bf16 { DType::Bf16 } else { DType::F32 };
            let w_dt = if w_bf16 { DType::Bf16 } else { DType::F32 };
            let c = mk_case(hid as u64, dt, w_dt, has_vb, has_kb, mask_mode);
            let c_ref = Case {
                dt: DType::F32,
                w_dt: DType::F32,
                ..c
            };
            let form = if bf16 { BF16_FORM } else { F32_FORM };
            let ld = base.clone().pinned(io_pins(form));
            let pl = lower(&hy4_graph(c), 0, &[(Rows, rows as u64)], &ld).unwrap();
            let want_e = if bf16 && hid.is_multiple_of(8) && hid <= 3072 {
                "tessera_hy4_engram_bf16"
            } else {
                "tessera_hy4_engram_generic"
            };
            assert_eq!(step_entry(find_step(&pl, "cuda_hy4_engram")), want_e);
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
            let want = ref_out(&hy4_graph(c_ref), &[], &ref_in);
            let got = gpu_out(pl, &s, &[], &dev_in);
            let tol = if bf16 { 0.03 } else { 1e-4 };
            assert_close(
                &want,
                &got,
                0.9998,
                tol,
                &format!("r={rows} d={hid} bf={bf16} m={mask_mode}"),
            );
            if rows == 4 && hid == 3072 && bf16 && mask_mode == 1 {
                let p1 = lower(&hy4_graph(c), 0, &[(Rows, 1)], &ld).unwrap();
                let mut d1 = dev_in.clone();
                for (idx, sh, len, b) in [
                    (0, vec![1, 4, hid], 4 * hid, bf16),
                    (1, vec![1, hid], hid, bf16),
                    (2, vec![1, 4 * hid], 4 * hid, bf16),
                    (9, vec![1, 1], 1, w_bf16),
                ] {
                    let v = d1[idx].view().to_f32().unwrap()[..len].to_vec();
                    d1[idx] = x_pair_of(sh, v, b).1;
                }
                let g1 = gpu_out(p1, &s, &[], &d1);
                assert_eq!(&got[..4 * hid], &g1[..], "rows=1 vs rows=4 row-0 mismatch");
            }
        }
    }
}
