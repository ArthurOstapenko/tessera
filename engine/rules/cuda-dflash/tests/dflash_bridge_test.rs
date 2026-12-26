//! Knobs, CUDA parity, int4_g32, and guard tests for `cuda_dflash_bridge`.

mod common;

use common::{
    cdev, check_other_backends, fv, has, j1, lo as raw_lo, no_r, pins_all, pt, rs, run_plan,
};
use tessera_cuda_dflash::{ENTRIES as ALL, RULE};
use tessera_graph::{Act, Bf16, DType, Dim, DimName::*, Graph, PathSeg};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F16_FORM as F16, F32_FORM as F3, named};
use tessera_lower::{self as tl, Backend, Compute, Device, Pins, Platform, Site, Source};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind, Model, Norm, Role, Tensor, Vector};

fn wt(m: &Model, k: &str, d: &[u64], dt: DType) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(d, dt).ty)
}
fn slb(t: &Tensor, [p, b, w]: [u64; 3], s: u64) -> Tensor {
    rs(&rs(t, &[p, b, w]).slice(1, s, b - 1), &[p * (b - 1), w])
}
fn tk(t: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    rs(&slb(t, [p, b, w], 1), &[p * (b - 1), 1, w]).expand(1, k)
}
fn case_graph(idx: usize, d: DType) -> Graph {
    let (p, b, k, w, h, v) = (2u64, 4u64, 4u64, 16u64, 32u64, 12u64);
    let (pb, pn, ef, u) = (p * b, p * (b - 1), EntryKind::Forward, DType::U32);
    let hid = [w, h][usize::from(matches!(idx, 1 | 4 | 6 | 8))];
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, hid)]);
    let (p0, p1, p2) = (pt(&[pb, h], d), pt(&[pb, w], d), pt(&[pn, k, w], d));
    let (p3, p4, p1b) = (pt(&[pn, k, h], d), pt(&[pn, h], d), pt(&[pb, 1], d));
    let (pu, pc, d3, d4) = (pt(&[pb], u), pt(&[pn * k], u), [p, b, w], [p, b, k, w]);
    let (w0, dh) = (|k, s| wt(&m, k, s, d), [p, b, k, h]);
    let y = match idx {
        0 => {
            let [pr, t] = m.entry(ef, [p1, pu]);
            let g = rs(&w0("cb", &[v, w]).gather(&t), &d3).slice(1, 0u64, 1u64);
            j1(&g.scale(0.5), &rs(&pr.rms(1e-5), &d3).slice(1, 1u64, b - 1))
        }
        1 => {
            let [x] = m.entry(ef, [p0]);
            x.mul(&x.rms(1e-5)).mean(1)
        }
        2 | 3 => {
            let (bi, px) = (Vector::of(w0("bias", &[w])), [&p1, &p2][idx - 2].clone());
            let [q, s, vi] = m.entry(ef, [p1, px.clone(), px]);
            let (qa, sa, va) = if idx == 2 {
                (slb(&q, d3, 1), slb(&s, d3, 0), slb(&vi, d3, 0))
            } else {
                (tk(&q, d4), s, vi)
            };
            qa.add(&sa).add_vector(&bi).act(Act::Sigmoid).mul(&va)
        }
        4 => {
            let [raw, rm, dl] = m.entry(ef, [p0, p1b, p4]);
            let (r3, rt) = (rs(&raw, &[p, b, h]), slb(&rm, [p, b, 1], 1).expand(1, h));
            let t = rs(&r3.slice(1, 1u64, b - 1), &[pn, h]).add(&rt.mul(&dl));
            j1(&r3.slice(1, 0u64, 1u64), &rs(&t, &[p, b - 1, h]))
        }
        5 => {
            let [bt, ca] = m.entry(ef, [pu, pc]);
            let cb = w0("cb", &[v, w]);
            let a0 = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
            let rh = rs(&cb.gather(&ca), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
            let j = j1(&rs(&a0.expand(1, k), &[p, 1, k * w]), &rh);
            rs(&j, &[pn, k, w]).scale(0.75)
        }
        6 => {
            let [r, rm, dl] = m.entry(ef, [p0, p1b, p3]);
            let raw = r.add(&rm.expand(1, h));
            let rt = tk(&rm, [p, b, k, 1]).expand(2, h);
            let nw = Norm::of(w0("nw", &[h]));
            tk(&raw, dh).add(&rt.mul(&dl)).rms_norm(&nw, 1e-5)
        }
        7 => {
            let [x, y] = m.entry(ef, [p2.clone(), p2]);
            x.matmul_rows(&y)
        }
        _ => {
            let [x, ca] = m.entry(ef, [p3, pc]);
            x.matmul_rows(&rs(&w0("head", &[v, h]).gather(&ca), &[pn, k, h]))
        }
    };
    m.finish([(Role::Logits, &y)])
}
fn case_data() -> [(Vec<IT>, Vec<IT>); 9] {
    let (mut r, pb, pn, k, w, h, v) = (Noise(31415), 8, 6, 4, 16, 32, 12);
    let tk_i = IT::u32(vec![pb], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let mut cv: Vec<u32> = (0..pn * k).map(|i| (i % v) as u32).collect();
    cv[3] = 77;
    let (cd, pkw, pkh) = (IT::u32(vec![pn * k], cv), &[pn, k, w][..], &[pn, k, h][..]);
    let mut f = |s: &[usize]| fv(s, 0.5, &mut r);
    [
        (vec![f(&[v, w])], vec![f(&[pb, w]), tk_i.clone()]),
        (vec![], vec![f(&[pb, h])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(&[pb, w]), f(&[pb, w])]),
        (vec![f(&[w])], vec![f(&[pb, w]), f(pkw), f(pkw)]),
        (vec![], vec![f(&[pb, h]), f(&[pb, 1]), f(&[pn, h])]),
        (vec![f(&[v, w])], vec![tk_i, cd.clone()]),
        (vec![f(&[h])], vec![f(&[pb, h]), f(&[pb, 1]), f(pkh)]),
        (vec![], vec![f(pkw), f(pkw)]),
        (vec![f(&[v, h])], vec![f(pkh), cd]),
    ]
}
fn map_dt(xs: &[IT], dt: DType) -> Vec<IT> {
    let f = |t: &IT| match (dt, t.floats()) {
        (DType::Bf16, Ok(v)) => {
            let b: Vec<u8> = v
                .iter()
                .flat_map(|&x| Bf16::from(x).0.to_le_bytes())
                .collect();
            IT::from_bytes(t.shape.to_vec(), dt, &b)
        }
        _ => t.clone(),
    };
    xs.iter().map(f).collect()
}

/// Knobs, CUDA parity, int4_g32, and platform guards for bridge entries.
#[test]
fn dflash_bridge_suite() {
    let (bf, f3, pfx, cb) = (DType::Bf16, DType::F32, "dflash_bridge", Backend::Cuda);
    for b in ["warps=0", "warps=9", "rn_warps=0", "rn_warps=33"] {
        assert!(tl::Knobs::default().parse(&format!("{pfx}:{b}")).is_err());
    }
    let kdev = |d: &Device, w, r| {
        let mut d = d.clone();
        let _ = (w > 0).then(|| d.knobs.set("dflash_bridge:warps", w).unwrap());
        let _ = (r > 0).then(|| d.knobs.set("dflash_bridge:rn_warps", r).unwrap());
        d
    };
    let lo = |g: &Graph, d: &Device| raw_lo(g, &d.clone().without("cuda_batched"));
    let d_f3 = cdev("sm_120", pins_all(F3, F3));
    for (i, w, rw, gx, th) in [(6, 8, 32, 24, 1024), (7, 1, 0, 96, 32)] {
        let mut pl = lo(&case_graph(i, f3), &kdev(&d_f3, w, rw));
        let st = pl.steps.pop().unwrap();
        let s = format!("#define DB_WARPS {w}\n#define DB_RN_WARPS {rw}\n");
        let ok = matches!(st.kernel.source(), Source::Fixed { text: t, .. } if t[cb].contains(&s));
        let sh = tl::Shape::grid((gx, 1), th);
        assert!(ok && st.kernel.name() == ALL[i] && st.kernel.launches(&st)[0].shape == sh);
    }
    let mut cudas = tessera_run_device::testing::runs();
    cudas.retain(|s| s.gpu() == Some(cb));
    let gpu =
        |g: &Graph, (ws, xs): &(Vec<IT>, Vec<IT>), want: &[f32], p: &Pins, (e, dt, rt, ut)| {
            if cudas.is_empty() {
                return;
            }
            let (ws, xs) = (map_dt(ws, dt), map_dt(xs, dt));
            for run_cfg in &cudas {
                let d = Device::guess(run_cfg)
                    .pinned(p.clone())
                    .with_compute(Compute::Bf16);
                let bp = lo(g, &d.clone().without(e));
                assert!(!has(&bp, e));
                let base = run_plan(bp, &ws, &xs, run_cfg).view().to_f32().unwrap();
                for (w, rw) in [(0, 0), (8, 16), (1, 32)] {
                    let fp = lo(g, &kdev(&d, w, rw));
                    assert!(has(&fp, e));
                    let got = run_plan(fp, &ws, &xs, run_cfg).view().to_f32().unwrap();
                    let (dr, du) = (max_abs_diff(&got, want), max_abs_diff(&got, &base));
                    assert!(got.iter().all(|v| v.is_finite()) && dr <= rt && du <= ut);
                }
            }
        };
    let data = case_data();
    let mut wants = Vec::with_capacity(9);
    for (i, (w, x)) in data.iter().enumerate() {
        wants.push(run(&case_graph(i, f3), w, 0, x).unwrap().pop().unwrap());
    }
    for (dt, act, rt, ut) in [(f3, F3, 1e-4, 1e-5), (bf, BF, 6e-2, 2e-2)] {
        let p = pins_all(act, act);
        let (d120, d75) = (cdev("sm_120", p.clone()), cdev("sm_75", p.clone()));
        for (i, wx) in data.iter().enumerate() {
            let (g, e, wf) = (case_graph(i, dt), ALL[i], wants[i].floats().unwrap());
            assert!(has(&lo(&g, &d120), e) && has(&lo(&g, &d75), e), "case {i}");
            gpu(&g, wx, wf, &p, (e, dt, rt, ut));
        }
    }
    let mut lim = Platform::preset("cuda", "sm_75").unwrap();
    lim.limits.group_threads = 256;
    let (g6, dlim) = (case_graph(6, f3), Device::default().on(lim));
    let r = tl::lower(&g6, 0, &[], &kdev(&dlim, 0, 16));
    assert!(r.map_or_else(|e| format!("{e:?}").contains(RULE), |p| no_r(&p, RULE)));
    assert!(has(&lo(&g6, &kdev(&dlim, 8, 0)), ALL[6]));
    check_other_backends(&case_graph(1, f3), RULE);
    let (ge, i4, w8) = (ALL[8], named("int4_g32").unwrap(), &data[8].0[0]);
    let rt_w = IT::f32(w8.shape.to_vec(), i4.roundtrip(w8.floats().unwrap()));
    let want8 = run(&case_graph(8, f3), &[rt_w], 0, &data[8].1).unwrap();
    let wf8 = want8[0].floats().unwrap();
    for (dt, act, rt, ut) in [(f3, F3, 1e-4, 1e-5), (bf, BF, 8e-2, 4e-2)] {
        let (g8, p_i4) = (case_graph(8, dt), pins_all(act, act).pin("head", i4));
        let pl = lo(&g8, &cdev("sm_121", p_i4.clone()));
        assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, ge));
        gpu(&g8, &data[8], wf8, &p_i4, (ge, dt, rt, ut));
    }
    let fp8 = named("fp8_g128").unwrap();
    let fp8_graph = |pn: u64, m_: u64, n: u64, h: u64, v: u64, dt: DType| {
        let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
        let [x, ca] = m.entry(
            EntryKind::Forward,
            [pt(&[pn, m_, h], dt), pt(&[pn * n], DType::U32)],
        );
        let y = x.matmul_rows(&rs(&wt(&m, "head", &[v, h], dt).gather(&ca), &[pn, n, h]));
        m.finish([(Role::Logits, &y)])
    };
    let mut r8 = Noise(271828);
    let (w_fp8, x_fp8) = (fv(&[12, 128], 0.5, &mut r8), fv(&[6, 4, 128], 0.5, &mut r8));
    let rt_fp8 = IT::f32(w_fp8.shape.to_vec(), fp8.roundtrip(w_fp8.floats().unwrap()));
    let fp8_in = (vec![w_fp8], vec![x_fp8, data[8].1[1].clone()]);
    let want_fp8 = run(&fp8_graph(6, 4, 4, 128, 12, f3), &[rt_fp8], 0, &fp8_in.1).unwrap();
    let wf_fp8 = want_fp8[0].floats().unwrap();
    for (dt, act, rt, ut) in [(f3, F3, 1e-4, 1e-5), (bf, BF, 8e-2, 4e-2)] {
        let (gf, p_f8) = (
            fp8_graph(6, 4, 4, 128, 12, dt),
            pins_all(act, act).pin("head", fp8),
        );
        let pl = lo(&gf, &cdev("sm_120", p_f8.clone()));
        assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, ge));
        gpu(&gf, &fp8_in, wf_fp8, &p_f8, (ge, dt, rt, ut));
    }
    let (w_tc, x_tc) = (
        fv(&[24, 640], 0.5, &mut r8),
        fv(&[24, 16, 640], 0.5, &mut r8),
    );
    let ids_tc = IT::u32(
        vec![24 * 16],
        (0..24 * 16)
            .map(|i| if i == 9 { 99 } else { (i % 24) as u32 })
            .collect(),
    );
    let rt_tc = IT::f32(w_tc.shape.to_vec(), fp8.roundtrip(w_tc.floats().unwrap()));
    let tc_in = (vec![w_tc], vec![x_tc, ids_tc]);
    let want_tc = run(&fp8_graph(24, 16, 16, 640, 24, f3), &[rt_tc], 0, &tc_in.1).unwrap();
    let wf_tc = want_tc[0].floats().unwrap();
    let p_tc = pins_all(BF, BF).pin("head", fp8);
    let pl_lo = lo(
        &fp8_graph(15, 16, 16, 640, 24, bf),
        &cdev("sm_120", p_tc.clone()),
    );
    assert!(matches!(
        pl_lo.steps[0].kernel.source(),
        Source::Fixed {
            entry: "cuda_dflash_gather_dot",
            ..
        }
    ));
    let gf_tc = fp8_graph(24, 16, 16, 640, 24, bf);
    let pl_tc = lo(&gf_tc, &cdev("sm_120", p_tc.clone()));
    assert_eq!(pl_tc.steps.len(), 1);
    assert!(matches!(
        pl_tc.steps[0].kernel.source(),
        Source::Fixed {
            entry: "cuda_dflash_gdot_f8tc",
            ..
        }
    ));
    gpu(&gf_tc, &tc_in, wf_tc, &p_tc, (ge, bf, 1.5e-1, 6e-2));
    let rp = |a, r, o| Pins {
        sites: [(Site::Residual, r)].into(),
        ..pins_all(a, o)
    };
    let (e, g6b, wf6) = (ALL[6], case_graph(6, bf), wants[6].floats().unwrap());
    let p6 = lo(&g6b, &cdev("sm_121", rp(BF, F3, F3)));
    let rn = p6.steps.iter().find(|s| s.kernel.name() == e).unwrap();
    assert!(rn.reads[0].form.name() == "f32" && !has(&p6, "cuda_gated_add_norm"));
    assert!(no_r(&lo(&g6b, &cdev("sm_121", rp(BF, F16, F3))), RULE));
    assert!(no_r(&lo(&g6, &cdev("sm_121", rp(F3, BF, F3))), RULE));
    gpu(&g6b, &data[6], wf6, &rp(BF, F3, F3), (e, bf, 6e-2, 2e-2));
}
