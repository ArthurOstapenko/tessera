//! Pick, guard, launch-drop, and CUDA parity tests for `cuda_dflash_bridge`.

use tessera_cuda_dflash::{ENTRIES as ALL, RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, Bf16, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, graphs::floats, max_abs_diff};
use tessera_trace::{EntryKind, Linear, Model, Norm, Port, Role, Tensor, Vector};

fn de(d: &[u64]) -> Vec<DimExpr> {
    d.iter().map(|&x| x.into()).collect()
}
fn pt(d: &[u64], dt: DType) -> Port {
    let (role, ty) = (Role::Tokens, TensorType::new(de(d), dt));
    Port { role, ty }
}
fn wt(m: &Model, k: &str, d: &[u64], dt: DType) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], TensorType::new(de(d), dt))
}
fn rs(t: &Tensor, d: &[u64]) -> Tensor {
    t.reshape(de(d))
}
fn j1(a: &Tensor, b: &Tensor) -> Tensor {
    let p = |t: &Tensor| t.permute(&[0, 2, 1]);
    p(&p(a).concat(&p(b)))
}
fn slb(t: &Tensor, [p, b, w]: [u64; 3], s: u64) -> Tensor {
    rs(&rs(t, &[p, b, w]).slice(1, s, b - 1), &[p * (b - 1), w])
}
fn tk(t: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    let s = rs(t, &[p, b, w]).slice(1, 1u64, b - 1);
    rs(&s, &[p * (b - 1), 1, w]).expand(1, k)
}
fn gm(a: &Tensor, b: &Tensor, bi: &Vector, v: &Tensor) -> Tensor {
    a.add(b).add_vector(bi).act(Act::Sigmoid).mul(v)
}
fn bout(raw: &Tensor, rm: &Tensor, dl: &Tensor, [p, b, h]: [u64; 3]) -> Tensor {
    let (r3, rt) = (rs(raw, &[p, b, h]), slb(rm, [p, b, 1], 1).expand(1, h));
    let t = rs(&r3.slice(1, 1u64, b - 1), &[p * (b - 1), h]).add(&rt.mul(dl));
    j1(&r3.slice(1, 0u64, 1u64), &rs(&t, &[p, b - 1, h]))
}
fn gpred(cb: &Tensor, bt: &Tensor, ca: &Tensor, [p, b, k, w]: [u64; 4]) -> Tensor {
    let a0 = rs(&cb.gather(bt), &[p, b, w]).slice(1, 0u64, 1u64);
    let rh = rs(&cb.gather(ca), &[p, b - 1, k * w]).slice(1, 0u64, b - 2);
    let j = j1(&rs(&a0.expand(1, k), &[p, 1, k * w]), &rh);
    rs(&j, &[p * (b - 1), k, w])
}
fn rnorm(raw: &Tensor, rm: &Tensor, dl: &Tensor, nw: &Norm, d: [u64; 4]) -> Tensor {
    let rt = tk(rm, [d[0], d[1], d[2], 1]).expand(2, d[3]);
    tk(raw, d).add(&rt.mul(dl)).rms_norm(nw, 1e-5)
}
fn case_graph(idx: usize, d: DType) -> Graph {
    let (p, b, k, w, h, v, u) = (2u64, 4u64, 4u64, 16u64, 32u64, 12u64, DType::U32);
    let (pb, pn, ef) = (p * b, p * (b - 1), EntryKind::Forward);
    let hid = if matches!(idx, 1 | 4 | 6 | 8) { h } else { w };
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, hid)]);
    let y = match idx {
        0 => {
            let [pr, t] = m.entry(ef, [pt(&[pb, w], d), pt(&[pb], u)]);
            let g = rs(&wt(&m, "cb", &[v, w], d).gather(&t), &[p, b, w]).slice(1, 0u64, 1u64);
            let r = rs(&pr.rms(1e-5), &[p, b, w]).slice(1, 1u64, b - 1);
            j1(&g.scale(0.5), &r)
        }
        1 => {
            let [raw] = m.entry(ef, [pt(&[pb, h], d)]);
            raw.mul(&raw.rms(1e-5)).mean(1)
        }
        2 | 3 => {
            let (bi, d3) = (Vector::of(wt(&m, "bias", &[w], d)), [p, b, w]);
            let p1 = [pt(&[pb, w], d), pt(&[pn, k, w], d)][idx - 2].clone();
            let [q, s, vi] = m.entry(ef, [pt(&[pb, w], d), p1.clone(), p1]);
            if idx == 2 {
                gm(&slb(&q, d3, 1), &slb(&s, d3, 0), &bi, &slb(&vi, d3, 0))
            } else {
                gm(&tk(&q, [p, b, k, w]), &s, &bi, &vi)
            }
        }
        4 => {
            let [raw, rm, dl] = m.entry(ef, [pt(&[pb, h], d), pt(&[pb, 1], d), pt(&[pn, h], d)]);
            bout(&raw, &rm, &dl, [p, b, h])
        }
        5 => {
            let [bt, ca] = m.entry(ef, [pt(&[pb], u), pt(&[pn * k], u)]);
            gpred(&wt(&m, "cb", &[v, w], d), &bt, &ca, [p, b, k, w]).scale(0.75)
        }
        6 => {
            let [raw, rm, dl] = m.entry(ef, [pt(&[pb, h], d), pt(&[pb, 1], d), pt(&[pn, k, h], d)]);
            let nw = Norm::of(wt(&m, "nw", &[h], d));
            rnorm(&raw, &rm, &dl, &nw, [p, b, k, h])
        }
        7 => {
            let [x, y] = m.entry(ef, [pt(&[pn, k, w], d), pt(&[pn, k, w], d)]);
            x.matmul_rows(&y)
        }
        _ => {
            let [x, ca] = m.entry(ef, [pt(&[pn, k, h], d), pt(&[pn * k], u)]);
            x.matmul_rows(&rs(&wt(&m, "head", &[v, h], d).gather(&ca), &[pn, k, h]))
        }
    };
    m.finish([(Role::Logits, &y)])
}
fn case_data(dt: DType) -> [(Vec<IT>, Vec<IT>); 9] {
    let (mut r, pb, pn, k, w, h, v) = (Noise(31415), 8, 6, 4, 16, 32, 12);
    let tk_i = IT::u32(vec![pb], vec![1, 3, 5, 7, 99, 2, 4, 6]);
    let mut cv: Vec<u32> = (0..pn * k).map(|i| (i % v) as u32).collect();
    cv[3] = 77;
    let cd = IT::u32(vec![pn * k], cv);
    let mut f = |s: &[usize]| {
        let vs: Vec<_> = (0..s.iter().product()).map(|_| r.draw() * 0.5).collect();
        if dt != DType::Bf16 {
            return IT::f32(s.to_vec(), vs);
        }
        let b = vs.iter().flat_map(|&v| Bf16::from(v).0.to_le_bytes());
        IT::from_bytes(s.to_vec(), dt, &b.collect::<Vec<_>>())
    };
    let (pkw, pkh) = (&[pn, k, w][..], &[pn, k, h][..]);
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

/// Matchers, CUDA parity, guards, and launch-count drop.
#[test]
fn dflash_bridge_suite() {
    let ef = EntryKind::Forward;
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let has = |p: &Plan, e: &str| p.steps.iter().any(|s| s.kernel.name() == e);
    let no_r = |p: &Plan| p.steps.iter().all(|s| s.rule != RULE);
    let nr = |g: &Graph, d: &Device| assert!(no_r(&lo(g, d)));
    let pins = |act: &'static dyn Load| Pins::all(act).activations(act).outputs(act);
    let dev_on = |a: &str, act: &'static dyn Load| {
        let d = Device::default().on(Platform::preset("cuda", a).unwrap());
        d.pinned(pins(act)).with_compute(Compute::Bf16)
    };
    let exec = |p: Plan, ws: &[IT], xs: &[IT], s: &Settings| {
        let mut r = open(p, s).unwrap();
        for (i, w) in ws.iter().enumerate() {
            r.load(i as u32, w.view()).unwrap();
        }
        let vs: Vec<_> = xs.iter().map(IT::view).collect();
        r.run(&vs).unwrap()[0].view().to_f32().unwrap()
    };
    let f1 = |t: &IT| match t.dtype() {
        DType::Bf16 => IT::f32(t.shape.to_vec(), t.view().to_f32().unwrap()),
        _ => t.clone(),
    };
    let fr = |xs: &[IT]| -> Vec<IT> { xs.iter().map(f1).collect() };
    let mut cudas = runs();
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    for (dt, act, rt, ut) in [
        (DType::F32, F32_FORM, 1e-4, 1e-5),
        (DType::Bf16, BF16_FORM, 6e-2, 2e-2),
    ] {
        let (d120, d75) = (dev_on("sm_120", act), dev_on("sm_75", act));
        for (i, (wts, ins)) in case_data(dt).into_iter().enumerate() {
            let (g, e) = (case_graph(i, dt), ALL[i]);
            assert!(has(&lo(&g, &d120), e) && has(&lo(&g, &d75), e));
            let want = run(&case_graph(i, DType::F32), &fr(&wts), 0, &fr(&ins)).unwrap();
            for cfg in &cudas {
                let d0 = Device::guess(cfg).pinned(pins(act));
                let dev = d0.with_compute(Compute::Bf16);
                let (fused, unf) = (lo(&g, &dev), lo(&g, &dev.clone().without(e)));
                assert!(has(&fused, e) && !has(&unf, e));
                let (got, base) = (exec(fused, &wts, &ins, cfg), exec(unf, &wts, &ins, cfg));
                let dr = max_abs_diff(&got, want[0].floats().unwrap());
                assert!(dr <= rt && max_abs_diff(&got, &base) <= ut, "{e}: {dr}");
            }
        }
    }
    let sm75 = Platform::preset("cuda", "sm_75").unwrap();
    let rms_g = |w| {
        let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, w)]);
        let [a] = m.entry(ef, [floats([Rows, Hidden])]);
        m.finish([(Role::Logits, &a.mul(&a.rms(1e-5)).mean(1))])
    };
    let (g256, l) = (rms_g(256), &sm75.limits);
    for (th, by) in [(64, l.group_bytes), (l.group_threads, 0)] {
        let mut lim = sm75.clone();
        (lim.limits.group_threads, lim.limits.group_bytes) = (th, by);
        let r = lower(&g256, 0, &[], &Device::default().on(lim));
        assert!(r.map_or_else(|e| format!("{e:?}").contains(RULE), |fb| no_r(&fb)));
    }
    nr(&rms_g(254), &Device::default().on(sm75));
    let on = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    nr(&g256, &on("metal", "applegpu_g15s"));
    nr(&g256, &on("rocm", "gfx942"));
    let (dev, bf, f3) = (dev_on("sm_120", BF16_FORM), DType::Bf16, DType::F32);
    let ng = |t: &Tensor, m: Model| nr(&m.finish([(Role::Logits, t)]), &dev);
    let ex = dev.clone().with_compute(Compute::Exact);
    let _ = [7, 8].map(|i| nr(&case_graph(i, bf), &ex));
    let m = Model::new(vec![Dim::fixed(Rows, 4), Dim::fixed(Hidden, 64)]);
    let [a, b] = m.entry(ef, [floats([Rows, Hidden]), floats([Rows, Hidden])]);
    ng(&a.mul(&b).mean(1), m);
    let m = Model::new(vec![Dim::fixed(Picks, 4), Dim::fixed(Hidden, 32)]);
    let [x, st] = m.entry(ef, [pt(&[4, 4, 32], bf), pt(&[4, 32, 32], bf)]);
    let p0 = x.matmul_rows(&wt(&m, "w", &[4, 32, 32], bf));
    ng(&p0.add(&x.matmul_rows(&st.permute(&[0, 2, 1]))), m);
    let s4 = &[2u64, 4, 8, 32][..];
    for (s0, s1) in [(s4, s4), (&[2, 8, 32][..], &[2, 128, 32][..])] {
        let m = Model::new(vec![Dim::fixed(Hidden, 32)]);
        let [x, y] = m.entry(ef, [pt(s0, bf), pt(s1, bf)]);
        ng(&x.matmul_rows(&y), m);
    }
    let m = Model::new(vec![Dim::fixed(Vocab, 8), Dim::fixed(Hidden, 16)]);
    let [pr, t] = m.entry(ef, [pt(&[16, 8], f3), pt(&[8], DType::U32)]);
    let g = rs(&wt(&m, "cb", &[8, 16], f3).gather(&t), &[2, 4, 16]).slice(1, 0u64, 1u64);
    let r = rs(&pr.rms(1e-5), &[2, 4, 16]).slice(1, 1u64, 3u64);
    ng(&j1(&g.scale(0.5), &r), m);
    let b8 = |m: &Model| Vector::of(wt(m, "b", &[8], f3));
    let (m, p0) = (Model::new(vec![Dim::fixed(Hidden, 8)]), pt(&[8, 16], f3));
    let [q, s, v] = m.entry(ef, [p0.clone(), p0.clone(), p0]);
    let r12 = |t: &Tensor, u| rs(&slb(t, [2, 4, 16], u), &[12, 8]);
    ng(&gm(&r12(&q, 1), &r12(&s, 0), &b8(&m), &r12(&v, 0)), m);
    let (m, p1) = (Model::new(vec![Dim::fixed(Hidden, 8)]), pt(&[6, 8, 8], f3));
    let [q, s, v] = m.entry(ef, [pt(&[8, 16], f3), p1.clone(), p1]);
    let qt = rs(&tk(&q, [2, 4, 4, 16]), &[6, 8, 8]);
    ng(&gm(&qt, &s, &b8(&m), &v), m);
    let (p, b, k, w, h, v, dt) = (1u64, 8u64, 16u64, 256u64, 512u64, 32u64, DType::Bf16);
    let (pb, pn, u, d3) = (p * b, p * (b - 1), DType::U32, [p, b, w]);
    let m = Model::new(vec![Dim::fixed(Vocab, v), Dim::fixed(Hidden, h)]);
    let [mut cur, bt, ca] = m.entry(ef, [pt(&[pb, h], dt), pt(&[pb], u), pt(&[pn * k], u)]);
    let (cb, head) = (wt(&m, "cb", &[v, w], dt), wt(&m, "head", &[v, h], dt));
    let lin = |n: &str, d: &[u64]| Linear::of(wt(&m, n, d, dt));
    let (gw, sw, vw) = (lin("gw", &[w, w]), lin("sw", &[w, w]), lin("vw", &[w, w]));
    let bi = Vector::of(wt(&m, "b", &[w], dt));
    let (mut lr, mut lrm, mut lq) = (cur.clone(), cur.clone(), cur.clone());
    let mut lw = lin("wi", &[h, w]);
    for i in 0..6 {
        let (norm, wr) = (cur.rms(1e-5), lin(&format!("w{i}"), &[h, w]));
        let rms = rs(&cur.mul(&norm).mean(1), &[pb, 1]);
        let a0 = rs(&cb.gather(&bt), &d3).slice(1, 0u64, 1u64);
        let pr = rs(&norm.matmul(&lin(&format!("r{i}"), &[w, h])).rms(1e-6), &d3);
        let codes = rs(&j1(&a0.scale(0.5), &pr.slice(1, 1u64, b - 1)), &[pb, w]);
        let (q, s, vv) = (codes.matmul(&gw), codes.matmul(&sw), codes.matmul(&vw));
        let dl = gm(&slb(&q, d3, 1), &slb(&s, d3, 0), &bi, &slb(&vv, d3, 0)).matmul(&wr);
        (lr, lrm, lq, lw) = (cur.clone(), rms.clone(), q, wr);
        cur = rs(&bout(&cur, &rms, &dl, [p, b, h]), &[pb, h]);
    }
    let pred = gpred(&cb, &bt, &ca, [p, b, k, w]).scale(0.5);
    let ps = pred.matmul(&sw);
    let rdl = gm(&tk(&lq, [p, b, k, w]), &ps, &bi, &pred.matmul(&vw)).matmul(&lw);
    let nw = Norm::of(wt(&m, "n", &[h], dt));
    let rn = rnorm(&lr, &lrm, &rdl, &nw, [p, b, k, h]);
    let sc = rn.matmul_rows(&rs(&head.gather(&ca), &[pn, k, h]));
    let g = m.finish([(Role::Logits, &sc.add(&pred.matmul_rows(&ps)))]);
    let f = lo(&g, &dev);
    let u = lo(&g, &ALL.iter().fold(dev, |d, &e| d.without(e)));
    assert!(ALL.iter().all(|&e| has(&f, e)) && (u.steps.len(), f.steps.len()) == (147, 57));

    // Fused `int4_g32` `GatherDot`: selection, guards, and CUDA parity.
    let (ge, i4) = (ALL[8], named("int4_g32").unwrap());
    let i4p = |a: &'static dyn Load| pins(a).pin("head", i4);
    for (dt, act, rt, ut) in [(f3, F32_FORM, 1e-4, 1e-5), (bf, BF16_FORM, 8e-2, 4e-2)] {
        let (g, (wts, ins)) = (case_graph(8, dt), &case_data(dt)[8]);
        for a in ["sm_120", "sm_121", "sm_75"] {
            let d = on("cuda", a).pinned(i4p(act)).with_compute(Compute::Bf16);
            let p = lo(&g, &d);
            assert_eq!((p.steps.len(), p.steps[0].kernel.name()), (1, ge));
        }
        let rw = wts[0].view().to_f32().unwrap();
        let w_rt = [IT::f32(wts[0].shape.to_vec(), i4.roundtrip(&rw))];
        let want = run(&case_graph(8, f3), &w_rt, 0, &fr(ins)).unwrap();
        for cfg in &cudas {
            let d = Device::guess(cfg)
                .pinned(i4p(act))
                .with_compute(Compute::Bf16);
            let got = exec(lo(&g, &d), wts, ins, cfg);
            let base = exec(lo(&g, &d.without(ge)), wts, ins, cfg);
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(max_abs_diff(&got, want[0].floats().unwrap()) <= rt);
            assert!(max_abs_diff(&got, &base) <= ut);
        }
    }
    let g8 = case_graph(8, bf);
    nr(
        &g8,
        &on("cuda", "sm_120")
            .pinned(i4p(BF16_FORM))
            .with_compute(Compute::Exact),
    );
    nr(&g8, &on("metal", "applegpu_g15s").pinned(i4p(BF16_FORM)));
}
