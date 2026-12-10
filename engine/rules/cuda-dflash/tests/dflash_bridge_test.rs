//! Pick, guard, launch-drop, and CUDA parity tests for `cuda_dflash_bridge`.

use tessera_cuda_dflash::{ENTRIES as ALL, RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, Bf16, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F16_FORM, F32_FORM, Load, named};
use tessera_lower::{Compute, Device, Pins, Plan, Settings, Site, lower};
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
    let hid = [w, h][usize::from(matches!(idx, 1 | 4 | 6 | 8 | 9))];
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
        6 | 9 => {
            let [r, rm, dl] = m.entry(ef, [pt(&[pb, h], d), pt(&[pb, 1], d), pt(&[pn, k, h], d)]);
            let raw = if idx == 9 { r.add(&rm.expand(1, h)) } else { r };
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
    let (bf, f3, bf_f, f3_f) = (DType::Bf16, DType::F32, BF16_FORM, F32_FORM);
    let pins = |act: &'static dyn Load| Pins::all(act).activations(act).outputs(act);
    let on = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    let db = |a, p| on("cuda", a).pinned(p).with_compute(Compute::Bf16);
    let dev_on = |a, act| db(a, pins(act));
    let vf = |t: &IT| t.view().to_f32().unwrap();
    let exec = |p: Plan, ws: &[IT], xs: &[IT], s: &Settings| {
        let mut r = open(p, s).unwrap();
        for (i, w) in ws.iter().enumerate() {
            r.load(i as u32, w.view()).unwrap();
        }
        let vs: Vec<_> = xs.iter().map(IT::view).collect();
        vf(&r.run(&vs).unwrap()[0])
    };
    let f1 = |t: &IT| match t.dtype() {
        DType::Bf16 => IT::f32(t.shape.to_vec(), vf(t)),
        _ => t.clone(),
    };
    let fr = |xs: &[IT]| -> Vec<IT> { xs.iter().map(f1).collect() };
    let mut cudas = runs();
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    let chk = |g: &Graph, e: &str, p: &Pins, (ws, xs): (&[IT], &[IT]), w: &[f32], (rt, ut)| {
        for c in &cudas {
            let d = Device::guess(c).pinned(p.clone());
            let d = d.with_compute(Compute::Bf16);
            let (fp, up) = (lo(g, &d), lo(g, &d.without(e)));
            assert!(has(&fp, e) && !has(&up, e));
            let (got, base) = (exec(fp, ws, xs, c), exec(up, ws, xs, c));
            let (dr, du) = (max_abs_diff(&got, w), max_abs_diff(&got, &base));
            let ok = got.iter().all(|v| v.is_finite()) && dr <= rt && du <= ut;
            assert!(ok, "{e}: {dr} {du}");
        }
    };
    for (dt, act, rt, ut) in [(f3, f3_f, 1e-4, 1e-5), (bf, bf_f, 6e-2, 2e-2)] {
        let (d120, d75, p) = (dev_on("sm_120", act), dev_on("sm_75", act), pins(act));
        for (i, (wts, ins)) in case_data(dt).into_iter().enumerate() {
            let (g, e) = (case_graph(i, dt), ALL[i]);
            assert!(has(&lo(&g, &d120), e) && has(&lo(&g, &d75), e));
            let w = run(&case_graph(i, DType::F32), &fr(&wts), 0, &fr(&ins)).unwrap();
            chk(&g, e, &p, (&wts, &ins), w[0].floats().unwrap(), (rt, ut));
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
    nr(&g256, &on("metal", "applegpu_g15s"));
    nr(&g256, &on("rocm", "gfx942"));
    let dev = dev_on("sm_120", bf_f);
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
    for (dt, act, rt, ut) in [(f3, f3_f, 1e-4, 1e-5), (bf, bf_f, 8e-2, 4e-2)] {
        let (g, p, (wts, ins)) = (case_graph(8, dt), i4p(act), &case_data(dt)[8]);
        for a in ["sm_120", "sm_121", "sm_75"] {
            let pl = lo(&g, &db(a, p.clone()));
            assert_eq!((pl.steps.len(), pl.steps[0].kernel.name()), (1, ge));
        }
        let w_rt = [IT::f32(wts[0].shape.to_vec(), i4.roundtrip(&vf(&wts[0])))];
        let w = run(&case_graph(8, f3), &w_rt, 0, &fr(ins)).unwrap();
        chk(&g, ge, &p, (wts, ins), w[0].floats().unwrap(), (rt, ut));
    }
    let (g8, p8) = (case_graph(8, bf), i4p(bf_f));
    nr(&g8, &ex.pinned(p8.clone()));
    nr(&g8, &on("metal", "applegpu_g15s").pinned(p8));

    // F32 residual narrowing in `cuda_dflash_refine_norm`.
    let rp = |a, r, o| {
        let mut p = pins(a).outputs(o);
        p.sites.insert(Site::Residual, r);
        p
    };
    let (e, ok, (wts, ins)) = (ALL[6], rp(bf_f, f3_f, f3_f), &case_data(bf)[6]);
    let g9 = case_graph(9, bf);
    for a in ["sm_121", "sm_120", "sm_75"] {
        for o in [f3_f, bf_f] {
            let p = lo(&g9, &db(a, rp(bf_f, f3_f, o)));
            let rn = p.steps.iter().find(|s| s.kernel.name() == e).unwrap();
            assert!(rn.reads[0].form.name() == "f32" && !has(&p, "cuda_gated_add_norm"));
        }
    }
    nr(&g9, &db("sm_121", rp(bf_f, F16_FORM, f3_f)));
    nr(&case_graph(9, f3), &db("sm_121", rp(f3_f, bf_f, f3_f)));
    let (nw, r, rm, dl) = (vf(&wts[0]), vf(&ins[0]), vf(&ins[1]), vf(&ins[2]));
    let (q, mut out) = (|v| Bf16::from(v).to_f32(), Vec::with_capacity(dl.len()));
    for row in 0..dl.len() / 32 {
        let rr = (row / 12) * 4 + (row / 4 % 3) + 1;
        let (s, rb, db) = (rm[rr], rr * 32, row * 32);
        let x: [f32; 32] = core::array::from_fn(|c| q(r[rb + c] + s) + q(s * dl[db + c]));
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / 32.0 + 1e-5).sqrt();
        out.extend((0..32).map(|c| x[c] * (inv * nw[c])));
    }
    chk(&g9, e, &ok, (wts, ins), &out, (1e-5, 2e-2));
}
