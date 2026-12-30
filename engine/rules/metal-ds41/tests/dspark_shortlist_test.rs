//! Metal lowering and GPU parity for `metal_dspark_shortlist`.

use tessera_graph::{Act, DType::*, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load, named};
use tessera_lower::{Backend, Compute, Device, Pins, Platform, knob_faults, lower, module};
use tessera_metal_ds41::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_rule_cases::testing as t;
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Linear, Model, Role, Tensor, Vector};

fn dev(d: Device, a: &'static dyn Load, q: &[&str], ks: &[&str]) -> Device {
    let p = Pins::all(a).activations(a).outputs(a);
    let p = q
        .iter()
        .fold(p, |p, &w| p.pin(w, named("int4_g32").unwrap()));
    let d = d.pinned(p).with_compute(Compute::Bf16);
    if ks.is_empty() { d } else { t::tuned(&d, ks) }
}

fn case_g(tag: u8, d: [u64; 5]) -> Graph {
    let de = |xs: &[u64]| xs.iter().map(|&v| v.into()).collect::<Vec<DimExpr>>();
    let rs = |t: &Tensor, xs: &[u64]| t.reshape(de(xs));
    let sl = |t: &Tensor, s, sh: &[u64]| rs(&t.slice(1, s, 1u64), sh);
    let cap = |t: Tensor, s, c| t.scale(s).scale(1.0 / c).act(Act::Tanh).scale(c);
    let pt = |xs: &[u64], dt| t::logits(TensorType::new(de(xs), dt));
    let m = Model::new(vec![Dim::fixed(Vocab, d[4]), Dim::fixed(Hidden, d[2])]);
    let wt = |k: &str, xs: &[u64]| m.weight(&[PathSeg::Field(k.into())], pt(xs, F32).ty);
    let w1 = wt("w1", &[d[4], d[3]]);
    if tag < 3 {
        let ([p, st, k, r, v], fw, gum, off) = (d, tag > 0, tag == 2, usize::from(tag == 0));
        let mut ps = vec![pt(&[p * st], U32)];
        ps.extend((!fw).then(|| pt(&[p * st * k, r], F32)));
        ps.extend([pt(&[p * st, k], F32), pt(&[p * st, k], U32)]);
        ps.extend(gum.then(|| pt(&[p, 8], U32)));
        let ins = m.entry_many(Forward, &ps);
        let (bt, bi, cs) = (&ins[0], &ins[1 + off], &ins[2 + off]);
        let g2 = || wt("w2", &[v, r]).gather(&rs(cs, &[p * st * k]));
        let w2s = rs(&if fw { g2() } else { ins[1].clone() }, &[p, st, k, r]);
        let cf = cs.cast(F32);
        let pm = cf.shift(-((v - 1) as f32)).max(0.0).min(1.0);
        let [b3, c3, p3] = [bi, &cf, &pm.scale(-1e30).scale(1e10)].map(|t| rs(t, &[p, st, k]));
        let anc = sl(&rs(&w1.gather(bt), &[p, st, r]), 0, &[p, r]);
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let emb = prev.map_or(anc.clone(), |t| rs(&w1.gather(&t), &[p, r]));
            let ws = sl(&w2s, s, &[p, k, r]);
            let dot = rs(&rs(&emb, &[p, 1, r]).matmul_rows(&ws), &[p, k]);
            let cur = sl(&b3, s, &[p, k]).add(&dot);
            let c1 = || cap(cur.clone(), 0.9, 15.0).add(&sl(&p3, s, &[p, k]));
            let cur = if gum { cur } else { c1() };
            let tf = sl(&c3, s, &[p, k]).take(&cur.top_k(1u64));
            (prev, _) = (Some(tf.cast(U32)), toks.push(tf));
        }
        let cat = toks.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
        let ids = rs(&cat, &[p * st]);
        let z = || sl(&ins[3].cast(F32), 0, &[p, 1]).scale(0.0).expand(1, st);
        let g1 = || ids.add(&rs(&z(), &[p * st])).cast(U32);
        return m.finish([(Role::Tokens, &if gum { g1() } else { ids.cast(U32) })]);
    }
    if tag == 3 {
        let ([p, st, h, r, _], n) = (d, d[0] * d[1]);
        let mut ps = vec![pt(&[n, h], F32), pt(&[p * st.max(4)], U32)];
        ps.extend((st > 1).then(|| pt(&[n], U32)));
        let ins = m.entry_many(Forward, &ps);
        let pv = rs(&ins[1].cast(F32), &[p, st.max(4)]).slice(1, 0u64, 1u64);
        let p2 = || pv.concat(&rs(&ins[2].cast(F32), &[p, st]).slice(1, 0u64, st - 1));
        let pv = if st > 1 { p2() } else { pv };
        let y = ins[0].concat(&w1.gather(&rs(&pv, &[n]).cast(U32)));
        let y = y.matmul(&Linear::of(wt("proj", &[1, h + r])));
        let b = Vector::of(wt("bias", &[1]));
        return m.finish([(Role::Taps, &rs(&y.add_vector(&b).act(Act::Sigmoid), &[n]))]);
    }
    let ([b, k, sh, r, _], rows) = (d, if d[2] != 0 { 1 } else { d[0] });
    let ps = [pt(&[b], U32), pt(&[rows, k], F32), pt(&[rows, k, r], F32)];
    let [par, bi, wi] = m.entry(Forward, ps);
    let [base, w2] = [bi, wi].map(|t| if sh != 0 { t.expand(0, b) } else { t });
    let emb = rs(&w1.gather(&par), &[b, 1, r]);
    let y = base.add(&rs(&emb.matmul_rows(&w2), &[b, k]));
    m.finish([(Role::Logits, &if sh != 0 { y } else { cap(y, 0.85, 12.0) })])
}

/// CPU lowering, knob lookup, and backend guards.
#[test]
fn shortlist_lowering() {
    let msl = include_str!("../src/dspark_shortlist.metal");
    assert!(module::faults().iter().all(|f| !f.contains("shortlist")));
    assert!(knob_faults().is_empty() && module::bare_bounds(msl, Backend::Metal) == 0);
    let pre = |b, a| Platform::preset(b, a).unwrap();
    let g17 = t::metal::apple("applegpu_g17d", "Apple M5 Ultra", 80, 1228e9);
    let on = |p: &Platform, a, q, k: &[&str]| dev(Device::default().on(p.clone()), a, q, k);
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let hit = |g: &Graph, d: &Device, e: usize| {
        let pl = lo(g, d);
        let s = t::rule_step(&pl, RULE, Some(ALL[e]));
        let n = s.kernel.needs();
        assert!(pl.steps.len() == 1 && n.group_bytes + n.dynamic_shared <= 32_768);
        (t::grid(s), n.dynamic_shared)
    };
    let gs = [
        (case_g(0, [1, 7, 64, 64, 512]), 0),
        (case_g(2, [2, 5, 64, 256, 512]), 0),
        (case_g(3, [2, 5, 64, 32, 128]), 1),
        (case_g(3, [2, 1, 64, 32, 128]), 1),
        (case_g(4, [4, 64, 1, 64, 256]), 2),
        (case_g(4, [3, 32, 0, 32, 128]), 2),
    ];
    let all = |d: Device| gs.iter().for_each(|(g, i)| _ = hit(g, &d, *i));
    _ = [&g17, &pre("metal", "applegpu_g15s")].map(|p| [BF, F3].map(|a| all(on(p, a, &[], &[]))));
    all(on(&g17, BF, &["w1"], &[]));
    for (p, st, k) in [(1u64, 5u64, 32u64), (8, 5, 64), (1, 7, 128), (8, 7, 256)] {
        let q = [&[][..], &["w2"], &["w1", "w2"]][(k as usize / 64).min(2)];
        let gr = hit(&case_g(1, [p, st, k, 256, 1024]), &on(&g17, BF, q, &[]), 0).0;
        assert_eq!(gr, (p as usize, 1, 256));
    }
    let m5 = on(&g17, BF, &[], &[]);
    assert!(hit(&case_g(2, [2, 5, 128, 5120, 256]), &m5, 0).1 == 5120 * 4 + 128 * 8);
    assert!(hit(&case_g(1, [1, 5, 64, 6144, 128]), &m5, 0).1 == 16);
    let ks = |s: &str| on(&g17, BF, &[], &s.split(',').collect::<Vec<_>>());
    let dfb = ks("dspark_shortlist:walk_warps=16,dspark_shortlist:branch_k_tile=32");
    let mk = "dspark_shortlist:enabled=0,metal_dspark_shortlist:enabled=1,\
        metal_dspark_shortlist:walk_warps=4,metal_dspark_shortlist:conf_warps=4,\
        metal_dspark_shortlist:branch_warps=4,metal_dspark_shortlist:branch_k_tile=16";
    let gfb = [hit(&gs[1].0, &dfb, 0).0, hit(&gs[4].0, &dfb, 2).0];
    let gmk = [0, 2, 4].map(|i| hit(&gs[i].0, &ks(mk), gs[i].1).0);
    assert!(gfb == [(2, 1, 256), (4, 2, 256)] && gmk == [(1, 1, 128), (10, 1, 128), (4, 4, 128)]);
    let no = |d| assert!(lo(&gs[0].0, &d).steps.iter().all(|s| s.rule != RULE));
    _ = ["dspark_shortlist", RULE].map(|r| no(ks(&format!("{r}:enabled=0"))));
    _ = [("cuda", "sm_121"), ("rocm", "gfx1151")].map(|(b, a)| no(on(&pre(b, a), BF, &[], &[])));
}

fn gumbel_pick(k: usize, bt: &[usize], w: [&IT; 3], cs: &[u32], gp: &[u32]) -> Vec<usize> {
    let ([w1, w2, b], mut out) = (w.map(|t| t.floats().unwrap()), Vec::with_capacity(10));
    let fsc = |n: usize| f32::from_bits((158 + (n.max(1) as u32).leading_zeros()) << 23);
    for ip in 0..2 {
        let (g, mut prev) = (&gp[ip * 8..ip * 8 + 8], bt[ip * 5] as u32);
        let (t, tk, tp) = (f32::from_bits(g[4]), g[5] as usize, f32::from_bits(g[6]));
        for s in 0..5 {
            let (b0, row) = ((ip * 5 + s) * k, &w1[prev as usize * 32..][..32]);
            let mut kp = Vec::with_capacity(k);
            for (&cid, &bv) in cs[b0..b0 + k].iter().zip(&b[b0..b0 + k]) {
                if cid < 512 && bv.is_finite() {
                    let col = &w2[cid as usize * 32..][..32];
                    let dot: f32 = col.iter().zip(row).map(|(x, y)| x * y).sum();
                    kp.push((cid, bv + dot));
                }
            }
            let mv = kp.iter().fold(f32::NEG_INFINITY, |m, &(_, z)| m.max(z));
            kp.retain(|&(_, z)| z >= (mv - 20.0 * t).max(mv + t * f32::from_bits(g[7])));
            let n0 = kp.len();
            kp.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            kp.truncate(if tk > 0 { tk } else { n0 });
            let qwt = |z: f32, sc: f32| (((z - mv) / t).max(-87.0).exp() * sc) as u64;
            if tp < 1.0 && kp.len() > 1 {
                let qs: Vec<u64> = kp.iter().map(|&(_, z)| qwt(z, fsc(n0))).collect();
                let lim = (f64::from(tp) * qs.iter().sum::<u64>() as f64).ceil() as u64;
                let (mut acc, mut n) = (0u64, 0usize);
                while n < qs.len() && acc < lim {
                    (acc, n) = (acc + qs[n], n + 1);
                }
                kp.truncate(n.max(1));
            }
            let (sc1, mut best) = (fsc(kp.len()), (f64::NEG_INFINITY, kp[0].0));
            for &(cid, val) in &kp {
                let (q, mut c) = (qwt(val, sc1), [cid, g[2] + s as u32, g[3], 0]);
                let (mut k0, mut k1) = (g[0], g[1]);
                for _ in 0..10 {
                    let (a, d) = (u64::from(c[0]) * 0xD251_1F53, u64::from(c[2]) * 0xCD9E_8D57);
                    let (ha, hd) = ((a >> 32) as u32, (d >> 32) as u32);
                    c = [hd ^ c[1] ^ k0, d as u32, ha ^ c[3] ^ k1, a as u32];
                    (k0, k1) = (k0.wrapping_add(0x9E37_79B9), k1.wrapping_add(0xBB67_AE85));
                }
                let bits = ((u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12)) & ((1 << 52) - 1);
                let u = (bits as f64 + 0.5) * f64::from_bits(0x3cb0_0000_0000_0000);
                let score = (q as f64).ln() - (-u.ln()).ln();
                let ok = q > 0 && (score, !cid) > (best.0, !best.1);
                best = if ok { (score, cid) } else { best };
            }
            (prev, _) = (best.1, out.push(best.1 as usize));
        }
    }
    out
}

/// Live Metal GPU parity for shortlist kernels.
#[test]
fn shortlist_matches_cpu() {
    let Some(cfg) = t::metal::metal() else { return };
    let (i4, mut rng) = (named("int4_g32").unwrap(), Noise(73));
    let seq = |n, m| (0..n).map(|i| ((i * 7 + 3) % m) as u32).collect();
    let u = |s: &[usize], v: Vec<u32>| IT::u32(s.into(), v);
    let iv = |s: &[usize], m| u(s, seq(s.iter().product(), m));
    let mut f = |s: &[usize]| rng.scaled(s, false, 0.35);
    let gd = |a, q: &[&str], k: &[&str]| dev(Device::guess(&cfg), a, q, k);
    let exec = |g: &Graph, d: &Device, ei: usize, w: &[IT], x: &[IT]| {
        let pl = lower(g, 0, &[], d).unwrap();
        t::rule_step(&pl, RULE, Some(ALL[ei]));
        t::run_step(t::opened(pl, &cfg, w).as_mut(), x)
    };
    let kt = ["metal_dspark_shortlist:branch_k_tile=32"];
    let chk = |tag, d, ws: &[IT], xs: &[IT]| {
        let (g, ei) = (case_g(tag, d), if tag < 3 { 0 } else { (tag - 2) as usize });
        let w = run(&g, ws, 0, xs).unwrap()[0].clone();
        for (act, tol) in [(BF, 3e-2), (F3, 1e-4)] {
            let got = exec(&g, &gd(act, &[], &kt), ei, ws, xs);
            let eq = tag < 3 && got.indices().unwrap() == w.indices().unwrap();
            assert!(eq || tag > 2 && max_abs_diff(&t::to_f32(&got), w.floats().unwrap()) <= tol);
        }
    };
    let (mut b1, mut c1) = (f(&[7, 64]).floats().unwrap().to_vec(), seq(448, 512));
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let (b1, c1) = (IT::f32(vec![7, 64], b1), u(&[7, 64], c1));
    let x0 = [iv(&[7], 512), f(&[448, 64]), b1, c1];
    chk(0, [1, 7, 64, 64, 512], &[f(&[512, 64])], &x0);
    let wc = [f(&[128, 32]), f(&[1, 96]), IT::f32(vec![1], vec![0.15])];
    let x1 = [f(&[10, 64]), iv(&[10], 128), iv(&[10], 128)];
    chk(3, [2, 5, 64, 32, 128], &wc, &x1);
    let x2 = [u(&[4], vec![3, 10, 999, 24]), f(&[1, 64]), f(&[1, 64, 64])];
    chk(4, [4, 64, 1, 64, 256], &[f(&[256, 64])], &x2);
    let x3 = [u(&[3], vec![3, 999, 17]), f(&[3, 32]), f(&[3, 32, 32])];
    chk(4, [3, 32, 0, 32, 128], &[f(&[128, 32])], &x3);
    let tb = f32::to_bits;
    let r = |p, t, tk, tp, m| [0x9abc_def0, 0x1234_5678, p, 0, tb(t), tk, tb(tp), tb(m)];
    let mut gp = r(42, 0.6, 0, 1.0, f32::NEG_INFINITY).to_vec();
    gp.extend(r(99, 0.8, 12, 0.75, 0.05f32.ln()));
    for (k, w) in [(32usize, 4), (64, 8)] {
        let (gg, bt) = (case_g(2, [2, 5, k as u64, 32, 512]), iv(&[10], 512));
        let ws = [f(&[512, 32]), f(&[512, 32])];
        let (mut bv, mut cv) = (f(&[10, k]).floats().unwrap().to_vec(), seq(10 * k, 400));
        (bv[0], bv[1], cv[2], bv[2]) = (f32::NAN, f32::NEG_INFINITY, 512, 9.0);
        let (bi, ci) = (IT::f32(vec![10, k], bv), u(&[10, k], cv.clone()));
        let wm = gumbel_pick(k, &bt.indices().unwrap(), [&ws[0], &ws[1], &bi], &cv, &gp);
        let x0 = [bt.clone(), bi.clone(), ci.clone(), u(&[2, 8], vec![0; 16])];
        let xm = [bt, bi, ci, u(&[2, 8], gp.clone())];
        let d = gd(F3, &[], &[&format!("{RULE}:walk_warps={w}")]);
        let ex = |x: &[IT]| exec(&gg, &d, 0, &ws, x).indices().unwrap();
        assert!(ex(&x0) == run(&gg, &ws, 0, &x0).unwrap()[0].indices().unwrap() && ex(&xm) == wm);
    }
    for (p, st, k, act) in [(1usize, 5usize, 64usize, BF), (8, 7, 128, F3)] {
        let (g, n) = (case_g(1, [p as u64, st as u64, k as u64, 256, 512]), p * st);
        let ws = [f(&[512, 256]), f(&[512, 256])];
        let mut bv = f(&[n, k]).floats().unwrap().to_vec();
        (0..n).for_each(|r| bv[r * k + (r * 17 + 3) % k] += 6.0);
        let xs = [iv(&[n], 512), IT::f32(vec![n, k], bv), iv(&[n, k], 512)];
        let want = run(&g, &[ws[0].clone(), t::rounded(i4, &ws[1])], 0, &xs).unwrap();
        assert!(exec(&g, &gd(act, &["w2"], &[]), 0, &ws, &xs).indices() == want[0].indices());
    }
}
