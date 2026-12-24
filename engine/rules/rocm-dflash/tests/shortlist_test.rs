//! ROCm lowering and live GPU parity for `rocm_dspark_shortlist`.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimExpr, DimName::*, Graph, PathSeg, TensorType};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load};
use tessera_lower::module::{bare_bounds, faults};
use tessera_lower::{Compute, Device, Pins, Plan, Shape, Source, Step, knob_faults, lower};
use tessera_rocm_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights_with};
use tessera_trace::{EntryKind, Linear, Model, Port, Role, Tensor, Vector};

fn mk_graph(gum: bool) -> Graph {
    let de = |d: &[u64]| d.iter().map(|&x| DimExpr::from(x)).collect::<Vec<_>>();
    let ty = |d: &[u64], dt| TensorType::new(de(d), dt);
    let (ef, u, f, role) = (EntryKind::Forward, DType::U32, DType::F32, Role::Tokens);
    let pt = |ty| Port { role, ty };
    let (pu, pf) = (|d: &[u64]| pt(ty(d, u)), |d: &[u64]| pt(ty(d, f)));
    let m = Model::new(vec![Dim::fixed(Vocab, 512), Dim::fixed(Hidden, 64)]);
    let wt = |k: &str, d: &[u64]| m.weight(&[PathSeg::Field(k.into())], ty(d, f));
    let rs = |t: &Tensor, d: &[u64]| t.reshape(de(d));
    let sl = |t: &Tensor, s, d: &[u64]| rs(&t.slice(1, s, 1u64), d);
    let (w1, p0, p1, p2) = (wt("w1", &[512, 32]), pu(&[8]), pf(&[8, 64]), pu(&[8, 64]));
    let (bt, w2, bi, cs, aux) = if gum {
        let (pg, q1, q2) = (pu(&[2, 8]), pf(&[1, 64]), pf(&[1, 64, 32]));
        let [bt, bi, cs, g, bs, ws] = m.entry(ef, [p0, p1, p2, pg, q1, q2]);
        let w2 = wt("w2", &[512, 32]).gather(&rs(&cs, &[512]));
        (bt, w2, bi, cs, vec![g, bs, ws])
    } else {
        let [bt, w2, bi, cs, dr] = m.entry(ef, [p0, pf(&[512, 32]), p1, p2, pf(&[8, 64])]);
        (bt, w2, bi, cs, vec![dr])
    };
    let (b3, cf3) = (rs(&bi, &[2, 4, 64]), rs(&cs.cast(f), &[2, 4, 64]));
    let pm = cs.cast(f).shift(-511.0).max(0.0).min(1.0);
    let pad3 = rs(&pm.scale(-1e30).scale(1e10), &[2, 4, 64]);
    let anc = sl(&rs(&w1.gather(&bt), &[2, 4, 32]), 0u64, &[2, 32]);
    let (w2s, mut prev, mut toks) = (rs(&w2, &[2, 4, 64, 32]), None, Vec::new());
    let g1 = |t: &Tensor| rs(&w1.gather(t), &[2, 32]);
    for s in 0..4 {
        let (bs, ws) = (sl(&b3, s, &[2, 64]), sl(&w2s, s, &[2, 64, 32]));
        let emb = prev.as_ref().map_or_else(|| anc.clone(), g1);
        let mut cur = bs.add(&rs(&rs(&emb, &[2, 1, 32]).matmul_rows(&ws), &[2, 64]));
        if !gum {
            let c = cur.scale(0.9).scale(1.0 / 15.0).act(Act::Tanh).scale(15.0);
            cur = c.add(&sl(&pad3, s, &[2, 64]));
        }
        let tf = sl(&cf3, s, &[2, 64]).take(&cur.top_k(1u64));
        (prev, _) = (Some(tf.cast(u)), toks.push(tf));
    }
    let out = rs(&toks.into_iter().reduce(|a, c| a.concat(&c)).unwrap(), &[8]);
    if gum {
        let z = aux[0].cast(f).slice(1, 0u64, 1u64).scale(0.0).expand(1, 4);
        let ids = out.add(&rs(&z, &[8])).cast(u);
        let mm = rs(&w1.gather(&bt), &[8, 1, 32]).matmul_rows(&aux[2].expand(0, 8));
        let br = aux[1].expand(0, 8).add(&rs(&mm, &[8, 64]));
        return m.finish([(role, &ids), (Role::Logits, &br)]);
    }
    let (ids, a) = (out.cast(u), rs(&bt.cast(f), &[2, 4]).slice(1, 0u64, 1u64));
    let t = rs(&ids.cast(f), &[2, 4]).slice(1, 0u64, 3);
    let feat = aux[0].concat(&w1.gather(&rs(&a.concat(&t), &[8]).cast(u)));
    let cf = feat.matmul(&Linear::of(wt("proj", &[1, 96])));
    let cb = Vector::of(wt("bias", &[1]));
    let conf = rs(&cf.add_vector(&cb).act(Act::Sigmoid), &[8]);
    let mm = rs(&w1.gather(&bt), &[8, 1, 32]).matmul_rows(&rs(&w2, &[8, 64, 32]));
    let br = aux[0].add(&rs(&mm, &[8, 64])).scale(0.85);
    let br = br.scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    m.finish([(role, &ids), (Role::Taps, &conf), (Role::Logits, &br)])
}

fn host_gumbel(bt: &[usize], w: [&IT; 3], cs: &[u32], gp: &[u32]) -> Vec<usize> {
    let ([w1, w2, b], mut out) = (w.map(|t| t.floats().unwrap()), Vec::with_capacity(8));
    let sc = |n: usize| f32::from_bits((127 + 31 + (n.max(1) as u32).leading_zeros()) << 23);
    for p in 0..2 {
        let (g, mut prev) = (&gp[p * 8..p * 8 + 8], bt[p * 4] as u32);
        let (t, tk, tp) = (f32::from_bits(g[4]), g[5] as usize, f32::from_bits(g[6]));
        let wt = |v: f32, mv: f32| {
            let x = ((v - mv) / t).max(-87.0);
            let n = (x * std::f32::consts::LOG2_E + 0.5).floor();
            let r = (x - n * 0.6933594) - n * -2.1219444e-4;
            let poly = [1.3981999e-3, 8.333452e-3, 4.1665796e-2, 1.6666665e-1, 0.5];
            let y = poly.iter().fold(1.9875691e-4, |a, &c| a * r + c);
            (y * (r * r) + r + 1.0) * f32::from_bits(((n as i32 + 127) as u32) << 23)
        };
        for s in 0..4 {
            let (b0, mut kp, mut mv) = ((p * 4 + s) * 64, Vec::new(), f32::NEG_INFINITY);
            for (&cid, &bv) in cs[b0..b0 + 64].iter().zip(&b[b0..b0 + 64]) {
                if cid < 512 && bv.is_finite() {
                    let (pr, cr) = (prev as usize * 32, cid as usize * 32);
                    let v = bv + (0..32).map(|c| w2[cr + c] * w1[pr + c]).sum::<f32>();
                    (mv, _) = (mv.max(v), kp.push((cid, v)));
                }
            }
            kp.retain(|&(_, v)| v >= (mv - 20.0 * t).max(mv + t * f32::from_bits(g[7])));
            let n0 = kp.len();
            kp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            kp.truncate(if tk > 0 { tk } else { n0 });
            if tp < 1.0 && kp.len() > 1 {
                let (s0, mut acc, mut k) = (sc(n0), 0u64, 0usize);
                let qs: Vec<_> = kp.iter().map(|&(_, v)| (wt(v, mv) * s0) as u64).collect();
                let lim = (f64::from(tp) * qs.iter().sum::<u64>() as f64).ceil() as u64;
                while k < qs.len() && acc < lim {
                    (acc, k) = (acc + qs[k], k + 1);
                }
                kp.truncate(k.max(1));
            }
            let (s1, mut bg, mut bi) = (sc(kp.len()), f64::NEG_INFINITY, kp[0].0);
            for &(cid, v) in &kp {
                let (q, mut c) = ((wt(v, mv) * s1) as u64, [cid, g[2] + s as u32, g[3], 0]);
                let (mut k0, mut k1) = (g[0], g[1]);
                for _ in 0..10 {
                    let (p0, p1) = (0xD251_1F53 * u64::from(c[0]), 0xCD9E_8D57 * u64::from(c[2]));
                    let (h0, h1) = ((p0 >> 32) as u32, (p1 >> 32) as u32);
                    c = [h1 ^ c[1] ^ k0, p1 as u32, h0 ^ c[3] ^ k1, p0 as u32];
                    (k0, k1) = (k0.wrapping_add(0x9E37_79B9), k1.wrapping_add(0xBB67_AE85));
                }
                let u = ((u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12)) & ((1u64 << 52) - 1);
                let gv = (q as f64).ln() - (-((u as f64 + 0.5) / ((1u64 << 52) as f64)).ln()).ln();
                if q > 0 && (gv > bg || (gv == bg && cid < bi)) {
                    (bg, bi) = (gv, cid);
                }
            }
            (prev, _) = (bi, out.push(bi as usize));
        }
    }
    out
}

#[test]
fn rocm_shortlist_suite() {
    let cu = include_str!("../src/dflash_shortlist.cu");
    assert!(faults().is_empty() && knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    let (g0, g1) = (mk_graph(false), mk_graph(true));
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let no_r = |g: &Graph, d: &Device| lo(g, d).steps.iter().all(|s| s.rule != RULE);
    let info = |p: &Plan, e: &str| {
        let ok = |s: &Step| s.rule == RULE && s.kernel.name() == e;
        let s = p.steps.iter().find(|s| ok(s)).unwrap();
        match s.kernel.source() {
            Source::Fixed { text, .. } => (text[Backend::Rocm], s.kernel.launches(s)[0].shape),
            _ => panic!("bad {e}"),
        }
    };
    let has = |p: &Plan, e, k: &str| info(p, e).0.contains(k);
    let pi = |a: &'static dyn Load| Pins::default().activations(a);
    let dev = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    let on = |a, act| dev("rocm", a).pinned(pi(act)).with_compute(Compute::Bf16);
    for (arch, l) in [("gfx1151", 32), ("gfx1201", 32), ("gfx942", 64)] {
        let def = format!("#define TESSERA_LANES {l}");
        for act in [F3, BF] {
            let (p0, p1) = (lo(&g0, &on(arch, act)), lo(&g1, &on(arch, act)));
            assert!(ALL.iter().all(|e| has(&p0, e, &def)) && has(&p1, ALL[0], &def));
            assert!(has(&p1, ALL[2], &def) && info(&p0, ALL[2]).1 == Shape::grid((8, 2), 8 * l));
        }
    }
    let mut off = on("gfx1151", BF);
    off.knobs.set(&format!("{RULE}:enabled"), 0).unwrap();
    assert!(no_r(&g0, &off) && no_r(&g1, &off));
    assert!(no_r(&g0, &dev("metal", "applegpu_g15s")) && no_r(&g0, &dev("cuda", "sm_121")));
    let mut d9 = on("gfx942", BF);
    for s in "walk_waves=32 conf_waves=4 branch_waves=4 branch_k_tile=0 waves_per_eu=4".split(' ') {
        d9.knobs.parse(&format!("{RULE}:{s}")).unwrap();
    }
    let (t0, t1) = (lo(&g0, &d9), lo(&g1, &d9));
    assert!(has(&t1, ALL[0], "RDS_WALK_WAVES 16") && has(&t1, ALL[0], "RDS_GUMBEL_K 64"));
    assert!(has(&t1, ALL[0], "RDS_WAVES_PER_EU 4") && has(&t0, ALL[1], "RDS_CONF_WAVES 4"));
    assert!(has(&t1, ALL[2], "BRANCH_WAVES 4") && info(&t1, ALL[2]).1 == Shape::grid((8, 1), 256));
    let mut rng = Noise(73);
    let w0 = weights_with(&g0, &mut rng, |_| (0.0, 0.4));
    let gw = weights_with(&g1, &mut rng, |_| (0.0, 0.4));
    let mut vf = |n| (0..n).map(|_| rng.draw() * 0.4).collect::<Vec<_>>();
    let (mut b1, dr) = (vf(512), vf(512));
    let tf = |d: &[usize], v| IT::f32(d.into(), v);
    let tu = |d: &[usize], v| IT::u32(d.into(), v);
    let bt = tu(&[8], vec![3, 10, 17, 24, 31, 999, 45, 52]);
    let mut c1: Vec<_> = (0..512).map(|i| 100 + (i as u32 * 7 + 13) % 400).collect();
    let (mut gcv, mut gbv) = (c1.clone(), dr.clone());
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    (gbv[0], gbv[1], gcv[2], gbv[2]) = (f32::NAN, f32::NEG_INFINITY, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let mut x0 = vec![bt.clone(), tf(&[512, 32], vf(16384))];
    x0.extend([tf(&[8, 64], b1), tu(&[8, 64], c1), tf(&[8, 64], dr)]);
    let tb = f32::to_bits;
    let gr = |s, t, k, p, m| [0x9abc_def0, 0x1234_5678, s, 0, tb(t), k, tb(p), tb(m)];
    let mut gp = gr(42, 0.6, 0, 1.0, f32::NEG_INFINITY).to_vec();
    gp.extend(gr(99, 0.8, 12, 0.75, 0.05f32.ln()));
    let (g1b, g1w) = (tf(&[1, 64], vf(64)), tf(&[1, 64, 32], vf(2048)));
    let mut gx = vec![bt.clone(), tf(&[8, 64], gbv), tu(&[8, 64], gcv.clone())];
    gx.extend([tu(&[2, 8], vec![0; 16]), g1b, g1w]);
    let id0 = |g: &Graph, w, x| run(g, w, 0, x).unwrap()[0].indices().unwrap();
    let (r0, r1) = (id0(&g0, &w0, &x0), id0(&g1, &gw, &gx));
    let gm = host_gumbel(&bt.indices().unwrap(), [&gw[0], &gw[1], &gx[1]], &gcv, &gp);
    let f3 = |t: &IT| t.view().to_f32().unwrap();
    let mut live = tessera_run_device::testing::runs();
    live.retain(|c| c.gpu() == Some(Backend::Rocm));
    for cfg in live {
        let gd = Device::guess(&cfg).with_compute(Compute::Bf16);
        let go = |g: &Graph, d: &Device, ws: &[IT], xs: &[IT]| {
            let mut r = tessera_run::open(lo(g, d), &cfg).unwrap();
            for (i, w) in ws.iter().enumerate() {
                r.load(i as u32, w.view()).unwrap();
            }
            r.run(&xs.iter().map(IT::view).collect::<Vec<_>>()).unwrap()
        };
        let ok = |a: &[IT], b: &[IT], i, t| max_abs_diff(&f3(&a[i]), &f3(&b[i])) <= t;
        for (bf, act) in [(false, F3), (true, BF)] {
            let (dev, tol) = (gd.clone().pinned(pi(act)), [1e-4, 3e-2][usize::from(bf)]);
            let off_d = ALL.iter().fold(dev.clone(), |d, &e| d.without(e));
            let (got, base) = (go(&g0, &dev, &w0, &x0), go(&g0, &off_d, &w0, &x0));
            let (a1, b1) = (go(&g1, &dev, &gw, &gx), go(&g1, &off_d, &gw, &gx));
            let gi = got[0].indices().unwrap();
            assert!(gi == base[0].indices().unwrap() && (bf || gi == r0));
            assert!(ok(&got, &base, 1, tol) && ok(&got, &base, 2, tol) && ok(&a1, &b1, 1, tol));
        }
        for w in [4u64, 8] {
            let mut d = gd.clone().pinned(pi(F3));
            d.knobs.set(&format!("{RULE}:walk_waves"), w).unwrap();
            gx[3] = tu(&[2, 8], vec![0; 16]);
            assert_eq!(go(&g1, &d, &gw, &gx)[0].indices().unwrap(), r1);
            gx[3] = tu(&[2, 8], gp.clone());
            assert_eq!(go(&g1, &d, &gw, &gx)[0].indices().unwrap(), gm);
        }
    }
}
