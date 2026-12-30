//! Knobs, guards, and CUDA/ROCm parity for DSpark shortlist kernels.

mod common;

use common::{cdev, check_gpu, check_other_backends, de, lo, no_r, pt, rs, run_plan, wt};
use tessera_cuda_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load, named};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Pins, Plan, Shape, Source, knob_faults};
use tessera_rule_cases::testing::{has_step as has, trellis::fill_f32};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Role, Tensor, Vector};

const RRULE: &str = "rocm_dspark_shortlist";
const RALL: [&str; 3] = [
    "rocm_dspark_shortlist_walk",
    "rocm_dspark_shortlist_conf",
    "rocm_dspark_branch_score",
];

fn iv(s: &[usize], m: usize) -> IT {
    let n: usize = s.iter().product();
    IT::u32(s.into(), (0..n).map(|i| ((i * 7 + 3) % m) as u32).collect())
}

fn case_graph(idx: usize) -> Graph {
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    if matches!(idx, 0 | 4) {
        let (p, st, r) = [(2, 4, 32), (1, 7, 64)][usize::from(idx == 0)];
        let (k, v) = (64, 512);
        let m = Model::new(vec![Dim::fixed(Vocab, v)]);
        let w1 = wt(&m, "w1", &[v, r]);
        let (pb, pf, pu) = (pt(&[p * st], u), pt(&[p * st, k], f), pt(&[p * st, k], u));
        let (bt, w2s, bi, cands, g_in) = if idx == 0 {
            let [bt, w2i, bi, cs] = m.entry(ef, [pb, pt(&[p * st * k, r], f), pf, pu]);
            (bt, rs(&w2i, &[p, st, k, r]), bi, cs, None)
        } else {
            let [bt, bi, cs, g] = m.entry(ef, [pb, pf, pu, pt(&[p, 8], u)]);
            let w2 = wt(&m, "w2", &[v, r]).gather(&rs(&cs, &[p * st * k]));
            (bt, rs(&w2, &[p, st, k, r]), bi, cs, Some(g))
        };
        let (b3, cf3) = (rs(&bi, &[p, st, k]), rs(&cands.cast(f), &[p, st, k]));
        let pm = cands.cast(f).shift(-((v - 1) as f32)).max(0.0).min(1.0);
        let pad3 = rs(&pm.scale(-1e30).scale(1e10), &[p, st, k]);
        let gbt = rs(&w1.gather(&bt), &[p, st, r]).slice(1, 0u64, 1u64);
        let anc = rs(&gbt, &[p, r]);
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let bs = rs(&b3.slice(1, s, 1u64), &[p, k]);
            let cs = rs(&cf3.slice(1, s, 1u64), &[p, k]);
            let ws = rs(&w2s.slice(1, s, 1u64), &[p, k, r]);
            let emb = prev.map_or(anc.clone(), |t| rs(&w1.gather(&t), &[p, r]));
            let mut cur = bs.add(&rs(&rs(&emb, &[p, 1, r]).matmul_rows(&ws), &[p, k]));
            if idx == 0 {
                cur = cur.scale(0.9).scale(1.0 / 15.0).act(Act::Tanh).scale(15.0);
                cur = cur.add(&rs(&pad3.slice(1, s, 1u64), &[p, k]));
            }
            let tf = cs.take(&cur.top_k(1u64));
            (prev, _) = (Some(tf.cast(u)), toks.push(tf));
        }
        let cat = toks.into_iter().reduce(|a, b| a.concat(&b)).unwrap();
        let mut ids_f = cat.reshape(de(&[p * st]));
        if let Some(g) = g_in {
            let z0 = g.cast(f).slice(1, 0u64, 1u64).scale(0.0).expand(1, st);
            ids_f = ids_f.add(&z0.reshape(de(&[p * st])));
        }
        return m.finish([(Role::Tokens, &ids_f.cast(u))]);
    }
    if idx == 1 {
        let m = Model::new(vec![Dim::fixed(Vocab, 128), Dim::fixed(Hidden, 64)]);
        let [dr, bt, ids] = m.entry(ef, [pt(&[8, 64], f), pt(&[8], u), pt(&[8], u)]);
        let w1 = wt(&m, "w1", &[128, 32]);
        let pr = Linear::of(wt(&m, "proj", &[1, 96]));
        let bi = Vector::of(wt(&m, "bias", &[1]));
        let anc = rs(&bt.cast(f), &[2, 4]).slice(1, 0u64, 1u64);
        let tail = rs(&ids.cast(f), &[2, 4]).slice(1, 0u64, 3u64);
        let prev = rs(&anc.concat(&tail), &[8]).cast(u);
        let y = dr.concat(&w1.gather(&prev)).matmul(&pr).add_vector(&bi);
        return m.finish([(Role::Taps, &y.act(Act::Sigmoid).reshape(de(&[8])))]);
    }
    let sh = idx == 2;
    let (b, k, r, v, rows) = [(3, 32, 32, 128, 3), (4, 64, 64, 256, 1)][usize::from(sh)];
    let m = Model::new(vec![Dim::fixed(Vocab, v)]);
    let [par, bi, w2i] = m.entry(ef, [pt(&[b], u), pt(&[rows, k], f), pt(&[rows, k, r], f)]);
    let w1 = wt(&m, "w1", &[v, r]);
    let [base, w2] = [bi, w2i].map(|t| if sh { t.expand(0, b) } else { t });
    let mm = rs(&w1.gather(&par), &[b, 1, r]).matmul_rows(&w2);
    let mut y = base.add(&rs(&mm, &[b, k]));
    if !sh {
        y = y.scale(0.85).scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    }
    m.finish([(Role::Logits, &y)])
}

fn rinfo(p: &Plan, e: &str) -> (&'static str, Shape) {
    let s = p.steps.iter().find(|s| s.kernel.name() == e).unwrap();
    assert_eq!(s.rule, RRULE);
    match s.kernel.source() {
        Source::Fixed { text, .. } => (text[Backend::Rocm], s.kernel.launches(s)[0].shape),
        _ => panic!("bad {e}"),
    }
}

#[test]
fn dflash_shortlist_suite() {
    let cu = include_str!("../src/dflash_shortlist.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    assert_eq!(bare_bounds(cu, Backend::Rocm), 0);
    let pi = |a: &'static dyn Load| Pins::default().activations(a);
    let gd = |d: Device, f| d.pinned(pi(f)).with_compute(Compute::Bf16);
    let plat = |k, a| Device::default().on(Platform::preset(k, a).unwrap());
    let (dev, rdev) = (|f| cdev("sm_121", pi(f)), |a, f| gd(plat("rocm", a), f));
    let (mut n, mut gpus) = (Noise(73), runs());
    gpus.retain(|s| matches!(s.gpu(), Some(Backend::Cuda | Backend::Rocm)));
    let mut f = |s: &[usize]| fill_f32(s.to_vec(), 0.4, &mut n);
    let raw = f(&[7, 64]);
    let mut b1: Vec<f32> = raw.floats().unwrap().iter().map(|v| v - 5.0).collect();
    let mut c1: Vec<u32> = (0..448).map(|i| ((i * 7 + 3) % 512) as u32).collect();
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let (tb1, tc1) = (IT::f32(vec![7, 64], b1), IT::u32(vec![7, 64], c1));
    let x0 = vec![iv(&[7], 512), f(&[448, 64]), tb1, tc1];
    let x1 = vec![f(&[8, 64]), iv(&[8], 128), iv(&[8], 128)];
    let p2 = IT::u32(vec![4], vec![3, 10, 999, 24]);
    let p3 = IT::u32(vec![3], vec![3, 999, 17]);
    let x2 = vec![p2, f(&[1, 64]), f(&[1, 64, 64])];
    let x3 = vec![p3, f(&[3, 32]), f(&[3, 32, 32])];
    let w1_c = vec![f(&[128, 32]), f(&[1, 96]), IT::f32(vec![1], vec![0.15])];
    let data = [
        (0, 0, true, vec![f(&[512, 64])], x0),
        (1, 1, false, w1_c, x1),
        (2, 2, false, vec![f(&[256, 64])], x2),
        (3, 2, false, vec![f(&[128, 32])], x3),
    ];
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let dev0 = dev(act);
        for (i, ei, is_u32, ws, xs) in &data {
            let g = case_graph(*i);
            assert!(has(&lo(&g, &dev0), ALL[*ei]), "case {i}");
            let want = run(&g, ws, 0, xs).unwrap();
            let tol = (!*is_u32).then_some([1e-4, 3e-2][usize::from(is_bf16)]);
            for cfg in &gpus {
                let d = gd(Device::guess(cfg), act);
                let all = [&ALL, &RALL][usize::from(cfg.gpu() == Some(Backend::Rocm))];
                check_gpu((&g, &d, all), (ws, xs, &want[0]), (cfg, tol, !is_bf16));
            }
        }
    }
    let (mut off, mut blk) = (dev(BF16_FORM), dev(BF16_FORM));
    off.knobs.parse("dspark_shortlist:enabled=0").unwrap();
    let ks = "walk_min_blocks=1 conf_min_blocks=2 branch_min_blocks=2 walk_warps=32 branch_warps=8 branch_k_tile=32";
    ks.split(' ')
        .for_each(|s| blk.knobs.parse(&format!("dspark_shortlist:{s}")).unwrap());
    let [g0, g1, g2, g3, gg] = [0, 1, 2, 3, 4].map(case_graph);
    assert!(no_r(&lo(&g0, &off), RULE) && has(&lo(&g0, &blk), ALL[0]));
    assert!(has(&lo(&g1, &blk), ALL[1]) && has(&lo(&g2, &blk), ALL[2]));
    check_other_backends(&g0, RULE);
    let rg = [(&g0, 0), (&g1, 1), (&g2, 2), (&g3, 2), (&gg, 0)];
    for (arch, l) in [("gfx1151", 32), ("gfx1201", 32), ("gfx942", 64)] {
        let def = format!("#define TESSERA_LANES {l}");
        for act in [F32_FORM, BF16_FORM] {
            let d = rdev(arch, act);
            rg.iter()
                .for_each(|&(g, i)| assert!(rinfo(&lo(g, &d), RALL[i]).0.contains(&def)));
            assert_eq!(rinfo(&lo(&g2, &d), RALL[2]).1, Shape::grid((4, 2), 8 * l));
        }
    }
    let (mut roff, mut rd9) = (rdev("gfx1151", BF16_FORM), rdev("gfx942", BF16_FORM));
    roff.knobs.set(&format!("{RRULE}:enabled"), 0).unwrap();
    assert!(no_r(&lo(&g0, &roff), RRULE) && no_r(&lo(&gg, &roff), RRULE));
    assert!(no_r(&lo(&g0, &dev(BF16_FORM)), RRULE));
    assert!(no_r(&lo(&g0, &plat("metal", "applegpu_g15s")), RRULE));
    let rs_k = "walk_waves=32 conf_waves=4 branch_waves=4 branch_k_tile=0 waves_per_eu=4";
    rs_k.split(' ')
        .for_each(|s| rd9.knobs.parse(&format!("{RRULE}:{s}")).unwrap());
    let rw = rinfo(&lo(&gg, &rd9), RALL[0]).0;
    let rc = rinfo(&lo(&g1, &rd9), RALL[1]).0;
    let (rb, rbs) = rinfo(&lo(&g2, &rd9), RALL[2]);
    assert!(rw.contains("RDS_WALK_WAVES 16") && rw.contains("RDS_GUMBEL_K 64"));
    assert!(rw.contains("RDS_WAVES_PER_EU 4") && rc.contains("RDS_CONF_WAVES 4"));
    assert!(rb.contains("RDS_BRANCH_WAVES 4") && rbs == Shape::grid((4, 1), 256));
    for w in [4, 8] {
        let mut d = dev(BF16_FORM);
        d.knobs.set("dspark_shortlist:walk_warps", w).unwrap();
        let pg = lo(&gg, &d);
        assert!(pg.steps.len() == 1 && pg.steps[0].kernel.name() == ALL[0]);
    }
    let i4 = named("int4_g32").unwrap();
    let i4p = |a| Pins::default().activations(a).pin("w1", a).pin("w2", i4);
    for a in [BF16_FORM, F32_FORM] {
        let p = lo(&gg, &cdev("sm_121", i4p(a)));
        assert!(p.steps.len() == 1 && p.steps[0].kernel.name() == ALL[0]);
    }
    let (w1, w2, bt) = (f(&[512, 32]), f(&[512, 32]), iv(&[8], 512));
    let mut bv: Vec<f32> = f(&[8, 64]).floats().unwrap().to_vec();
    let mut cv: Vec<u32> = (0..512).map(|i| 100 + (i as u32 * 7 + 13) % 400).collect();
    (bv[0], bv[1], cv[2], bv[2]) = (f32::NAN, f32::NEG_INFINITY, 512, 9.0);
    let bi = IT::f32(vec![8, 64], bv);
    let tb = f32::to_bits;
    let r = |p, t, tk, tp, mp| [0x9abc_def0, 0x1234_5678, p, 0, tb(t), tk, tb(tp), tb(mp)];
    let mut gp = r(42, 0.6, 0, 1.0, f32::NEG_INFINITY).to_vec();
    gp.extend(r(99, 0.8, 12, 0.75, 0.05f32.ln()));
    let ws = vec![w1.clone(), w2.clone()];
    let z = IT::u32(vec![2, 8], vec![0; 16]);
    let mut xg = vec![bt.clone(), bi.clone(), IT::u32(vec![8, 64], cv.clone()), z];
    let fs = [&w1, &w2, &bi].map(|t| t.floats().unwrap());
    let wm = ref_gumbel(&bt.indices().unwrap(), fs, &cv, &gp);
    assert!(wm.iter().all(|&id| id > 64 && id < 512));
    if gpus.is_empty() {
        return;
    }
    let w0 = run(&gg, &ws, 0, &xg).unwrap()[0].indices().unwrap();
    for cfg in &gpus {
        let is_r = usize::from(cfg.gpu() == Some(Backend::Rocm));
        let (gr, kw) = [("dspark_shortlist", "warps"), (RRULE, "waves")][is_r];
        for w in [4, 8] {
            let mut d = gd(Device::guess(cfg), F32_FORM);
            d.knobs.set(&format!("{gr}:walk_{kw}"), w).unwrap();
            let pg = lo(&gg, &d);
            xg[3] = IT::u32(vec![2, 8], vec![0; 16]);
            assert_eq!(run_plan(pg.clone(), &ws, &xg, cfg).indices().unwrap(), w0);
            xg[3] = IT::u32(vec![2, 8], gp.clone());
            assert_eq!(run_plan(pg, &ws, &xg, cfg).indices().unwrap(), wm);
        }
        for a in [BF16_FORM, F32_FORM].into_iter().filter(|_| is_r == 0) {
            let mut d = gd(Device::guess(cfg), a).pinned(i4p(a));
            let pg = lo(&gg, &d);
            d.knobs.parse("dspark_shortlist:enabled=0").unwrap();
            let (pr, ri) = (lo(&gg, &d), |p, x: &[IT]| {
                run_plan(p, &ws, x, cfg).indices().unwrap()
            });
            xg[3] = IT::u32(vec![2, 8], vec![0; 16]);
            assert_eq!(ri(pg.clone(), &xg), ri(pr, &xg));
            xg[3] = IT::u32(vec![2, 8], gp.clone());
            assert!(ri(pg, &xg).iter().all(|&id| id < 512));
        }
    }
}

fn ref_gumbel(bt: &[usize], w: [&[f32]; 3], cs: &[u32], gp: &[u32]) -> Vec<usize> {
    let ([w1, w2, b], mut out) = (w, Vec::with_capacity(8));
    let fsc = |n: usize| f32::from_bits((127 + 31 + (n.max(1) as u32).leading_zeros()) << 23);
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
                    let v = bv + (0..32).map(|x| w2[cr + x] * w1[pr + x]).sum::<f32>();
                    (mv, _) = (mv.max(v), kp.push((cid, v)));
                }
            }
            kp.retain(|&(_, v)| v >= (mv - 20.0 * t).max(mv + t * f32::from_bits(g[7])));
            let n0 = kp.len();
            kp.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            kp.truncate(if tk > 0 { tk } else { n0 });
            if tp < 1.0 && kp.len() > 1 {
                let (sc0, mut acc, mut k) = (fsc(n0), 0u64, 0usize);
                let qs: Vec<_> = kp.iter().map(|&(_, v)| (wt(v, mv) * sc0) as u64).collect();
                let lim = (f64::from(tp) * qs.iter().sum::<u64>() as f64).ceil() as u64;
                while k < qs.len() && acc < lim {
                    (acc, k) = (acc + qs[k], k + 1);
                }
                kp.truncate(k.max(1));
            }
            assert!(tk == 0 || (n0 > tk && kp.len() < tk));
            let (sc1, mut bg, mut bi) = (fsc(kp.len()), f64::NEG_INFINITY, kp[0].0);
            for &(cid, v) in &kp {
                let (q, mut c) = ((wt(v, mv) * sc1) as u64, [cid, g[2] + s as u32, g[3], 0]);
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
