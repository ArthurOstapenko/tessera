//! Knobs, guards, and CUDA parity tests for `cuda_dspark_shortlist`.

mod common;

use common::{cdev, check_gpu, check_other_backends, de, fv, has, lo, no_r, pt, rs, run_plan, wt};
use tessera_cuda_dflash::{SHORTLIST_ENTRIES as ALL, SHORTLIST_RULE as RULE};
use tessera_gpukit::backend::Backend;
use tessera_graph::{Act, DType, Dim, DimName::*, Graph};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::module::bare_bounds;
use tessera_lower::{Compute, Device, Pins, knob_faults};
use tessera_rules as _;
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind, Linear, Model, Role, Tensor, Vector};

fn iv(s: &[usize], m: usize) -> IT {
    let vs = (0..s.iter().product())
        .map(|i| ((i * 7 + 3) % m) as u32)
        .collect();
    IT::u32(s.to_vec(), vs)
}

fn case_graph(idx: usize) -> Graph {
    let (ef, u, f) = (EntryKind::Forward, DType::U32, DType::F32);
    if matches!(idx, 0 | 4) {
        let (p, b, st, k, r, v) =
            [(2, 4, 4, 64, 32, 512), (1, 7, 7, 64, 64, 512)][usize::from(idx == 0)];
        let m = Model::new(vec![Dim::fixed(Vocab, v)]);
        let w1 = wt(&m, "w1", &[v, r]);
        let (pb, pf, pu) = (pt(&[p * b], u), pt(&[p * st, k], f), pt(&[p * st, k], u));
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
        let gbt = rs(&w1.gather(&bt), &[p, b, r]).slice(1, 0u64, 1u64);
        let anc = rs(&gbt, &[p, r]);
        let (mut prev, mut toks) = (None::<Tensor>, Vec::new());
        for s in 0..st {
            let bs = rs(&b3.slice(1, s, 1u64), &[p, k]);
            let cs = rs(&cf3.slice(1, s, 1u64), &[p, k]);
            let ws = rs(&w2s.slice(1, s, 1u64), &[p, k, r]);
            let emb = prev
                .as_ref()
                .map_or_else(|| anc.clone(), |t| rs(&w1.gather(t), &[p, r]));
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
    let (base, w2) = if sh {
        (bi.expand(0, b), w2i.expand(0, b))
    } else {
        (bi, w2i)
    };
    let mm = rs(&w1.gather(&par), &[b, 1, r]).matmul_rows(&w2);
    let mut y = base.add(&rs(&mm, &[b, k]));
    if !sh {
        y = y.scale(0.85).scale(1.0 / 12.0).act(Act::Tanh).scale(12.0);
    }
    m.finish([(Role::Logits, &y)])
}

#[test]
fn dflash_shortlist_suite() {
    let cu = include_str!("../src/dflash_shortlist.cu");
    assert!(knob_faults().is_empty() && bare_bounds(cu, Backend::Cuda) == 0);
    let dev = |f| cdev("sm_121", Pins::default().activations(f));
    let (mut n, mut cudas) = (Noise(73), runs());
    cudas.retain(|s| s.gpu() == Some(Backend::Cuda));
    let mut f = |s: &[usize]| fv(s, 0.4, &mut n);
    let raw = f(&[7, 64]);
    let mut b1: Vec<f32> = raw.floats().unwrap().iter().map(|v| v - 5.0).collect();
    let mut c1: Vec<u32> = (0..448).map(|i| ((i * 7 + 3) % 512) as u32).collect();
    (b1[0], c1[1], b1[1]) = (f32::NAN, 512, 9.0);
    b1[64..128].fill(f32::NEG_INFINITY);
    let (tb1, tc1) = (IT::f32(vec![7, 64], b1), IT::u32(vec![7, 64], c1));
    let x0 = vec![iv(&[7], 512), f(&[448, 64]), tb1, tc1];
    let x1 = vec![f(&[8, 64]), iv(&[8], 128), iv(&[8], 128)];
    let x2 = vec![iv(&[4], 256), f(&[1, 64]), f(&[1, 64, 64])];
    let x3 = vec![iv(&[3], 128), f(&[3, 32]), f(&[3, 32, 32])];
    let w1_c = vec![f(&[128, 32]), f(&[1, 96]), IT::f32(vec![1], vec![0.15])];
    let data = [
        (0, ALL[0], true, vec![f(&[512, 64])], x0),
        (1, ALL[1], false, w1_c, x1),
        (2, ALL[2], false, vec![f(&[256, 64])], x2),
        (3, ALL[2], false, vec![f(&[128, 32])], x3),
    ];
    for (is_bf16, act) in [(true, BF16_FORM), (false, F32_FORM)] {
        let dev0 = dev(act);
        for (i, entry, is_u32, ws, xs) in &data {
            let g = case_graph(*i);
            assert!(has(&lo(&g, &dev0), entry), "case {i}");
            let want = run(&g, ws, 0, xs).unwrap();
            let tol = (!*is_u32).then_some([1e-4, 3e-2][usize::from(is_bf16)]);
            for cfg in &cudas {
                let p = Pins::default().activations(act);
                let d = Device::guess(cfg).pinned(p).with_compute(Compute::Bf16);
                check_gpu((&g, &d, &ALL), (ws, xs, &want[0]), (cfg, tol, !is_bf16));
            }
        }
    }
    let (mut off, mut blk) = (dev(BF16_FORM), dev(BF16_FORM));
    off.knobs.parse("dspark_shortlist:enabled=0").unwrap();
    let ks = "walk_min_blocks=1 conf_min_blocks=2 branch_min_blocks=2 walk_warps=32 branch_warps=8 branch_k_tile=32";
    ks.split(' ')
        .for_each(|s| blk.knobs.parse(&format!("dspark_shortlist:{s}")).unwrap());
    let [g0, g1, g2, gg] = [0, 1, 2, 4].map(case_graph);
    assert!(no_r(&lo(&g0, &off), RULE) && has(&lo(&g0, &blk), ALL[0]));
    assert!(has(&lo(&g1, &blk), ALL[1]) && has(&lo(&g2, &blk), ALL[2]));
    check_other_backends(&g0, RULE);
    for w in [4, 8] {
        let mut d = dev(BF16_FORM);
        d.knobs.set("dspark_shortlist:walk_warps", w).unwrap();
        let pg = lo(&gg, &d);
        assert!(pg.steps.len() == 1 && pg.steps[0].kernel.name() == ALL[0]);
    }
    let (w1, w2, bt, bi) = (f(&[512, 32]), f(&[512, 32]), iv(&[8], 512), f(&[8, 64]));
    let cv: Vec<u32> = (0..512)
        .map(|i| 100 + ((i / 64 * 17 + i % 64 * 5) % 400) as u32)
        .collect();
    let (k0, k1) = (0x9abc_def0, 0x1234_5678);
    let r = |p, t: f32, tk, tp: f32, mp: f32| {
        [k0, k1, p, 0, t.to_bits(), tk, tp.to_bits(), mp.to_bits()]
    };
    let mut gp = r(42, 0.6, 0, 1.0, f32::NEG_INFINITY).to_vec();
    gp.extend(r(99, 0.8, 12, 0.75, 0.05f32.ln()));
    let ws = vec![w1.clone(), w2.clone()];
    let z = IT::u32(vec![2, 8], vec![0; 16]);
    let mut xg = vec![bt.clone(), bi.clone(), IT::u32(vec![8, 64], cv.clone()), z];
    let (bti, fs) = (
        bt.indices().unwrap(),
        [&w1, &w2, &bi].map(|t| t.floats().unwrap()),
    );
    let mut wm = ref_gumbel(0, &bti, fs, &cv, &gp[..8]);
    wm.extend(ref_gumbel(1, &bti, fs, &cv, &gp[8..]));
    assert!(wm.iter().all(|&id| id > 64));
    if cudas.is_empty() {
        return;
    }
    let w0 = run(&gg, &ws, 0, &xg).unwrap()[0].indices().unwrap();
    for cfg in &cudas {
        for w in [4, 8] {
            let p = Pins::default().activations(F32_FORM);
            let mut d = Device::guess(cfg).pinned(p).with_compute(Compute::Bf16);
            d.knobs.set("dspark_shortlist:walk_warps", w).unwrap();
            let pg = lo(&gg, &d);
            xg[3] = IT::u32(vec![2, 8], vec![0; 16]);
            assert_eq!(run_plan(pg.clone(), &ws, &xg, cfg).indices().unwrap(), w0);
            xg[3] = IT::u32(vec![2, 8], gp.clone());
            assert_eq!(run_plan(pg, &ws, &xg, cfg).indices().unwrap(), wm);
        }
    }
}

#[allow(clippy::approx_constant)]
fn ref_gumbel(p: usize, bt: &[usize], w: [&[f32]; 3], cs: &[u32], gp: &[u32]) -> Vec<usize> {
    let ([w1, w2, b], mut prev, mut out) = (w, bt[p * 4] as u32, Vec::with_capacity(4));
    let (t, tk, tp) = (f32::from_bits(gp[4]), gp[5] as usize, f32::from_bits(gp[6]));
    let mp = f32::from_bits(gp[7]);
    let fsc = |n: usize| f32::from_bits((127 + 31 + (n.max(1) as u32).leading_zeros()) << 23);
    let wt = |v: f32, mv: f32| {
        if v == mv {
            return 1.0f32;
        }
        let x = ((v - mv) / t).max(-87.0);
        let n = (x * 1.442695 + 0.5).floor();
        let r = (x - n * 0.6933594) - n * -2.1219444e-4;
        let poly = [1.3981999e-3, 8.333452e-3, 4.1665796e-2, 0.16666666, 0.5];
        let y = poly.iter().fold(1.9875691e-4 * r, |a, &c| a * r + c);
        (y * r * r + r + 1.0) * f32::from_bits(((n as i32 + 127) as u32) << 23)
    };
    for s in 0..4 {
        let base = (p * 4 + s) * 64;
        let (mut kept, mut mv) = (Vec::with_capacity(64), f32::NEG_INFINITY);
        for j in 0..64 {
            let (cid, pr) = (cs[base + j], prev as usize * 32);
            let cr = cid as usize * 32;
            let v = b[base + j] + (0..32).map(|x| w2[cr + x] * w1[pr + x]).sum::<f32>();
            mv = mv.max(v);
            kept.push((cid, v));
        }
        kept.retain(|&(_, v)| v >= (mv - 20.0 * t).max(mv + t * mp));
        let n0 = kept.len();
        if (tk > 0 && n0 > tk) || tp < 1.0 {
            kept.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            if tk > 0 && n0 > tk {
                kept.truncate(tk);
            }
            if tp < 1.0 && kept.len() > 1 {
                let (sc0, mut acc, mut k) = (fsc(n0), 0u64, 0usize);
                let mut qs = Vec::with_capacity(kept.len());
                for &(_, v) in &kept {
                    qs.push((wt(v, mv) * sc0) as u64);
                }
                let lim = (f64::from(tp) * qs.iter().sum::<u64>() as f64).ceil() as u64;
                while k < qs.len() && acc < lim {
                    acc += qs[k];
                    k += 1;
                }
                kept.truncate(k.max(1));
            }
        }
        assert!(tk == 0 || (n0 > tk && kept.len() < tk));
        let (sc1, mut bg, mut bi) = (fsc(kept.len()), f64::NEG_INFINITY, kept[0].0);
        for &(cid, v) in &kept {
            let q = (wt(v, mv) * sc1) as u64;
            let (mut c, mut k) = ([cid, gp[2] + s as u32, gp[3], 0], [gp[0], gp[1]]);
            for _ in 0..10 {
                let p0 = u64::from(0xD251_1F53u32) * u64::from(c[0]);
                let p1 = u64::from(0xCD9E_8D57u32) * u64::from(c[2]);
                let (h0, h1) = ((p0 >> 32) as u32, (p1 >> 32) as u32);
                c = [h1 ^ c[1] ^ k[0], p1 as u32, h0 ^ c[3] ^ k[1], p0 as u32];
                k[0] = k[0].wrapping_add(0x9E37_79B9);
                k[1] = k[1].wrapping_add(0xBB67_AE85);
            }
            let bits = ((u64::from(c[0]) << 20) ^ (u64::from(c[1]) >> 12)) & ((1u64 << 52) - 1);
            let g = (q as f64).ln() - (-((bits as f64 + 0.5) / ((1u64 << 52) as f64)).ln()).ln();
            if q > 0 && (g > bg || (g == bg && cid < bi)) {
                (bg, bi) = (g, cid);
            }
        }
        out.push(bi as usize);
        prev = bi;
    }
    out
}
