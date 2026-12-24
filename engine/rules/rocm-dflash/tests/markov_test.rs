//! ROCm lowering and live parity for `rocm_dspark_markov`.

use tessera_gpukit::{backend::Backend, platform::Platform};
use tessera_graph::{DType::F32 as F, DType::U32 as U, DimName::*, *};
use tessera_interp::{Tensor as IT, run};
use tessera_lower::form::{BF16_FORM as BF, F32_FORM as F3, Load};
use tessera_lower::{Compute, Device, Pins, Plan, Source, knob_faults, lower, module::*};
use tessera_rocm_dflash::{MARKOV_ENTRIES as ALL, MARKOV_RULE as RULE};
use tessera_rules as _;
use tessera_testkit::{Noise, max_abs_diff, weights_with};
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role, Tensor, Vector};

fn pt(xs: &[u64], dt: DType) -> Port {
    let ds: Vec<_> = xs.iter().map(|&v| v.into()).collect();
    let (role, ty) = (Role::Tokens, TensorType::new(ds, dt));
    Port { role, ty }
}
fn rs(t: &Tensor, xs: &[u64]) -> Tensor {
    t.reshape(xs.iter().map(|&v| v.into()).collect::<Vec<_>>())
}
fn wt(m: &Model, k: &str, xs: &[u64]) -> Tensor {
    m.weight(&[PathSeg::Field(k.into())], pt(xs, F).ty)
}
fn core_g() -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, 64), Dim::fixed(Hidden, 32)]);
    let p1 = |t: &Tensor| t.permute(&[0, 2, 1]);
    let j1 = |a: &Tensor, b: &Tensor| p1(&p1(a).concat(&p1(b)));
    let (a, b, c) = (pt(&[8], U), pt(&[6, 32], F), pt(&[2, 1, 16], F));
    let (d, e) = (pt(&[2, 4200], F), pt(&[2, 1, 6], F));
    let (f, t) = (pt(&[2, 1, 6], U), pt(&[2, 1], U));
    let [bt, dr, em, x2, gv, gi, k0, k1] = m.entry(Forward, [a, b, c, d, e, f, t.clone(), t]);
    let w = |k, s| wt(&m, k, s);
    let y0 = rs(&w("w1", &[64, 16]).gather(&bt), &[2, 4, 16]).slice(1, 0u64, 1u64);
    let st = j1(&j1(&em.scale(1.0), &em.scale(0.5)), &em.scale(0.25));
    let cat = dr.concat(&rs(&st, &[6, 16]));
    let c5 = cat.matmul(&Linear::of(w("p5", &[1, 48])));
    let y1 = c5.add_vector(&Vector::of(w("b5", &[1]))).act(Act::Sigmoid);
    let c6 = dr.scale(1.0).matmul(&Linear::of(w("p6", &[1, 32])));
    let y2 = c6.add_vector(&Vector::of(w("b6", &[1]))).act(Act::Sigmoid);
    let x2s = x2.scale(1.0);
    let li = x2s.top_k(1u64);
    let (v2, i2) = (rs(&x2s.take(&li), &[2, 1, 1]), rs(&li.cast(F), &[2, 1, 1]));
    let (y3, gg) = (v2.concat(&i2).cast(U), j1(&gv, &gi.cast(F)));
    let sl = |c| rs(&gg.slice(1, c, 1u64), &[2, 6]);
    let (av, ai) = (sl(0), sl(1));
    let pad = ai.slice(1, 0u64, 1u64).scale(0.0).shift(129_536.0);
    let y4 = ai.concat(&pad).take(&av.top_k(1u64)).cast(U);
    let y5 = rs(&k0.cast(F).concat(&k1.cast(F)), &[4]).cast(U);
    let (l, r) = (Role::Logits, Role::Tokens);
    m.finish([(l, &y0), (l, &y1), (l, &y2), (r, &y3), (r, &y4), (r, &y5)])
}
fn bf16_g() -> Graph {
    let m = Model::new(vec![Dim::fixed(Vocab, 512)]);
    let ys = [(3, "s1", 1, 64), (5, "s2", 4, 8), (7, "s3", 10, 72)];
    let mut ps = vec![pt(&[2, 8201], F), pt(&[2, 16], F), pt(&[2, 3, 512], F)];
    ys.iter()
        .for_each(|&(_, _, p, r)| ps.extend([pt(&[p, r], F), pt(&[p, 3, 600], F)]));
    let ins = m.entry_many(Forward, &ps);
    let step = |i: usize, nm, p, v, r| {
        let b1 = rs(&ins[i + 1].scale(1.0).slice(1, 1u64, 1u64), &[p, v]);
        b1.add(&ins[i].scale(1.0).matmul(&Linear::of(wt(&m, nm, &[v, r]))))
    };
    let (cur, y0) = (step(1, "w2", 2, 512, 16), ins[0].scale(1.0).top_k(1u64));
    let li = cur.top_k(1u64);
    let sl = |t: &Tensor, c| rs(&t.slice(2, c, 1u64), &[2, 1]);
    let lif = li.cast(F);
    let pm = lif.shift(-511.0).max(0.0).min(1.0);
    let lv = cur.take(&li).add(&pm.scale(-1e30).scale(1e10));
    let pr = rs(&lv, &[2, 1, 1]).concat(&rs(&lif, &[2, 1, 1]));
    let y1 = sl(&pr, 1).take(&sl(&pr, 0).top_k(1u64)).cast(U);
    let [y2, y3, y4] = ys.map(|(i, n, p, r)| step(i, n, p, 600, r).top_k(1u64));
    m.finish([&y0, &y1, &y2, &y3, &y4].map(|y| (Role::Tokens, y)))
}
fn hits(p: &Plan, i: usize) -> Vec<(&'static str, &'static str)> {
    let f = |s: &tessera_lower::Step| match s.kernel.source() {
        Source::Fixed { text, entry, .. } if s.rule == RULE && s.kernel.name() == ALL[i] => {
            Some((text[Backend::Rocm], entry))
        }
        _ => None,
    };
    p.steps.iter().filter_map(f).collect()
}

#[test]
fn rocm_dspark_markov_lowering() {
    let cu = include_str!("../src/dflash_markov.cu");
    let tc = include_str!("../src/dflash_markov_tc.cu");
    assert!(faults().is_empty() && knob_faults().is_empty() && bare_bounds(cu, Backend::Rocm) == 0);
    assert!(bare_bounds(cu, Backend::Cuda) == 0 && bare_bounds(tc, Backend::Rocm) == 0);
    let (gc, gb) = (core_g(), bf16_g());
    let bm = Model::new(vec![]);
    let bp = [[2, 8200], [2, 151_936], [32, 151_936]].map(|s| pt(&s, F));
    let ks = bm.entry(Forward, bp).map(|x| x.scale(1.0).top_k(1u64));
    let gbig = bm.finish(ks.each_ref().map(|k| (Role::Tokens, k)));
    let sp = &["single_max=4096", "peaks_parts=16"];
    let cfg_dev = |mut d: Device, act: &'static dyn Load, ks: &[&str]| {
        ks.iter()
            .for_each(|s| d.knobs.parse(&format!("{RULE}:{s}")).unwrap());
        let pins = Pins::all(act).activations(act).outputs(F3);
        d.pinned(pins).with_compute(Compute::Bf16)
    };
    let plat = |b, a| Device::default().on(Platform::preset(b, a).unwrap());
    let rdev = |a, f, s| cfg_dev(plat("rocm", a), f, s);
    let lo = |g: &Graph, d: &Device| lower(g, 0, &[], d).unwrap();
    let h = |p: &Plan, i| !hits(p, i).is_empty();
    let cnt = |p: &Plan, n| p.steps.iter().filter(|s| s.kernel.name() == n).count();
    for arch in ["gfx1151", "gfx1201", "gfx942"] {
        for act in [BF, F3] {
            let pc = lo(&gc, &rdev(arch, act, &[]));
            let pcs = lo(&gc, &rdev(arch, act, sp));
            assert!(h(&pc, 0) && h(&pc, 2) && h(&pc, 6) && h(&pc, 7) && hits(&pc, 8).len() == 2);
            assert!(h(&pcs, 3) && h(&pcs, 5));
        }
        let d = rdev(arch, BF, &[]);
        let (pb, pbs, pbig) = (lo(&gb, &d), lo(&gb, &rdev(arch, BF, sp)), lo(&gbig, &d));
        assert!(h(&pb, 1) && h(&pb, 5) && cnt(&pb, "strided") <= 2 && h(&pbs, 3) && h(&pbs, 4));
        assert!(hits(&pbig, 1).len() == 2 && h(&pbig, 3) && h(&pbig, 4));
        let st = hits(&pb, 9);
        let sn = hits(&lo(&gb, &rdev(arch, BF, &["step_tc=0"])), 9);
        let n_tc = st.iter().filter(|x| x.1 == "rocm_dspark_step_tc").count();
        assert!(st.len() == 4 && n_tc == if arch == "gfx942" { 0 } else { 2 } && sn.len() == 4);
        let ok64 = arch != "gfx942" || st[0].0.contains("#define TESSERA_LANES 64");
        assert!(sn.iter().all(|x| x.1 == ALL[9]) && ok64);
    }
    let nf = lo(&gb, &rdev("gfx1151", BF, &["step_fuse=0"]));
    let off = |d| lo(&gc, &d).steps.iter().all(|s| s.rule != RULE);
    let (m, c) = (plat("metal", "applegpu_g15s"), plat("cuda", "sm_121"));
    assert!(!h(&nf, 9) && h(&nf, 2) && off(m) && off(c));
    assert!(off(rdev("gfx1151", BF, &["enabled=0"])));

    for cfg in tessera_run_device::testing::runs() {
        if cfg.gpu() != Some(Backend::Rocm) {
            continue;
        }
        let mut rng = Noise(27182);
        let wc = weights_with(&gc, &mut rng, |_| (0.0, 0.3));
        let wb = weights_with(&gb, &mut rng, |_| (0.0, 0.3));
        let mut f = |s: &[usize]| {
            let v = (0..s.iter().product()).map(|_| rng.draw() * 0.3).collect();
            IT::f32(s.into(), v)
        };
        let ih = |s: &[usize], b, pk: &[(usize, f32)]| {
            let n = s.iter().product();
            let mut v = vec![b; n];
            pk.iter().for_each(|&(i, x)| v[i] = x);
            v[n / 2..].fill(f32::NEG_INFINITY);
            IT::f32(s.into(), v)
        };
        let bt = IT::u32(vec![8], vec![3, 7, 9, 1, 99, 2, 4, 5]);
        let pk = &[(5, 3.5), (11, 3.5)];
        let (x2, x1) = (ih(&[2, 4200], -2.0, pk), ih(&[2, 8201], -2.0, pk));
        let gv = ih(&[2, 1, 6], -1.0, &[(1, 3.0), (2, 3.0), (3, 2.0)]);
        let gi = IT::u32(vec![2, 1, 6], (10..22).collect());
        let [t0, t1] = [(5, 12), (9, 44)].map(|(a, c)| IT::u32(vec![2, 1], vec![a, c]));
        let xc = [bt, f(&[6, 32]), f(&[2, 1, 16]), x2, gv, gi, t0, t1];
        let mut xb = vec![x1, f(&[2, 16]), ih(&[2, 3, 512], -3.0, &[(585, 8.0)])];
        for (np, rk) in [(1, 64), (4, 8), (10, 72)] {
            let mut bv = vec![-2.0f32; np * 1800];
            (0..np).for_each(|i| bv[(i * 3 + 1) * 600 + (i * 37 + 19) % 600] = 8.0);
            xb.extend([f(&[np, rk]), IT::f32(vec![np, 3, 600], bv)]);
        }
        let want_c = run(&gc, &wc, 0, &xc).unwrap();
        let want_b = run(&gb, &wb, 0, &xb).unwrap();
        let chk = |g: &Graph, a, ss: &[&[&str]], ws: &[IT], xs: &[IT], tol: f32, want: &[IT]| {
            let vs: Vec<_> = xs.iter().map(IT::view).collect();
            for &s in ss {
                let d = cfg_dev(Device::guess(&cfg), a, s);
                let mut rt = tessera_run::open(lo(g, &d), &cfg).unwrap();
                (0..ws.len()).for_each(|i| rt.load(i as u32, ws[i].view()).unwrap());
                for (o, gt) in rt.run(&vs).unwrap().iter().enumerate() {
                    if let Ok(y) = want[o].floats() {
                        assert!(max_abs_diff(&gt.view().to_f32().unwrap(), y) <= tol);
                    } else {
                        assert_eq!(gt.indices().unwrap(), want[o].indices().unwrap());
                    }
                }
            }
        };
        chk(&gc, BF, &[&[], sp], &wc, &xc, 2e-2, &want_c);
        chk(&gc, F3, &[&[], sp], &wc, &xc, 1e-4, &want_c);
        chk(&gb, BF, &[&[], sp, &["step_tc=0"]], &wb, &xb, 0.0, &want_b);
    }
}
