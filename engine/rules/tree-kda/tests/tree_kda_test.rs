//! Tree KDA and conv parity, commit rollback, and CUDA tests.
use tessera_graph::DimName::{HeadDim as D, Heads as H, Hidden as V, KvHeads as K, Rows as R};
use tessera_graph::{DType, DType::*, Dim, DimName, EntryKind::Step, Graph, Math, Numerics, Order};
use tessera_graph::{DimName::Seqs as S, Port, Role::*, TensorType};
use tessera_interp::{Store, Tensor, run_kept};
use tessera_lower::form::{BF16_FORM, F32_FORM};
use tessera_lower::{Backend::Cuda, COMMIT, Compute, Device, Knobs, PEEK, Pick, Pins, Scoped};
use tessera_lower::{Launch, Settings, Step as PlanStep, knob_faults, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_trace::Model;
use tessera_tree_kda::RULES;
const ROOT: u32 = u32::MAX;
const PA: [u32; 16] = [ROOT, 0, 1, 2, 0, 4, 4, 6, 0, 8, 9, 8, 11, 12, 11, 14];
const CPA: [u32; 16] = [ROOT, 0, 1, 2, 3, 4, 5, 5, 0, 1, 2, 3, 4, 5, 13, 14];
const DP: [u32; 16] = [0, 1, 2, 3, 1, 2, 2, 3, 1, 2, 3, 2, 3, 4, 3, 4];
const ACC: [usize; 5] = [0, 8, 11, 12, 13];
type Ts<'a> = &'a [Tensor];
fn u(v: Vec<u32>) -> Tensor {
    Tensor::u32(vec![v.len()], v)
}
fn pt<const N: usize>(d: [DimName; N], t: DType) -> Port {
    let ty = TensorType::new(d, t);
    Port { role: Tokens, ty }
}
fn dims(xs: &[(DimName, u64)]) -> Vec<Dim> {
    let it = xs.iter().map(|&(n, v)| Dim::fixed(n, v));
    std::iter::once(Dim::bounded(R, 64)).chain(it).collect()
}
fn kda_g(h: u64, dk: u64, dv: u64, hh: u32) -> Graph {
    let mh = DimName::named("Hh");
    let ds = [(S, 1), (H, h), (K, h), (D, dk), (V, dv), (mh, hh as u64)];
    let (m, qk, i) = (Model::new(dims(&ds)), pt([R, K, D], F32), pt([R], U32));
    let (k, v, dc, r) = if hh == 1 {
        let (a, b, c) = (pt([R, H, V], F32), pt([R, H, D], F32), pt([R, H], F32));
        (qk.clone(), a, b, c)
    } else {
        let (a, b) = (pt([R, K, mh, D], F32), pt([R, H, mh, V], F32));
        (a, b, pt([R, H], F32), pt([R, H, mh], F32))
    };
    let [q, k, v, dc, r, sl, po, pa] = m.entry(Step, [qk, k, v, dc, r, i.clone(), i.clone(), i]);
    let st = m.kept(TensorType::new([S, H, D, V], F32));
    let sc = 1.0 / (dk as f32).sqrt();
    let o = m.delta_tree_hh(sc, hh, &st, [&q, &k, &v], [&dc, &r], [&sl, &po, &pa]);
    m.finish([(Logits, &o)])
}
fn conv_g(seqs: u64, w: u64, dt: DType) -> Graph {
    let (hi, tp) = (DimName::named("Hist"), DimName::named("Taps"));
    let m = Model::new(dims(&[(S, seqs), (V, w), (tp, 4), (hi, 3)]));
    let i = pt([R], U32);
    let [x, sl, po, pa] = m.entry(Step, [pt([R, V], dt), i.clone(), i.clone(), i]);
    let wt = m.weight(&[], TensorType::new([V, tp], dt));
    let st = m.kept(TensorType::new([S, hi, V], F32));
    m.finish([(Logits, &x.conv_tree_rows_raw(&wt, 1, &st, [&sl, &po, &pa]))])
}
fn det(n: usize, mut s: u64) -> Vec<f32> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.5
        })
        .collect()
}
fn kins_w(m: usize, h: usize, d: usize, pos: Vec<u32>, pa: Vec<u32>, s: u64) -> [Tensor; 8] {
    let mut dec = det(m * h * d, s + 3);
    dec.iter_mut().for_each(|x| *x = -x.abs() - 0.05);
    let mut r = det(m * h, s + 4);
    r.iter_mut().for_each(|x| *x = (*x + 0.5).clamp(0.05, 0.95));
    let a = |k| Tensor::f32(vec![m, h, d], det(m * h * d, s + k));
    let (b, c) = (Tensor::f32(vec![m, h, d], dec), Tensor::f32(vec![m, h], r));
    [a(0), a(1), a(2), b, c, u(vec![0; m]), u(pos), u(pa)]
}
fn cins(d: Vec<f32>, pos: Vec<u32>, pa: Vec<u32>) -> [Tensor; 4] {
    let m = pos.len();
    [Tensor::f32(vec![m, 32], d), u(vec![0; m]), u(pos), u(pa)]
}
fn rk(g: &Graph, ws: &[Tensor], st: &mut Store, xs: &[Tensor]) -> Tensor {
    run_kept(g, ws, st, 0, xs).unwrap().pop().unwrap()
}
fn rp(s: &Settings, d: &Device, g: &Graph, n: &str, w: Ts<'_>, ab: [Ts<'_>; 2]) -> [Tensor; 2] {
    let si = if w.is_empty() { 5 } else { 1 };
    let m = ab[0][si].len();
    let p = lower(g, 0, &[(S, 1), (R, m as u64), (PEEK, 1)], d).unwrap();
    assert_eq!(p.steps[0].kernel.name(), n);
    let mut r = open(p, s).unwrap();
    if let Some(t) = w.first() {
        r.load(0, t.view()).unwrap();
    }
    let go = |r: &mut dyn tessera_run::Run, xs: &[Tensor]| {
        let vs: Vec<_> = xs.iter().map(Tensor::view).collect();
        r.feed(&vs).unwrap();
        r.submit(r.plan().forward()).unwrap();
        r.read(r.plan().outputs[0].slot).unwrap()
    };
    let o1 = go(&mut *r, ab[0]);
    let f = |i| if ACC.contains(&i) { 0 } else { ROOT };
    let mv = u((0..m).map(f).collect());
    r.write(r.plan().inputs[si], mv.view()).unwrap();
    r.bind(COMMIT, 1024);
    r.submit(r.plan().commit()).unwrap();
    [o1, go(&mut *r, ab[1])]
}
#[test]
fn tree_kda_and_conv() {
    use Compute::{Bf16 as Bf, Exact as Ex};
    use Order::{Fixed as Fx, PerConfig as Pc};
    assert!(RULES.len() == 6 && knob_faults().is_empty());
    let (ck, cc) = ("cuda_tree_kda_rows", "cuda_tree_conv_rows");
    let (gk, gc) = (kda_g(4, 16, 16, 1), conv_g(1, 32, F32));
    let kins = |m, pos, pa, s| kins_w(m, 4, 16, pos, pa, s);
    let rk0 = |g: &Graph, ws: &[Tensor], xs: &[Tensor]| rk(g, ws, &mut Store::default(), xs);
    let ki = kins(16, DP.to_vec(), PA.to_vec(), 100);
    let mut knx = kins(16, vec![5; 16], vec![ROOT; 16], 200);
    let ns: Vec<u32> = (0..16).map(|i| if i == 0 { 0 } else { ROOT }).collect();
    let ws = [Tensor::f32(vec![32, 4], det(128, 300))];
    let (x, nx) = (det(512, 301), det(512, 302));
    let ci = cins(x.clone(), DP.to_vec(), PA.to_vec());
    let mut cnx = cins(nx, vec![5; 16], vec![ROOT; 16]);
    (knx[5], cnx[1]) = (u(ns.clone()), u(ns));
    let (kr, cr) = (rk0(&gk, &[], &ki), rk0(&gc, &ws, &ci));
    let (mut ks4, mut cs4) = (Store::default(), Store::default());
    let pa1: &[&[usize]] = &[&[0, 1, 2, 3], &[0, 4, 5], &[0, 4, 6, 7]];
    let pa2: &[&[usize]] = &[&[0, 8, 9, 10], &ACC, &[0, 8, 11, 14, 15]];
    let (kf, cf) = (kr.floats().unwrap(), cr.floats().unwrap());
    for (pi, path) in pa1.iter().chain(pa2).enumerate() {
        let (mut ks, mut cs) = (Store::default(), Store::default());
        for (t, &n) in path.iter().enumerate() {
            let sl = |i: usize, w: usize| ki[i].floats().unwrap()[n * w..(n + 1) * w].to_vec();
            let a = |i| Tensor::f32(vec![1, 4, 16], sl(i, 64));
            let (r4, u1) = (Tensor::f32(vec![1, 4], sl(4, 4)), |v| u(vec![v]));
            let krw = [a(0), a(1), a(2), a(3), r4, u1(0), u1(t as u32), u1(ROOT)];
            let crw = cins(x[n * 32..(n + 1) * 32].to_vec(), vec![t as u32], vec![ROOT]);
            let (ko, co) = (rk(&gk, &[], &mut ks, &krw), rk(&gc, &ws, &mut cs, &crw));
            assert_eq!(ko.floats().unwrap(), &kf[n * 64..(n + 1) * 64]);
            assert_eq!(co.floats().unwrap(), &cf[n * 32..(n + 1) * 32]);
        }
        if pi == 4 {
            (ks4, cs4) = (ks, cs);
        }
    }
    let (kr2, cr2) = (rk(&gk, &[], &mut ks4, &knx), rk(&gc, &ws, &mut cs4, &cnx));
    let oqt = |a: &Tensor, b: &Tensor, n: usize, t: f32| {
        let (fa, fb) = (a.floats().unwrap(), b.floats().unwrap());
        fa[..n].iter().zip(&fb[..n]).all(|(x, y)| (x - y).abs() < t)
    };
    let ok = |a: &Tensor, b: &Tensor, n: usize| oqt(a, b, n, 1e-5);
    let (uk, uc) = ("cpu_tree_kda_rows", "cpu_tree_conv_rows");
    let (tk, tc) = ("tree_kda_rows", "tree_conv_rows");
    let mut bks = vec![(Settings::default(), uk, uc)];
    bks[0].0.backend = Pick::Cpu;
    for s in runs() {
        if let Pick::Gpu(b) = s.backend {
            bks.push(if b == Cuda { (s, ck, cc) } else { (s, tk, tc) });
        }
    }
    let comb = kins(16, vec![1; 16], CPA.to_vec(), 500);
    let mut orph = kins(16, vec![1; 16], PA.to_vec(), 600);
    orph[5] = u([ROOT, 0].into_iter().cycle().take(16).collect());
    let (cb_r, or_r) = (rk0(&gk, &[], &comb), rk0(&gk, &[], &orph));
    assert!(or_r.floats().unwrap().iter().all(|&v| v == 0.0));
    let w1s = [Tensor::f32(vec![1, 4], vec![1.0; 4])];
    let xc = Tensor::f32(vec![4, 1], vec![67108864.0, -67108864.0, 1.0, 1.0]);
    let [z4, p4, a4] = [vec![0; 4], vec![0, 1, 2, 3], vec![ROOT, 0, 1, 2]].map(u);
    let (c4f, gc1) = ([xc, z4, p4, a4], conv_g(1, 1, F32));
    let d4 = |i: u32| if i.is_multiple_of(4) { i - 4 } else { i - 1 };
    let pa40: Vec<_> = (0..40).map(|i| if i == 0 { ROOT } else { d4(i) }).collect();
    let dp40: Vec<u32> = (0..40).map(|i| (i / 4) + (i % 4)).collect();
    let ki40 = kins(40, dp40.clone(), pa40.clone(), 900);
    let ci40 = cins(det(1280, 901), dp40, pa40);
    let (kr40, cr40) = (rk0(&gk, &[], &ki40), rk0(&gc, &ws, &ci40));
    for (s, kn, cn) in &bks {
        let d = Device::guess(s);
        let [ko1, ko2] = rp(s, &d, &gk, kn, &[], [&ki, &knx]);
        let [co1, co2] = rp(s, &d, &gc, cn, &ws, [&ci, &cnx]);
        let [co40, _] = rp(s, &d, &gc, cn, &ws, [&ci40, &ci40]);
        let [c4o, _] = rp(s, &d, &gc1, cn, &w1s, [&c4f, &c4f]);
        assert!(ok(&ko1, &kr, 1024) && ok(&ko2, &kr2, 64) && ok(&co1, &cr, 512));
        assert!(ok(&co2, &cr2, 32) && ok(&co40, &cr40, 1280) && c4o.floats().unwrap()[3] == 1.0);
        assert!(ok(&rp(s, &d, &gk, kn, &[], [&comb, &knx])[0], &cb_r, 1024));
        assert!(ok(&rp(s, &d, &gk, kn, &[], [&orph, &knx])[0], &or_r, 1024));
        assert!(ok(&rp(s, &d, &gk, kn, &[], [&ki40, &ki40])[0], &kr40, 2560));
    }
    let mut cuda = bks[0].0.clone();
    cuda.backend = Pick::Gpu(Cuda);
    let (cbase, ccpu) = (Device::guess(&cuda), Device::guess(&bks[0].0));
    let pins = Pins::all(F32_FORM).activations(BF16_FORM);
    let pins = pins.outputs(BF16_FORM);
    let cdev = cbase.clone().pinned(pins.clone()).with_compute(Bf);
    let (sz, sz2) = ([(S, 1), (R, 16), (PEEK, 1)], [(S, 65_536), (R, 1)]);
    for (g, d, dev, want) in [
        (kda_g(96, 128, 128, 1), &sz[..], &cdev, ck),
        (kda_g(2, 8, 4, 3), &sz[..], &cdev, tk),
        (kda_g(2, 8, 4, 3), &sz[..], &ccpu, uk),
        (conv_g(1, 12288, F32), &sz[..], &cdev, cc),
        (kda_g(4, 32, 129, 1), &sz[..], &cdev, ck),
        (conv_g(65_536, 1, F32), &sz2[..], &cdev, cc),
    ] {
        assert_eq!(lower(&g, 0, d, dev).unwrap().steps[0].kernel.name(), want);
    }
    let bad = |k| Knobs::default().parse(k).is_err();
    assert!(bad("cuda_tree_kda:fast_math=2") && bad("cuda_tree_conv:fast_math=2"));
    let approx = |g: &Graph, o| {
        let mut g = g.clone();
        let mut n = Numerics::default();
        (n.math, n.order) = (Math::Approx, o);
        g.nodes.last_mut().unwrap().numerics = Some(n);
        g
    };
    let chk = |g: &Graph, dev: &Device, nm: &str, fm: bool, o: Order| {
        let p = lower(g, 0, &sz, dev).unwrap();
        let (st, cm) = (&p.steps[0], &p.steps[p.commit().start]);
        let (tw, f) = (st.kernel.commit().unwrap(), u32::from(fm) << 1);
        let fl = |ls: Vec<Launch>| ls[0].args.last().unwrap().u32().unwrap();
        let info = |s: &PlanStep| (s.kernel.name(), s.kernel.order(), fl(s.launches()) & 3);
        assert_eq!((info(st), info(cm)), ((nm, o, f), (nm, o, 1 | f)));
        assert!((tw.order(), fl(tw.launches(cm)), p.order()) == (o, fl(cm.launches()), o));
    };
    let flg = ["cuda_tree_kda:fast_math=0", "cuda_tree_conv:fast_math=1"];
    for (g_k, g_c, c, sc, kfm, cfm) in [
        (&gk, &gc, Bf, None, true, true),
        (&gk, &gc, Ex, None, false, false),
        (&approx(&gk, Pc), &approx(&gc, Pc), Ex, None, true, true),
        (&approx(&gk, Fx), &approx(&gc, Fx), Ex, None, false, true),
        (&gk, &gc, Bf, Some(Ex), false, false),
        (&gk, &gc, Ex, Some(Bf), true, true),
    ] {
        for alt in [false, true] {
            let mut r = cbase.clone().with_compute(c).recipe();
            let n = usize::from(alt) * 2;
            flg[..n].iter().for_each(|k| r.shape.parse(k).unwrap());
            let mut x = Scoped::default();
            (x.at, x.compute) = ("tail".into(), sc);
            r.scoped.extend(sc.map(|_| x));
            let (dev, kf, cf) = (cbase.clone().with(&r), kfm && !alt, cfm && alt);
            chk(g_k, &dev, ck, kf, if kf { Pc } else { Fx });
            chk(g_c, &dev, cc, cf, Fx);
        }
    }
    chk(&gk, &cdev, ck, true, Pc);
    chk(&gc, &cdev, cc, false, Fx);
    if let Some(s) = runs().into_iter().find(|s| s.backend == Pick::Gpu(Cuda)) {
        let (gw, f) = (kda_g(2, 128, 128, 1), Device::guess(&s).with_compute(Bf));
        let (g, b) = (Device::guess(&s), f.clone().pinned(pins));
        let cf = [(&g, 1, 1e-5), (&f, 1, 1e-5), (&b, 0, 2e-4), (&b, 1, 2e-4)];
        for (pa, seed) in [(PA.to_vec(), 700), (CPA.to_vec(), 800)] {
            let ins = kins_w(16, 2, 128, DP.to_vec(), pa, seed);
            let (rf, mut fm0) = (rk0(&gw, &[], &ins), None);
            let vs: Vec<_> = ins.iter().map(Tensor::view).collect();
            for (vt, sw) in [(32, 2), (16, 3), (8, 5)] {
                for (i, (base, fm, tol)) in cf.into_iter().enumerate() {
                    let mut d = base.clone();
                    for (k, v) in [("v_tile", vt), ("cow_slots", sw), ("fast_math", fm)] {
                        d.knobs.parse(&format!("cuda_tree_kda:{k}={v}")).unwrap();
                    }
                    let p = lower(&gw, 0, &sz[..2], &d).unwrap();
                    let (ord, out) = (p.order(), open(p, &s).unwrap().run(&vs).unwrap());
                    let (raw, ok_fm) = (out[0].bytes(), ord == Pc && out[0].dtype() == F32);
                    assert!(oqt(&out[0], &rf, 4096, tol));
                    assert!(i != 1 || (ok_fm && fm0.get_or_insert(raw.to_vec()) == raw));
                }
            }
        }
        let cvs: Vec<_> = ci.iter().map(Tensor::view).collect();
        for k in ["cuda_tree_conv:fast_math=0", "cuda_tree_conv:fast_math=1"] {
            let mut d = b.clone();
            d.knobs.parse(k).unwrap();
            let mut r = open(lower(&gc, 0, &sz[..2], &d).unwrap(), &s).unwrap();
            r.load(0, ws[0].view()).unwrap();
            assert!(oqt(&r.run(&cvs).unwrap()[0], &cr, 512, 1e-3));
        }
        let [ko1, ko2] = rp(&s, &b, &gk, ck, &[], [&ki, &knx]);
        let [co1, co2] = rp(&s, &b, &gc, cc, &ws, [&ci, &cnx]);
        assert!(oqt(&ko1, &kr, 1024, 2e-4) && oqt(&ko2, &kr2, 64, 2e-4));
        assert!(oqt(&co1, &cr, 512, 1e-3) && oqt(&co2, &cr2, 32, 1e-3));
    }
}
