//! CUDA screened head: picks and logits equal the BF16 head's.
use tessera_cuda_head::SCREEN_KERNEL as SK;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::{Act, DType::F32, Dim, DimName::Rows, Graph, PathSeg::Field, TensorType as TT};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM as BF16, named};
use tessera_lower::{
    Cache, Device, Knobs, Pins, Plan, Platform, Settings, Site, Source, Wants, Weight, lower,
};
use tessera_rules as _;
use tessera_run::{NO_DRAFT, SampleRow as SR, VerifyRow as VR, open};
use tessera_run_device::testing::runs;
use tessera_testkit::Noise;
use tessera_trace::{EntryKind::Forward, Linear, Model, Port, Role, Role::Logits as L};
const RULE: &str = "cuda_screened_head";
type Pw = (usize, Weight);
type H = (u64, bool, Role, u8);
fn gr(v: usize, k: usize, top: u64, pick: bool, role: Role, post: u8) -> Graph {
    let posts: Vec<_> = include_str!("screened_post.txt").lines().collect();
    let m = Model::new(vec![Dim::bounded(Rows, 2048)]);
    let ty = TT::new(vec![Rows.into(), (k as u64).into()], F32);
    let wt = TT::new(vec![(v as u64).into(), (k as u64).into()], F32);
    let [x] = m.entry(Forward, [Port { role, ty }]);
    let x = if post == 11 { x.scale(1.0) } else { x };
    let mut y = x.matmul(&Linear::of(m.weight(&[Field("head".into())], wt)));
    for op in posts[usize::from(post)].split('|') {
        y = match op.strip_prefix('s') {
            Some(s) => y.scale(s.parse().unwrap()),
            None if op == "t" => y.act(Act::Tanh),
            None => y,
        };
    }
    let id = y.top_k(top);
    let id = if top == 1 { id.reshape([Rows]) } else { id };
    match (post >= 10, pick) {
        (true, _) => m.finish([(L, &y), (Role::Tokens, &id)]),
        (_, true) => m.finish([(Role::Tokens, &id)]),
        _ => m.finish([(L, &y)]),
    }
}
fn has(p: &Plan, k: &str, ent: bool) -> bool {
    let e = |s: Source| matches!(s, Source::Fixed { entry, .. } if entry == k);
    p.steps
        .iter()
        .any(|x| [x.kernel.name() == k, e(x.kernel.source())][usize::from(ent)])
}
fn eq(a: &Tensor, b: &Tensor) -> bool {
    a.indices().ok() == b.indices().ok() && a.floats().ok() == b.floats().ok()
}
fn gd(r: &mut Noise, n: usize, t: f32, u: f32) -> Vec<f32> {
    (0..n).map(|_| (r.draw() * t).round() * u).collect()
}
fn pk(w: &[f32], k: usize, bf: bool) -> Pw {
    let f = [named("int4_g32_bf16").unwrap(), BF16][usize::from(bf)];
    (w.len() / k, Weight::Packed(f, f.pack(w)))
}
fn pk2(w: &[f32], k: usize) -> (Pw, Pw) {
    (pk(w, k, false), pk(w, k, true))
}
fn plan(g: &Graph, wt: Wants, rows: u64, d: &Device) -> Plan {
    let mut c = Cache::default();
    c.wanting(g, 0, wt, &[(Rows, rows)], &[], d)
        .unwrap()
        .0
        .clone()
}
struct Env(Settings, [Device; 6]);
impl Env {
    fn open() -> Option<Self> {
        let s = runs().into_iter().find(|s| s.gpu() == Some(Cuda))?;
        let (ok, f) = (picked() == Some(Cuda), named("int4_g32_bf16").unwrap());
        let u = |p| Device::guess(&s).pinned(Pins::all(p));
        let (uf, up) = (u(f), u(BF16));
        let (dev, plain) = (uf.clone().favoring(RULE), up.clone().favoring(RULE));
        let bf = dev.clone().pinned(Pins::all(f).activations(BF16));
        let pb = plain.clone().pinned(Pins::all(BF16).activations(BF16));
        ok.then_some(Self(s, [uf, up, dev, plain, bf, pb]))
    }
    fn run(&self, di: usize, pw: &Pw, x: &[f32], k: usize, h: H) -> (Tensor, bool) {
        let (rows, g) = (x.len() / k, gr(pw.0, k, h.0, h.1, h.2, h.3));
        let wt = [Wants::ALL, Wants::role(&g, 0, Role::Tokens)][usize::from(h.3 >= 10)];
        let pl = plan(&g, wt, rows as u64, &self.1[di]);
        let (sc, mut r) = (has(&pl, SK, false), open(pl, &self.0).unwrap());
        r.load_weight(0, &pw.1).unwrap();
        let xt = Tensor::f32(vec![rows, k], x.to_vec());
        (r.run(&[xt.view()]).unwrap().remove(0), sc)
    }
    fn same(&self, di: usize, w: &(Pw, Pw), x: &[f32], k: usize, h: H, want: Option<bool>) {
        let ((g, sc), (r, _)) = (self.run(di, &w.0, x, k, h), self.run(di + 1, &w.1, x, k, h));
        assert!(want.is_none_or(|e| sc == e) && eq(&g, &r));
    }
    fn ck(&self, pw: &Pw, w: &[f32], x: &[f32], h: H) {
        let (dr, (got, sc)) = (h.2 == Role::Taps, self.run(2, pw, x, 256, h));
        assert_eq!(sc, h.1 || dr);
        let scr = named("int4_g32_screen").unwrap();
        let wt = if dr && sc {
            scr.roundtrip(w)
        } else {
            w.to_vec()
        };
        let t = |v: Vec<f32>| Tensor::f32(vec![v.len() / 256, 256], v);
        let g = gr(8192, 256, 1, h.1, h.2, h.3);
        let out = run(&g, &[t(wt)], 0, &[t(x.to_vec())]).unwrap();
        assert!(eq(&got, &out[0]));
    }
}
#[test]
fn screened_head_lowering() {
    let form = named("int4_g32_bf16").unwrap();
    let plat = |a| Platform::preset("cuda", a).unwrap();
    let rtok = |g: &Graph| Wants::role(g, 0, Role::Tokens);
    let d121 = Device::default().on(plat("sm_121"));
    let sm = d121.pinned(Pins::all(form)).favoring(RULE);
    for pm in 1u8..=10 {
        let p = lower(&gr(8192, 256, 1, true, L, pm), 0, &[(Rows, 1)], &sm).unwrap();
        assert_eq!(has(&p, SK, false), pm <= 5);
    }
    let gb = gr(8192, 256, 1, true, L, 10);
    let bf = Pins::all(form).activations(BF16);
    let tok_sk = |p| has(&plan(&gb, rtok(&gb), 1, &sm.clone().pinned(p)), SK, false);
    assert!(tok_sk(bf.clone()) && !tok_sk(bf.clone().site(Site::Logits, BF16)));
    let (gm, sm_bf) = (gr(8192, 256, 1, true, L, 11), sm.clone().pinned(bf.clone()));
    for item in "16:,32:2,48:4,64:4,96:6,128:8,192:6".split(',') {
        let (r, s) = item.split_once(':').unwrap();
        let p = plan(&gm, rtok(&gm), r.parse().unwrap(), &sm_bf);
        assert!(has(&p, &format!("dh_screen_mma{s}"), true));
    }
    let fb = gr(32_320, 5120, 1, true, L, 11);
    let s120 = "1:dh_screen_s1,2:dh_screen_mma,32:dh_screen_mma2,64:,2048:";
    let s121 = "1:dh_screen_s1,2:dh_screen_s2,3:dh_screen_s4,4:dh_screen_mma,6:dh_screen_mma,24:dh_screen_mma2,32:dh_screen_mma2,64:dh_screen_mma4,96:dh_screen_mma6,128:,2048:";
    for (arch, spec) in [("sm_120", s120), ("sm_121", s121)] {
        let sm_un = Device::default().on(plat(arch)).pinned(bf.clone());
        for item in spec.split(',') {
            let (rs, ent) = item.split_once(':').unwrap();
            let pl = plan(&fb, rtok(&fb), rs.parse().unwrap(), &sm_un);
            assert_eq!(has(&pl, SK, false), !ent.is_empty(), "{arch} r={rs}");
            assert!(ent.is_empty() || has(&pl, ent, true), "{arch} r={rs} {ent}");
        }
    }
    let (mut kn, mut sm_w4) = (Knobs::default(), sm_bf);
    kn.parse("dualhead:warps=4").unwrap();
    sm_w4.set_knobs(&kn);
    for r in [1u64, 2, 3, 4] {
        let pt = plan(&fb, rtok(&fb), r, &sm_w4);
        let pa = plan(&fb, Wants::role(&fb, 0, L).screened(), r, &sm_w4);
        assert!(has(&pt, SK, false) && has(&pt, "dh_screen", true));
        assert!(has(&pa, "cuda_dh_screen_ab", false) && has(&pa, "dh_screen_ab", true));
    }
}
#[test]
fn screened_head_cuda_interp() {
    let Some(e) = Env::open() else { return };
    let (ex, dr, mut rng) = ((1, true, L, 0), (1, false, Role::Taps, 0), Noise(77));
    for case in 0..3 {
        let mut w = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
        for i in 1..=case * 1024 {
            w.copy_within(0..256, i * 256);
            w[i * 256 + i % 256] += f32::from(u8::from(i % 3 != 0)) / 256.0;
        }
        let pw = pk(&w, 256, false);
        for rows in [1, 3, 32] {
            let mut x = gd(&mut rng, rows * 256, 8., 1. / 16.);
            x[128] = 64.0;
            let _ = [L, Role::Taps].map(|r| [true, false].map(|p| e.ck(&pw, &w, &x, (1, p, r, 0))));
        }
    }
    let cg = gr(248_320, 2048, 1, true, L, 0);
    let cut = |r| has(&lower(&cg, 0, &[(Rows, r)], &e.1[0]).unwrap(), SK, false);
    assert!(cut(1) && !cut(32));
    let wu = pk2(&gd(&mut rng, 16_384 * 2048, 127., 1. / 256.), 2048);
    for (r, t) in [(6, 1), (7, 1), (6, 4)] {
        let x = gd(&mut rng, r * 2048, 8., 1. / 16.);
        e.same(0, &wu, &x, 2048, (t, true, L, 0), None);
    }
    let wd = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    let xd = gd(&mut rng, 40 * 256, 8., 1. / 16.);
    e.ck(&pk(&wd, 256, false), &wd, &xd, dr);
    let mk = |k: &str, s: &str| {
        let mut v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap()).collect();
        v.resize([256, 32][usize::from(k == "b")], 0.0);
        v.repeat([1, 8][usize::from(k == "b")])
    };
    let pwz = pk(&vec![0.; 8192 * 256], 256, false);
    let (go, sc) = e.run(2, &pwz, &mk("r", "3e38,3e38"), 256, dr);
    assert!(sc && go.floats().unwrap() == [0.; 8192]);
    let (mut wn, mut xn) = (vec![0.; 2048], vec![0.; 1024]);
    let _ = [(0, 1.), (8, -1.), (256, 2.9802322e-8)].map(|(i, v)| (wn[1024 + i], xn[i]) = (1., v));
    e.same(2, &pk2(&wn, 1024), &xn, 1024, ex, Some(false));
    for line in include_str!("screened_edges.txt").lines() {
        let f: Vec<_> = line.split('|').collect();
        let mut pw = [mk(f[1], f[2]), mk(f[1], f[3])].concat();
        pw.resize(8192 * 256, 0.0);
        let x = mk(f[1], f[4]);
        match f[0] {
            "c" => e.ck(&pk(&pw, 256, false), &pw, &x, ex),
            "b" => {
                let (o, _) = e.run(4, &pk(&pw, 256, false), &x, 256, ex);
                assert_eq!(o.indices().unwrap(), [0]);
            }
            _ => {
                let p2 = pk2(&pw, 256);
                let _ = [1, 3].map(|r| e.same(2, &p2, &x.repeat(r), 256, ex, Some(true)));
            }
        }
    }
}
fn run_wide(e: &Env, rs: &[usize], ps: &[usize], bads: &[usize]) -> (Pw, Pw) {
    let (ex, mut rng) = ((1, true, L, 0), Noise(177));
    let mut ws = gd(&mut rng, 8192 * 256, 127., 1. / 256.);
    let _ = [7usize, 19].map(|r| ws.copy_within(0..256, r * 256));
    let pws = pk2(&ws, 256);
    for &r in rs {
        let xr = gd(&mut rng, r * 256, 8., 1. / 16.);
        e.same(2, &pws, &xr, 256, ex, Some(true));
        e.same(4, &pws, &xr, 256, (1, true, L, 11), Some(true));
    }
    let pwn = pk2(&gd(&mut rng, 4103 * 256, 127., 1. / 256.), 256);
    for &r in ps {
        let xr = gd(&mut rng, r * 256, 8., 1. / 16.);
        e.same(4, &pwn, &xr, 256, (1, true, L, 11), Some(true));
        e.same(4, &pwn, &xr, 256, (1, true, L, 10), Some(true));
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        for &r in bads {
            let mut xb = gd(&mut rng, r * 256, 4., 1. / 16.);
            (xb[261], xb[(r - 1) * 256 + 5]) = (bad, bad);
            e.same(4, &pws, &xb, 256, (1, true, L, 11), Some(true));
        }
    }
    pws
}
#[test]
fn screened_head_cuda_wide() {
    let Some(e) = Env::open() else { return };
    let pws = run_wide(&e, &[1, 2, 3, 4, 8, 16, 32], &[8, 12, 16, 20, 32], &[8, 24]);
    let mut rng = Noise(277);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        let mut xb = gd(&mut rng, 3 * 256, 4., 1. / 16.);
        xb[261] = bad;
        let _ = [0u8, 3].map(|pm| e.same(2, &pws, &xb, 256, (1, true, L, pm), Some(true)));
    }
    let xp = gd(&mut rng, 3 * 256, 8., 1. / 16.);
    for pm in [1u8, 2, 3, 10] {
        let h = (1, true, L, pm);
        e.same(2, &pws, &xp, 256, h, Some(true));
        e.same(4, &pws, &xp, 256, h, Some(pm == 10));
    }
    let (mut wsat, xsat) = (vec![0.; 8192 * 256], [vec![1.; 16], vec![0.; 240]].concat());
    let _ = [(7, 100.), (19, 150.), (500, 200.)].map(|(r, v)| wsat[r * 256..r * 256 + 16].fill(v));
    let (sd, scr) = (pk(&wsat, 256, false), named("int4_g32_screen").unwrap());
    for (role, rw) in [(L, wsat.clone()), (Role::Taps, scr.roundtrip(&wsat))] {
        let (h, sp) = ((1, true, role, 3), pk(&rw, 256, true));
        let ((g, sc), (q, _)) = (e.run(2, &sd, &xsat, 256, h), e.run(3, &sp, &xsat, 256, h));
        assert!(sc && g.indices().unwrap() == [7] && eq(&g, &q));
    }
}
#[test]
fn screened_head_cuda_large() {
    let Some(e) = Env::open() else { return };
    run_wide(&e, &[48, 64, 96, 128], &[48, 64, 96, 128], &[64]);
}
#[test]
fn screened_head_cuda_sampled() {
    let Some(e) = Env::open() else { return };
    let (v, k, mut rng) = (8448usize, 256usize, Noise(377));
    let (g, g_bf) = (gr(v, k, 1, false, L, 0), gr(v, k, 1, false, L, 11));
    let pair_on = |gr: &Graph, di: usize, w: &(Pw, Pw), x: &[f32], ent: &str| {
        let (a, b) = (Wants::role(gr, 0, L), (x.len() / k) as u64);
        let (ps, pp) = (
            plan(gr, a.screened(), b, &e.1[di]),
            plan(gr, a, b, &e.1[di + 1]),
        );
        assert!(has(&ps, "cuda_dh_screen_ab", false) && has(&ps, ent, true));
        let xt = Tensor::f32(vec![x.len() / k, k], x.to_vec());
        [(ps, &w.0.1), (pp, &w.1.1)].map(|(pl, pw)| {
            let mut r = open(pl, &e.0).unwrap();
            r.load_weight(0, pw).unwrap();
            let (n, slot) = (r.plan().steps.len(), r.plan().outputs[0].slot);
            r.feed(&[xt.view()]).unwrap();
            r.submit(0..n).unwrap();
            (r, slot)
        })
    };
    for (seed, tag, mode) in [(31, "s", 0), (53, "v", 1), (89, "u", 2), (101, "e", 3)] {
        let (sp, vr): (Vec<_>, Vec<_>) = include_str!("screened_sample.txt")
            .lines()
            .filter_map(|l| {
                let f: Vec<_> = l.split('|').collect();
                let q = |i: usize| f[i].parse().unwrap();
                let sr = SR::new(q(1), q(2), q(3), q(4), f[5].parse().unwrap());
                let vr = VR::new(sr, f[6].parse().unwrap_or(NO_DRAFT), f[7].parse().unwrap());
                (f[0] == tag).then_some((sr, vr))
            })
            .unzip();
        let (mut r, top) = (Noise(seed), if mode == 3 { 4. } else { 8. });
        let mut w = gd(&mut r, v * k, 127., 1. / 256.);
        let mut x = gd(&mut r, sp.len() * k, top, 1. / 16.);
        if mode == 2 {
            (0..1025).for_each(|i| (w[i * k] = 1., w[i * k + 1..(i + 1) * k].fill(0.)).0);
            x[3 * k..4 * k].fill(0.);
            x[3 * k] = 2f32.powi(30);
        } else if mode == 3 {
            (1..512).for_each(|i| w.copy_within(0..k, i * k));
            (x[k + 3], x[2 * k + 7], x[3 * k + 11]) = (f32::NAN, f32::INFINITY, f32::MAX);
            w[..2 * k].fill(0.);
            x[4 * k..5 * k].fill(0.);
            (w[0], w[k], x[4 * k]) = (0.5, 2.0, f32::MAX);
        }
        let ent = ["dh_screen_ab", "dh_screen_ab_s4"][usize::from(sp.len() <= 4)];
        let [mut p0, mut p1] = pair_on(&g, 2, &pk2(&w, k), &x, ent);
        if mode % 2 == 0 {
            assert!(
                p0.0.sample_rows(p0.1, v, &sp).unwrap() == p1.0.sample_rows(p1.1, v, &sp).unwrap()
            );
        }
        if mode > 0 {
            assert!(
                p0.0.verify_rows(p0.1, v, &vr).unwrap() == p1.0.verify_rows(p1.1, v, &vr).unwrap()
            );
        }
        if mode == 3 {
            let oob = [VR::new(sp[0], 0, vr.len() as u32)];
            assert!(p0.0.verify_rows(p0.1, v, &oob).is_err());
        }
    }
    let pw = pk2(&gd(&mut rng, v * k, 127., 1. / 256.), k);
    let mk_s = |i| SR::new(if i % 3 == 0 { 0. } else { 0.7 }, 0.9, 0.05, 0.37, 16);
    let cs = "0:1:_s1,0:2:_s2,0:48:,0:64:,1:8:_mma,1:24:_mma2,1:48:_mma4,1:64:_mma4,1:96:_mma6,1:128:_mma8";
    for item in cs.split(',') {
        let p: Vec<_> = item.split(':').collect();
        let (bf, rows): (usize, usize) = (p[0].parse().unwrap(), p[1].parse().unwrap());
        let mut x = gd(&mut rng, rows * k, 8., 1. / 16.);
        let _ = (rows == 64).then(|| x[63 * k + 5] = f32::NAN);
        let sp: Vec<_> = (0..rows as u32).map(mk_s).collect();
        let v_of = |i| VR::new(sp[i], [3, NO_DRAFT][i & 1], (rows - 1 - i) as u32);
        let vr: Vec<_> = (0..rows).map(v_of).collect();
        let ent = format!("dh_screen_ab{}", p[2]);
        let [mut r0, mut r1] = pair_on([&g, &g_bf][bf], [2, 4][bf], &pw, &x, &ent);
        assert!(r0.0.sample_rows(r0.1, v, &sp).unwrap() == r1.0.sample_rows(r1.1, v, &sp).unwrap());
        assert!(r0.0.verify_rows(r0.1, v, &vr).unwrap() == r1.0.verify_rows(r1.1, v, &vr).unwrap());
    }
}
#[test]
fn tp4_screen_weight_parity() {
    use tessera_lower::{Home, Selected, Share, Value, assign, schedule};
    use tessera_mem::{form::Form, screen::Int4Bf16};
    let (v, k, rks, per) = (1024, 256, 4, 256);
    let (f, scr) = (
        named("int4_g32_bf16").unwrap(),
        named("int4_g32_screen").unwrap(),
    );
    let pk = Int4Bf16.pack(&gd(&mut Noise(1), v * k, 63., 1. / 256.));
    let ps: Vec<_> = (0..rks)
        .map(|r| {
            let share = Some(Share {
                axis: 0,
                first: r * per,
                count: per,
                whole: v,
                inner: k,
                outer_axis: None,
            });
            let val = |p, form| Value {
                len: per * k,
                home: Home::Part(0, p),
                zone: 0,
                form,
                share,
                dims: 2,
                shape: [per as u32, k as u32, 0, 0],
                bytes: None,
            };
            let sel = Selected {
                values: vec![val(0, BF16), val(1, scr)],
                ..Default::default()
            };
            let mut p = assign(&sel, &schedule(&sel));
            (p.rank, p.ranks) = (r as u32, rks as u32);
            p
        })
        .collect();
    let lb = || tessera_run_rank::Loopback::open(&ps, &Default::default()).unwrap();
    let (mut la, mut lb) = (lb(), lb());
    la.load_weight(0, &Weight::Packed(f, pk.clone())).unwrap();
    for (r, plan) in ps.iter().enumerate() {
        let sl = Int4Bf16.share(&pk, [1, v, k], [r * per, per]).unwrap();
        lb.rank_mut(r)
            .load_weight(0, &Weight::Packed(f, sl))
            .unwrap();
        assert!(
            plan.weights
                .iter()
                .all(|p| la.rank(r).read(p.slot).unwrap() == lb.rank(r).read(p.slot).unwrap())
        );
    }
}
