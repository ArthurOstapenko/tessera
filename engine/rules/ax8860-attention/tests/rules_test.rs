//! Runs the rules on the simulated chip.
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_graph::{DimName::*, *};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{Backend::Ax8860, Device, PEEK, Pins, Source::Fixed as F, kept, lower};
use tessera_testkit::{graphs::*, group_index::u32t, max_abs_diff as diff};
use tessera_trace::{EntryKind::*, Model, Norm, Role::Logits, Weights};

fn steps(mut p: Parity, first: Vec<[u32; 2]>, st: [u32; 3], at: [usize; 2], r: &[&str]) {
    let row = |i: usize| [i as u32 % 3, st[i % 3] + i as u32 / 3];
    for ids in std::iter::once(first).chain([0..9, 9..10].map(|rs| rs.map(row).collect())) {
        let sz = [(Rows, ids.len() as u64), (Context, at[1] as u64)];
        let (mut x, col) = (p.inputs(&sz), |i| u32t(ids.iter().map(|d| d[i]).collect()));
        (x[at[0] - 1], x[at[0]]) = (col(0), col(1));
        assert!(p.step(&sz, &x, r) < 0.005);
    }
}

#[test]
fn attends_whole_sequences() {
    let ds = [(Heads, 4), (KvHeads, 2), (HeadDim, 64)].map(|(n, v)| Dim::fixed(n, v));
    let bs = [(Seqs, 2), (Rows, 64), (Context, 256)].map(|(n, v)| Dim::bounded(n, v));
    let r = "ax8860_forward_attention";
    for mask in [Mask::Causal, Mask::Bidirectional] {
        let m = Model::new([&bs[..], &ds].concat());
        let kv = floats([Seqs, Context, KvHeads, HeadDim]);
        let pts = [floats([Seqs, Rows, Heads, HeadDim]), kv.clone(), kv];
        let [q, k, v] = m.entry(Forward, pts);
        let g = m.finish([(Logits, &m.attend(mask, 0.125, [&q, &k, &v], None))]);
        let mut p = Parity::new(&g, Pins::default());
        for (rows, keys, cap) in [(40, 40, false), (9, 200, false), (9, 200, true)] {
            let _ = cap.then(|| p.device.knobs.parse(&format!("{r}:max_rows=5")).unwrap());
            let sz = [(Seqs, 2), (Rows, rows), (Context, keys)];
            let x = p.inputs(&sz);
            assert!(p.step(&sz, &x, &[r]) < 0.005);
        }
    }
}

#[test]
fn attends_kept_rows() {
    let ds = [(Heads, 5), (HeadDim, 80)].map(|(n, v)| Dim::fixed(n, v));
    let m = Model::new([&[Dim::bounded(Rows, 64)][..], &ds].concat());
    let norm = Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]);
    let pts = [floats([Rows, Heads, HeadDim]), ids([Rows]), ids([Rows])];
    let [x, _, at] = m.entry(Step, pts);
    let y = x.rms_norm(&norm, 1e-6).rope(&at, 1e6, Pairs::Halves);
    let g = m.finish([(Logits, &y)]);
    let p = Parity::new(&g, Pins::default());
    steps(p, vec![[0, 7]], [200_000; 3], [2, 256], &["ax8860_rope"]);
    let rules = ["ax8860_append", "ax8860_append", "ax8860_attention"];
    let long = ([1, 127, 1], [4, 1, 16], 144usize, bf16_pins());
    for (starts, dims, ctx, pins) in [long, ([1; 3], [2, 1, 400], 16, Pins::default())] {
        let g = gqa_attend_rows(&[Dim::bounded(Rows, 144)], dims, ctx as u64, 3);
        let mut p = Parity::new(&g, pins);
        p.device.knobs.parse("ax8860_attention:products=1").unwrap();
        let r = |i: usize| (0..starts[i]).map(move |at| [i as u32, at]);
        steps(p, (0..3).flat_map(r).collect(), starts, [4, ctx], &rules);
        let mut c = device(Pins::default());
        c.kept = kept::named("paged").unwrap();
        assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &c).is_err());
    }
}

fn same_ring(g: &Graph, d: &Device, hi: u64) {
    let lo = |n| lower(g, 0, &[(Rows, 1), (Context, n)], d).unwrap();
    let [a, b] = [lo(1024), lo(hi)].map(|mut r| r.steps.pop().unwrap().kernel);
    assert_eq!(a.load(1).unwrap().reads, b.load(1).unwrap().reads);
    let s = (a.source(), b.source());
    assert!(matches!(s, (F { text: x, .. }, F { text: y, .. }) if x[Ax8860] == y[Ax8860]));
}

#[derive(Default)]
struct MlaOpts {
    sv: u64,
    bf16: bool,
    sinks: bool,
    long: bool,
    bad: &'static str,
}

fn mla(dm: [u64; 6], mk: Mask, cfg: fn(&mut MlaOpts), sq: &[(&[u32], &[u32], &[u32])]) {
    let mut o = MlaOpts::default();
    cfg(&mut o);
    let (sv, long, plain, picked) = (o.sv, o.long, o.bad == "raw", dm[5] > 1);
    let [mr, cx, rx] = [[4 + 8 * u64::from(picked), 24, 24], [16, 131_072, 200]][long as usize];
    let f = |a, b| floats([Rows, a, b]);
    let k4 = |x| floats([Seqs, Context, KvHeads, x]);
    let ds = [Dim::bounded(Rows, mr), Dim::bounded(Context, cx)].into_iter();
    let ns = [Seqs, Heads, KvHeads, HeadDim, Hidden, Picks];
    let m = Model::new(ds.chain((0..6).map(|i| Dim::fixed(ns[i], dm[i]))).collect());
    let [a, b, v0] = [f(Heads, HeadDim), f(KvHeads, HeadDim), f(KvHeads, Hidden)];
    let (c, t) = (if plain { k4(Hidden) } else { v0 }, |x| m.kept(k4(x).ty));
    let [p0, p1, p2] = [ids([Rows]), ids([Rows]), ids([Rows, Picks])];
    let [q, k, v, s0, s1, pk, s] = m.entry(Step, [a, b, c, p0, p1, p2, floats([Heads])]);
    let at = [&s0, &s1];
    let va = if plain { v } else { v.append(&t(Hidden), at) };
    let (ks, ex) = (picked.then_some(&pk), [o.sinks.then_some(&s), None]);
    let y = m.attend_rows_biased(mk, 0.125, [&q, &k.append(&t(HeadDim), at), &va], at, ks, ex);
    let g = m.finish([(Logits, &if sv > 0 { y.slice(2, 0u64, sv) } else { y })]);
    let mut p = Parity::new(&g, if o.bf16 { bf16_pins() } else { Pins::default() });
    let _ = long.then(|| p.device.knobs.parse("ax8860_mla:products=1").unwrap());
    let (mut bd, mut st) = (Board::default(), Store::default());
    let ok = |a: &[f32], b: &[Tensor]| diff(&a[..b[0].len()], b[0].floats().unwrap()) < 0.02;
    for &(sl, ps, pk) in sq {
        let sz = [(Rows, sl.len() as u64), (Context, rx), (PEEK, 1)];
        let (mut x, pk9) = (p.inputs(&sz[..2]), pk == [9]);
        let mut pl = lower(&g, 0, &sz[..2 + usize::from(pk9)], &p.device).unwrap();
        pl.steps.truncate(pl.commit().start);
        (x[3], x[4]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let _ = (pk.len() > 1).then(|| x[5] = u32t(pk.to_vec()).reshaped(x[5].shape.clone()));
        let o = pl.outputs[0].slot.form.unpack_all(&bd.run(&pl, &[], &x)[0]);
        let k = sl.iter().position(|&s| s == u32::MAX).unwrap_or(sl.len());
        let cut = |t: &Tensor| t.pick([&[k], &t.shape[1..]].concat(), 0..t.len() * k / sl.len());
        x[..6].iter_mut().for_each(|t| *t = cut(t));
        assert!(pk9 || ok(&o, &rk(&g, &[], &mut st, 0, &x).unwrap()));
    }
    let _ = long.then(|| same_ring(&g, &p.device, 131_072));
    let _ = (o.bad == "paged").then(|| p.device.kept = kept::named("paged").unwrap());
    assert!(o.bad.is_empty() || lower(&g, 0, &[(Rows, 2), (Context, 24)], &p.device).is_err());
}

#[test]
fn attends_mla_rows() {
    let ps: Vec<Vec<u32>> = (0..11).map(|i| (i * 16..i * 16 + 16).collect()).collect();
    let (z, w, e, m) = (&[0u32; 4][..], &ps[0][..12], &[][..], u32::MAX);
    let (q, r, u) = (&w[4..8], &[2, 0, m, m][..], &[0, 4, 2, 3][..]);
    let b = [(z, &w[..4], e), (z, q, &[9]), (r, u, e), (z, &w[5..9], e)];
    let p12 = [&[1, m, m][..], &[0; 33]].concat();
    let c = [(&[0; 12][..], w, &p12[..]), (&[0], &[12], &[m, m, 2])];
    let mp = &[0, m, 0, 1, m, 2, 1, m][..];
    let cs = [(z, &w[..4], mp), (&[0], &[4], &[0, m])];
    let r2: Vec<_> = ps.iter().map(|v| (&[0u32; 16][..], &v[..], e)).collect();
    let f0 = |o: &mut MlaOpts| (o.sv, o.bf16, o.sinks) = (16, true, true);
    let f3 = |o: &mut MlaOpts| (o.bf16, o.sinks, o.long) = (true, true, true);
    mla([4, 4, 1, 80, 80, 1], Mask::Causal, |o| o.sv = 64, &b[..2]);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), f0, &b);
    mla([2, 4, 1, 48, 32, 3], Mask::Back(6), |o| o.bad = "paged", &c);
    mla([2, 4, 1, 48, 32, 2], Mask::Back(6), |o| o.sinks = true, &cs);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), |o| o.bad = "raw", &[]);
    mla([1, 4, 1, 32, 32, 1], Mask::Back(128), f3, &r2);
}

fn dual_graph(seqs: u64, ctx: u64, d: u64, mode: u8) -> Graph {
    let mut ds = vec![Dim::bounded(Rows, 4), Dim::bounded(Context, ctx)];
    ds.extend([(Seqs, seqs), (Heads, 4), (HeadDim, d), (Picks, 2)].map(|(n, v)| Dim::fixed(n, v)));
    let m = Model::new(ds);
    let pk = PoolKv {
        ratio: 2,
        eps: 1e-6,
        state: None,
    };
    let da = DualAttend {
        window: 4,
        ratio: 2,
        scale: 0.125,
        topk: 2,
        ragged: mode > 0,
        no_sinks: mode == 2,
    };
    let (pn, ph) = (floats([HeadDim]), floats([Heads]));
    let s4 = vec![Seqs.into(), Context.into(), 1u64.into(), HeadDim.into()];
    if mode == 0 {
        let pq = floats([Seqs, Context, Heads, HeadDim]);
        let pi = ids([Seqs, Context, Picks]);
        let c2 = floats([Seqs, Context, HeadDim]);
        let [q, kv, gt, nm, p, sk] = m.entry(Forward, [pq, c2.clone(), c2, pn, pi, ph]);
        let (swa, pl) = (kv.reshape(s4), m.pool_kv(pk, [&kv, &gt, &nm]));
        return m.finish([(Logits, &m.dual_attend(da, [&q, &swa, &pl, &p, &sk], None))]);
    }
    let (f2, r) = (|| floats([Rows, HeadDim]), || ids([Rows]));
    let mk = |v: Vec<DimExpr>| m.kept(TensorType::new(v, DType::F32));
    let k1 = mk(vec![Seqs.into(), 4u64.into(), HeadDim.into()]);
    if mode == 3 {
        let norm = Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]);
        let [kv, gt, sl, ps] = m.entry(Step, [f2(), f2(), r(), r()]);
        let y = m.pool_kv_rows(pk, [&kv, &gt, norm.stored()], [&sl, &ps], &k1);
        return m.finish([(Logits, &y)]);
    }
    let k2 = mk(vec![Seqs.into(), Context.into(), (d / 2).into()]);
    let (pq, pi) = (floats([Rows, Heads, HeadDim]), ids([Rows, Picks]));
    let [q, kv, gt, nm, p, sk, sl, ps] = m.entry(Step, [pq, f2(), f2(), pn, pi, ph, r(), r()]);
    let at = [&sl, &ps];
    let swa = kv.reshape(vec![Rows.into(), 1u64.into(), HeadDim.into()]);
    let swa = swa.append(&mk(s4), at);
    let cc = m.cache_comp(&k2, 2, &m.pool_kv_rows(pk, [&kv, &gt, &nm], at, &k1), at);
    let y = match mode {
        2 => m.dual_attend_plain(da, [&q, &swa, &cc, &p], Some(at)),
        _ => m.dual_attend(da, [&q, &swa, &cc, &p, &sk], Some(at)),
    };
    m.finish([(Logits, &y)])
}

#[test]
fn runs_dual_pool_comp() {
    let (r2, m) = (["ax8860_pool_kv", "ax8860_dual_attend"], u32::MAX);
    let r4 = ["ax8860_append", r2[0], "ax8860_cache_comp", r2[1]];
    let ks = ["ax8860_dual_attend:by_row=0", "ax8860_pool_kv:row_tile=2"];
    let s0: (&[u32], &[u32], &[u32]) = (&[0; 4], &[0, 1, 2, 3], &[0, m, 0, 1, 0, 1, 0, 1]);
    let s1: (&[u32], &[u32], &[u32]) = (&[2, 0, 1, 0], &[0, 4, 0, 5], &[0, m, 0, 1, 0, m, 0, 2]);
    let s2: (&[u32], &[u32], &[u32]) = (&[0], &[6], &[0, 2]);
    let s3: (&[u32], &[u32], &[u32]) = (&[0; 4], &[6, 7, 8, 9], &[0, 1, 0, 2, 0, 2, 1, 3]);
    for (bf, mode, sq, ctx) in [(true, 1, 4, 8), (false, 2, 4, 16), (true, 1, 1, 16)] {
        let g = dual_graph(sq, ctx, 32, mode);
        let mut p = Parity::new(&g, if bf { bf16_pins() } else { Pins::default() });
        p.device.knobs.parse(ks[(ctx == 8) as usize]).unwrap();
        let b = [s1, (&[0; 4], &[4, 5, 6, 7], s3.2)][usize::from(sq == 1)];
        for &(sl, ps, pk) in &[s0, b, [s2, s3][usize::from(mode > 1 || sq == 1)]] {
            let sz = [(Rows, sl.len() as u64), (Context, ctx)];
            let mut x = p.inputs(&sz);
            (x[6], x[7]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
            x[4] = u32t(pk.to_vec()).reshaped(vec![sl.len(), 2]);
            assert!(p.step(&sz, &x, &r4) < 0.005);
        }
    }
    let (gf, gp) = (dual_graph(2, 5, 32, 0), dual_graph(2, 16, 32, 3));
    let mut pf = Parity::new(&gf, bf16_pins());
    let mut xf = pf.inputs(&[(Context, 5)]);
    xf[4] = u32t([0, m].repeat(10)).reshaped(vec![2, 5, 2]);
    assert!(pf.step(&[(Context, 5)], &xf, &r2) < 0.005);
    let mut pk = Parity::new(&gp, Pins::default());
    let (b4, b2, sz) = ([(Rows, 4)], [(Rows, 2)], [(Rows, 2), (Context, 16)]);
    let (kp, mut x4, mut x2) = ([true, false, true, false], pk.inputs(&b4), pk.inputs(&b2));
    (x4[2], x4[3]) = (u32t(vec![0, 0, 1, 1]), u32t(vec![0, 1, 0, 1]));
    (x2[2], x2[3]) = (u32t(vec![0, 1]), u32t(vec![1, 1]));
    assert!(pk.peek_commit([&b4, &b2], [&x4, &x2], 2, &kp, r2[0]) < 1e-4);
    same_ring(&dual_graph(1, 1_048_576, 32, 1), &pk.device, 1_048_576);
    assert!(lower(&dual_graph(2, 16, 24, 3), 0, &sz[..1], &pk.device).is_err());
    pk.device.kept = kept::named("paged").unwrap();
    assert!(lower(&dual_graph(2, 16, 32, 1), 0, &sz, &pk.device).is_err());
}
