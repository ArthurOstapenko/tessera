//! Runs the rules on the simulated chip.
use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_graph::{Dim, DimName::*, Mask, Pairs};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{Backend::Ax8860, PEEK, Pins, Source::Fixed as F, kept, lower};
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

fn mla(dm: [u64; 6], mk: Mask, sv: u64, d: usize, sq: &[(&[u32], &[u32], &[u32])]) {
    let [mr, cx, rx] = [[12 - 8 * (d & 1) as u64, 24, 24], [16, 131_072, 200]][usize::from(d == 5)];
    let f = |a, b| floats([Rows, a, b]);
    let k4 = |x| floats([Seqs, Context, KvHeads, x]);
    let ds = [Dim::bounded(Rows, mr), Dim::bounded(Context, cx)].into_iter();
    let fx = |i| Dim::fixed([Seqs, Heads, KvHeads, HeadDim, Hidden, Picks][i], dm[i]);
    let m = Model::new(ds.chain((0..6).map(fx)).collect());
    let [a, b, v0] = [f(Heads, HeadDim), f(KvHeads, HeadDim), f(KvHeads, Hidden)];
    let (c, t) = (if d == 3 { k4(Hidden) } else { v0 }, |x| m.kept(k4(x).ty));
    let [p0, p1, p2] = [ids([Rows]), ids([Rows]), ids([Rows, Picks])];
    let [q, k, v, s0, s1, pk, s] = m.entry(Step, [a, b, c, p0, p1, p2, floats([Heads])]);
    let at = [&s0, &s1];
    let va = if d == 3 { v } else { v.append(&t(Hidden), at) };
    let (ks, ex) = ((d == 0).then_some(&pk), [(d & 1 == 1).then_some(&s), None]);
    let y = m.attend_rows_biased(mk, 0.125, [&q, &k.append(&t(HeadDim), at), &va], at, ks, ex);
    let g = m.finish([(Logits, &if sv > 0 { y.slice(2, 0u64, sv) } else { y })]);
    let mut p = Parity::new(&g, [Pins::default(), bf16_pins()][d & 1].clone());
    let _ = (d == 5).then(|| p.device.knobs.parse("ax8860_mla:products=1").unwrap());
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
    if d == 5 {
        let lo = |n| lower(&g, 0, &[(Rows, 1), (Context, n)], &p.device).unwrap();
        let [a, b] = [lo(1024), lo(131_072)].map(|mut r| r.steps.pop().unwrap().kernel);
        assert_eq!(a.load(1).unwrap().reads, b.load(1).unwrap().reads);
        let s = (a.source(), b.source());
        assert!(matches!(s, (F { text: x, .. }, F { text: y, .. }) if x[Ax8860] == y[Ax8860]));
    }
    let _ = (d == 0).then(|| p.device.kept = kept::named("paged").unwrap());
    assert!(!d.is_multiple_of(3) || lower(&g, 0, &[(Rows, 2), (Context, 24)], &p.device).is_err());
}

#[test]
fn attends_mla_rows() {
    let ps: Vec<Vec<u32>> = (0..10).map(|i| (i * 16..i * 16 + 16).collect()).collect();
    let (z, w, e, m) = (&[0u32; 4][..], &ps[0][..12], &[][..], u32::MAX);
    let (q, r, u) = (&w[4..8], &[2, 0, m, m][..], &[0, 4, 2, 3][..]);
    let b = [(z, &w[..4], e), (z, q, &[9]), (r, u, e), (z, &w[5..9], e)];
    let c = [(&[0; 12][..], w, &[0; 36][..]), (&[0], &[12], &[m, m, 2])];
    mla([4, 4, 1, 80, 80, 1], Mask::Causal, 64, 2, &b[..2]);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), 16, 1, &b);
    mla([2, 4, 1, 48, 32, 3], Mask::Back(6), 0, 0, &c);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), 0, 3, &[]);
    let mut r2: Vec<_> = ps.iter().map(|v| (&[0u32; 16][..], &v[..], e)).collect();
    r2.push((&[0], &[160], e));
    mla([1, 4, 1, 32, 32, 1], Mask::Back(128), 0, 5, &r2);
}
