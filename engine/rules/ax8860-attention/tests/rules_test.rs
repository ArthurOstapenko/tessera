//! Runs the rules on the simulated chip.

use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Board, Parity, bf16_pins, device};
use tessera_graph::{Dim, DimName::*, Mask, Pairs};
use tessera_interp::{Store, Tensor, run_kept as rk};
use tessera_lower::{PEEK, Pins, kept, lower};
use tessera_testkit::{graphs::*, group_index::u32t, max_abs_diff as diff};
use tessera_trace::{EntryKind, Model, Norm, Role, Weights};

/// Launches `first`, then 9 and 1 rows from `starts`.
fn steps(mut p: Parity, first: Vec<[u32; 2]>, starts: [u32; 3], at: [usize; 2], rules: &[&str]) {
    let row = |r: usize| [r as u32 % 3, starts[r % 3] + r as u32 / 3];
    let mut steps = vec![first];
    steps.extend([0..9, 9..10].map(|rows| rows.map(row).collect()));
    for ids in steps {
        let sizes = [(Rows, ids.len() as u64), (Context, at[1] as u64)];
        let mut x = p.inputs(&sizes);
        for i in 0..2 {
            x[at[0] - 1 + i] = Tensor::u32(vec![ids.len()], ids.iter().map(|id| id[i]).collect());
        }
        let error = p.step(&sizes, &x, rules);
        assert!(error < 0.005, "{} rows: {error}", ids.len());
    }
}

#[test]
fn turns_normed_heads() {
    let dims = [(Heads, 5), (HeadDim, 80)].map(|(name, n)| Dim::fixed(name, n));
    let m = Model::new([&[Dim::bounded(Rows, 64)][..], &dims].concat());
    let norm = Norm::declare(&m, &mut Vec::new(), &[HeadDim.into()]);
    let ports = [floats([Rows, Heads, HeadDim]), ids([Rows]), ids([Rows])];
    let [x, _, at] = m.entry(EntryKind::Step, ports);
    let y = x.rms_norm(&norm, 1e-6).rope(&at, 1e6, Pairs::Halves);
    let g = m.finish([(Role::Logits, &y)]);
    let p = Parity::new(&g, Pins::default());
    steps(p, vec![[0, 7]], [200_000; 3], [2, 256], &["ax8860_rope"]);
}

#[test]
fn attends_whole_sequences() {
    let dims = [(Heads, 4), (KvHeads, 2), (HeadDim, 64)].map(|(name, n)| Dim::fixed(name, n));
    let bounds = [(Seqs, 2), (Rows, 64), (Context, 256)].map(|(name, n)| Dim::bounded(name, n));
    for mask in [Mask::Causal, Mask::Bidirectional] {
        let m = Model::new([&bounds[..], &dims].concat());
        let kv = floats([Seqs, Context, KvHeads, HeadDim]);
        let ports = [floats([Seqs, Rows, Heads, HeadDim]), kv.clone(), kv];
        let [q, k, v] = m.entry(EntryKind::Forward, ports);
        let g = m.finish([(Role::Logits, &m.attend(mask, 0.125, [&q, &k, &v], None))]);
        let mut parity = Parity::new(&g, Pins::default());
        for (rows, keys, cap) in [(40, 40, false), (9, 200, false), (9, 200, true)] {
            let k = &mut parity.device.knobs;
            cap.then(|| k.parse("ax8860_forward_attention:max_rows=5").unwrap());
            let sizes = [(Seqs, 2), (Rows, rows), (Context, keys)];
            let x = parity.inputs(&sizes);
            assert!(parity.step(&sizes, &x, &["ax8860_forward_attention"]) < 0.005);
        }
    }
}

#[test]
fn attends_kept_rows() {
    let rules = ["ax8860_append", "ax8860_append", "ax8860_attention"];
    // A slot that starts its second segment, then wide heads.
    let long = ([1, 127, 1], [4, 1, 16], 144usize, bf16_pins());
    for (starts, dims, ctx, pins) in [long, ([1; 3], [2, 1, 400], 16, Pins::default())] {
        let g = gqa_attend_rows(&[Dim::bounded(Rows, 144)], dims, ctx as u64, 3);
        let mut p = Parity::new(&g, pins);
        p.device.knobs.parse("ax8860_attention:products=1").unwrap();
        let r = |i: usize| (0..starts[i]).map(move |at| [i as u32, at]);
        steps(p, (0..3).flat_map(r).collect(), starts, [4, ctx], &rules);
    }
    // One page also has a table.
    let mut chip = device(Pins::default());
    chip.kept = kept::named("paged").unwrap();
    let g = gqa_attend_rows(&[Dim::bounded(Rows, 4)], [4, 1, 32], 16, 2);
    assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &chip).is_err());
}

fn mla(dm: [u64; 6], mk: Mask, d: usize, sq: &[(&[u32], &[u32], &[u32])]) {
    let f = |a, b| floats([Rows, a, b]);
    let k4 = |x| floats([Seqs, Context, KvHeads, x]);
    let ds = [Dim::bounded(Rows, 4), Dim::bounded(Context, 24)].into_iter();
    let fx = |i| Dim::fixed([Seqs, Heads, KvHeads, HeadDim, Hidden, Picks][i], dm[i]);
    let m = Model::new(ds.chain((0..6).map(fx)).collect());
    let [a, b, v0] = [f(Heads, HeadDim), f(KvHeads, HeadDim), f(KvHeads, Hidden)];
    let (c, t) = (if d > 2 { k4(Hidden) } else { v0 }, |x| m.kept(k4(x).ty));
    let [p0, p1, p2] = [ids([Rows]), ids([Rows]), ids([Rows, Picks])];
    let [q, k, v, s0, s1, pk, s] = m.entry(EntryKind::Step, [a, b, c, p0, p1, p2, floats([Heads])]);
    let at = [&s0, &s1];
    let va = if d > 2 { v } else { v.append(&t(Hidden), at) };
    let (ks, ex) = ((d == 0).then_some(&pk), [(d != 2).then_some(&s), None]);
    let y = m.attend_rows_biased(mk, 0.125, [&q, &k.append(&t(HeadDim), at), &va], at, ks, ex);
    let g = m.finish([(Role::Logits, &if d == 2 { y.slice(2, 0u64, 64) } else { y })]);
    let mut p = Parity::new(&g, [Pins::default(), bf16_pins()][d & 1].clone());
    let (mut bd, mut st) = (Board::default(), Store::default());
    let ok = |a: &[f32], b: &[Tensor]| diff(&a[..b[0].len()], b[0].floats().unwrap()) < 0.02;
    for &(sl, ps, pk) in sq {
        let sz = [(Rows, sl.len() as u64), (Context, 24), (PEEK, 1)];
        let (mut x, pk9) = (p.inputs(&sz[..2]), pk == [9]);
        let mut pl = lower(&g, 0, &sz[..2 + usize::from(pk9)], &p.device).unwrap();
        pl.steps.truncate(pl.commit().start);
        (x[3], x[4]) = (u32t(sl.to_vec()), u32t(ps.to_vec()));
        let _ = (pk.len() > 1).then(|| x[5] = u32t(pk.to_vec()).reshaped(vec![sl.len(), 2]));
        let o = pl.outputs[0].slot.form.unpack_all(&bd.run(&pl, &[], &x)[0]);
        let k = sl.iter().position(|&s| s == u32::MAX).unwrap_or(sl.len());
        let cut = |t: &Tensor| t.pick([&[k], &t.shape[1..]].concat(), 0..t.len() * k / sl.len());
        x[..6].iter_mut().for_each(|t| *t = cut(t));
        assert!(pk9 || ok(&o, &rk(&g, &[], &mut st, 0, &x).unwrap()));
    }
    let _ = (d == 0).then(|| p.device.kept = kept::named("paged").unwrap());
    assert!(d == 1 || d == 2 || lower(&g, 0, &[(Rows, 2), (Context, 24)], &p.device).is_err());
}

#[test]
fn attends_mla_rows() {
    let (z, p, e, m) = (&[0u32; 4][..], &[0, 1, 2, 3][..], &[][..], u32::MAX);
    let (q, r, u) = (&[4, 5, 6, 7][..], &[2, 0, m, m][..], &[0, 4, 2, 3][..]);
    let b = [(z, p, e), (z, q, &[9]), (r, u, e), (z, &[5, 6, 7, 8], e)];
    let c = [(z, p, &[0, m, 0, 1, m, 2, 1, m][..]), (&[0], &[4], &[0, m])];
    mla([4, 4, 1, 80, 80, 1], Mask::Causal, 2, &b[..2]);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), 1, &b);
    mla([2, 4, 1, 48, 32, 2], Mask::Back(6), 0, &c);
    mla([4, 4, 2, 48, 32, 1], Mask::Back(3), 3, &[]);
}
