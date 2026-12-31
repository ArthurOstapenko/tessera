//! Runs the rules on the simulated chip.

use tessera_ax8860_attention as _;
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_graph::DimName::{Context, HeadDim, Heads, KvHeads, Rows, Seqs};
use tessera_graph::{Dim, Mask, Pairs};
use tessera_interp::Tensor;
use tessera_lower::{Pins, kept, lower};
use tessera_testkit::graphs::{floats, gqa_attend_rows, ids};
use tessera_trace::{EntryKind, Model, Norm, Role, Weights};

/// Launches `first`, then 9, 5 and 1 rows from `starts`.
fn steps(mut parity: Parity, first: Vec<[u32; 2]>, starts: [u32; 3], port: usize, rules: &[&str]) {
    let row = |r: usize| [4 * (r as u32 % 3), starts[r % 3] + r as u32 / 3];
    let mut steps = vec![first];
    steps.extend([0..9, 9..14, 14..15].map(|rows| rows.map(row).collect()));
    for ids in steps {
        let sizes = [(Rows, ids.len() as u64), (Context, 256)];
        let mut x = parity.inputs(&sizes);
        for i in 0..2 {
            x[port - 1 + i] = Tensor::u32(vec![ids.len()], ids.iter().map(|id| id[i]).collect());
        }
        let error = parity.step(&sizes, &x, rules);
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
    let parity = Parity::new(&g, Pins::default());
    steps(parity, vec![[0, 7]], [200_000; 3], 2, &["ax8860_rope"]);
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
    let long = ([5, 126, 2], [4, 1, 16], bf16_pins());
    for (starts, dims, pins) in [long, ([1; 3], [2, 1, 400], Pins::default())] {
        let g = gqa_attend_rows(&[Dim::bounded(Rows, 256)], dims, 256, 9);
        let mut parity = Parity::new(&g, pins);
        let knobs = &mut parity.device.knobs;
        knobs.parse("ax8860_attention:products=1").unwrap();
        let row = |i: usize| (0..starts[i]).map(move |at| [4 * i as u32, at]);
        steps(parity, (0..3).flat_map(row).collect(), starts, 4, &rules);
    }
    // One page also has a table.
    let mut chip = device(Pins::default());
    chip.kept = kept::named("paged").unwrap();
    let g = gqa_attend_rows(&[Dim::bounded(Rows, 4)], [4, 1, 32], 16, 2);
    assert!(lower(&g, 0, &[(Rows, 4), (Context, 16)], &chip).is_err());
}
