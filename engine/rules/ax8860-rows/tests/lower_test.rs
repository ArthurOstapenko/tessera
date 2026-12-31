use DimName::{Candidates, EditWords, Heads, Hidden, Rows, Vocab, VocabWords};
use tessera_ax8860_axk::testutil::{Parity, bf16_pins, device};
use tessera_ax8860_rows as _;
use tessera_graph::{Act, DType, Dim, DimExpr, DimName, EntryKind, Graph, Port, Role, TensorType};
use tessera_interp::Tensor as Values;
use tessera_lower::{Pins, form::named, lower};
use tessera_testkit::graphs::{floats, ids, residual_norm};
use tessera_trace::{Embed, Model, Tensor, Weights, declare, mask_port};

/// `f` of two inputs with rows of `width`.
fn binary(width: u64, f: impl Fn(&Tensor, &Tensor) -> Tensor) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
    let port = || floats([Rows, Hidden]);
    let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
    m.finish([(Role::Logits, &f(&x, &y))])
}

/// Runs the graph with f32 and bf16 rows.
fn check(g: &Graph, rows: &[u64], rules: &[&str]) {
    for (pins, most) in [(Pins::default(), 2e-5), (bf16_pins(), 6e-3)] {
        let mut parity = Parity::new(g, pins);
        for &m in rows {
            let x = parity.inputs(&[(Rows, m)]);
            let error = parity.step(&[(Rows, m)], &x, rules);
            assert!(error < most, "{m} rows: {error}");
        }
    }
}

#[test]
fn norms_follow_sums() {
    let rules = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    for width in [1024, 4112] {
        check(
            &residual_norm(&[Dim::bounded(Rows, 64)], width),
            &[1, 9, 64],
            &rules,
        );
    }
}

#[test]
fn maps_match_reference() {
    let gate = |x: &Tensor, y: &Tensor| x.rms(1e-6).act(Act::Silu).mul(&y.rms(1e-6));
    let rules = ["ax8860_rms_norm", "ax8860_rms_norm", "ax8860_map"];
    check(&binary(5632, gate), &[1, 64], &rules);
    let acts = [
        Act::Gelu,
        Act::GeluTanh,
        Act::Silu,
        Act::Sigmoid,
        Act::Exp,
        Act::Tanh,
    ];
    for act in acts {
        let g = binary(100, |x, y| x.scale(3.0).add(y).act(act).max(0.1).shift(0.5));
        check(&g, &[3], &["ax8860_map"]);
    }
}

#[derive(Weights)]
struct Table {
    #[shape(Vocab, Hidden)]
    embed: Embed,
}

#[test]
fn gathers_select_rows() {
    for (width, normed) in [(48, false), (4112, true)] {
        let dims = [(Vocab, 1003), (Hidden, width)].map(|(name, n)| Dim::fixed(name, n));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], dims.to_vec()].concat());
        let w: Table = declare(&m);
        let tokens = Port {
            role: Role::Tokens,
            ty: TensorType::new([Rows], DType::U32),
        };
        let [ids] = m.entry(EntryKind::Forward, [tokens]);
        let picked = m.embed(&ids, &w.embed);
        let (out, rules): (_, &[&str]) = match normed {
            true => (picked.rms(1e-6), &["ax8860_gather", "ax8860_rms_norm"]),
            false => (picked, &["ax8860_gather"]),
        };
        let g = m.finish([(Role::Logits, &out)]);
        check(&g, &[1, 9, 64], rules);
    }
}

#[test]
fn scores_candidates() {
    let rules = ["ax8860_scores"];
    for width in [64, 4112] {
        let dims = [(Vocab, 1003), (Hidden, width)].map(|(name, n)| Dim::fixed(name, n));
        let bounded = [(Rows, 64), (Candidates, 4096)].map(|(name, n)| Dim::bounded(name, n));
        let m = Model::new([bounded.to_vec(), dims.to_vec()].concat());
        let w: Table = declare(&m);
        let ports = [floats([Rows, Hidden]), ids([Rows, Candidates])];
        let [h, listed] = m.entry(EntryKind::Step, ports);
        let h = h.reshape(vec![Rows.into(), DimExpr::Const(1), Hidden.into()]);
        let picked = m.embed(&listed, &w.embed);
        let logits = h.matmul_rows(&picked).reshape([Rows, Candidates]);
        let g = m.finish([(Role::Logits, &logits)]);
        for pins in [Pins::default(), bf16_pins()] {
            let mut parity = Parity::new(&g, pins);
            for (rows, picks) in [(1, 7), (9, 300), (1, 600)] {
                let sizes = [(Rows, rows), (Candidates, picks)];
                let inputs = parity.inputs(&sizes);
                let error = parity.step(&sizes, &inputs, &rules);
                assert!(error < 1e-2, "{rows} x {picks}: {error}");
            }
        }
    }
}

#[test]
fn argmax_finds_first() {
    // Sums of small integers are exact in bf16.
    let coarse = |x: Values| {
        let values = x.floats().unwrap().iter().map(|v| (v * 4.0).round());
        Values::f32(x.shape.clone(), values.collect())
    };
    let rules = ["ax8860_map", "ax8860_argmax"];
    for width in [100, 151_936] {
        let m = Model::new(vec![Dim::bounded(Rows, 64), Dim::fixed(Hidden, width)]);
        let port = || floats([Rows, Hidden]);
        let [x, y] = m.entry(EntryKind::Forward, [port(), port()]);
        let g = m.finish([(Role::Tokens, &x.add(&y).top_k(1))]);
        for pins in [Pins::default(), bf16_pins()] {
            let mut parity = Parity::new(&g, pins);
            for rows in [1, 9] {
                let sizes = [(Rows, rows)];
                let inputs = parity.inputs(&sizes);
                let inputs: Vec<_> = inputs.into_iter().map(coarse).collect();
                parity.step(&sizes, &inputs, &rules);
            }
        }
    }
}

#[test]
fn masks_allow_logits() {
    let rules = ["ax8860_allow", "ax8860_argmax"];
    for width in [112u64, 151_936] {
        let words = width.div_ceil(32);
        let dims = [(Hidden, width), (VocabWords, words), (EditWords, 0)];
        let dims = dims.map(|(name, n)| Dim::fixed(name, n));
        let m = Model::new([vec![Dim::bounded(Rows, 64)], dims.to_vec()].concat());
        let [x, bits] = m.entry(EntryKind::Forward, [floats([Rows, Hidden]), mask_port()]);
        let logits = x.allow(&bits);
        let g = m.finish([(Role::Tokens, &logits.top_k(1)), (Role::Logits, &logits)]);
        check(&g, &[1, 9], &rules);
    }
}

#[test]
fn softmax_weighs_rows() {
    let rules = ["ax8860_softmax", "ax8860_softmax"];
    for (width, rows) in [(40, &[1, 9, 64][..]), (32_768, &[1, 9])] {
        let g = binary(width, |x, y| {
            let logits = x.add(y);
            let mixed = logits.softmax().mul(&logits);
            mixed.scale(width as f32 / 8.0).softmax()
        });
        check(&g, rows, &rules);
    }
}

fn run_tiled(g: &Graph, knob: &str, u: bool, rules: &[&str]) {
    let mut bfo = bf16_pins();
    bfo.outputs = named("bf16").unwrap();
    let sets: Vec<_> = match u {
        true => vec![(Pins::default(), 0.0)],
        false => vec![(Pins::default(), 2e-5), (bf16_pins(), 8e-3), (bfo, 8e-3)],
    };
    for (pins, lim) in sets {
        let mut p = Parity::new(g, pins);
        p.device.knobs.parse(knob).unwrap();
        for r in [1u64, 5] {
            let inp = p.inputs(&[(Rows, r)]);
            assert!(p.step(&[(Rows, r)], &inp, rules) <= lim);
        }
    }
}

fn model(dims: &[(DimName, u64)]) -> Model {
    let mut v = vec![Dim::bounded(Rows, 8)];
    v.extend(dims.iter().map(|&(d, n)| Dim::fixed(d, n)));
    Model::new(v)
}

#[test]
fn reduces_axes() {
    let r2 = ["ax8860_map", "ax8860_reduce"];
    let r3 = ["ax8860_map", "ax8860_map", "ax8860_reduce"];
    let bad = Pins {
        outputs: named("f16").unwrap(),
        ..Pins::default()
    };
    for count in [1u64, 4] {
        for mode in 0..3 {
            let m = model(&[(Heads, count), (Hidden, 37)]);
            let (y, rules): (_, &[&str]) = if mode == 0 {
                let ps = [floats([Rows, Heads, Hidden]), floats([Rows, Heads])];
                let [x, w] = m.entry(EntryKind::Forward, ps);
                (x.shift(0.5).mix(1, &w.shift(0.5)), &r3)
            } else {
                let [x] = m.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
                let xs = x.shift(0.5);
                let out = [xs.mean(1), xs.max_axis(1)];
                (out[mode - 1].clone(), &r2)
            };
            let g = m.finish([(Role::Logits, &y)]);
            run_tiled(&g, "ax8860_reduce:tile_i=16", false, rules);
            if count == 4 && mode == 1 {
                assert!(lower(&g, 0, &[(Rows, 1)], &device(bad.clone())).is_err());
            }
        }
    }
}

#[test]
fn copies_views() {
    let (v1, v2) = (["ax8860_view"], ["ax8860_map", "ax8860_view"]);
    let d3: &[(DimName, u64)] = &[(Heads, 3), (Hidden, 12)];
    let d4: &[(DimName, u64)] = &[(Heads, 3), (Vocab, 5), (Hidden, 37)];
    let de: &[(DimName, u64)] = &[(Heads, 1), (Hidden, 19)];
    let a3: &[DimName] = &[Rows, Heads, Hidden];
    let a4: &[DimName] = &[Rows, Heads, Vocab, Hidden];
    for u in [false, true] {
        let role = [Role::Logits, Role::Tokens][usize::from(u)];
        let dt = [DType::F32, DType::U32][usize::from(u)];
        let rv = |g: Graph, rs: &[&str]| run_tiled(&g, "ax8860_view:tile_w=16", u, rs);
        let pt = |s: &[DimName]| Port {
            role,
            ty: TensorType::new(s.iter().map(|&d| DimExpr::Dim(d)).collect::<Vec<_>>(), dt),
        };
        let one = |ds, ax, f: fn(Tensor) -> Tensor| {
            let m = model(ds);
            let [x] = m.entry(EntryKind::Forward, [pt(ax)]);
            m.finish([(role, &f(x))])
        };
        let (sl, rs): (fn(Tensor) -> Tensor, &[&str]) = match u {
            true => (|x| x.slice(2, 3u64, 5u64), &v1),
            false => (|x| x.shift(0.5).slice(2, 3u64, 5u64), &v2),
        };
        rv(one(d3, a3, sl), rs);
        if !u {
            let m = model(&[(Heads, 5), (Hidden, 7)]);
            let ps = [pt(&[Rows, Heads]), pt(&[Rows, Hidden])];
            let [a, b] = m.entry(EntryKind::Forward, ps);
            rv(m.finish([(role, &a.concat(&b))]), &v1);
            let bad = one(d3, a3, |x| x.permute(&[2, 1, 0]));
            assert!(lower(&bad, 0, &[(Rows, 2)], &device(Pins::default())).is_err());
            let dyn_sl = one(d3, a3, |x| x.slice(2, Rows, 2u64));
            assert!(lower(&dyn_sl, 0, &[(Rows, 2)], &device(Pins::default())).is_err());
        }
        rv(one(de, a3, |x| x.expand(1, 3u64)), &v1);
        // Permute splits d1 below 4, outer at 4+.
        rv(one(d4, a4, |x| x.permute(&[0, 2, 1, 3])), &v1);
    }
}
