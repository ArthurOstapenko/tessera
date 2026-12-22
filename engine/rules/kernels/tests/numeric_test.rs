//! Numeric parity for host-runnable kernels missing coverage, plus OpenCL renders.

use std::slice::from_ref;
use tessera_attention as _;
use tessera_codegen::Dialect;
use tessera_graph::DimName::{Rows, Vocab};
use tessera_graph::{DType, Dim, DimExpr, EntryKind, Graph, Pairs, Role, TensorType};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_lower::form::{BF16_FORM, F32_FORM, FP8_FORM, Pins};
use tessera_lower::{Device, Source, lower};
use tessera_rule_cases::testing::{gap, names};
use tessera_run_device::testing::{host, runs};
use tessera_testkit::{Noise, fill, graphs as g, weights_with};
use tessera_trace::{Model, PathSeg, Port};

tessera_rule_cases::cases_test!(kernels_cases_match, ["argmax"]);

fn rows_width_graph(width: u64, reduce: bool) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::fixed(Vocab, width)]);
    let [x] = m.entry(EntryKind::Step, [g::floats([Rows, Vocab])]);
    let out = if reduce { x.unit_sum() } else { x.softmax() };
    m.finish([(Role::Logits, &out)])
}

fn stress_rows(rows: usize, w: usize) -> Vec<f32> {
    let alt = (0..w).map(|c| if c % 2 == 0 { 4e6 } else { -3.9e6 });
    let p = [vec![1e-30; w], vec![1e30; w], alt.collect(), vec![0.5; w]];
    (0..rows).flat_map(|r| p[r % 4].clone()).collect()
}

fn check_host(gr: &Graph, rows: u64, inp: &Tensor, dev: &Device, tol: f32, only: Option<&str>) {
    let want = run(gr, &[], 0, from_ref(inp)).unwrap();
    let plan = lower(gr, 0, &[(Rows, rows)], dev).unwrap();
    assert!(only.is_none_or(|k| names(&plan) == [k]));
    assert!(gap(plan, &host(), &[], from_ref(inp), &want) < tol);
}

#[test]
fn unit_sum_edges() {
    let dev = Device::guess(&host()).favoring("by_sum");
    for w in [7u64, 64, 601] {
        let gr = rows_width_graph(w, true);
        let inp = Tensor::f32(vec![4, w as usize], stress_rows(4, w as usize));
        check_host(&gr, 4, &inp, &dev, 1e-5, Some("unit_sum"));
    }
}

#[test]
fn softmax_edges() {
    let dev = Device::guess(&host());
    for w in [37u64, 512] {
        let (gr, wu) = (rows_width_graph(w, false), w as usize);
        let mut data = stress_rows(8, wu);
        data.extend((0..wu).map(|c| if c == 0 { 88.0 } else { -88.0 }));
        let a = Tensor::f32(vec![9, wu], data);
        for inp in [a, Noise(11).tensor(vec![9, wu])] {
            check_host(&gr, 9, &inp, &dev, 1e-6, None);
        }
    }
}

#[test]
fn opencl_text_renders() {
    let gate = g::Gate {
        branch: g::Branch::One,
        weights: true,
        scaled: false,
        width: 1000,
        max_rows: 8,
        eps: 1e-6,
        post_norm: g::Rms::Weighted,
        out_norm: g::Rms::Weighted,
        swap_add: false,
        outputs: vec![g::Out::Out, g::Out::X],
    };
    let spec = g::Route {
        width: 256,
        top_k: 8,
        max_rows: 16,
        bf16: false,
        bias: g::Bias::Weight,
        gates: g::Gates::Sum,
        scale: 1.0,
    };
    let dev = Device::guess(&host()).pinned(Pins::all(BF16_FORM));
    let (a, b) = (rows_width_graph(601, true), rows_width_graph(512, false));
    for gr in [a, b, g::route(&spec), g::resid_gate(&gate)] {
        for step in &lower(&gr, 0, &[(Rows, 4)], &dev).unwrap().steps {
            if let Source::Made(b) = step.kernel.source() {
                let text = b.text().bounded(Dialect::OpenCl, None);
                assert!(text.contains("kernel void") && text.contains(b.entry.as_str()));
                assert_eq!(text.matches('{').count(), text.matches('}').count());
            }
        }
    }
}

#[test]
fn cast_x4_parity() {
    let (t, d, f) = (TensorType::new, DimExpr::Const, DType::F32);
    for (form, tol) in [(BF16_FORM, 2e-2), (FP8_FORM, 2.5e-1)] {
        for (cols, rows, tag) in [(128u64, 4u64, "_x4"), (17, 1, "")] {
            let m = Model::new(vec![Dim::bounded(Rows, 1024)]);
            let ty = t(vec![d(1), Rows.into(), d(cols)], f);
            let role = Role::Tokens;
            let [x] = m.entry(EntryKind::Forward, [Port { role, ty }]);
            let taps = m.weight(&[PathSeg::Field("taps".into())], t(vec![d(cols), d(1)], f));
            let y = x.conv_dynamic(&taps, 1).conv_dynamic(&taps, 1);
            let gr = m.finish([(Role::Logits, &y)]);
            let mut rng = Noise(0x5749_4445 ^ cols ^ rows);
            let ws = weights_with(&gr, &mut rng, |_| (0.0, 0.5));
            let inp = fill(&gr, &gr.entries[0].inputs[0].ty, &[(Rows, rows)], &mut rng).unwrap();
            let want = run(&gr, &ws, 0, from_ref(&inp)).unwrap();
            let pins = Pins::all(F32_FORM).activations(form).outputs(F32_FORM);
            let [n, w] = ["narrow", "widen"].map(|k| format!("plan_{k}{tag}_{}", form.name()));
            for s in runs() {
                let dev = Device::guess(&s).pinned(pins.clone());
                let plan = lower(&gr, 0, &[(Rows, rows)], &dev).unwrap();
                let has = |k: &str| plan.steps.iter().any(|st| st.kernel.source().entry() == k);
                assert!(has(&n) && has(&w), "missing {n}/{w}");
                assert!(gap(plan, &s, &ws, from_ref(&inp), &want) <= tol, "{n}/{w}");
            }
        }
    }
}

#[test]
fn slice_rope_adjacent_parity() {
    let (mut rng, adj, t) = (Noise(211), Pairs::Adjacent, TensorType::new);
    let (r, d, f, u) = (DimExpr::from(Rows), DimExpr::Const, DType::F32, DType::U32);
    let (tk, po, p) = (Role::Tokens, Role::Positions, |role, ty| Port { role, ty });
    let pos1 = Tensor::u32(vec![5], (0..5).map(|i| 503 + i * 29).collect());
    let c3 = (0..15).map(|i| 509 + i / 3 * 31 + i % 3 * 197).collect();
    let pos3 = Tensor::u32(vec![5, 3], c3);
    let [p1, p3] = [vec![r.clone()], vec![r.clone(), d(3)]].map(|s| p(po, t(s, u)));
    let (vp, v_in) = (g::floats([Vocab]), Tensor::f32(vec![5], vec![0.0; 5]));
    let (w4, sc, ra) = ("slice_rope_adj_x4", "slice_rope_adj", "rope_adjacent");
    for ([h, w, st, off], secs, form, wk, tol) in [
        ([4u64, 16, 96, 16], [4, 2, 2], F32_FORM, Some(w4), 1e-4f32),
        ([4, 16, 96, 16], [4, 2, 2], BF16_FORM, Some(w4), 2e-2),
        ([2, 6, 26, 6], [1, 1, 1], F32_FORM, Some(sc), 1e-4),
        ([2, 8, 24, 2], [2, 1, 1], F32_FORM, Some(sc), 1e-4),
        ([1, 0, 12, 4], [1, 1, 0], F32_FORM, None, 1e-4),
    ] {
        let x_in = rng.tensor(vec![5, st as usize]);
        let xp = p(tk, t(vec![r.clone(), d(st)], f));
        let sl: DimExpr = if w == 0 { Vocab.into() } else { d(h * w) };
        let sh = vec![r.clone(), d(h), if w == 0 { Vocab.into() } else { d(w) }];
        for mode in [None, Some(true), Some(false)] {
            let (pp, pi) = mode.map_or((&p1, &pos1), |_| (&p3, &pos3));
            let m = Model::new(vec![Dim::bounded(Rows, 16), Dim::bounded(Vocab, 8)]);
            let [x, pos, _] = m.entry(EntryKind::Step, [xp.clone(), pp.clone(), vp.clone()]);
            let s = x.slice(1, off, sl.clone()).reshape(sh.clone());
            let out = match mode {
                None => s.rope(&pos, 1e4, adj),
                Some(i) => s.mrope_pairs(&pos, 1e4, secs, i, adj),
            };
            let gr = m.finish([(Role::Logits, &out)]);
            let ins = [x_in.clone(), pi.clone(), v_in.clone()];
            let want = run(&gr, &[], 0, &ins).unwrap();
            let (fnm, pins) = (form.name(), Pins::default().activations(form).outputs(form));
            for s in runs() {
                let dev = Device::guess(&s).pinned(pins.clone());
                let plan = lower(&gr, 0, &[(Rows, 5), (Vocab, 5)], &dev).unwrap();
                let ns = names(&plan);
                let h = |k: &str| ns.contains(&k);
                let ok = wk.map_or(!h(w4) && !h(sc), |k| h(k) && !h("strided") && !h(ra));
                assert!(ok, "{ns:?}");
                if let Some(k) = wk {
                    let st = plan.steps.iter().find(|st| st.kernel.name() == k).unwrap();
                    let (a, b) = if fnm == "f32" {
                        ("", "")
                    } else {
                        ("_f32_", fnm)
                    };
                    assert_eq!(st.write.form.name(), fnm);
                    assert_eq!(st.kernel.source().entry(), format!("plan_{k}{a}{b}"));
                }
                assert!(gap(plan, &s, &[], &ins, &want) <= tol, "{wk:?} {mode:?}");
            }
        }
    }
    let d_no = Device::guess(&host()).without(ra);
    let chk = |n, ds: &[u64], [off, len, h, w]: [u64; 4], mr: Option<(u64, [u32; 3], bool)>, ok| {
        let m = Model::new(vec![Dim::bounded(Rows, n)]);
        let sh = [r.clone()].into_iter().chain(ds.iter().map(|&x| d(x)));
        let cp = mr.map_or_else(|| p1.clone(), |(a, ..)| p(po, t(vec![r.clone(), d(a)], u)));
        let [x, pos] = m.entry(EntryKind::Step, [p(tk, t(sh.collect(), f)), cp]);
        let y = x.slice(1, off, len).reshape(vec![r.clone(), d(h), d(w)]);
        let out = match mr {
            None => y.rope(&pos, 1e4, adj),
            Some((_, s, i)) => y.mrope_pairs(&pos, 1e4, s, i, adj),
        };
        let p = lower(&m.finish([(Role::Logits, &out)]), 0, &[(Rows, n)], &d_no).ok();
        let has = |k| p.as_ref().is_some_and(|p| names(p).contains(&k));
        assert_eq!((has(w4), has(sc)), (ok, false));
    };
    chk(1, &[268_435_456, 16], [0, 2, 2, 16], None, false);
    chk(524_288, &[16_386], [2, 16_384, 128, 128], None, false);
    chk(524_288, &[16_388], [4, 16_384, 128, 128], None, true);
    chk(33_554_433, &[132], [4, 128, 1, 128], None, true);
    chk(67_108_864, &[132], [4, 128, 1, 128], None, false);
    for inter in [false, true] {
        let m1 = Some((3, [24, 20, 20], inter));
        let m2 = Some((1 << 32, [1, 1, 6], inter));
        chk(67_108_864, &[132], [4, 128, 1, 128], m1, false);
        chk(1, &[36], [4, 32, 2, 16], m2, false);
    }
}
