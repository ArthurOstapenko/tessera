//! Parity tests for vectorized mean and mix across float forms.

use tessera_kernels as _;

use tessera_graph::Dim;
use tessera_graph::DimName::{Heads, Hidden, Rows};
use tessera_interp::{Tensor, run};
use tessera_lower::form::{BF16_FORM, F32_FORM, Load as Stored};
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::graphs::{floats, ids};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Role};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

#[test]
fn mean_mix_wide_match() {
    let mut noise = Noise(113);
    let forms: [&'static dyn Stored; 2] = [F32_FORM, BF16_FORM];
    for &(rows, count, inner) in &[
        (7usize, 8usize, 64usize),
        (5, 4, 7),
        (1, 3072, 1),
        (8, 3072, 1),
        (4, 127, 1),
    ] {
        for &weighted in &[false, true] {
            for &form in &forms {
                let model = Model::new(vec![
                    Dim::bounded(Rows, 32),
                    Dim::fixed(Heads, count as u64),
                    Dim::fixed(Hidden, inner as u64),
                ]);
                let narrow = form.name() != "f32";
                let wrap = |t: tessera_trace::Tensor| if narrow { t.act(Act::Silu) } else { t };
                let (g, inputs) = if weighted {
                    let [x, w] = model.entry(
                        EntryKind::Forward,
                        [floats([Rows, Heads, Hidden]), floats([Rows, Heads])],
                    );
                    let fin = wrap(wrap(x).mix(1, &w));
                    (
                        model.finish([(Role::Logits, &fin)]),
                        vec![
                            draw(vec![rows, count, inner], &mut noise),
                            draw(vec![rows, count], &mut noise),
                        ],
                    )
                } else {
                    let [x] = model.entry(EntryKind::Forward, [floats([Rows, Heads, Hidden])]);
                    let fin = wrap(wrap(x).mean(1));
                    (
                        model.finish([(Role::Logits, &fin)]),
                        vec![draw(vec![rows, count, inner], &mut noise)],
                    )
                };
                let want = run(&g, &[], 0, &inputs).unwrap();
                let pins = if narrow {
                    Pins::default().activations(form)
                } else {
                    Pins::default()
                };
                let tol = if narrow { 5e-2 } else { 1e-4 };
                for settings in runs() {
                    let device = Device::guess(&settings).pinned(pins.clone());
                    let plan = lower(&g, 0, &[(Rows, rows as u64)], &device).unwrap();
                    let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                    let expect = if weighted { "mix" } else { "mean" };
                    assert!(names.contains(&expect), "{names:?}");
                    if form.name() == "bf16" {
                        assert!(!names.contains(&"widen"), "unexpected widen: {names:?}");
                    }
                    let mut runner = open(plan, &settings).unwrap();
                    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
                    let got = runner.run(&views).unwrap().remove(0);
                    let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
                    assert!(
                        diff < tol,
                        "{expect} r={rows} c={count} i={inner} {}: diff={diff:e}",
                        form.name()
                    );
                }
            }
        }
    }
}

#[test]
fn mix_join_expand() {
    use tessera_graph::{DimExpr, DimName};
    const JOINED: DimName = DimName::named("Joined");
    const QUERIES: DimName = DimName::named("Queries");
    let mut noise = Noise(419);
    let (rows, ca, cb, inner, queries) = (6usize, 3usize, 1usize, 64usize, 3usize);
    let m = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(JOINED, (ca * inner) as u64),
        Dim::fixed(Heads, (ca + cb) as u64),
        Dim::fixed(Hidden, inner as u64),
    ]);
    let [a, b, w] = m.entry(
        EntryKind::Forward,
        [
            floats([Rows, JOINED]),
            floats([Rows, Hidden]),
            floats([Rows, Heads]),
        ],
    );
    let u = a
        .concat(&b)
        .reshape(vec![Rows.into(), Heads.into(), Hidden.into()]);
    let g = m.finish([(Role::Logits, &u.mix(1, &w))]);
    let inputs = vec![
        draw(vec![rows, ca * inner], &mut noise),
        draw(vec![rows, inner], &mut noise),
        draw(vec![rows, ca + cb], &mut noise),
    ];
    let want = run(&g, &[], 0, &inputs).unwrap();
    for settings in runs() {
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"mix_join"), "{names:?}");
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-4, "mix_join diff={diff:e}");
    }

    let m2 = Model::new(vec![
        Dim::bounded(Rows, 16),
        Dim::fixed(QUERIES, queries as u64),
        Dim::fixed(Heads, 2),
        Dim::fixed(Hidden, inner as u64),
    ]);
    let [x, w2] = m2.entry(
        EntryKind::Forward,
        [
            floats([Rows, Heads, Hidden]),
            floats([Rows, QUERIES, Heads]),
        ],
    );
    let exp = x
        .reshape(vec![
            Rows.into(),
            DimExpr::Const(1),
            Heads.into(),
            Hidden.into(),
        ])
        .expand(1, QUERIES)
        .mix(2, &w2);
    let sliced = exp
        .slice(1, 1u64, 1u64)
        .reshape(vec![Rows.into(), Hidden.into()]);
    let g2 = m2.finish([(Role::Logits, &sliced.rms(1e-5))]);
    let inputs2 = vec![
        draw(vec![rows, 2, inner], &mut noise),
        draw(vec![rows, queries, 2], &mut noise),
    ];
    let want2 = run(&g2, &[], 0, &inputs2).unwrap();
    for settings in runs() {
        let plan = lower(&g2, 0, &[(Rows, rows as u64)], &Device::guess(&settings)).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert!(names.contains(&"mix_expand"), "{names:?}");
        assert!(!names.contains(&"strided"), "expected zero-copy: {names:?}");
        let mut runner = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs2.iter().map(Tensor::view).collect();
        let got = runner.run(&views).unwrap().remove(0);
        let diff = max_abs_diff(got.floats().unwrap(), want2[0].floats().unwrap());
        assert!(diff < 1e-4, "mix_expand + strided norm diff={diff:e}");
    }
}

#[test]
fn clip_lane_threshold() {
    let settings = tessera_run_device::testing::host();
    let mut dev = Device::guess(&settings).favoring("lane_l2_clip");
    dev.knobs.parse("l2_clip:lane_min=8,rows=3..4").unwrap();
    for (rows, width, lane) in [(3, 8, true), (2, 8, false), (3, 10, false), (3, 4, false)] {
        let m = Model::new(vec![Dim::bounded(Rows, 4), Dim::fixed(Hidden, width)]);
        let [x] = m.entry(EntryKind::Forward, [floats([Rows, Hidden])]);
        let g = m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))]);
        let plan = lower(&g, 0, &[(Rows, rows)], &dev).unwrap();
        assert_eq!(plan.steps[0].rule == "lane_l2_clip", lane);
    }
}

#[test]
fn l2_clip_fused() {
    let mut noise = Noise(307);
    for &(rows, heads, width, with_scale, with_log) in &[
        (6usize, 4usize, 16usize, false, false),
        (6, 4, 16, true, false),
        (6, 4, 16, true, true),
        (5, 4, 64, true, true),
        (4, 2, 160, true, false),
    ] {
        let m = Model::new(vec![
            Dim::bounded(Rows, 32),
            Dim::fixed(Heads, heads as u64),
            Dim::fixed(Hidden, width as u64),
        ]);
        let (x_p, w_p, p_p) = (
            floats([Rows, Heads, Hidden]),
            floats([Heads, Hidden]),
            ids([Rows]),
        );
        let (g, inputs) = match (with_scale, with_log) {
            (false, false) => {
                let [x] = m.entry(EntryKind::Forward, [x_p]);
                (
                    m.finish([(Role::Logits, &x.l2_clip(1.0, 1e-3))]),
                    vec![draw(vec![rows, heads, width], &mut noise)],
                )
            }
            (true, false) => {
                let [x, w] = m.entry(EntryKind::Forward, [x_p, w_p]);
                (
                    m.finish([(Role::Logits, &x.mul(&w).l2_clip(1.0, 1e-3))]),
                    vec![
                        draw(vec![rows, heads, width], &mut noise),
                        draw(vec![heads, width], &mut noise),
                    ],
                )
            }
            (true, true) => {
                let [x, w, pos] = m.entry(EntryKind::Forward, [x_p, w_p, p_p]);
                let out = x.mul(&w).l2_clip(1.0, 1e-3).log_scale(&pos, 4.0, 0.5);
                let pos_data: Vec<u32> = (0..rows as u32).map(|i| i * 3 + 1).collect();
                (
                    m.finish([(Role::Logits, &out)]),
                    vec![
                        draw(vec![rows, heads, width], &mut noise),
                        draw(vec![heads, width], &mut noise),
                        Tensor::u32(vec![rows], pos_data),
                    ],
                )
            }
            (false, true) => unreachable!(),
        };
        let want = run(&g, &[], 0, &inputs).unwrap();
        let expect = if width == 16 {
            "vec16_l2_clip"
        } else {
            "lane_l2_clip"
        };
        for settings in runs() {
            let dev = Device::guess(&settings);
            let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
            if settings.gpu().is_some() {
                let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
                assert!(names.contains(&expect), "w={width} got {names:?}");
            }
            let mut runner = open(plan, &settings).unwrap();
            let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
            let got = runner.run(&views).unwrap().remove(0);
            let diff = max_abs_diff(got.floats().unwrap(), want[0].floats().unwrap());
            assert!(
                diff < 1e-4,
                "r={rows} h={heads} w={width} s={with_scale} l={with_log}: {diff:e}"
            );
        }
    }
}
