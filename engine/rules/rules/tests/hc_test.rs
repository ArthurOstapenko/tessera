//! Tests for fused hyper-connection pre-mix, head-mix, and post-inject.

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, DimExpr, Graph, PathSeg, Port, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Cache, Device, Pins, View, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::{host, lockstep, runs};
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Role, Vector};

fn ty(dims: impl IntoIterator<Item = DimExpr>) -> TensorType {
    TensorType::new(dims.into_iter().collect::<Vec<_>>(), DType::F32)
}

fn port(dims: impl IntoIterator<Item = DimExpr>) -> Port {
    Port {
        role: Role::Logits,
        ty: ty(dims),
    }
}

fn seg(name: &str) -> [PathSeg; 1] {
    [PathSeg::Field(name.into())]
}

fn hc_scaled(
    m: &Model,
    mixes: &tessera_trace::Tensor,
    count: u64,
    branches: u64,
) -> tessera_trace::Tensor {
    let width = branches * count;
    let s = Vector::of(m.weight(&seg("scale"), ty([branches.into()])));
    let b = Vector::of(m.weight(&seg("base"), ty([width.into()])));
    if branches == 1 {
        mixes
            .reshape(vec![Rows.into(), count.into(), 1u64.into()])
            .mul_vector(&s)
            .reshape(vec![Rows.into(), width.into()])
            .add_vector(&b)
    } else {
        let perm = [0u32, 2, 1];
        mixes
            .reshape(vec![Rows.into(), branches.into(), count.into()])
            .permute(&perm)
            .mul_vector(&s)
            .permute(&perm)
            .reshape(vec![Rows.into(), width.into()])
            .add_vector(&b)
    }
}

/// Builds a HyperConn pre-mix + residual injection graph matching Hy4.
fn hc_block_graph(rows: u64, count: u64, hidden: u64, dynamic: bool) -> Graph {
    let r = if dynamic {
        Dim::bounded(Rows, rows)
    } else {
        Dim::fixed(Rows, rows)
    };
    let m = Model::new(vec![r, Dim::fixed(Hidden, hidden)]);
    let [hyper, mixes, y] = m.entry(
        EntryKind::Forward,
        [
            port([Rows.into(), count.into(), Hidden.into()]),
            port([Rows.into(), (2 * count).into()]),
            port([Rows.into(), Hidden.into()]),
        ],
    );
    let scaled = hc_scaled(&m, &mixes, count, 2);
    let pre = scaled.slice(1, 0u64, count).act(Act::Sigmoid).shift(0.01);
    let post = scaled
        .slice(1, count, count)
        .act(Act::Sigmoid)
        .scale(2.0)
        .shift(0.01);
    let mixed = hyper.mix(1, &pre);
    let next = hyper.add(
        &y.reshape(vec![Rows.into(), 1u64.into(), Hidden.into()])
            .expand(1, count)
            .mul(
                &post
                    .reshape(vec![Rows.into(), count.into(), 1u64.into()])
                    .expand(2, Hidden),
            ),
    );
    m.finish([(Role::Logits, &next), (Role::Logits, &mixed)])
}

/// Builds a final HyperHead collapse graph matching Hy4.
fn hc_head_graph(rows: u64, count: u64, hidden: u64) -> Graph {
    let m = Model::new(vec![Dim::fixed(Rows, rows), Dim::fixed(Hidden, hidden)]);
    let [hyper, mixes] = m.entry(
        EntryKind::Forward,
        [
            port([Rows.into(), count.into(), Hidden.into()]),
            port([Rows.into(), count.into()]),
        ],
    );
    let pre = hc_scaled(&m, &mixes, count, 1)
        .act(Act::Sigmoid)
        .shift(0.01);
    let out = hyper.mix(1, &pre);
    m.finish([(Role::Logits, &out)])
}

/// Deterministic float tensor of `shape`.
fn make_tensor(rng: &mut Noise, shape: &[usize]) -> Tensor {
    let len: usize = shape.iter().product();
    let buf: Vec<f32> = (0..len)
        .map(|_| ((rng.word() as i32) as f32) / (i32::MAX as f32))
        .collect();
    Tensor::f32(shape.to_vec(), buf)
}

#[test]
fn hc_pre_post_parity() {
    for (rows, count, hidden) in [(3u64, 4, 32), (2, 4, 13)] {
        let g = hc_block_graph(rows, count, hidden, false);
        let dev = Device::guess(&host());
        let plan = lower(&g, 0, &[], &dev).unwrap();
        let names: Vec<&str> = plan.steps.iter().map(|s| s.kernel.name()).collect();
        assert_eq!(names, vec!["hc_pre_mix", "hc_post"]);

        let mut rng = Noise(0x4843_0001 ^ hidden);
        let weights = [
            make_tensor(&mut rng, &[2]),
            make_tensor(&mut rng, &[2 * count as usize]),
        ];
        let inputs = [
            make_tensor(&mut rng, &[rows as usize, count as usize, hidden as usize]),
            make_tensor(&mut rng, &[rows as usize, 2 * count as usize]),
            make_tensor(&mut rng, &[rows as usize, hidden as usize]),
        ];
        let want = run(&g, &weights, 0, &inputs).unwrap();
        let w_views: Vec<View> = weights.iter().map(Tensor::view).collect();
        let i_views: Vec<View> = inputs.iter().map(Tensor::view).collect();
        for settings in runs() {
            let plan = lower(&g, 0, &[], &Device::guess(&settings)).unwrap();
            assert_eq!(
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>(),
                vec!["hc_pre_mix", "hc_post"]
            );
            let mut runners = vec![open(plan.clone(), &settings).unwrap()];
            if settings.gpu().is_none() {
                runners.push(lockstep(plan, &settings).unwrap());
            }
            for runner in &mut runners {
                for (i, w) in w_views.iter().enumerate() {
                    runner.load(i as u32, w.clone()).unwrap();
                }
                let got = runner.run(&i_views).unwrap();
                for (w, g) in want.iter().zip(&got) {
                    let diff = max_abs_diff(g.floats().unwrap(), w.floats().unwrap());
                    assert!(diff < 1e-5, "diff={diff} hidden={hidden}");
                }
            }
        }
    }
}

#[test]
fn hc_head_parity() {
    let g = hc_head_graph(3, 4, 32);
    let mut rng = Noise(0x4843_0002);
    let weights = [make_tensor(&mut rng, &[1]), make_tensor(&mut rng, &[4])];
    let inputs = [
        make_tensor(&mut rng, &[3, 4, 32]),
        make_tensor(&mut rng, &[3, 4]),
    ];
    let want = run(&g, &weights, 0, &inputs).unwrap();
    let w_views: Vec<View> = weights.iter().map(Tensor::view).collect();
    let i_views: Vec<View> = inputs.iter().map(Tensor::view).collect();
    for settings in runs() {
        let plan = lower(&g, 0, &[], &Device::guess(&settings)).unwrap();
        assert_eq!(
            plan.steps
                .iter()
                .map(|s| s.kernel.name())
                .collect::<Vec<_>>(),
            vec!["hc_head_mix"]
        );
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in w_views.iter().enumerate() {
            runner.load(i as u32, w.clone()).unwrap();
        }
        let got = runner.run(&i_views).unwrap();
        let diff = max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap());
        assert!(diff < 1e-5, "head diff={diff}");
    }
}

#[test]
fn hc_dynamic_bf16_parity() {
    let g = hc_block_graph(8, 4, 32, true);
    let mut rng = Noise(0x4843_0003);
    let weights = [make_tensor(&mut rng, &[2]), make_tensor(&mut rng, &[8])];
    let w_views: Vec<View> = weights.iter().map(Tensor::view).collect();
    for settings in runs() {
        let mut dev = Device::guess(&settings);
        dev.pins = Pins::all(BF16_FORM);
        let mut plans = Cache::default();
        let plan = plans
            .upto(&g, 0, &[(Rows, 8)], &[Rows], &dev)
            .unwrap()
            .0
            .clone();
        assert!(plan.steps.iter().any(|s| s.kernel.name() == "hc_pre_mix"));
        assert!(plan.steps.iter().any(|s| s.kernel.name() == "hc_post"));
        let mut runner = open(plan, &settings).unwrap();
        for (i, w) in w_views.iter().enumerate() {
            runner.load(i as u32, w.clone()).unwrap();
        }
        for active in [1usize, 5] {
            let small = [
                make_tensor(&mut rng, &[active, 4, 32]),
                make_tensor(&mut rng, &[active, 8]),
                make_tensor(&mut rng, &[active, 32]),
            ];
            let want = run(&g, &weights, 0, &small).unwrap();
            let pad = |t: &Tensor, full: usize| {
                let mut v = t.floats().unwrap().to_vec();
                v.resize(full, 0.0);
                let mut shape = t.shape.to_vec();
                shape[0] = 8;
                Tensor::f32(shape, v)
            };
            let padded = [
                pad(&small[0], 8 * 4 * 32),
                pad(&small[1], 8 * 8),
                pad(&small[2], 8 * 32),
            ];
            runner.bind(Rows, active as u32);
            let i_views: Vec<View> = padded.iter().map(Tensor::view).collect();
            let got = runner.run(&i_views).unwrap();
            for (w, g) in want.iter().zip(&got) {
                let wf = w.floats().unwrap();
                let gf = &g.floats().unwrap()[..wf.len()];
                let diff = max_abs_diff(gf, wf);
                assert!(diff < 5e-2, "bf16 diff={diff} active={active}");
            }
        }
    }
}
