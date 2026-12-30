//! Selection and live CUDA parity tests for `situ_act_cuda`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Platform, Source, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{cosine_f32, max_abs_diff, x_pair_of};
use tessera_trace::{EntryKind::Forward, Model, Port, Role::Logits};

const RULE: &str = "situ_act_cuda";

fn situ_act_graph(n: u64, beta: f32, lb: f32, split: bool, dt: DType) -> Graph {
    let m = Model::new(vec![Dim::bounded(Rows, 32)]);
    let p = Port {
        role: Logits,
        ty: TT::new(vec![Rows.into(), n.into()], dt),
    };
    let [gate, up] = m.entry(Forward, [p.clone(), p]);
    let g_inv = gate.scale(1.0 / beta);
    let half = if split {
        g_inv.act(Act::Tanh).scale(beta).scale(0.5)
    } else {
        g_inv.act(Act::Tanh).scale(0.5 * beta)
    };
    let g = half.add(&half.mul(&gate.scale(0.5).act(Act::Tanh)));
    let u = if lb > 0.0 {
        up.scale(1.0 / lb).act(Act::Tanh).scale(lb)
    } else {
        up
    };
    m.finish([(Logits, &g.mul(&u))])
}

#[test]
fn situ_act_parity() {
    let gpu = runs()
        .into_iter()
        .find(|s| s.gpu() == Some(Cuda))
        .filter(|_| picked() == Some(Cuda));
    for bf16 in [false, true] {
        let dt = if bf16 { DType::Bf16 } else { DType::F32 };
        let pins = if bf16 {
            Pins::default().activations(BF16_FORM).outputs(BF16_FORM)
        } else {
            Pins::default()
        };
        let dev = gpu
            .as_ref()
            .map_or_else(
                || Device::default().on(Platform::preset("cuda", "sm_121").unwrap()),
                Device::guess,
            )
            .pinned(pins);
        let mut off = dev.clone();
        off.knobs.set("situ_act_cuda:enable", 0).unwrap();
        for (n, lb, split) in [(6144u64, 25.0, false), (33, 0.0, true), (33, 25.0, true)] {
            let g = situ_act_graph(n, 4.0, lb, split, dt);
            let plan = lower(&g, 0, &[(Rows, 16)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1);
            assert_eq!(plan.steps[0].kernel.name(), RULE);
            let Source::Fixed { entry, .. } = plan.steps[0].kernel.source() else {
                panic!("expected fixed source")
            };
            assert_eq!(entry == "situ_act_bf16", bf16);
            let base = lower(&g, 0, &[(Rows, 16)], &off).unwrap();
            assert!(base.steps.iter().all(|s| s.kernel.name() != RULE));
            let Some(s) = &gpu else { continue };
            let mk = |off_i: usize| {
                let vals: Vec<f32> = (0..(16 * n as usize))
                    .map(|i| (((i + off_i) % 29) as f32 - 14.0) * 0.25)
                    .collect();
                x_pair_of(vec![16, n as usize], vals, bf16).1
            };
            let ins = [mk(0), mk(7)];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = open(plan, s).unwrap().run(&views).unwrap();
            let want = open(base, s).unwrap().run(&views).unwrap();
            let [af, bf] = [&got[0], &want[0]].map(|t| t.view().to_f32().unwrap());
            let (diff, cos) = (max_abs_diff(&af, &bf), cosine_f32(&af, &bf));
            assert!(diff <= 1e-6 && cos > 0.999999, "bf16={bf16} n={n}: {diff}");
        }
    }
}
