//! Selection and live CUDA parity tests for `situ_act_cuda`.

use tessera_cuda_head as _;
use tessera_gpukit::backend::{Backend::Cuda, picked};
use tessera_graph::DimName::Rows;
use tessera_graph::{Act, DType, Dim, Graph, TensorType as TT};
use tessera_interp::Tensor;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Platform, Source, Step, lower};
use tessera_rules as _;
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{cosine_f32, max_abs_diff};
use tessera_trace::{EntryKind::Forward, Model, Port, Role::Logits};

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

fn entry_of(step: &Step) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { entry, .. } => entry,
        _ => panic!("expected fixed source"),
    }
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn tensor_for(shape: Vec<usize>, vals: Vec<f32>, bf16: bool) -> Tensor {
    if !bf16 {
        return Tensor::f32(shape, vals);
    }
    let bytes: Vec<u8> = vals
        .into_iter()
        .flat_map(|v| f32_to_bf16(v).to_le_bytes())
        .collect();
    Tensor::from_bytes(shape, DType::Bf16, &bytes)
}

fn as_f32(t: &Tensor) -> Vec<f32> {
    if t.dtype() == DType::F32 {
        return t.floats().unwrap().to_vec();
    }
    t.bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| f32::from_bits(u32::from(u16::from_le_bytes([lo, hi])) << 16))
        .collect()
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
            assert_eq!(plan.steps[0].kernel.name(), "situ_act_cuda");
            assert_eq!(entry_of(&plan.steps[0]) == "situ_act_bf16", bf16);
            let base = lower(&g, 0, &[(Rows, 16)], &off).unwrap();
            assert!(
                base.steps
                    .iter()
                    .all(|s| s.kernel.name() != "situ_act_cuda")
            );
            let Some(s) = &gpu else { continue };
            let mk = |off_i: usize| {
                let vals: Vec<f32> = (0..(16 * n as usize))
                    .map(|i| (((i + off_i) % 29) as f32 - 14.0) * 0.25)
                    .collect();
                tensor_for(vec![16, n as usize], vals, bf16)
            };
            let ins = [mk(0), mk(7)];
            let views: Vec<_> = ins.iter().map(Tensor::view).collect();
            let got = open(plan, s).unwrap().run(&views).unwrap();
            let want = open(base, s).unwrap().run(&views).unwrap();
            let (af, bf) = (as_f32(&got[0]), as_f32(&want[0]));
            let (diff, cos) = (max_abs_diff(&af, &bf), cosine_f32(&af, &bf));
            assert!(diff <= 1e-6 && cos > 0.999999, "bf16={bf16} n={n}: {diff}");
        }
    }
}
