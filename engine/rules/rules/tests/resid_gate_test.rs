//! Lowering and host parity for fused Ergo residual gate.

use tessera_rules as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Norm, Port, Role, Tensor as TraceTensor, Vector};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
}

fn gate_blend(branch: &TraceTensor, resid: &TraceTensor, w: &TraceTensor) -> TraceTensor {
    let bw = w.act(Act::Sigmoid);
    let rw = bw
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    branch
        .mul_vector(&Vector::of(bw))
        .add(&resid.mul_vector(&Vector::of(rw)))
}

#[test]
fn resid_gate_matches() {
    let width = 32usize;
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, width as u64),
    ]);
    let row = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let vec = Port {
        role: Role::Tokens,
        ty: TensorType::new([Hidden], DType::F32),
    };
    let [branch, resid, w] = m.entry(EntryKind::Forward, [row.clone(), row, vec]);
    let out = gate_blend(&branch, &resid, &w);
    let g = m.finish([(Role::Logits, &out)]);

    let mut noise = Noise(73);
    let b_t = draw(vec![3, width], &mut noise);
    let r_t = draw(vec![3, width], &mut noise);
    let w_t = draw(vec![width], &mut noise);
    let want = run(&g, &[], 0, &[b_t.clone(), r_t.clone(), w_t.clone()]).unwrap();

    for settings in runs() {
        let dev = Device::guess(&settings);
        let plan = lower(&g, 0, &[(Rows, 3)], &dev).unwrap();
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.steps[0].kernel.name(), "resid_gate");
        let mut exe = open(plan, &settings).unwrap();
        let got = exe.run(&[b_t.view(), r_t.view(), w_t.view()]).unwrap();
        assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < 1e-5);
    }
}

fn verify_norm_gate(
    rows: usize,
    width: usize,
    add_pair: bool,
    next_norm: Option<bool>,
    bf16: bool,
) {
    let eps = 1e-6f32;
    let row = Port {
        role: Role::Tokens,
        ty: TensorType::new([Rows, Hidden], DType::F32),
    };
    let vec = Port {
        role: Role::Tokens,
        ty: TensorType::new([Hidden], DType::F32),
    };
    let m = Model::new(vec![
        Dim::bounded(Rows, 8),
        Dim::fixed(Hidden, width as u64),
    ]);
    let mut noise =
        Noise(91 + u64::from(add_pair) * 6 + next_norm.map_or(0, |k| 10 + u64::from(k)));
    let [a, b, nw, resid, w, nw2] = m.entry(
        EntryKind::Forward,
        [row.clone(), row.clone(), vec.clone(), row, vec.clone(), vec],
    );
    let branch = if add_pair {
        a.add(&b).rms_norm(&Norm::of(nw), eps)
    } else {
        a.rms_norm(&Norm::of(nw), eps)
    };
    let x = gate_blend(&branch, &resid, &w);
    let out = match next_norm {
        Some(true) => x.rms_norm(&Norm::of(nw2), eps).add(&x),
        Some(false) => x.rms_norm(&Norm::of(nw2), eps),
        None => x,
    };
    let g = m.finish([(Role::Logits, &out)]);
    let shapes = [
        vec![rows, width],
        vec![rows, width],
        vec![width],
        vec![rows, width],
        vec![width],
        vec![width],
    ];
    let inputs: Vec<Tensor> = shapes.into_iter().map(|s| draw(s, &mut noise)).collect();
    let want = run(&g, &[], 0, &inputs).unwrap();
    let want_name = match (add_pair, next_norm.is_some()) {
        (true, true) => "add_norm_resid_gate_norm",
        (false, true) => "norm_resid_gate_norm",
        (true, false) => "add_norm_resid_gate",
        (false, false) => "norm_resid_gate",
    };
    let cuda_name = match (add_pair, next_norm) {
        (true, Some(true)) => "cuda_add_post_resid_gate_norm_save",
        (true, Some(false)) => "cuda_add_post_resid_gate_norm",
        (false, Some(true)) => "cuda_post_resid_gate_norm_save",
        (false, Some(false)) => "cuda_post_resid_gate_norm",
        (true, None) => "cuda_add_post_resid_gate",
        (false, None) => "cuda_post_resid_gate",
    };
    for settings in runs() {
        let mut dev = Device::guess(&settings);
        if bf16 {
            dev = dev.pinned(Pins::all(BF16_FORM));
        }
        let plan = lower(&g, 0, &[(Rows, rows as u64)], &dev).unwrap();
        if settings.gpu().is_some() {
            assert!(
                plan.steps
                    .iter()
                    .any(|s| s.kernel.name() == want_name || s.kernel.name() == cuda_name),
                "expected {want_name} or {cuda_name} in {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
            assert!(
                !plan.steps.iter().any(|s| s.kernel.name() == "block_norm"),
                "unexpected block_norm in {:?}",
                plan.steps
                    .iter()
                    .map(|s| s.kernel.name())
                    .collect::<Vec<_>>()
            );
        }
        let mut exe = open(plan, &settings).unwrap();
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let got = exe.run(&views).unwrap();
        let tol = if bf16 { 8e-2 } else { 1e-5 };
        assert!(max_abs_diff(got[0].floats().unwrap(), want[0].floats().unwrap()) < tol);
    }
}

#[test]
fn norm_resid_gate_matches() {
    for (rows, width, add_pair, next_norm, bf16) in [
        (3usize, 128usize, false, None, false),
        (3, 1024, true, None, false),
        (1, 8192, false, None, true),
        (3, 8192, true, None, true),
        (3, 128, false, Some(true), false),
        (1, 8192, false, Some(true), true),
        (3, 8192, true, Some(true), true),
        (1, 8192, true, Some(false), true),
    ] {
        verify_norm_gate(rows, width, add_pair, next_norm, bf16);
    }
}
