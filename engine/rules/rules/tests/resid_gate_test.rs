//! Lowering and host parity for fused Ergo residual gate.

use tessera_rules as _;

use tessera_graph::DimName::{Hidden, Rows};
use tessera_graph::{DType, Dim, TensorType};
use tessera_interp::{Tensor, run};
use tessera_lower::{Device, lower};
use tessera_run::open;
use tessera_run_device::testing::runs;
use tessera_testkit::{Noise, max_abs_diff};
use tessera_trace::{Act, EntryKind, Model, Port, Role, Vector};

fn draw(shape: Vec<usize>, noise: &mut Noise) -> Tensor {
    let data = (0..shape.iter().product()).map(|_| noise.draw()).collect();
    Tensor::f32(shape, data)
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
    let b = w.act(Act::Sigmoid);
    let r = b
        .shift(1.0)
        .act(Act::SignedSqrt)
        .mul(&w.act(Act::Softplus).scale(-0.5).act(Act::Exp));
    let out = branch
        .mul_vector(&Vector::of(b))
        .add(&resid.mul_vector(&Vector::of(r)));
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
