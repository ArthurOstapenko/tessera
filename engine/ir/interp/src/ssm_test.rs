use crate::cpu_test::{eval, port};
use crate::*;
use tessera_trace::DType::F32;
use tessera_trace::DimName::*;

#[test]
fn ssm_exact_recurrence() {
    let ports = [
        port([Seqs, Context, Heads, HeadDim], F32),
        port([Seqs, Context, KvHeads, HeadDim], F32),
        port([Seqs, Context, KvHeads, HeadDim], F32),
        port([Seqs, Context, Heads], F32),
        port([Seqs, Context, Heads], F32),
    ];
    let x = Tensor::f32(
        vec![1, 2, 2, 2],
        vec![1.0, 2.0, -1.0, 0.5, 0.5, -1.0, 2.0, 1.0],
    );
    let b = Tensor::f32(vec![1, 2, 1, 2], vec![0.5, -0.25, 0.25, 0.75]);
    let c = Tensor::f32(vec![1, 2, 1, 2], vec![1.0, 0.5, -0.5, 1.0]);
    let dec = Tensor::f32(vec![1, 2, 2], vec![-0.2, -0.5, -0.3, -0.1]);
    let dt = Tensor::f32(vec![1, 2, 2], vec![0.4, 0.6, 0.5, 0.2]);
    let out = eval(ports, &[x, b, c, dec, dt], None, |m, [x, b, c, d, t]| {
        [m.ssm([&x, &b, &c], [&d, &t])]
    })
    .unwrap();
    let g = out[0].floats().unwrap();
    let (s00, s10) = (0.4f32 * 0.5, 0.4f32 * -0.25);
    assert!((g[0] - (s00 * 1.0 + s10 * 0.5)).abs() < 1e-6);
    let da = (-0.3f32).exp();
    let (s01, s11) = (da * s00 + 0.25 * 0.25, da * s10 + 0.25 * 0.75);
    assert!((g[4] - (s01 * -0.5 + s11 * 1.0)).abs() < 1e-6);
}
