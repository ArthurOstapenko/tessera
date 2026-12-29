//! Checks on crafted inputs, outside the JSON case format.
mod common;
use common::{assert_close, cuda, exec, smlp};
use tessera_cuda_attention as _;
use tessera_cuda_int8 as _;
use tessera_cuda_kernels as _;
use tessera_cuda_mx4 as _;
use tessera_cuda_smlp as _;
use tessera_graph::DimName::Rows;
use tessera_interp::{Tensor, run};
use tessera_linear as _;
use tessera_lower::form::named;
use tessera_lower::{Device, Pins, lower};
use tessera_rocm_kernels as _;
use tessera_testkit::graphs::MlpPart;
/// A huge input times a block scale stays finite.
#[test]
fn smlp_finite_range() {
    let Some(s) = cuda() else { return };
    for (form, x_bits, w) in [
        ("mxfp8", 0x7c00_0000u32, 1.0f32),
        ("int4_g32", 0x7e80_0000, 0.5),
    ] {
        let form = named(form).expect("a weight form");
        let dev = Device::guess(&s).pinned(Pins::all(form));
        use MlpPart::{Down, Swiglu};
        for (part, residual) in [(Swiglu, false), (Down, false), (Down, true)] {
            let g = smlp(part, 32, 2, residual);
            let mut x = vec![0.0f32; 32];
            let one = if part == Swiglu { 1.0 } else { 0.0 };
            (x[0], x[1]) = (f32::from_bits(x_bits), one);
            let mut ins = vec![Tensor::f32(vec![1, 32], x)];
            let mut ws = Vec::new();
            if part == MlpPart::Swiglu {
                let (mut wg, mut wu) = (vec![0.0f32; 64], vec![0.0f32; 64]);
                (wg[0], wg[33], wu[1], wu[32]) = (w, 1.0, 1.0, w);
                ws.extend([wg, wu]);
            } else {
                let mut wd = vec![0.0f32; 64];
                (wd[0], wd[32]) = (w, -w);
                ws.push(wd);
                ins.push(Tensor::f32(vec![1, 1], vec![1.0]));
                if residual {
                    ins.push(Tensor::f32(vec![1, 2], vec![0.0, 0.0]));
                }
            }
            let ws: Vec<Tensor> = ws
                .iter()
                .map(|v| Tensor::f32(vec![2, 32], form.roundtrip(v)))
                .collect();
            let want = run(&g, &ws, 0, &ins).unwrap();
            let plan = lower(&g, 0, &[(Rows, 1)], &dev).unwrap();
            assert_eq!(plan.steps.len(), 1, "{part:?}");
            let got = exec(plan, &ws, &ins, &s);
            let (gf, wf) = (got[0].floats().unwrap(), want[0].floats().unwrap());
            assert_close(gf, wf, 1e-5, &format!("{part:?}"));
        }
    }
}
