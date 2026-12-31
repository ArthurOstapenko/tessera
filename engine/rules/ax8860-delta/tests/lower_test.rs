//! Simulator parity and refusal tests for conv and delta.

use tessera_ax8860_axk::testutil::{Parity, bf16_pins, check_ragged_kept as check, device};
use tessera_ax8860_delta as _;
use tessera_graph::Dim;
use tessera_graph::DimName::{Context, Rows, Seqs};
use tessera_interp::Tensor;
use tessera_lower::{Pins, form, lower};
use tessera_testkit::graphs::{
    ConvPost, ConvRows, Decay, DeltaRule, conv_rows, delta, delta_hh, delta_rule,
};

#[test]
fn conv_rules() {
    for (dynamic, dilation, weight, pins, tol) in [
        (false, 1, true, Pins::default(), 1e-4),
        (true, 2, false, bf16_pins(), 0.02),
    ] {
        let spec = ConvRows {
            max_rows: 8,
            width: 20,
            taps: 3,
            dilation,
            dynamic,
            weight,
            post: ConvPost::Plain,
        };
        let port = 1 + usize::from(!weight);
        check(&conv_rows(&spec), port, "ax8860_conv", pins, tol, !dynamic);
    }
}

fn check_delta(decay: Decay, heads: u64, kv_heads: u64, pins: Pins, tol: f64, peek: bool) {
    let spec = DeltaRule {
        seqs: 4,
        context: 8,
        max_rows: Some(8),
        heads,
        kv_heads,
        dk: 16,
        dv: 20,
        decay,
        taps: 0,
    };
    check(&delta_rule(&spec), 5, "ax8860_delta", pins, tol, peek);
}

#[test]
fn delta_ragged_rules() {
    check_delta(Decay::Scalar, 2, 1, Pins::default(), 1e-4, true);
}

#[test]
fn delta_variant_rules() {
    check_delta(Decay::Vector, 4, 2, bf16_pins(), 0.03, false);
    let gh = delta_hh(4, [2, 1, 16, 20], 2, false);
    check(&gh, 5, "ax8860_delta", bf16_pins(), 0.03, false);
    let gt = delta_hh(4, [2, 1, 16, 20], 2, true);
    assert!(lower(&gt, 0, &[(Rows, 2)], &device(Pins::default())).is_err());
}

#[test]
fn delta_forward_rules() {
    let dims = [Dim::fixed(Seqs, 1), Dim::bounded(Context, 32)];
    let gf = delta(&dims, [4, 2, 128]);
    let mut pf = Parity::new(&gf, bf16_pins());
    for n in [16u64, 4] {
        let mut ins = pf.inputs(&[(Context, n)]);
        for (i, f) in [(1, 0.1f32), (3, -0.2), (4, 0.2)] {
            let v = ins[i].floats().unwrap().iter().map(|x| x.abs() * f);
            ins[i] = Tensor::f32(ins[i].shape.clone(), v.collect());
        }
        assert!(pf.step(&[(Context, n)], &ins, &["ax8860_conv", "ax8860_delta"]) < 0.03);
    }
    let f16 = device(Pins::all(form::named("f16").unwrap()));
    assert!(lower(&gf, 0, &[(Context, 4)], &f16).is_err());
}
