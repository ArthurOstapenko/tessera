//! Crafted checks for `cuda_hc_post_norm_inject` outside the JSON case format.

mod common;

use common::{exec, gb10_host, live_runs, to_f32, typed};
use std::slice::from_ref;
use tessera_cuda_kernels as _;
use tessera_gpukit::backend::Backend;
use tessera_graph::{DType, DimName::Rows, Graph};
use tessera_interp::{Tensor, run};
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::form::BF16_FORM;
use tessera_lower::{Device, Pins, Settings, lower};
use tessera_testkit::graphs::{HcInject, HcPost, hc_post};
use tessera_testkit::{Noise, max_abs_diff};

const PNI: &str = "cuda_hc_post_norm_inject";

fn g_inj(hc: u64, hidden: u64, bf16: bool, n: u64, wb: bool, s1: f32, s2: f32) -> Graph {
    hc_post(&HcPost {
        hc,
        hidden,
        bf16,
        swap_add: false,
        swap_mul: false,
        gated: false,
        norm: true,
        export_mul: false,
        export_rms: false,
        max_rows: u64::MAX,
        inject: Some(HcInject {
            n_inj: n,
            bf16_weight: wb,
            s1: Some(s1),
            s2: Some(s2),
            export_mid: false,
            export_hn: false,
        }),
    })
}

fn mk(sh: &[usize], dt: DType, sc: f32, rng: &mut Noise) -> Tensor {
    let vals = (0..sh.iter().product()).map(|_| rng.draw() * sc).collect();
    typed(sh.to_vec(), dt, vals)
}

/// Non-finite pre/post scales decline the fused inject kernel.
#[test]
fn nonfinite_scale_declines() {
    let pins = Pins::default()
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .pin("w_inj", BF16_FORM);
    let dev = Device::guess(&Settings::default())
        .pinned(pins)
        .on(gb10_host());
    for (s1, s2) in [(f32::NAN, 2.0), (0.25, f32::INFINITY)] {
        let g = g_inj(4, 2560, true, 4, true, s1, s2);
        let p = lower(&g, 0, &[(Rows, 64)], &dev).unwrap();
        assert!(p.steps.iter().all(|x| x.rule != PNI));
    }
}

/// Extreme 1e20f pre-scale stability for fast and wide paths.
#[test]
fn prescale_stability() {
    let Some(s) = live_runs(Backend::Cuda) else {
        return;
    };
    let mut rng = Noise(4242);
    let dev = Device::guess(&s).pinned(Pins::default().pin("w_inj", BF16_FORM));
    for h in [2560usize, 3072usize] {
        let (kd, hu) = (4 * h, h as u64);
        let g = g_inj(4, hu, false, 4, true, 0.25, 2.0);
        let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
        assert_eq!(p.steps[0].rule, PNI);
        let w = mk(&[4, kd], DType::Bf16, (kd as f32).sqrt().recip(), &mut rng);
        let b = [
            mk(&[33, 4, h], DType::F32, 0.5, &mut rng),
            mk(&[33, h], DType::F32, 0.5, &mut rng),
            mk(&[33, 4], DType::F32, 0.5, &mut rng),
            mk(&[kd], DType::F32, 0.5, &mut rng),
        ];
        let up = |t: &Tensor| {
            Tensor::f32(
                t.shape.to_vec(),
                to_f32(t).iter().map(|x| x * 1e20).collect(),
            )
        };
        let big = [up(&b[0]), up(&b[1]), b[2].clone(), b[3].clone()];
        let wf = Tensor::f32(w.shape.to_vec(), to_f32(&w));
        let want = run(&g_inj(4, hu, false, 4, false, 0.25, 2.0), &[wf], 0, &b).unwrap();
        let outs = exec(p, from_ref(&w), &big, &s);
        for (i, (go, wo)) in outs.iter().zip(&want).take(2).enumerate() {
            let (gv, wv) = (to_f32(go), wo.floats().unwrap());
            assert!(gv.iter().all(|v| v.is_finite()) && max_abs_diff(&gv, wv) <= [5e-4, 5e-3][i]);
        }
    }
}

/// BF16 RNE tie-to-even, saturation, and pinned intermediate rounding.
#[test]
fn bf16_rne_and_sat() {
    let Some(s) = live_runs(Backend::Cuda) else {
        return;
    };
    let mut rng = Noise(4242);
    let pins = Pins::default()
        .activations(BF16_FORM)
        .outputs(BF16_FORM)
        .pin("w_inj", BF16_FORM);
    let dev = Device::guess(&s).pinned(pins);
    let g = g_inj(2, 16, false, 2, true, 0.5, 2.0);
    let (w, mut hv) = (
        mk(&[2, 32], DType::Bf16, 0.25, &mut rng),
        vec![1.0f32; 33 * 32],
    );
    (hv[0], hv[1], hv[2]) = (1.0 + 1.0 / 256.0, 1.0 + 3.0 / 256.0, 3.4e38);
    let z = |sh: &[usize]| Tensor::f32(sh.to_vec(), vec![0.0; sh.iter().product()]);
    let x = [
        Tensor::f32(vec![33, 2, 16], hv),
        z(&[33, 16]),
        z(&[33, 2]),
        z(&[32]),
    ];
    let p = lower(&g, 0, &[(Rows, 33)], &dev).unwrap();
    let pp = lower(&g, 0, &[(Rows, 33)], &dev.without(PNI)).unwrap();
    let got = exec(p, from_ref(&w), &x, &s);
    let gp = exec(pp, from_ref(&w), &x, &s);
    let (hyp, g0, p0) = (to_f32(&got[2]), to_f32(&got[0]), to_f32(&gp[0]));
    assert_eq!((hyp[0], hyp[1]), (1.0, 1.015_625));
    assert!(hyp[2].is_infinite() && hyp[2].is_sign_positive() && max_abs_diff(&g0, &p0) <= 2e-2);
}
