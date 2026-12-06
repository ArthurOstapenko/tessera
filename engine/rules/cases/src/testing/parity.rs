//! Parity of one plan against the interpreter, for hand-written tests.

use tessera_interp::Tensor;
use tessera_lower::{Limits, Plan, Platform, Settings};
use tessera_run::open;
use tessera_testkit::max_abs_diff;

/// A CUDA platform at `arch` for cost-based lowering tests.
pub fn cuda_gpu(arch: &str) -> Platform {
    Platform {
        backend: "cuda".into(),
        arch: arch.into(),
        name: "Test GPU".into(),
        units: 128,
        bandwidth: 1e12,
        ..Platform::assumed(Limits::assumed())
    }
}

/// The kernel name of each step.
pub fn names(plan: &Plan) -> Vec<&'static str> {
    plan.steps.iter().map(|s| s.kernel.name()).collect()
}

/// The largest output gap to `want`. Indices must match.
pub fn gap(
    plan: Plan,
    settings: &Settings,
    weights: &[Tensor],
    inputs: &[Tensor],
    want: &[Tensor],
) -> f32 {
    let mut runner = open(plan, settings).unwrap();
    for (i, w) in weights.iter().enumerate() {
        runner.load(i as u32, w.view()).unwrap();
    }
    let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
    let got = runner.run(&views).unwrap();
    assert_eq!(got.len(), want.len(), "output count");
    let mut worst = 0.0f32;
    for (g_out, w_out) in got.iter().zip(want) {
        let diff = match (g_out.indices(), w_out.indices()) {
            (Ok(a), Ok(b)) if a == b => 0.0,
            (Ok(_), Ok(_)) => f32::INFINITY,
            _ => max_abs_diff(g_out.floats().unwrap(), w_out.floats().unwrap()),
        };
        if diff.is_nan() || diff > worst {
            worst = diff;
        }
    }
    worst
}
