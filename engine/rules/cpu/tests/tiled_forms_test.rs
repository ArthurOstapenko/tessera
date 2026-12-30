#[allow(dead_code)]
mod common;

use tessera_cpu as _;

use common::{cpu, parity};
use tessera_graph::{Act, Dim, DimName::Rows};
use tessera_lower::{Device, Pins};
use tessera_rule_cases::testing::inputs;
use tessera_testkit::{Noise, graphs, max_abs_diff, weights};

/// Compiled `cpu_tiled` matches `cpu_dense` across float forms.
#[test]
fn tiled_matches_forms() {
    let settings = cpu();
    let g = graphs::finished(&[Dim::bounded(Rows, 8)], [40, 37], Act::Silu);
    let sizes = [(Rows, 5)];
    let mut noise = Noise(19);
    let stored = weights(&g, &mut noise);
    let ins = inputs(&g, &sizes, &mut noise);
    let feeds: Vec<_> = ins.iter().map(|t| t.view()).collect();
    for name in ["f32", "bf16", "f16", "fp8"] {
        let form = tessera_codegen::form::named(name).unwrap();
        let base = Device::guess(&settings).pinned(Pins::all(form));
        let dense_plan =
            tessera_lower::lower(&g, 0, &sizes, &base.clone().favoring("cpu_dense")).unwrap();
        let tiled_plan = common::lowered(&g, &sizes, &base.favoring("cpu_tiled"), "cpu_tiled");
        let run = |plan| {
            let mut r = tessera_run::open(plan, &settings).unwrap();
            assert_eq!(r.compiled().0, r.compiled().1, "{name}: must compile");
            for (at, w) in stored.iter().enumerate() {
                r.load(at as u32, w.view()).unwrap();
            }
            r.run(&feeds).unwrap().remove(0)
        };
        let want = run(dense_plan);
        let got = run(tiled_plan);
        let off = max_abs_diff(got.floats().unwrap(), want.floats().unwrap());
        assert!(off < 1e-4, "{name}: off by {off:e}");
    }
}

/// CPU row stages after a product match the interpreter.
#[test]
fn cpu_row_stages() {
    let dev = Device::guess(&cpu()).favoring("cpu_tiled");
    for act in [
        Act::GeluTanh,
        Act::Silu,
        Act::Sigmoid,
        Act::Relu,
        Act::Softplus,
        Act::Exp,
        Act::Tanh,
        Act::SignedSqrt,
    ] {
        let g = graphs::finished(&[Dim::bounded(Rows, 4)], [32, 32], act);
        parity(&g, &[(Rows, 3)], &dev, "cpu_tiled", 9, 1e-4);
    }
}
