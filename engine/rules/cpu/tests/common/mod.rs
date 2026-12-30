//! Shared helpers for CPU rule parity tests.

use tessera_graph::{DimName, Graph};
use tessera_interp::Tensor;
use tessera_lower::form::Weight;
use tessera_lower::{Device, Pick, Plan, Settings, lower};
use tessera_rule_cases::testing::inputs;
use tessera_testkit::{Noise, max_abs_diff, weights};

/// Host settings on the CPU backend.
pub fn cpu() -> Settings {
    Settings {
        backend: Pick::Cpu,
        ..tessera_run_device::testing::host()
    }
}

/// `g` lowered at `sizes`, with a step from `rule`.
pub fn lowered(g: &Graph, sizes: &[(DimName, u64)], dev: &Device, rule: &str) -> Plan {
    let plan = lower(g, 0, sizes, dev).unwrap();
    let rules: Vec<_> = plan.steps.iter().map(|s| s.rule).collect();
    assert!(rules.contains(&rule), "expected {rule}, got {rules:?}");
    plan
}

/// Runs `plan` opened and in lockstep against `want`.
pub fn both(plan: Plan, ws: &[Weight], ins: &[Tensor], want: &[Tensor], tol: f32, tag: &str) {
    let settings = cpu();
    let feeds: Vec<_> = ins.iter().map(Tensor::view).collect();
    for mut runner in [
        tessera_run::open(plan.clone(), &settings).unwrap(),
        tessera_run_device::testing::lockstep(plan, &settings).unwrap(),
    ] {
        for (at, w) in ws.iter().enumerate() {
            runner.load_weight(at as u32, w).unwrap();
        }
        for (got, w) in runner.run(&feeds).unwrap().iter().zip(want) {
            let off = max_abs_diff(got.floats().unwrap(), w.floats().unwrap());
            assert!(off < tol, "{tag}: off by {off:e}");
        }
    }
}

/// `g` on `dev` with noise feeds matches the interpreter.
pub fn parity(g: &Graph, sizes: &[(DimName, u64)], dev: &Device, rule: &str, seed: u64, tol: f32) {
    let mut noise = Noise(seed);
    let stored = weights(g, &mut noise);
    let ins = inputs(g, sizes, &mut noise);
    let want = tessera_interp::run(g, &stored, 0, &ins).unwrap();
    let plan = lowered(g, sizes, dev, rule);
    let ws: Vec<_> = stored.into_iter().map(Weight::Floats).collect();
    both(plan, &ws, &ins, &want, tol, rule);
}
