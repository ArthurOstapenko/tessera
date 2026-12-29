//! Shared decode trellis MoE test helpers and rule-crate registrations.
use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_graph::Graph;
use tessera_interp::Tensor;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Device, Plan, Settings};
use tessera_rule_cases::testing::trellis::{MoeFix, entries, first_out, low, set_knobs};
use tessera_run::open;
pub fn plan_entries(plan: &Plan) -> Vec<&'static str> {
    entries(plan, |rule| rule == "picked_trellis_decode")
}
/// Sets each `knob=value` of `ks` on the decode rule.
pub fn set_dec(d: &mut Device, ks: &str) {
    set_knobs(d, "picked_trellis_decode", ks.split_whitespace());
}
/// Runs `fix` on `x` through a decode plan of `g`.
pub fn run_dec(
    g: &Graph,
    dev: &Device,
    at: &Settings,
    fix: &MoeFix,
    x: &[Tensor],
    tag: &str,
) -> Vec<f32> {
    let plan = low(g, x[0].shape[0] as u64, dev);
    assert!(!plan_entries(&plan).is_empty(), "{tag}");
    let mut runner = open(plan, at).unwrap();
    fix.load_into(&mut *runner);
    first_out(&mut *runner, x)
}
