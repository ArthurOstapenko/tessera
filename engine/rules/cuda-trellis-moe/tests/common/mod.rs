//! Shared decode trellis MoE test helpers and rule-crate registrations.

use tessera_cuda_rocm_trellis as _;
use tessera_device_linear as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_lower::{Device, Plan};
use tessera_rule_cases::testing::trellis::entries;

pub fn plan_entries(plan: &Plan) -> Vec<&'static str> {
    entries(plan, |rule| rule == "picked_trellis_decode")
}

pub fn set_dec(d: &mut Device, ks: &[(&str, u64)]) {
    for &(k, v) in ks {
        d.knobs
            .set(&format!("picked_trellis_decode:{k}"), v)
            .unwrap();
    }
}
