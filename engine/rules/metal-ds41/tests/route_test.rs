//! Lowering and Metal parity tests for `metal_ds41_route`.

use tessera_kernels as _;
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::ds41_route::{check_metal_route_lowers, check_metal_route_parity};
use tessera_rule_cases::testing::metal::metal;

#[test]
fn route_lowers() {
    check_metal_route_lowers("metal_ds41_route");
}

#[test]
fn route_parity() {
    let Some(settings) = metal() else {
        return;
    };
    check_metal_route_parity(&settings, "metal_ds41_route");
}
