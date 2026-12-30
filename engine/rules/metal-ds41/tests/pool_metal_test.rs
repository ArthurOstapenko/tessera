//! Lowering and Metal parity tests for `metal_ds41_pool`.

use tessera_hca as _;
use tessera_kernels as _;
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::ds41_pool::{check_lowering, check_parity};

#[test]
fn pool_lowers() {
    check_lowering();
}

#[test]
fn pool_parity() {
    check_parity();
}
