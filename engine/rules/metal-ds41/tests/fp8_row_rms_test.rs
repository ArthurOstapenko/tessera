//! Packed E4M3 `metal_fp8_row_rms` lowering and Metal parity tests.

use tessera_kernels as _;
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::ds41_fp8_rms::{check_lowers, check_parity};

#[test]
fn fp8_row_rms_lowers() {
    check_lowers();
}

#[test]
fn fp8_row_rms_parity() {
    check_parity();
}
