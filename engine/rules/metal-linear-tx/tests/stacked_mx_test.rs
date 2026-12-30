//! Lowering and Metal parity tests for `tessera-metal-linear-tx`.

use tessera_kernels as _;
use tessera_metal_linear as _;
use tessera_metal_linear_tx as _;
use tessera_rule_cases::testing::stacked::{
    mxfp8_prefill_lowers, mxfp8_prefill_parity, stacked_i8_lowers, stacked_i8_parity,
    stacked_mx_matches,
};

#[test]
fn stacked_mx_lowers() {
    mxfp8_prefill_lowers();
    stacked_i8_lowers();
}

#[test]
fn stacked_mx_parity() {
    stacked_mx_matches();
    mxfp8_prefill_parity();
    stacked_i8_parity();
}
