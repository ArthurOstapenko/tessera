//! Lowering and parity tests for MXFP4 MoE.

use tessera_kernels as _;
use tessera_metal_linear as _;
use tessera_metal_linear_tx as _;
use tessera_rule_cases::testing::picked::{moe_g17d_select, moe_gu_parity};

#[test]
fn moe_mxfp4_select() {
    moe_g17d_select();
}

#[test]
fn moe_mxfp4_parity() {
    moe_gu_parity();
}
