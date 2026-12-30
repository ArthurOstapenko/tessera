//! Lowering and parity tests for fused Metal sparse index.

use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::ds41_fused_idx::{
    check_gpu_parity, check_knobs_lowering, check_scratch_lowering,
};
use tessera_rule_cases::testing::metal::metal;

#[test]
fn fused_scratch_lowering() {
    check_scratch_lowering();
}

#[test]
fn fused_gpu_parity() {
    let Some(settings) = metal() else {
        return;
    };
    check_gpu_parity(&settings);
}

#[test]
fn fused_knobs_lowering() {
    check_knobs_lowering();
}
