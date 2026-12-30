//! Metal partial-RoPE tail lowering and parity tests.

use tessera_kernels as _;
use tessera_metal_ds41 as _;
use tessera_rule_cases::testing::metal::metal;
use tessera_rule_cases::testing::rope_tail::{check_lowers, check_parity};

#[test]
fn rope_tail_lowers() {
    check_lowers();
}

#[test]
fn rope_tail_parity() {
    let Some(settings) = metal() else {
        return;
    };
    check_parity(&settings);
}
