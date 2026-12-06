//! Launch bounds of the CUDA texts this crate includes.

use crate::kda_ab;
use crate::picked_bf16;
use crate::resid_gate_norm as rgn_pf;
use crate::resid_gate_small;
use crate::trellis_relu2;
use tessera_device::Backend;
use tessera_registry::module::bare_bounds;

/// These texts are not modules, so `module::faults` skips them.
#[test]
fn bare_bounds_absent() {
    for (name, src) in [
        ("kda_ab/kda_ab.cu", kda_ab::SRC),
        ("trellis_relu2/decode.cu", trellis_relu2::MOE_RELU2),
        ("resid_gate_small.cu", resid_gate_small::SRC),
        ("resid_gate_norm.cu", rgn_pf::RGN_PF_SRC),
        ("picked_bf16/decode.cu", picked_bf16::SRC),
    ] {
        assert_eq!(
            bare_bounds(src, Backend::Cuda),
            0,
            "{name} has bare launch bounds"
        );
    }
}

#[test]
fn kda_bounds_reject_wrap() {
    let big = 1usize << 30;
    let over = (u32::MAX as usize) + 1;
    assert!(kda_ab::check_decay_bounds(1, 2048, 128, 128, 2).is_some());
    assert!(kda_ab::check_decay_bounds(32, big, big, 128, 2).is_none());
    assert!(kda_ab::check_decay_bounds(1, over, 128, 128, 2).is_none());
    assert!(kda_ab::check_bfa_bounds(1, 128, 16, 7168).is_some());
    assert!(kda_ab::check_bfa_bounds(8, big, 16, big * 2).is_none());
    assert!(kda_ab::check_bfa_bounds(1, over, 16, 128).is_none());
}
