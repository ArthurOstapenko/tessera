//! Allocation-free bounds tests for `tessera-rules` CUDA kernels.

use crate::picked_bf16;
use crate::resid_gate_norm as rgn_pf;
use crate::resid_gate_small::{self, MAX_ROWS, MAX_WIDTH, MIN_WIDTH, check_bounds};
use crate::trellis_relu2;
use tessera_device::Backend;
use tessera_lower::module::bare_bounds;

#[test]
fn rgn_small_bounds() {
    let check = |r, w| check_bounds(r, w, MAX_ROWS);
    assert!(!check(0, 8192));
    assert!(!check(MAX_ROWS + 1, 8192));
    assert!(!check(1, 0));
    assert!(!check(1, MIN_WIDTH - 8));
    assert!(!check(1, 8192 + 4));
    assert!(!check(1, MAX_WIDTH + 8));
    assert!(check(1, MIN_WIDTH));
    assert!(check(1, 6144));
    assert!(check(1, 8192));
    assert!(check(4, 8192));
    assert!(check(MAX_ROWS, 8192));
    assert!(check(2, 12288));
    assert!(check(4, 16384));
    assert!(check(1, 24576));
    assert!(check(MAX_ROWS, MAX_WIDTH));
}

#[test]
fn rgn_pf_bounds() {
    let check = |r, w| rgn_pf::check_bounds(r, w, rgn_pf::MIN_ROWS, rgn_pf::MAX_ROWS);
    assert!(check(0, 8192).is_none());
    assert!(check(rgn_pf::MIN_ROWS - 1, 8192).is_none());
    assert!(check(rgn_pf::MAX_ROWS + 1, 8192).is_none());
    assert!(check(16, 0).is_none());
    assert!(check(16, 12).is_none());
    assert!(check(16, rgn_pf::MAX_WIDTH + 8).is_none());
    assert!(check(usize::MAX / 4, 8192).is_none());
    assert_eq!(check(rgn_pf::MIN_ROWS, 8), Some(1));
    assert_eq!(check(16, 2560), Some(1));
    assert_eq!(check(16, 4096), Some(1));
    assert_eq!(check(16, 6144), Some(2));
    assert_eq!(check(64, 8192), Some(2));
    assert_eq!(check(rgn_pf::MAX_ROWS, rgn_pf::MAX_WIDTH), Some(2));
}

#[test]
fn knobs_and_bare_bounds() {
    assert!(
        tessera_lower::knob_faults().is_empty(),
        "knob_faults: {:?}",
        tessera_lower::knob_faults()
    );
    for (name, src) in [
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
