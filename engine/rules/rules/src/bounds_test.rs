//! Launch bounds of the CUDA texts this crate includes.

use crate::picked_bf16;
use crate::resid_gate_norm as rgn_pf;
use crate::resid_gate_small;
use crate::trellis_relu2;
use tessera_device::Backend;
use tessera_lower::module::bare_bounds;

/// These texts are not modules, so `module::faults` skips them.
#[test]
fn bare_bounds_absent() {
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
