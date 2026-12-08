//! Intel Xe2 SIMD16 causal conv1d rule with fused epilogues.

use tessera_attention::hand::{ConvKernels, propose_conv};
use tessera_lower::{Backend, Draft, GUESS, Source, T, Tree};

const KERNEL: &str = include_str!("conv.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();

static INTEL_CONV: ConvKernels = ConvKernels {
    name: "intel_conv_rows",
    source: |entry| Source::only(Backend::Intel, KERNEL, entry),
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: |taps, dilation| match (taps, dilation) {
        (4, 1) => Some("intel_conv_t4_d1"),
        (4, 3) => Some("intel_conv_t4_d3"),
        _ => None,
    },
    silu: true,
    bias_silu: false,
};

fn propose_intel_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv(&INTEL_CONV, tree, at)
}

tessera_device::device_rule!(INTEL_LACKS, "intel_conv1d", propose_intel_conv);
