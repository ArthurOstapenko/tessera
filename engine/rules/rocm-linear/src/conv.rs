//! Native ROCm wave32 causal conv1d rule with fused epilogues.

use tessera_attention::hand::{ConvKernels, propose_conv};
use tessera_device::{ROCM_LACKS, rocm_rule};
use tessera_lower::{Draft, GUESS, Source, T, Tree};

const KERNEL: &str = include_str!("conv.cu");

tessera_device::device_module!(rocm_conv_source = Rocm("rocm_conv.kernel", KERNEL));

fn rocm_conv(entry: &'static str) -> Source {
    Source::rocm(rocm_conv_source(), entry)
}

fn conv_entry(taps: usize, dilation: usize) -> Option<&'static str> {
    match (taps, dilation) {
        (4, 1) => Some("rocm_conv_t4_d1"),
        (4, 3) => Some("rocm_conv_t4_d3"),
        _ => None,
    }
}

static ROCM_CONV: ConvKernels = ConvKernels {
    name: "rocm_conv_rows",
    source: rocm_conv,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    group_bytes: 256,
    entry: conv_entry,
    silu: true,
};

fn propose_rocm_conv(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_conv(&ROCM_CONV, tree, at)
}

rocm_rule!("rocm_conv1d", propose_rocm_conv);
