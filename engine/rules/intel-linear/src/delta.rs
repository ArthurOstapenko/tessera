//! Intel Xe2 SIMD16 Gated DeltaNet ragged recurrence rule.

use tessera_attention::hand::{DeltaKernels, propose_delta};
use tessera_lower::{Backend, Draft, GUESS, Source, T, Tree};

const KERNEL: &str = include_str!("delta.kernel");
const INTEL_LACKS: &[Backend] = Backend::Intel.others();
const THREADS: usize = 128;

fn intel_delta(entry: &'static str) -> Source {
    Source::only(Backend::Intel, KERNEL, entry)
}

static INTEL_DELTA: DeltaKernels = DeltaKernels {
    name: "intel_delta_rows",
    source: intel_delta,
    lacks: INTEL_LACKS,
    guess: GUESS * 0.25,
    entries: ["intel_delta_dec_128", "intel_delta_128", "intel_delta_64"],
    groups: [[THREADS, 32], [THREADS, 32]],
};

fn propose_intel_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta(&INTEL_DELTA, tree, at)
}

tessera_device::device_rule!(INTEL_LACKS, "intel_delta", propose_intel_delta);
