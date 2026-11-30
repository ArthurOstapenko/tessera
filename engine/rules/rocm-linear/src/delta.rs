//! Native ROCm wave32 Gated DeltaNet ragged recurrence rule.

use tessera_attention::hand::{DeltaKernels, propose_delta};
use tessera_device::{ROCM_LACKS, rocm_rule};
use tessera_lower::{Draft, GUESS, Source, T, Tree};

const KERNEL: &str = include_str!("delta.cu");
const THREADS: usize = 128;

tessera_device::device_module!(rocm_delta_source = Rocm("rocm_delta.kernel", KERNEL));

fn rocm_delta(entry: &'static str) -> Source {
    Source::rocm(rocm_delta_source(), entry)
}

static ROCM_DELTA: DeltaKernels = DeltaKernels {
    name: "rocm_delta_rows",
    source: rocm_delta,
    lacks: ROCM_LACKS,
    guess: GUESS * 0.25,
    entries: ["rocm_delta_dec_128", "rocm_delta_128", "rocm_delta_64"],
    groups: [[THREADS, 64], [THREADS, 32]],
};

fn propose_rocm_delta(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose_delta(&ROCM_DELTA, tree, at)
}

rocm_rule!("rocm_delta", propose_rocm_delta);
