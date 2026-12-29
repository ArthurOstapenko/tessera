//! Helpers the kernel tests share.
#![allow(dead_code)]
use tessera_gpukit::backend::Backend;
use tessera_graph::{Act, Graph};
use tessera_kernels as _;
use tessera_lower::{Plan, Source, Step};
pub use tessera_rule_cases::testing::live::*;
pub use tessera_rule_cases::testing::*;
use tessera_testkit::graphs::{NormGate, norm_gate};
/// A sigmoid F32 norm gate.
pub fn sig_gate(heads: u64, width: u64, eps: f32, max_rows: u64) -> Graph {
    norm_gate(&NormGate {
        heads,
        width,
        act: Act::Sigmoid,
        eps,
        bf16: false,
        expose_norm: false,
        max_rows,
    })
}
/// Shifts input 0 by `shift` bytes into a new buffer.
pub fn shift_input(plan: &mut Plan, shift: usize) {
    let buf = plan.buffers.len() as u32;
    plan.buffers.push(plan.inputs[0].bytes() + shift);
    if !plan.zones.is_empty() {
        plan.zones.push(0);
    }
    for loc in [&mut plan.inputs[0], &mut plan.steps[0].reads[0]] {
        (loc.buffer, loc.offset) = (buf, shift);
    }
}
/// Fixed source of `step` for `backend`, or empty if made.
pub fn step_text_for(step: &Step, backend: Backend) -> &'static str {
    match step.kernel.source() {
        Source::Fixed { text, .. } => text[backend],
        Source::Made(_) => "",
    }
}
