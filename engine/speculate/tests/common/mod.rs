#![allow(dead_code)]
//! Helpers for speculative decoding tests.

pub use tessera_engine::testing::*;
use tessera_graph::Graph;
use tessera_models::{mla, mtp};
pub use tessera_speculate_cases::testing::*;

/// Two-slot indexed MLA target and MTP graphs.
pub fn ssd_pair(ctx: usize) -> (Graph, Graph) {
    let mut c = mla_cfg(true, 512);
    (c.stack.vocab, c.stack.max_seqs, c.stack.max_context) = (128, 2, ctx as u64);
    let m = mtp::config(&c, true);
    (mla::stepper::<mla::Moe>(&c), mtp::stepper::<mla::Moe>(&m))
}

/// Prompt `b` evicts prompt `a` to SSD.
pub fn spill_prompts(page: usize) -> (Vec<u32>, Vec<u32>) {
    let a = (0..(page * 2 + 3) as u32).map(|i| (i * 5 + 1) % 64);
    let b = (0..(page * 2 + 5) as u32).map(|i| (i * 11 + 65) % 128);
    (a.collect(), b.collect())
}
