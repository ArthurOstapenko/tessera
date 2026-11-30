//! Speculative decoders that draft tokens for a target to verify.

mod batch_dual;
mod batch_spec;
mod dfly_draft;
mod draft_vocab;
#[cfg(test)]
mod draft_vocab_test;
mod dual;
mod mtp_draft;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;
mod spec_len;
mod spec_loop;
mod speculate;
#[cfg(test)]
mod speculate_test;

pub use batch_dual::BatchDFlash;
pub use batch_spec::BatchMtp;
pub use dfly_draft::{DflyDrafter, DflySpeculate};
pub use dual::{DualSelector, DualSpeculate};
pub use mtp_draft::{MtpDrafter, MtpSpeculate};
pub use spec_len::{CostModel, ModeTokens, SpecLen};
pub use speculate::{Drafter, SpecStats, Speculate};
