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
mod spec_loop;
mod speculate;
#[cfg(test)]
mod speculate_test;

pub use batch_dual::BatchDFlash;
pub use batch_spec::BatchMtp;
pub use dfly_draft::{DflyDrafter, DflySpeculate};
pub use dual::{DualSelector, DualSpeculate};
pub use mtp_draft::{MtpDrafter, MtpSpeculate};
pub use spec_len::{CostModel, SpecLen};
pub use speculate::{Drafter, SpecStats, Speculate};
pub use tessera_engine_hooks::adaptive::ModeTokens;
use tessera_engine_hooks::spec_len;

#[doc(hidden)]
#[allow(unused_imports)]
pub mod dfly_host {
    pub use crate::batch_dual::interleave::Work;
    pub use crate::batch_dual::{
        DualCfg, admit_dual_queue, admit_one, dual_ensure_pages, dual_ensure_slot_pages,
        pack_prefill, record_round_timing, run_prefill_taps, step_verified_seq, taps_slice,
    };
    pub use crate::batch_spec::{
        ActiveSeq, Admitted, BatchCore, RoundHost, drive_follow, drive_step, notify_kept,
        queue_request, retire_finished, retire_from, verify_rows,
    };
}
