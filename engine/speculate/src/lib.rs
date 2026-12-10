//! Speculative decoders that draft tokens for a target to verify.

mod batch_dual;
mod batch_spec;
mod beam;
mod dfly_draft;
mod dual;
mod mtp_draft;
mod mtp_headless;
#[cfg(test)]
mod mtp_headless_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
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
pub use tessera_speculate_core::adaptive::ModeTokens;
use tessera_speculate_core::{draft_vocab, spec_len, suffix};

#[doc(hidden)]
pub mod dfly_host {
    pub use crate::batch_dual::round::{
        At, Host, Launched, Packed, Prefill, Res, Round, RoundDraft, RoundEnd, Slot, SlotDraft,
    };
    pub use crate::batch_dual::{
        DualCfg, admit_dual_queue, dual_ensure_pages, dual_ensure_slot_pages, run_prefill_taps,
        taps_slice,
    };
    pub use crate::batch_spec::{ActiveSeq, Admitted, BatchCore, Verified, notify_kept};
}
