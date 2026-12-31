//! A plan of kernel launches, with its slots and hazards.

#![allow(
    clippy::len_without_is_empty,
    reason = "the workspace dead code check removes unused is_empty"
)]

mod abi;
pub mod assign;
mod body;
mod extent;
pub mod fp4_shadow;
pub mod hazard;
mod hazard_index;
mod kernel;
#[cfg(test)]
mod kernel_test;
pub mod mx4_kn;
pub mod order;
pub mod paging;
#[cfg(test)]
mod paging_test;
pub mod phase;
mod plan;
#[cfg(test)]
mod plan_test;
pub mod schedule;
pub mod selected;
pub mod strip;
#[cfg(test)]
mod strip_test;

pub use abi::{
    Arg, Fp4ShadowArg, Launch, ShadowFormat, Shape, SignSide, Source, ToArg, define_prefix,
    prefixed,
};
pub use body::{GUESS, small, source};
pub use extent::Extent;
pub use kernel::{
    COMMIT, Collective, Crossing, Keeping, Kernel, KernelRef, KeyPart, L2Policy, Lanes, Needs,
    PEEK, Resident, Ring, RowPlan, SourceKey, kernel_identity, load_key, source_key,
};
pub use order::{peak, schedule, schedule_phased, schedule_waves, strip_l2};
pub use plan::{
    KeptInfo, Loaded, Output, Plan, Scratch, Share, Slot, Step, WeightShare, pack_shape, slot_span,
};
pub use selected::{
    Home, Op, QSA_SCREEN_TAG, SWA_LOAD_RULE, SWA_SAVE_RULE, Selected, Val, Value, qsa_screen_kept,
};
pub use tessera_codegen::{form, guards, prelude};
