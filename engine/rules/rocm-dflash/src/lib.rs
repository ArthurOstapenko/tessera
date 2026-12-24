//! ROCm fused DFlash bridge and refine kernels.

mod dflash_bridge;
mod dflash_shortlist;
mod kit;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "rocm_dflash_bridge";
pub use dflash_shortlist::{SHORTLIST_ENTRIES, SHORTLIST_RULE};
pub use kit::ENTRIES;
