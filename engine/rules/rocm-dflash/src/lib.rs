//! ROCm fused DFlash bridge, refine, Markov, and shortlist kernels.

mod dflash_bridge;
mod dflash_markov;
mod dflash_shortlist;
mod kit;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "rocm_dflash_bridge";
pub use dflash_markov::{MARKOV_ENTRIES, MARKOV_RULE};
pub use dflash_shortlist::{SHORTLIST_ENTRIES, SHORTLIST_RULE};
pub use kit::ENTRIES;
