//! CUDA fused DFlash bridge, refine, and selector kernels.

#[cfg(test)]
mod bounds_test;
mod dflash_bridge;
mod dflash_markov;
mod dflash_shortlist;
mod kimi_attn_res;
mod kit;
mod markov_match;
pub mod mxfp8_verify;
mod shortlist_match;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "cuda_dflash_bridge";
pub use dflash_markov::{MARKOV_ENTRIES, MARKOV_RULE};
pub use dflash_shortlist::{SHORTLIST_ENTRIES, SHORTLIST_RULE};
pub use kit::ENTRIES;

use tessera_device::module_text as kernel_text;
