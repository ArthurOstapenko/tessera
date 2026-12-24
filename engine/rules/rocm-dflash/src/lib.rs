//! ROCm fused DFlash bridge and refine kernels.

mod dflash_bridge;
mod kit;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "rocm_dflash_bridge";
pub use kit::ENTRIES;
