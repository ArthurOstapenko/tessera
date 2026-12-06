//! CUDA fused DFlash bridge, refine, and selector kernels.

#[cfg(test)]
mod bounds_test;
mod dflash_bridge;
mod kit;

/// Lowering rule name registered by this crate.
pub const RULE: &str = "cuda_dflash_bridge";
pub use kit::ENTRIES;

use tessera_device::module_text as kernel_text;
