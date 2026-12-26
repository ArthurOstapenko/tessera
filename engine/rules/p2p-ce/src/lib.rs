//! Copy-Engine DMA collectives, pluggable wire codecs and grid sums.

mod ce;
#[cfg(test)]
mod ce_test;
pub mod grid;
mod sm_i8;
pub mod sums;
#[cfg(test)]
mod sums_test;
mod wire;

/// Shared FP4 E2M1 and FWHT-16 wire codec source.
pub const FP4_CODEC: &str = include_str!("fp4_codec.kernel");

pub use ce::{CeConfig, DEFAULT_MIN_BYTES, P2pCe};
pub use sm_i8::P2pSmI8;
