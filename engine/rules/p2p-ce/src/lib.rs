//! Copy-Engine DMA collectives and pluggable wire codecs.

mod ce;
#[cfg(test)]
mod ce_test;
mod wire;

pub use ce::{CeConfig, DEFAULT_MIN_BYTES, P2pCe};
