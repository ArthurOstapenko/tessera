//! Builds AX8860P kernels from `.axk` files for lowering rules.

mod kernel;
mod source;
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;

pub use kernel::{AxKernel, KeptKernel, KeptOut, LACKS, fp32_flag, is_bf16, pick_cores};
pub use source::{Axk, Const};

/// Shared `.axk` integer id helpers (`include "ids.axk"`).
pub const IDS_AXK: &str = include_str!("ids.axk");
