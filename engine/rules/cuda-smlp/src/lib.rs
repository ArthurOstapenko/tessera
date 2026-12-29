//! CUDA SharedMlp kernel file and its rules.

#[cfg(test)]
mod bounds_test;
mod shared_mlp;

pub use shared_mlp::{PLAIN_BODIES, SITU_BODIES};

use tessera_device::module_text as kernel_text;
