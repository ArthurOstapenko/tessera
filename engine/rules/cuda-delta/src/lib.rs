//! CUDA Gated DeltaNet and Mamba-2 SSM kernels and rules.

#[cfg(test)]
mod bounds_test;
pub mod delta;
mod delta_tree_wy;
mod fast_delta;
pub mod kit;
pub mod tree_wy_vd;

tessera_lower::kernel_header!("cuda-delta", "delta_tree_wy_common.cuh");

use tessera_device::module_text as kernel_text;
