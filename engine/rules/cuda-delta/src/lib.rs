//! CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels and rules.

#[cfg(test)]
mod bounds_test;
mod cuda_conv;
mod delta;
mod delta_hh;
mod delta_hh_co;
mod delta_tree_wy;
mod fast_delta;
mod kit;
pub mod tree_wy_vd;

tessera_lower::kernel_header!("cuda-delta", "delta_tree_wy_common.cuh");

use tessera_device::module_text as kernel_text;
