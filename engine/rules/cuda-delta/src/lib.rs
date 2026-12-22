//! CUDA Gated DeltaNet, Mamba-2 SSM and conv kernels and rules.

tessera_automod::dir!("src", private, skip = ["tree_wy_vd"]);
pub mod tree_wy_vd;

tessera_lower::kernel_header!("cuda-delta", "delta_tree_wy_common.cuh");

use tessera_device::module_text as kernel_text;
