//! Metal argmax, attention residual, batched matmul, convolution and rope kernels.

mod argmax;
mod attn_res;
mod batched;
mod dflash_bridge_metal;
mod flash_metal;
mod neighbours;
mod rope;
mod route;
mod ssm_metal;

use tessera_lower::module::included_text as kernel_text;

/// Metal fused DFlash bridge rule name.
pub const BRIDGE_RULE: &str = "metal_dflash_bridge";
pub use tessera_composites::dflash_bridge::METAL_ENTRIES as BRIDGE_ENTRIES;
pub(crate) use tessera_lower::metal_module;
