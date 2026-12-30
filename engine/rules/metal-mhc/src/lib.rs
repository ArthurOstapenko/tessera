//! Metal HyperConn mix, mHC, post, norm-gate and wide-residual kernels.

mod hc_mix_metal;
mod hc_post_metal;
mod mhc_fuse;
mod norm_gate_metal;
mod prp_fast;
mod wide_residual_metal;

use tessera_lower::metal_module;
use tessera_lower::module::included_text as kernel_text;
