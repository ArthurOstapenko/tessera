//! CUDA kernel files and their rules.

mod attn_res;
#[cfg(test)]
mod bounds_test;
mod gate_down;
mod gate_mm;
mod hc_mix;
mod hc_post;
mod hc_pre;
mod kfly_meld;
mod kit;
mod route;
mod shared_mlp;
mod topk;
pub use hc_post::{hc_inject_i8g_fold, hc_norm_fold};

pub use shared_mlp::{PLAIN_BODIES, SITU_BODIES};

use tessera_cuda_mhc as _;
use tessera_device::module_text as kernel_text;

tessera_lower::kernel_header!("cuda-kernels", "hc_mix/up_mix_q8.cuh");
