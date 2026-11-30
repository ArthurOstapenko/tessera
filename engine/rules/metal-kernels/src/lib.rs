//! Metal argmax, attention residual, batched matmul, and convolution kernels.

mod argmax;
mod attn_res;
mod batched_metal;
mod neighbours_metal;

use tessera_lower::module::raw_text as kernel_text;
