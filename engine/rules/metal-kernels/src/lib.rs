//! Metal argmax, attention residual, batched matmul, and convolution kernels.

mod argmax;
mod attn_res;
mod batched;
mod neighbours;

use tessera_lower::module::included_text as kernel_text;
