//! CUDA kernel files and their rules.

mod attn_res;
mod gate_mm;
mod topk;

use tessera_device::module_text as kernel_text;
