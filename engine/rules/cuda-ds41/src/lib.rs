//! CUDA Blackwell rules for DeepSeek-V4.1 pooling and attention.

use tessera_cuda_attention::MLA_COMMON_CUH;

pub(crate) const LOCAL: &[(&str, &str)] = &[("mla_common.cuh", MLA_COMMON_CUH)];

mod attend;
mod pool;
mod stacked_mx8;
