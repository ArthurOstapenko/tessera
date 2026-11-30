//! Fused depth attention residual on CUDA.

use tessera_device as device;

tessera_kernels::attn_res_port!(
    gpu device::Cuda,
    cuda_rule,
    "attn_res_cuda",
    ["warps", "trips", "reg_cache", "min_groups"],
);
