//! Fused depth attention residual on ROCm.

use tessera_device as device;

tessera_kernels::attn_res_port!(
    gpu device::Rocm,
    rocm_rule,
    "attn_res_rocm",
    ["warps", "trips", "reg_cache"],
);
