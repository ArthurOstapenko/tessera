//! Links every rule crate. Use `use rules as _;`.

use tessera_attention as _;
use tessera_cpu as _;
use tessera_cuda_attention as _;
use tessera_cuda_dflash as _;
use tessera_cuda_head as _;
use tessera_cuda_int8 as _;
use tessera_cuda_kernels as _;
use tessera_cuda_linear as _;
use tessera_cuda_nvfp4 as _;
use tessera_cuda_relu2 as _;
use tessera_cuda_rocm_attention as _;
use tessera_cuda_rocm_trellis as _;
use tessera_cuda_sage as _;
use tessera_device_linear as _;
use tessera_hca as _;
use tessera_intel_linear as _;
use tessera_intel_trellis as _;
use tessera_kernels as _;
use tessera_linear as _;
pub(crate) use tessera_lower::plan_target;
use tessera_metal_attention as _;
use tessera_metal_kernels as _;
use tessera_metal_linear as _;
use tessera_rocm_kernels as _;
use tessera_rocm_linear as _;
use tessera_tree_attn as _;
use tessera_tree_kda as _;

mod bf16_multi;
mod gdn_ab;
mod hadamard_scale;
mod hc;
mod kda_ab;
mod kv_norm_scatter;
mod near_bf16;
mod picked_bf16;
mod resid_gate;
mod resid_gate_norm;
mod resid_gate_small;
mod rms_gather_mix;
mod rms_scale_mix;

#[cfg(test)]
mod bounds_test;
