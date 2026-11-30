//! CUDA and ROCm argmax, top-k, router, gate and residual rules.

mod argmax;
mod attn_res;
mod gate;
mod lmhead;
mod route;
mod topk;
#[cfg(test)]
mod topk_test;

pub use argmax::rocm_argmax_source;
pub use attn_res::{attn_res_cuda_source, attn_res_rocm_source};
pub use gate::{cuda_gate_source, rocm_gate_source};
pub use route::{cuda_route_source, rocm_route_source};

use tessera_device::{Backend, flatten_for};

fn flatten_cuda(name: &str, kernel: &str) -> &'static str {
    flatten_for(Backend::Cuda, name, kernel)
}
