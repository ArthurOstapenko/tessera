//! CUDA and ROCm top-k, router, gate, residual and calibration rules.

mod attn_res;
pub mod calib;
#[cfg(test)]
mod calib_test;
mod rocm_gate;
mod rocm_route;
mod topk;
#[cfg(test)]
mod topk_test;

pub use attn_res::{attn_res_cuda_source, attn_res_rocm_source};
pub use rocm_gate::rocm_gate_source;
pub use rocm_route::{cuda_route_source, rocm_route_source};

use tessera_device::{Backend, flatten_for};

fn flatten_cuda(name: &str, kernel: &str) -> &'static str {
    flatten_for(Backend::Cuda, name, kernel)
}
