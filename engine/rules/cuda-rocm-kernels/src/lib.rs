//! CUDA and ROCm top-k and router rules.

mod route;
mod topk;
#[cfg(test)]
mod topk_test;

pub use route::{cuda_route_source, rocm_route_source};

use tessera_device::{Backend, flatten_for};

fn flatten_cuda(name: &str, kernel: &str) -> &'static str {
    flatten_for(Backend::Cuda, name, kernel)
}
