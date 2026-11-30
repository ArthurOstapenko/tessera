//! Fused depth attention residual on CUDA.

use tessera_device::{Backend, cuda_rule, module_text, needs};
use tessera_kernels::attn_res::{Port, propose};
use tessera_lower::{Draft, T, Tree, kernel_module};

kernel_module!(ATTN_RES = "attn_res.cu");

static PORT: Port = Port {
    backend: tessera_lower::Backend::Cuda,
    names: ["attn_res_cuda", "attn_res_cuda_n3"],
    entries: ["attn_res_n1", "attn_res_n3"],
    query_bytes: 128,
    needs: |bytes, threads| needs(Backend::Cuda, bytes, threads),
    text: || module_text(&ATTN_RES),
};

fn fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, &PORT)
}

cuda_rule!("attn_res_cuda", fused);
