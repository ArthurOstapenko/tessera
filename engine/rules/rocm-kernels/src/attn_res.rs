//! Fused depth attention residual on ROCm.

use tessera_device::{Backend, module_text, needs, rocm_rule};
use tessera_kernels::attn_res::{Port, propose};
use tessera_lower::{Draft, T, Tree, kernel_module};

kernel_module!(ATTN_RES = "attn_res.cu");

static PORT: Port = Port {
    backend: tessera_lower::Backend::Rocm,
    names: ["attn_res_rocm", "attn_res_rocm_n3"],
    entries: ["attn_res_n1", "attn_res_n3"],
    query_bytes: 128,
    needs: |bytes, threads| needs(Backend::Rocm, bytes, threads),
    text: || module_text(&ATTN_RES),
};

fn fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, &PORT)
}

rocm_rule!("attn_res_rocm", fused);
