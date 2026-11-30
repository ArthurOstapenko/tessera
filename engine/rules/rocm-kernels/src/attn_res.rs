//! Fused depth attention residual on ROCm.

use tessera_device::{Backend, module_source, needs, rocm_rule};
use tessera_kernels::attn_res::{Port, THREADS, propose};
use tessera_lower::{Draft, T, Tree, kernel_module};

kernel_module!(ATTN_RES = "attn_res.cu");

static PORT: Port = Port {
    names: ["attn_res_rocm", "attn_res_rocm_n3"],
    entries: ["attn_res_n1", "attn_res_n3"],
    group_bytes: [1316, 3876],
    needs: |bytes| needs(Backend::Rocm, bytes, THREADS),
    source: |entry| module_source(&ATTN_RES, entry),
};

fn fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, &PORT)
}

rocm_rule!("attn_res_rocm", fused);
