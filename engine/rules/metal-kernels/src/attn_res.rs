//! Fused depth attention residual on Metal.

use tessera_kernels::attn_res::{Port, THREADS, propose};
use tessera_lower::{Backend, Draft, Needs, Source, T, Tree, kernel_module};

kernel_module!(ATTN_RES = "attn_res.metal");

static PORT: Port = Port {
    names: ["attn_res_metal", "attn_res_metal_n3"],
    entries: ["attn_res_metal_n1", "attn_res_metal_n3"],
    group_bytes: [1188, 3492],
    needs: |group_bytes| Needs {
        lanes: 32,
        group_bytes,
        group_threads: THREADS,
        compiler: true,
        msl_bfloat: true,
        lacks: &[Backend::Cuda, Backend::Rocm],
        ..Needs::default()
    },
    source: |entry| Source::metal(ATTN_RES.text, entry),
};

fn fused(tree: &Tree, at: T) -> Option<Vec<Draft>> {
    propose(tree, at, &PORT)
}

tessera_lower::rule!("attn_res_metal", fused);
