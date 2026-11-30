//! Fused depth attention residual on Metal.

use tessera_lower::{Backend, Needs};

tessera_kernels::attn_res_port! {
    file = "attn_res.metal",
    text = |m| m.text,
    rule = tessera_lower::rule,
    name = "attn_res_metal",
    entries = ["attn_res_metal_n1", "attn_res_metal_n3"],
    knobs = ["warps", "trips"],
    query_bytes = 0,
    needs = |group_bytes, group_threads| Needs {
        lanes: 32,
        group_bytes,
        group_threads,
        compiler: true,
        msl_bfloat: true,
        lacks: Backend::Metal.others(),
        ..Needs::default()
    },
}
