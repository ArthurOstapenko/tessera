//! Fused depth attention residual on Metal.

tessera_lower::kernel_module! {
    file = "attn_res.metal",
    base = tessera_kernels::attn_res,
    rule = "attn_res_metal",
    needs = [msl_bfloat],
    names = ["attn_res_metal", "attn_res_metal_n3"],
    entries = ["attn_res_metal_n1", "attn_res_metal_n3"],
    query_bytes = 0,
}
