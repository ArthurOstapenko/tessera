//! Fused depth attention residual on CUDA.

tessera_lower::kernel_module! {
    file = "attn_res.cu",
    base = tessera_kernels::attn_res,
    rule = "attn_res_cuda",
    names = ["attn_res_cuda", "attn_res_cuda_n3"],
    entries = ["attn_res_n1", "attn_res_n3"],
    query_bytes = 128,
}
