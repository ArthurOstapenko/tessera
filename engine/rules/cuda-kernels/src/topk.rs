//! Split-width radix top-k for wide rows on CUDA.

tessera_lower::kernel_module! {
    file = "topk.cu",
    base = tessera_kernels::topk,
    rule = "fast_top_k",
    names = ["fast_top_k_hist", "fast_top_k_filter", "fast_top_k", "fast_top_k_row"],
    entries = [
        "tessera_topk_hist",
        "tessera_topk_filter",
        "tessera_topk_finish",
        "tessera_topk_row",
    ],
}
