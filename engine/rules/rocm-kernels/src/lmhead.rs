//! Fused BF16 lm_head, softcap and argmax on ROCm.

tessera_lower::kernel_module! {
    file = "lmhead.cu",
    base = tessera_kernels::lmhead,
    rule = "rocm_lmhead_argmax",
    names = ["rocm_lmhead_part", "rocm_lmhead_fin"],
    entries = ["rocm_lmhead_part", "rocm_lmhead_fin"],
}
