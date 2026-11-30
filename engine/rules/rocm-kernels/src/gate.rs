//! Fused dual-RMS concat and cross-pass gate on ROCm.

tessera_lower::kernel_module! {
    file = "gate.cu",
    base = tessera_kernels::gate,
    rule = "rocm_gate",
    names = ["rocm_rms_concat", "rocm_gate_norm", "rocm_gate_blend"],
    entries = ["rocm_rms_concat_k", "rocm_gate_norm_k", "rocm_gate_blend_k"],
}
