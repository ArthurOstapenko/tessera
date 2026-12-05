//! JSON lowering cases under `tests/cases` for `tessera-cuda-kernels`.

use tessera_cuda_kernels as _;
use tessera_kernels as _;
use tessera_linear as _;
use tessera_rocm_kernels as _;

const KERNELS: &[&str] = &[
    "attn_res_cuda",
    "attn_res_rocm",
    "cuda_gate",
    "cuda_gate_down_mxfp8",
    "cuda_hc_down_inject",
    "cuda_hc_post",
    "cuda_hc_post_norm",
    "cuda_hc_post_norm_inject",
    "cuda_hc_up_mix",
    "cuda_mm_bf16_narrow",
    "cuda_route",
    "fast_top_k",
    "norm_gate_cuda",
    "rocm_gate",
    "rocm_route",
    "shared_down_scaled_cuda",
    "shared_swiglu_cuda",
];

#[test]
fn cuda_kernels_cases_match() {
    let cases_dir = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases"));
    tessera_rule_cases::testing::check_dir(cases_dir, KERNELS);
}
