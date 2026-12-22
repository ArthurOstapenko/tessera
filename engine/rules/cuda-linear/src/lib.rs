//! CUDA MXFP8 and linear lowering rules.

mod bf16_n256;
#[cfg(test)]
mod bounds_test;
mod gemv_mxfp8;
mod mxfp8_decode;
mod mxfp8_k32;
mod mxfp8_narrow;
pub mod mxfp8_prefill;
mod mxint8_soa;
mod nvfp4;

pub use gemv_mxfp8::match_clamped_relu2;
pub(crate) use tessera_device::{
    MatmulSite, flag, form_bf16 as plain_bf16, match_matmul, match_matmul_with,
    module_text as kernel_text,
};

tessera_kernel_registry::kernel_header!("cuda-linear", "mxfp8_k32_tc.cuh");
tessera_kernel_registry::kernel_header!("cuda-linear", "linear_util.cuh");

/// Included texts for `device_module!` files that use the shared helpers.
pub const LINEAR_UTIL: &[(&str, &str)] = &[("linear_util.cuh", include_str!("linear_util.cuh"))];
/// Included texts for the prefill matmul files.
pub(crate) const PREFILL_UTIL: &[(&str, &str)] = &[
    LINEAR_UTIL[0],
    ("prefill_util.cuh", include_str!("prefill_util.cuh")),
];
