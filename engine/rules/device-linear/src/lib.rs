//! CUDA and ROCm dense and GEMV matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
pub mod gemv;
pub(crate) mod mm;
pub mod picked_group;

pub(crate) use epi::io_defs;
pub use epi::{one_launch, trip};
pub use mm::mm_draft;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
pub(crate) use tessera_linear::plan_target;

/// Files that kernels here and in ROCm crates include.
pub const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
/// Shared Blackwell 128x128 MXFP8 carry-over, MMA, and epilogue helpers.
pub const MX8_128_OPS: (&str, &str) = ("mx8_128_ops.cuh", include_str!("mm/mx8_128_ops.cuh"));
const WARPS: usize = 8;

const ROCMFPX: [&str; 3] = ["rocmfp4", "rocmfp4_fast", "rocmfp2"];

pub(crate) fn rocmfpx_idx(name: &str) -> Option<usize> {
    ROCMFPX.iter().position(|&n| n == name)
}

pub(crate) fn rocmfpx_code(
    f: &dyn tessera_lower::form::Load,
    d: &'static str,
) -> Option<(&'static str, usize)> {
    rocmfpx_idx(f.name()).map(|i| (d, i + 1))
}

pub(crate) fn rocmfpx_mm_name(is_i4: bool, sk: bool, f: &str, fb: &'static str) -> &'static str {
    const N: [[&str; 2]; 3] = [
        ["fast_mm_rocmfp4", "fast_mm_rocmfp4_sk"],
        ["fast_mm_rocmfp4_fast", "fast_mm_rocmfp4_fast_sk"],
        ["fast_mm_rocmfp2", "fast_mm_rocmfp2_sk"],
    ];
    if is_i4 {
        rocmfpx_idx(f).map_or(fb, |i| N[i][usize::from(sk)])
    } else {
        fb
    }
}
