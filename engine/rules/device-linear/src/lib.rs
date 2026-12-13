//! CUDA and ROCm dense, GEMV, stacked and grouped matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub mod grouped;
pub(crate) mod mm;
mod stacked;

pub use epi::{gemv_launch, gemv_load_for};
pub(crate) use epi::{io_defs, one_launch, trip};
pub use gemv::{gemv_epi, rocm_gemv_source};
pub use mm::mm_draft;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
pub(crate) use tessera_linear::plan_target;

/// Files that kernels here and in ROCm crates include.
pub const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
const WARPS: usize = 8;
