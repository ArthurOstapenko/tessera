//! Device-accelerated trellis MMA, streaming decode GEMV, and small-batch matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub(crate) mod mm;
mod stacked;
mod trellis;

pub(crate) use epi::{io_defs, trip};
pub use gemv::rocm_gemv_source;
pub use mm::mm_draft;
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};
pub use trellis::{PrepCfg, TrellisMma, TrellisReduce, plan_trellis_pre, rocm_dense_pick};

/// Files that kernels here and in ROCm crates include.
pub const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
const WARPS: usize = 8;
