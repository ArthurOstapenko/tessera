//! Device-accelerated trellis MMA, streaming decode GEMV, and small-batch matmul rules.

#[cfg(test)]
mod device_test;
mod epi;
mod gemv;
pub(crate) mod mm;
#[cfg(test)]
mod rocm_test;
mod stacked;
mod trellis;

pub(crate) use epi::{cuda_needs, io_defs, rocm_needs, trip, weight_x_accepts, x_accepts};
pub(crate) use tessera_device::{Backend, cuda_rule, f32_only, needs, rocm_rule};

/// Files kernels in this crate include by name.
const LOCAL: &[(&str, &str)] = &[("common.cuh", include_str!("common.cuh"))];
const BLOCK: usize = 128;
const WIDE_COLS: usize = 32;
const WIDE_THREADS: usize = 128;
const THREADS: usize = 256;
const WARPS: usize = 8;
