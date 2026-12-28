//! CUDA and ROCm BF16 decode projections and stacked matmul rules.

pub(crate) use tessera_lower::plan_target;

mod kda_ab;
mod stacked;
mod stacked_fused;

#[cfg(test)]
mod bounds_test;
