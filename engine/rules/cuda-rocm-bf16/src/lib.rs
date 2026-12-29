//! CUDA and ROCm BF16 decode projections and stacked matmul rules.

pub(crate) use tessera_lower::plan_target;

pub mod grouped;
mod kda_ab;
mod picked_bf16;
mod stacked;
mod stacked_fused;

#[cfg(test)]
mod bounds_test;
