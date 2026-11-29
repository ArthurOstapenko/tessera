//! RDNA 3/3.5 ROCm linear matmul, trellis MMA, and MoE rules.

mod mm;
mod moe;
#[cfg(test)]
mod moe_test;
#[cfg(test)]
mod rocm_test;
mod trellis;
