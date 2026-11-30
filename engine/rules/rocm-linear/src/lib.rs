//! RDNA 3/3.5 ROCm linear matmul, trellis MMA, and MoE rules.

#[cfg(test)]
mod epi_test;
mod mm;
mod moe;
mod moe_glu;
#[cfg(test)]
mod moe_test;
#[cfg(test)]
mod rocm_test;
#[cfg(test)]
mod softcap_test;
mod trellis;
