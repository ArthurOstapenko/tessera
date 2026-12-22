//! Runs kernel bodies on the host, each group in lockstep.

pub mod attend;
pub mod attend_tiled;
#[cfg(test)]
mod attend_tiled_test;
pub mod conv;
pub mod elemwise;
#[cfg(test)]
mod elemwise_test;
pub mod exec;
#[cfg(test)]
mod exec_test;
pub mod gated_act;
#[cfg(test)]
mod gated_act_test;
pub mod hadamard;
pub mod lockstep;
#[cfg(test)]
mod lockstep_test;
pub mod norm_rope;
#[cfg(test)]
mod norm_rope_test;
pub mod ops;
#[cfg(test)]
mod simd_test;
pub mod trellis_a8;
mod intrinsic {
    include!("../../codegen/src/intrinsic.rs");
}
#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod norm_rope_neon;
#[cfg(target_arch = "x86_64")]
mod norm_rope_x86;
mod simd;
#[cfg(target_arch = "aarch64")]
mod trellis_neon;
#[cfg(target_arch = "x86_64")]
mod trellis_x86;
