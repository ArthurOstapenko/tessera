//! Ideogram 4.6 pipeline, Magic Prompt, verifier, and safety hooks.

pub(crate) mod intake;
pub(crate) mod latent_norm;
pub(crate) mod magic;
#[cfg(test)]
mod magic_test;
mod overlap;
#[cfg(test)]
mod overlap_test;
pub mod pipeline;
pub(crate) mod queue;
pub(crate) mod request;
#[cfg(test)]
mod request_test;
pub(crate) mod safety;
#[cfg(test)]
mod safety_test;
pub(crate) mod schedule;
#[cfg(test)]
mod schedule_test;
pub(crate) mod step;
#[cfg(test)]
mod step_test;
pub(crate) mod vae;
#[cfg(test)]
mod vae_test;
pub(crate) mod verifier;
#[cfg(test)]
mod verifier_test;

use tessera_engine::Knobs;

/// Fused kernels every Ideogram engine opts in to.
const FUSED: [&str; 11] = [
    "cuda_adaln:enable",
    "cuda_dual_swiglu_mxfp8:enable",
    "cuda_flash_d512:enable",
    "cuda_group_norm:enable",
    "cuda_mm_mxfp8_128_multi:fused_readers",
    "cuda_nvfp4_dual:enable",
    "cuda_nvfp4_mm:enable",
    "cuda_qkv_norm_mrope:enable",
    "cuda_swiglu_mxfp8:enable",
    "fast_mm_mxfp8_mx8:tile_rereads",
    "near_narrow_cuda:enable",
];

/// The fused kernels on, then `user`'s knobs over them.
pub(crate) fn fused_knobs(user: &Knobs) -> Result<Knobs, String> {
    let mut on = Knobs::default();
    for spot in FUSED {
        on.set(spot, 1)?;
    }
    Ok(on.then(user))
}
