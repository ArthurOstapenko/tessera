//! Diffusion models, with their text and image coders.

pub mod clip;
pub mod flux2;
pub mod ideogram46;
#[cfg(test)]
mod ideogram46_test;
pub mod sprite;
pub mod vae;
#[cfg(test)]
mod vae_test;
