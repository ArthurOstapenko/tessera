//! Diffusion models, with their text and image coders.

pub mod clip;
pub mod flux2;
pub mod flux3;
pub mod ideogram46;
#[cfg(test)]
mod ideogram46_test;
pub mod joint;
pub mod minimax_h3;
pub mod qwen_image;
pub mod sprite;
pub mod vae;
#[cfg(test)]
mod vae_test;
