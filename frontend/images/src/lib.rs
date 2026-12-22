//! Image generation: FLUX, Qwen-Image and sprite painters.

pub mod features;
#[cfg(test)]
mod features_test;
pub mod flow;
#[cfg(test)]
mod flow_test;
pub mod klein;
#[cfg(test)]
mod klein_test;
pub mod paint;
pub mod pictures;
#[cfg(test)]
mod pictures_test;
pub mod qwen_image;
mod stages;
