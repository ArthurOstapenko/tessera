//! Model families, each registered with `arch!`.

pub(crate) mod decoder;
pub mod encoder;
pub mod flux2;
pub(crate) mod gemma4;
pub mod hy4;
pub(crate) mod inkling2;
pub mod mla;
#[cfg(test)]
mod mla_test;
pub mod qwen35;
pub(crate) mod qwen3_vl;
pub mod qwen4_exp;
pub mod tagger;
pub mod vae;
