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
