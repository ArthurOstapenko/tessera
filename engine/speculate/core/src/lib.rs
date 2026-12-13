//! Draft length, guided verify and admission for speculative decoders.

pub mod adaptive;
#[cfg(test)]
mod adaptive_test;
pub mod admit;
#[cfg(test)]
mod admit_test;
pub mod dfly;
pub mod draft_vocab;
#[cfg(test)]
mod draft_vocab_test;
pub mod follow;
pub mod guided;
#[cfg(test)]
mod guided_test;
pub mod interleave;
#[cfg(test)]
mod interleave_test;
pub mod ple;
pub use admit::mode;
pub mod spec_len;
pub mod suffix;
