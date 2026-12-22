//! Draft length, guided verify and admission for speculative decoders.

pub mod adaptive;
#[cfg(test)]
mod adaptive_test;
pub mod admit;
#[cfg(test)]
mod admit_test;
pub mod dflash_beam;
#[cfg(test)]
mod dflash_beam_test;
pub mod dflash_ttt;
pub mod dfly;
pub mod draft_vocab;
#[cfg(test)]
mod draft_vocab_test;
pub mod dual_selector;
pub mod follow;
#[cfg(test)]
mod follow_test;
pub mod guided;
#[cfg(test)]
mod guided_test;
pub mod guided_wire;
pub mod interleave;
#[cfg(test)]
mod interleave_test;
pub mod ple;
pub mod pool;
pub mod spec_len;
pub mod suffix;
pub use admit::mode;

/// Whether `target` is rank 0 or unranked (owns metric recording).
pub fn is_lead(target: &dyn tessera_engine_hooks::Hooks) -> bool {
    target.rank().is_none_or(|r| r == 0)
}
