//! Intel Xe2 attention lowering rules.

mod listed_split;
mod qsa_intel;
mod qsa_keys;

#[cfg(any(test, feature = "testutil"))]
pub(crate) use listed_split::{LISTED_KILL, LISTED_WIDTH, MERGE_SLM, MERGE_THREADS, split_slm};
#[cfg(any(test, feature = "testutil"))]
pub mod testutil;
