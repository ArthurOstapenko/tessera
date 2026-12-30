//! Metal rules for DeepSeek-V4.1. Linking this crate registers them.

mod dspark_markov;
mod dspark_shortlist;
mod dual_tx_metal;
mod fp8_row_rms;
mod idx_fused_metal;
mod idx_score_metal;
mod pool_metal;
mod rope_tail_metal;
mod route;
mod sparse_index_metal;

pub use dspark_markov::{MARKOV_ENTRIES, MARKOV_RULE};
pub use dspark_shortlist::{SHORTLIST_ENTRIES, SHORTLIST_RULE};
