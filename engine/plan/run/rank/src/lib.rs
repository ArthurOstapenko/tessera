//! Runs one plan rank, or every rank in one process.

mod loopback;
mod rank;
pub mod testing;

pub use loopback::Loopback;
pub use rank::{Rank, SharedSum, SharedTransport};
