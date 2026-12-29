//! Batched DFlash and DFly speculative decoders.

mod dflash;
mod dfly;
mod live;

pub use dflash::BatchDFlash;
pub use dfly::BatchDfly;
use tessera_speculate_core::{guided_wire, is_lead, spec_len, suffix};
