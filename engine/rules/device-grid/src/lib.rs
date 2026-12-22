//! Persistent-grid collectives and the resident whole-step decoder.

pub mod arx;
pub mod p2p;
#[cfg(test)]
mod p2p_test;
pub mod whole;
#[cfg(test)]
mod whole_test;

pub(crate) use tessera_p2p_ce::grid::{
    TIMING_BYTES, chip_knobs, read_ticks, stage_forward_overlap, write_timed,
};
