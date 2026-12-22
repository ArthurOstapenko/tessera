//! Persistent-grid collectives and the resident whole-step decoder.

tessera_automod::dir!("src");

pub(crate) use tessera_p2p_ce::grid::{
    TIMING_BYTES, chip_knobs, read_ticks, stage_forward_overlap, write_timed,
};
