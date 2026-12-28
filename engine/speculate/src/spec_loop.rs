//! Shared SPMD speculative entry macro and re-exports.

pub(crate) use crate::solo::{drop_all_stages, run_dflash_req};
pub(crate) use tessera_speculate_core::follow::{FNV_SEED, fnv_u32, span};
pub(crate) use tessera_speculate_draft::spec_entry;
