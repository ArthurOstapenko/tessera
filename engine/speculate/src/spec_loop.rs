//! Shared SPMD speculative entry macro and re-exports.

pub(crate) use crate::solo::{drop_all_stages, run_dflash_req};
pub(crate) use tessera_speculate_core::follow::{FNV_SEED, fnv_u32, span};
pub(crate) use tessera_speculate_draft::spec_entry;

/// Checks local solo target-drafter compatibility on unranked runs.
pub(crate) fn check_solo_init(
    target: &dyn tessera_engine_hooks::Hooks,
    tap_width: usize,
    (depth, draft_k, dual): (Option<usize>, Option<usize>, bool),
    unmanaged: bool,
) -> Result<(), tessera_engine_hooks::Error> {
    if target.rank().is_none() {
        tessera_speculate_core::follow::check_solo_pair(target, tap_width, depth, draft_k, dual)?;
        if tessera_speculate_core::follow::solo_local_bad(target, unmanaged) {
            return Err(tessera_engine_hooks::Error::Rows);
        }
    }
    Ok(())
}
