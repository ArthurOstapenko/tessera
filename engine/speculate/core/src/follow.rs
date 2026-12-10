//! Follower row replay for speculative batches.

use tessera_engine_hooks::{Error, ExactAdopt, Hooks, Kept};

/// Frees a follower kept row and its snapshots.
pub fn drop_follower_row(kept: &mut Kept, target: &mut dyn Hooks, slot: u32) -> Error {
    kept.finish(slot, Vec::new());
    tessera_engine_hooks::release_snaps(target, Some(kept), slot);
    Error::RowPlace
}

/// Replays rank-0 MTP admission on followers and syncs ranks.
pub fn replay_mtp_admit(
    mut kept: Option<&mut Kept>,
    target: &mut dyn Hooks,
    (slot, tokens, skip): (u32, &[u32], usize),
    (follower, reuse, exact): (bool, bool, bool),
) -> Result<Option<ExactAdopt>, Error> {
    let (mut ok, mut out) = (true, None);
    if follower && let Some(k) = kept.as_deref_mut() {
        match k.admit_mtp(tokens, reuse, exact) {
            Some(r) if r.slot == slot && r.skip == skip => out = Some(r),
            Some(r) => {
                drop_follower_row(k, target, r.slot);
                ok = false;
            }
            None => ok = false,
        }
    }
    match target.sync_min(usize::from(ok)) {
        Ok(v) if v > 0 => Ok(out),
        res => {
            if let (Some(r), Some(k)) = (out, kept) {
                drop_follower_row(k, target, r.slot);
            }
            Err(res.err().unwrap_or(Error::RowPlace))
        }
    }
}
