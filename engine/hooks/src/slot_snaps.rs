//! Per-slot recurrent checkpoints for stateful prefix reuse.

use crate::{Error, ExactAdopt, Hooks, SnapTrack};

/// Recurrent checkpoints of each slot's live answer.
#[derive(Clone, Debug, Default)]
pub struct SlotSnaps(Vec<SnapTrack>);

impl SlotSnaps {
    pub fn new(slots: usize) -> Self {
        Self(vec![SnapTrack::default(); slots])
    }

    /// Restores `adopt`'s state into `slot`, seeds PLE, and tracks checkpoints.
    pub fn adopt(
        &mut self,
        target: &mut dyn Hooks,
        slot: u32,
        adopt: ExactAdopt,
        prefix: &[u32],
    ) -> Result<(), Error> {
        if adopt.skip == 0 || adopt.source_slot != slot {
            target.clear_state_snaps(slot);
        }
        if let Some(snap) = adopt.restored
            && !target.restore_state(slot, adopt.source_slot, snap)?
        {
            return Err(Error::RowPlace);
        }
        if !prefix.is_empty() {
            target.seed_ple(slot, prefix);
        }
        self.0[slot as usize] = SnapTrack::adopted(adopt.snaps, adopt.restored);
        Ok(())
    }

    /// When `on`, saves `slot` state at `end` of `n` rows.
    pub fn save(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        (end, n): (usize, usize),
    ) -> Result<(), Error> {
        let track = &mut self.0[slot as usize];
        if !on || end == 0 {
            return Ok(());
        }
        let id = track.pick_id(end, n);
        if target.copy_state(slot, id, true)? {
            track.record(end, id);
        }
        Ok(())
    }

    /// Takes `slot`'s `(position, snap_id)` checkpoints.
    pub fn take(&mut self, slot: u32) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.0[slot as usize]).into_snaps()
    }
}
