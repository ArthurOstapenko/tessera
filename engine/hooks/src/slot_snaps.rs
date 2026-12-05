//! Per-slot recurrent checkpoints for stateful prefix reuse.

use crate::kept::{FIRST_BUCKET, Kept, PROMPT_END};
use crate::{Error, ExactAdopt, Hooks, SnapTrack};

impl ExactAdopt {
    /// Host snapshot IDs of `slot` the adopted answer still reads.
    pub fn keep(&self) -> Vec<u32> {
        if self.source_slot != self.slot {
            return Vec::new();
        }
        self.snaps
            .iter()
            .map(|s| s.1)
            .chain(self.restored)
            .collect()
    }
}

impl Kept {
    /// Host snapshot IDs `slot`'s kept exact tail reads.
    pub fn snap_ids(&self, slot: u32) -> Vec<u32> {
        let tail = self.exact[slot as usize].as_ref();
        tail.map_or_else(Vec::new, |e| e.snaps.iter().map(|s| s.1).collect())
    }

    /// Takes `slot`'s exact tail and marks its landmarks to release.
    pub(crate) fn take_tail(&mut self, slot: u32) -> Option<crate::kept::ExactSlot> {
        let tail = self.exact[slot as usize].take();
        self.gone.extend(tail.as_ref().map(|_| slot));
        tail
    }

    /// Returns idle slots of taken or evicted tails.
    pub fn take_gone(&mut self) -> Vec<u32> {
        let mut gone = std::mem::take(&mut self.gone);
        for (slot, tail) in self.exact.iter_mut().enumerate() {
            if tail.as_ref().is_some_and(|e| !self.pool.is_retained(e.run)) {
                *tail = None;
                gone.push(slot as u32);
            }
        }
        // A slot in use again owns its landmarks.
        gone.retain(|&s| self.runs[s as usize].is_none() && self.exact[s as usize].is_none());
        gone.sort_unstable();
        gone.dedup();
        gone
    }

    /// A stamp after every kept tail's, for retirement order.
    pub(crate) fn next_stamp(&self) -> u64 {
        self.exact
            .iter()
            .flatten()
            .fold(0, |m, e| m.max(e.kept_at + 1))
    }

    /// The least wanted idle host snapshot: slot, position and ID.
    fn idle_snap(&self) -> Option<(usize, usize, u32)> {
        // Landmarks before prompt ends, then oldest tails, shallow positions first.
        let mut pick: Option<(bool, u64, usize, usize, u32)> = None;
        for (slot, tail) in self.exact.iter().enumerate() {
            let Some(tail) = tail else {
                continue;
            };
            for &(pos, id) in &tail.snaps {
                let key = (id < FIRST_BUCKET, tail.kept_at, slot, pos, id);
                if id >= PROMPT_END && pick.is_none_or(|p| key < p) {
                    pick = Some(key);
                }
            }
        }
        pick.map(|(_, _, slot, pos, id)| (slot, pos, id))
    }

    /// Drops the least wanted idle host snapshot, returning its slot.
    pub(crate) fn drop_idle_snap(&mut self) -> Option<u32> {
        let (slot, pos, id) = self.idle_snap()?;
        let tail = self.exact[slot].as_mut().expect("idle tail");
        tail.snaps.retain(|&snap| snap != (pos, id));
        Some(slot as u32)
    }

    /// Clears `slot`'s unkept host snapshots, then idle ones past `room`.
    pub fn release<T: ?Sized>(
        &mut self,
        target: &mut T,
        slot: u32,
        room: fn(&mut T, usize) -> bool,
        clear: fn(&mut T, u32, &[u32]),
    ) {
        clear(target, slot, &self.snap_ids(slot));
        // Tails the pool evicted keep none.
        for gone in self.take_gone() {
            clear(target, gone, &[]);
        }
        // Idle copies yield until every slot has room for one.
        let slots = self.runs.len();
        while self.idle_snap().is_some() && !room(target, slots) {
            let idle = self.drop_idle_snap().expect("idle snapshot");
            clear(target, idle, &self.snap_ids(idle));
        }
    }
}

/// Host snapshots of room a save of `id` needs.
pub fn snap_need(id: u32, slots: usize) -> usize {
    match id {
        0..PROMPT_END => 0,
        PROMPT_END..FIRST_BUCKET => 1,
        // A landmark leaves each slot room for a prompt end.
        _ => slots + 1,
    }
}

/// Once `slot` retires, clears host snapshots no kept tail reads.
pub fn release_snaps(target: &mut dyn Hooks, kept: Option<&mut Kept>, slot: u32) {
    let Some(kept) = kept else {
        return target.clear_state_snaps(slot, &[]);
    };
    kept.release(
        target,
        slot,
        |t, n| t.snap_room(n),
        |t, s, keep| t.clear_state_snaps(s, keep),
    );
}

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
        target.clear_state_snaps(slot, &adopt.keep());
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

    /// Checkpoint tracker currently held by `slot`.
    pub fn track(&self, slot: u32) -> &SnapTrack {
        &self.0[slot as usize]
    }

    /// When `on`, saves `slot` state at `end` of `n` rows.
    pub fn save(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        (end, n): (usize, usize),
    ) -> Result<(), Error> {
        self.save_forced(on, target, slot, (end, n), false)
    }

    /// Saves `slot` state, treating forced coalesce cuts as best-effort.
    pub fn save_cut(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        pos: (usize, usize),
        cuts: &mut Vec<usize>,
        has_waiting: bool,
    ) -> Result<(), Error> {
        let forced = crate::take_cut(cuts, pos.0) && has_waiting;
        self.save_forced(on, target, slot, pos, forced)
    }

    /// Saves `slot` state, forcing a durable host landmark when `forced`.
    pub fn save_forced(
        &mut self,
        on: bool,
        target: &mut dyn Hooks,
        slot: u32,
        (end, n): (usize, usize),
        forced: bool,
    ) -> Result<(), Error> {
        let track = &mut self.0[slot as usize];
        if !on || end == 0 {
            return Ok(());
        }
        let id = track.pick_or_force(end, n, forced);
        let saved = if forced {
            target.copy_state(slot, id, true).unwrap_or(false)
        } else {
            target.copy_state(slot, id, true)?
        };
        if saved {
            track.record(end, id);
        }
        Ok(())
    }

    /// Takes `slot`'s `(position, snap_id)` checkpoints.
    pub fn take(&mut self, slot: u32) -> Vec<(usize, u32)> {
        std::mem::take(&mut self.0[slot as usize]).into_snaps()
    }
}
