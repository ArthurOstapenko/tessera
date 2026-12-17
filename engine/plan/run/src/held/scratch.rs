//! Scratch and control buffers, grown in steps.

use super::{Held, Holds, LEAST, is_control, special_buffers};
use crate::Error;
use std::collections::HashMap;
use tessera_lower::Plan;
use tessera_mem::Buffer;

impl Held {
    /// Whether `plan` grows a large scratch slot past 256 MiB.
    pub fn grows_large_scratch(&self, plan: &Plan) -> bool {
        let grows = |(key, idx, bytes)| {
            bytes > SCRATCH_STEP_AT && self.scratch_held(key, idx).is_some_and(|h| h < bytes)
        };
        scratch_needs(plan).into_iter().any(grows)
    }

    /// Bytes of scratch slot `idx` under `key`, if held.
    pub(crate) fn scratch_held(&self, key: (u32, bool), idx: usize) -> Option<usize> {
        let at = *self.scratch.get(&key)?.get(idx)?;
        Some(self.all[at].bytes())
    }

    /// Retires held scratch buffers before allocating larger replacements.
    pub fn drop_scratch(&mut self, retired: &mut Vec<Buffer>) {
        if self.scratch.is_empty() {
            return;
        }
        self.scratch.clear();
        self.bound.clear();
        self.compact(retired);
    }

    /// Reuses a scratch or control buffer, growing in place.
    pub(super) fn bind_scratch(
        &mut self,
        (zone, control): (u32, bool),
        slot: usize,
        bytes: usize,
        alloc: &mut impl FnMut(u32, usize, Holds) -> Result<Buffer, Error>,
        retired: &mut Vec<Buffer>,
    ) -> Result<usize, Error> {
        let holds = if control {
            Holds::Control
        } else {
            Holds::Other
        };
        let slots = self.scratch.entry((zone, control)).or_default();
        if let Some(&at) = slots.get(slot) {
            if self.all[at].bytes() >= bytes {
                return Ok(at);
            }
            // Scratch grows in steps, so a growing context reuses it.
            let want = scratch_size(bytes);
            let fresh = alloc(zone, want, holds)?;
            retired.push(std::mem::replace(&mut self.all[at], fresh));
            self.generation = self.generation.wrapping_add(1);
            return Ok(at);
        }
        let want = scratch_size(bytes);
        let at = self.all.len();
        self.all.push(alloc(zone, want, holds)?);
        self.generation = self.generation.wrapping_add(1);
        slots.push(at);
        Ok(at)
    }
}

const SCRATCH_STEP_AT: usize = 256 << 20;
const SCRATCH_STEP: usize = 64 << 20;
/// The most `scratch_size` adds to one arena.
pub const SCRATCH_ROUNDING: usize = if SCRATCH_STEP > SCRATCH_STEP_AT / 2 {
    SCRATCH_STEP
} else {
    SCRATCH_STEP_AT / 2
};

/// Each scratch buffer of `plan`: slot key, index, bytes.
pub(crate) fn scratch_needs(plan: &Plan) -> Vec<((u32, bool), usize, usize)> {
    let special = special_buffers(plan);
    let mut seen: HashMap<(u32, bool), usize> = HashMap::new();
    let mut needs = Vec::new();
    for (b, &bytes) in plan.buffers.iter().enumerate() {
        if !special[b] {
            let key = (plan.zone(b as u32), is_control(plan, b));
            let idx = seen.entry(key).or_insert(0);
            needs.push((key, *idx, bytes));
            *idx += 1;
        }
    }
    needs
}

/// Rounds scratch bytes past 256 MiB in 64 MiB steps.
pub(crate) fn scratch_size(bytes: usize) -> usize {
    let need = bytes.max(LEAST);
    if need <= SCRATCH_STEP_AT {
        need.next_power_of_two()
    } else {
        need.next_multiple_of(SCRATCH_STEP)
    }
}
