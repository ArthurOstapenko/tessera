//! Prompt prefix marks: one slot's kept state before a row.

use crate::{Engine, Error};
use tessera_engine_hooks::marks;

impl Engine {
    /// Whether one rank holds every slot's state in dense rows.
    pub fn marks_fit(&mut self) -> bool {
        let one = self.lanes.is_none() && self.control.is_none() && self.device.ranks() == 1;
        let dense = self.device.kept.name() == "dense";
        self.stateful && one && dense && self.mark_size(1).is_some()
    }

    /// Configured prompt-token spacing between prefix marks.
    pub(crate) fn marks_grain(&self) -> usize {
        marks::mark_grain(&self.device)
    }

    /// Bytes of one slot's kept state before `upto`, if copyable.
    pub(crate) fn mark_size(&mut self, upto: usize) -> Option<usize> {
        self.ensure_kept_plan().ok()?;
        marks::mark_size(
            &*self.runner,
            &self.graph,
            &self.device,
            Some(self.ring_slack),
            upto,
        )
    }

    /// Saves (`save`) or restores `slot`'s kept state before `upto`.
    pub(crate) fn copy_mark(
        &mut self,
        slot: u32,
        upto: usize,
        bytes: &mut [u8],
        save: bool,
    ) -> Result<bool, Error> {
        self.ensure_kept_plan()?;
        marks::copy_mark(
            &mut *self.runner,
            &self.graph,
            &self.device,
            Some(self.ring_slack),
            (slot, upto),
            bytes,
            save,
        )
    }
}
