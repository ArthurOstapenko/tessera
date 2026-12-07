//! When a dual batch drafts one answer alone.

use super::BatchMtp;
pub(crate) use tessera_speculate_core::mode::{Flight, Lone, Mode};

impl BatchMtp<'_> {
    pub(super) fn flight(&self) -> Flight {
        Flight {
            active: self.active.len(),
            prefilling: self.prefilling.len(),
        }
    }
}
