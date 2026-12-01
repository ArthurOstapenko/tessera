//! Knobs the scheduler reads each step, scoped by decoding answers.

use super::{Batch, Seq};
use crate::Engine;
use tessera_lower::module::Target;

// Each step's row budget. Decodes always run, as with `Fair`.
tessera_lower::knob!("batch", "rows", 1, 65_536);
// Prompt rows beside decodes. Reads keep `batch:rows` chunks.
tessera_lower::knob!("batch", "prefill_rows", 1, 65_536);
// Pool growth, then idle pool size, as percents.
tessera_lower::knob!("kv", "grow_percent", 101, 1_000);
tessera_lower::knob!("kv", "keep_percent", 100, 1_000);

impl Engine {
    /// As `chunk`, while `decoding` answers decode.
    pub(crate) fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        let set = || self.knob("batch", "rows", decoding);
        let mut rows = asked
            .or_else(set)
            .unwrap_or(tessera_engine_settings::FAST_MAX_ROWS);
        if self.ring_chunk > 0 {
            rows = rows.min(self.ring_chunk);
        }
        rows.min(self.context).max(1)
    }

    /// The recipe's runtime `kernel:name` while `decoding` answers decode.
    pub fn knob(&self, kernel: &str, name: &str, decoding: usize) -> Option<usize> {
        let chip = &self.device.platform.arch;
        let at = Target {
            rows: decoding as u64,
            chip,
        };
        self.device.knobs.at(kernel, name, &at)
    }

    /// As `knob` with no answers decoding, apart from the engine.
    pub fn knob_reader(&self) -> impl Fn(&str, &str) -> Option<usize> + Send + use<> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        move |kernel, name| {
            knobs.at(
                kernel,
                name,
                &Target {
                    rows: 0,
                    chip: &chip,
                },
            )
        }
    }
}

impl Batch<'_> {
    /// Answers that feed one decode row next step.
    pub(super) fn decoding(&self) -> usize {
        let one = |s: &&Seq| !s.prefilling() && s.pending() > 0;
        self.active.iter().filter(one).count()
    }

    /// The row budget, and its `prefill_rows` cap for `Fair`.
    pub(super) fn rows(&self) -> (usize, usize) {
        let decoding = self.decoding();
        let rows = match self.budget {
            Some(rows) => rows,
            None => self.engine.chunk_at(None, decoding),
        };
        let cap = match decoding {
            0 => None,
            _ => self.engine.knob("batch", "prefill_rows", decoding),
        };
        (rows, cap.map_or(rows, |cap| rows.min(decoding + cap)))
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(super) fn grow_percent(&self) -> usize {
        let percent = self.engine.knob("kv", "grow_percent", self.decoding());
        percent.unwrap_or(200)
    }
}
