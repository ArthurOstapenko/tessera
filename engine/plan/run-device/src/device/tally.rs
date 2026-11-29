//! Counts the kernels of one plan as they compile.

use tessera_engine_settings::progress::{Progress, Step, Unit};
use tessera_gpukit::cache::disk_hits;

pub(super) struct Tally<'a> {
    progress: &'a Progress,
    total: u64,
    done: u64,
    cached: u64,
    step: Option<Step>,
}

/// The disk cache count before one kernel compiles.
pub(super) struct Mark(u64);

impl<'a> Tally<'a> {
    pub(super) fn new(progress: &'a Progress, total: usize) -> Self {
        Self {
            progress,
            total: total as u64,
            done: 0,
            cached: 0,
            step: None,
        }
    }

    pub(super) fn mark(&self) -> Mark {
        Mark(disk_hits())
    }

    /// Counts one kernel. `built` is false when it was ready.
    pub(super) fn count(&mut self, mark: Mark, built: bool) {
        self.done += 1;
        let cached = !built || disk_hits() > mark.0;
        self.cached += u64::from(cached);
        if self.step.is_none() {
            if !built || !self.progress.listening() {
                return;
            }
            let step = self.progress.step("kernels", Unit::Items, Some(self.total));
            step.set(self.done - 1);
            self.step = Some(step);
        }
        if let Some(step) = &self.step {
            if cached {
                step.rename(format!("kernels ({} cached)", self.cached));
            }
            step.set(self.done);
        }
    }

    pub(super) fn finish(self) {
        if let Some(step) = self.step {
            step.set(self.total);
            step.finish();
        }
    }
}
