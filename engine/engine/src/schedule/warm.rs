//! Builds the kernels of every warm plan at once.

use crate::{Engine, Error};
use std::sync::Arc;
use tessera_lower::Plan;
use tessera_run::Run;

/// Takes up one lowered plan on the runner.
pub(super) type Visit<'a> = dyn FnMut(&mut dyn Run, Arc<Plan>) -> Result<(), Error> + 'a;

impl Engine {
    /// Builds the kernels of every `(rows, prefill, context)` at once.
    pub fn prebuild(
        &mut self,
        warms: impl IntoIterator<Item = (usize, bool, usize)>,
    ) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let mut jobs = Vec::new();
        for (rows, prefill, context) in warms {
            let mut gather = |run: &mut dyn Run, plan: Arc<Plan>| {
                run.gather(&plan, &mut jobs);
                Ok(())
            };
            // `warm_at` reports the plans that fail to lower.
            let _ = self.warm_with(rows, prefill, context, &mut gather);
        }
        let res = self.runner.build(jobs);
        crate::model::trim_heap();
        Ok(res?)
    }
}

impl Engine {
    /// Lowers and compiles plans for `rows` rows.
    pub fn warm(&mut self, rows: usize, prefill: bool) -> Result<(), Error> {
        let at = if prefill { rows } else { 1 };
        self.warm_at(rows, prefill, at)
    }

    /// Lowers and compiles plans for `rows` rows at `context`.
    pub fn warm_at(&mut self, rows: usize, prefill: bool, context: usize) -> Result<(), Error> {
        let _trim = tessera_run::TrimGuard;
        let res = (|| {
            self.warm_once(rows, prefill, context)?;
            if context <= 2048 && (!prefill || rows >= 2048) {
                for deep in [8192usize, 32768] {
                    if deep <= self.context && deep > context {
                        self.warm_once(rows, prefill, deep)?;
                    }
                }
            }
            Ok(())
        })();
        crate::model::trim_heap();
        res
    }

    fn warm_once(&mut self, rows: usize, prefill: bool, context: usize) -> Result<(), Error> {
        self.warm_with(rows, prefill, context, &mut |run, plan| {
            Ok(run.replan_shared(plan)?)
        })
    }
}
