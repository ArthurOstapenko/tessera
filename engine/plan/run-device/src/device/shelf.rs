//! Runs plans whose expert weights load from files.

use super::Runner;
use std::ops::Range;
use std::sync::Arc;
use tessera_gpukit::device::Device;
use tessera_gpukit::launch::Launch;
use tessera_lower::Filed;
use tessera_run::Error;
use tessera_run::rank::Sum;
use tessera_run::shelf::Shelf;

impl<D: Device + Launch<Kernel = <D as Device>::Kernel>> Runner<D> {
    /// Launches `steps`, stopping to load picked experts.
    pub(crate) fn run(
        &mut self,
        steps: Range<usize>,
        timed: bool,
        (wait, maintain): (bool, bool),
        cross: bool,
        mut sums: Option<&mut (dyn Sum + 'static)>,
    ) -> Result<(Option<f64>, Option<usize>), Error> {
        let plan = self.base.plan.id;
        let gates = (self.shelf.as_ref()).map_or(Vec::new(), |s| s.gates(plan, &steps));
        let (mut at, mut total) = (steps.start, None);
        for gate in gates {
            let end = gate.step + 1;
            let (secs, split) =
                self.run_span(at..end, timed, (true, false), cross, sums.as_deref_mut())?;
            if split.is_some() {
                return Ok((secs, split));
            }
            total = plus(total, secs);
            let shelf = self.shelf.as_mut().expect("a shelf with gates");
            let ids = self.base.held.read_u32s(gate.ids, gate.ids.len)?;
            shelf.fill(self.ctx, &gate, ids)?;
            at = end;
        }
        let (secs, split) = self.run_span(at..steps.end, timed, (wait, maintain), cross, sums)?;
        Ok((plus(total, secs), split))
    }

    /// Points `weight`'s table at its file.
    pub(super) fn shelve(&mut self, weight: u32, file: &Arc<dyn Filed>) -> Result<bool, Error> {
        self.check_ready()?;
        let slot = self.base.plan.weights.iter().find(|l| l.weight == weight);
        let Some(desc) = slot.map(|l| self.slot_ptr(l.slot)) else {
            return Ok(false);
        };
        let Some(shelf) = &mut self.shelf else {
            return Ok(false);
        };
        shelf.adopt(self.ctx, weight, desc, file)
    }

    /// Shrinks slots for `need` bytes. Returns their size.
    pub(super) fn fit_shelf(&mut self, need: u64, budget: Option<u64>) -> Result<u64, Error> {
        if let (Some(shelf), Some(budget)) = (&self.shelf, budget)
            && need + shelf.bytes() > budget
        {
            // Graphs hold the slot buffers they read.
            self.clear_graphs()?;
            self.finish_ctx()?;
            let shelf = self.shelf.as_mut().expect("a shelf to shrink");
            shelf.fit(need, budget)?;
        }
        Ok(self.shelf.as_ref().map_or(0, Shelf::bytes))
    }

    /// Shrinks the slots so a host pool of `bytes` fits.
    pub(super) fn shrink_shelf(&mut self, bytes: u64) -> Result<(), Error> {
        if self.shelf.is_none() {
            return Ok(());
        }
        let base = &self.base;
        let budget = base.budget.map(|l| l.saturating_sub(base.peer_charge()));
        let held = base.held.total() + base.held.pending_var_bytes() + base.stage;
        let planned = base.planned().saturating_sub(base.beside);
        let need = held.max(planned) + self.extra_bytes() + bytes;
        self.base.beside = self.fit_shelf(need, budget)?;
        Ok(())
    }

    /// Bytes that stand in for a paged weight.
    pub(super) fn paged_bytes(&self, weight: u32, part: Option<u8>) -> Option<usize> {
        let pager = self.pager.as_ref();
        let shelf = self.shelf.as_ref();
        (pager.and_then(|p| p.slot_bytes(weight, part)))
            .or_else(|| shelf.and_then(|s| s.slot_bytes(weight, part)))
    }
}

fn plus(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    a.zip(b).map(|(a, b)| a + b).or(a).or(b)
}
