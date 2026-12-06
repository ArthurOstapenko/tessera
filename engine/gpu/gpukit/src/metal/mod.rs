//! Metal backend: a device on the shared traits.

mod context;
#[cfg(test)]
mod context_test;
mod expand;
#[cfg(test)]
mod expand_test;
mod graph;
mod pipeline_cache;

pub use context::Context;
pub use expand::expand;
pub use graph::Graph;

use std::cell::RefCell;
use std::collections::BTreeMap;

thread_local! {
    static TICKETS: RefCell<BTreeMap<u64, (u64, u64)>> = const { RefCell::new(BTreeMap::new()) };
}

pub(crate) fn note_ticket(id: u64) -> u64 {
    TICKETS.with(|t| {
        let mut m = t.borrow_mut();
        let e = m.entry(id).or_insert((0, 0));
        e.0 = e.0.saturating_add(1);
        e.0
    })
}

pub(crate) fn target_ticket(id: u64) -> u64 {
    TICKETS.with(|t| t.borrow().get(&id).map_or(0, |v| v.0.min(u64::MAX - 1)))
}

pub(crate) fn finish_ticket(id: u64, target: u64) {
    TICKETS.with(|t| {
        if let Some(v) = t.borrow_mut().get_mut(&id) {
            v.1 = v.1.max(target);
        }
    });
}

pub(crate) fn read_ticket(id: u64) -> u64 {
    TICKETS.with(|t| t.borrow().get(&id).map_or(0, |v| v.1))
}
