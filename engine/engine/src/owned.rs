//! Owned attention graphs and their staged weights.

use crate::{Error, Row, launch_of, ranks};
use tessera_graph::Graph;
use tessera_lower::{Cache, Device};
use tessera_run::Run;

/// Builds owned graph and stages whole attention weights.
pub(crate) fn stage_owned(
    base: &Graph,
    full: usize,
    (slots, context, min): (usize, usize, usize),
    device: &Device,
    runner: &mut dyn Run,
) -> Result<(ranks::Variant, bool), Error> {
    if min == 0 {
        return Ok((ranks::build_owned(base, 0, false), false));
    }
    let Some((g, min)) = ranks::build_owned(base, min, true) else {
        return Ok((None, false));
    };
    let mut extra = Vec::new();
    for (i, w) in g.weights.iter().enumerate() {
        if w.ty.placement != base.weights[i].ty.placement {
            extra.push(i as u32);
        }
    }
    if extra.is_empty() {
        return Ok((Some((g, min)), false));
    }
    let row = Row {
        slot: 0,
        token: 0,
        position: 0,
    };
    let (sizes, _) = launch_of(&vec![row; device.division().ranks()], &[0], slots, context);
    let mut tmp = Cache::default();
    let Ok(plan) = tmp.lower(&g, full, &sizes, device) else {
        return Ok((ranks::build_owned(base, min, false), false));
    };
    let mut extra_bufs = vec![false; plan.buffers.len()];
    let mut extra_bytes = 0u64;
    for l in &plan.weights {
        let b = l.slot.buffer as usize;
        if extra.contains(&l.weight) && !std::mem::replace(&mut extra_bufs[b], true) {
            extra_bytes += plan.buffers[b] as u64;
        }
    }
    // Held covers paged kept KV alongside planned cache bytes.
    let base_bytes = runner.held().total().max(runner.base().planned());
    if runner
        .base()
        .budget()
        .is_some_and(|b| base_bytes.saturating_add(extra_bytes) > b)
    {
        return Ok((ranks::build_owned(base, min, false), false));
    }
    runner.stage_weights(&plan)?;
    Ok((Some((g, min)), true))
}
