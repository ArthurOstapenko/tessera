//! Sampled picks on the device, with optional masks.

use super::selected;
use crate::{Allowed, Engine, Error, Head, Row, ends};
use tessera_graph::{Graph, Op, Role};
use tessera_lower::Wants;

/// Whether every logits output of `entry` reads its Allowed mask.
pub(crate) fn masks_logits(graph: &Graph, entry: usize) -> bool {
    let e = &graph.entries[entry];
    let is_mask = |op: &Op| match op {
        Op::Input { entry: at, port } if *at as usize == entry => e
            .inputs
            .get(*port as usize)
            .is_some_and(|p| p.role == Role::Allowed),
        _ => false,
    };
    let reads_mask = |from: tessera_graph::NodeId| {
        let (mut seen, mut todo) = (vec![false; graph.nodes.len()], vec![from]);
        while let Some(at) = todo.pop() {
            if std::mem::replace(&mut seen[at.0 as usize], true) {
                continue;
            }
            if is_mask(&graph.node(at).op) {
                return true;
            }
            todo.extend(graph.node(at).args.iter().copied());
        }
        false
    };
    let mut logits = e.outputs.iter().filter(|o| o.role == Role::Logits);
    logits.all(|o| reads_mask(o.node))
}

impl Engine {
    /// Whether guided rows may draw on the device.
    pub(crate) fn device_masks(&self) -> bool {
        self.device_masks
    }

    /// Draws each row's last token on device with optional mask.
    pub(crate) fn last_sampled(
        &mut self,
        rows: &[Row],
        params: &[tessera_run::SampleRow],
        allowed: Option<&[Allowed]>,
    ) -> Result<Vec<u32>, Error> {
        self.sample_picks(rows, &ends(rows), params, allowed)
    }

    pub(crate) fn sample_picks(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        params: &[tessera_run::SampleRow],
        allowed: Option<&[Allowed]>,
    ) -> Result<Vec<u32>, Error> {
        if params.len() != picks.len() {
            return Err(Error::Scores);
        }
        if allowed.is_some_and(|a| a.len() != picks.len()) {
            return Err(Error::Mask);
        }
        self.bounded_picks(rows, picks, 0, |e, chunk, local, idx| {
            let sub = selected(params, idx);
            let vocab = e.vocab.ok_or(Error::Scores)?;
            let head = match allowed {
                Some(allowed) => {
                    let words = e.words.ok_or(Error::Mask)?;
                    let masks = selected(allowed, idx);
                    Head::Full(Some(masks.iter().flat_map(|a| a.bits(words)).collect()))
                }
                None => Head::Full(None),
            };
            let full = Wants::role(&e.graph, e.full, Role::Logits);
            let screen = allowed.is_none()
                && local.len() <= 32
                && sub.iter().all(|p| p.temp.is_finite())
                && e.screened(local.len());
            let out = e.run(chunk, local, head, full.screen_if(screen))?[0];
            let ids = match e.runner.sample_rows(out, vocab, &sub)? {
                Some(ids) => ids,
                // Packed logits draw on the host, with the same units.
                None => {
                    let mut logits = e.read_floats(out, local.len() * vocab)?;
                    crate::sample::host_draws(&mut logits, vocab, &sub)
                }
            };
            e.report();
            Ok(ids)
        })
    }
}
