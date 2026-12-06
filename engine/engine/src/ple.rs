//! Engine glue for host PLE embedding stores.

use crate::{PleStore, Row};

impl crate::Engine {
    /// Attaches a host PLE store for `Role::Ple` graphs.
    pub fn set_ple(&mut self, store: PleStore) {
        self.stateful |= store.is_stateful();
        self.ple = Some(store);
    }

    /// Whether a host PLE store is attached.
    pub fn has_ple(&self) -> bool {
        self.ple.is_some()
    }

    /// Hints the next prefill chunk for background PLE prefetch.
    pub fn hint_next_ple(&mut self, rows: Vec<Row>) {
        if let Some(ple) = &mut self.ple {
            ple.set_hint(rows);
        }
    }
}

impl crate::Engine {
    /// Warms the attached PLE cache for upcoming rows in background.
    pub fn warm_ple(&mut self, rows: Vec<crate::Row>) {
        if let Some(ple) = &mut self.ple {
            ple.warm_cache(rows);
        }
    }

    /// Completes deferred `Role::Ple` feed tensors and records elapsed time.
    pub(crate) fn fill_ple_feeds(
        &mut self,
        ple_feeds: &[usize],
        rows: &[crate::Row],
        filled: usize,
        perm: Option<&[usize]>,
        feeds: &mut [tessera_mem::Tensor],
    ) -> Result<std::time::Duration, crate::Error> {
        if ple_feeds.is_empty() {
            return Ok(std::time::Duration::ZERO);
        }
        let t0 = std::time::Instant::now();
        let ple = self.ple.as_mut().expect("ple store checked");
        let mut out = ple.fill(rows, filled)?;
        if let Some(perm) = perm {
            let src = out.floats().expect("ple fill returns f32");
            let width = src.len() / filled.max(1);
            let mut reordered = Vec::with_capacity(perm.len() * width);
            for &i in perm {
                reordered.extend_from_slice(&src[i * width..(i + 1) * width]);
            }
            out = tessera_mem::Tensor::f32(vec![perm.len(), width], reordered);
        }
        let dt = t0.elapsed();
        self.runner.note("engine: ple", dt.as_secs_f64());
        for &idx in &ple_feeds[1..] {
            feeds[idx] = out.clone();
        }
        feeds[ple_feeds[0]] = out;
        Ok(dt)
    }
}
