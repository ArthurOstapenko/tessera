//! Zeroes new weight arena bytes that no write covers.

use super::Held;
use crate::Error;

/// Most zero bytes one upload sends.
const ZEROS: usize = 1 << 20;

impl Held {
    /// When `on`, new weight arenas stay unzeroed until `zero_gaps`.
    pub fn zero_lazily(&mut self, on: bool) {
        self.lazy_zero = on;
    }

    /// Tracks writes into the new weight arena at `at`.
    pub(super) fn track_fill(&mut self, at: usize, written: Vec<(usize, usize)>) {
        if self.lazy_zero {
            self.filling.insert(at, written);
        }
    }

    /// Notes `len` bytes written at `start` of buffer `at`.
    pub(super) fn wrote(&mut self, at: usize, start: usize, len: usize) {
        if let Some(spans) = self.filling.get_mut(&at) {
            spans.push((start, start + len));
        }
    }

    /// Zeroes unwritten bytes of every new weight arena, once.
    pub fn zero_gaps(&mut self) -> Result<(), Error> {
        let arenas: Vec<usize> = self.filling.keys().copied().collect();
        for at in arenas {
            self.settle(at)?;
        }
        Ok(())
    }

    /// Zeroes unwritten bytes of arena `at` and stops tracking it.
    pub(super) fn settle(&mut self, at: usize) -> Result<(), Error> {
        let Some(spans) = self.filling.remove(&at) else {
            return Ok(());
        };
        let holes = gaps(spans, self.all[at].bytes());
        let widest = holes.iter().map(|&(start, end)| end - start).max();
        let zeros = vec![0u8; widest.unwrap_or(0).min(ZEROS)];
        for (start, end) in holes {
            let mut at_byte = start;
            while at_byte < end {
                let take = (end - at_byte).min(ZEROS);
                self.all[at].backing_mut().upload(at_byte, &zeros[..take])?;
                at_byte += take;
            }
        }
        Ok(())
    }
}

/// The ranges of `[0, total)` no `[start, end)` span covers.
pub(crate) fn gaps(mut spans: Vec<(usize, usize)>, total: usize) -> Vec<(usize, usize)> {
    spans.sort_unstable();
    let (mut holes, mut cursor) = (Vec::new(), 0);
    for (start, end) in spans {
        if start > cursor {
            holes.push((cursor, start.min(total)));
        }
        cursor = cursor.max(end);
    }
    if cursor < total {
        holes.push((cursor, total));
    }
    holes.retain(|&(start, end)| start < end);
    holes
}
