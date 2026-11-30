//! Adaptive draft-vocabulary prefix sizing for shared unembed heads.

/// Minimum prefix width covering frequent English, code, and math tokens.
const VOCAB_FLOOR: usize = 65_536;

/// Alignment step for widening the draft vocabulary prefix.
const VOCAB_STEP: usize = 16_384;

/// Rounds `max_id` up to an aligned draft-vocab prefix bucket.
pub(crate) fn draft_vocab_bucket(max_id: usize, full: usize) -> usize {
    if full <= VOCAB_FLOOR {
        return full;
    }
    ((max_id + 1).max(VOCAB_FLOOR).div_ceil(VOCAB_STEP) * VOCAB_STEP).min(full)
}

/// Seeds draft-vocab width from prompt token p90.
pub(crate) fn initial_draft_vocab(tokens: &[u32], full: usize) -> usize {
    if full <= VOCAB_FLOOR {
        return full;
    }
    let special_floor = full.saturating_sub(512);
    let mut reg: Vec<usize> = tokens
        .iter()
        .map(|&t| t as usize)
        .filter(|&id| id < special_floor)
        .collect();
    if reg.is_empty() {
        return draft_vocab_bucket(0, full);
    }
    reg.sort_unstable();
    let p90 = reg[(reg.len() * 90 / 100).min(reg.len() - 1)];
    draft_vocab_bucket(p90, full)
}

/// Widens the draft vocab prefix on sustained OOB tokens.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DraftVocabState {
    pub(crate) width: usize,
    pub(crate) full: usize,
    oob_score: u8,
    oob_max: usize,
}

impl DraftVocabState {
    /// Initializes prefix tracking for `tokens` up to `full` vocab width.
    pub(crate) fn new(tokens: &[u32], full: Option<usize>) -> Self {
        let Some(full) = full else {
            return Self::default();
        };
        Self {
            width: initial_draft_vocab(tokens, full),
            full,
            oob_score: 0,
            oob_max: 0,
        }
    }

    /// Current active draft-vocab prefix width, if bounded.
    pub(crate) fn limit(&self) -> Option<usize> {
        (self.width > 0).then_some(self.width)
    }

    /// Updates prefix width after committing `committed` target tokens.
    pub(crate) fn observe(&mut self, committed: &[u32]) {
        if self.width == 0 || self.width >= self.full {
            return;
        }
        let special_floor = self.full.saturating_sub(512);
        for &tok in committed {
            let id = tok as usize;
            if id >= self.width {
                if id < special_floor {
                    self.oob_score = self.oob_score.saturating_add(5);
                    self.oob_max = self.oob_max.max(id);
                } else {
                    self.oob_score = self.oob_score.saturating_add(4);
                    self.oob_max = self.full;
                }
                if self.oob_score >= 12 {
                    self.width = draft_vocab_bucket(self.oob_max, self.full).max(self.width);
                    self.oob_score = 0;
                    self.oob_max = 0;
                    if self.width >= self.full {
                        return;
                    }
                }
            } else {
                self.oob_score = self.oob_score.saturating_sub(1);
            }
        }
    }
}
