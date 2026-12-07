//! Adaptive suffix-match drafting for speculative decoding.

#[cfg(test)]
mod suffix_test;

use std::collections::HashMap;
use tessera_engine_comm::{Reader, Writer};

/// Initial cold-start suffix extension length.
const PROBE_K: usize = 3;

/// Maximum backward match window checked per candidate.
const MAX_NEEDLE: usize = 16;

/// Recent occurrence slots stored per n-gram hash.
const SLOTS: usize = 4;

/// Runtime suffix-matching thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixCfg {
    /// Minimum matching suffix length before proposing drafts.
    pub min_len: usize,
    /// Maximum suffix draft tokens per round, zero disables.
    pub max_k: usize,
}

impl SuffixCfg {
    /// Default minimum suffix match length.
    pub const DEFAULT_MIN: usize = 4;
    /// Default maximum suffix drafts per round.
    pub const DEFAULT_MAX: usize = 15;
    /// Disabled suffix configuration.
    pub const OFF: Self = Self {
        min_len: Self::DEFAULT_MIN,
        max_k: 0,
    };

    /// Whether suffix drafting is active.
    pub fn on(self) -> bool {
        self.min_len > 0 && self.max_k > 0
    }

    /// Keeps `self` when `active`, else `OFF`.
    pub fn when(self, active: bool) -> Self {
        if active { self } else { Self::OFF }
    }

    /// Reads `spec:suffix_min` and `spec:suffix_max` from `knob`.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            min_len: knob("spec", "suffix_min").unwrap_or(Self::DEFAULT_MIN),
            max_k: knob("spec", "suffix_max").unwrap_or(Self::DEFAULT_MAX),
        }
    }

    /// Encodes suffix thresholds for rank broadcast.
    pub fn encode(self, w: &mut Writer) {
        w.u64s(&[self.min_len as u64, self.max_k as u64]);
    }

    /// Decodes suffix thresholds sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let words = r.u64s()?;
        let &[min_len, max_k] = words.as_slice() else {
            return None;
        };
        Some(Self {
            min_len: min_len as usize,
            max_k: max_k as usize,
        })
    }
}

/// Solo MTP draft-length and suffix policy for rank broadcast.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpPolicy {
    pub spec: crate::spec_len::SpecLen,
    pub suffix: SuffixCfg,
}

impl MtpPolicy {
    /// Returns a fresh per-request policy clone.
    pub fn fresh(&self) -> Self {
        Self {
            spec: self.spec.fresh(),
            suffix: self.suffix,
        }
    }

    /// Encodes `spec` and `suffix` for follower ranks.
    pub fn encode(&self, w: &mut Writer) {
        self.spec.encode(w);
        self.suffix.encode(w);
    }

    /// Decodes `spec` and `suffix` sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        Some(Self {
            spec: crate::spec_len::SpecLen::decode(r)?,
            suffix: SuffixCfg::decode(r)?,
        })
    }
}

impl Default for SuffixCfg {
    fn default() -> Self {
        Self {
            min_len: Self::DEFAULT_MIN,
            max_k: Self::DEFAULT_MAX,
        }
    }
}

/// FNV-1a 64-bit hash of trailing `len` tokens.
fn hash_tail(history: &[u32], extra: &[u32], len: usize) -> u64 {
    let total = history.len() + extra.len();
    let start = total - len;
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for idx in start..total {
        let tok = if idx < history.len() {
            history[idx]
        } else {
            extra[idx - history.len()]
        };
        for b in tok.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

/// Per-sequence n-gram index and adaptive suffix controller.
#[derive(Clone, Debug, Default)]
pub struct SuffixState {
    cfg: SuffixCfg,
    key_len: usize,
    prompt_len: usize,
    table: HashMap<u64, [u32; SLOTS]>,
    indexed: usize,
    k_cap: usize,
    streak: u16,
    cooldown: u16,
    misses: u16,
    mtp_k: usize,
    suf_k: usize,
}

impl SuffixState {
    /// Initializes suffix tracking for `history` under `cfg`.
    pub fn new(cfg: SuffixCfg, history: &[u32]) -> Self {
        let mut st = Self {
            cfg,
            key_len: cfg.min_len.clamp(1, 4),
            prompt_len: history.len(),
            table: HashMap::new(),
            indexed: 0,
            k_cap: PROBE_K.min(cfg.max_k),
            streak: 0,
            cooldown: 0,
            misses: 0,
            mtp_k: 0,
            suf_k: 0,
        };
        st.sync(history);
        st
    }

    /// Whether the sequence is in a hot copy streak.
    pub fn is_hot(&self) -> bool {
        self.cfg.on() && self.streak >= 1 && self.cooldown == 0
    }

    /// Indexes newly appended tokens in `history`.
    fn sync(&mut self, history: &[u32]) {
        if !self.cfg.on() {
            return;
        }
        if history.len() < self.indexed {
            self.table.clear();
            self.indexed = 0;
        }
        let k = self.key_len;
        let first = self.indexed.max(k.saturating_sub(1));
        for pos in first..history.len() {
            let h = hash_tail(&history[..=pos], &[], k);
            let Ok(val) = u32::try_from(pos + 1) else {
                break;
            };
            let entry = self.table.entry(h).or_insert([0; SLOTS]);
            for i in 0..SLOTS - 1 {
                entry[i] = entry[i + 1];
            }
            entry[SLOTS - 1] = val;
        }
        self.indexed = history.len();
    }

    /// Finds the longest suffix match and continuation tokens.
    fn find(
        &self,
        history: &[u32],
        extra: &[u32],
        min_len: usize,
        max_out: usize,
    ) -> Option<Vec<u32>> {
        let nh = history.len();
        let nt = nh + extra.len();
        if nt <= min_len || max_out == 0 {
            return None;
        }
        let h = hash_tail(history, extra, self.key_len);
        let cands = self.table.get(&h)?;
        let at = |idx: usize| -> u32 {
            if idx < nh {
                history[idx]
            } else {
                extra[idx - nh]
            }
        };
        let mut best_len = 0usize;
        let mut best_pos = 0usize;
        for &raw in cands.iter().rev() {
            if raw == 0 {
                continue;
            }
            let pos = (raw - 1) as usize;
            let need = if pos < self.prompt_len {
                min_len
            } else {
                min_len + 2
            };
            if pos >= nh || pos + 1 >= nt || pos + 1 < need {
                continue;
            }
            let lim = MAX_NEEDLE.max(need).min(pos + 1).min(nt - 1);
            let mut matched = 0usize;
            while matched < lim && history[pos - matched] == at(nt - 1 - matched) {
                matched += 1;
            }
            if matched >= need && matched > best_len {
                best_len = matched;
                best_pos = pos;
                if best_len >= MAX_NEEDLE.max(need) {
                    break;
                }
            }
        }
        if best_len < min_len {
            return None;
        }
        let mut out = Vec::with_capacity(max_out);
        let mut idx = best_pos + 1;
        while out.len() < max_out {
            let tok = if idx < nh {
                history[idx]
            } else if idx < nt {
                extra[idx - nh]
            } else {
                out[idx - nt]
            };
            out.push(tok);
            idx += 1;
        }
        Some(out)
    }

    /// Proposes direct suffix drafts without mutating round counters.
    pub fn peek_direct(&mut self, history: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.is_hot() {
            return None;
        }
        let cap = self.k_cap.min(self.cfg.max_k).min(limit);
        let min_len = self.cfg.min_len.max(5);
        self.find(history, &[], min_len, cap)
    }

    /// Records a committed direct suffix round of `len` drafts.
    pub fn set_direct(&mut self, len: usize) {
        self.mtp_k = 0;
        self.suf_k = len;
    }

    /// Extends MTP `drafts` with suffix tokens up to `limit`.
    pub fn extend(&mut self, history: &[u32], drafts: &mut Vec<u32>, limit: usize) -> bool {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        let cap = self.k_cap.min(self.cfg.max_k).min(room);
        if cap == 0 {
            return false;
        }
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let Some(ext) = self.find(history, drafts, min_len, cap) else {
            return false;
        };
        self.suf_k = ext.len();
        drafts.extend_from_slice(&ext);
        true
    }

    /// Trims optional suffix drafts from `drafts` before preempting.
    pub fn trim(&mut self, drafts: &mut Vec<u32>) -> bool {
        if self.suf_k == 0 {
            return false;
        }
        drafts.truncate(self.mtp_k);
        self.suf_k = 0;
        self.streak = 0;
        true
    }

    /// Clears pending round counters while keeping adaptation across pause.
    pub fn reset_round(&mut self) {
        self.mtp_k = 0;
        self.suf_k = 0;
        self.streak = 0;
    }

    /// Updates suffix state and returns MTP `(k, accepted)`.
    pub fn observe(&mut self, k: usize, accepted: usize) -> (usize, usize) {
        let (mk, sk) = (self.mtp_k, self.suf_k);
        self.mtp_k = 0;
        self.suf_k = 0;
        if !self.cfg.on() || sk == 0 {
            return (k, accepted);
        }
        let probe = PROBE_K.min(self.cfg.max_k);
        if mk == 0 {
            if accepted >= 3 {
                self.streak = self.streak.saturating_add(1);
                self.misses = 0;
                self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
            } else if accepted >= 1 {
                self.streak = 0;
                self.misses = 0;
                self.k_cap = probe.max(accepted + 2).min(self.k_cap);
            } else {
                self.streak = 0;
                self.misses = self.misses.saturating_add(1);
                self.k_cap = probe;
                self.cooldown = 1u16 << self.misses.saturating_sub(1).min(3);
            }
            return (0, 0);
        }
        let suf_acc = accepted.saturating_sub(mk);
        if suf_acc >= 2 {
            self.streak = self.streak.saturating_add(1);
            self.misses = 0;
            self.k_cap = (self.k_cap + 4).max(suf_acc + 4).min(self.cfg.max_k);
        } else if suf_acc == 1 {
            self.streak = 0;
            self.misses = 0;
            self.k_cap = probe;
        } else if accepted >= mk {
            self.streak = 0;
            self.misses = self.misses.saturating_add(1);
            self.k_cap = probe;
            self.cooldown = 1u16 << self.misses.min(4);
        } else {
            self.streak = 0;
        }
        let obs_k = mk.min(k);
        (obs_k, accepted.min(obs_k))
    }
}
