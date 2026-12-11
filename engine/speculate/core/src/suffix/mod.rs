//! Adaptive suffix-match drafting for speculative decoding.

#[cfg(test)]
mod suffix_test;

use crate::spec_len::{BatchSkip, DFlashState, DFlashTiming, DraftAction, SpecLen, SpecStats};
use std::collections::HashMap;
use tessera_engine_comm::{Reader, Writer};
use tessera_engine_hooks::{Error, Hooks, TapsBuf};
use tessera_run::Run;

/// Initial cold-start suffix extension length.
const PROBE_K: usize = 3;

/// Maximum backward match window checked per candidate.
const MAX_NEEDLE: usize = 16;

/// Recent occurrence slots stored per n-gram hash.
const SLOTS: usize = 4;

/// Bounded L3-resident table cap (`12.5 MiB` retained, `<= 19 MiB` peak).
const MAX_ENTRIES: usize = 262_144;

/// Runtime suffix-matching thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SuffixCfg {
    /// Minimum matching suffix length before proposing drafts.
    pub min_len: usize,
    /// Maximum suffix draft tokens per round, zero disables.
    pub max_k: usize,
    /// Minimum cold match length to bypass GPU drafter, zero disables.
    pub bypass_min: usize,
}

impl SuffixCfg {
    /// Default minimum suffix match length.
    pub const DEFAULT_MIN: usize = 4;
    /// Default maximum suffix drafts per round.
    pub const DEFAULT_MAX: usize = 15;
    /// Default cold-start match length to bypass GPU drafting.
    pub const DEFAULT_BYPASS: usize = 6;
    /// Disabled suffix configuration.
    pub const OFF: Self = Self {
        min_len: Self::DEFAULT_MIN,
        max_k: 0,
        bypass_min: 0,
    };

    /// Whether suffix drafting is active.
    pub fn on(self) -> bool {
        self.min_len > 0 && self.max_k > 0
    }

    /// Keeps `self` when `active`, else `OFF`.
    pub fn when(self, active: bool) -> Self {
        if active { self } else { Self::OFF }
    }

    /// Reads `spec:suffix_min`, `spec:suffix_max`, and `spec:suffix_bypass`.
    pub fn from_knob(knob: impl Fn(&str, &str) -> Option<usize>) -> Self {
        Self {
            min_len: knob("spec", "suffix_min").unwrap_or(Self::DEFAULT_MIN),
            max_k: knob("spec", "suffix_max").unwrap_or(Self::DEFAULT_MAX),
            bypass_min: knob("spec", "suffix_bypass").unwrap_or(Self::DEFAULT_BYPASS),
        }
    }

    fn default_bypass(max_k: usize) -> usize {
        if max_k == 0 { 0 } else { Self::DEFAULT_BYPASS }
    }

    /// Encodes suffix thresholds for rank broadcast.
    pub fn encode(self, w: &mut Writer) {
        let ext = [
            self.min_len as u64,
            self.max_k as u64,
            self.bypass_min as u64,
        ];
        w.u64s(if self.bypass_min == Self::default_bypass(self.max_k) {
            &ext[..2]
        } else {
            &ext
        });
    }

    /// Encodes batch policy header with suffix thresholds and `gumbel` flag.
    pub fn encode_batch(self, w: &mut Writer, head: [usize; 6], gumbel: bool) {
        let [a, b, c, d, e, f] = head;
        let def = Self::default_bypass(self.max_k);
        let ext = [
            a,
            b,
            c,
            d,
            e,
            f,
            self.min_len,
            self.max_k,
            usize::from(gumbel),
            self.bypass_min,
        ]
        .map(|v| v as u64);
        let len = if self.bypass_min != def {
            10
        } else if gumbel {
            9
        } else {
            8
        };
        w.u64s(&ext[..len]);
    }

    /// Decodes batch policy header, suffix thresholds, and `gumbel` flag.
    pub fn decode_batch(r: &mut Reader) -> Option<([usize; 6], Self, bool)> {
        let raw = r.u64s()?;
        let [a, b, c, d, e, f, min_len, max_k] = <[u64; 8]>::try_from(raw.get(..8)?)
            .ok()?
            .map(|v| v as usize);
        let def = Self::default_bypass(max_k);
        let (gumbel, bypass_min) = match raw.len() {
            8 => (false, def),
            9 => (raw[8] != 0, def),
            10 => (raw[8] != 0, raw[9] as usize),
            _ => return None,
        };
        Some((
            [a, b, c, d, e, f],
            Self {
                min_len,
                max_k,
                bypass_min,
            },
            gumbel,
        ))
    }

    /// Decodes suffix thresholds sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        let w = r.u64s()?;
        let (min_len, max_k, bypass_min) = match *w.as_slice() {
            [a, b] => (a as usize, b as usize, Self::default_bypass(b as usize)),
            [a, b, c] => (a as usize, b as usize, c as usize),
            _ => return None,
        };
        Some(Self {
            min_len,
            max_k,
            bypass_min,
        })
    }
}

/// Solo MTP draft-length and suffix policy for rank broadcast.
#[derive(Clone, Debug, PartialEq)]
pub struct MtpPolicy {
    pub spec: SpecLen,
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

    /// Decodes `spec` and optional `suffix` sent by rank 0.
    pub fn decode(r: &mut Reader) -> Option<Self> {
        Some(Self {
            spec: SpecLen::decode(r)?,
            suffix: SuffixCfg::decode(r).unwrap_or(SuffixCfg::OFF),
        })
    }
}

impl Default for SuffixCfg {
    fn default() -> Self {
        Self {
            min_len: Self::DEFAULT_MIN,
            max_k: Self::DEFAULT_MAX,
            bypass_min: Self::DEFAULT_BYPASS,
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
    max_entries: usize,
    table: HashMap<u64, [u32; SLOTS]>,
    indexed: usize,
    k_cap: usize,
    streak: u16,
    cooldown: u16,
    misses: u16,
    mtp_k: usize,
    suf_k: usize,
    acc_ema: f32,
}

impl SuffixState {
    /// Initializes suffix tracking for `history` under `cfg`.
    pub fn new(cfg: SuffixCfg, history: &[u32]) -> Self {
        let mut st = Self {
            cfg,
            key_len: cfg.min_len.clamp(1, 4),
            prompt_len: history.len(),
            max_entries: MAX_ENTRIES,
            k_cap: PROBE_K.min(cfg.max_k),
            acc_ema: 0.85,
            ..Self::default()
        };
        st.sync(history);
        st
    }

    /// Overrides table entry cap for bounded-memory tests.
    pub fn with_cap(mut self, cap: usize) -> Self {
        self.max_entries = cap.max(16);
        self
    }

    /// Current number of n-gram hash entries stored.
    pub fn table_len(&self) -> usize {
        self.table.len()
    }

    /// Whether the sequence is in a hot copy streak.
    pub fn is_hot(&self) -> bool {
        self.cfg.on() && self.streak >= 1 && self.cooldown == 0
    }

    fn push_slot(&mut self, history: &[u32], pos: usize, compact: bool) {
        let h = hash_tail(&history[..=pos], &[], self.key_len);
        let Ok(val) = u32::try_from(pos + 1) else {
            return;
        };
        if let Some(entry) = self.table.get_mut(&h) {
            entry.rotate_left(1);
            entry[SLOTS - 1] = val;
            return;
        }
        if self.table.len() >= self.max_entries {
            if !compact {
                return;
            }
            self.compact(history, pos);
        }
        let mut slot = [0u32; SLOTS];
        slot[SLOTS - 1] = val;
        self.table.insert(h, slot);
    }

    /// Deterministically compacts table to prompt prefix and recent tail.
    fn compact(&mut self, history: &[u32], up_to: usize) {
        self.table.clear();
        let start_k = self.key_len.saturating_sub(1);
        let p_end = self.prompt_len.min(up_to).min(self.max_entries / 4);
        let t_start = up_to
            .saturating_sub((self.max_entries / 4).max(16))
            .max(p_end)
            .max(start_k);
        for pos in (start_k..p_end).chain(t_start..up_to) {
            self.push_slot(history, pos, false);
        }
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
        let first = self.indexed.max(self.key_len.saturating_sub(1));
        for pos in first..history.len() {
            self.push_slot(history, pos, true);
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

    /// Optimal extra suffix drafts improving marginal tok/s.
    fn budget_extra(
        spec: &SpecLen,
        base_k: usize,
        (mut e, mut s, d_ms): (f64, f64, f64),
        cap: usize,
        p: f64,
    ) -> usize {
        let (mut best_k, mut best_r) = (0usize, e / (spec.verify_ms(1 + base_k) + d_ms).max(1e-6));
        for ext in 1..=cap {
            s *= p;
            e += s;
            let r = e / (spec.verify_ms(1 + base_k + ext) + d_ms).max(1e-6);
            if r > best_r * (1.0 + 1e-9) {
                (best_r, best_k) = (r, ext);
            }
        }
        best_k
    }

    /// Optimal tail-stitch count improving marginal tok/s over `base_k`.
    fn budget_stitch(
        &self,
        spec: &SpecLen,
        base_k: usize,
        lp: Option<&[f32]>,
        cap: usize,
        p: f64,
    ) -> usize {
        let (mut e, mut s) = (1.0f64, 1.0f64);
        for j in 1..=base_k {
            s *= spec.cond(j, lp.and_then(|a| a.get(j - 1).copied()));
            e += s;
        }
        Self::budget_extra(spec, base_k, (e, s, spec.draft_ms(base_k)), cap, p)
    }

    /// Mode A: proposes zero-GPU suffix drafts bypassing DFlash launch.
    pub fn peek_bypass(
        &mut self,
        history: &[u32],
        tail: &[u32],
        spec: &SpecLen,
        limit: usize,
    ) -> Option<Vec<u32>> {
        self.sync(history);
        if !self.cfg.on() || self.cooldown > 0 || limit == 0 {
            return None;
        }
        let (min_len, cap, p) = if self.is_hot() {
            (
                self.cfg.min_len.max(5),
                self.k_cap.min(self.cfg.max_k).min(limit),
                f64::from(self.acc_ema).clamp(0.55, 0.96),
            )
        } else if self.cfg.bypass_min > 0 && self.misses == 0 {
            (
                self.cfg.min_len.max(self.cfg.bypass_min),
                self.k_cap
                    .max(self.cfg.bypass_min)
                    .min(self.cfg.max_k)
                    .min(limit),
                f64::from(self.acc_ema).clamp(0.50, 0.85),
            )
        } else {
            return None;
        };
        let k = Self::budget_extra(spec, 0, (1.0, 1.0, 0.0), cap, p);
        if k == 0 {
            return None;
        }
        self.find(history, tail, min_len, k)
    }

    /// Mode B: appends cost-gated suffix tail onto DFlash `drafts`.
    pub fn stitch(
        &mut self,
        (history, tail): (&[u32], &[u32]),
        drafts: &mut Vec<u32>,
        (spec, lp, limit): (&SpecLen, Option<&[f32]>, usize),
    ) -> bool {
        self.sync(history);
        self.mtp_k = drafts.len();
        self.suf_k = 0;
        if !self.cfg.on() || drafts.is_empty() {
            return false;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return false;
        }
        let room = limit.saturating_sub(drafts.len());
        let max_extra = self.k_cap.min(self.cfg.max_k).min(room);
        if max_extra == 0 {
            return false;
        }
        let p = if self.is_hot() {
            f64::from(self.acc_ema).clamp(0.60, 0.96)
        } else {
            f64::from(self.acc_ema).clamp(0.55, 0.82)
        };
        let ext_k = self.budget_stitch(spec, drafts.len(), lp, max_extra, p);
        if ext_k == 0 {
            return false;
        }
        let min_len = self.cfg.min_len + usize::from(self.misses > 0);
        let matched = if tail.is_empty() {
            self.find(history, drafts, min_len, ext_k)
        } else {
            let mut needle = Vec::with_capacity(tail.len() + drafts.len());
            needle.extend_from_slice(tail);
            needle.extend_from_slice(drafts);
            self.find(history, &needle, min_len, ext_k)
        };
        let Some(ext) = matched else {
            return false;
        };
        self.suf_k = ext.len();
        drafts.extend_from_slice(&ext);
        true
    }

    /// Mode A for `BatchDFlash`: bypasses GPU draft and stages taps.
    #[allow(clippy::too_many_arguments)]
    pub fn try_batch_bypass(
        &mut self,
        skip: &mut BatchSkip,
        spec: &SpecLen,
        (history, anchor, slim, fits): (&[u32], u32, usize, bool),
        raw_taps: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        stage: &mut dyn Run,
        target: &dyn Run,
        span: (usize, usize, usize),
    ) -> Result<Option<Vec<u32>>, Error> {
        let Some(drafts) = self.peek_bypass(history, &[anchor], spec, slim) else {
            return Ok(None);
        };
        if fits {
            skip.buffer_taps(stage, target, raw_taps, cached_host, span)?;
        } else {
            skip.staged.release(stage);
        }
        self.set_direct(drafts.len());
        skip.last_action = DraftAction::Skip;
        skip.batch_throttled = false;
        Ok(Some(drafts))
    }

    /// Finds a continuation after the accepted pending rows.
    pub fn after(&mut self, history: &[u32], tail: &[u32], limit: usize) -> Option<Vec<u32>> {
        self.sync(history);
        self.find(history, tail, self.cfg.min_len, limit.min(self.cfg.max_k))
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

    /// Returns the non-suffix drafter token count within verified `k`.
    pub fn draft_k(&self, k: usize) -> usize {
        if self.suf_k > 0 { self.mtp_k.min(k) } else { k }
    }

    /// Clears pending round counters while keeping adaptation across pause.
    pub fn reset_round(&mut self) {
        self.mtp_k = 0;
        self.suf_k = 0;
        self.streak = 0;
    }

    fn update_ema(&mut self, accepted: usize, denom: usize) {
        let rate = accepted as f32 / denom.max(1) as f32;
        self.acc_ema = (0.75 * self.acc_ema + 0.25 * rate).clamp(0.25, 0.98);
    }

    /// Updates suffix state and returns MTP `(k, accepted)`.
    pub fn observe(&mut self, k: usize, accepted: usize) -> (usize, usize) {
        let (mk, sk) = (self.mtp_k, self.suf_k);
        (self.mtp_k, self.suf_k) = (0, 0);
        if !self.cfg.on() || sk == 0 {
            return (k, accepted);
        }
        let probe = PROBE_K.min(self.cfg.max_k);
        if mk == 0 {
            self.update_ema(accepted, sk);
            if accepted >= 3 {
                (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
                self.k_cap = (self.k_cap + 4).max(accepted + 4).min(self.cfg.max_k);
            } else if accepted >= 1 {
                (self.streak, self.misses) = (0, 0);
                self.k_cap = probe.max(accepted + 2).min(self.k_cap);
            } else {
                (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
                self.cooldown = 1u16 << self.misses.saturating_sub(1).min(3);
            }
            return (0, 0);
        }
        let suf_acc = accepted.saturating_sub(mk);
        if accepted >= mk {
            self.update_ema(suf_acc, sk);
        }
        if suf_acc >= 2 {
            (self.streak, self.misses) = (self.streak.saturating_add(1), 0);
            self.k_cap = (self.k_cap + 4).max(suf_acc + 4).min(self.cfg.max_k);
        } else if suf_acc == 1 {
            (self.streak, self.misses, self.k_cap) = (0, 0, probe);
        } else if accepted >= mk {
            (self.streak, self.misses, self.k_cap) = (0, self.misses.saturating_add(1), probe);
            self.cooldown = 1u16 << self.misses.min(4);
        } else {
            self.streak = 0;
        }
        let obs_k = mk.min(k);
        (obs_k, accepted.min(obs_k))
    }
}

/// Solo DFlash state paired with L3-bounded suffix bypass and stitching.
pub struct DFlashSuffix {
    pub state: DFlashState,
    pub history: Vec<u32>,
    pub suffix: SuffixState,
}

impl DFlashSuffix {
    /// Initializes DFlash tap/timing state and suffix index from prompt.
    pub fn new(
        ctx_pos: usize,
        skip: usize,
        taps: TapsBuf,
        policy: MtpPolicy,
        prompt: &[u32],
        anchor: u32,
        max_stage_rows: usize,
    ) -> Self {
        let mut history = Vec::with_capacity(prompt.len() + 1);
        history.extend_from_slice(prompt);
        history.push(anchor);
        let suffix = SuffixState::new(policy.suffix, &history);
        Self {
            state: DFlashState::new(ctx_pos, skip, taps, policy.spec, max_stage_rows),
            history,
            suffix,
        }
    }

    /// Mode A: proposes zero-GPU suffix drafts and stages target taps.
    pub fn try_bypass(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        fits: bool,
        rem: usize,
        slim: usize,
    ) -> Result<Option<Vec<u32>>, Error> {
        if rem <= 1 || slim == 0 {
            return Ok(None);
        }
        let Some(drafts) = self
            .suffix
            .peek_bypass(&self.history, &[], &self.state.spec, slim)
        else {
            return Ok(None);
        };
        if fits {
            self.state.taps.materialize(stage, target, width)?;
        } else {
            self.state.taps.clear(stage);
        }
        self.suffix.set_direct(drafts.len());
        self.state.last_lp = None;
        self.state.last_action = DraftAction::Skip;
        Ok(Some(drafts))
    }

    /// Mode B: truncates DFlash drafts adaptively, then tail-stitches suffix.
    pub fn finish_draft(
        &mut self,
        drafts: Vec<u32>,
        lp: Option<Vec<f32>>,
        avail: usize,
        slim: usize,
    ) -> Option<Vec<u32>> {
        let mut out = self.state.pick_draft(drafts, lp, avail)?;
        if !out.is_empty() {
            self.suffix.stitch(
                (&self.history, &[]),
                &mut out,
                (&self.state.spec, self.state.last_lp.as_deref(), slim),
            );
        }
        Some(out)
    }

    /// Observes verify results without polluting DFlash acceptance with suffix.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &mut self,
        target: &mut dyn Hooks,
        stage: &mut dyn Run,
        timing: &DFlashTiming,
        (width, next_avail, fits): (usize, usize, bool),
        (spec_n, spec_acc, commit, verify_ms): (usize, usize, usize, f64),
        posterior: &[u32],
        block_taps: Result<TapsBuf, usize>,
        stats: &mut SpecStats,
    ) -> Result<(), Error> {
        self.history.extend_from_slice(&posterior[..commit]);
        let (df_k, df_acc) = if spec_n > 0 {
            self.suffix.observe(spec_n, spec_acc)
        } else {
            self.suffix.reset_round();
            (0, 0)
        };
        self.state.advance(
            target,
            stage,
            timing,
            width,
            (df_k, df_acc, 1 + spec_n),
            commit,
            verify_ms,
            next_avail,
            fits,
            block_taps,
            stats,
        )
    }
}
