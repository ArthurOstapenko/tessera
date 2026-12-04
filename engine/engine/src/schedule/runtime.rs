//! Knobs the scheduler reads each step, scoped by decoding answers.

use super::{Batch, Policy, Seq};
use crate::kept::Kept;
use crate::{Engine, Error, Row};
use tessera_engine_hooks::{EXACT_SPLIT_MIN_PROMPT, EXACT_TAIL_SPLIT};
use tessera_lower::module::Target;

tessera_lower::knob_table! {
    kernel "batch" as BatchKnobs;
    // Each step's row budget. Decodes always run, as with `Fair`.
    rows = tessera_engine_settings::FAST_MAX_ROWS, knob 1..=65_536;
    // Prompt rows beside decodes. Reads keep `batch:rows` chunks.
    prefill_rows, knob 1..=65_536, unset;
    // Steps feeding answers alone after each prompt chunk.
    decode_steps = 0, knob 0..=usize::MAX as u64;
    // 1 orders prompts by virtual finish, 0 by `active`.
    order = 1, knob 0..=1;
}

tessera_lower::knob_table! {
    kernel "kv" as KvKnobs;
    // Pool growth, then idle pool size, as percents.
    grow_percent = 200, knob 101..=1_000;
    keep_percent = 200, knob 100..=1_000;
}

impl Engine {
    fn target(&self, decoding: usize) -> Target<'_> {
        Target {
            rows: decoding as u64,
            chip: &self.device.platform.arch,
        }
    }

    /// As `chunk`, while `decoding` answers decode.
    pub(crate) fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        let target = self.target(decoding);
        let mut rows = asked.unwrap_or_else(|| BatchKnobs::at(&self.device.knobs, target).rows());
        if self.ring_chunk > 0 {
            rows = rows.min(self.ring_chunk);
        }
        rows.min(self.context).max(1)
    }

    /// The recipe's runtime `kernel:name` while `decoding` answers decode.
    pub fn knob(&self, kernel: &str, name: &str, decoding: usize) -> Option<usize> {
        self.device.knobs.at(kernel, name, &self.target(decoding))
    }

    /// `batch:decode_steps` by the count of decoding answers.
    pub(super) fn decode_steps(&self) -> Box<dyn Fn(usize) -> usize> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        Box::new(move |decoding| {
            let target = Target {
                rows: decoding as u64,
                chip: &chip,
            };
            BatchKnobs::at(&knobs, target).decode_steps()
        })
    }

    /// Whether `batch:order` sorts prompts, by the count of decoding answers.
    pub(super) fn prompt_order(&self) -> Box<dyn Fn(usize) -> bool> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        Box::new(move |decoding| {
            let target = Target {
                rows: decoding as u64,
                chip: &chip,
            };
            BatchKnobs::at(&knobs, target).order() > 0
        })
    }

    /// Idle pool size threshold as a percent of minimum pages.
    pub(super) fn keep_percent(&self) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(0)).keep_percent()
    }

    /// As `knob` with no answers decoding, apart from the engine.
    pub fn knob_reader(&self) -> impl Fn(&str, &str) -> Option<usize> + Send + use<> {
        let (knobs, chip) = (self.device.knobs.clone(), self.device.platform.arch.clone());
        move |kernel, name| {
            knobs.at(
                kernel,
                name,
                &Target {
                    rows: 0,
                    chip: &chip,
                },
            )
        }
    }
}

/// Answers among `seqs` that feed one decode row next step.
fn decoding(seqs: &[Seq]) -> usize {
    let one = |s: &&Seq| !s.prefilling() && s.pending() > 0;
    seqs.iter().filter(one).count()
}

impl Batch<'_> {
    /// Answers that feed one decode row next step.
    pub(super) fn decoding(&self) -> usize {
        decoding(&self.active)
    }

    /// The most rows one step feeds.
    pub fn budget(&mut self, rows: usize) {
        self.budget = Some(rows);
    }

    /// The row budget, and its `prefill_rows` cap for `Fair`.
    pub(super) fn rows(&self) -> (usize, usize) {
        let decoding = self.decoding();
        let rows = match self.budget {
            Some(rows) => rows,
            None => self.engine.chunk_at(None, decoding),
        };
        let cap = match decoding {
            0 => None,
            _ => BatchKnobs::at(&self.engine.device.knobs, self.engine.target(decoding))
                .prefill_rows(),
        };
        (rows, cap.map_or(rows, |cap| rows.min(decoding + cap)))
    }

    /// Ages every admitted answer by `rows` launched rows.
    pub(super) fn age(&mut self, rows: usize) {
        for s in self.active.iter_mut().chain(&mut self.paused) {
            s.waited = s.waited.saturating_add(rows as u64);
        }
    }

    /// Tells the policy which answers a launch of `rows` fed.
    pub(super) fn launched(&mut self, owners: &[(usize, bool)], rows: usize) {
        self.age(rows);
        let at: Vec<usize> = owners.iter().map(|&(at, _)| at).collect();
        self.policy.fed(&self.active, &at);
    }

    /// `pages` grown by `kv:grow_percent`, doubled by default.
    pub(super) fn grow_percent(&self) -> usize {
        let target = self.engine.target(self.decoding());
        KvKnobs::at(&self.engine.device.knobs, target).grow_percent()
    }

    pub(super) fn grow_kv_pool(&mut self, min_pages: usize) -> Result<bool, Error> {
        let (max, percent) = (self.engine.max_pool_pages(), self.grow_percent());
        let grow = |k: &Kept| k.grow_target(min_pages, max, percent);
        let Some((cur, target)) = self.kept.as_ref().and_then(grow) else {
            return Ok(false);
        };
        let got = self.engine.resize_kv_pool(target)?;
        if let Some(kept) = &mut self.kept {
            kept.expand(got);
        }
        Ok(got > cur)
    }

    /// Trims near-end prompt rows so a checkpoint lands before `prompt_len`.
    pub(super) fn split_exact_tail(&self, rows: &mut Vec<Row>) {
        if !self.exact_reuse() {
            return;
        }
        for seq in &self.active {
            if seq.prompt_len < 2 {
                continue;
            }
            let off = if seq.prompt_len >= EXACT_SPLIT_MIN_PROMPT {
                EXACT_TAIL_SPLIT
            } else {
                1
            };
            let target = seq.prompt_len - off;
            if seq.fed >= target {
                continue;
            }
            let mine = rows.iter().filter(|r| r.slot == seq.slot).count();
            let over = (seq.fed + mine).saturating_sub(target);
            if over > 0 {
                let mut drop = over;
                let mut i = rows.len();
                while i > 0 && drop > 0 {
                    i -= 1;
                    if rows[i].slot == seq.slot {
                        rows.remove(i);
                        drop -= 1;
                    }
                }
            }
        }
    }

    /// Saves a recurrent checkpoint for `active[idx]` at its current `fed`.
    pub(super) fn save_seq_snap(&mut self, idx: usize) -> Result<(), Error> {
        if !self.exact_reuse() {
            return Ok(());
        }
        let (slot, fed, prompt_len) = {
            let s = &self.active[idx];
            (s.slot, s.fed, s.prompt_len)
        };
        if fed == 0 || fed > prompt_len {
            return Ok(());
        }
        let id = self.active[idx].snaps.pick_id(fed, prompt_len);
        if self.engine.copy_state(slot, id, true)? {
            self.active[idx].snaps.record(fed, id);
        }
        Ok(())
    }

    /// Releases `slot`, dropping exact state on visual cuts.
    pub(super) fn release_slot(
        &mut self,
        slot: u32,
        mut history: Vec<u32>,
        mut snaps: Vec<(usize, u32)>,
        written: usize,
    ) {
        self.engine.set_slot_visual(slot, None);
        let exact = self.exact_reuse();
        if exact && history.len() < written {
            history.clear();
            snaps.clear();
        }
        if !self.engine.stateful() {
            self.engine
                .spill_kv(self.kept.as_ref(), slot, &history, true);
        }
        match &mut self.kept {
            Some(kept) if exact => {
                kept.finish_exact_snaps(slot, history, snaps, written);
            }
            Some(kept) => {
                let kept_hist = if self.engine.stateful() {
                    Vec::new()
                } else {
                    history
                };
                kept.finish(slot, kept_hist);
            }
            None => self.free.push(slot),
        }
    }
}

impl Engine {
    /// Saves (`save`) or restores `slot`'s `snap` recurrent kept state.
    pub fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        if snap == u32::MAX {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        Ok(self.runner.copy_state(slot, snap, save)?)
    }

    /// Restores `src_slot`'s `snap` recurrent kept state into `dst_slot`.
    pub fn restore_state(
        &mut self,
        dst_slot: u32,
        src_slot: u32,
        snap: u32,
    ) -> Result<bool, Error> {
        if snap == u32::MAX {
            return Ok(false);
        }
        self.ensure_kept_plan()?;
        Ok(self.runner.restore_state(dst_slot, src_slot, snap)?)
    }

    /// Drops host-backed landmark snapshots owned by `slot`.
    pub fn clear_state_snaps(&mut self, slot: u32) {
        self.runner.clear_state_snaps(slot);
    }
}

/// Feeds answers alone for `batch:decode_steps` steps after mixed ones.
pub struct Hold {
    inner: Box<dyn Policy>,
    /// Held steps by the count of decoding answers.
    steps: Box<dyn Fn(usize) -> usize>,
    /// Answer-only steps left.
    held: usize,
}

impl Hold {
    pub fn new(inner: Box<dyn Policy>, steps: Box<dyn Fn(usize) -> usize>) -> Self {
        Self {
            inner,
            steps,
            held: 0,
        }
    }

    /// Ends the hold unless an answer row can feed.
    pub(crate) fn release(&mut self, feeds: bool) {
        if !feeds {
            self.held = 0;
        }
    }

    /// Whether a step with these rows offers answers alone.
    pub(crate) fn holds(&self, bulk: bool, answers: bool) -> bool {
        self.held > 0 && bulk && answers
    }

    /// Counts a launch of `bulk` prompt and `answers` answer owners.
    pub(crate) fn launched(&mut self, bulk: usize, answers: usize, decoding: usize) {
        self.held = match (bulk, answers) {
            (_, 0) => 0,
            (0, _) => self.held.saturating_sub(1),
            _ => (self.steps)(decoding),
        };
    }
}

impl Policy for Hold {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let ready = |s: &&Seq| !s.bulk() && s.pending() > 0;
        if self.holds(seqs.iter().any(|s| s.bulk()), seqs.iter().any(ready)) {
            let offered: Vec<&Seq> = seqs.iter().copied().filter(ready).collect();
            let rows = self.inner.pick(&offered, budget);
            if !rows.is_empty() {
                return rows;
            }
        }
        self.inner.pick(seqs, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        let feeds = |s: &Seq| !s.bulk() && s.pending() > 0 && s.fed + s.pending() <= context;
        self.release(seqs.iter().any(feeds));
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        let bulk = owners.iter().filter(|&&at| seqs[at].bulk()).count();
        self.launched(bulk, owners.len() - bulk, decoding(seqs));
        self.inner.fed(seqs, owners);
    }
}

/// Offers prompts by virtual finish: rows left minus rows waited.
pub struct Order {
    inner: Box<dyn Policy>,
    /// Whether to sort, by the count of decoding answers.
    on: Box<dyn Fn(usize) -> bool>,
    /// That choice for this step, made at its first pick.
    now: Option<bool>,
}

impl Order {
    pub fn new(inner: Box<dyn Policy>, on: Box<dyn Fn(usize) -> bool>) -> Self {
        Self {
            inner,
            on,
            now: None,
        }
    }
}

impl Policy for Order {
    fn pick(&mut self, seqs: &[&Seq], budget: usize) -> Vec<Row> {
        let decoding = || seqs.iter().filter(|s| !s.prefilling() && s.pending() > 0);
        // Even a held first pick fixes the step's choice.
        let on = *self
            .now
            .get_or_insert_with(|| (self.on)(decoding().count()));
        let two = seqs.iter().filter(|s| s.bulk()).nth(1).is_some();
        if !on || !two || decoding().count() >= budget {
            return self.inner.pick(seqs, budget);
        }
        // Prompts trade places by finish, others keep theirs.
        let mut bulk: Vec<&Seq> = seqs.iter().copied().filter(|s| s.bulk()).collect();
        let left = |s: &&Seq| s.refeed.saturating_sub(s.fed) as i128;
        bulk.sort_unstable_by_key(|s| (left(s) - i128::from(s.waited), s.slot));
        let mut next = bulk.into_iter();
        let mut offered = Vec::with_capacity(seqs.len());
        for &s in seqs {
            offered.push(match s.bulk() {
                true => next.next().expect("a prompt for each place"),
                false => s,
            });
        }
        self.inner.pick(&offered, budget)
    }

    fn victim(&mut self, seqs: &[Seq]) -> Option<usize> {
        self.inner.victim(seqs)
    }

    fn turn(&mut self, seqs: &[Seq], context: usize) {
        self.now = None;
        self.inner.turn(seqs, context);
    }

    fn fed(&mut self, seqs: &[Seq], owners: &[usize]) {
        self.inner.fed(seqs, owners);
    }
}

impl Seq {
    /// Whether several prompt or replayed history rows wait.
    fn bulk(&self) -> bool {
        self.refeed.saturating_sub(self.fed) > 1
    }
}
