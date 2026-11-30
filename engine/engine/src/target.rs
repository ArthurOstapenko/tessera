//! The engine as a speculative decoder's target.

use crate::kept::Kept;
use crate::lanes::Lanes;
use crate::sample::{Sampler, Sampling};
use crate::{Allowed, Edit, Engine, Error, Head, Hooks, Row};
use tessera_engine_comm::Transport;
use tessera_engine_hooks::{Rules, TapsBuf, VerifyOut, VisualPrompt};
use tessera_graph::{DimName, Role};
use tessera_lower::{COMMIT, Slot, Wants};
use tessera_run::{Error as RunError, Profile, Run};

/// State recorded from a stateful verify awaiting commit.
pub(crate) struct Verified {
    pub(crate) rows: usize,
    pub(crate) filled: usize,
    pub(crate) solo: bool,
    pub(crate) slots_port: Option<usize>,
    pub(crate) slots: Vec<u32>,
}

/// Plan availability and preference bits exchanged across ranks.
const CAN_OFF: u8 = 1;
const CAN_ON: u8 = 2;
const PREF_ON: u8 = 4;

/// Fast-path consensus votes when cached preference avoids double lowering.
const FAST_OFF: u8 = 1;
const FAST_ON: u8 = 2;
const NEED_BOTH: u8 = 3;

/// Coordinates `(headless, with_head)` plan selection across ranks before launch.
pub(crate) fn decide_plan(
    control: Option<&mut (dyn Transport + '_)>,
    off: Result<usize, Error>,
    on: Result<usize, Error>,
) -> Result<bool, Error> {
    let (vote, err) = match (off, on) {
        (Ok(h), Ok(w)) => (CAN_OFF | CAN_ON | if h > w { PREF_ON } else { 0 }, None),
        (Ok(_), Err(e @ Error::Lower(_))) => (CAN_OFF, Some(e)),
        (Err(e @ Error::Lower(_)), Ok(_)) => (CAN_ON, Some(e)),
        (Err(Error::Lower(_)), Err(e)) | (Err(e), _) | (_, Err(e)) => (0, Some(e)),
    };
    let votes = match control {
        Some(c) => c
            .exchange(&[vote])
            .map_err(RunError::from)?
            .iter()
            .map(|p| (p.len() == 1).then(|| p[0]))
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_default(),
        None => vec![vote],
    };
    let all = |bit| !votes.is_empty() && votes.iter().all(|v| v & bit != 0);
    match (all(CAN_OFF), all(CAN_ON)) {
        (true, true) => Ok(votes.iter().any(|v| v & PREF_ON != 0)),
        (false, true) => Ok(true),
        (true, false) => Ok(false),
        (false, false) => Err(err.unwrap_or_else(|| RunError::OutputsDisagree.into())),
    }
}

impl Engine {
    fn submit_commit(&mut self, rows: usize, promote: bool) -> Result<(), Error> {
        let plan = self.runner.plan();
        let can_promote =
            promote && !plan.promote().is_empty() && plan.promote().len() == plan.commit().len();
        let steps = if can_promote {
            plan.promote()
        } else {
            plan.commit()
        };
        if steps.is_empty() {
            return Ok(());
        }
        self.runner.bind(COMMIT, rows as u32);
        Ok(self.runner.submit(steps)?)
    }

    /// Masks rejected and padded slots, binding `COMMIT` to `v.filled`.
    fn commit_masked(&mut self, v: &Verified, keep: impl Fn(usize) -> bool) -> Result<(), Error> {
        if self.runner.plan().commit().is_empty() {
            return Ok(());
        }
        let buf = self.runner.plan().inputs[v.slots_port.ok_or(Error::RowPlace)?];
        let slot = |i| {
            if i < v.rows && keep(i) {
                v.slots[i]
            } else {
                u32::MAX
            }
        };
        let bytes: Vec<u8> = (0..v.filled).flat_map(|i| slot(i).to_le_bytes()).collect();
        self.runner.held_mut().upload_at(buf, 0, &bytes)?;
        self.submit_commit(v.filled, false)
    }

    /// Stores state after the last verify's first `rows` rows.
    pub fn commit(&mut self, rows: usize) -> Result<(), Error> {
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        match v.solo && rows == v.rows {
            true => self.submit_commit(rows, true),
            false => self.commit_masked(&v, |i| i < rows),
        }
    }

    /// Stores state for each verified row where `keep[i]` is true.
    pub fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        let Some(v) = self.verified.take() else {
            return Ok(());
        };
        if keep.len() != v.rows {
            return Err(Error::Rows);
        }
        if !keep.iter().any(|&k| k) {
            return Ok(());
        }
        match v.solo && keep.iter().all(|&k| k) {
            true => self.submit_commit(v.rows, true),
            false => self.commit_masked(&v, |i| keep[i]),
        }
    }

    pub(crate) fn fill_wants(&self) -> Wants {
        match self.taps.is_some() {
            true => Wants::role(&self.graph, self.full, Role::Taps),
            false => Wants::NONE,
        }
    }

    pub(crate) fn head_pref_key(
        &self,
        rows: &[Row],
        picks: &[u32],
        headless: Wants,
        with_head: Wants,
    ) -> (usize, usize, Wants, Wants, u64) {
        (
            tessera_engine_hooks::row_bucket(rows.len()),
            tessera_engine_hooks::row_bucket(picks.len()),
            headless,
            with_head,
            self.device.generation(),
        )
    }

    /// Whether all ranks should run `with_head` instead of `headless`.
    pub(crate) fn prefer_head(
        &mut self,
        rows: &[Row],
        last: &[u32],
        headless: Wants,
        with_head: Wants,
        sync: bool,
    ) -> Result<bool, Error> {
        let key = self.head_pref_key(rows, last, headless, with_head);
        let (mut off, mut on, fast) = match self.head_pref.get(&key).copied() {
            Some(false) => {
                let r = self.steps(rows, &[], headless);
                let v = if r.is_ok() { FAST_OFF } else { NEED_BOTH };
                (Some(r), None, v)
            }
            Some(true) => {
                let r = self.steps(rows, last, with_head);
                let v = if r.is_ok() { FAST_ON } else { NEED_BOTH };
                (None, Some(r), v)
            }
            None => (None, None, NEED_BOTH),
        };
        let agreed = match self.control.as_mut().filter(|_| sync) {
            Some(c) => {
                let vs = c
                    .exchange(&[fast])
                    .map_err(RunError::from)?
                    .iter()
                    .map(|p| (p.len() == 1).then(|| p[0]))
                    .collect::<Option<Vec<u8>>>()
                    .unwrap_or_default();
                (!vs.is_empty() && vs.iter().all(|&v| v == FAST_OFF))
                    .then_some(false)
                    .or_else(|| {
                        (!vs.is_empty() && vs.iter().all(|&v| v == FAST_ON)).then_some(true)
                    })
            }
            None => (fast == FAST_OFF)
                .then_some(false)
                .or((fast == FAST_ON).then_some(true)),
        };
        if let Some(pref) = agreed {
            return Ok(pref);
        }
        // Probe both plans before voting across ranks.
        let off = off
            .take()
            .unwrap_or_else(|| self.steps(rows, &[], headless));
        let on = on
            .take()
            .unwrap_or_else(|| self.steps(rows, last, with_head));
        let ctl = self.control.as_mut().filter(|_| sync).map(|c| c.as_mut());
        let pref = decide_plan(ctl, off, on)?;
        self.head_pref.insert(key, pref);
        Ok(pref)
    }

    /// Local launch picking the last row with taps.
    fn step_taps_last(&mut self, rows: &[Row]) -> Result<(u32, TapsBuf), Error> {
        self.check_rows(rows)?;
        let last = [rows.len() as u32 - 1];
        let (ids, taps) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
        Ok((ids[0], taps.expect("taps were asked for")))
    }

    /// Runs `rows` locally: the `first` output, and taps if asked.
    fn tapped(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        (head, peek): (Head, bool),
        first: Role,
        taps: bool,
    ) -> Result<(Slot, Option<TapsBuf>), Error> {
        let width = if taps {
            self.taps.ok_or(Error::Taps)?
        } else {
            0
        };
        let roles = &[first, Role::Taps][..1 + taps as usize];
        let wants = Wants::roles(&self.graph, self.full, roles);
        // Outputs come in the entry's order.
        let order = &self.graph.entries[self.full].outputs;
        let wanted = order.iter().filter(|o| roles.contains(&o.role));
        let at = |role| wanted.clone().position(|o| o.role == role).unwrap_or(0);
        let (out_at, taps_at) = (at(first), at(Role::Taps));
        let outputs = self.run_local(rows, picks, head, wants, peek)?;
        let buf = taps
            .then(|| self.taps_buf(outputs[taps_at], rows.len(), width))
            .transpose()?;
        Ok((outputs[out_at], buf))
    }

    /// Wraps a tap output slot on device or host.
    fn taps_buf(&mut self, slot: Slot, rows: usize, width: usize) -> Result<TapsBuf, Error> {
        if slot.form.name() == "f32"
            && let Some(addr) = self.runner.address(slot)
        {
            return Ok(TapsBuf::Device { slot, addr, rows });
        }
        Ok(TapsBuf::Host(self.read_floats(slot, rows * width)?))
    }
}

impl Hooks for Engine {
    fn context(&self) -> usize {
        self.context
    }

    fn slots(&self) -> usize {
        self.slots
    }

    fn words(&self) -> Option<usize> {
        self.words
    }

    fn edits_fit(&self, n: usize) -> bool {
        Engine::edits_fit(self, n)
    }

    fn stateful(&self) -> bool {
        self.stateful
    }

    fn exact_tail_reusable(&self) -> bool {
        Engine::exact_tail_reusable(self)
    }

    fn exact_tail_slack(&self) -> usize {
        self.ring_slack
    }

    fn copy_state(&mut self, slot: u32, save: bool) -> Result<bool, Error> {
        Engine::copy_state(self, slot, save)
    }

    fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        Engine::seed_ple(self, slot, prefix);
    }

    fn tap_width(&self) -> Option<usize> {
        self.taps
    }

    fn draft_taps(&self) -> Result<usize, Error> {
        if self.stateful {
            return Err(Error::Stateful);
        }
        self.taps.ok_or(Error::Taps)
    }

    fn moe_shape(&self) -> Option<(usize, usize)> {
        let mut experts = None;
        let mut top_k = None;
        for d in &self.graph.dims {
            if d.name == DimName::Experts {
                experts = Some(d.size.max() as usize);
            } else if d.name == DimName::TopK {
                top_k = Some(d.size.max() as usize);
            }
        }
        Some((experts?, top_k?))
    }

    fn rank(&self) -> Option<u32> {
        self.control.as_ref().map(|c| c.rank())
    }

    fn lanes(&self) -> Option<&Lanes> {
        self.lanes.as_ref()
    }

    fn lanes_mut(&mut self) -> Option<&mut Lanes> {
        self.lanes.as_mut()
    }

    fn min_pool_pages(&self) -> usize {
        self.min_pool_pages()
    }

    fn max_pool_pages(&self) -> usize {
        self.max_pool_pages()
    }

    fn resize_kv_pool(&mut self, target_pages: usize) -> Result<usize, Error> {
        Engine::resize_kv_pool(self, target_pages)
    }

    fn runner(&self) -> &dyn Run {
        self.runner.as_ref()
    }

    fn copy_from(&mut self, dst: Slot, offset: usize, src: u64, bytes: usize) -> Result<(), Error> {
        Ok(self.runner.copy_from(dst, offset, src, bytes)?)
    }

    fn edited(&self, allowed: &[&Allowed], edits: &[&[Edit]]) -> Result<Head, Error> {
        Engine::edited(self, allowed, edits)
    }

    fn settle(&mut self) -> Result<(), Error> {
        Engine::settle(self)
    }

    fn told(&mut self, mine: &[u8]) -> Result<Option<Vec<u8>>, Error> {
        Engine::told(self, mine)
    }

    fn set_slot_visual(&mut self, slot: u32, visual: Option<crate::VisualPrompt>) {
        Engine::set_slot_visual(self, slot, visual);
    }

    fn clear_slot_visual_local(&mut self, slot: u32) {
        Engine::clear_slot_visual_local(self, slot);
    }

    fn has_slot_visual(&self, slot: u32) -> bool {
        Engine::has_slot_visual(self, slot)
    }

    fn slot_visual_cut(&self, slot: u32, len: usize) -> usize {
        Engine::slot_visual_cut(self, slot, len)
    }

    fn take_held(&mut self) -> Option<Profile> {
        self.held.take().map(|(_, p)| p)
    }

    fn sync(&mut self, stopped: bool, hash: u32) -> Result<bool, Error> {
        let Some(control) = &mut self.control else {
            return Ok(stopped);
        };
        let lead = control.rank() == 0;
        let mut mine = Vec::with_capacity(5);
        mine.push(u8::from(lead && stopped));
        mine.extend_from_slice(&hash.to_le_bytes());
        if !lead && let Some((_, p)) = self.held.take() {
            mine.extend_from_slice(&p.to_bytes());
        }
        let parts = control.exchange(&mine).map_err(RunError::from)?;
        let first = parts.first().ok_or(RunError::OutputsDisagree)?;
        if first.len() < 5 {
            return Err(RunError::OutputsDisagree.into());
        }
        let stop = first[0] != 0;
        let want = u32::from_le_bytes(first[1..5].try_into().unwrap());
        for p in &parts[1..] {
            if p.len() < 5 || u32::from_le_bytes(p[1..5].try_into().unwrap()) != want {
                return Err(RunError::OutputsDisagree.into());
            }
        }
        if lead {
            self.gather(parts[1..].iter().map(|p| Profile::from_bytes(&p[5..])));
        }
        Ok(stop)
    }

    fn set_visual(&mut self, slot: usize, visual: Option<VisualPrompt>) {
        self.set_slot_visual(slot as u32, visual);
    }

    fn commit(&mut self, rows: usize) -> Result<(), Error> {
        Engine::commit(self, rows)
    }

    fn commit_rows(&mut self, keep: &[bool]) -> Result<(), Error> {
        Engine::commit_rows(self, keep)
    }

    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        let Some(lanes) = &mut self.lanes else {
            return Ok(());
        };
        let lead = self.control.as_ref().is_some_and(|c| c.rank() == 0);
        let runner = &mut self.runner;
        let copies = kept.grow_rows_tiered(rows, lanes, &mut |kind, pairs| {
            Ok(runner.move_kv_pages(kind, pairs)?)
        })?;
        for &(page, copy, sparse) in &copies {
            if !runner.copy_kept_pages(page, &[copy], sparse)? {
                return Err(Error::RowPlace);
            }
            if lead {
                self.pending_copies.push((page, copy, sparse));
            }
        }
        Ok(())
    }

    fn copy_kept_pages(
        &mut self,
        page: usize,
        copies: &[tessera_kv::PageCopy],
        sparse: Option<bool>,
    ) -> Result<(), Error> {
        self.runner
            .copy_kept_pages(page, copies, sparse)?
            .then_some(())
            .ok_or(Error::RowPlace)
    }

    fn restore_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        Engine::restore_kv(self, kept, slot, tokens, skip, lead)
    }

    fn spill_kv(&mut self, kept: Option<&Kept>, slot: u32, history: &[u32], lead: bool) {
        Engine::spill_kv(self, kept, slot, history, lead)
    }

    fn fill_local(&mut self, rows: &[Row]) -> Result<(), Error> {
        self.check_rows(rows)?;
        let headless = self.fill_wants();
        let with_head = self.wants_full();
        let last = [rows.len() as u32 - 1];
        if self.prefer_head(rows, &last, headless, with_head, true)? {
            self.launch_local(rows, &last, Head::Full(None), self.taps.is_some(), false)?;
            return Ok(());
        }
        self.run_local(rows, &[], Head::Full(None), headless, false)?;
        self.report();
        Ok(())
    }

    fn step_taps_only(&mut self, rows: &[Row]) -> Result<TapsBuf, Error> {
        self.check_rows(rows)?;
        let width = self.taps.ok_or(Error::Taps)?;
        let wants = Wants::role(&self.graph, self.full, Role::Taps);
        let both = Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]);
        let last = [rows.len() as u32 - 1];
        if self.prefer_head(rows, &last, wants, both, true)? {
            let (_, buf) = self.launch_local(rows, &last, Head::Full(None), true, false)?;
            return Ok(buf.expect("taps were asked for"));
        }
        let outputs = self.run_local(rows, &[], Head::Full(None), wants, false)?;
        let buf = self.taps_buf(outputs[0], rows.len(), width)?;
        self.report();
        Ok(buf)
    }

    fn step_verify_local(
        &mut self,
        rows: &[Row],
        sampling: bool,
    ) -> Result<(VerifyOut, TapsBuf), Error> {
        let peek = self.stateful;
        let all: Vec<u32> = (0..rows.len() as u32).collect();
        if !sampling {
            let (ids, taps) = self.launch_local(rows, &all, Head::Full(None), true, peek)?;
            return Ok((VerifyOut::Ids(ids), taps.expect("taps were asked for")));
        }
        let (logits, vocab, taps) = self.logits_local(rows, &all, true, peek)?;
        Ok((
            VerifyOut::Logits(logits, vocab),
            taps.expect("taps were asked for"),
        ))
    }

    fn prefill_pick(
        &mut self,
        rows: &[Row],
        sampler: &mut Sampler,
    ) -> Result<(u32, TapsBuf), Error> {
        if sampler.greedy() {
            return self.step_taps_last(rows);
        }
        let (param, vocab) = (sample_row(sampler), self.vocab.ok_or(Error::Scores)?);
        let (out, taps) = self.tapped(rows, &[0], (Head::Full(None), false), Role::Logits, true)?;
        let anchor = match self.runner.sample_rows(out, vocab, &[param])? {
            Some(ids) => ids[0],
            None => {
                let mut logits = self.read_floats(out, vocab)?;
                sampler.weights(&mut logits, None, &[]).draw(param.unit)
            }
        };
        self.report();
        Ok((anchor, taps.expect("taps were asked for")))
    }

    fn logits_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<f32>, usize, Option<TapsBuf>), Error> {
        let vocab = self.vocab.ok_or(Error::Scores)?;
        let (out, taps) = self.tapped(rows, picks, (Head::Full(None), peek), Role::Logits, taps)?;
        let logits = self.read_floats(out, picks.len() * vocab)?;
        self.report();
        Ok((logits, vocab, taps))
    }

    fn launch_local(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        head: Head,
        taps: bool,
        peek: bool,
    ) -> Result<(Vec<u32>, Option<TapsBuf>), Error> {
        let (out, taps) = self.tapped(rows, picks, (head, peek), Role::Tokens, taps)?;
        let mut ids = self.runner.ids(out)?;
        ids.truncate(picks.len());
        self.report();
        Ok((ids, taps))
    }

    fn pick_last(
        &mut self,
        rows: &[Row],
        rules: &Rules,
        taps: bool,
    ) -> Result<(u32, Option<TapsBuf>), Error> {
        let last = [rows.len() as u32 - 1];
        if self.on_device(rules) {
            let head = self.head_of(std::slice::from_ref(rules))?;
            let (ids, taps) = self.launch_local(rows, &last, head, taps, false)?;
            return Ok((ids[0], taps));
        }
        // Rules the device head cannot apply run on the host.
        let (mut row, _, taps) = self.logits_local(rows, &last, taps, false)?;
        let mut sampler = Sampler::new(Sampling::default());
        Ok((sampler.draw_row(&mut row, Some(&rules.0), &rules.1), taps))
    }
}

/// One row's device sampling settings. Takes one draw from `sampler`.
pub(crate) fn sample_row(sampler: &mut Sampler) -> tessera_run::SampleRow {
    let c = sampler.config();
    let unit = sampler.unit();
    tessera_run::SampleRow::new(c.temperature, c.top_p, c.min_p, unit, c.top_k as u32)
}

impl Engine {
    /// Whether the runner draws sampled tokens on the device.
    pub(crate) fn can_sample_rows(&self) -> bool {
        self.vocab.is_some() && self.runner.can_sample_rows()
    }

    /// Draws each row's last token on the device.
    pub(crate) fn last_sampled(
        &mut self,
        rows: &[Row],
        params: &[tessera_run::SampleRow],
    ) -> Result<Vec<u32>, Error> {
        let (picks, vocab) = (crate::ends(rows), self.vocab.ok_or(Error::Scores)?);
        let wants = Wants::role(&self.graph, self.full, Role::Logits);
        let out = self.run(rows, &picks, Head::Full(None), wants)?[0];
        let ids = self.runner.sample_rows(out, vocab, params)?;
        self.report();
        ids.ok_or(Error::Scores)
    }
}
