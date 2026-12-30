//! The engine as a batch host: plan warming and launches.

use crate::kept::Kept;
use crate::ranks::ParkedProfile;
use crate::{Allowed, Edit, Engine, Error, Row, Weight, launch_of};
use std::borrow::Cow;
use tessera_engine_batch::Host;
use tessera_engine_forward::BoundedKvPlan;
use tessera_engine_forward::variants::Buckets;
use tessera_engine_settings::progress::Progress;
use tessera_graph::Role;
use tessera_lower::{PEEK, Wants};
use tessera_run::SampleRow;

mod budget;
mod marks;
mod runtime;
mod warm;

pub(crate) use runtime::buckets;
use runtime::{BatchKnobs, KvKnobs};
pub use tessera_engine_batch::Fair;
use tessera_engine_forward::probe::sample_at;
pub(crate) use tessera_engine_forward::recipe::ring_chunk;
use warm::{HeadCheck, WarmEntry};

/// Many answers over one engine, a step at a time.
pub type Batch<'a> = tessera_engine_batch::Batch<'a, Engine>;

/// Answers a batch gave up when its engine closed.
pub type Parked = tessera_engine_batch::Parked<Engine>;

impl Engine {
    /// Device and unified host-pool bytes the runner holds now.
    pub fn bytes(&self) -> u64 {
        self.runner.held().total() + self.runner.base().host_pool
    }

    /// Bytes the device reports. Zero when it reports none.
    pub fn memory(&self) -> u64 {
        self.runner.platform().memory
    }

    /// Whether finished slots can adopt an exact tail in place.
    pub fn exact_tail_reusable(&self) -> bool {
        self.stateful
    }
}

impl Engine {
    /// Rows one prefill step feeds: `asked`, else the default.
    pub fn chunk(&self, asked: Option<usize>) -> usize {
        self.chunk_at(asked, 0)
    }

    pub(crate) fn wants_full(&self) -> Wants {
        match self.taps.is_some() {
            true => Wants::roles(&self.graph, self.full, &[Role::Tokens, Role::Taps]),
            false => Wants::role(&self.graph, self.full, Role::Tokens),
        }
    }

    /// Where kernel compiles report while plans build.
    pub fn building(&mut self, progress: Progress) {
        self.runner.base_mut().building = progress;
    }

    /// Collects plan specs warmed for one bucket.
    fn warm_specs(
        &self,
        rows: usize,
        prefill: bool,
        context: usize,
        entries: &mut Vec<WarmEntry>,
        checks: &mut Vec<HeadCheck>,
    ) {
        let b = self.row_bucket_ctx();
        let mut push = |sample: &[Row], picks: &[u32], wants: Wants, peek: bool| -> usize {
            let (mut sizes, [filled, _]) = launch_of(sample, picks, self.slots, self.context, b);
            let peek = self.stateful && peek;
            if peek {
                sizes.push((PEEK, 1));
            }
            let idx = entries.len();
            entries.push(WarmEntry {
                sizes,
                filled,
                wants,
                peek,
            });
            idx
        };
        let (sample, picks) = sample_at(rows, prefill, self.slots, self.context, context);
        let wants = self.wants_full();
        let wants_idx = push(&sample, &picks, wants, false);
        if !prefill {
            let logits_wants = match self.taps.is_some() {
                true => Wants::roles(&self.graph, self.full, &[Role::Logits, Role::Taps]),
                false => Wants::role(&self.graph, self.full, Role::Logits),
            };
            push(&sample, &picks, logits_wants, false);
            if self.slots > 1 && rows > 1 && rows <= 9 {
                let (solo, solo_picks) = sample_at(rows, false, 1, self.context, context);
                push(&solo, &solo_picks, wants, false);
                push(&solo, &solo_picks, logits_wants, false);
            }
            let period = usize::from(self.recurrent) * self.zigzag_ratio;
            if period > 1 && rows == period {
                let (tail, tail_picks) = sample_at(rows, true, 1, self.context, context);
                push(&tail, &tail_picks, wants, false);
            }
            if self.taps.is_some() {
                let peek = self.stateful;
                if peek {
                    push(&sample, &picks, wants, true);
                    push(&sample, &picks, logits_wants, true);
                }
                let (solo, cap) = (self.warm_solo_per_slot(), self.warm_per_slot());
                let mut segs = 1usize;
                while rows > segs && segs < self.slots {
                    let lim = if segs == 1 {
                        solo
                    } else {
                        segs.saturating_mul(cap)
                    };
                    if rows <= self.launch_bucket(lim) {
                        let (seg_rows, seg_picks) =
                            sample_at(rows, false, segs, self.context, context);
                        push(&seg_rows, &seg_picks, wants, peek);
                        push(&seg_rows, &seg_picks, logits_wants, peek);
                    }
                    segs = segs.saturating_mul(2);
                }
            }
        }
        if prefill && sample.len() > 1 {
            let headless = self.fill_wants();
            let headless_idx = push(&sample, &[], headless, false);
            if self.taps.is_some() {
                let taps = Wants::role(&self.graph, self.full, Role::Taps);
                push(&sample, &[], taps, false);
            }
            if self.yoco_tail > 0 {
                push(&sample, &[], Wants::EARLY, false);
            }
            checks.push(HeadCheck {
                wants_idx,
                headless_idx,
                key: self.head_pref_key(&sample, &picks, headless, wants),
            });
        }
    }
}

impl Host for Engine {
    type Profile = ParkedProfile;

    fn fill(&mut self, rows: &[Row]) -> Result<(), Error> {
        Engine::fill(self, rows)
    }
    fn fill_early(&mut self, rows: &[Row]) -> Result<(), Error> {
        Engine::fill_early(self, rows)
    }
    fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error> {
        Engine::last(self, rows)
    }
    fn last_sampled(&mut self, rows: &[Row], params: &[SampleRow]) -> Result<Vec<u32>, Error> {
        Engine::last_sampled(self, rows, params)
    }
    fn last_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error> {
        Engine::last_logits(self, rows)
    }
    fn last_edited(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error> {
        Engine::last_edited(self, rows, allowed, edits)
    }
    fn guided(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        sparse: bool,
    ) -> Result<Vec<u32>, Error> {
        Engine::guided(self, rows, allowed, sparse)
    }
    fn scores(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Error> {
        Engine::scores(self, rows, picks, ids)
    }
    fn logits_for(&mut self, rows: &[Row], picks: &[u32]) -> Result<(Vec<f32>, usize), Error> {
        Engine::logits_for(self, rows, picks)
    }

    fn edits_for_device(&self, edits: &[Edit]) -> bool {
        Engine::edits_for_device(self, edits)
    }
    fn narrow_logits(&self) -> bool {
        Engine::narrow_logits(self)
    }
    fn can_sample_rows(&self) -> bool {
        Engine::can_sample_rows(self)
    }
    fn exact_sampled(&self) -> bool {
        Engine::exact_sampled(self)
    }

    fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize {
        Engine::chunk_at(self, asked, decoding)
    }
    fn prefill_rows(&self, decoding: usize) -> Option<usize> {
        BatchKnobs::at(&self.device.knobs, self.target(decoding)).prefill_rows()
    }
    fn prompt_lp_mib(&self, decoding: usize) -> usize {
        BatchKnobs::at(&self.device.knobs, self.target(decoding)).prompt_lp_mib()
    }
    fn tail_fold(&self, decoding: usize) -> (usize, usize) {
        let k = BatchKnobs::at(&self.device.knobs, self.target(decoding));
        (k.tail_fold(), k.tail_fold_pad())
    }
    fn pad_cut(&self, decoding: usize) -> bool {
        self.knob("batch", "pad_cut", decoding) == Some(1)
    }
    fn grow_percent(&self, decoding: usize) -> usize {
        KvKnobs::at(&self.device.knobs, self.target(decoding)).grow_percent()
    }
    fn keep_percent(&self) -> usize {
        Engine::keep_percent(self)
    }
    fn fold_cap(&self) -> usize {
        Engine::fold_cap(self)
    }
    fn row_buckets(&self) -> Buckets {
        self.row_bucket_ctx()
    }
    fn order_by(&self) -> Box<dyn Fn(usize) -> bool> {
        self.batch_by(|k| k.order() > 0)
    }
    fn decode_steps_by(&self) -> Box<dyn Fn(usize) -> usize> {
        self.batch_by(|k| k.decode_steps())
    }

    fn sync_kv_pool(&mut self, pages: usize) -> Result<usize, Error> {
        Engine::sync_kv_pool(self, pages)
    }
    fn bounded_plan(&self) -> Option<&BoundedKvPlan> {
        Engine::bounded_plan(self)
    }
    fn rewind_bounded(&mut self, slot: u32, rows: usize) -> bool {
        Engine::rewind_bounded(self, slot, rows)
    }
    fn reset_slot(&mut self, slot: u32) {
        Engine::reset_slot(self, slot)
    }
    fn bounded_frame_rows<'r>(&self, rows: &'r [Row]) -> Cow<'r, [Row]> {
        Engine::bounded_frame_rows(self, rows)
    }

    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error> {
        Engine::copy_state(self, slot, snap, save)
    }
    fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error> {
        Engine::restore_state(self, dst, src, snap)
    }
    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]) {
        Engine::clear_state_snaps(self, slot, keep)
    }
    fn seed_ple(&mut self, slot: u32, prefix: &[u32]) {
        Engine::seed_ple(self, slot, prefix)
    }
    fn hint_next_ple(&mut self, rows: Vec<Row>) {
        Engine::hint_next_ple(self, rows)
    }
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error> {
        Engine::grow_kept(self, kept, rows)
    }
    fn restore_slot_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error> {
        Engine::restore_kv(self, kept, slot, tokens, skip, lead)
    }
    fn copy_slot_mark(
        &mut self,
        slot: u32,
        upto: usize,
        bytes: &mut [u8],
        save: bool,
    ) -> Result<bool, Error> {
        Engine::copy_mark(self, slot, upto, bytes, save)
    }

    fn host_snap_fits(&self, n: usize) -> bool {
        Engine::host_snap_fits(self, n)
    }
    fn check_prompt_budget(&mut self, prompt: usize, rows: usize, full: bool) -> Result<(), Error> {
        Engine::check_prompt_budget(self, prompt, rows, full)
    }
    fn park_profile(&mut self) -> Result<Option<ParkedProfile>, Error> {
        Engine::park_profile(self)
    }
    fn resume_profile(&mut self, parked: ParkedProfile) {
        Engine::resume_profile(self, parked)
    }
    fn bytes(&self) -> u64 {
        Engine::bytes(self)
    }
    fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error> {
        Engine::load_weight(self, at, w)
    }
    fn steer_slot(
        &mut self,
        slot: u32,
        steering: tessera_engine_hooks::steering::SteerSelection,
    ) -> Result<(), Error> {
        Engine::steer_slot(self, slot, steering)
    }
    fn ready(&mut self) -> Result<(), Error> {
        Engine::ready(self)
    }
}

impl crate::Engine {
    /// Decodes greedily after `request.tokens`, one event per token.
    pub fn generate(
        &mut self,
        request: crate::Request,
        emit: &mut dyn FnMut(crate::Event),
    ) -> Result<(), crate::Error> {
        let (events, taken) = std::sync::mpsc::channel();
        let mut batch = Batch::new(self, Box::new(Fair));
        batch.submit(request, Box::new(move |e| events.send(e).is_ok()));
        while batch.step()? {
            taken.try_iter().for_each(&mut *emit);
        }
        taken.try_iter().for_each(emit);
        Ok(())
    }
}
