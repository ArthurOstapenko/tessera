//! The engine calls a batch makes.

use std::borrow::Cow;
use tessera_engine_forward::{BoundedKvPlan, variants::Buckets};
use tessera_engine_hooks::kept::Kept;
use tessera_engine_hooks::{Allowed, Edit, Error, Hooks, Row};
use tessera_lower::Weight;
use tessera_run::SampleRow;

/// An engine a `Batch` steps. Lead calls reach all ranks.
pub trait Host: Hooks {
    /// Profile state kept while the batch is parked.
    type Profile;

    /// One launch that only appends kept state.
    fn fill(&mut self, rows: &[Row]) -> Result<(), Error>;
    /// As `fill`, through `Wants::EARLY`.
    fn fill_early(&mut self, rows: &[Row]) -> Result<(), Error>;
    /// The likeliest token after each slot's last row.
    fn last(&mut self, rows: &[Row]) -> Result<Vec<u32>, Error>;
    /// Each slot's last token, drawn on the device.
    fn last_sampled(&mut self, rows: &[Row], params: &[SampleRow]) -> Result<Vec<u32>, Error>;
    /// Full logits after each slot's last row.
    fn last_logits(&mut self, rows: &[Row]) -> Result<(Vec<f32>, usize), Error>;
    /// As `guided`, with each pick's logits changed by its edits.
    fn last_edited(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        edits: &[&[Edit]],
    ) -> Result<Vec<u32>, Error>;
    /// The likeliest allowed token, off the sparse head when `sparse`.
    fn guided(
        &mut self,
        rows: &[Row],
        allowed: &[Allowed],
        sparse: bool,
    ) -> Result<Vec<u32>, Error>;
    /// Each pick's logits over its `ids`.
    fn scores(
        &mut self,
        rows: &[Row],
        picks: &[u32],
        ids: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, Error>;
    /// Full F32 logits of `picks`, in pick order.
    fn logits_for(&mut self, rows: &[Row], picks: &[u32]) -> Result<(Vec<f32>, usize), Error>;

    /// Whether the device head holds `edits`.
    fn edits_for_device(&self, edits: &[Edit]) -> bool;
    /// Whether logits come back narrower than F32.
    fn narrow_logits(&self) -> bool;
    /// Whether the device draws sampled tokens.
    fn can_sample_rows(&self) -> bool;
    /// Whether only kept picks draw.
    fn exact_sampled(&self) -> bool;

    /// Rows one prefill step feeds while `decoding` answers decode.
    fn chunk_at(&self, asked: Option<usize>, decoding: usize) -> usize;
    /// Prompt rows beside `decoding` decodes, if capped.
    fn prefill_rows(&self, decoding: usize) -> Option<usize>;
    /// Host MiB for one prompt-logprobs chunk.
    fn prompt_lp_mib(&self, decoding: usize) -> usize;
    /// Tail fold percent of rows, and pad per row.
    fn tail_fold(&self, decoding: usize) -> (usize, usize);
    /// Whether prompt chunks end just above a bucket step.
    fn pad_cut(&self, decoding: usize) -> bool;
    /// Percent the KV pool grows by.
    fn grow_percent(&self, decoding: usize) -> usize;
    /// Percent of the least pages an idle pool keeps.
    fn keep_percent(&self) -> usize;
    /// The most rows one folded prefill step launches.
    fn fold_cap(&self) -> usize;
    /// Launch row buckets of the graph.
    fn row_buckets(&self) -> Buckets;
    /// Whether prompts go by finish, by decoding answers.
    fn order_by(&self) -> Box<dyn Fn(usize) -> bool>;
    /// Answer-only steps after a mixed one, by decoding answers.
    fn decode_steps_by(&self) -> Box<dyn Fn(usize) -> usize>;

    /// Resizes the KV pool to `pages` on every rank.
    fn sync_kv_pool(&mut self, pages: usize) -> Result<usize, Error>;
    /// The bounded-KV plan, if any.
    fn bounded_plan(&self) -> Option<&BoundedKvPlan>;
    /// Rewinds `slot` to `rows` on all ranks. False: refused.
    fn rewind_bounded(&mut self, slot: u32, rows: usize) -> bool;
    /// Resets bounded-KV state of `slot` on every rank.
    fn reset_slot(&mut self, slot: u32);
    /// `rows` at their bounded frame positions.
    fn bounded_frame_rows<'r>(&self, rows: &'r [Row]) -> Cow<'r, [Row]>;

    /// Saves or restores `slot`'s `snap` state.
    fn copy_state(&mut self, slot: u32, snap: u32, save: bool) -> Result<bool, Error>;
    /// Restores `src`'s `snap` state into `dst`.
    fn restore_state(&mut self, dst: u32, src: u32, snap: u32) -> Result<bool, Error>;
    /// Drops `slot`'s snapshots but `keep`.
    fn clear_state_snaps(&mut self, slot: u32, keep: &[u32]);
    /// Seeds `slot`'s PLE history with `prefix`.
    fn seed_ple(&mut self, slot: u32, prefix: &[u32]);
    /// Hints the next prefill chunk for PLE prefetch.
    fn hint_next_ple(&mut self, rows: Vec<Row>);
    /// Grows paged slots for `rows`.
    fn grow_kept(&mut self, kept: &mut Kept, rows: &[Row]) -> Result<(), Error>;
    /// Restores prefix pages past `skip`, after queued state ops.
    fn restore_slot_kv(
        &mut self,
        kept: Option<&mut Kept>,
        slot: u32,
        tokens: &[u32],
        skip: usize,
        lead: bool,
    ) -> Result<usize, Error>;
    /// Saves or loads `slot`'s kept state before `upto`.
    fn copy_slot_mark(
        &mut self,
        slot: u32,
        upto: usize,
        bytes: &mut [u8],
        save: bool,
    ) -> Result<bool, Error>;

    /// Whether `n` more host snapshots fit above the floor.
    fn host_snap_fits(&self, n: usize) -> bool;
    /// Checks a prompt launch against the memory budget.
    fn check_prompt_budget(&mut self, prompt: usize, rows: usize, full: bool) -> Result<(), Error>;
    /// Saves profile state before the batch parks.
    fn park_profile(&mut self) -> Result<Option<Self::Profile>, Error>;
    /// Restores parked profile state.
    fn resume_profile(&mut self, parked: Self::Profile);
    /// Device and host-pool bytes held now.
    fn bytes(&self) -> u64;
    /// Uploads weight `at`.
    fn load_weight(&mut self, at: u32, w: &Weight) -> Result<(), Error>;
    /// Selects `steering` for `slot`, or clears it when default.
    fn steer_slot(
        &mut self,
        _slot: u32,
        _steering: tessera_engine_hooks::steering::SteerSelection,
    ) -> Result<(), Error> {
        Ok(())
    }
    /// Waits for every rank.
    fn ready(&mut self) -> Result<(), Error>;
}

/// Whether `e` means the pool or device is full.
pub fn capacity_err(e: &Error) -> bool {
    matches!(e, Error::Kept(tessera_kv::Error::NoRoom(_)))
        || matches!(e, Error::Run(r) if r.is_oom())
}

/// Each slot's last row in `rows`, in order.
pub fn ends(rows: &[Row]) -> Vec<u32> {
    let last = |(i, r): (usize, &Row)| !rows[i + 1..].iter().any(|o| o.slot == r.slot);
    let at = rows.iter().enumerate().filter(|&p| last(p));
    at.map(|(i, _)| i as u32).collect()
}
