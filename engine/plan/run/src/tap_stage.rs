//! Device-side tap staging operations for speculative skip cooldowns.

use crate::{Error, Run};
use tessera_lower::Slot;

/// Operation on a runner's per-slot device tap stage.
pub enum TapStageOp<'a> {
    /// Checks whether `slot` already holds at least `min_bytes`.
    Probe { slot: u32, min_bytes: usize },
    /// Ensures a staging buffer of `bytes` for `slot`.
    Alloc { slot: u32, bytes: usize },
    /// Copies `bytes` from `src_addr` into `slot` at `dst_off`.
    Copy {
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src_addr: u64,
        bytes: usize,
    },
    /// Uploads host `src` bytes into `slot` at `dst_off`.
    Write {
        slot: u32,
        epoch: u64,
        dst_off: usize,
        src: &'a [u8],
    },
    /// Downloads staged bytes for `slot` into `dst`.
    Read {
        slot: u32,
        epoch: u64,
        dst: &'a mut [u8],
    },
    /// Marks `slot`'s staged rows idle while retaining capacity.
    Release { slot: u32, epoch: u64 },
    /// Releases `slot`'s device tap staging buffer.
    Drop { slot: u32 },
}

/// Outcome of a `Run::tap_stage` operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TapStageOut {
    Unsupported,
    Addr { ptr: u64, epoch: u64 },
    Done,
}

/// Tapped states on device or host, row-major f32.
pub enum TapsBuf {
    Device { slot: Slot, addr: u64, rows: usize },
    Host(Vec<f32>),
}

/// Borrowed tap rows on device or host.
#[derive(Clone, Copy)]
pub enum TapsIn<'a> {
    Device {
        addr: u64,
        rows: usize,
        stride: usize,
    },
    Host(&'a [f32]),
}

impl TapsBuf {
    pub fn as_in(&self) -> TapsIn<'_> {
        self.as_in_from(0, 0)
    }

    pub fn as_in_from(&self, skip: usize, width: usize) -> TapsIn<'_> {
        match self {
            TapsBuf::Device { addr, rows, .. } => {
                let (s, off) = (skip.min(*rows), (skip.min(*rows) * width * 4) as u64);
                TapsIn::Device {
                    addr: *addr + off,
                    rows: *rows - s,
                    stride: 0,
                }
            }
            TapsBuf::Host(v) => TapsIn::Host(&v[(skip * width).min(v.len())..]),
        }
    }

    pub fn keep_rows(&mut self, keep: usize, width: usize) {
        match self {
            TapsBuf::Device { rows, .. } => *rows = keep,
            TapsBuf::Host(v) => v.truncate(keep * width),
        }
    }

    /// Number of rows currently held in this buffer.
    pub fn rows(&self, width: usize) -> usize {
        match self {
            TapsBuf::Device { rows, .. } => *rows,
            TapsBuf::Host(v) => v.len().checked_div(width).unwrap_or(0),
        }
    }

    pub fn into_host(self, runner: &dyn Run, width: usize) -> Result<Vec<f32>, Error> {
        match self {
            TapsBuf::Host(v) => Ok(v),
            TapsBuf::Device { slot, rows, .. } => {
                let raw = runner.read(slot)?;
                let floats = raw.floats()?;
                Ok(floats[..rows * width].to_vec())
            }
        }
    }

    /// Selects `indices` rows, keeping device zero-copy when contiguous.
    pub fn select_rows(
        mut self,
        runner: &dyn Run,
        indices: &[usize],
        width: usize,
    ) -> Result<Self, Error> {
        if width == 0 && !indices.is_empty() {
            return Err(Error::Sizing);
        }
        let len = self.rows(width);
        if indices.iter().any(|&i| i >= len) {
            return Err(Error::Sizing);
        }
        if indices.iter().enumerate().all(|(pos, &idx)| idx == pos) {
            self.keep_rows(indices.len(), width);
            return Ok(self);
        }
        let host = self.into_host(runner, width)?;
        let cap = indices.len().checked_mul(width).ok_or(Error::Sizing)?;
        let mut out = Vec::with_capacity(cap);
        for &idx in indices {
            let lo = idx.checked_mul(width).ok_or(Error::Sizing)?;
            let hi = lo.checked_add(width).ok_or(Error::Sizing)?;
            if hi > host.len() {
                return Err(Error::Sizing);
            }
            out.extend_from_slice(&host[lo..hi]);
        }
        Ok(TapsBuf::Host(out))
    }
}

/// Default max rows staged on device per slot.
pub const DEFAULT_STAGE_ROWS: usize = 32;

/// Copies rows `[row_off .. row_off + rows)` into host `dst`.
fn append_host_slice(
    dst: &mut Vec<f32>,
    raw: &TapsBuf,
    cached_host: &mut Option<Vec<f32>>,
    runner: &dyn Run,
    (row_off, rows, width): (usize, usize, usize),
) -> Result<(), Error> {
    if rows == 0 {
        return Ok(());
    }
    let lo = row_off.checked_mul(width).ok_or(Error::Sizing)?;
    let span = rows.checked_mul(width).ok_or(Error::Sizing)?;
    let hi = lo.checked_add(span).ok_or(Error::Sizing)?;
    match raw {
        TapsBuf::Host(v) => {
            if hi > v.len() {
                return Err(Error::Sizing);
            }
            dst.extend_from_slice(&v[lo..hi]);
        }
        TapsBuf::Device { slot, .. } => {
            if cached_host.is_none() {
                let data = runner.read(*slot)?;
                let floats = data.floats()?;
                *cached_host = Some(floats.to_vec());
            }
            let buf = cached_host.as_deref().expect("cached host taps");
            if hi > buf.len() {
                return Err(Error::Sizing);
            }
            dst.extend_from_slice(&buf[lo..hi]);
        }
    }
    Ok(())
}

/// Accumulates skipped target taps on device via D2D copy.
pub struct StagedTaps {
    slot: u32,
    max_rows: usize,
    cap_rows: usize,
    dev_addr: Option<u64>,
    dev_gen: u64,
    dev_rows: usize,
    host: Vec<f32>,
    d2d_copies: u64,
    host_fallbacks: u64,
}

impl StagedTaps {
    /// Creates an empty stage for `slot` bounded by `max_rows`.
    pub fn new(slot: u32, max_rows: usize) -> Self {
        Self {
            slot,
            max_rows,
            cap_rows: 0,
            dev_addr: None,
            dev_gen: 0,
            dev_rows: 0,
            host: Vec::new(),
            d2d_copies: 0,
            host_fallbacks: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.dev_rows == 0 && self.host.is_empty()
    }

    pub fn is_device(&self) -> bool {
        self.dev_rows > 0
    }

    pub fn rows(&self, width: usize) -> usize {
        if self.dev_rows > 0 {
            self.dev_rows
        } else {
            self.host.len().checked_div(width).unwrap_or(0)
        }
    }

    /// Borrowed view of staged rows on device or host.
    pub fn as_in(&self) -> Result<TapsIn<'_>, Error> {
        if self.dev_rows > 0 {
            let addr = self.dev_addr.ok_or(Error::Sizing)?;
            Ok(TapsIn::Device {
                addr,
                rows: self.dev_rows,
                stride: 0,
            })
        } else {
            Ok(TapsIn::Host(&self.host))
        }
    }

    /// Clears staged rows while retaining reusable device capacity.
    pub fn clear(&mut self) {
        self.dev_rows = 0;
        self.host.clear();
    }

    /// Marks device rows idle and clears staged state.
    pub fn release(&mut self, stage: &mut dyn Run) {
        if self.dev_gen != 0 {
            let _ = stage.tap_stage(TapStageOp::Release {
                slot: self.slot,
                epoch: self.dev_gen,
            });
        }
        self.clear();
    }

    /// Drops the slot's device staging allocation after draining.
    pub fn drop_device(&mut self, stage: &mut dyn Run) -> Result<(), Error> {
        if self.dev_addr.is_some() {
            stage.tap_stage(TapStageOp::Drop { slot: self.slot })?;
            self.dev_addr = None;
            self.dev_gen = 0;
            self.cap_rows = 0;
        }
        Ok(())
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        let out = (self.d2d_copies, self.host_fallbacks);
        self.d2d_copies = 0;
        self.host_fallbacks = 0;
        out
    }

    /// Moves any device-staged rows onto host memory.
    pub fn drain_host(&mut self, stage: &mut dyn Run, width: usize) -> Result<(), Error> {
        if self.dev_rows == 0 {
            return Ok(());
        }
        let n = self.dev_rows.checked_mul(width).ok_or(Error::Sizing)?;
        let bytes = n.checked_mul(4).ok_or(Error::Sizing)?;
        let mut raw = vec![0u8; bytes];
        stage.tap_stage(TapStageOp::Read {
            slot: self.slot,
            epoch: self.dev_gen,
            dst: &mut raw,
        })?;
        let _ = stage.tap_stage(TapStageOp::Release {
            slot: self.slot,
            epoch: self.dev_gen,
        });
        self.host.reserve(n);
        for &c in raw.as_chunks::<4>().0 {
            self.host.push(f32::from_le_bytes(c));
        }
        self.dev_rows = 0;
        self.host_fallbacks += 1;
        Ok(())
    }

    /// Appends rows `[row_off .. row_off + rows)` via D2D or host.
    #[allow(clippy::too_many_arguments)]
    pub fn push_slice(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        raw: &TapsBuf,
        cached_host: &mut Option<Vec<f32>>,
        (row_off, rows, width): (usize, usize, usize),
    ) -> Result<(), Error> {
        if rows == 0 {
            return Ok(());
        }
        if width == 0 {
            return Err(Error::Sizing);
        }
        if let TapsBuf::Device {
            addr,
            rows: raw_rows,
            ..
        } = *raw
        {
            if !row_off.checked_add(rows).is_some_and(|e| e <= raw_rows) {
                return Err(Error::Sizing);
            }
            if self.host.is_empty()
                && let Some(new_rows) = self.dev_rows.checked_add(rows)
                && new_rows <= self.max_rows
            {
                if self.dev_rows == 0 {
                    self.dev_addr = None;
                    self.dev_gen = 0;
                    self.cap_rows = 0;
                    if let Some(bytes) = self
                        .max_rows
                        .checked_mul(width)
                        .and_then(|n| n.checked_mul(4))
                        && let TapStageOut::Addr { ptr, epoch } =
                            stage.tap_stage(TapStageOp::Alloc {
                                slot: self.slot,
                                bytes,
                            })?
                    {
                        self.dev_addr = Some(ptr);
                        self.dev_gen = epoch;
                        self.cap_rows = self.max_rows;
                    }
                }
                if self.dev_addr.is_some() && new_rows <= self.cap_rows {
                    let row_bytes = width.checked_mul(4).ok_or(Error::Sizing)?;
                    let dst_off = self.dev_rows.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    let src_off = row_off.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    let src_addr = addr.checked_add(src_off as u64).ok_or(Error::Sizing)?;
                    let bytes = rows.checked_mul(row_bytes).ok_or(Error::Sizing)?;
                    stage.tap_stage(TapStageOp::Copy {
                        slot: self.slot,
                        epoch: self.dev_gen,
                        dst_off,
                        src_addr,
                        bytes,
                    })?;
                    self.dev_rows = new_rows;
                    self.d2d_copies += 1;
                    return Ok(());
                }
            }
            if self.dev_rows > 0 {
                self.drain_host(stage, width)?;
            } else {
                self.host_fallbacks += 1;
            }
            return append_host_slice(
                &mut self.host,
                raw,
                cached_host,
                target,
                (row_off, rows, width),
            );
        }
        if self.dev_rows > 0 {
            self.drain_host(stage, width)?;
        }
        append_host_slice(
            &mut self.host,
            raw,
            cached_host,
            target,
            (row_off, rows, width),
        )
    }
}

/// Preserves target hidden-state taps across skipped drafting rounds.
pub struct TapAccum {
    ctx_pos: usize,
    skip: usize,
    live: Option<TapsBuf>,
    staged: StagedTaps,
}

impl TapAccum {
    /// Starts tap tracking from final prefill chunk taps.
    pub fn new(ctx_pos: usize, skip: usize, live: TapsBuf, max_stage_rows: usize) -> Self {
        Self {
            ctx_pos,
            skip,
            live: Some(live),
            staged: StagedTaps::new(0, max_stage_rows),
        }
    }

    pub fn ctx_pos(&self) -> usize {
        self.ctx_pos
    }

    /// Whether no staged taps await a flush.
    pub fn is_live_only(&self) -> bool {
        self.staged.is_empty() && self.live.is_some()
    }

    /// Whether staged rows currently reside on device.
    pub fn is_device_staged(&self) -> bool {
        self.staged.is_device()
    }

    /// Copies transient live taps into the stage before skipping.
    pub fn materialize(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
    ) -> Result<(), Error> {
        let Some(taps) = self.live.take() else {
            return Ok(());
        };
        let skip = self.skip;
        self.skip = 0;
        let rows = taps.rows(width).saturating_sub(skip);
        let mut cache = None;
        self.staged
            .push_slice(stage, target, &taps, &mut cache, (skip, rows, width))
    }

    /// Prepares staged or live taps for flushing up to `d_start`.
    pub fn prepare_flush(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        width: usize,
        d_start: usize,
    ) -> Result<usize, Error> {
        let n_new = d_start.checked_sub(self.ctx_pos).ok_or(Error::Sizing)?;
        if !self.is_live_only() {
            self.materialize(stage, target, width)?;
            if self.staged.rows(width) != n_new {
                return Err(Error::Sizing);
            }
        }
        Ok(n_new)
    }

    /// Borrowed tap view ready for `Drafter::run_taps`.
    pub fn flush_in(&self, width: usize) -> Result<TapsIn<'_>, Error> {
        if self.is_live_only() {
            let live = self.live.as_ref().expect("live taps");
            Ok(live.as_in_from(self.skip, width))
        } else {
            self.staged.as_in()
        }
    }

    /// Spills device-staged rows to host and frees stage memory.
    pub fn spill_host(&mut self, stage: &mut dyn Run, width: usize) -> Result<(), Error> {
        self.staged.drain_host(stage, width)?;
        self.staged.drop_device(stage)
    }

    /// Clears staged taps and advances `ctx_pos`.
    pub fn finish_flush(&mut self, stage: &mut dyn Run, new_ctx_pos: usize) {
        self.staged.release(stage);
        self.live = None;
        self.skip = 0;
        self.ctx_pos = new_ctx_pos;
    }

    /// Drops buffered taps when no future drafts fit.
    pub fn clear(&mut self, stage: &mut dyn Run) {
        self.live = None;
        self.staged.release(stage);
        self.skip = 0;
    }

    /// Stores `commit` newly verified tap rows.
    pub fn push_commit(
        &mut self,
        stage: &mut dyn Run,
        target: &dyn Run,
        mut taps: TapsBuf,
        commit: usize,
        width: usize,
    ) -> Result<(), Error> {
        taps.keep_rows(commit, width);
        if self.staged.is_empty() && self.live.is_none() {
            self.live = Some(taps);
            self.skip = 0;
            return Ok(());
        }
        if self.live.is_some() {
            self.materialize(stage, target, width)?;
        }
        let mut cache = None;
        self.staged
            .push_slice(stage, target, &taps, &mut cache, (0, commit, width))
    }

    /// Returns and resets `(d2d_copies, host_fallbacks)` counters.
    pub fn take_stats(&mut self) -> (u64, u64) {
        self.staged.take_stats()
    }
}
