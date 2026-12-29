//! Persistent worker pool and background prefetch for host PLE reads.

use super::shard::PrefetchOut;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tessera_kv::file_at::FileExt;
pub(crate) use tessera_kv::read_pool::{ReadPool, read_multi};
pub(crate) use tessera_kv::uring_pool::SpanIo as MultiSpan;

pub(crate) struct Span {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) buf_off: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HintMode {
    Auto,
    Linear,
    Discard,
}

const MAX_SAVE_REWIND: usize = 256;

struct SavedTokens {
    slots: usize,
    tails: Vec<(usize, usize, Vec<i32>)>,
}

impl SavedTokens {
    fn capture(tokens: &[Vec<i32>], rows: &[crate::Row]) -> Option<Self> {
        let mut touched: Vec<(usize, usize, bool)> = Vec::new();
        for r in rows {
            let s = r.slot as usize;
            if s >= tokens.len() {
                continue;
            }
            let pos = r.position as usize;
            let zero = pos == 0;
            if let Some(e) = touched.iter_mut().find(|e| e.0 == s) {
                e.1 = e.1.min(pos);
                e.2 |= zero;
            } else {
                touched.push((s, pos, zero));
            }
        }
        let mut tails = Vec::with_capacity(touched.len());
        for (s, min_pos, has_zero) in touched {
            let old = &tokens[s];
            let cut = if has_zero { 0 } else { min_pos.min(old.len()) };
            if old.len() - cut > MAX_SAVE_REWIND {
                return None;
            }
            let saved = if cut < old.len() {
                old[cut..].to_vec()
            } else {
                Vec::new()
            };
            tails.push((s, cut, saved));
        }
        Some(Self {
            slots: tokens.len(),
            tails,
        })
    }

    fn restore(self, inner: &mut super::PleInner) {
        inner.tokens.truncate(self.slots);
        for (s, cut, saved) in self.tails {
            inner.tokens[s].truncate(cut);
            inner.tokens[s].extend_from_slice(&saved);
        }
        inner.prev_pos.truncate(self.slots);
        inner.prev_pos.fill(u32::MAX);
    }
}

struct PrefetchSpec {
    rows: Vec<crate::Row>,
    filled: usize,
    own: Option<(usize, usize)>,
    inv: Option<Vec<u32>>,
    shard: Option<(usize, usize)>,
    packed: bool,
}

enum BgJob {
    Prefetch(Box<super::PleInner>, PrefetchSpec, SavedTokens),
    Warm(Box<super::PleInner>),
}

enum BgDone {
    Prefetch(Box<PrefetchDone>),
    Warm(Box<super::PleInner>),
}

pub(super) struct PrefetchDone {
    inner: Box<super::PleInner>,
    spec: PrefetchSpec,
    saved: SavedTokens,
    result: io::Result<PrefetchOut>,
}

impl PrefetchDone {
    fn rollback(mut self) -> Box<super::PleInner> {
        self.saved.restore(&mut self.inner);
        self.inner
    }
}

#[derive(Default)]
struct BgShared {
    job: Option<BgJob>,
    done: Option<BgDone>,
    closed: bool,
    panicked: bool,
}

const BG_SPIN: Duration = Duration::from_millis(2);
const TAKE_SPIN: Duration = Duration::from_millis(2);
const KEEPALIVE_PERIOD: Duration = Duration::from_millis(5);
const ACTIVE_WINDOW: Duration = Duration::from_millis(1000);

#[repr(C, align(4096))]
struct KeepalivePage([u8; 4096]);

struct BgState {
    shared: Mutex<BgShared>,
    wake: Condvar,
    finished: Condvar,
    has_job: AtomicBool,
    has_done: AtomicBool,
    touched: AtomicBool,
    sleeping: AtomicBool,
}

struct BgPanicGuard<'a> {
    state: &'a BgState,
    completed: bool,
}

impl Drop for BgPanicGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.panicked = true;
            s.closed = true;
            self.state.has_done.store(true, Ordering::Release);
            self.state.finished.notify_one();
        }
    }
}

fn run_bg_job(job: BgJob) -> BgDone {
    match job {
        BgJob::Prefetch(mut inner, spec, saved) => {
            let result = if spec.packed {
                inner
                    .fill_packed_vec(
                        &spec.rows,
                        spec.filled,
                        spec.own,
                        spec.inv.as_deref(),
                        spec.shard,
                    )
                    .map(PrefetchOut::Packed)
            } else {
                inner
                    .fill_vec(
                        &spec.rows,
                        spec.filled,
                        spec.own,
                        spec.inv.as_deref(),
                        spec.shard,
                    )
                    .map(PrefetchOut::F32)
            };
            BgDone::Prefetch(Box::new(PrefetchDone {
                inner,
                spec,
                saved,
                result,
            }))
        }
        BgJob::Warm(mut inner) => {
            let _ = inner.run_spans(None);
            BgDone::Warm(inner)
        }
    }
}

/// Persistent single background thread for PLE prefetch and cache warming.
pub(super) struct BgWorker {
    state: Arc<BgState>,
    spin: bool,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl BgWorker {
    fn spawn(keepalive: Option<Arc<std::fs::File>>) -> io::Result<Self> {
        let spin = keepalive.is_some();
        let state = Arc::new(BgState {
            shared: Mutex::new(BgShared::default()),
            wake: Condvar::new(),
            finished: Condvar::new(),
            has_job: AtomicBool::new(false),
            has_done: AtomicBool::new(false),
            touched: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
        });
        let st = Arc::clone(&state);
        let handle = std::thread::Builder::new()
            .name("ple-bg".into())
            .spawn(move || {
                let mut page = Box::new(KeepalivePage([0u8; 4096]));
                let mut last_active: Option<Instant> = None;
                loop {
                    if let (Some(mut t), Some(f)) = (last_active, &keepalive) {
                        let spin_start = Instant::now();
                        let mut last_ping = spin_start;
                        while !st.has_job.load(Ordering::Acquire) {
                            if st.touched.swap(false, Ordering::AcqRel) {
                                t = Instant::now();
                                last_active = Some(t);
                            }
                            if spin_start.elapsed() >= BG_SPIN || t.elapsed() >= ACTIVE_WINDOW {
                                break;
                            }
                            if last_ping.elapsed() >= KEEPALIVE_PERIOD {
                                let _ = f.read_at(&mut page.0, 0);
                                last_ping = Instant::now();
                            }
                            for _ in 0..64 {
                                std::hint::spin_loop();
                            }
                        }
                    }
                    let job = {
                        let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
                        while s.job.is_none() && !s.closed {
                            if st.touched.swap(false, Ordering::SeqCst) {
                                last_active = Some(Instant::now());
                            }
                            let active = last_active.is_some_and(|t| {
                                keepalive.is_some() && t.elapsed() < ACTIVE_WINDOW
                            });
                            if active {
                                let (ns, _) = st
                                    .wake
                                    .wait_timeout(s, KEEPALIVE_PERIOD)
                                    .unwrap_or_else(|e| e.into_inner());
                                s = ns;
                                if s.job.is_none()
                                    && !s.closed
                                    && let Some(f) = &keepalive
                                {
                                    drop(s);
                                    let _ = f.read_at(&mut page.0, 0);
                                    s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
                                }
                            } else {
                                st.sleeping.store(true, Ordering::SeqCst);
                                if st.touched.swap(false, Ordering::SeqCst) {
                                    st.sleeping.store(false, Ordering::Release);
                                    last_active = Some(Instant::now());
                                    continue;
                                }
                                s = st.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                                st.sleeping.store(false, Ordering::Release);
                            }
                        }
                        st.has_job.store(false, Ordering::Release);
                        match s.job.take() {
                            Some(j) => j,
                            None => break,
                        }
                    };
                    let mut guard = BgPanicGuard {
                        state: &st,
                        completed: false,
                    };
                    let res = run_bg_job(job);
                    guard.completed = true;
                    let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
                    s.done = Some(res);
                    st.has_done.store(true, Ordering::Release);
                    st.finished.notify_one();
                    drop(s);
                    last_active = Some(Instant::now());
                }
            })?;
        Ok(Self {
            state,
            spin,
            handle: Some(handle),
        })
    }

    fn touch(&self) {
        if !self.spin {
            return;
        }
        self.state.touched.store(true, Ordering::SeqCst);
        if self.state.sleeping.load(Ordering::SeqCst) {
            let _s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            self.state.wake.notify_one();
        }
    }

    fn submit(&self, job: BgJob) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        s.job = Some(job);
        self.state.has_job.store(true, Ordering::Release);
        self.state.wake.notify_one();
    }

    fn take(&self) -> BgDone {
        if self.spin {
            let spin_start = Instant::now();
            while !self.state.has_done.load(Ordering::Acquire) {
                if spin_start.elapsed() >= TAKE_SPIN {
                    break;
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
        }
        self.wait().expect("ple background worker panicked")
    }

    /// Waits for the running job and takes its result.
    fn wait(&self) -> Option<BgDone> {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.done.is_none() && !s.panicked {
            s = self
                .state
                .finished
                .wait(s)
                .unwrap_or_else(|e| e.into_inner());
        }
        self.state.has_done.store(false, Ordering::Release);
        s.done.take()
    }
}

impl Drop for BgWorker {
    fn drop(&mut self) {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.closed = true;
            self.state.has_job.store(true, Ordering::Release);
            self.state.wake.notify_one();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub(super) enum StoreState {
    Idle(Box<super::PleInner>),
    Prefetch,
    Warm,
    ReadyPrefetch(Box<PrefetchDone>),
    Empty,
}

impl StoreState {
    pub(super) fn is_busy(&self) -> bool {
        matches!(self, Self::Prefetch | Self::Warm | Self::ReadyPrefetch(_))
    }

    pub(super) fn take_idle(&mut self, bg: Option<&BgWorker>) -> Box<super::PleInner> {
        match std::mem::replace(self, Self::Empty) {
            Self::Idle(inner) => inner,
            Self::ReadyPrefetch(done) => done.rollback(),
            Self::Prefetch | Self::Warm => match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) => done.rollback(),
                BgDone::Warm(inner) => inner,
            },
            Self::Empty => unreachable!("ple state empty"),
        }
    }

    pub(super) fn reclaim(&mut self, bg: Option<&BgWorker>) -> &mut super::PleInner {
        if !matches!(self, Self::Idle(_)) {
            let inner = self.take_idle(bg);
            *self = Self::Idle(inner);
        }
        let Self::Idle(inner) = self else {
            unreachable!();
        };
        inner
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn take_prefetch_out(
        &mut self,
        bg: Option<&BgWorker>,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        packed: bool,
    ) -> Option<io::Result<PrefetchOut>> {
        let done = match std::mem::replace(self, Self::Empty) {
            Self::Prefetch => match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) => done,
                BgDone::Warm(inner) => {
                    *self = Self::Idle(inner);
                    return None;
                }
            },
            Self::ReadyPrefetch(done) => done,
            other => {
                *self = other;
                return None;
            }
        };
        let sp = &done.spec;
        if sp.packed == packed
            && sp.filled == filled
            && sp.own == own
            && sp.inv.as_deref() == inv
            && sp.shard == shard
            && sp.rows == rows
        {
            *self = Self::Idle(done.inner);
            return Some(done.result);
        }
        *self = Self::Idle(done.rollback());
        None
    }

    pub(super) fn take_prefetch(
        &mut self,
        bg: Option<&BgWorker>,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> Option<io::Result<tessera_interp::Tensor>> {
        let res = self
            .take_prefetch_out(bg, rows, filled, own, inv, None, false)?
            .map(PrefetchOut::into_f32);
        let Self::Idle(inner) = self else {
            unreachable!();
        };
        let (width, out_rows) = (inner.embed_dim, own.map_or(filled, |(lo, hi)| hi - lo));
        Some(res.map(|out| tessera_interp::Tensor::f32(vec![out_rows, width], out)))
    }

    pub(super) fn finish(&mut self, bg: Option<&BgWorker>) {
        match std::mem::replace(self, Self::Empty) {
            Self::Prefetch | Self::Warm => {
                if let Some(bg) = bg {
                    let _ = bg.wait();
                }
            }
            Self::Idle(_) | Self::ReadyPrefetch(_) | Self::Empty => {}
        }
    }
}

impl super::TableReader {
    pub(super) fn prewarm_direct(&mut self) -> io::Result<()> {
        if !self.cfg.multipliers.is_empty() || self.cfg.heads() != 1 || self.scale_bytes > 0 {
            return Ok(());
        }
        let rows = (self.cfg.vocab_sizes[0] as usize).min(self.tags.len());
        if rows == 0 {
            return Ok(());
        }
        let rb = self.disk_bytes;
        let chunk = (4 * 1024 * 1024 / rb).max(1).min(rows);
        let mut buf = vec![0u8; chunk * rb];
        let start_row = self.cfg.offsets[0] as u64;
        let end_row = start_row + rows as u64;
        let mut row = start_row;
        let mut shard_idx = self.shard_for(row);
        while row < end_row {
            let (file_idx, data_offset, row_start, row_end) = {
                let s = &self.shards[shard_idx];
                (s.file_idx, s.data_offset, s.row_start, s.row_end)
            };
            let avail = (row_end - row).min(end_row - row) as usize;
            let take = avail.min(chunk);
            let bytes = take * rb;
            let at = data_offset + (row - row_start) * rb as u64;
            self.files[file_idx].read_exact_at(&mut buf[..bytes], at)?;
            for i in 0..take {
                let row_id = row + i as u64;
                let idx = self.insert_slot(row_id, false);
                let dst = idx * self.cache_bytes;
                let src = i * rb;
                self.data[dst..dst + self.cache_bytes]
                    .copy_from_slice(&buf[src..src + self.cache_bytes]);
                self.tags[idx] = row_id;
            }
            row += take as u64;
            if row == row_end {
                shard_idx += 1;
            }
        }
        Ok(())
    }
}

fn contiguous_slot_runs(rows: &[crate::Row]) -> bool {
    let mut seen = [0u64; 4];
    let mut cur_slot = u32::MAX;
    let mut next_pos = 0u32;
    for r in rows {
        if r.slot == cur_slot {
            if r.position != next_pos {
                return false;
            }
            let Some(p) = next_pos.checked_add(1) else {
                return false;
            };
            next_pos = p;
        } else {
            let s = r.slot as usize;
            if s >= 256 || (seen[s / 64] & (1u64 << (s % 64))) != 0 {
                return false;
            }
            seen[s / 64] |= 1u64 << (s % 64);
            cur_slot = r.slot;
            let Some(p) = r.position.checked_add(1) else {
                return false;
            };
            next_pos = p;
        }
    }
    true
}

impl super::PleInner {
    /// Computes n-gram row IDs and miss spans without mutating `tokens`.
    pub(super) fn prepare_warm_rows(
        &mut self,
        rows: &[crate::Row],
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> bool {
        if rows.is_empty() || !super::valid_inv(rows.len(), None, inv) {
            return false;
        }
        let max_ctx = self
            .tables
            .iter()
            .map(|t| t.cfg.multipliers.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let total_heads = self.total_heads();
        self.ids_buf.resize(total_heads, 0);
        for q in &mut self.jobs {
            q.clear();
        }
        let head_shard =
            (own.is_none() && inv.is_none() && rows.len() <= super::format::HEAD_SHARD_MAX_ROWS)
                .then_some(self.shard)
                .flatten();
        let last_r = rows.len().saturating_sub(1);
        let need_last = inv.is_none() && own.is_some_and(|(_, hi)| hi > rows.len());
        let is_mine = |r| {
            let dst = inv.map_or(r, |v| v[r] as usize);
            own.is_none_or(|(lo, hi)| (lo..hi).contains(&dst) || (need_last && r == last_r))
        };
        if contiguous_slot_runs(rows) {
            let mut cur_slot = u32::MAX;
            let mut run_start = 0usize;
            let mut pos0 = 0usize;
            for (r, row) in rows.iter().enumerate() {
                if row.slot != cur_slot {
                    cur_slot = row.slot;
                    run_start = r;
                    pos0 = row.position as usize;
                }
                if !is_mine(r) {
                    continue;
                }
                let s = row.slot as usize;
                let pos = row.position as usize;
                let win = (pos + 1).min(max_ctx);
                let start = pos + 1 - win;
                self.warm_hist.clear();
                let base = self.tokens.get(s);
                for p in start..=pos {
                    let t = if p >= pos0 {
                        rows[run_start + (p - pos0)].token as i32
                    } else {
                        base.and_then(|v| v.get(p))
                            .copied()
                            .unwrap_or(self.pad_token)
                    };
                    self.warm_hist.push(t);
                }
                super::hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.warm_hist,
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids_buf(None, head_shard);
            }
        } else {
            let mut scratch: std::collections::HashMap<
                usize,
                (bool, std::collections::HashMap<usize, i32>),
            > = std::collections::HashMap::new();
            for (r, row) in rows.iter().enumerate() {
                let s = row.slot as usize;
                let pos = row.position as usize;
                let tok = row.token as i32;
                let (reset, written) = scratch
                    .entry(s)
                    .or_insert_with(|| (false, std::collections::HashMap::new()));
                if pos == 0 {
                    *reset = true;
                    written.clear();
                }
                written.insert(pos, tok);
                if !is_mine(r) {
                    continue;
                }
                let win = (pos + 1).min(max_ctx);
                let start = pos + 1 - win;
                self.warm_hist.clear();
                let base = self.tokens.get(s);
                for p in start..=pos {
                    let t = if let Some(&v) = written.get(&p) {
                        v
                    } else if !*reset {
                        base.and_then(|v| v.get(p))
                            .copied()
                            .unwrap_or(self.pad_token)
                    } else {
                        self.pad_token
                    };
                    self.warm_hist.push(t);
                }
                super::hash_all_tables(
                    self.tables.iter().map(|t| &t.cfg),
                    &self.warm_hist,
                    self.pad_token,
                    self.stop_at_eos,
                    &mut self.ids_buf,
                );
                self.queue_ids_buf(None, head_shard);
            }
        }
        let mut any = false;
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            any |= table.prepare(jobs, None);
        }
        any
    }
}

fn first_direct(inner: &super::PleInner) -> Option<Arc<std::fs::File>> {
    inner
        .tables
        .iter()
        .flat_map(|t| t.direct_files.iter())
        .flatten()
        .next()
        .cloned()
}

impl super::PleStore {
    fn ensure_bg(&mut self, keepalive: Option<Arc<std::fs::File>>) -> Option<&BgWorker> {
        if self.bg.is_none() {
            self.bg = BgWorker::spawn(keepalive).ok();
        }
        self.bg.as_ref()
    }

    pub(super) fn touch_direct_keepalive(&mut self) {
        if let Some(bg) = &self.bg {
            bg.touch();
            return;
        }
        let ka = match &self.state {
            StoreState::Idle(inner) => first_direct(inner),
            _ => None,
        };
        if ka.is_some()
            && let Some(bg) = self.ensure_bg(ka)
        {
            bg.touch();
        }
    }

    /// Queues the next prefill chunk for background prefetch.
    pub fn set_hint(&mut self, rows: Vec<crate::Row>) {
        self.hint = Some((rows, HintMode::Auto));
    }

    /// Queues a linear (unpermuted) prefill chunk for prefetch.
    pub fn set_hint_linear(&mut self, rows: Vec<crate::Row>) {
        self.hint = Some((rows, HintMode::Linear));
    }

    /// Queues an order-free prefill chunk for background prefetch.
    pub fn set_hint_discard(&mut self, rows: Vec<crate::Row>) {
        self.hint = Some((rows, HintMode::Discard));
    }

    /// Launches background prefetch for any queued prefill chunk.
    pub fn start_hint(&mut self, bucket: impl FnOnce(usize) -> usize) {
        self.start_hint_owned(bucket, |_| None);
    }

    /// Prefetches an owned slice of the next chunk.
    pub fn start_hint_owned(
        &mut self,
        bucket: impl FnOnce(usize) -> usize,
        own: impl FnOnce(usize) -> Option<(usize, usize)>,
    ) {
        self.start_hint_inv(bucket, |_, nf| (own(nf), None));
    }

    /// Prefetches the next chunk with optional owned slice and `inv`.
    pub fn start_hint_inv(
        &mut self,
        bucket: impl FnOnce(usize) -> usize,
        plan: impl FnOnce(&[crate::Row], usize) -> (Option<(usize, usize)>, Option<Vec<u32>>),
    ) {
        self.start_hint_plan(bucket, |rows, nf, _, _| plan(rows, nf));
    }

    /// Prefetches the next chunk, passing `(allow_zz, force_zz)` flags.
    pub fn start_hint_plan(
        &mut self,
        bucket: impl FnOnce(usize) -> usize,
        plan: impl FnOnce(
            &[crate::Row],
            usize,
            bool,
            bool,
        ) -> (Option<(usize, usize)>, Option<Vec<u32>>),
    ) {
        if let Some((rows, mode)) = self.hint.take() {
            let filled = bucket(rows.len());
            let (allow_zz, force_zz) = match mode {
                HintMode::Auto => (true, false),
                HintMode::Linear => (false, false),
                HintMode::Discard => (true, true),
            };
            let (own, inv) = plan(&rows, filled, allow_zz, force_zz);
            if !super::valid_inv(rows.len(), Some(filled), inv.as_deref()) {
                return;
            }
            self.prefetch_next_inv(rows, filled, own, inv, None);
        }
    }

    /// Prefetches this rank's head shard in background for decode.
    pub fn prefetch_head_shard(&mut self, rows: Vec<crate::Row>, rank: usize, world: usize) {
        if rows.is_empty() {
            return;
        }
        if self.last_warm == rows {
            self.touch_direct_keepalive();
            return;
        }
        self.last_warm.clear();
        self.last_warm.extend_from_slice(&rows);
        let filled = rows.len();
        if !self.launch_prefetch(rows.clone(), filled, None, None, Some((rank, world))) {
            let warm_ok = self
                .state
                .reclaim(self.bg.as_ref())
                .prepare_warm_rows(&rows, None, None);
            if warm_ok {
                self.submit_warm();
            } else {
                self.touch_direct_keepalive();
            }
        }
    }

    fn submit_warm(&mut self) {
        let inner = self.state.take_idle(self.bg.as_ref());
        let ka = self.bg.is_none().then(|| first_direct(&inner)).flatten();
        if let Some(bg) = self.ensure_bg(ka) {
            bg.submit(BgJob::Warm(inner));
            self.state = StoreState::Warm;
        } else {
            let BgDone::Warm(inner) = run_bg_job(BgJob::Warm(inner)) else {
                unreachable!();
            };
            self.state = StoreState::Idle(inner);
        }
    }

    fn launch_prefetch(
        &mut self,
        rows: Vec<crate::Row>,
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<Vec<u32>>,
        shard: Option<(usize, usize)>,
    ) -> bool {
        if rows.is_empty() {
            return false;
        }
        let inner = self.state.reclaim(self.bg.as_ref());
        let Some(saved) = SavedTokens::capture(&inner.tokens, &rows) else {
            return false;
        };
        let inner = self.state.take_idle(self.bg.as_ref());
        let ka = self.bg.is_none().then(|| first_direct(&inner)).flatten();
        let spec = PrefetchSpec {
            rows,
            filled,
            own,
            inv,
            shard,
            packed: self.packed_prefetch,
        };
        let job = BgJob::Prefetch(inner, spec, saved);
        self.state = if let Some(bg) = self.ensure_bg(ka) {
            bg.submit(job);
            StoreState::Prefetch
        } else {
            match run_bg_job(job) {
                BgDone::Prefetch(done) => StoreState::ReadyPrefetch(done),
                BgDone::Warm(inner) => StoreState::Idle(inner),
            }
        };
        true
    }

    pub(super) fn prefetch_next_inv(
        &mut self,
        rows: Vec<crate::Row>,
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<Vec<u32>>,
        shard: Option<(usize, usize)>,
    ) {
        self.last_warm.clear();
        let _ = self.launch_prefetch(rows, filled, own, inv, shard);
    }

    /// Whether a background prefetch or warm task is in flight.
    pub fn is_busy(&self) -> bool {
        self.state.is_busy()
    }

    /// Warms cache entries for `rows` without mutating token history.
    pub fn warm_rows(&mut self, rows: &[crate::Row]) {
        self.warm_rows_inv(rows, None, None);
    }

    /// Warms cache entries for `own` rows without mutating token history.
    pub fn warm_rows_owned(&mut self, rows: &[crate::Row], own: Option<(usize, usize)>) {
        self.warm_rows_inv(rows, own, None);
    }

    /// Warms cache entries for `own` rows with optional `inv`.
    pub fn warm_rows_inv(
        &mut self,
        rows: &[crate::Row],
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) {
        if rows.is_empty() || !super::valid_inv(rows.len(), None, inv) {
            return;
        }
        if self.last_warm == rows {
            self.touch_direct_keepalive();
            return;
        }
        self.last_warm.clear();
        self.last_warm.extend_from_slice(rows);
        if !self
            .state
            .reclaim(self.bg.as_ref())
            .prepare_warm_rows(rows, own, inv)
        {
            self.touch_direct_keepalive();
            return;
        }
        self.submit_warm();
    }

    /// Fills owned (or full) embeddings, padding the tail.
    pub fn fill_owned(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
    ) -> io::Result<tessera_interp::Tensor> {
        self.fill_owned_inv(rows, filled, own, None)
    }

    pub(super) fn fill_out(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
        shard: Option<(usize, usize)>,
        packed: bool,
    ) -> io::Result<PrefetchOut> {
        if !super::valid_inv(rows.len(), Some(filled), inv) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid PLE inverse permutation",
            ));
        }
        self.last_warm.clear();
        let res = match self.state.take_prefetch_out(
            self.bg.as_ref(),
            rows,
            filled,
            own,
            inv,
            shard,
            packed,
        ) {
            Some(r) => r,
            None => {
                let inner = self.state.reclaim(self.bg.as_ref());
                if packed {
                    inner
                        .fill_packed_vec(rows, filled, own, inv, shard)
                        .map(PrefetchOut::Packed)
                } else {
                    inner
                        .fill_vec(rows, filled, own, inv, shard)
                        .map(PrefetchOut::F32)
                }
            }
        };
        self.touch_direct_keepalive();
        res
    }

    /// Fills owned (or full) embeddings placed by optional zigzag `inv`.
    pub fn fill_owned_inv(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> io::Result<tessera_interp::Tensor> {
        let out = self
            .fill_out(rows, filled, own, inv, None, false)?
            .into_f32();
        let out_rows = own.map_or(filled, |(lo, hi)| hi - lo);
        Ok(tessera_interp::Tensor::f32(
            vec![out_rows, self.embed_dim],
            out,
        ))
    }

    /// Warms cache entries for owned `rows` without mutating history.
    pub fn warm_cache(&mut self, rows: Vec<crate::Row>) {
        self.warm_rows(&rows);
    }
}
