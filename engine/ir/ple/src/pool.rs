//! Persistent worker pool and background prefetch for host PLE reads.

use super::shard::PrefetchOut;
use std::collections::HashSet;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use tessera_kv::file_at::FileExt;
pub(crate) use tessera_kv::read_pool::{ReadPool, read_multi};
pub(crate) use tessera_kv::uring_pool::SpanIo as MultiSpan;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HintMode {
    Auto,
    Linear,
    Discard,
}

const MAX_SAVE_REWIND: usize = 256;
const SLOT_DECODE: usize = 0;
const SLOT_PREFILL: usize = 1;
const SLOT_CAPS: [usize; 2] = [super::format::HEAD_SHARD_MAX_ROWS, 8192];

pub(super) struct FetchQuery<'a>(
    pub(super) &'a [crate::Row],
    pub(super) usize,
    pub(super) Option<(usize, usize)>,
    pub(super) Option<&'a [u32]>,
    pub(super) Option<(usize, usize)>,
    pub(super) bool,
);

type PreCtx = Vec<(usize, usize, i32)>;

fn capture_ctx(inner: &super::PleInner, rows: &[crate::Row]) -> PreCtx {
    let k = inner.max_ctx();
    if k <= 1 {
        return Vec::new();
    }
    let (mut out, mut cleared, mut seen) = (Vec::new(), HashSet::new(), HashSet::new());
    for r in rows {
        let (s, pos) = (r.slot as usize, r.position as usize);
        if pos == 0 {
            cleared.insert(s);
        } else if !cleared.contains(&s) {
            out.extend(
                (pos.saturating_sub(k - 1)..pos)
                    .filter(|&p| seen.insert((s, p)))
                    .map(|p| (s, p, inner.tok_at(s, p))),
            );
        }
        seen.insert((s, pos));
    }
    out
}

struct SavedTokens {
    slots: usize,
    tails: Vec<(usize, usize, Vec<i32>)>,
}

impl SavedTokens {
    fn capture(tokens: &[Vec<i32>], rows: &[crate::Row]) -> Option<Self> {
        let mut touched: Vec<(usize, usize, bool)> = Vec::new();
        for r in rows {
            let (s, pos) = (r.slot as usize, r.position as usize);
            if s >= tokens.len() {
                continue;
            }
            match touched.iter_mut().find(|e| e.0 == s) {
                Some(e) => (e.1, e.2) = (e.1.min(pos), e.2 | (pos == 0)),
                None => touched.push((s, pos, pos == 0)),
            }
        }
        let tails = touched
            .into_iter()
            .map(|(s, min_pos, has_zero)| {
                let old = &tokens[s];
                let cut = if has_zero { 0 } else { min_pos.min(old.len()) };
                (old.len() - cut <= MAX_SAVE_REWIND).then(|| (s, cut, old[cut..].to_vec()))
            })
            .collect::<Option<Vec<_>>>()?;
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

impl PrefetchSpec {
    fn query(&self) -> FetchQuery<'_> {
        FetchQuery(
            &self.rows,
            self.filled,
            self.own,
            self.inv.as_deref(),
            self.shard,
            self.packed,
        )
    }

    fn matches(&self, q: &FetchQuery<'_>) -> bool {
        self.packed == q.5
            && self.filled == q.1
            && self.own == q.2
            && self.inv.as_deref() == q.3
            && self.shard == q.4
            && self.rows == q.0
    }
}

struct ReadyBuf {
    spec: PrefetchSpec,
    ctx: PreCtx,
    slots: Vec<u32>,
    out: PrefetchOut,
}

enum BgJob {
    Prefetch(Box<super::PleInner>, PrefetchSpec, SavedTokens, PreCtx),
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
    ctx: PreCtx,
    result: io::Result<PrefetchOut>,
}

impl PrefetchDone {
    fn park(mut self, slot: usize) -> (Box<super::PleInner>, Option<ReadyBuf>) {
        self.saved.restore(&mut self.inner);
        let fit = self.spec.rows.len().max(self.spec.filled) <= SLOT_CAPS[slot];
        let ready = fit.then(|| self.result.ok()).flatten().map(|out| {
            let mut slots: Vec<u32> = self.spec.rows.iter().map(|r| r.slot).collect();
            slots.sort_unstable();
            slots.dedup();
            ReadyBuf {
                spec: self.spec,
                ctx: self.ctx,
                slots,
                out,
            }
        });
        (self.inner, ready)
    }
}

#[derive(Default)]
struct BgShared {
    job: Option<BgJob>,
    done: Option<BgDone>,
    closed: bool,
    panicked: bool,
}

const SPIN_LIMIT: Duration = Duration::from_millis(2);
const KEEPALIVE_PERIOD: Duration = Duration::from_millis(5);
const ACTIVE_WINDOW: Duration = Duration::from_millis(1000);

#[repr(C, align(4096))]
struct KeepalivePage([u8; 4096]);

#[derive(Default)]
struct BgState {
    shared: Mutex<BgShared>,
    wake: Condvar,
    finished: Condvar,
    has_job: AtomicBool,
    has_done: AtomicBool,
    touched: AtomicBool,
    sleeping: AtomicBool,
}

impl BgState {
    fn lock(&self) -> MutexGuard<'_, BgShared> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn spin_until(limit: Duration, mut stop: impl FnMut() -> bool) {
    let start = Instant::now();
    while !stop() && start.elapsed() < limit {
        for _ in 0..64 {
            std::hint::spin_loop();
        }
    }
}

struct BgPanicGuard<'a> {
    state: &'a BgState,
    completed: bool,
}

impl Drop for BgPanicGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            let mut s = self.state.lock();
            s.panicked = true;
            s.closed = true;
            self.state.has_done.store(true, Ordering::Release);
            self.state.finished.notify_one();
        }
    }
}

fn run_bg_job(job: BgJob) -> BgDone {
    match job {
        BgJob::Prefetch(mut inner, spec, saved, ctx) => {
            let result = inner.fill_spec(&spec.query());
            BgDone::Prefetch(Box::new(PrefetchDone {
                inner,
                spec,
                saved,
                ctx,
                result,
            }))
        }
        BgJob::Warm(mut inner) => {
            let _ = inner.run_spans(None);
            BgDone::Warm(inner)
        }
    }
}

fn bg_loop(st: Arc<BgState>, keepalive: Option<Arc<std::fs::File>>) {
    let mut page = Box::new(KeepalivePage([0u8; 4096]));
    let mut last_active: Option<Instant> = None;
    loop {
        if let Some(mut t) = last_active
            && keepalive.is_some()
        {
            spin_until(SPIN_LIMIT, || {
                if st.has_job.load(Ordering::Acquire) {
                    return true;
                }
                if st.touched.swap(false, Ordering::AcqRel) {
                    t = Instant::now();
                    last_active = Some(t);
                }
                t.elapsed() >= ACTIVE_WINDOW
            });
        }
        let job = {
            let mut s = st.lock();
            while s.job.is_none() && !s.closed {
                if st.touched.swap(false, Ordering::SeqCst) {
                    last_active = Some(Instant::now());
                }
                let active =
                    last_active.is_some_and(|t| keepalive.is_some() && t.elapsed() < ACTIVE_WINDOW);
                if active {
                    s = st
                        .wake
                        .wait_timeout(s, KEEPALIVE_PERIOD)
                        .unwrap_or_else(PoisonError::into_inner)
                        .0;
                    if s.job.is_none()
                        && !s.closed
                        && let Some(f) = &keepalive
                    {
                        drop(s);
                        let _ = f.read_at(&mut page.0, 0);
                        s = st.lock();
                    }
                } else {
                    st.sleeping.store(true, Ordering::SeqCst);
                    if st.touched.swap(false, Ordering::SeqCst) {
                        st.sleeping.store(false, Ordering::Release);
                        last_active = Some(Instant::now());
                        continue;
                    }
                    s = st.wake.wait(s).unwrap_or_else(PoisonError::into_inner);
                    st.sleeping.store(false, Ordering::Release);
                }
            }
            st.has_job.store(false, Ordering::Release);
            let Some(j) = s.job.take() else { break };
            j
        };
        let mut guard = BgPanicGuard {
            state: &st,
            completed: false,
        };
        let res = run_bg_job(job);
        guard.completed = true;
        {
            let mut s = st.lock();
            s.done = Some(res);
            st.has_done.store(true, Ordering::Release);
            st.finished.notify_one();
        }
        last_active = Some(Instant::now());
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
        let (spin, state) = (keepalive.is_some(), Arc::new(BgState::default()));
        let st = Arc::clone(&state);
        let handle = std::thread::Builder::new()
            .name("ple-bg".into())
            .spawn(move || bg_loop(st, keepalive))?;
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
            let _s = self.state.lock();
            self.state.wake.notify_one();
        }
    }

    fn submit(&self, job: BgJob) {
        let mut s = self.state.lock();
        s.job = Some(job);
        self.state.has_job.store(true, Ordering::Release);
        self.state.wake.notify_one();
    }

    fn take(&self) -> BgDone {
        if self.spin {
            spin_until(SPIN_LIMIT, || self.state.has_done.load(Ordering::Acquire));
        }
        self.wait().expect("ple background worker panicked")
    }

    fn wait(&self) -> Option<BgDone> {
        let mut s = self.state.lock();
        while s.done.is_none() && !s.panicked {
            s = self
                .state
                .finished
                .wait(s)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.state.has_done.store(false, Ordering::Release);
        s.done.take()
    }
}

impl Drop for BgWorker {
    fn drop(&mut self) {
        self.state.lock().closed = true;
        self.state.has_job.store(true, Ordering::Release);
        self.state.wake.notify_one();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

enum BgStatus {
    Idle(Box<super::PleInner>),
    Busy(Option<usize>),
    Empty,
}

pub(super) struct StoreState {
    bg: BgStatus,
    bufs: [Option<ReadyBuf>; 2],
}

impl StoreState {
    pub(super) fn idle(inner: super::PleInner) -> Self {
        Self {
            bg: BgStatus::Idle(Box::new(inner)),
            bufs: [None, None],
        }
    }

    pub(super) fn is_busy(&self) -> bool {
        matches!(self.bg, BgStatus::Busy(_)) || self.bufs.iter().any(Option::is_some)
    }

    pub(super) fn clear_bufs(&mut self) {
        self.bufs = [None, None];
    }

    pub(super) fn drop_overlap(&mut self, rows: &[crate::Row]) {
        for b in &mut self.bufs {
            if b.as_ref()
                .is_some_and(|r| rows.iter().any(|x| r.slots.binary_search(&x.slot).is_ok()))
            {
                *b = None;
            }
        }
    }

    fn drain_bg(&mut self, bg: Option<&BgWorker>) -> Box<super::PleInner> {
        match std::mem::replace(&mut self.bg, BgStatus::Empty) {
            BgStatus::Idle(inner) => inner,
            BgStatus::Busy(slot) => match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) => match slot {
                    Some(s) => {
                        let (inner, ready) = done.park(s);
                        self.bufs[s] = ready;
                        inner
                    }
                    None => {
                        let (mut inner, saved) = (done.inner, done.saved);
                        saved.restore(&mut inner);
                        inner
                    }
                },
                BgDone::Warm(inner) => inner,
            },
            BgStatus::Empty => unreachable!("ple state empty"),
        }
    }

    pub(super) fn reclaim(&mut self, bg: Option<&BgWorker>) -> &mut super::PleInner {
        if !matches!(self.bg, BgStatus::Idle(_)) {
            self.bg = BgStatus::Idle(self.drain_bg(bg));
        }
        let BgStatus::Idle(inner) = &mut self.bg else {
            unreachable!()
        };
        inner
    }

    fn take_ready(&mut self, slot: usize, q: &FetchQuery<'_>) -> Option<PrefetchOut> {
        if !self.bufs[slot].as_ref().is_some_and(|b| b.spec.matches(q)) {
            return None;
        }
        let buf = self.bufs[slot].take()?;
        let BgStatus::Idle(inner) = &mut self.bg else {
            unreachable!()
        };
        if !buf.ctx.iter().all(|&(s, p, w)| inner.tok_at(s, p) == w) {
            return None;
        }
        inner.apply_tokens(&buf.spec.rows);
        inner.tables.iter_mut().for_each(|t| t.spans.clear());
        self.drop_overlap(&buf.spec.rows);
        Some(buf.out)
    }

    pub(super) fn take_prefetch_out(
        &mut self,
        bg: Option<&BgWorker>,
        q: &FetchQuery<'_>,
    ) -> Option<io::Result<PrefetchOut>> {
        if let BgStatus::Busy(Some(slot)) = self.bg {
            self.bg = BgStatus::Empty;
            match bg.expect("ple bg worker").take() {
                BgDone::Prefetch(done) if done.spec.matches(q) => {
                    self.bg = BgStatus::Idle(done.inner);
                    self.drop_overlap(q.0);
                    return Some(done.result);
                }
                BgDone::Prefetch(done) => {
                    let (inner, ready) = done.park(slot);
                    (self.bufs[slot], self.bg) = (ready, BgStatus::Idle(inner));
                    return self.take_ready(1 - slot, q).map(Ok);
                }
                BgDone::Warm(inner) => self.bg = BgStatus::Idle(inner),
            }
        }
        let _ = self.reclaim(bg);
        self.take_ready(SLOT_DECODE, q)
            .or_else(|| self.take_ready(SLOT_PREFILL, q))
            .map(Ok)
    }

    pub(super) fn finish(&mut self, bg: Option<&BgWorker>) {
        self.bufs = [None, None];
        if matches!(
            std::mem::replace(&mut self.bg, BgStatus::Empty),
            BgStatus::Busy(_)
        ) && let Some(bg) = bg
        {
            let _ = bg.wait();
        }
    }
}

fn contiguous_slot_runs(rows: &[crate::Row]) -> bool {
    let (mut seen, mut cur_slot, mut next_pos) = ([0u64; 4], u32::MAX, 0u32);
    for r in rows {
        if r.slot == cur_slot {
            if r.position != next_pos {
                return false;
            }
        } else {
            let s = r.slot as usize;
            if s >= 256 || (seen[s / 64] & (1u64 << (s % 64))) != 0 {
                return false;
            }
            seen[s / 64] |= 1u64 << (s % 64);
            cur_slot = r.slot;
        }
        let Some(p) = r.position.checked_add(1) else {
            return false;
        };
        next_pos = p;
    }
    true
}

impl super::PleInner {
    fn max_ctx(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.cfg.multipliers.len().max(1))
            .max()
            .unwrap_or(1)
    }

    fn tok_at(&self, s: usize, p: usize) -> i32 {
        let row = self.tokens.get(s).and_then(|v| v.get(p));
        row.copied().unwrap_or(self.pad_token)
    }

    pub(super) fn apply_tokens(&mut self, rows: &[crate::Row]) {
        for row in rows {
            let (s, pos, tok) = (row.slot as usize, row.position as usize, row.token as i32);
            self.ensure_slot(s);
            if pos == 0 {
                self.tokens[s].clear();
            }
            if self.tokens[s].len() <= pos {
                self.tokens[s].resize(pos + 1, self.pad_token);
            }
            self.tokens[s][pos] = tok;
        }
    }

    /// Computes n-gram row IDs and miss spans without mutating `tokens`.
    pub(super) fn prepare_warm_rows(
        &mut self,
        rows: &[crate::Row],
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> bool {
        if rows.is_empty() {
            return false;
        }
        let max_ctx = self.max_ctx();
        self.prep_jobs();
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
            let (mut cur_slot, mut run_start, mut pos0) = (u32::MAX, 0usize, 0usize);
            for (r, row) in rows.iter().enumerate() {
                if row.slot != cur_slot {
                    (cur_slot, run_start, pos0) = (row.slot, r, row.position as usize);
                }
                if is_mine(r) {
                    let at =
                        |p: usize| (p >= pos0).then(|| rows[run_start + (p - pos0)].token as i32);
                    self.queue_warm(row, max_ctx, head_shard, at);
                }
            }
        } else {
            let mut scratch = std::collections::HashMap::new();
            for (r, row) in rows.iter().enumerate() {
                let (s, pos, tok) = (row.slot as usize, row.position as usize, row.token as i32);
                let (reset, written) = scratch
                    .entry(s)
                    .or_insert_with(|| (false, std::collections::HashMap::new()));
                if pos == 0 {
                    *reset = true;
                    written.clear();
                }
                written.insert(pos, tok);
                if is_mine(r) {
                    let (reset, pad) = (*reset, self.pad_token);
                    let at = |p: usize| written.get(&p).copied().or(reset.then_some(pad));
                    self.queue_warm(row, max_ctx, head_shard, at);
                }
            }
        }
        self.tables
            .iter_mut()
            .zip(&self.jobs)
            .fold(false, |any, (t, j)| any | t.prepare(j, None))
    }

    /// Queues row IDs of `row`. `token_at` overrides stored history.
    fn queue_warm(
        &mut self,
        row: &crate::Row,
        max_ctx: usize,
        shard: Option<(usize, usize)>,
        token_at: impl Fn(usize) -> Option<i32>,
    ) {
        let (s, pos) = (row.slot as usize, row.position as usize);
        self.warm_hist.clear();
        for p in pos + 1 - (pos + 1).min(max_ctx)..=pos {
            let tok = token_at(p).unwrap_or_else(|| self.tok_at(s, p));
            self.warm_hist.push(tok);
        }
        super::hash_rows(&self.tables, &self.warm_hist, self.eos(), &mut self.ids_buf);
        self.queue_ids(None, shard, false);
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
            return bg.touch();
        }
        let ka = match &self.state.bg {
            BgStatus::Idle(i) => first_direct(i),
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
            let (own, inv) = plan(
                &rows,
                filled,
                mode != HintMode::Linear,
                mode == HintMode::Discard,
            );
            self.last_warm.clear();
            let packed = self.packed_prefetch;
            let spec = PrefetchSpec {
                rows,
                filled,
                own,
                inv,
                shard: None,
                packed,
            };
            let _ = self.launch_prefetch(spec, SLOT_PREFILL);
        }
    }

    /// Prefetches this rank's head shard in background for decode.
    pub fn prefetch_head_shard(&mut self, rows: Vec<crate::Row>, rank: usize, world: usize) {
        if rows.is_empty() {
            return;
        }
        if self.last_warm == rows {
            return self.touch_direct_keepalive();
        }
        self.last_warm.clone_from(&rows);
        let spec = PrefetchSpec {
            filled: rows.len(),
            rows: rows.clone(),
            own: None,
            inv: None,
            shard: Some((rank, world)),
            packed: self.packed_prefetch,
        };
        if !self.launch_prefetch(spec, SLOT_DECODE) {
            if self
                .state
                .reclaim(self.bg.as_ref())
                .prepare_warm_rows(&rows, None, None)
            {
                self.submit_warm();
            } else {
                self.touch_direct_keepalive();
            }
        }
    }

    fn submit_warm(&mut self) {
        let inner = self.state.drain_bg(self.bg.as_ref());
        let ka = self.bg.is_none().then(|| first_direct(&inner)).flatten();
        if let Some(bg) = self.ensure_bg(ka) {
            bg.submit(BgJob::Warm(inner));
            self.state.bg = BgStatus::Busy(None);
        } else if let BgDone::Warm(inner) = run_bg_job(BgJob::Warm(inner)) {
            self.state.bg = BgStatus::Idle(inner);
        }
    }

    fn launch_prefetch(&mut self, spec: PrefetchSpec, slot: usize) -> bool {
        if spec.rows.is_empty() {
            return false;
        }
        let inner = self.state.drain_bg(self.bg.as_ref());
        self.state.bufs[slot] = None;
        let Some(saved) = SavedTokens::capture(&inner.tokens, &spec.rows) else {
            self.state.bg = BgStatus::Idle(inner);
            return false;
        };
        let ctx = capture_ctx(&inner, &spec.rows);
        let ka = self.bg.is_none().then(|| first_direct(&inner)).flatten();
        let job = BgJob::Prefetch(inner, spec, saved, ctx);
        if let Some(bg) = self.ensure_bg(ka) {
            bg.submit(job);
            self.state.bg = BgStatus::Busy(Some(slot));
        } else if let BgDone::Prefetch(done) = run_bg_job(job) {
            let (inner, ready) = done.park(slot);
            (self.state.bufs[slot], self.state.bg) = (ready, BgStatus::Idle(inner));
        }
        true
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
            return self.touch_direct_keepalive();
        }
        self.last_warm.clear();
        self.last_warm.extend_from_slice(rows);
        if self
            .state
            .reclaim(self.bg.as_ref())
            .prepare_warm_rows(rows, own, inv)
        {
            self.submit_warm();
        } else {
            self.touch_direct_keepalive();
        }
    }

    /// Fills owned (or full) embeddings, padding the tail.
    pub fn fill_owned(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
    ) -> io::Result<tessera_mem::Tensor> {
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
        self.last_warm.clear();
        let q = FetchQuery(rows, filled, own, inv, shard, packed);
        let res = match self.state.take_prefetch_out(self.bg.as_ref(), &q) {
            Some(r) => r,
            None => {
                self.state.drop_overlap(rows);
                self.state.reclaim(self.bg.as_ref()).fill_spec(&q)
            }
        };
        self.touch_direct_keepalive();
        res
    }

    /// Ready row counts in the `[decode, prefill]` prefetch buffers.
    #[doc(hidden)]
    pub fn buf_rows(&mut self) -> [Option<usize>; 2] {
        let _ = self.state.reclaim(self.bg.as_ref());
        self.state
            .bufs
            .each_ref()
            .map(|b| b.as_ref().map(|r| r.spec.rows.len()))
    }

    /// Fills owned (or full) embeddings placed by optional zigzag `inv`.
    pub fn fill_owned_inv(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
        own: Option<(usize, usize)>,
        inv: Option<&[u32]>,
    ) -> io::Result<tessera_mem::Tensor> {
        let out = self
            .fill_out(rows, filled, own, inv, None, false)?
            .into_f32();
        Ok(super::owned_tensor(out, filled, own, self.embed_dim))
    }

    /// Warms cache entries for owned `rows` without mutating history.
    pub fn warm_cache(&mut self, rows: Vec<crate::Row>) {
        self.warm_rows(&rows);
    }
}
