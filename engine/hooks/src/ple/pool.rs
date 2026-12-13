//! Persistent work-stealing thread pool for parallel PLE span reads.

use std::fs::File;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use tessera_kv::file_at::FileExt;

/// Persistent reader workers (plus caller) saturating NVMe queue depth.
const READ_WORKERS: usize = 31;

/// Below this span count Linux `WILLNEED` beats waking worker threads.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const WILLNEED_MAX_SPANS: usize = 256;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn fadvise(file: &File, offset: i64, len: i64, advice: std::ffi::c_int) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }

    // SAFETY: `file` owns the descriptor during the call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), offset, len, advice);
    }
}

/// Hints random-access I/O so Linux skips sequential readahead.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn advise_random(file: &File) {
    fadvise(file, 0, 0, 1);
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(super) fn advise_random(_file: &File) {}

/// Queues async page-cache readahead for a small span batch.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn advise_willneed(file: &File, at: u64, bytes: usize) {
    if let (Ok(off), Ok(len)) = (i64::try_from(at), i64::try_from(bytes)) {
        fadvise(file, off, len, 3);
    }
}

pub(crate) struct Span {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) buf_off: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct MultiSpan {
    pub(crate) file: *const File,
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) dst: *mut u8,
}

// SAFETY: Shared across workers while buffers stay disjoint.
unsafe impl Send for MultiSpan {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for MultiSpan {}

#[derive(Clone, Copy)]
pub(crate) struct ReadTask {
    multi: *const MultiSpan,
    len: usize,
}

// SAFETY: Shared only while `read_multi` waits for workers.
unsafe impl Send for ReadTask {}
// SAFETY: Each span writes a disjoint slice of its buffer.
unsafe impl Sync for ReadTask {}

struct PoolShared {
    epoch: u64,
    active: usize,
    closed: bool,
    poisoned: bool,
    task: Option<ReadTask>,
    err: Option<io::Error>,
}

struct PoolState {
    shared: Mutex<PoolShared>,
    wake: Condvar,
    done: Condvar,
    cursor: AtomicUsize,
}

pub(crate) struct ReadPool {
    state: Arc<PoolState>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct WorkerGuard<'a> {
    state: &'a PoolState,
    err: Option<io::Error>,
    finished: bool,
}

impl Drop for WorkerGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        if !self.finished {
            s.poisoned = true;
            s.closed = true;
            if let Some(t) = s.task {
                self.state.cursor.store(t.len, Ordering::Relaxed);
            }
            if s.err.is_none() {
                s.err = Some(io::Error::other("ple read worker panicked"));
            }
            self.state.wake.notify_all();
        } else if s.err.is_none() {
            s.err = self.err.take();
        }
        s.active = s.active.saturating_sub(1);
        if s.active == 0 {
            self.state.done.notify_one();
        }
    }
}

struct WaitGuard<'a> {
    state: &'a PoolState,
}

impl Drop for WaitGuard<'_> {
    fn drop(&mut self) {
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        while s.active > 0 {
            s = self.state.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.task = None;
    }
}

pub(crate) fn drain_spans(task: ReadTask, cursor: &AtomicUsize) -> io::Result<()> {
    // SAFETY: `multi` points to `task.len` valid entries.
    let multi = unsafe { std::slice::from_raw_parts(task.multi, task.len) };
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= task.len {
            return Ok(());
        }
        let m = &multi[i];
        // SAFETY: Each entry owns a disjoint buffer slice.
        let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
        // SAFETY: Caller keeps table files alive during `read_multi`.
        if let Err(e) = unsafe { &*m.file }.read_exact_at(dst, m.at) {
            cursor.store(task.len, Ordering::Relaxed);
            return Err(e);
        }
    }
}

fn worker_loop(st: Arc<PoolState>, run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>) {
    let mut seen = 0u64;
    loop {
        let (task, poisoned) = {
            let mut s = st.shared.lock().unwrap_or_else(|e| e.into_inner());
            while s.epoch == seen && !s.closed {
                s = st.wake.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if s.epoch == seen {
                break;
            }
            seen = s.epoch;
            (s.task.expect("ple task present"), s.poisoned)
        };
        let mut guard = WorkerGuard {
            state: &st,
            err: None,
            finished: false,
        };
        if !poisoned && let Err(e) = run_task(task, &st.cursor) {
            guard.err = Some(e);
        }
        guard.finished = true;
    }
}

impl ReadPool {
    pub(crate) fn new(threads: usize) -> Self {
        Self::new_with(
            threads,
            |f| std::thread::Builder::new().name("ple-read".into()).spawn(f),
            drain_spans,
        )
    }

    pub(crate) fn new_with<F>(
        threads: usize,
        mut spawn: F,
        run_task: fn(ReadTask, &AtomicUsize) -> io::Result<()>,
    ) -> Self
    where
        F: FnMut(Box<dyn FnOnce() + Send + 'static>) -> io::Result<std::thread::JoinHandle<()>>,
    {
        let state = Arc::new(PoolState {
            shared: Mutex::new(PoolShared {
                epoch: 0,
                active: 0,
                closed: false,
                poisoned: false,
                task: None,
                err: None,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            cursor: AtomicUsize::new(0),
        });
        let mut workers = Vec::with_capacity(threads);
        for _ in 0..threads {
            let st = Arc::clone(&state);
            let body: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                worker_loop(st, run_task);
            });
            match spawn(body) {
                Ok(handle) => workers.push(handle),
                Err(_) => break,
            }
        }
        Self { state, workers }
    }

    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn run_task(&self, task: ReadTask) -> io::Result<()> {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            if s.poisoned {
                return Err(io::Error::other("ple read pool poisoned"));
            }
            self.state.cursor.store(0, Ordering::Release);
            s.task = Some(task);
            s.err = None;
            s.active = self.workers.len();
            s.epoch += 1;
            self.state.wake.notify_all();
        }
        let guard = WaitGuard { state: &self.state };
        let caller_err = drain_spans(task, &self.state.cursor).err();
        drop(guard);
        let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
        let worker_err = s.err.take().or_else(|| {
            s.poisoned
                .then(|| io::Error::other("ple read pool poisoned"))
        });
        match caller_err.or(worker_err) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    pub(crate) fn read_multi(&self, multi: &[MultiSpan]) -> io::Result<()> {
        self.run_task(ReadTask {
            multi: multi.as_ptr(),
            len: multi.len(),
        })
    }
}

impl Drop for ReadPool {
    fn drop(&mut self) {
        {
            let mut s = self.state.shared.lock().unwrap_or_else(|e| e.into_inner());
            s.closed = true;
            self.state.wake.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

pub(super) fn read_multi(pool: &mut Option<ReadPool>, spans: &[MultiSpan]) -> io::Result<()> {
    if spans.len() <= 1 {
        for m in spans {
            // SAFETY: Single-span fallback reads directly into owned slice.
            let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
            // SAFETY: Caller keeps all files alive across `read_multi`.
            unsafe { &*m.file }.read_exact_at(dst, m.at)?;
        }
        return Ok(());
    }
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "aarch64", target_arch = "x86_64")
    ))]
    if spans.len() <= WILLNEED_MAX_SPANS {
        for m in spans {
            // SAFETY: Caller keeps all files alive across `read_multi`.
            advise_willneed(unsafe { &*m.file }, m.at, m.bytes);
        }
        for m in spans {
            // SAFETY: Each entry owns a disjoint buffer slice.
            let dst = unsafe { std::slice::from_raw_parts_mut(m.dst, m.bytes) };
            // SAFETY: Caller keeps all files alive across `read_multi`.
            unsafe { &*m.file }.read_exact_at(dst, m.at)?;
        }
        return Ok(());
    }
    pool.get_or_insert_with(|| ReadPool::new(READ_WORKERS))
        .read_multi(spans)
}

pub(super) enum StoreState {
    Idle(super::PleInner),
    Prefetch(std::thread::JoinHandle<super::PrefetchDone>),
    Warm(std::thread::JoinHandle<super::PleInner>),
    Empty,
}

impl StoreState {
    pub(super) fn is_busy(&self) -> bool {
        !matches!(self, Self::Idle(_))
    }

    pub(super) fn take_idle(&mut self) -> super::PleInner {
        match std::mem::replace(self, Self::Empty) {
            Self::Idle(inner) => inner,
            Self::Prefetch(h) => h.join().expect("ple prefetch").rollback(),
            Self::Warm(h) => h.join().expect("ple warm"),
            Self::Empty => unreachable!("ple state empty"),
        }
    }

    pub(super) fn reclaim(&mut self) -> &mut super::PleInner {
        if !matches!(self, Self::Idle(_)) {
            let inner = self.take_idle();
            *self = Self::Idle(inner);
        }
        let Self::Idle(inner) = self else {
            unreachable!();
        };
        inner
    }

    pub(super) fn take_prefetch(
        &mut self,
        rows: &[crate::Row],
        filled: usize,
    ) -> Option<io::Result<tessera_interp::Tensor>> {
        if !matches!(self, Self::Prefetch(_)) {
            return None;
        }
        let Self::Prefetch(h) = std::mem::replace(self, Self::Empty) else {
            unreachable!();
        };
        let done = h.join().expect("ple prefetch");
        if done.filled == filled && super::rows_match(&done.rows, rows) {
            let width = done.inner.embed_dim;
            *self = Self::Idle(done.inner);
            return Some(
                done.result
                    .map(|out| tessera_interp::Tensor::f32(vec![filled, width], out)),
            );
        }
        *self = Self::Idle(done.rollback());
        None
    }

    pub(super) fn finish(&mut self) {
        match std::mem::replace(self, Self::Empty) {
            Self::Prefetch(h) => {
                let _ = h.join();
            }
            Self::Warm(h) => {
                let _ = h.join();
            }
            Self::Idle(_) | Self::Empty => {}
        }
    }
}

impl super::PleInner {
    /// Computes n-gram row IDs and miss spans without mutating `tokens`.
    pub(super) fn prepare_warm_rows(&mut self, rows: &[crate::Row]) -> bool {
        if rows.is_empty() {
            return false;
        }
        let max_ctx = self
            .tables
            .iter()
            .map(|t| t.cfg.multipliers.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ids = vec![0u64; self.total_heads()];
        let mut hist = Vec::with_capacity(max_ctx);
        let mut scratch: std::collections::HashMap<
            usize,
            (bool, std::collections::HashMap<usize, i32>),
        > = std::collections::HashMap::new();
        for q in &mut self.jobs {
            q.clear();
        }
        for row in rows {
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
            let win = (pos + 1).min(max_ctx);
            let start = pos + 1 - win;
            hist.clear();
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
                hist.push(t);
            }
            self.hash_tables(&hist, &mut ids);
            self.queue_ids(&ids, None);
        }
        let mut any = false;
        for (table, jobs) in self.tables.iter_mut().zip(&self.jobs) {
            any |= table.prepare(jobs, None);
        }
        any
    }
}

impl super::PleStore {
    /// Whether a background prefetch or warm task is in flight.
    pub fn is_busy(&self) -> bool {
        self.state.is_busy()
    }

    /// Warms cache entries for `rows` without mutating token history.
    pub fn warm_cache(&mut self, rows: Vec<crate::Row>) {
        if rows.is_empty() || !self.state.reclaim().prepare_warm_rows(&rows) {
            return;
        }
        let mut inner = self.state.take_idle();
        self.state = StoreState::Warm(std::thread::spawn(move || {
            let _ = inner.run_spans(None);
            inner
        }));
    }
}

/// Writes a small single-table BF16 PLE fixture into `dir`.
pub fn ple_table_in(dir: &std::path::Path) -> (std::path::PathBuf, super::PleConfig) {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::fs::create_dir_all(dir).unwrap();
    let path = dir.join(format!("ple-{id}.bin"));
    let rows = 128usize;
    let row_dim = 1usize;
    let mut bytes = Vec::with_capacity(rows * row_dim * 2);
    for r in 0..rows {
        let v = ((r as f32) * 0.037).sin() * 0.2;
        bytes.extend_from_slice(&tessera_graph::Bf16::from(v).0.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let table = super::PleTable {
        shards: vec![super::PleShard::new(path.clone(), 0, rows as u64)],
        format: super::PleRowFormat::Bf16,
        multipliers: vec![100003, 200003, 300007],
        offsets: (0..16).map(|h| h * 8).collect(),
        vocab_sizes: vec![8; 16],
        token_map: None,
        row_dim: None,
        cache_rows: None,
        trellis: None,
    };
    (path, super::PleConfig::single(table, 15, row_dim, 64))
}

/// Writes `n_tables` Engram PLE tables into `dir`.
pub fn engram_tables(dir: &std::path::Path, n_tables: usize) -> super::PleConfig {
    std::fs::create_dir_all(dir).unwrap();
    let row_dim = 4usize;
    let stride = 128usize;
    let heads = 4usize;
    let vocab_sizes = vec![7i64, 11, 13, 17];
    let mut offsets = Vec::with_capacity(heads);
    let mut total_rows = 0i64;
    for &v in &vocab_sizes {
        offsets.push(total_rows);
        total_rows += v;
    }
    let mut tables = Vec::with_capacity(n_tables);
    for t in 0..n_tables {
        let path = dir.join(format!("engram_{t}.bin"));
        let mut raw = vec![0u8; total_rows as usize * stride];
        for r in 0..total_rows as usize {
            let off = r * stride;
            let scale = tessera_graph::Bf16::from(0.05 + (r % 7) as f32 * 0.02 + t as f32 * 0.01);
            for d in 0..row_dim {
                let v = (((r * 13 + d * 5 + t * 3) % 29) as f32 - 14.0) * 0.25;
                raw[off + d] = tessera_graph::E4M3::from(v).0;
            }
            raw[off + row_dim..off + row_dim + 2].copy_from_slice(&scale.0.to_le_bytes());
        }
        std::fs::write(&path, &raw).unwrap();
        let token_map: Vec<i32> = (0..32).map(|i| (i * 3 + t as i32) % 23).collect();
        tables.push(super::PleTable {
            shards: vec![super::PleShard::new(path, 0, total_rows as u64)],
            format: super::PleRowFormat::Fp8RowScale { stride },
            multipliers: vec![101 + t as i64 * 2, 211 + t as i64 * 2, 307 + t as i64 * 2],
            offsets: offsets.clone(),
            vocab_sizes: vocab_sizes.clone(),
            token_map: Some(token_map),
            row_dim: None,
            cache_rows: None,
            trellis: None,
        });
    }
    super::PleConfig {
        tables,
        pad_token: 31,
        stop_at_eos: false,
        row_dim,
        cache_rows: 16,
    }
}

/// Resolves open file handles for `shards`, preferring pinned handles.
pub(super) fn open_shard_files(
    shards: &[super::PleShard],
    open_files: &mut std::collections::HashMap<std::path::PathBuf, Arc<std::fs::File>>,
) -> std::io::Result<(Vec<Arc<std::fs::File>>, Vec<usize>)> {
    let mut files = Vec::new();
    let mut local_idx = std::collections::HashMap::new();
    let mut indices = Vec::with_capacity(shards.len());
    for s in shards {
        let idx = if let Some(f) = &s.file {
            files.push(Arc::clone(f));
            files.len() - 1
        } else if let Some(&i) = local_idx.get(&s.path) {
            i
        } else {
            let file = match open_files.get(&s.path) {
                Some(f) => Arc::clone(f),
                None => {
                    let f = Arc::new(std::fs::File::open(&s.path)?);
                    advise_random(&f);
                    open_files.insert(s.path.clone(), Arc::clone(&f));
                    f
                }
            };
            files.push(file);
            let i = files.len() - 1;
            local_idx.insert(s.path.clone(), i);
            i
        };
        indices.push(idx);
    }
    Ok((files, indices))
}

/// Verifies `file` covers `rows` of `disk_bytes` starting at `offset`.
pub(super) fn check_extent(
    file: &std::fs::File,
    offset: u64,
    rows: u64,
    disk_bytes: usize,
) -> std::io::Result<()> {
    let need = rows
        .checked_mul(disk_bytes as u64)
        .and_then(|n| offset.checked_add(n));
    let have = file.metadata()?.len();
    match need {
        Some(end) if end <= have => Ok(()),
        _ => Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("PLE backing file too short ({have} bytes)"),
        )),
    }
}
