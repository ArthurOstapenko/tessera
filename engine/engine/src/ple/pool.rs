//! Persistent work-stealing thread pool for parallel PLE span reads.

use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Persistent reader workers (plus caller) saturating NVMe queue depth.
const READ_WORKERS: usize = 31;

/// Hints random-access I/O so Linux skips sequential readahead.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub(super) fn advise_random(file: &File) {
    use std::ffi::c_int;
    use std::os::fd::AsRawFd;

    const POSIX_FADV_RANDOM: c_int = 1;

    unsafe extern "C" {
        fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) -> c_int;
    }

    // SAFETY: `file` owns the descriptor during the call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
pub(super) fn advise_random(_file: &File) {}

pub(crate) struct Span {
    pub(crate) at: u64,
    pub(crate) bytes: usize,
    pub(crate) buf_off: usize,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct ReadTask {
    file: *const File,
    spans: *const Span,
    buf: *mut u8,
    len: usize,
}

// SAFETY: Shared only while `read_spans` waits for workers.
unsafe impl Send for ReadTask {}
// SAFETY: Each span writes a disjoint slice of `buf`.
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
    // SAFETY: Caller keeps borrowed inputs alive until `active == 0`.
    let file = unsafe { &*task.file };
    // SAFETY: `spans` points to `task.len` valid `Span` entries.
    let spans = unsafe { std::slice::from_raw_parts(task.spans, task.len) };
    loop {
        let i = cursor.fetch_add(1, Ordering::Relaxed);
        if i >= task.len {
            return Ok(());
        }
        let s = &spans[i];
        // SAFETY: Spans partition `buf` into non-overlapping slices.
        let dst = unsafe { std::slice::from_raw_parts_mut(task.buf.add(s.buf_off), s.bytes) };
        if let Err(e) = file.read_exact_at(dst, s.at) {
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

    pub(crate) fn read_spans(&self, file: &File, spans: &[Span], buf: &mut [u8]) -> io::Result<()> {
        let task = ReadTask {
            file,
            spans: spans.as_ptr(),
            buf: buf.as_mut_ptr(),
            len: spans.len(),
        };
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

pub(super) fn read_spans(
    pool: &mut Option<ReadPool>,
    file: &File,
    spans: &[Span],
    buf: &mut [u8],
) -> io::Result<()> {
    if spans.len() <= 1 {
        for s in spans {
            file.read_exact_at(&mut buf[s.buf_off..s.buf_off + s.bytes], s.at)?;
        }
        return Ok(());
    }
    pool.get_or_insert_with(|| ReadPool::new(READ_WORKERS))
        .read_spans(file, spans, buf)
}
