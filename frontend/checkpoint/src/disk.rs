//! A file on disk, read into memory the caller owns.

use std::fs;
use std::io;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tessera_engine::progress::{self, Step};
use tessera_engine::{Filed, Reads};

/// The least share of a read for one thread.
const SHARE: usize = 4 << 20;
/// Reader threads for one read, at most.
const READERS: usize = 8;
/// File offsets, lengths and memory a direct read keeps to.
const BLOCK: u64 = 4096;
/// Bytes one direct read stages.
const STAGE: usize = 4 << 20;
/// Bytes prefaulted and evicted per mmap window.
const MAP_WINDOW: usize = 4 << 20;

const PROT_READ: std::ffi::c_int = 1;
const MAP_SHARED: std::ffi::c_int = 1;
const MADV_WILLNEED: std::ffi::c_int = 3;
const MADV_DONTNEED: std::ffi::c_int = 4;
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const MADV_POPULATE_READ: std::ffi::c_int = 22;

/// `O_DIRECT`, on the targets whose value is known here.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const DIRECT: Option<i32> = Some(0o200000);
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const DIRECT: Option<i32> = Some(0o40000);
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
const DIRECT: Option<i32> = None;

/// Runtime OS page size, at least 4 KiB.
pub(crate) fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: `getpagesize` queries a constant kernel property.
        let raw = usize::try_from(unsafe { getpagesize() }).unwrap_or(4096);
        if raw >= 4096 && raw.is_power_of_two() {
            raw
        } else {
            raw.max(4096).next_power_of_two()
        }
    })
}

/// Strictly interior page-aligned span safe to evict.
pub(crate) fn evict_bounds(
    start: usize,
    end: usize,
    file_len: usize,
    page: usize,
) -> (usize, usize) {
    let Some(lo) = start.checked_next_multiple_of(page) else {
        return (0, 0);
    };
    let hi = if end == file_len {
        file_len
    } else {
        end & !(page - 1)
    };
    if hi > lo { (lo, hi) } else { (lo, lo) }
}

/// Reader thread limit for one file and optional override.
pub(crate) fn reader_cap(local: bool, configured: Option<usize>) -> usize {
    match configured {
        Some(n) => n.max(1),
        None if local => READERS,
        None => 1,
    }
}

/// Reader thread limit for a local checkpoint directory.
pub(crate) fn dir_max_readers(dir: &Path) -> usize {
    let local = fs::File::open(dir).is_ok_and(|f| is_local(&f));
    reader_cap(local, tessera_frontend_settings::read_threads())
}

/// Maximum direct-read staging buffers retained across all open files.
pub(crate) const MAX_POOLED_STAGES: usize = READERS * 2;

/// A kept directory and the files opened under it.
pub(crate) struct Kept {
    dir: PathBuf,
    active: AtomicBool,
    files: Mutex<Vec<PathBuf>>,
}

static KEPT: Mutex<Vec<Arc<Kept>>> = Mutex::new(Vec::new());

/// Guard that suspends page-cache eviction for one directory.
pub struct KeepCacheGuard(Arc<Kept>);

impl Drop for KeepCacheGuard {
    fn drop(&mut self) {
        self.0.active.store(false, Ordering::Release);
        KEPT.lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|k| !Arc::ptr_eq(k, &self.0));
        let files = std::mem::take(&mut *self.0.files.lock().unwrap_or_else(|e| e.into_inner()));
        for path in files {
            if let Ok(file) = fs::File::open(&path) {
                evict_cache(&file);
            }
        }
    }
}

/// Keeps page cache under `dir` until the guard drops.
pub fn keep_page_cache(dir: &Path) -> KeepCacheGuard {
    let kept = Arc::new(Kept {
        dir: fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf()),
        active: AtomicBool::new(true),
        files: Mutex::new(Vec::new()),
    });
    KEPT.lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(Arc::clone(&kept));
    KeepCacheGuard(kept)
}

/// The live keep covering `path`, which then records the file.
fn kept_for(path: &Path) -> Option<Arc<Kept>> {
    let full = fs::canonicalize(path).ok()?;
    let all = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = all.iter().find(|k| full.starts_with(&k.dir))?;
    kept.files
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(full);
    Some(Arc::clone(kept))
}

static GLOBAL_STAGES: Mutex<Weak<StagePool>> = Mutex::new(Weak::new());

/// Bounded direct-read staging pool shared by all live `Disk` handles.
pub(crate) struct StagePool(pub(crate) Mutex<Vec<Vec<u8>>>);

impl StagePool {
    pub(crate) fn shared() -> Arc<Self> {
        let mut slot = GLOBAL_STAGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = slot.upgrade() {
            return pool;
        }
        let pool = Arc::new(Self(Mutex::new(Vec::new())));
        *slot = Arc::downgrade(&pool);
        pool
    }

    fn take(&self, need: usize) -> Vec<u8> {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = free.iter().position(|b| b.len() >= need) {
            return free.swap_remove(pos);
        }
        drop(free);
        vec![0u8; need]
    }

    pub(crate) fn put(&self, buf: Vec<u8>) {
        let mut free = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if free.len() < MAX_POOLED_STAGES {
            free.push(buf);
        }
    }
}

/// Releases pooled `O_DIRECT` staging buffers back to the OS.
pub fn trim_read_buffers() {
    if let Some(pool) = GLOBAL_STAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .upgrade()
    {
        pool.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Opens `path` past cache if it matches `cached`.
fn uncached(path: &Path, cached: &fs::File) -> Option<fs::File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let mut open = fs::OpenOptions::new();
    let file = open.read(true).custom_flags(DIRECT?).open(path).ok()?;
    let (a, b) = (cached.metadata().ok()?, file.metadata().ok()?);
    ((a.dev(), a.ino()) == (b.dev(), b.ino())).then_some(file)
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;

#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
unsafe extern "C" {
    fn posix_fadvise(
        fd: std::ffi::c_int,
        offset: i64,
        len: i64,
        advice: std::ffi::c_int,
    ) -> std::ffi::c_int;
}

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: std::ffi::c_int,
        flags: std::ffi::c_int,
        fd: std::ffi::c_int,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> std::ffi::c_int;
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int)
    -> std::ffi::c_int;
}

/// Drops Linux page cache from `at` for `len` bytes.
#[cfg(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
fn fadvise_dontneed(file: &fs::File, at: u64, len: u64) {
    use std::os::fd::AsRawFd;
    let (Ok(off), Ok(size)) = (i64::try_from(at), i64::try_from(len)) else {
        return;
    };
    // SAFETY: `file` owns the descriptor during this call.
    unsafe {
        let _ = posix_fadvise(file.as_raw_fd(), off, size, POSIX_FADV_DONTNEED);
    }
}

/// Non-Linux targets leave the OS file cache alone.
#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "aarch64", target_arch = "x86_64")
)))]
fn fadvise_dontneed(_file: &fs::File, _at: u64, _len: u64) {}

/// Drops Linux page cache for `file` after buffered reads.
pub(crate) fn evict_cache(file: &fs::File) {
    fadvise_dontneed(file, 0, 0);
}

/// Drops Linux page cache for one span.
pub(crate) fn evict_range(file: &fs::File, at: u64, len: usize) {
    if len == 0 {
        return;
    }
    fadvise_dontneed(file, at, len as u64);
}

/// Whole read-only file mapping with page-aligned window eviction.
struct Map {
    base: *mut u8,
    len: usize,
    page: usize,
}

// SAFETY: Read-only file mapping shared across reader threads.
unsafe impl Send for Map {}
// SAFETY: Read-only file mapping shared across reader threads.
unsafe impl Sync for Map {}

impl Map {
    fn new(file: &fs::File) -> io::Result<Self> {
        use std::os::fd::AsRawFd;
        let raw_len = file.metadata()?.len();
        let len = usize::try_from(raw_len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "file exceeds address space")
        })?;
        let page = page_size();
        if len == 0 {
            return Ok(Self {
                base: std::ptr::null_mut(),
                len: 0,
                page,
            });
        }
        // SAFETY: `file` owns the descriptor and offset 0 is page-aligned.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if p as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            base: p.cast::<u8>(),
            len,
            page,
        })
    }

    fn prefault(&self, a: usize, n: usize) -> io::Result<()> {
        if n == 0 {
            return Ok(());
        }
        // SAFETY: `a` is page-aligned and `a + n <= self.len`.
        let ptr = unsafe { self.base.add(a) }.cast::<std::ffi::c_void>();
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "aarch64", target_arch = "x86_64")
        ))]
        {
            // SAFETY: `ptr` is page-aligned within the live mapping.
            let rc = unsafe { madvise(ptr, n, MADV_POPULATE_READ) };
            if rc == 0 {
                return Ok(());
            }
            let err = io::Error::last_os_error();
            if !matches!(
                err.kind(),
                io::ErrorKind::InvalidInput | io::ErrorKind::Unsupported
            ) {
                return Err(err);
            }
        }
        // SAFETY: `ptr` is page-aligned within the live mapping.
        unsafe {
            let _ = madvise(ptr, n, MADV_WILLNEED);
        }
        Ok(())
    }

    fn dontneed(&self, a: usize, n: usize) {
        if n == 0 {
            return;
        }
        // SAFETY: `a` is page-aligned within the live mapping.
        let ptr = unsafe { self.base.add(a) }.cast::<std::ffi::c_void>();
        unsafe {
            let _ = madvise(ptr, n, MADV_DONTNEED);
        }
    }

    /// Prefaults, copies and evicts complete interior pages per window.
    fn copy_out(
        &self,
        (cached, keep): (&fs::File, bool),
        at: u64,
        into: &mut [u8],
        track: Option<&Step>,
    ) -> io::Result<()> {
        if into.is_empty() {
            return Ok(());
        }
        let end = at
            .checked_add(into.len() as u64)
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        if end > self.len as u64 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let page = self.page;
        let window = MAP_WINDOW.next_multiple_of(page);
        let mut done = 0usize;
        while done < into.len() {
            let cur = at as usize + done;
            let limit = (cur + (into.len() - done)).min((cur & !(page - 1)).saturating_add(window));
            let take = limit - cur;
            let pref_a = cur & !(page - 1);
            let pref_b = limit.next_multiple_of(page).min(self.len);
            self.prefault(pref_a, pref_b - pref_a)?;
            // SAFETY: `cur + take <= self.len` was verified above.
            let src = unsafe { std::slice::from_raw_parts(self.base.add(cur), take) };
            into[done..done + take].copy_from_slice(src);
            if let Some(step) = track {
                step.add(take as u64);
            }
            let (evict_a, evict_b) = evict_bounds(cur, limit, self.len, page);
            if !keep && evict_b > evict_a {
                let evict_n = evict_b - evict_a;
                self.dontneed(evict_a, evict_n);
                let fadv_len = if evict_b == self.len {
                    0
                } else {
                    evict_n as u64
                };
                fadvise_dontneed(cached, evict_a as u64, fadv_len);
            }
            done += take;
        }
        Ok(())
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        if !self.base.is_null() {
            // SAFETY: `self.base` came from `mmap` with `self.len`.
            unsafe {
                let _ = munmap(self.base.cast::<std::ffi::c_void>(), self.len);
            }
        }
    }
}

/// True when `file` resides on a local macOS mount.
#[cfg(target_os = "macos")]
pub(crate) fn is_local(file: &fs::File) -> bool {
    use std::os::unix::io::AsRawFd;
    const MNT_LOCAL: u32 = 0x0000_1000;
    #[repr(C)]
    struct StatFs {
        f_bsize: u32,
        f_iosize: i32,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_fsid: [i32; 2],
        f_owner: u32,
        f_type: u32,
        f_flags: u32,
        f_fssubtype: u32,
        f_fstypename: [u8; 16],
        f_mntonname: [u8; 1024],
        f_mntfromname: [u8; 1024],
        f_flags_ext: u32,
        f_reserved: [u32; 7],
    }
    unsafe extern "C" {
        fn fstatfs(fd: i32, buf: *mut StatFs) -> i32;
    }
    let mut st = std::mem::MaybeUninit::<StatFs>::zeroed();
    let rc = unsafe { fstatfs(file.as_raw_fd(), st.as_mut_ptr()) };
    if rc != 0 {
        return true;
    }
    let st = unsafe { st.assume_init() };
    (st.f_flags & MNT_LOCAL) != 0
}

/// Non-macOS targets keep threaded reads.
#[cfg(not(target_os = "macos"))]
pub(crate) fn is_local(_file: &fs::File) -> bool {
    true
}

#[derive(Clone, Copy)]
enum Backing<'a> {
    Buffered,
    Uncached(&'a fs::File),
    Mapped(&'a Map),
}

pub(crate) struct Disk {
    path: PathBuf,
    cached: fs::File,
    local: bool,
    /// Opened on the first direct read.
    direct: OnceLock<Option<fs::File>>,
    /// Mapped on the first mmap read.
    mapped: OnceLock<Result<Map, (io::ErrorKind, String)>>,
    /// Shared pool of direct-read staging buffers.
    stages: OnceLock<Arc<StagePool>>,
    /// The keep guard live when this file opened.
    kept: Option<Arc<Kept>>,
}

impl Disk {
    pub(crate) fn new(path: &Path, cached: fs::File) -> Self {
        let local = is_local(&cached);
        let kept = kept_for(path);
        if kept.is_none() {
            evict_cache(&cached);
        }
        Self {
            kept,
            path: path.to_path_buf(),
            cached,
            local,
            direct: OnceLock::new(),
            mapped: OnceLock::new(),
            stages: OnceLock::new(),
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Whether a live guard keeps this file's page cache.
    pub(crate) fn keeping(&self) -> bool {
        (self.kept.as_ref()).is_some_and(|k| k.active.load(Ordering::Acquire))
    }

    /// Opens an independent descriptor pinned to `self.cached`'s inode.
    pub(crate) fn open_pinned(&self) -> io::Result<fs::File> {
        use std::os::unix::fs::MetadataExt;
        let want = self.cached.metadata()?;
        if let Ok(fresh) = fs::File::open(&self.path)
            && let Ok(got) = fresh.metadata()
            && (want.dev(), want.ino()) == (got.dev(), got.ino())
        {
            return Ok(fresh);
        }
        self.cached.try_clone()
    }

    /// Maximum reader threads for this file.
    pub(crate) fn max_readers(&self) -> usize {
        reader_cap(self.local, tessera_frontend_settings::read_threads())
    }

    fn map(&self) -> io::Result<&Map> {
        match self
            .mapped
            .get_or_init(|| Map::new(&self.cached).map_err(|e| (e.kind(), e.to_string())))
        {
            Ok(map) => Ok(map),
            Err((kind, msg)) => Err(io::Error::new(*kind, msg.clone())),
        }
    }

    /// Fills `into` from `at`, respecting mount and thread limits.
    pub(crate) fn read(&self, at: u64, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.read_with(at, into, reads, self.max_readers())
    }

    /// Fills `into` from `at` on the calling thread.
    pub(crate) fn read_one(&self, at: u64, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.read_with(at, into, reads, 1)
    }

    fn read_with(&self, at: u64, into: &mut [u8], reads: Reads, limit: usize) -> io::Result<()> {
        if into.is_empty() {
            return Ok(());
        }
        let mode = match reads {
            Reads::Cached => Backing::Buffered,
            Reads::Direct => match self
                .direct
                .get_or_init(|| uncached(&self.path, &self.cached))
                .as_ref()
            {
                Some(file) => Backing::Uncached(file),
                None => Backing::Buffered,
            },
            Reads::Mmap => Backing::Mapped(self.map()?),
        };
        let total_len = into.len();
        let track = progress::read_step();
        let threads = (total_len / SHARE).clamp(1, limit.max(1));
        let buffered = if threads == 1 {
            self.fill(at, into, mode, track.as_deref())?
        } else {
            let page = page_size();
            let step = total_len.div_ceil(threads).next_multiple_of(page);
            let total_end = at + total_len as u64;
            let track_ref = track.as_deref();
            std::thread::scope(|s| {
                let mut readers = Vec::with_capacity(threads);
                let mut rest = into;
                let mut from = at;
                while !rest.is_empty() {
                    let end = match from.checked_add(step as u64) {
                        Some(next) if next < total_end => {
                            next.next_multiple_of(page as u64).min(total_end)
                        }
                        _ => total_end,
                    };
                    let take = (end - from) as usize;
                    let (part, tail) = rest.split_at_mut(take);
                    readers.push(s.spawn(move || self.fill(from, part, mode, track_ref)));
                    from = end;
                    rest = tail;
                }
                let mut buffered = false;
                let mut done = Ok(());
                for r in readers {
                    match r.join().expect("a reader thread") {
                        Ok(used_cache) => buffered |= used_cache,
                        Err(e) if done.is_ok() => done = Err(e),
                        Err(_) => {}
                    }
                }
                done.map(|()| buffered)
            })?
        };
        if buffered && !self.keeping() {
            evict_range(&self.cached, at, total_len);
        }
        Ok(())
    }

    /// Reads `into` through the OS cache, ticking `track` per chunk.
    fn cached_read(&self, at: u64, into: &mut [u8], track: Option<&Step>) -> io::Result<()> {
        let Some(step) = track else {
            return self.cached.read_exact_at(into, at);
        };
        let mut done = 0usize;
        while done < into.len() {
            let take = (into.len() - done).min(STAGE);
            self.cached
                .read_exact_at(&mut into[done..done + take], at + done as u64)?;
            step.add(take as u64);
            done += take;
        }
        Ok(())
    }

    /// One thread's bytes, returning true if read through cache.
    fn fill(
        &self,
        at: u64,
        into: &mut [u8],
        mode: Backing<'_>,
        track: Option<&Step>,
    ) -> io::Result<bool> {
        let file = match mode {
            Backing::Buffered => {
                self.cached_read(at, into, track)?;
                return Ok(true);
            }
            Backing::Mapped(map) => {
                map.copy_out((&self.cached, self.keeping()), at, into, track)?;
                return Ok(false);
            }
            Backing::Uncached(file) => file,
        };
        let align = page_size().max(BLOCK as usize);
        let pool = self.stages.get_or_init(StagePool::shared);
        let mut stage = pool.take(STAGE + align);
        let done = staged(file, at, into, &mut stage, align, track);
        pool.put(stage);
        match done {
            // Some file systems refuse direct reads.
            Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                self.cached_read(at, into, track)?;
                Ok(true)
            }
            Ok(()) => Ok(false),
            Err(e) => Err(e),
        }
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        // Unmap before eviction so Linux drops mapped boundary pages.
        let _ = self.mapped.take();
        if !self.keeping() {
            evict_cache(&self.cached);
        }
    }
}

/// Reads whole blocks into `stage` and copies out the span.
fn staged(
    file: &fs::File,
    at: u64,
    into: &mut [u8],
    stage: &mut [u8],
    align: usize,
    track: Option<&Step>,
) -> io::Result<()> {
    let block = BLOCK as usize;
    let skip = stage.as_ptr().align_offset(align);
    let stage = &mut stage[skip..skip + STAGE];
    let mut done = 0;
    while done < into.len() {
        let want = at + done as u64;
        let from = want / BLOCK * BLOCK;
        let lead = (want - from) as usize;
        let need = (lead + into.len() - done).next_multiple_of(block);
        let got = file.read_at(&mut stage[..need.min(STAGE)], from)?;
        if got <= lead {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        let take = (got - lead).min(into.len() - done);
        into[done..done + take].copy_from_slice(&stage[lead..lead + take]);
        if let Some(step) = track {
            step.add(take as u64);
        }
        done += take;
    }
    Ok(())
}

/// One tensor's bytes in a file on disk.
pub(crate) struct Span {
    pub(crate) disk: Arc<Disk>,
    pub(crate) at: u64,
    pub(crate) bytes: usize,
}

impl Filed for Span {
    fn bytes(&self) -> usize {
        self.bytes
    }

    fn read(&self, into: &mut [u8], reads: Reads) -> io::Result<()> {
        self.disk.read(self.at, into, reads)
    }
}
