//! Host memory pressure and other users of a GPU.

use std::fmt::Write;

/// How hard the OS works to find free memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum Level {
    Normal,
    High,
    Critical,
}

impl Level {
    fn word(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::High => "high",
            Level::Critical => "critical",
        }
    }
}

/// Physical page fragmentation from Linux `/proc/buddyinfo`.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct Fragmentation {
    pub level: Level,
    /// Share of free buddy memory below `block_bytes`.
    pub unusable: f64,
    /// Target contiguous block size in bytes.
    pub block_bytes: u64,
    /// Largest free contiguous block in bytes.
    pub largest_bytes: u64,
}

/// Host memory pressure, with the numbers behind its level.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Memory {
    pub level: Option<Level>,
    /// PSI `some` and `full` avg10, in percent.
    pub stall: Option<[f64; 2]>,
    /// Bytes free without swapping.
    pub available: Option<u64>,
    /// Physical page fragmentation of free host memory.
    pub fragmentation: Option<Fragmentation>,
}

/// One other process on the same device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Process {
    pub pid: u32,
    pub name: Option<String>,
}

/// One look at the machine. `None` is unknown.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub memory: Memory,
    pub others: Option<Vec<Process>>,
}

/// A device that may share the machine with other work.
pub trait Pressure {
    /// Other processes on this device, without this one.
    fn others(&self) -> Option<Vec<Process>> {
        None
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            memory: memory(),
            others: self.others(),
        }
    }
}

/// A device whose backend cannot list other users.
pub struct Unshared;
impl Pressure for Unshared {}

impl Snapshot {
    /// One line per problem, none when normal or unknown.
    pub fn warnings(&self) -> Vec<String> {
        let mut out = Vec::new();
        let level = self.memory.level.unwrap_or(Level::Normal);
        if level > Level::Normal {
            let word = level.word();
            let why = self.memory.reason();
            out.push(format!(
                "warning: memory pressure is {word}{why}; load may be slow"
            ));
        }
        if let Some(frag) = &self.memory.fragmentation
            && frag.level > Level::Normal
        {
            let word = frag.level.word();
            let pct = (frag.unusable * 100.0).round() as u64;
            let block = size_label(frag.block_bytes);
            let largest = size_label(frag.largest_bytes);
            out.push(format!(
                "warning: memory fragmentation is {word} \
                 ({pct}% below {block}, largest block {largest}); \
                 run 'sudo tesserax compact-memory' or reboot"
            ));
        }
        if let Some(others) = self.others.as_deref().filter(|o| !o.is_empty()) {
            let (noun, verb) = match others.len() {
                1 => ("process", "is"),
                _ => ("processes", "are"),
            };
            let mut list = String::new();
            for (at, p) in others.iter().enumerate() {
                let sep = if at == 0 { "" } else { ", " };
                let _ = write!(list, "{sep}{}", p.pid);
                if let Some(name) = &p.name {
                    let _ = write!(list, " {name}");
                }
            }
            let n = others.len();
            out.push(format!(
                "warning: {n} other {noun} {verb} using this GPU (pids {list}); \
                 load and first compile may be slow"
            ));
        }
        out
    }
}

impl Memory {
    /// The numbers behind the level, in parentheses.
    fn reason(&self) -> String {
        let mut parts = Vec::new();
        if let Some([some, full]) = self.stall {
            parts.push(format!("PSI some {some:.0}%, full {full:.0}%"));
        }
        if let Some(bytes) = self.available {
            parts.push(format!("{:.1} GB available", bytes as f64 / 1e9));
        }
        match parts.is_empty() {
            true => String::new(),
            false => format!(" ({})", parts.join(", ")),
        }
    }
}

/// `some` and `full` avg10 from `/proc/pressure/memory` text.
pub(crate) fn psi_stall(text: &str) -> Option<[f64; 2]> {
    let avg10 = |kind: &str| {
        let line = text.lines().find_map(|l| l.strip_prefix(kind))?;
        let field = line
            .split_whitespace()
            .find_map(|f| f.strip_prefix("avg10="))?;
        field.parse::<f64>().ok()
    };
    Some([avg10("some ")?, avg10("full ")?])
}

/// The level PSI stall shows, after Android's lmkd defaults.
pub(crate) fn psi_level([some, full]: [f64; 2]) -> Level {
    // lmkd: 700 ms per 1 s fully stalled is critical.
    if full >= 70.0 {
        return Level::Critical;
    }
    // lmkd: 70 ms per 1 s stalled is pressure.
    if full >= 7.0 || some >= 7.0 {
        return Level::High;
    }
    Level::Normal
}

/// The level `kern.memorystatus_vm_pressure_level` names.
pub(crate) fn darwin_level(raw: u64) -> Option<Level> {
    match raw {
        1 => Some(Level::Normal),
        2 => Some(Level::High),
        4 => Some(Level::Critical),
        _ => None,
    }
}

/// Byte size in MiB or KiB.
fn size_label(bytes: u64) -> String {
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    if bytes >= MIB && bytes.is_multiple_of(MIB) {
        format!("{} MiB", bytes / MIB)
    } else if bytes >= KIB {
        format!("{} KiB", bytes / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Fragmentation severity from the unusable free-memory share.
pub(crate) fn frag_level(unusable: f64) -> Level {
    if unusable >= 0.95 {
        return Level::Critical;
    }
    if unusable >= 0.75 {
        return Level::High;
    }
    Level::Normal
}

/// Fragmentation across `Normal` and `Movable` zones in `/proc/buddyinfo`.
pub(crate) fn buddy_frag(
    text: &str,
    page_bytes: u64,
    block_bytes: u64,
    available: Option<u64>,
) -> Option<Fragmentation> {
    if page_bytes == 0
        || !page_bytes.is_power_of_two()
        || block_bytes < page_bytes
        || !block_bytes.is_power_of_two()
    {
        return None;
    }
    let want = (block_bytes / page_bytes).trailing_zeros() as usize;
    let mut zones = Vec::new();
    let mut max_order = 0usize;
    for line in text.lines() {
        let Some((_, rest)) = line.split_once("zone ") else {
            continue;
        };
        let mut fields = rest.split_whitespace();
        let Some(name) = fields.next() else {
            continue;
        };
        if !matches!(name, "Normal" | "Movable") {
            continue;
        }
        let mut counts = Vec::new();
        for field in fields {
            counts.push(field.parse::<u64>().ok()?);
        }
        if !counts.is_empty() {
            max_order = max_order.max(counts.len() - 1);
            zones.push(counts);
        }
    }
    if zones.is_empty() || max_order >= 64 {
        return None;
    }
    let target = want.min(max_order);
    let target_bytes = page_bytes.checked_shl(target as u32)?;
    let mut total_pages = 0u128;
    let mut below_pages = 0u128;
    let mut largest_order = None;
    for counts in &zones {
        for (order, &count) in counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let pages = (count as u128) << order;
            total_pages += pages;
            if order < target {
                below_pages += pages;
            }
            largest_order = Some(largest_order.map_or(order, |cur: usize| cur.max(order)));
        }
    }
    if total_pages == 0 {
        return None;
    }
    let free_bytes = total_pages.saturating_mul(page_bytes as u128);
    // Skip when free buddy RAM is mostly warm cache.
    if free_bytes < (target_bytes as u128) * 4 {
        return None;
    }
    if let Some(avail) = available
        && avail > 0
        && free_bytes < (avail as u128) / 2
    {
        return None;
    }
    let unusable = below_pages as f64 / total_pages as f64;
    let largest_bytes = largest_order
        .and_then(|o| page_bytes.checked_shl(o as u32))
        .unwrap_or(0);
    Some(Fragmentation {
        level: frag_level(unusable),
        unusable,
        block_bytes: target_bytes,
        largest_bytes,
    })
}

/// Linux base page size in bytes, or zero elsewhere.
fn linux_page_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn getpagesize() -> std::ffi::c_int;
        }
        // SAFETY: `getpagesize` reads the process page size.
        u64::try_from(unsafe { getpagesize() }).unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    0
}

/// Linux PMD hugepage size in bytes, or 2 MiB.
fn linux_block_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let huge = crate::platform::meminfo("Hugepagesize:");
        if huge > 0 {
            return huge;
        }
    }
    2 * 1024 * 1024
}

/// Linux physical memory fragmentation, or `None` elsewhere.
fn fragmentation(available: Option<u64>) -> Option<Fragmentation> {
    let page = linux_page_bytes();
    if page == 0 {
        return None;
    }
    let text = std::fs::read_to_string("/proc/buddyinfo").ok()?;
    buddy_frag(&text, page, linux_block_bytes(), available)
}

/// Host memory pressure now.
pub fn memory() -> Memory {
    let available = Some(crate::platform::host_available()).filter(|&b| b > 0);
    if let Some(level) = darwin_level(darwin_raw()) {
        let level = Some(level);
        return Memory {
            level,
            available,
            ..Memory::default()
        };
    }
    let psi = std::fs::read_to_string("/proc/pressure/memory").ok();
    let stall = psi.as_deref().and_then(psi_stall);
    Memory {
        level: stall.map(psi_level),
        stall,
        available,
        fragmentation: fragmentation(available),
    }
}

/// `kern.memorystatus_vm_pressure_level`, or zero off macOS.
fn darwin_raw() -> u64 {
    #[cfg(target_os = "macos")]
    return crate::platform::sysctl(c"kern.memorystatus_vm_pressure_level");
    #[cfg(not(target_os = "macos"))]
    0
}

use std::io;
#[cfg(target_os = "linux")]
use std::{fs, path::Path};

/// Options for reclaiming contiguous host memory.
#[derive(Debug)]
pub struct CompactOptions {
    pub dry_run: bool,
    pub report_only: bool,
    pub force: bool,
    pub headroom_mib: u64,
}
impl Default for CompactOptions {
    fn default() -> Self {
        Self {
            dry_run: false,
            report_only: false,
            force: false,
            headroom_mib: 4096,
        }
    }
}

#[derive(Debug, serde::Serialize)]
pub struct HostStats {
    pub free_kib: u64,
    pub available_kib: u64,
    pub sec_page_tables_kib: Option<u64>,
    pub hardware_corrupted_kib: Option<u64>,
    pub block_kib: u64,
    pub target_blocks: Option<u64>,
    pub fragmentation: Option<Fragmentation>,
}

#[derive(Debug, serde::Serialize)]
pub struct Sweep {
    pub page_kib: u64,
    pub requested: u64,
    pub allocated: u64,
}

#[derive(Debug, serde::Serialize)]
pub struct CompactReport {
    pub before: HostStats,
    pub sweeps: Vec<Sweep>,
    pub after: Option<HostStats>,
}

#[cfg(target_os = "linux")]
fn kib(info: &str, key: &str) -> Option<u64> {
    let value = info.lines().find_map(|line| line.strip_prefix(key))?;
    let mut words = value.split_whitespace();
    let count = words.next()?.parse().ok()?;
    (words.next() == Some("kB")).then_some(count)
}

#[cfg(target_os = "linux")]
fn host_stats(root: &Path, page: u64, block: u64) -> io::Result<HostStats> {
    let info = fs::read_to_string(root.join("meminfo"))?;
    let buddy = fs::read_to_string(root.join("buddyinfo"))?;
    let required = |key| kib(&info, key).ok_or_else(|| io::Error::other(format!("missing {key}")));
    let free_kib = required("MemFree:")?;
    let available_kib = required("MemAvailable:")?;
    if !page.is_power_of_two() || !block.is_power_of_two() || block < page {
        return Err(io::Error::other("invalid page or block size"));
    }
    let order = (block / page).trailing_zeros() as usize;
    let target_blocks = buddy
        .lines()
        .filter_map(|line| line.split_once("zone "))
        .map(|(_, rest)| rest.split_whitespace())
        .filter(|w| matches!(w.clone().next(), Some("Normal" | "Movable")))
        .map(|mut w| w.nth(order + 1)?.parse::<u64>().ok())
        .collect::<Option<Vec<_>>>()
        .filter(|counts| !counts.is_empty())
        .and_then(|counts| counts.into_iter().try_fold(0u64, u64::checked_add));
    Ok(HostStats {
        free_kib,
        available_kib,
        block_kib: block / 1024,
        target_blocks,
        sec_page_tables_kib: kib(&info, "SecPageTables:"),
        hardware_corrupted_kib: kib(&info, "HardwareCorrupted:"),
        fragmentation: buddy_frag(&buddy, page, block, available_kib.checked_mul(1024)),
    })
}

#[cfg(target_os = "linux")]
fn gpu_busy(root: &Path) -> io::Result<bool> {
    for dir in fs::read_dir(root)? {
        let dir = dir?;
        let Some(pid) = dir.file_name().to_str().and_then(|s| s.parse::<u32>().ok()) else {
            continue;
        };
        if pid == std::process::id() {
            continue;
        }
        let path = dir.path();
        let check = || -> io::Result<bool> {
            let cmd = fs::read_to_string(path.join("comm"))?;
            if [
                "tesserax",
                "tessera-serve",
                "vllm",
                "VLLM",
                "gr8",
                "llama-server",
            ]
            .iter()
            .any(|p| cmd.trim().starts_with(p))
            {
                return Ok(true);
            }
            for fd in fs::read_dir(path.join("fd"))? {
                let link = match fs::read_link(fd?.path()) {
                    Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                    result => result?,
                };
                if link.to_str().is_some_and(|s| {
                    s.starts_with("/dev/nvidia")
                        || s.starts_with("/dev/dri/renderD")
                        || s == "/dev/kfd"
                }) {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        match check() {
            Ok(true) => return Ok(true),
            Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(e),
            _ => (),
        }
    }
    Ok(false)
}

#[cfg(target_os = "linux")]
pub(crate) fn count(path: &Path) -> io::Result<u64> {
    fs::read_to_string(path)?
        .trim()
        .parse()
        .map_err(io::Error::other)
}

#[cfg(target_os = "linux")]
struct Restore<'a> {
    path: &'a Path,
    original: u64,
    armed: bool,
}
#[cfg(target_os = "linux")]
impl Restore<'_> {
    fn restore(&mut self) -> io::Result<()> {
        fs::write(self.path, self.original.to_string())?;
        if count(self.path)? != self.original {
            return Err(io::Error::other("could not restore hugepage count"));
        }
        self.armed = false;
        Ok(())
    }
}
#[cfg(target_os = "linux")]
impl Drop for Restore<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.restore();
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) mod signals {
    use std::io;
    use std::sync::atomic::{AtomicI32, Ordering};

    use std::os::fd::AsRawFd;
    static SIGNAL: AtomicI32 = AtomicI32::new(0);

    extern "C" fn interrupt(sig: i32) {
        SIGNAL.store(sig, Ordering::SeqCst);
    }

    struct Handler(i32, libc::sigaction);
    impl Handler {
        fn install(sig: i32) -> io::Result<Self> {
            // SAFETY: Both signal actions are initialized before use.
            unsafe {
                let mut new: libc::sigaction = std::mem::zeroed();
                let mut old = std::mem::MaybeUninit::uninit();
                new.sa_sigaction = interrupt as *const () as usize;
                new.sa_flags = libc::SA_RESTART;
                libc::sigemptyset(&mut new.sa_mask);
                if libc::sigaction(sig, &new, old.as_mut_ptr()) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(Self(sig, old.assume_init()))
            }
        }
    }
    impl Drop for Handler {
        fn drop(&mut self) {
            // SAFETY: Restore the action saved by sigaction.
            unsafe {
                libc::sigaction(self.0, &self.1, std::ptr::null_mut());
            }
        }
    }
    pub(super) fn check() -> io::Result<()> {
        let sig = SIGNAL.load(Ordering::SeqCst);
        if sig == 0 {
            Ok(())
        } else {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                format!("interrupted by signal {sig}"),
            ))
        }
    }
    pub(crate) fn run<T>(
        pool_dir: &super::Path,
        f: impl FnOnce() -> io::Result<T>,
    ) -> io::Result<T> {
        let lock = std::fs::File::open(pool_dir)?;
        // SAFETY: The directory descriptor stays open through pool restoration.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
            return Err(io::Error::last_os_error());
        }
        SIGNAL.store(0, Ordering::SeqCst);
        let term = Handler::install(libc::SIGTERM)?;
        let intr = Handler::install(libc::SIGINT)?;
        let result = f();
        drop(intr);
        drop(term);
        result.and_then(|v| check().map(|()| v))
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn pmd_bytes(mm: &Path, page: u64) -> io::Result<u64> {
    let control = mm.join("transparent_hugepage/hpage_pmd_size");
    let size = match count(&control) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => match page {
            4096 | 65536 => page * (page / 8),
            _ => return Err(io::Error::other("unknown PMD size")),
        },
        result => result?,
    };
    if !page.is_power_of_two() || !size.is_power_of_two() || size <= page {
        return Err(io::Error::other("invalid PMD size"));
    }
    count(&mm.join(format!(
        "hugepages/hugepages-{}kB/nr_hugepages",
        size / 1024
    )))?;
    Ok(size)
}

#[cfg(target_os = "linux")]
pub(crate) fn reserve(
    path: &Path,
    original: u64,
    target: u64,
    during: impl FnOnce() -> io::Result<u64>,
) -> io::Result<u64> {
    let mut guard = Restore {
        path,
        original,
        armed: true,
    };
    eprintln!(
        "If killed before restoration, restore the pool with: echo {original} | sudo tee {}",
        path.display()
    );
    let result = fs::write(path, target.to_string()).and_then(|()| during());
    guard.restore()?;
    result
}

#[cfg(target_os = "linux")]
fn sweep(root: &Path, path: &Path, page_kib: u64, headroom: u64) -> io::Result<Sweep> {
    let info = fs::read_to_string(root.join("meminfo"))?;
    let free = kib(&info, "MemFree:").ok_or_else(|| io::Error::other("missing MemFree"))?;
    let available =
        kib(&info, "MemAvailable:").ok_or_else(|| io::Error::other("missing MemAvailable"))?;
    let requested = free.min(available).saturating_sub(headroom) / page_kib;
    let original = count(path)?;
    let mut allocated = 0;
    if requested != 0 {
        let target = original
            .checked_add(requested)
            .ok_or_else(|| io::Error::other("hugepage count overflow"))?;
        allocated = reserve(path, original, target, || count(path))?.saturating_sub(original);
    }
    Ok(Sweep {
        page_kib,
        requested,
        allocated,
    })
}

#[cfg(target_os = "linux")]
pub(crate) fn compact_at(
    root: &Path,
    pools: &Path,
    page: u64,
    block: u64,
    opts: &CompactOptions,
    sync: impl FnOnce() -> io::Result<()>,
) -> io::Result<CompactReport> {
    let before = host_stats(root, page, block)?;
    let mut report = CompactReport {
        before,
        sweeps: Vec::new(),
        after: None,
    };
    if opts.report_only || opts.dry_run {
        return Ok(report);
    }
    let headroom = opts
        .headroom_mib
        .checked_mul(1024)
        .ok_or_else(|| io::Error::other("headroom too large"))?;
    let ready = || -> io::Result<()> {
        #[cfg(target_os = "linux")]
        signals::check()?;
        if !opts.force && gpu_busy(root)? {
            return Err(io::Error::other(
                "active GPU or inference process; stop it or use --force",
            ));
        }
        Ok(())
    };
    ready()?;
    let pool = |kib| pools.join(format!("hugepages-{kib}kB/nr_hugepages"));
    let block_kib = block / 1024;
    let target = pool(block_kib);
    let small = pool(2048);
    let flip = block_kib > 2048 && small.try_exists()?;
    let drop_caches = root.join("sys/vm/drop_caches");
    let compact = root.join("sys/vm/compact_memory");
    for path in [&drop_caches, &compact, &target]
        .into_iter()
        .chain(flip.then_some(&small))
    {
        fs::OpenOptions::new().write(true).open(path)?;
    }
    sync()?;
    ready()?;
    fs::write(drop_caches, "3")?;
    if flip {
        ready()?;
        report.sweeps.push(sweep(root, &small, 2048, headroom)?)
    }
    for _ in 0..2 {
        ready()?;
        fs::write(&compact, "1")?;
        ready()?;
        report
            .sweeps
            .push(sweep(root, &target, block_kib, headroom)?);
    }
    let after = host_stats(root, page, block)?;
    if after.hardware_corrupted_kib != report.before.hardware_corrupted_kib {
        return Err(io::Error::other(
            "HardwareCorrupted changed during compaction",
        ));
    }
    report.after = Some(after);
    Ok(report)
}

/// Compact Linux host memory, or inspect the current state.
pub fn compact_memory(opts: &CompactOptions) -> io::Result<CompactReport> {
    #[cfg(target_os = "linux")]
    {
        let sync = || {
            unsafe extern "C" {
                fn sync();
            }
            // SAFETY: sync is valid in ordinary process context.
            unsafe { sync() };
            Ok(())
        };
        let mm = Path::new("/sys/kernel/mm");
        let op = || {
            compact_at(
                Path::new("/proc"),
                Path::new("/sys/kernel/mm/hugepages"),
                linux_page_bytes(),
                pmd_bytes(mm, linux_page_bytes())?,
                opts,
                sync,
            )
        };
        (if opts.report_only || opts.dry_run {
            op()
        } else {
            signals::run(&mm.join("hugepages"), op)
        })
        .map_err(|e| {
            if e.kind() == io::ErrorKind::PermissionDenied {
                io::Error::new(e.kind(), format!("{e}; run with sudo"))
            } else {
                e
            }
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = opts;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "compact-memory requires Linux",
        ))
    }
}
